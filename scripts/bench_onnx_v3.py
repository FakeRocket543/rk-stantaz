#!/usr/bin/env python3
"""
Plan A v3: Extract models from a loaded Stanza pipeline, export to ONNX, benchmark.
"""
import os
import time
import json
import traceback
import numpy as np
import torch
import torch.onnx
import onnxruntime as ort

EXPORT_DIR = "/mnt/nvme/stanza-npu-test/onnx"

def benchmark_ort(onnx_path, feed_dict, warmup=5, runs=20):
    """Benchmark ONNX Runtime."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 2
    
    session = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
    
    for _ in range(warmup):
        session.run(None, feed_dict)
    
    times = []
    for _ in range(runs):
        t0 = time.time()
        session.run(None, feed_dict)
        times.append((time.time() - t0) * 1000)
    
    return {
        'mean_ms': float(np.mean(times)),
        'std_ms': float(np.std(times)),
        'min_ms': float(np.min(times)),
    }


def main():
    import stanza
    
    os.makedirs(EXPORT_DIR, exist_ok=True)
    results = {}
    
    # Load pipeline
    print("Loading Stanza EN pipeline...")
    nlp = stanza.Pipeline('en', processors='tokenize,pos,lemma,ner', verbose=False, use_gpu=False)
    print("Pipeline loaded.\n")
    
    # Inspect processors
    for proc_name, proc in nlp.processors.items():
        model = getattr(proc, '_model', None) or getattr(proc, 'model', None) or getattr(proc, '_trainer', None)
        if model is None:
            print(f"  {proc_name}: no accessible model")
            continue
        
        # Get the actual nn.Module
        if hasattr(model, 'model'):
            nn_model = model.model
        else:
            nn_model = model
        
        print(f"{'='*60}")
        print(f"Processor: {proc_name}")
        print(f"  Class: {type(nn_model).__name__}")
        print(f"  Params: {sum(p.numel() for p in nn_model.parameters()):,}")
        
        # List forward method signature
        import inspect
        fwd = inspect.signature(nn_model.forward)
        print(f"  forward(): {fwd}")
        
        # List named parameters (first 8)
        for name, p in list(nn_model.named_parameters())[:8]:
            print(f"    {name}: {p.shape}")
        print()
    
    # ---- Try to export each model via torch.jit.trace ----
    
    # NER model
    print("=" * 60)
    print("Attempting NER ONNX export...")
    ner_proc = nlp.processors.get('ner')
    if ner_proc:
        ner_trainer = getattr(ner_proc, '_trainer', None) or getattr(ner_proc, '_model', None)
        ner_model = ner_trainer.model if hasattr(ner_trainer, 'model') else ner_trainer
        ner_model.eval()
        
        # We need to understand what the NER model actually receives as input
        # Look at the NER processor's process method
        print(f"  NER processor type: {type(ner_proc)}")
        
        # Try to hook into the forward pass
        # NER Tagger forward: (word_tags_input, ...)  
        # Let's look at what extract_batches produces
        import stanza.models.ner.data as ner_data
        src = inspect.getsource(ner_data.DataIterator)
        # Print first 20 lines
        for line in src.split('\n')[:20]:
            print(f"  {line}")
    
    # ---- Alternative: trace via a real forward pass ----
    print("\n" + "=" * 60)
    print("Strategy: hook into real inference to capture input tensors")
    
    # Add a forward hook to capture actual inputs
    captured_inputs = {}
    
    def make_hook(name):
        def hook(module, args, kwargs):
            captured_inputs[name] = {
                'args': tuple(a.detach().cpu() if isinstance(a, torch.Tensor) else a for a in args),
                'kwargs': {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()} if kwargs else {}
            }
        return hook
    
    # Register hooks on key models
    hooks = []
    for proc_name in ['ner', 'pos']:
        proc = nlp.processors.get(proc_name)
        if proc:
            trainer = getattr(proc, '_trainer', None) or getattr(proc, '_model', None)
            model = trainer.model if hasattr(trainer, 'model') else trainer
            hooks.append(model.register_forward_pre_hook(make_hook(proc_name), with_kwargs=True))
            print(f"  Hooked: {proc_name} ({type(model).__name__})")
    
    # Run inference to capture inputs
    test_text = "Apple is planning to open a new AI research lab in Taipei by 2027."
    print(f"\n  Running inference to capture inputs: '{test_text}'")
    doc = nlp(test_text)
    
    # Remove hooks
    for h in hooks:
        h.remove()
    
    # Analyze captured inputs
    print(f"\n  Captured inputs for {len(captured_inputs)} processors:")
    for name, inp in captured_inputs.items():
        args = inp['args']
        print(f"\n  {name}:")
        for i, arg in enumerate(args):
            if isinstance(arg, torch.Tensor):
                print(f"    arg[{i}]: Tensor {arg.shape} {arg.dtype}")
            elif isinstance(arg, (list, tuple)):
                print(f"    arg[{i}]: {type(arg).__name__} len={len(arg)}")
                for j, item in enumerate(arg[:3]):
                    if isinstance(item, torch.Tensor):
                        print(f"      [{j}]: Tensor {item.shape} {item.dtype}")
            else:
                print(f"    arg[{i}]: {type(arg).__name__} = {arg}")
    
    # ---- Try ONNX export with captured inputs ----
    for proc_name in ['ner', 'pos']:
        if proc_name not in captured_inputs:
            print(f"\n  ⏭️  {proc_name}: no captured input, skip")
            continue
        
        print(f"\n{'='*60}")
        print(f"ONNX Export: {proc_name}")
        
        proc = nlp.processors.get(proc_name)
        trainer = getattr(proc, '_trainer', None) or getattr(proc, '_model', None)
        model = trainer.model if hasattr(trainer, 'model') else trainer
        model.eval()
        
        inp = captured_inputs[proc_name]
        args = inp['args']
        
        # Try with all tensor args
        export_path = f"{EXPORT_DIR}/{proc_name}_en.onnx"
        
        # Get only tensor args for tracing
        tensor_args = [a for a in args if isinstance(a, torch.Tensor)]
        non_tensor_args = [a for a in args if not isinstance(a, torch.Tensor)]
        
        print(f"  Tensor args: {len(tensor_args)}")
        print(f"  Non-tensor args: {len(non_tensor_args)}")
        for i, t in enumerate(tensor_args):
            print(f"    [{i}]: {t.shape} {t.dtype}")
        
        if len(tensor_args) == 0:
            # Maybe args are nested lists
            # Flatten
            all_tensors = []
            def collect_tensors(obj):
                if isinstance(obj, torch.Tensor):
                    all_tensors.append(obj)
                elif isinstance(obj, (list, tuple)):
                    for item in obj:
                        collect_tensors(item)
            collect_tensors(args)
            tensor_args = all_tensors
            print(f"  Flattened tensors: {len(tensor_args)}")
            for i, t in enumerate(tensor_args):
                print(f"    [{i}]: {t.shape} {t.dtype}")
        
        # Try export
        try:
            if len(tensor_args) == 1:
                dummy = tensor_args[0]
                torch.onnx.export(
                    model, dummy, export_path,
                    input_names=["input"],
                    output_names=["output"],
                    opset_version=17,
                    do_constant_folding=True,
                )
            else:
                dummy = tuple(tensor_args)
                torch.onnx.export(
                    model, dummy, export_path,
                    input_names=[f"input_{i}" for i in range(len(tensor_args))],
                    output_names=["output"],
                    opset_version=17,
                    do_constant_folding=True,
                )
            
            size_mb = os.path.getsize(export_path) / 1024 / 1024
            print(f"  ✅ Exported: {export_path} ({size_mb:.1f} MB)")
            
            # Benchmark ONNX
            if len(tensor_args) == 1:
                feed = {"input": tensor_args[0].numpy()}
            else:
                feed = {f"input_{i}": t.numpy() for i, t in enumerate(tensor_args)}
            
            onnx_bench = benchmark_ort(export_path, feed)
            
            # Benchmark PyTorch
            pt_times = []
            with torch.no_grad():
                for _ in range(5):
                    model(*args)  # warmup
                for _ in range(20):
                    t0 = time.time()
                    model(*args)
                    pt_times.append((time.time() - t0) * 1000)
            
            pt_mean = float(np.mean(pt_times))
            speedup = pt_mean / onnx_bench['mean_ms']
            
            print(f"\n  📊 {proc_name} Benchmark:")
            print(f"    PyTorch: {pt_mean:.1f} ms")
            print(f"    ONNX:    {onnx_bench['mean_ms']:.1f} ms")
            print(f"    Speedup: {speedup:.2f}x")
            
            results[proc_name] = {
                'export': True, 'size_mb': size_mb,
                'pytorch_ms': pt_mean,
                'onnx_ms': onnx_bench['mean_ms'],
                'speedup': speedup,
            }
        except Exception as e:
            print(f"  ❌ Export failed: {e}")
            traceback.print_exc()
            results[proc_name] = {'export': False, 'error': str(e)}
    
    # ---- Full Pipeline PyTorch Baseline ----
    print(f"\n{'='*60}")
    print("Full Pipeline PyTorch Baseline (5 texts x 10 runs)...")
    
    texts = [
        "Apple is planning to open a new AI research lab in Taipei by 2027.",
        "The semiconductor industry faces supply chain challenges.",
        "NVIDIA announced a partnership with TSMC for next-gen AI chips.",
        "Samsung Electronics reported record quarterly revenue in Q3.",
        "Intel is investing $20 billion in new chip factories in Ohio.",
    ]
    
    # Warmup
    for _ in range(3):
        nlp(texts[0])
    
    pt_times = []
    for _ in range(10):
        for text in texts:
            t0 = time.time()
            nlp(text)
            pt_times.append((time.time() - t0) * 1000)
    
    results['pipeline_pytorch_5texts'] = {
        'mean_ms': float(np.mean(pt_times)),
        'std_ms': float(np.std(pt_times)),
        'total_runs': len(pt_times),
    }
    print(f"  Mean: {np.mean(pt_times):.1f} ± {np.std(pt_times):.1f} ms per text")
    
    # Save
    with open("/mnt/nvme/stanza-npu-test/benchmarks/plan_a_onnx.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    for name, r in results.items():
        if r.get('export'):
            print(f"  ✅ {name}: ONNX {r['speedup']:.2f}x (PT {r['pytorch_ms']:.1f}ms → ONNX {r['onnx_ms']:.1f}ms)")
        elif 'mean_ms' in r:
            print(f"  📊 {name}: {r['mean_ms']:.1f}ms avg")
        else:
            print(f"  ❌ {name}: {r.get('error', 'export failed')[:60]}")


if __name__ == "__main__":
    main()
