#!/usr/bin/env python3
"""
Plan A v4: Hook into Stanza pipeline, capture real tensor inputs, export ONNX, benchmark.
Also runs Plan B (RKNN) on the exported ONNX models.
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
RKNN_DIR = "/mnt/nvme/stanza-npu-test/rknn"

def main():
    import stanza
    
    os.makedirs(EXPORT_DIR, exist_ok=True)
    os.makedirs(RKNN_DIR, exist_ok=True)
    results = {}
    
    # Load pipeline
    print("Loading Stanza EN pipeline...")
    nlp = stanza.Pipeline('en', processors='tokenize,pos,lemma,ner', verbose=False, use_gpu=False)
    print("Pipeline loaded.\n")
    
    # Model info
    for name in ['ner', 'pos']:
        proc = nlp.processors.get(name)
        if not proc:
            continue
        trainer = getattr(proc, '_trainer', None) or getattr(proc, '_model', None)
        model = trainer.model if hasattr(trainer, 'model') else trainer
        params = sum(p.numel() for p in model.parameters())
        print(f"  {name}: {type(model).__name__}, {params:,} params")
    
    # ---- Capture inputs via forward hooks ----
    print("\n--- Capturing real inputs via hooks ---")
    captured = {}
    
    def make_hook(name):
        def hook(module, inputs):
            tensors = []
            for inp in inputs:
                if isinstance(inp, torch.Tensor):
                    tensors.append(inp.clone())
                elif isinstance(inp, (list, tuple)):
                    for item in inp:
                        if isinstance(item, torch.Tensor):
                            tensors.append(item.clone())
            captured[name] = tensors
        return hook
    
    hooks = []
    for name in ['ner', 'pos']:
        proc = nlp.processors.get(name)
        if proc:
            trainer = getattr(proc, '_trainer', None) or getattr(proc, '_model', None)
            model = trainer.model if hasattr(trainer, 'model') else trainer
            hooks.append(model.register_forward_pre_hook(make_hook(name)))
    
    test_text = "Apple is planning to open a new AI research lab in Taipei by 2027."
    doc = nlp(test_text)
    
    for h in hooks:
        h.remove()
    
    print(f"Captured inputs for: {list(captured.keys())}")
    for name, tensors in captured.items():
        print(f"  {name}: {len(tensors)} tensors")
        for i, t in enumerate(tensors):
            print(f"    [{i}]: {t.shape} {t.dtype}")
    
    # ---- Try ONNX Export with captured inputs ----
    for proc_name in ['ner', 'pos']:
        if proc_name not in captured or len(captured[proc_name]) == 0:
            print(f"\n  ⏭️  {proc_name}: no tensors captured, skip")
            continue
        
        print(f"\n{'='*60}")
        print(f"ONNX Export: {proc_name}")
        
        proc = nlp.processors.get(proc_name)
        trainer = getattr(proc, '_trainer', None) or getattr(proc, '_model', None)
        model = trainer.model if hasattr(trainer, 'model') else trainer
        model.eval()
        
        tensors = captured[proc_name]
        export_path = f"{EXPORT_DIR}/{proc_name}_en.onnx"
        
        # Try different input combinations
        export_ok = False
        
        # Attempt 1: All tensors as separate inputs
        try:
            input_tuple = tuple(tensors)
            torch.onnx.export(
                model, input_tuple, export_path,
                input_names=[f"input_{i}" for i in range(len(tensors))],
                output_names=["output"],
                opset_version=17,
                do_constant_folding=True,
            )
            export_ok = True
            print(f"  ✅ Method 1 (all tensors): {os.path.getsize(export_path)/1024/1024:.1f} MB")
        except Exception as e:
            print(f"  ❌ Method 1: {str(e)[:100]}")
        
        # Attempt 2: Only the first tensor (main input)
        if not export_ok:
            try:
                torch.onnx.export(
                    model, tensors[0], export_path,
                    input_names=["input"],
                    output_names=["output"],
                    opset_version=17,
                    do_constant_folding=True,
                )
                export_ok = True
                print(f"  ✅ Method 2 (first tensor only): {os.path.getsize(export_path)/1024/1024:.1f} MB")
            except Exception as e:
                print(f"  ❌ Method 2: {str(e)[:100]}")
        
        # Attempt 3: torch.jit.trace then export
        if not export_ok:
            try:
                input_tuple = tuple(tensors)
                traced = torch.jit.trace(model, input_tuple)
                traced.save(export_path.replace('.onnx', '.pt'))
                
                torch.onnx.export(
                    traced, input_tuple, export_path,
                    input_names=[f"input_{i}" for i in range(len(tensors))],
                    output_names=["output"],
                    opset_version=17,
                    do_constant_folding=True,
                )
                export_ok = True
                print(f"  ✅ Method 3 (jit.trace → ONNX): {os.path.getsize(export_path)/1024/1024:.1f} MB")
            except Exception as e:
                print(f"  ❌ Method 3: {str(e)[:100]}")
        
        if export_ok:
            size_mb = os.path.getsize(export_path) / 1024 / 1024
            
            # ONNX benchmark
            try:
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.intra_op_num_threads = 4
                opts.inter_op_num_threads = 2
                session = ort.InferenceSession(export_path, opts, providers=["CPUExecutionProvider"])
                
                feed = {inp.name: t.numpy() for inp, t in zip(session.get_inputs(), tensors[:len(session.get_inputs())])}
                
                # Warmup
                for _ in range(5):
                    session.run(None, feed)
                
                onnx_times = []
                for _ in range(20):
                    t0 = time.time()
                    session.run(None, feed)
                    onnx_times.append((time.time() - t0) * 1000)
                
                onnx_mean = float(np.mean(onnx_times))
                print(f"  ONNX Runtime: {onnx_mean:.1f} ± {np.std(onnx_times):.1f} ms")
            except Exception as e:
                print(f"  ONNX Runtime benchmark failed: {e}")
                onnx_mean = None
            
            # PyTorch benchmark
            pt_times = []
            with torch.no_grad():
                for _ in range(5):
                    model(*tensors)
                for _ in range(20):
                    t0 = time.time()
                    model(*tensors)
                    pt_times.append((time.time() - t0) * 1000)
            
            pt_mean = float(np.mean(pt_times))
            print(f"  PyTorch: {pt_mean:.1f} ± {np.std(pt_times):.1f} ms")
            
            speedup = pt_mean / onnx_mean if onnx_mean else 0
            print(f"  Speedup: {speedup:.2f}x")
            
            results[proc_name] = {
                'export': True, 'size_mb': size_mb,
                'pytorch_ms': pt_mean, 'onnx_ms': onnx_mean,
                'speedup': speedup,
            }
        else:
            results[proc_name] = {'export': False}
    
    # ---- Plan B: RKNN NPU Test ----
    print(f"\n{'='*60}")
    print("Plan B: RKNN NPU Compatibility Test")
    
    try:
        from rknn.api import RKNN
        
        for onnx_file in [f"{EXPORT_DIR}/ner_en.onnx", f"{EXPORT_DIR}/pos_en.onnx"]:
            if not os.path.exists(onnx_file):
                print(f"  ⏭️  {os.path.basename(onnx_file)}: not exported, skip")
                continue
            
            model_name = os.path.basename(onnx_file).replace('.onnx', '')
            rknn_path = f"{RKNN_DIR}/{model_name}.rknn"
            
            print(f"\n  Testing: {model_name}")
            rknn = RKNN()
            rknn.config(target_platform='rk3588')
            
            ret = rknn.load_onnx(model=onnx_file)
            if ret != 0:
                print(f"    ❌ load_onnx failed ({ret})")
                results[f'rknn_{model_name}'] = {'status': 'fail', 'step': 'load', 'ret': ret}
                rknn.release()
                continue
            print(f"    ✅ load_onnx")
            
            ret = rknn.build(do_quantization=False)
            if ret != 0:
                print(f"    ❌ build failed ({ret})")
                results[f'rknn_{model_name}'] = {'status': 'fail', 'step': 'build', 'ret': ret}
                rknn.release()
                continue
            print(f"    ✅ build")
            
            ret = rknn.export_rknn(rknn_path)
            if ret == 0:
                print(f"    ✅ export: {os.path.getsize(rknn_path)/1024:.1f} KB")
                
                # Runtime test
                ret = rknn.init_runtime(target=None)
                if ret == 0:
                    print(f"    ✅ runtime init")
                    
                    # Use the captured tensors as input
                    inp_name = model_name.split('_')[0]  # 'ner' or 'pos'
                    if inp_name in captured:
                        test_inp = captured[inp_name][0].numpy().astype(np.float32)
                        
                        rknn_times = []
                        for _ in range(10):
                            t0 = time.time()
                            rknn.inference(inputs=[test_inp])
                            rknn_times.append((time.time() - t0) * 1000)
                        
                        rknn_mean = float(np.mean(rknn_times))
                        print(f"    RKNN inference: {rknn_mean:.1f} ms")
                        
                        if inp_name in results and results[inp_name].get('pytorch_ms'):
                            pt_ms = results[inp_name]['pytorch_ms']
                            print(f"    vs PyTorch: {pt_ms/rknn_mean:.2f}x speedup")
                        
                        results[f'rknn_{model_name}'] = {
                            'status': 'success', 'rknn_ms': rknn_mean,
                        }
                    else:
                        results[f'rknn_{model_name}'] = {'status': 'success', 'note': 'no benchmark input'}
                else:
                    print(f"    ❌ runtime init failed ({ret})")
                    results[f'rknn_{model_name}'] = {'status': 'fail', 'step': 'runtime', 'ret': ret}
            else:
                print(f"    ❌ export failed ({ret})")
                results[f'rknn_{model_name}'] = {'status': 'fail', 'step': 'export', 'ret': ret}
            
            rknn.release()
    
    except ImportError:
        print("  ❌ rknn-toolkit2 not available")
        results['rknn'] = {'status': 'skip', 'reason': 'not installed'}
    except Exception as e:
        print(f"  ❌ RKNN error: {e}")
        traceback.print_exc()
        results['rknn'] = {'status': 'error', 'message': str(e)}
    
    # ---- Simple LSTM RKNN test if main models failed ----
    if not any(k.startswith('rknn_') and v.get('status') == 'success' for k, v in results.items()):
        print(f"\n  --- Fallback: test basic LSTM on RKNN ---")
        try:
            from rknn.api import RKNN
            
            # Create a minimal LSTM model
            import torch.nn as nn
            lstm = nn.LSTM(100, 256, bidirectional=True, batch_first=True)
            lstm.eval()
            dummy = torch.randn(1, 5, 100)
            
            lstm_onnx = f"{RKNN_DIR}/test_lstm.onnx"
            lstm_rknn = f"{RKNN_DIR}/test_lstm.rknn"
            
            torch.onnx.export(lstm, dummy, lstm_onnx, opset_version=17,
                              input_names=["input"], output_names=["out", "h", "c"])
            
            rknn = RKNN()
            rknn.config(target_platform='rk3588')
            ret = rknn.load_onnx(model=lstm_onnx)
            if ret == 0:
                print(f"    ✅ LSTM load_onnx")
                ret = rknn.build(do_quantization=False)
                if ret == 0:
                    print(f"    ✅ LSTM build — BiLSTM ops supported on NPU!")
                    results['rknn_lstm_test'] = {'status': 'build_ok'}
                else:
                    print(f"    ❌ LSTM build failed — BiLSTM ops NOT supported on NPU")
                    results['rknn_lstm_test'] = {'status': 'build_fail', 'ret': ret}
            else:
                print(f"    ❌ LSTM load failed")
                results['rknn_lstm_test'] = {'status': 'load_fail', 'ret': ret}
            rknn.release()
        except Exception as e:
            print(f"    ❌ LSTM test error: {e}")
            results['rknn_lstm_test'] = {'status': 'error', 'message': str(e)}
    
    # ---- Plan C: Full pipeline timing ----
    print(f"\n{'='*60}")
    print("Plan C: Full Pipeline PyTorch Baseline")
    
    texts = [
        "Apple is planning to open a new AI research lab in Taipei by 2027.",
        "The semiconductor industry faces supply chain challenges.",
        "NVIDIA announced a partnership with TSMC for next-gen AI chips.",
        "Samsung Electronics reported record quarterly revenue.",
        "Intel is investing $20 billion in new chip factories.",
    ]
    
    for _ in range(3):
        nlp(texts[0])
    
    pt_times = []
    for _ in range(10):
        for text in texts:
            t0 = time.time()
            nlp(text)
            pt_times.append((time.time() - t0) * 1000)
    
    results['pipeline_pytorch'] = {
        'mean_ms': float(np.mean(pt_times)),
        'std_ms': float(np.std(pt_times)),
    }
    print(f"  Mean: {np.mean(pt_times):.1f} ± {np.std(pt_times):.1f} ms")
    
    # Save all results
    with open("/mnt/nvme/stanza-npu-test/benchmarks/all_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    # Summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    for name, r in results.items():
        if r.get('export'):
            s = r.get('speedup', 0)
            print(f"  ✅ {name}: ONNX {s:.2f}x (PT {r.get('pytorch_ms',0):.1f}ms → ONNX {r.get('onnx_ms',0):.1f}ms)")
        elif r.get('status') == 'success':
            print(f"  🔧 {name}: RKNN {r.get('rknn_ms',0):.1f}ms")
        elif r.get('status') == 'build_ok':
            print(f"  ✅ {name}: RKNN build OK")
        elif r.get('status', '').endswith('_fail'):
            print(f"  ❌ {name}: RKNN {r['status']}")
        elif 'mean_ms' in r:
            print(f"  📊 {name}: {r['mean_ms']:.1f}ms")
        else:
            print(f"  {'✅' if r.get('export') else '❌'} {name}")


if __name__ == "__main__":
    main()
