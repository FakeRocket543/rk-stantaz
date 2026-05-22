#!/usr/bin/env python3
"""
Plan A: Export Stanza models via their native Trainer class, then ONNX + benchmark.
Plan C: Hybrid pipeline benchmark (tokenizer PyTorch + heavy models ONNX).
"""
import os
import sys
import time
import json
import traceback
import glob
import numpy as np

import torch
import torch.nn as nn
import onnxruntime as ort

STANZA_CACHE = os.path.expanduser("~/.cache/stanza/1.12.0/resources")
EXPORT_DIR = "/mnt/nvme/stanza-npu-test/onnx"

# ============================================================
# Load Stanza models properly via their Trainer classes
# ============================================================

def load_ner_model():
    """Load Stanza EN NER model via Trainer."""
    from stanza.models.ner.trainer import Trainer
    from stanza.models.common.pretrain import Pretrain
    from stanza.models.common.vocab import MultiVocab
    
    pretrain_path = f"{STANZA_CACHE}/en/pretrain/conll17.pt"
    ner_path = f"{STANZA_CACHE}/en/ner/ontonotes-ww-multi_charlm.pt"
    
    # Load pretrain
    pretrain = Pretrain(pretrain_path)
    
    # Load NER model
    trainer = Trainer()
    trainer.load(ner_path, pretrain=pretrain)
    trainer.model.eval()
    
    return trainer.model, trainer.vocab, trainer.args

def load_pos_model():
    """Load Stanza EN POS model via Trainer."""
    from stanza.models.pos.trainer import Trainer as PosTrainer
    from stanza.models.common.pretrain import Pretrain
    
    pretrain_path = f"{STANZA_CACHE}/en/pretrain/conll17.pt"
    pos_path = f"{STANZA_CACHE}/en/pos/combined_charlm.pt"
    
    pretrain = Pretrain(pretrain_path)
    trainer = PosTrainer(pretrain=pretrain)
    trainer.load(pos_path)
    trainer.model.eval()
    
    return trainer.model, trainer.vocab, trainer.args


def try_onnx_export(model, dummy_inputs, export_path, input_names, output_names, dynamic_axes):
    """Try to export a model to ONNX."""
    model.eval()
    try:
        torch.onnx.export(
            model,
            dummy_inputs,
            export_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=17,
            do_constant_folding=True,
        )
        size_mb = os.path.getsize(export_path) / 1024 / 1024
        print(f"  ✅ ONNX exported: {export_path} ({size_mb:.1f} MB)")
        return True, size_mb
    except Exception as e:
        print(f"  ❌ ONNX export failed: {e}")
        return False, 0


def benchmark_onnx(onnx_path, dummy_input, warmup=5, runs=20):
    """Benchmark ONNX Runtime inference."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 2
    
    session = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
    
    # Warmup
    input_name = session.get_inputs()[0].name
    for _ in range(warmup):
        session.run(None, {input_name: dummy_input})
    
    # Benchmark
    times = []
    for _ in range(runs):
        t0 = time.time()
        session.run(None, {input_name: dummy_input})
        times.append((time.time() - t0) * 1000)
    
    return {
        'mean_ms': float(np.mean(times)),
        'std_ms': float(np.std(times)),
        'min_ms': float(np.min(times)),
        'max_ms': float(np.max(times)),
    }


def benchmark_pytorch_model(model, dummy_input, warmup=5, runs=20):
    """Benchmark PyTorch model inference."""
    model.eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            model(*dummy_input) if isinstance(dummy_input, tuple) else model(dummy_input)
    
    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(runs):
            t0 = time.time()
            model(*dummy_input) if isinstance(dummy_input, tuple) else model(dummy_input)
            times.append((time.time() - t0) * 1000)
    
    return {
        'mean_ms': float(np.mean(times)),
        'std_ms': float(np.std(times)),
        'min_ms': float(np.min(times)),
        'max_ms': float(np.max(times)),
    }


def main():
    os.makedirs(EXPORT_DIR, exist_ok=True)
    os.makedirs("/mnt/nvme/stanza-npu-test/benchmarks", exist_ok=True)
    
    results = {}
    
    # ---- NER Model ----
    print("=" * 60)
    print("Loading NER model...")
    try:
        ner_model, ner_vocab, ner_args = load_ner_model()
        print(f"NER model loaded successfully")
        
        # Inspect model structure
        print(f"  Model class: {type(ner_model).__name__}")
        for name, param in list(ner_model.named_parameters())[:10]:
            print(f"    {name}: {param.shape}")
        
        # Try export with a simple forward pass
        # NER model expects processed input from the pipeline
        # Try tracing with a word index tensor
        dummy = torch.randint(0, 10000, (1, 10))
        
        success, size = try_onnx_export(
            ner_model, dummy,
            f"{EXPORT_DIR}/ner_en.onnx",
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch", 1: "seq"}}
        )
        
        if success:
            np_dummy = dummy.numpy().astype(np.int64)
            onnx_bench = benchmark_onnx(f"{EXPORT_DIR}/ner_en.onnx", np_dummy)
            pt_bench = benchmark_pytorch_model(ner_model, dummy)
            
            speedup = pt_bench['mean_ms'] / onnx_bench['mean_ms'] if onnx_bench['mean_ms'] > 0 else 0
            print(f"\n  NER Benchmark:")
            print(f"    PyTorch: {pt_bench['mean_ms']:.1f} ± {pt_bench['std_ms']:.1f} ms")
            print(f"    ONNX:    {onnx_bench['mean_ms']:.1f} ± {onnx_bench['std_ms']:.1f} ms")
            print(f"    Speedup: {speedup:.2f}x")
            
            results['ner'] = {
                'export': True, 'size_mb': size,
                'pytorch': pt_bench, 'onnx': onnx_bench,
                'speedup': speedup
            }
        else:
            results['ner'] = {'export': False}
    except Exception as e:
        print(f"❌ NER failed: {e}")
        traceback.print_exc()
        results['ner'] = {'export': False, 'error': str(e)}
    
    # ---- POS Model ----
    print("\n" + "=" * 60)
    print("Loading POS model...")
    try:
        pos_model, pos_vocab, pos_args = load_pos_model()
        print(f"POS model loaded successfully")
        print(f"  Model class: {type(pos_model).__name__}")
        
        dummy = torch.randint(0, 10000, (1, 10))
        success, size = try_onnx_export(
            pos_model, dummy,
            f"{EXPORT_DIR}/pos_en.onnx",
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch", 1: "seq"}}
        )
        
        if success:
            np_dummy = dummy.numpy().astype(np.int64)
            onnx_bench = benchmark_onnx(f"{EXPORT_DIR}/pos_en.onnx", np_dummy)
            pt_bench = benchmark_pytorch_model(pos_model, dummy)
            
            speedup = pt_bench['mean_ms'] / onnx_bench['mean_ms'] if onnx_bench['mean_ms'] > 0 else 0
            print(f"\n  POS Benchmark:")
            print(f"    PyTorch: {pt_bench['mean_ms']:.1f} ± {pt_bench['std_ms']:.1f} ms")
            print(f"    ONNX:    {onnx_bench['mean_ms']:.1f} ± {onnx_bench['std_ms']:.1f} ms")
            print(f"    Speedup: {speedup:.2f}x")
            
            results['pos'] = {
                'export': True, 'size_mb': size,
                'pytorch': pt_bench, 'onnx': onnx_bench,
                'speedup': speedup
            }
        else:
            results['pos'] = {'export': False}
    except Exception as e:
        print(f"❌ POS failed: {e}")
        traceback.print_exc()
        results['pos'] = {'export': False, 'error': str(e)}
    
    # ---- Full Pipeline Benchmark (Plan C) ----
    print("\n" + "=" * 60)
    print("Full Pipeline Benchmark (PyTorch baseline)...")
    try:
        import stanza
        
        texts = [
            "Apple is planning to open a new AI research lab in Taipei by 2027.",
            "台積電計劃2027年在高雄興建先進封裝廠，投資金額超過一千億元。",
            "The semiconductor industry is facing unprecedented challenges in supply chain management.",
            "NVIDIA announced a new partnership with TSMC to develop next-gen AI chips.",
            "全球晶片短缺問題持續影響汽車和消費電子產業。",
        ]
        
        # PyTorch pipeline
        nlp = stanza.Pipeline('en', processors='tokenize,pos,lemma,ner', verbose=False, use_gpu=False)
        
        # Warmup
        for _ in range(3):
            nlp(texts[0])
        
        # Benchmark per-text
        pt_times = []
        for text in texts:
            t0 = time.time()
            doc = nlp(text)
            pt_times.append((time.time() - t0) * 1000)
        
        print(f"  PyTorch pipeline (EN, 5 texts):")
        print(f"    Mean: {np.mean(pt_times):.1f} ms")
        print(f"    Min/Max: {np.min(pt_times):.1f} / {np.max(pt_times):.1f} ms")
        
        results['pipeline_pytorch'] = {
            'texts': len(texts),
            'mean_ms': float(np.mean(pt_times)),
            'per_text_ms': [float(t) for t in pt_times],
        }
    except Exception as e:
        print(f"❌ Pipeline benchmark failed: {e}")
        traceback.print_exc()
        results['pipeline_pytorch'] = {'error': str(e)}
    
    # ---- Save Results ----
    with open("/mnt/nvme/stanza-npu-test/benchmarks/plan_a_onnx.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    for name, r in results.items():
        if r.get('export', True):
            if 'speedup' in r:
                print(f"  📊 {name}: ONNX {r['speedup']:.2f}x faster (PT {r['pytorch']['mean_ms']:.1f}ms → ONNX {r['onnx']['mean_ms']:.1f}ms)")
            elif 'mean_ms' in r:
                print(f"  📊 {name}: {r['mean_ms']:.1f}ms avg")
            else:
                print(f"  {'✅' if r.get('export') else '❌'} {name}")
        else:
            print(f"  ❌ {name}: export failed")


if __name__ == "__main__":
    main()
