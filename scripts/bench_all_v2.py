#!/usr/bin/env python3
"""
Plan A+B v5: Subgraph extraction approach.
- Extract the core BiLSTM+FC computation from Stanza NER/POS
- Export just that subgraph to ONNX and RKNN
- Benchmark: PyTorch full model vs PyTorch subgraph vs ONNX subgraph vs RKNN subgraph
"""
import os, time, json, traceback
import numpy as np
import torch
import torch.nn as nn
import torch.onnx
import onnxruntime as ort

EXPORT_DIR = "/mnt/nvme/stanza-npu-test/onnx"
RKNN_DIR = "/mnt/nvme/stanza-npu-test/rknn"
BENCH_DIR = "/mnt/nvme/stanza-npu-test/benchmarks"

for d in [EXPORT_DIR, RKNN_DIR, BENCH_DIR]:
    os.makedirs(d, exist_ok=True)


class CoreNER(nn.Module):
    """Extracted core: word_emb → char_features → BiLSTM → FC → tags"""
    def __init__(self, original_model):
        super().__init__()
        self.word_emb = original_model.word_emb
        self.delta_emb = original_model.delta_emb
        self.input_transform = original_model.input_transform
        self.taggerlstm = original_model.taggerlstm
        self.tag_clfs = original_model.tag_clfs
        self.drop = nn.Dropout(0.0)
        
    def forward(self, word_input, delta_input):
        # Word embeddings
        word_features = self.word_emb(word_input)
        delta_features = self.delta_emb(delta_input)
        combined = torch.cat([word_features, delta_features], dim=-1)
        transformed = self.input_transform(combined)
        
        # BiLSTM
        lstm_out, _ = self.taggerlstm(transformed)
        
        # Classify
        tags = self.tag_clfs[0](lstm_out)
        return tags


class CoreBiLSTM(nn.Module):
    """Minimal wrapper: just the BiLSTM + Linear layers from Stanza."""
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
    
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out)


def benchmark_torch(model, inputs, warmup=5, runs=20):
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(*inputs) if isinstance(inputs, tuple) else model(inputs)
        times = []
        for _ in range(runs):
            t0 = time.time()
            model(*inputs) if isinstance(inputs, tuple) else model(inputs)
            times.append((time.time() - t0) * 1000)
    return {'mean_ms': float(np.mean(times)), 'std_ms': float(np.std(times))}


def benchmark_ort(onnx_path, feed, warmup=5, runs=20):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 2
    session = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
    for _ in range(warmup):
        session.run(None, feed)
    times = []
    for _ in range(runs):
        t0 = time.time()
        session.run(None, feed)
        times.append((time.time() - t0) * 1000)
    return {'mean_ms': float(np.mean(times)), 'std_ms': float(np.std(times))}


def benchmark_rknn(rknn, inputs, warmup=3, runs=10):
    for _ in range(warmup):
        rknn.inference(inputs=inputs)
    times = []
    for _ in range(runs):
        t0 = time.time()
        rknn.inference(inputs=inputs)
        times.append((time.time() - t0) * 1000)
    return {'mean_ms': float(np.mean(times)), 'std_ms': float(np.std(times))}


def main():
    import stanza
    
    results = {}
    
    # Load pipeline
    print("Loading Stanza EN pipeline...")
    nlp = stanza.Pipeline('en', processors='tokenize,pos,lemma,ner', verbose=False, use_gpu=False)
    
    # ---- Extract NER subgraph ----
    print("\n" + "=" * 60)
    print("Extracting NER core subgraph (Embedding → BiLSTM → FC)")
    
    ner_proc = nlp.processors['ner']
    ner_trainer = ner_proc._trainer
    ner_model = ner_trainer.model
    ner_model.eval()
    
    # Get dimensions from model params
    word_emb_dim = ner_model.word_emb.weight.shape[1]  # 100
    delta_emb_dim = ner_model.delta_emb.weight.shape[1]  # 100
    input_dim = word_emb_dim + delta_emb_dim  # 200 (after input_transform)
    
    # Check input_transform
    print(f"  word_emb: {ner_model.word_emb.weight.shape}")
    print(f"  delta_emb: {ner_model.delta_emb.weight.shape}")
    print(f"  input_transform: {ner_model.input_transform.weight.shape}")
    
    # The actual input to LSTM is the transformed embedding
    lstm_input_dim = ner_model.input_transform.weight.shape[1]  # should be 200
    lstm_hidden = ner_model.taggerlstm.lstm.hidden_size  # 256
    num_tags = ner_model.tag_clfs[0].weight.shape[0]  # 77
    
    print(f"  LSTM input: {lstm_input_dim}, hidden: {lstm_hidden}, output tags: {num_tags}")
    
    # Create standalone subgraph model
    # Input: combined_features (after embedding lookup)
    # This avoids the dictionary/list inputs issue
    class NERSubgraph(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.input_transform = original.input_transform
            self.taggerlstm = original.taggerlstm
            self.tag_clfs = nn.ModuleList([original.tag_clfs[0]])
        
        def forward(self, x):
            x = self.input_transform(x)
            x, _ = self.taggerlstm(x)
            return self.tag_clfs[0](x)
    
    sub_model = NERSubgraph(ner_model)
    sub_model.eval()
    
    # Create realistic dummy input (embedded features)
    batch, seq = 1, 15
    dummy_input = torch.randn(batch, seq, lstm_input_dim)
    
    # Verify output shape
    with torch.no_grad():
        test_out = sub_model(dummy_input)
    print(f"  Subgraph output: {test_out.shape}")
    
    # ---- Export to ONNX ----
    onnx_path = f"{EXPORT_DIR}/ner_subgraph.onnx"
    try:
        torch.onnx.export(
            sub_model, dummy_input, onnx_path,
            input_names=["features"],
            output_names=["tags"],
            dynamic_axes={"features": {0: "batch", 1: "seq"}, "tags": {0: "batch", 1: "seq"}},
            opset_version=17,
            do_constant_folding=True,
        )
        onnx_size = os.path.getsize(onnx_path) / 1024 / 1024
        print(f"\n  ✅ ONNX export: {onnx_size:.1f} MB")
    except Exception as e:
        print(f"\n  ❌ ONNX export failed: {e}")
        onnx_path = None
    
    # ---- Benchmark: PyTorch vs ONNX ----
    if onnx_path:
        print("\n  --- Benchmark: PyTorch subgraph vs ONNX ---")
        pt_bench = benchmark_torch(sub_model, dummy_input)
        print(f"  PyTorch: {pt_bench['mean_ms']:.1f} ± {pt_bench['std_ms']:.1f} ms")
        
        ort_bench = benchmark_ort(onnx_path, {"features": dummy_input.numpy()})
        print(f"  ONNX:    {ort_bench['mean_ms']:.1f} ± {ort_bench['std_ms']:.1f} ms")
        
        speedup = pt_bench['mean_ms'] / ort_bench['mean_ms']
        print(f"  ONNX speedup: {speedup:.2f}x")
        
        results['ner_subgraph_onnx'] = {
            'pytorch_ms': pt_bench['mean_ms'],
            'onnx_ms': ort_bench['mean_ms'],
            'speedup': speedup,
            'size_mb': onnx_size,
        }
    
    # ---- Export to RKNN ----
    print("\n" + "=" * 60)
    print("Plan B: RKNN NPU Test")
    
    try:
        from rknn.api import RKNN
        
        rknn = RKNN()
        rknn.config(target_platform='rk3588')
        
        if onnx_path and os.path.exists(onnx_path):
            print(f"  Loading ONNX subgraph...")
            ret = rknn.load_onnx(model=onnx_path)
        else:
            print(f"  ❌ No ONNX file to convert")
            ret = -1
        
        if ret == 0:
            print(f"  ✅ load_onnx")
            ret = rknn.build(do_quantization=False)
            if ret == 0:
                print(f"  ✅ build (NPU)")
                rknn_path = f"{RKNN_DIR}/ner_subgraph.rknn"
                rknn.export_rknn(rknn_path)
                print(f"  ✅ export: {os.path.getsize(rknn_path)/1024:.1f} KB")
                
                # Runtime test on NPU
                ret = rknn.init_runtime(target=None)
                if ret == 0:
                    print(f"  ✅ runtime init (NPU)")
                    inp = [dummy_input.numpy().astype(np.float32)]
                    rknn_bench = benchmark_rknn(rknn, inp)
                    print(f"  RKNN NPU: {rknn_bench['mean_ms']:.1f} ± {rknn_bench['std_ms']:.1f} ms")
                    
                    if 'ner_subgraph_onnx' in results:
                        npu_speedup = results['ner_subgraph_onnx']['pytorch_ms'] / rknn_bench['mean_ms']
                        print(f"  NPU vs PyTorch: {npu_speedup:.2f}x")
                        print(f"  NPU vs ONNX CPU: {results['ner_subgraph_onnx']['onnx_ms'] / rknn_bench['mean_ms']:.2f}x")
                        
                        results['ner_subgraph_rknn'] = {
                            'rknn_ms': rknn_bench['mean_ms'],
                            'vs_pytorch': npu_speedup,
                            'vs_onnx_cpu': results['ner_subgraph_onnx']['onnx_ms'] / rknn_bench['mean_ms'],
                        }
                else:
                    print(f"  ❌ runtime failed ({ret})")
                    # Try with quantization
                    print(f"  Retrying with INT8 quantization...")
                    rknn.release()
                    rknn = RKNN()
                    rknn.config(target_platform='rk3588')
                    rknn.load_onnx(model=onnx_path)
                    
                    # Create calibration dataset
                    calib_data = [dummy_input.numpy().astype(np.float32)]
                    import tempfile
                    calib_dir = tempfile.mkdtemp()
                    np.save(f"{calib_dir}/input.npy", calib_data[0])
                    
                    ret = rknn.build(do_quantization=True, dataset=f"{calib_dir}/input.npy")
                    if ret == 0:
                        print(f"  ✅ INT8 build")
                        ret = rknn.init_runtime(target=None)
                        if ret == 0:
                            rknn_bench = benchmark_rknn(rknn, inp)
                            print(f"  RKNN NPU (INT8): {rknn_bench['mean_ms']:.1f} ms")
                            results['ner_subgraph_rknn_int8'] = {'rknn_ms': rknn_bench['mean_ms']}
                        else:
                            print(f"  ❌ INT8 runtime failed ({ret})")
                    else:
                        print(f"  ❌ INT8 build failed ({ret})")
            else:
                print(f"  ❌ build failed ({ret})")
        else:
            print(f"  ❌ load failed ({ret})")
        
        rknn.release()
    
    except ImportError:
        print("  ❌ rknn-toolkit2 not installed")
    except Exception as e:
        print(f"  ❌ RKNN error: {e}")
        traceback.print_exc()
    
    # ---- Also test POS subgraph ----
    print("\n" + "=" * 60)
    print("POS subgraph test")
    
    pos_proc = nlp.processors['pos']
    pos_trainer = pos_proc._trainer
    pos_model = pos_trainer.model
    pos_model.eval()
    
    # POS model structure
    print(f"  taggerlstm: hidden={pos_model.taggerlstm.lstm.hidden_size}")
    
    class POSSubgraph(nn.Module):
        def __init__(self, original):
            super().__init__()
            # Use the tagger LSTM directly
            self.taggerlstm = original.taggerlstm
            self.tag_clfs = nn.ModuleList([original.tag_clfs[0]])
        
        def forward(self, x):
            x, _ = self.taggerlstm(x)
            return self.tag_clfs[0](x)
    
    pos_sub = POSSubgraph(pos_model)
    pos_sub.eval()
    
    # Determine input dim from LSTM
    pos_lstm_input = pos_model.taggerlstm.lstm.weight_ih_l0.shape[1]
    print(f"  POS LSTM input dim: {pos_lstm_input}")
    
    pos_dummy = torch.randn(1, 15, pos_lstm_input)
    with torch.no_grad():
        pos_test = pos_sub(pos_dummy)
    print(f"  POS subgraph output: {pos_test.shape}")
    
    pos_onnx = f"{EXPORT_DIR}/pos_subgraph.onnx"
    try:
        torch.onnx.export(pos_sub, pos_dummy, pos_onnx, opset_version=17,
                          input_names=["features"], output_names=["upos"],
                          dynamic_axes={"features": {0: "batch", 1: "seq"}})
        print(f"  ✅ POS ONNX: {os.path.getsize(pos_onnx)/1024/1024:.1f} MB")
        
        pt_bench = benchmark_torch(pos_sub, pos_dummy)
        ort_bench = benchmark_ort(pos_onnx, {"features": pos_dummy.numpy()})
        speedup = pt_bench['mean_ms'] / ort_bench['mean_ms']
        print(f"  PyTorch: {pt_bench['mean_ms']:.1f}ms | ONNX: {ort_bench['mean_ms']:.1f}ms | {speedup:.2f}x")
        results['pos_subgraph'] = {'pt_ms': pt_bench['mean_ms'], 'onnx_ms': ort_bench['mean_ms'], 'speedup': speedup}
    except Exception as e:
        print(f"  ❌ POS ONNX: {e}")
    
    # ---- Full pipeline baseline ----
    print("\n" + "=" * 60)
    print("Full pipeline baseline (EN, 5 texts x 10 runs)")
    texts = [
        "Apple is planning to open a new AI research lab in Taipei by 2027.",
        "The semiconductor industry faces supply chain challenges.",
        "NVIDIA announced a partnership with TSMC for next-gen AI chips.",
        "Samsung Electronics reported record quarterly revenue.",
        "Intel is investing $20 billion in new chip factories.",
    ]
    for _ in range(3): nlp(texts[0])
    all_times = []
    for _ in range(10):
        for t in texts:
            t0 = time.time()
            nlp(t)
            all_times.append((time.time() - t0) * 1000)
    
    results['pipeline_baseline'] = {
        'mean_ms': float(np.mean(all_times)),
        'std_ms': float(np.std(all_times)),
    }
    print(f"  Mean: {np.mean(all_times):.1f} ± {np.std(all_times):.1f} ms")
    
    # Save
    with open(f"{BENCH_DIR}/all_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    for k, v in results.items():
        if 'speedup' in v:
            print(f"  📊 {k}: PT {v.get('pytorch_ms', v.get('pt_ms',0)):.1f}ms → ONNX {v.get('onnx_ms',0):.1f}ms ({v['speedup']:.2f}x)")
        elif 'rknn_ms' in v:
            print(f"  🔧 {k}: RKNN {v['rknn_ms']:.1f}ms (vs PT {v.get('vs_pytorch','?')}x)")
        elif 'mean_ms' in v:
            print(f"  📊 {k}: {v['mean_ms']:.1f}ms")


if __name__ == "__main__":
    main()
