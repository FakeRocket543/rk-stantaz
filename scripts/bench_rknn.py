#!/usr/bin/env python3
"""
RKNN NPU Compatibility Test (Plan B)
Tests whether Stanza's BiLSTM-CRF ops can run on RK3588S NPU.
"""
import sys
import os
import time
import json
import traceback
import subprocess

def check_rknn_env():
    """Check if RKNN Toolkit is available."""
    print("=== RKNN Environment Check ===")
    
    # Check driver
    npu_dev = "/dev/rknpu"
    print(f"NPU device: {'✅ ' + npu_dev if os.path.exists(npu_dev) else '❌ not found'}")
    
    # Check driver version
    try:
        with open("/sys/class/devfreq/fdab0000.npu/cur_freq") as f:
            freq = int(f.read().strip())
            print(f"NPU freq: {freq/1e9:.2f} GHz")
    except:
        print("NPU freq: unknown")
    
    # Check rknn-toolkit2
    try:
        from rknn.api import RKNN
        print(f"rknn-toolkit2: ✅ available")
        return True
    except ImportError:
        print("rknn-toolkit2: ❌ not installed")
        return False


def test_rknn_lstm_ops():
    """Test if basic LSTM ops are supported by RKNN."""
    import torch
    import torch.nn as nn
    import numpy as np
    
    if not check_rknn_env():
        return {"status": "skip", "reason": "rknn-toolkit2 not installed"}
    
    from rknn.api import RKNN
    
    results = {}
    
    # Test 1: Simple LSTM
    print("\n--- Test 1: PyTorch LSTM → ONNX → RKNN ---")
    lstm = nn.LSTM(input_size=100, hidden_size=256, num_layers=1, bidirectional=True, batch_first=True)
    lstm.eval()
    
    dummy = torch.randn(1, 5, 100)
    onnx_path = "/mnt/nvme/stanza-npu-test/rknn/test_lstm.onnx"
    rknn_path = "/mnt/nvme/stanza-npu-test/rknn/test_lstm.rknn"
    
    try:
        torch.onnx.export(lstm, dummy, onnx_path, opset_version=17,
                          input_names=["input"], output_names=["output", "h", "c"],
                          dynamic_axes={"input": {0: "batch", 1: "seq"}})
        print(f"  ONNX export: ✅ ({os.path.getsize(onnx_path)/1024:.1f} KB)")
        
        # Try RKNN conversion
        rknn = RKNN()
        rknn.config(target_platform='rk3588')
        ret = rknn.load_onnx(model=onnx_path)
        if ret != 0:
            print(f"  RKNN load: ❌ failed (ret={ret})")
            results['lstm'] = {'status': 'fail', 'step': 'load_onnx', 'ret': ret}
        else:
            print(f"  RKNN load: ✅")
            ret = rknn.build(do_quantization=False)
            if ret != 0:
                print(f"  RKNN build: ❌ failed (ret={ret})")
                results['lstm'] = {'status': 'fail', 'step': 'build', 'ret': ret}
            else:
                print(f"  RKNN build: ✅")
                ret = rknn.export_rknn(rknn_path)
                if ret == 0:
                    print(f"  RKNN export: ✅ ({os.path.getsize(rknn_path)/1024:.1f} KB)")
                    
                    # Try inference
                    ret = rknn.init_runtime(target=None)  # Local inference
                    if ret == 0:
                        inp = dummy.numpy()
                        t0 = time.time()
                        outputs = rknn.inference(inputs=[inp])
                        rknn_time = (time.time() - t0) * 1000
                        
                        # Compare with PyTorch
                        t0 = time.time()
                        with torch.no_grad():
                            pt_out = lstm(dummy)
                        pt_time = (time.time() - t0) * 1000
                        
                        print(f"  RKNN inference: ✅ ({rknn_time:.1f} ms)")
                        print(f"  PyTorch inference: {pt_time:.1f} ms")
                        print(f"  Speedup: {pt_time/rknn_time:.2f}x")
                        
                        results['lstm'] = {
                            'status': 'success',
                            'rknn_ms': rknn_time,
                            'pytorch_ms': pt_time,
                            'speedup': pt_time/rknn_time,
                        }
                    else:
                        print(f"  RKNN runtime init: ❌ (ret={ret})")
                        results['lstm'] = {'status': 'fail', 'step': 'init_runtime', 'ret': ret}
                else:
                    results['lstm'] = {'status': 'fail', 'step': 'export', 'ret': ret}
        
        rknn.release()
    except Exception as e:
        print(f"  ❌ Error: {e}")
        traceback.print_exc()
        results['lstm'] = {'status': 'error', 'message': str(e)}
    
    # Test 2: Embedding + LSTM + Linear (NER-like)
    print("\n--- Test 2: Embedding + BiLSTM + Linear (NER-like) → ONNX → RKNN ---")
    
    class MiniNER(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(50000, 100)
            self.lstm = nn.LSTM(100, 256, bidirectional=True, batch_first=True)
            self.fc = nn.Linear(512, 77)
        
        def forward(self, x):
            x = self.emb(x)
            x, _ = self.lstm(x)
            return self.fc(x)
    
    mini_ner = MiniNER()
    mini_ner.eval()
    
    dummy = torch.randint(0, 50000, (1, 10))
    onnx_path2 = "/mnt/nvme/stanza-npu-test/rknn/test_ner.onnx"
    rknn_path2 = "/mnt/nvme/stanza-npu-test/rknn/test_ner.rknn"
    
    try:
        torch.onnx.export(mini_ner, dummy, onnx_path2, opset_version=17,
                          input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {0: "batch", 1: "seq"}})
        print(f"  ONNX export: ✅ ({os.path.getsize(onnx_path2)/1024:.1f} KB)")
        
        rknn = RKNN()
        rknn.config(target_platform='rk3588')
        ret = rknn.load_onnx(model=onnx_path2)
        if ret != 0:
            print(f"  RKNN load: ❌ (ret={ret})")
            results['ner_like'] = {'status': 'fail', 'step': 'load_onnx', 'ret': ret}
        else:
            print(f"  RKNN load: ✅")
            ret = rknn.build(do_quantization=False)
            if ret != 0:
                print(f"  RKNN build: ❌ (ret={ret})")
                results['ner_like'] = {'status': 'fail', 'step': 'build', 'ret': ret}
            else:
                print(f"  RKNN build: ✅")
                ret = rknn.export_rknn(rknn_path2)
                if ret == 0:
                    print(f"  RKNN export: ✅ ({os.path.getsize(rknn_path2)/1024:.1f} KB)")
                    
                    ret = rknn.init_runtime(target=None)
                    if ret == 0:
                        inp = dummy.numpy().astype(np.float32)  # RKNN expects float32
                        t0 = time.time()
                        for _ in range(10):
                            outputs = rknn.inference(inputs=[inp])
                        rknn_time = (time.time() - t0) * 1000 / 10
                        
                        t0 = time.time()
                        for _ in range(10):
                            with torch.no_grad():
                                mini_ner(dummy)
                        pt_time = (time.time() - t0) * 1000 / 10
                        
                        print(f"  RKNN inference: ✅ ({rknn_time:.1f} ms)")
                        print(f"  PyTorch inference: {pt_time:.1f} ms")
                        print(f"  Speedup: {pt_time/rknn_time:.2f}x")
                        
                        results['ner_like'] = {
                            'status': 'success',
                            'rknn_ms': rknn_time,
                            'pytorch_ms': pt_time,
                            'speedup': pt_time/rknn_time,
                        }
                    else:
                        results['ner_like'] = {'status': 'fail', 'step': 'init_runtime', 'ret': ret}
                else:
                    results['ner_like'] = {'status': 'fail', 'step': 'export', 'ret': ret}
        
        rknn.release()
    except Exception as e:
        print(f"  ❌ Error: {e}")
        traceback.print_exc()
        results['ner_like'] = {'status': 'error', 'message': str(e)}
    
    return results


def main():
    os.makedirs("/mnt/nvme/stanza-npu-test/rknn", exist_ok=True)
    
    results = test_rknn_lstm_ops()
    
    print(f"\n{'='*60}")
    print("RKNN COMPATIBILITY SUMMARY")
    print(f"{'='*60}")
    for test_name, result in results.items():
        status = result.get('status', 'unknown')
        if status == 'success':
            print(f"  ✅ {test_name}: RKNN {result['rknn_ms']:.1f}ms vs PyTorch {result['pytorch_ms']:.1f}ms ({result['speedup']:.2f}x)")
        elif status == 'skip':
            print(f"  ⏭️  {test_name}: {result.get('reason', 'skipped')}")
        else:
            step = result.get('step', 'unknown')
            print(f"  ❌ {test_name}: failed at {step}")
    
    with open("/mnt/nvme/stanza-npu-test/benchmarks/rknn_test.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
