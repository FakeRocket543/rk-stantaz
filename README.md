# Stanza NPU Test - RK3588S

ONNX + RKNN acceleration experiments for Stanza NLP on NanoPi M6 (RK3588S).

## Results Summary

### CPU ONNX Runtime (✅ Winner)
- CharLM fwd/bwd subgraph: **6.7x** (225ms → 36ms)
- NER core LSTM subgraph: **15x** (59ms → 4ms)
- POS core LSTM subgraph: **9x** (49ms → 5ms)
- Dep core LSTM subgraph: **5.5x** (186ms → 34ms)
- NER full pipeline (CharLM only): **4x** (1925ms → 475ms)

### RK3588S NPU (❌ No advantage for LSTM)
- CharLM LSTM on NPU: **slower** than CPU ONNX Runtime
- seq=64: NPU 53ms vs CPU ORT 46ms
- NPU optimized for CNN/transformer parallel ops; LSTM sequential dependency limits NPU utilization

### RKNN Setup Notes
- Driver: rknpu 0.9.8 (DRM-based, /dev/dri/renderD129)
- Runtime: librknnrt 2.3.0
- Toolkit: rknn-toolkit2 2.3.2 + rknn-toolkit-lite2 2.3.2
- Permissions: user must be in `render` group, use `sg render -c "..."` or sudo
- NPU confirmed functional: exLSTM op dispatches to NPU cores
- LSTM not bottlenecked by compute → NPU parallelism doesn't help

## Key Files
- `scripts/charlm_onnx_v2.py` — CharLM ONNX export + patch (verified 4x NER speedup)
- `scripts/full_charlm_bench.py` — Full NER + Dep CharLM benchmark
- `scripts/monkey_patch_pipeline.py` — Core LSTM ONNX patches
- `onnx/` — Exported models (gitignored, 1.1GB)
