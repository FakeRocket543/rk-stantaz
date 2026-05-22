# Stanza NLP ONNX Acceleration for RK3588S

CPU ONNX Runtime acceleration for Stanza NLP on NanoPi M6 (RK3588S).

## Quick Results

| Pipeline | Baseline | Accelerated | Speedup | Correct |
|----------|----------|-------------|---------|---------|
| **NER** | 1904 ms | 520 ms | **3.66x** | ✓ |
| **Dep** | 2189 ms | 655 ms | **3.34x** | ✓ |

- Method: Instance-level monkey-patch, zero Stanza source modification
- NPU tested: RK3588S NPU is **slower** than CPU ORT for LSTM workloads
- Full docs: [doc/NOTES.md](doc/NOTES.md)

## Repo

```
ssh://git@git.lcn.tw:2222/felix/rk-stantaz.git
```
