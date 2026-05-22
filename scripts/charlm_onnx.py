#!/usr/bin/env python3
"""
CharLM ONNX Monkey-Patch + Pipeline Benchmark
Strategy: Patch CharacterLanguageModel.forward to use ONNX.
Real call signature: forward(chars, charlens, hidden=None)
  chars: (batch, total_chars) padded char IDs
  charlens: list/tuple of ints
  Returns: (output, hidden, decoded)
"""
import os, time, json
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort

EXPORT_DIR = "/mnt/nvme/stanza-npu-test/onnx"
BENCH_DIR = "/mnt/nvme/stanza-npu-test/benchmarks"

MAX_SEQ = 60  # max chars per batch (padded)


def bench_fn(fn, warmup=5, runs=20):
    for _ in range(warmup): fn()
    times = []
    for _ in range(runs):
        t0 = time.time(); fn(); times.append((time.time() - t0) * 1000)
    return {"mean": float(np.mean(times)), "std": float(np.std(times))}


def make_ort(path, threads=4):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 2
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def main():
    import stanza

    print("Loading Stanza NER pipeline...")
    nlp = stanza.Pipeline("en", processors="tokenize,pos,lemma,ner", verbose=False, use_gpu=False)
    ner_model = nlp.processors["ner"]._trainer.model
    ner_model.eval()

    charmodel_fwd = ner_model.charmodel_forward
    charmodel_bwd = ner_model.charmodel_backward
    charmodel_fwd.eval()
    charmodel_bwd.eval()

    # Export CharLM core (char_emb → LSTM → output)
    # Both fwd and bwd share same architecture (948 vocab, 100→1024, 1 layer)
    
    class CharLMCore(nn.Module):
        def __init__(self, charmodel):
            super().__init__()
            self.char_emb = charmodel.char_emb
            self.lstm = charmodel.charlstm.lstm
            self.drop = nn.Dropout(0.0)

        def forward(self, chars):
            embs = self.char_emb(chars)
            out, _ = self.lstm(self.drop(embs))
            return out

    core_fwd = CharLMCore(charmodel_fwd)
    core_fwd.eval()

    dummy = torch.randint(0, 948, (1, 15))
    with torch.no_grad():
        ref = core_fwd(dummy)
    print(f"  CharLM: {dummy.shape} → {ref.shape}")

    onnx_path = os.path.join(EXPORT_DIR, "charlm_core.onnx")
    print("Exporting CharLM ONNX...")
    torch.onnx.export(
        core_fwd, dummy, onnx_path,
        input_names=["chars"], output_names=["hidden"],
        dynamic_axes={"chars": {0: "batch", 1: "seq"},
                      "hidden": {0: "batch", 1: "seq"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    sz = os.path.getsize(onnx_path) / 1024 / 1024
    print(f"  ONNX: {sz:.1f} MB ✓")

    # Subgraph benchmark
    sess = make_ort(onnx_path)
    dummy_big = torch.randint(0, 948, (1, 48))
    pt_r = bench_fn(lambda: core_fwd(dummy_big))
    ort_r = bench_fn(lambda: sess.run(None, {"chars": dummy_big.numpy().astype(np.int64)}))
    spd = pt_r["mean"] / ort_r["mean"]
    print(f"\n  Subgraph ({dummy_big.shape[1]} chars):")
    print(f"  PT: {pt_r['mean']:.1f}ms → ONNX: {ort_r['mean']:.1f}ms ({spd:.2f}x)")

    # =============================================================
    # Monkey-patch both CharLM forward + backward
    # =============================================================
    print("\n=== Monkey-patching CharLM ===")

    _orig_fwd = type(charmodel_fwd).forward
    _sess = sess

    def patched_charlm_forward(self, chars, charlens, hidden=None):
        """ONNX-accelerated CharLM forward"""
        with torch.no_grad():
            B, S = chars.shape
            # Pad to multiple if needed
            np_in = chars.detach().cpu().numpy().astype(np.int64)
            out = _sess.run(None, {"chars": np_in})[0]
            out_t = torch.from_numpy(out).to(chars.device)
            # Decoder (needed for compat, but result is mostly unused)
            decoded = self.decoder(self.dropout(out_t))
            return out_t, hidden, decoded

    # Patch both forward and backward charmodels
    type(charmodel_fwd).forward = patched_charlm_forward
    type(charmodel_bwd).forward = patched_charlm_forward
    print("  Patched ✓")

    # Verify
    print("  Verifying...")
    doc = nlp("Apple is planning to open a new research lab in Taipei.")
    ents = [f"{e.text} ({e.type})" for e in doc.ents]
    print(f"  NER entities: {ents}")

    if not ents:
        print("  WARNING: No entities detected! Restoring...")
        type(charmodel_fwd).forward = _orig_fwd
        type(charmodel_bwd).forward = _orig_fwd
        return

    # =============================================================
    # Pipeline benchmark
    # =============================================================
    texts = [
        "Apple is planning to open a new AI research lab in Taipei by 2027.",
        "The semiconductor industry faces supply chain challenges.",
        "NVIDIA announced a partnership with TSMC for next-gen AI chips.",
        "Samsung Electronics reported record quarterly revenue.",
        "Intel is investing 20 billion in new chip factories in Ohio.",
    ]

    # Baseline (restore first)
    type(charmodel_fwd).forward = _orig_fwd
    type(charmodel_bwd).forward = _orig_fwd

    print("\n=== Baseline NER Pipeline ===")
    for _ in range(2): nlp(texts[0])
    base_r = bench_fn(lambda: [nlp(t) for t in texts[:3]], warmup=2, runs=5)
    base_per = base_r["mean"] / 3
    print(f"  Baseline: {base_per:.0f} ms/text")

    # Patched
    type(charmodel_fwd).forward = patched_charlm_forward
    type(charmodel_bwd).forward = patched_charlm_forward

    print("\n=== ONNX-patched NER Pipeline ===")
    for _ in range(2): nlp(texts[0])
    patch_r = bench_fn(lambda: [nlp(t) for t in texts[:3]], warmup=2, runs=5)
    patch_per = patch_r["mean"] / 3
    print(f"  Patched: {patch_per:.0f} ms/text")
    print(f"  Speedup: {base_per / patch_per:.2f}x")

    # Also try with CharLM + core LSTM both patched
    # (from previous benchmarks, core LSTM is also accelerated)
    
    # Restore
    type(charmodel_fwd).forward = _orig_fwd
    type(charmodel_bwd).forward = _orig_fwd

    # Save
    results = {
        "charlm_subgraph": {"pt_ms": pt_r["mean"], "onnx_ms": ort_r["mean"], "speedup": spd, "mb": sz},
        "pipeline_baseline_ms": base_per,
        "pipeline_patched_ms": patch_per,
        "pipeline_speedup": base_per / patch_per,
    }
    with open(os.path.join(BENCH_DIR, "charlm_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"  CharLM subgraph: {pt_r['mean']:.1f}ms → {ort_r['mean']:.1f}ms ({spd:.2f}x)")
    print(f"  NER pipeline:    {base_per:.0f}ms → {patch_per:.0f}ms ({base_per/patch_per:.2f}x)")
    print(f"  Saved to {BENCH_DIR}/charlm_results.json")


if __name__ == "__main__":
    main()
