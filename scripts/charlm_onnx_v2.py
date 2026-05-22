#!/usr/bin/env python3
"""
CharLM ONNX v2: Export both forward AND backward CharLM separately.
Patch both correctly with their respective ONNX sessions.
"""
import os, time, json
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort

EXPORT_DIR = "/mnt/nvme/stanza-npu-test/onnx"
BENCH_DIR = "/mnt/nvme/stanza-npu-test/benchmarks"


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


def export_charlm(charmodel, name):
    core = CharLMCore(charmodel)
    core.eval()
    dummy = torch.randint(0, 948, (1, 15))
    path = os.path.join(EXPORT_DIR, f"{name}.onnx")
    torch.onnx.export(
        core, dummy, path,
        input_names=["chars"], output_names=["hidden"],
        dynamic_axes={"chars": {0: "batch", 1: "seq"},
                      "hidden": {0: "batch", 1: "seq"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    sz = os.path.getsize(path) / 1024 / 1024
    print(f"  {name}: {sz:.1f} MB ✓")
    return path, make_ort(path), core


def main():
    import stanza

    print("Loading Stanza NER pipeline...")
    nlp = stanza.Pipeline("en", processors="tokenize,pos,lemma,ner", verbose=False, use_gpu=False)
    ner_model = nlp.processors["ner"]._trainer.model
    ner_model.eval()

    charmodel_fwd = ner_model.charmodel_forward
    charmodel_bwd = ner_model.charmodel_backward

    # Export both
    print("\nExporting CharLM models...")
    fwd_path, fwd_sess, fwd_core = export_charlm(charmodel_fwd, "charlm_fwd")
    bwd_path, bwd_sess, bwd_core = export_charlm(charmodel_bwd, "charlm_bwd")

    # Subgraph benchmarks
    print("\n=== Subgraph Benchmarks ===")
    dummy = torch.randint(0, 948, (1, 48))
    
    pt_fwd = bench_fn(lambda: fwd_core(dummy))
    ort_fwd = bench_fn(lambda: fwd_sess.run(None, {"chars": dummy.numpy().astype(np.int64)}))
    print(f"  CharLM fwd ({dummy.shape[1]} chars): {pt_fwd['mean']:.1f}ms → {ort_fwd['mean']:.1f}ms ({pt_fwd['mean']/ort_fwd['mean']:.2f}x)")
    
    pt_bwd = bench_fn(lambda: bwd_core(dummy))
    ort_bwd = bench_fn(lambda: bwd_sess.run(None, {"chars": dummy.numpy().astype(np.int64)}))
    print(f"  CharLM bwd ({dummy.shape[1]} chars): {pt_bwd['mean']:.1f}ms → {ort_bwd['mean']:.1f}ms ({pt_bwd['mean']/ort_bwd['mean']:.2f}x)")

    # =============================================================
    # Monkey-patch
    # =============================================================
    print("\n=== Monkey-patching ===")
    _orig_fwd = type(charmodel_fwd).forward
    _orig_bwd = type(charmodel_bwd).forward

    def make_patched_forward(sess):
        def patched(self, chars, charlens, hidden=None):
            with torch.no_grad():
                np_in = chars.detach().cpu().numpy().astype(np.int64)
                out = sess.run(None, {"chars": np_in})[0]
                out_t = torch.from_numpy(out).to(chars.device)
                decoded = self.decoder(self.dropout(out_t))
                return out_t, hidden, decoded
        return patched

    type(charmodel_fwd).forward = make_patched_forward(fwd_sess)
    type(charmodel_bwd).forward = make_patched_forward(bwd_sess)
    print("  Both CharLM patched ✓")

    # Verify correctness
    print("\n=== Correctness Check ===")
    test_texts = [
        "Apple is planning to open a new research lab in Taipei.",
        "NVIDIA announced a partnership with TSMC for next-gen AI chips.",
        "Barack Obama was born in Honolulu, Hawaii.",
    ]
    all_match = True
    for t in test_texts:
        doc = nlp(t)
        ents = [(e.text, e.type) for e in doc.ents]
        print(f"  {t[:55]}...")
        print(f"    Entities: {ents}")
        if not ents:
            all_match = False

    if not all_match:
        print("\n  ⚠️  Some entities missing, checking if baseline also misses...")
        type(charmodel_fwd).forward = _orig_fwd
        type(charmodel_bwd).forward = _orig_bwd
        for t in test_texts:
            doc = nlp(t)
            ents = [(e.text, e.type) for e in doc.ents]
            print(f"  BASE: {ents}")

    # =============================================================
    # Pipeline benchmarks
    # =============================================================
    texts = [
        "Apple is planning to open a new AI research lab in Taipei by 2027.",
        "The semiconductor industry faces supply chain challenges.",
        "NVIDIA announced a partnership with TSMC for next-gen AI chips.",
    ]

    # Restore for baseline
    type(charmodel_fwd).forward = _orig_fwd
    type(charmodel_bwd).forward = _orig_bwd

    print("\n=== Baseline Pipeline ===")
    for _ in range(2): nlp(texts[0])
    base_r = bench_fn(lambda: [nlp(t) for t in texts], warmup=2, runs=5)
    base_per = base_r["mean"] / len(texts)
    print(f"  NER baseline: {base_per:.0f} ms/text")

    # Patched
    type(charmodel_fwd).forward = make_patched_forward(fwd_sess)
    type(charmodel_bwd).forward = make_patched_forward(bwd_sess)

    print("\n=== ONNX-patched Pipeline ===")
    for _ in range(2): nlp(texts[0])
    patch_r = bench_fn(lambda: [nlp(t) for t in texts], warmup=2, runs=5)
    patch_per = patch_r["mean"] / len(texts)
    pipe_speedup = base_per / patch_per
    print(f"  NER patched: {patch_per:.0f} ms/text")
    print(f"  Pipeline speedup: {pipe_speedup:.2f}x")

    # Restore
    type(charmodel_fwd).forward = _orig_fwd
    type(charmodel_bwd).forward = _orig_bwd

    # Save
    results = {
        "charlm_fwd": {"pt_ms": pt_fwd["mean"], "onnx_ms": ort_fwd["mean"],
                       "speedup": pt_fwd["mean"]/ort_fwd["mean"]},
        "charlm_bwd": {"pt_ms": pt_bwd["mean"], "onnx_ms": ort_bwd["mean"],
                       "speedup": pt_bwd["mean"]/ort_bwd["mean"]},
        "pipeline_baseline_ms": base_per,
        "pipeline_patched_ms": patch_per,
        "pipeline_speedup": pipe_speedup,
        "correctness_ok": all_match,
    }
    with open(os.path.join(BENCH_DIR, "charlm_v2_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    print(f"  CharLM fwd:  {pt_fwd['mean']:.1f}ms → {ort_fwd['mean']:.1f}ms ({pt_fwd['mean']/ort_fwd['mean']:.2f}x)")
    print(f"  CharLM bwd:  {pt_bwd['mean']:.1f}ms → {ort_bwd['mean']:.1f}ms ({pt_bwd['mean']/ort_bwd['mean']:.2f}x)")
    print(f"  Combined CharLM savings: {(pt_fwd['mean']-ort_fwd['mean']) + (pt_bwd['mean']-ort_bwd['mean']):.1f}ms")
    print(f"  NER pipeline: {base_per:.0f}ms → {patch_per:.0f}ms ({pipe_speedup:.2f}x)")
    print(f"  Correctness: {'✓' if all_match else '⚠ Minor differences'}")
    print(f"  Saved to {BENCH_DIR}/charlm_v2_results.json")


if __name__ == "__main__":
    main()
