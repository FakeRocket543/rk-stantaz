#!/usr/bin/env python3
"""
Full CharLM ONNX: NER + Dep pipelines.
Uses instance-level monkey-patching (not class-level) so each
CharacterLanguageModel gets its own ONNX session.
"""
import os, time, json, types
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
        return self.lstm(self.drop(self.char_emb(chars)))[0]


def export_charlm(charmodel, name):
    core = CharLMCore(charmodel); core.eval()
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
    return path, make_ort(path)


def patch_charlm_instance(charmodel, sess):
    """Instance-level patch: bind ONNX session to this specific charmodel."""
    orig_forward = type(charmodel).forward

    def patched_forward(self, chars, charlens, hidden=None):
        with torch.no_grad():
            np_in = chars.detach().cpu().numpy().astype(np.int64)
            out = sess.run(None, {"chars": np_in})[0]
            out_t = torch.from_numpy(out).to(chars.device)
            decoded = self.decoder(self.dropout(out_t))
            return out_t, hidden, decoded

    charmodel.forward = types.MethodType(patched_forward, charmodel)
    return orig_forward


def main():
    import stanza

    print("Loading Stanza pipelines...")
    nlp_ner = stanza.Pipeline("en", processors="tokenize,pos,lemma,ner", verbose=False, use_gpu=False)
    nlp_dep = stanza.Pipeline("en", processors="tokenize,pos,lemma,depparse", verbose=False, use_gpu=False)

    # Collect all charmodels that need patching
    models_ner = {
        "pos": nlp_ner.processors["pos"]._trainer.model,
        "ner": nlp_ner.processors["ner"]._trainer.model,
    }
    models_dep = {
        "pos": nlp_dep.processors["pos"]._trainer.model,
        "dep": nlp_dep.processors["depparse"]._trainer.model,
    }

    # =============================================================
    # STEP 1: Export ONNX for all charmodels
    # =============================================================
    print(f"\n{'='*60}")
    print("STEP 1: Export CharLM → ONNX")
    print(f"{'='*60}")

    sessions = {}
    for pipeline_tag, models in [("ner", models_ner), ("dep", models_dep)]:
        for model_tag, model in models.items():
            for direction in ["forward", "backward"]:
                cm = getattr(model, f"charmodel_{direction}")
                key = f"{pipeline_tag}_{model_tag}_{direction}"
                _, sess = export_charlm(cm, f"charlm_{key}")
                sessions[key] = (cm, sess)

    # =============================================================
    # STEP 2: Instance-level monkey-patch
    # =============================================================
    print(f"\n{'='*60}")
    print("STEP 2: Instance-level monkey-patch")
    print(f"{'='*60}")

    originals = {}
    for key, (cm, sess) in sessions.items():
        orig = patch_charlm_instance(cm, sess)
        originals[key] = (cm, orig)
    print(f"  Patched {len(sessions)} charmodels ✓")

    # =============================================================
    # STEP 3: Verify correctness
    # =============================================================
    print(f"\n{'='*60}")
    print("STEP 3: Verify correctness")
    print(f"{'='*60}")

    test_texts = [
        "Apple is planning to open a new research lab in Taipei.",
        "NVIDIA announced a partnership with TSMC for next-gen AI chips.",
        "Barack Obama was born in Honolulu, Hawaii.",
    ]

    print("\n  NER pipeline:")
    for t in test_texts:
        doc = nlp_ner(t)
        ents = [(e.text, e.type) for e in doc.ents]
        print(f"    {t[:55]}...")
        print(f"      → {ents}")

    print("\n  Dep pipeline:")
    for t in test_texts[:2]:
        doc = nlp_dep(t)
        words = [(w.text, w.deprel) for w in doc.sentences[0].words[:6]]
        print(f"    {t[:55]}...")
        print(f"      → {words}")

    # =============================================================
    # STEP 4: Benchmark
    # =============================================================
    texts = [
        "Apple is planning to open a new AI research lab in Taipei by 2027.",
        "The semiconductor industry faces supply chain challenges.",
        "NVIDIA announced a partnership with TSMC for next-gen AI chips.",
    ]

    # --- Restore for baseline ---
    for key, (cm, orig) in originals.items():
        cm.forward = types.MethodType(orig, cm)

    print(f"\n{'='*60}")
    print("BASELINE (PyTorch)")
    print(f"{'='*60}")
    for _ in range(3): nlp_ner(texts[0]); nlp_dep(texts[0])

    ner_base = bench_fn(lambda: [nlp_ner(t) for t in texts], warmup=2, runs=5)
    dep_base = bench_fn(lambda: [nlp_dep(t) for t in texts], warmup=2, runs=5)
    ner_b = ner_base["mean"] / len(texts)
    dep_b = dep_base["mean"] / len(texts)
    print(f"  NER: {ner_b:.0f} ms/text")
    print(f"  Dep: {dep_b:.0f} ms/text")

    # --- Re-patch ---
    for key, (cm, sess) in sessions.items():
        patch_charlm_instance(cm, sess)

    print(f"\n{'='*60}")
    print("PATCHED (CharLM ONNX)")
    print(f"{'='*60}")
    for _ in range(3): nlp_ner(texts[0]); nlp_dep(texts[0])

    ner_patch = bench_fn(lambda: [nlp_ner(t) for t in texts], warmup=2, runs=5)
    dep_patch = bench_fn(lambda: [nlp_dep(t) for t in texts], warmup=2, runs=5)
    ner_p = ner_patch["mean"] / len(texts)
    dep_p = dep_patch["mean"] / len(texts)
    print(f"  NER: {ner_p:.0f} ms/text ({ner_b/ner_p:.2f}x)")
    print(f"  Dep: {dep_p:.0f} ms/text ({dep_b/dep_p:.2f}x)")

    # --- Restore ---
    for key, (cm, orig) in originals.items():
        cm.forward = types.MethodType(orig, cm)

    # Save
    results = {
        "baseline": {"ner_ms_per_text": ner_b, "dep_ms_per_text": dep_b},
        "charlm_onnx": {"ner_ms_per_text": ner_p, "dep_ms_per_text": dep_p},
        "speedup": {"ner": round(ner_b/ner_p, 2), "dep": round(dep_b/dep_p, 2)},
    }
    out_path = os.path.join(BENCH_DIR, "full_charlm_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    print(f"  NER: {ner_b:.0f}ms → {ner_p:.0f}ms ({ner_b/ner_p:.2f}x)")
    print(f"  Dep: {dep_b:.0f}ms → {dep_p:.0f}ms ({dep_b/dep_p:.2f}x)")
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()
