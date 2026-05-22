#!/usr/bin/env python3
"""Quick benchmark: POS only, minimal texts, baseline vs ONNX."""
import os, sys, time, json

sys.path.insert(0, os.path.dirname(__file__))
os.environ["STANZA_RESOURCES_DIR"] = os.path.expanduser("~/.cache/stanza")

import stanza

EXPORT_DIR = "/mnt/nvme/stanza-npu-test/onnx"
BENCH_DIR = "/mnt/nvme/stanza-npu-test/data/benchmarks"
os.makedirs(BENCH_DIR, exist_ok=True)

TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Stanford University is located in California.",
]

# ── Load POS-only pipeline ──
print("Loading POS pipeline...")
nlp = stanza.Pipeline("en", processors="tokenize,pos", verbose=False, use_gpu=False)

# ── Baseline ──
print("Baseline warmup...")
for _ in range(2):
    nlp(TEXTS[0])

print("Baseline benchmark...")
times_base = []
for t in TEXTS:
    t0 = time.perf_counter()
    nlp(t)
    times_base.append(time.perf_counter() - t0)
avg_base = sum(times_base) / len(times_base) * 1000
print(f"  POS baseline: {avg_base:.0f} ms/text")

# ── Patch POS ──
print("Patching POS with ONNX...")
from monkey_patch_pipeline import patch_pos_model

pos_model = nlp.processors["pos"]._trainer.model
pos_model.eval()
patch_pos_model(pos_model, os.path.join(EXPORT_DIR, "pos_core.onnx"))

# ── ONNX warmup ──
print("ONNX warmup...")
try:
    for _ in range(2):
        doc = nlp(TEXTS[0])
        assert len(doc.sentences) > 0
    print("  ONNX warmup OK ✓")
except Exception as e:
    print(f"  ONNX FAILED: {e}")
    pos_model.taggerlstm._use_onnx = False
    print("  Falling back, benchmarking PyTorch only...")
    fallback = True
else:
    fallback = False

# ── ONNX benchmark ──
if not fallback:
    print("ONNX benchmark...")
    times_onnx = []
    for t in TEXTS:
        t0 = time.perf_counter()
        nlp(t)
        times_onnx.append(time.perf_counter() - t0)
    avg_onnx = sum(times_onnx) / len(times_onnx) * 1000
    print(f"  POS ONNX:     {avg_onnx:.0f} ms/text")
    print(f"  Speedup:      {avg_base / avg_onnx:.2f}x")

    # Verify output
    doc = nlp("Apple is planning to open a new research lab in Taipei.")
    tags = [(w.text, w.upos) for w in doc.sentences[0].words[:5]]
    print(f"  Verification: {tags}")

    results = {
        "baseline_ms": avg_base,
        "onnx_ms": avg_onnx,
        "speedup": avg_base / avg_onnx,
        "verified_tags": tags,
    }
else:
    results = {"baseline_ms": avg_base, "onnx_ms": None, "speedup": None, "error": "fallback"}

with open(os.path.join(BENCH_DIR, "quick_pos_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {BENCH_DIR}/quick_pos_results.json")
