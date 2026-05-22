#!/usr/bin/env python3
"""
Stanza ONNX Monkey-Patch Pipeline
Replaces LSTM+FC core computation with ONNX Runtime inference.

Strategy: Patch at the nn.Module level.
  - NER: Replace taggerlstm's forward with ONNX-based version
  - POS: Replace taggerlstm (HighwayLSTM) forward with ONNX-based version  
  - Depparse: Replace parserlstm (HighwayLSTM) forward with ONNX-based version

The key insight: the PackedLSTM and HighwayLSTM modules take tensor input
and produce tensor output. We can intercept at that boundary.
"""
import os, time, json, gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.rnn as rnn_utils
import onnxruntime as ort

EXPORT_DIR = "/mnt/nvme/stanza-npu-test/onnx"
BENCH_DIR  = "/mnt/nvme/stanza-npu-test/benchmarks"
os.makedirs(BENCH_DIR, exist_ok=True)


def bench_fn(fn, warmup=3, runs=10):
    for _ in range(warmup): fn()
    times = []
    for _ in range(runs):
        t0 = time.time(); fn(); times.append((time.time() - t0) * 1000)
    return {"mean": float(np.mean(times)), "std": float(np.std(times))}


def make_ort_session(path, threads=4):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 2
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


# =====================================================================
# ONNX-BASED REPLACEMENTS
# =====================================================================
class NERLstmONNX(nn.Module):
    """Drop-in replacement for NER's taggerlstm (PackedLSTM).
    Original: pack → LSTM → unpack
    ONNX: pad → input_transform → ONNX → (return flat tensor)
    """
    def __init__(self, orig_taggerlstm, input_transform, fc, onnx_path):
        super().__init__()
        self.orig_lstm = orig_taggerlstm.lstm   # the raw nn.LSTM
        self.input_transform = input_transform
        self.fc = fc
        self.sess = make_ort_session(onnx_path)
        self.hidden_size = orig_taggerlstm.lstm.hidden_size * (2 if orig_taggerlstm.lstm.bidirectional else 1)
        self._use_onnx = True

    def forward(self, x, **kwargs):
        """x: PackedSequence or tensor. Returns tensor (B, S, hidden)"""
        if isinstance(x, rnn_utils.PackedSequence):
            padded, lengths = rnn_utils.pad_packed_sequence(x, batch_first=True)
        else:
            padded = x
            lengths = None

        B, S, _ = padded.shape

        if self._use_onnx:
            np_in = padded.detach().cpu().numpy()
            out = self.sess.run(None, {"features": np_in})[0]
            return torch.from_numpy(out).to(padded.device)
        else:
            # fallback to PyTorch
            x_t = self.input_transform(padded)
            out, _ = self.orig_lstm(x_t)
            return self.fc(out)


class HighwayLstmONNX(nn.Module):
    """Drop-in replacement for HighwayLSTM (used by POS and Depparse).
    Original: pack → N × (LSTM + highway gate) → unpack
    ONNX: pad to fixed seq_len → ONNX session → truncate to original len
    The exported ONNX models have fixed shape [1, 15, feat_dim].
    We pad input to seq_len=15, run ONNX, then slice back.
    """
    def __init__(self, orig_hlstm, onnx_path):
        super().__init__()
        self.sess = make_ort_session(onnx_path)
        self.orig = orig_hlstm
        self._use_onnx = True
        # Read the fixed seq_len from ONNX model input shape
        import onnx
        m = onnx.load(onnx_path)
        inp = m.graph.input[0]
        self._fixed_seq = [d.dim_value for d in inp.type.tensor_type.shape.dim][1]
        self._feat_dim = [d.dim_value for d in inp.type.tensor_type.shape.dim][2]

    def forward(self, x, sentlens=None, hx=None, **kwargs):
        """x: tensor (B, S, feat). sentlens: list of int. hx: (h0, c0) tuple."""
        if isinstance(x, rnn_utils.PackedSequence):
            padded, lengths = rnn_utils.pad_packed_sequence(x, batch_first=True)
        else:
            padded = x

        if self._use_onnx:
            B, S, F = padded.shape
            # Pad or truncate to fixed seq_len
            if S < self._fixed_seq:
                pad_size = self._fixed_seq - S
                padded_in = torch.nn.functional.pad(padded, (0, 0, 0, pad_size))
            else:
                padded_in = padded[:, :self._fixed_seq, :]

            np_in = padded_in.detach().cpu().numpy()
            out = self.sess.run(None, {"features": np_in})[0]
            out_t = torch.from_numpy(out).to(padded.device)

            # Slice back to original seq_len
            out_t = out_t[:, :S, :]
            return out_t, None
        else:
            return self.orig(x, sentlens=sentlens, hx=hx, **kwargs)


# =====================================================================
# PATCH FUNCTION
# =====================================================================
def patch_ner_model(ner_model, onnx_path):
    """Replace NER model's taggerlstm with ONNX version."""
    orig = ner_model.taggerlstm
    onnx_lstm = NERLstmONNX(orig, ner_model.input_transform, ner_model.tag_clfs[0], onnx_path)
    ner_model.taggerlstm = onnx_lstm
    return onnx_lstm


def patch_pos_model(pos_model, onnx_path):
    """Replace POS model's taggerlstm (HighwayLSTM) with ONNX version."""
    orig = pos_model.taggerlstm
    onnx_lstm = HighwayLstmONNX(orig, onnx_path)
    pos_model.taggerlstm = onnx_lstm
    return onnx_lstm


def patch_dep_model(dep_model, onnx_path):
    """Replace Depparse model's parserlstm (HighwayLSTM) with ONNX version."""
    orig = dep_model.parserlstm
    onnx_lstm = HighwayLstmONNX(orig, onnx_path)
    dep_model.parserlstm = onnx_lstm
    return onnx_lstm


# =====================================================================
# MAIN
# =====================================================================
def main():
    import stanza

    # --- Load pipelines ---
    print("Loading Stanza EN (depparse)...")
    nlp_dep = stanza.Pipeline("en", processors="tokenize,pos,lemma,depparse", verbose=False, use_gpu=False)
    print("Loading Stanza EN (ner)...")
    nlp_ner = stanza.Pipeline("en", processors="tokenize,pos,lemma,ner", verbose=False, use_gpu=False)

    texts = [
        "Apple is planning to open a new AI research lab in Taipei by 2027.",
        "The semiconductor industry faces supply chain challenges.",
        "NVIDIA announced a partnership with TSMC for next-gen AI chips.",
        "Samsung Electronics reported record quarterly revenue.",
        "Intel is investing 20 billion in new chip factories in Ohio.",
    ]

    # --- Baseline benchmarks (unpatched) ---
    print("\n" + "=" * 60)
    print("BASELINE (PyTorch)")
    print("=" * 60)

    for _ in range(3): nlp_ner(texts[0]); nlp_dep(texts[0])

    ner_base = bench_fn(lambda: [nlp_ner(t) for t in texts])
    dep_base = bench_fn(lambda: [nlp_dep(t) for t in texts])

    ner_base_per = ner_base["mean"] / len(texts)
    dep_base_per = dep_base["mean"] / len(texts)
    print(f"  NER pipeline:  {ner_base_per:.0f} ms/text ({ner_base['mean']:.0f}ms total)")
    print(f"  Dep pipeline:  {dep_base_per:.0f} ms/text ({dep_base['mean']:.0f}ms total)")

    # --- Monkey-patch ---
    print("\n" + "=" * 60)
    print("PATCHING models with ONNX")
    print("=" * 60)

    # NER
    ner_model = nlp_ner.processors["ner"]._trainer.model
    ner_model.eval()
    patch_ner_model(ner_model, os.path.join(EXPORT_DIR, "ner_core.onnx"))
    print("  NER: patched ✓")

    # POS (in depparse pipeline)
    pos_model = nlp_dep.processors["pos"]._trainer.model
    pos_model.eval()
    patch_pos_model(pos_model, os.path.join(EXPORT_DIR, "pos_core.onnx"))
    print("  POS (dep pipeline): patched ✓")

    # Depparse
    dep_model = nlp_dep.processors["depparse"]._trainer.model
    dep_model.eval()
    patch_dep_model(dep_model, os.path.join(EXPORT_DIR, "depparse_core.onnx"))
    print("  Depparse: patched ✓")

    # Also patch POS in NER pipeline
    pos_model_ner = nlp_ner.processors["pos"]._trainer.model
    pos_model_ner.eval()
    patch_pos_model(pos_model_ner, os.path.join(EXPORT_DIR, "pos_core.onnx"))
    print("  POS (ner pipeline): patched ✓")

    # --- Warmup patched ---
    print("\n  Warming up patched pipeline...")
    try:
        for _ in range(3):
            r = nlp_ner(texts[0])
            # Verify it produces valid output
            assert len(r.sentences) > 0, "NER: no sentences"
            assert len(r.ents) > 0, "NER: no entities"
    except Exception as e:
        print(f"  NER PATCH FAILED: {e}")
        print("  Falling back to PyTorch for NER...")
        ner_model.taggerlstm._use_onnx = False
        for _ in range(3): nlp_ner(texts[0])

    try:
        for _ in range(3):
            r = nlp_dep(texts[0])
            assert len(r.sentences) > 0, "Dep: no sentences"
    except Exception as e:
        print(f"  Dep PATCH FAILED: {e}")
        print("  Falling back to PyTorch for Dep...")
        dep_model.parserlstm._use_onnx = False
        for _ in range(3): nlp_dep(texts[0])

    # --- Benchmarks (patched) ---
    print("\n" + "=" * 60)
    print("PATCHED (ONNX)")
    print("=" * 60)

    ner_onnx = bench_fn(lambda: [nlp_ner(t) for t in texts])
    dep_onnx = bench_fn(lambda: [nlp_dep(t) for t in texts])

    ner_onnx_per = ner_onnx["mean"] / len(texts)
    dep_onnx_per = dep_onnx["mean"] / len(texts)

    ner_spd = ner_base_per / ner_onnx_per
    dep_spd = dep_base_per / dep_onnx_per

    print(f"  NER pipeline:  {ner_onnx_per:.0f} ms/text ({ner_onnx['mean']:.0f}ms total)")
    print(f"  Dep pipeline:  {dep_onnx_per:.0f} ms/text ({dep_onnx['mean']:.0f}ms total)")

    # --- Results ---
    print(f"\n{'=' * 60}")
    print("RESULTS")
    print(f"{'=' * 60}")
    print(f"  NER:  {ner_base_per:.0f}ms → {ner_onnx_per:.0f}ms  ({ner_spd:.2f}x)")
    print(f"  Dep:  {dep_base_per:.0f}ms → {dep_onnx_per:.0f}ms  ({dep_spd:.2f}x)")

    # Verify output quality
    print(f"\n{'=' * 60}")
    print("OUTPUT VERIFICATION")
    print(f"{'=' * 60}")
    
    # Reset ONNX for verification
    doc_ner = nlp_ner("Apple is planning to open a new AI research lab in Taipei.")
    print(f"  NER entities: {[f'{e.text} ({e.type})' for e in doc_ner.ents]}")

    doc_dep = nlp_dep("Apple is planning to open a new AI research lab in Taipei.")
    for sent in doc_dep.sentences[:1]:
        print(f"  Dep parse (first 5): {[(w.text, w.deprel) for w in sent.words[:5]]}")

    # Save
    results = {
        "baseline": {"ner_ms_per_text": ner_base_per, "dep_ms_per_text": dep_base_per},
        "onnx": {"ner_ms_per_text": ner_onnx_per, "dep_ms_per_text": dep_onnx_per},
        "speedup": {"ner": ner_spd, "dep": dep_spd},
    }
    with open(os.path.join(BENCH_DIR, "monkey_patch_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved to {BENCH_DIR}/monkey_patch_results.json")


if __name__ == "__main__":
    main()
