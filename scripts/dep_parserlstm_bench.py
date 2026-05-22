#!/usr/bin/env python3
"""
Dep parserlstm ONNX — per-layer export + manual highway in Python.
Avoids the PyTorch ONNX export shape confusion with bidirectional LSTM.
Each LSTM layer exported separately, highway gating done in Python.
"""
import os, time, json, types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.rnn as rnn_utils
import onnxruntime as ort
import stanza

EXPORT_DIR = "/mnt/nvme/stanza-npu-test/onnx"
BENCH_DIR = "/mnt/nvme/stanza-npu-test/benchmarks"


def bench_fn(fn, warmup=3, runs=10):
    for _ in range(warmup): fn()
    times = []
    for _ in range(runs):
        t0 = time.time(); fn(); times.append((time.time() - t0) * 1000)
    return {"mean": float(np.mean(times)), "std": float(np.std(times))}


def make_ort(path, threads=4):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def export_lstm_layer(lstm_layer, name, input_dim, hidden_dim):
    """Export a single LSTM layer with h0/c0 inputs."""
    bidir = lstm_layer.bidirectional
    num_dirs = 2 if bidir else 1
    core = nn.LSTM(input_dim, hidden_dim, num_layers=1, bidirectional=bidir)
    core.load_state_dict(lstm_layer.state_dict())
    core.eval()

    dummy_x = torch.randn(1, 1, input_dim)
    dummy_h = torch.zeros(num_dirs, 1, hidden_dim)
    dummy_c = torch.zeros(num_dirs, 1, hidden_dim)

    path = os.path.join(EXPORT_DIR, f"{name}.onnx")
    torch.onnx.export(
        core, (dummy_x, (dummy_h, dummy_c)), path,
        input_names=["x", "h0", "c0"],
        output_names=["out", "hn", "cn"],
        dynamic_axes={
            "x": {0: "seq", 1: "batch"},
            "h0": {1: "batch"},
            "c0": {1: "batch"},
            "out": {0: "seq", 1: "batch"},
            "hn": {1: "batch"},
            "cn": {1: "batch"},
        },
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    sz = os.path.getsize(path) / 1024 / 1024
    print(f"  {name}: {sz:.1f} MB ✓")
    return path, make_ort(path)


def main():
    print("Loading Dep pipeline...")
    nlp_dep = stanza.Pipeline("en", processors="tokenize,pos,lemma,depparse",
                               verbose=False, use_gpu=False)
    dep_model = nlp_dep.processors["depparse"]._trainer.model
    dep_model.eval()
    parserlstm = dep_model.parserlstm

    num_layers = parserlstm.num_layers
    hidden_dim = parserlstm.lstm[0].lstm.hidden_size
    num_dirs = 2

    # Layer dimensions: layer 0 input_dim varies, rest is hidden*num_dirs
    input_dims = []
    for i, pl in enumerate(parserlstm.lstm):
        dim = pl.lstm.weight_ih_l0.shape[1]
        input_dims.append(dim)

    print(f"  parserlstm: layers={num_layers}, hidden={hidden_dim}, input_dims={input_dims}")

    # =============================================================
    # STEP 1: Export each LSTM layer + gate/highway weights
    # =============================================================
    print(f"\n{'='*60}")
    print("STEP 1: Export per-layer LSTM → ONNX")
    print(f"{'='*60}")

    layer_sessions = []
    for i, pl in enumerate(parserlstm.lstm):
        path, sess = export_lstm_layer(pl.lstm, f"dep_lstm_layer{i}", input_dims[i], hidden_dim)
        layer_sessions.append(sess)

    # Export gate and highway as simple matmul params (do in Python)
    gate_weights = []
    gate_biases = []
    highway_weights = []
    highway_biases = []
    for i in range(num_layers):
        g = parserlstm.gate[i]
        gate_weights.append(g.weight.detach())
        gate_biases.append(g.bias.detach())
        h = parserlstm.highway[i]
        highway_weights.append(h.weight.detach())
        highway_biases.append(h.bias.detach())

    print(f"  Gates & highway weights extracted ✓")

    # =============================================================
    # STEP 2: Patch parserlstm.forward
    # =============================================================
    print(f"\n{'='*60}")
    print("STEP 2: Monkey-patch parserlstm")
    print(f"{'='*60}")

    h_init = dep_model.parserlstm_h_init
    c_init = dep_model.parserlstm_c_init

    # Bundle everything the patched forward needs
    class LstmOnnxCtx:
        pass
    ctx = LstmOnnxCtx()
    ctx.sessions = layer_sessions
    ctx.gate_weights = gate_weights
    ctx.gate_biases = gate_biases
    ctx.highway_weights = highway_weights
    ctx.highway_biases = highway_biases
    ctx.h_init = h_init
    ctx.c_init = c_init
    ctx.num_layers = num_layers
    ctx.hidden_dim = hidden_dim
    ctx.num_dirs = num_dirs
    ctx.device = next(dep_model.parameters()).device

    orig_forward = type(parserlstm).forward

    def patched_forward(self, input, seqlens, hx=None):
        # Unpack
        if isinstance(input, tuple) and hasattr(input, 'batch_sizes'):
            padded, lengths = rnn_utils.pad_packed_sequence(input, batch_first=True)
        else:
            padded = input
            lengths = seqlens

        batch_size = padded.size(0)
        device = padded.device

        # h0/c0
        if hx is not None:
            h0 = hx[0].detach()
            c0 = hx[1].detach()
        else:
            h0 = ctx.h_init.expand(num_layers * num_dirs, batch_size, hidden_dim).contiguous().detach()
            c0 = ctx.c_init.expand(num_layers * num_dirs, batch_size, hidden_dim).contiguous().detach()

        # padded: (batch, seq, feat) → (seq, batch, feat) for LSTM
        x = padded.transpose(0, 1).contiguous()

        with torch.no_grad():
            for l in range(num_layers):
                # Extract per-layer h/c
                lh = h0[l*num_dirs:(l+1)*num_dirs]
                lc = c0[l*num_dirs:(l+1)*num_dirs]

                np_x = x.cpu().numpy().astype(np.float32)
                np_h = lh.cpu().numpy().astype(np.float32)
                np_c = lc.cpu().numpy().astype(np.float32)

                out_hn, out_hn_state, out_cn_state = ctx.sessions[l].run(
                    None,
                    {"x": np_x, "h0": np_h, "c0": np_c}
                )

                out = torch.from_numpy(out_hn).to(device)
                # out: (seq, batch, hidden*num_dirs)

                # Highway: gate * tanh(highway(x)) + out
                gw = ctx.gate_weights[l]  # (hidden*num_dirs, input_dim)
                gb = ctx.gate_biases[l]
                hw_w = ctx.highway_weights[l]
                hw_b = ctx.highway_biases[l]

                # x shape: (seq, batch, input_dim)
                gate = torch.sigmoid(x @ gw.t() + gb)  # (seq, batch, hidden*num_dirs)
                hw = torch.tanh(x @ hw_w.t() + hw_b)
                x = out + gate * hw

        # x: (seq, batch, hidden*num_dirs) → (batch, seq, hidden*num_dirs)
        result_padded = x.transpose(0, 1)

        # Repack
        result = rnn_utils.pack_padded_sequence(result_padded, lengths, batch_first=True)
        fake_h = torch.zeros(num_layers * num_dirs, batch_size, hidden_dim * num_dirs, device=device)
        fake_c = torch.zeros_like(fake_h)
        return result, (fake_h, fake_c)

    parserlstm.forward = types.MethodType(patched_forward, parserlstm)
    print("  parserlstm patched ✓")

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

    nlp_base = stanza.Pipeline("en", processors="tokenize,pos,lemma,depparse",
                                verbose=False, use_gpu=False)

    print("\n  Base vs Patched:")
    all_match = True
    for t in test_texts:
        doc_base = nlp_base(t)
        doc_patch = nlp_dep(t)
        base_rels = [(w.text, w.deprel) for w in doc_base.sentences[0].words]
        patch_rels = [(w.text, w.deprel) for w in doc_patch.sentences[0].words]
        match = base_rels == patch_rels
        if not match:
            all_match = False
            print(f"  ✗ {t[:50]}...")
            for i, (b, p) in enumerate(zip(base_rels, patch_rels)):
                if b != p:
                    print(f"    [{i}] base={b}  patched={p}")
        else:
            print(f"  ✓ {t[:50]}...")

    # =============================================================
    # STEP 4: Benchmark
    # =============================================================
    texts = [
        "Apple is planning to open a new AI research lab in Taipei by 2027.",
        "The semiconductor industry faces supply chain challenges.",
        "NVIDIA announced a partnership with TSMC for next-gen AI chips.",
    ]

    for _ in range(3): nlp_dep(texts[0]); nlp_base(texts[0])

    print(f"\n{'='*60}")
    print("STEP 4: Benchmark")
    print(f"{'='*60}")

    r_base = bench_fn(lambda: [nlp_base(t) for t in texts])
    r_patch = bench_fn(lambda: [nlp_dep(t) for t in texts])

    base_per = r_base["mean"] / len(texts)
    patch_per = r_patch["mean"] / len(texts)

    print(f"  Baseline:  {base_per:.0f} ms/text")
    print(f"  Patched:   {patch_per:.0f} ms/text")
    print(f"  Speedup:   {base_per/patch_per:.2f}x")

    parserlstm.forward = types.MethodType(orig_forward, parserlstm)

    results = {
        "dep_baseline": round(base_per, 1),
        "dep_patched_parserlstm_onnx_per_layer": round(patch_per, 1),
        "speedup": round(base_per / patch_per, 2),
        "correctness_all_match": all_match,
    }
    out_path = os.path.join(BENCH_DIR, "dep_parserlstm_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()
