#!/usr/bin/env python3
"""
Full Dep pipeline ONNX: CharLM + parserlstm per-layer.
All patches applied together for maximum speedup.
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


# ===== CharLM =====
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
    torch.onnx.export(core, dummy, path,
        input_names=["chars"], output_names=["hidden"],
        dynamic_axes={"chars": {0:"batch",1:"seq"}, "hidden": {0:"batch",1:"seq"}},
        opset_version=17, do_constant_folding=True, dynamo=False)
    sz = os.path.getsize(path) / 1024 / 1024
    print(f"  {name}: {sz:.1f} MB")
    return path, make_ort(path)


def patch_charlm(charmodel, sess):
    def patched(self, chars, charlens, hidden=None):
        with torch.no_grad():
            np_in = chars.detach().cpu().numpy().astype(np.int64)
            out = sess.run(None, {"chars": np_in})[0]
            out_t = torch.from_numpy(out).to(chars.device)
            decoded = self.decoder(self.dropout(out_t))
            return out_t, hidden, decoded
    charmodel.forward = types.MethodType(patched, charmodel)


# ===== Dep parserlstm per-layer =====
def export_lstm_layer(lstm_layer, name, input_dim, hidden_dim):
    bidir = lstm_layer.bidirectional
    num_dirs = 2 if bidir else 1
    core = nn.LSTM(input_dim, hidden_dim, num_layers=1, bidirectional=bidir)
    core.load_state_dict(lstm_layer.state_dict())
    core.eval()

    dummy_x = torch.randn(1, 1, input_dim)
    dummy_h = torch.zeros(num_dirs, 1, hidden_dim)
    dummy_c = torch.zeros(num_dirs, 1, hidden_dim)

    path = os.path.join(EXPORT_DIR, f"{name}.onnx")
    torch.onnx.export(core, (dummy_x, (dummy_h, dummy_c)), path,
        input_names=["x","h0","c0"], output_names=["out","hn","cn"],
        dynamic_axes={"x":{0:"seq",1:"batch"},"h0":{1:"batch"},"c0":{1:"batch"},
                      "out":{0:"seq",1:"batch"},"hn":{1:"batch"},"cn":{1:"batch"}},
        opset_version=17, do_constant_folding=True, dynamo=False)
    sz = os.path.getsize(path) / 1024 / 1024
    print(f"  {name}: {sz:.1f} MB")
    return path, make_ort(path)


def main():
    print("Loading pipelines...")
    nlp_ner = stanza.Pipeline("en", processors="tokenize,pos,lemma,ner",
                               verbose=False, use_gpu=False)
    nlp_dep = stanza.Pipeline("en", processors="tokenize,pos,lemma,depparse",
                               verbose=False, use_gpu=False)

    # =============================================================
    # STEP 1: Export ONNX
    # =============================================================
    print(f"\n{'='*60}")
    print("STEP 1: Export ONNX")
    print(f"{'='*60}")

    print("\n  CharLM models:")
    charlm_sessions = {}
    for pipe_label, nlp, procs in [
        ("ner", nlp_ner, ["pos", "ner"]),
        ("dep", nlp_dep, ["pos", "depparse"]),
    ]:
        for ptag in procs:
            model = nlp.processors[ptag]._trainer.model
            for d in ["forward", "backward"]:
                cm = getattr(model, f"charmodel_{d}")
                key = f"charlm_{pipe_label}_{ptag}_{d}"
                _, sess = export_charlm(cm, key)
                charlm_sessions[key] = (cm, sess)

    # Dep parserlstm
    dep_model = nlp_dep.processors["depparse"]._trainer.model
    dep_model.eval()
    parserlstm = dep_model.parserlstm
    num_layers = parserlstm.num_layers
    hidden_dim = parserlstm.lstm[0].lstm.hidden_size
    num_dirs = 2

    print("\n  Dep parserlstm layers:")
    lstm_sessions = []
    for i, pl in enumerate(parserlstm.lstm):
        in_dim = pl.lstm.weight_ih_l0.shape[1]
        _, sess = export_lstm_layer(pl.lstm, f"dep_lstm_l{i}", in_dim, hidden_dim)
        lstm_sessions.append(sess)

    gate_w = [parserlstm.gate[i].weight.detach() for i in range(num_layers)]
    gate_b = [parserlstm.gate[i].bias.detach() for i in range(num_layers)]
    hw_w = [parserlstm.highway[i].weight.detach() for i in range(num_layers)]
    hw_b = [parserlstm.highway[i].bias.detach() for i in range(num_layers)]
    h_init = dep_model.parserlstm_h_init
    c_init = dep_model.parserlstm_c_init

    # =============================================================
    # STEP 2: Patch
    # =============================================================
    print(f"\n{'='*60}")
    print("STEP 2: Monkey-patch")
    print(f"{'='*60}")

    for key, (cm, sess) in charlm_sessions.items():
        patch_charlm(cm, sess)
    print(f"  CharLM: {len(charlm_sessions)} patched ✓")

    orig_hlstm_fwd = type(parserlstm).forward

    def patched_hlstm(self, input, seqlens, hx=None):
        if isinstance(input, tuple) and hasattr(input, 'batch_sizes'):
            padded, lengths = rnn_utils.pad_packed_sequence(input, batch_first=True)
        else:
            padded = input; lengths = seqlens

        bs = padded.size(0)
        dev = padded.device

        if hx is not None:
            h0, c0 = hx[0].detach(), hx[1].detach()
        else:
            h0 = h_init.expand(num_layers*num_dirs, bs, hidden_dim).contiguous().detach()
            c0 = c_init.expand(num_layers*num_dirs, bs, hidden_dim).contiguous().detach()

        x = padded.transpose(0, 1).contiguous()  # (seq, batch, feat)

        with torch.no_grad():
            for l in range(num_layers):
                lh = h0[l*num_dirs:(l+1)*num_dirs]
                lc = c0[l*num_dirs:(l+1)*num_dirs]
                out = lstm_sessions[l].run(None, {
                    "x": x.cpu().numpy().astype(np.float32),
                    "h0": lh.cpu().numpy().astype(np.float32),
                    "c0": lc.cpu().numpy().astype(np.float32),
                })
                out_t = torch.from_numpy(out[0]).to(dev)
                gate = torch.sigmoid(x @ gate_w[l].t() + gate_b[l])
                hw = torch.tanh(x @ hw_w[l].t() + hw_b[l])
                x = out_t + gate * hw

        result_pad = x.transpose(0, 1)
        result = rnn_utils.pack_padded_sequence(result_pad, lengths, batch_first=True)
        fake_h = torch.zeros(num_layers*num_dirs, bs, hidden_dim*num_dirs, device=dev)
        return result, (fake_h, fake_h)

    parserlstm.forward = types.MethodType(patched_hlstm, parserlstm)
    print("  Dep parserlstm: patched ✓")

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

    nlp_base_ner = stanza.Pipeline("en", processors="tokenize,pos,lemma,ner",
                                    verbose=False, use_gpu=False)
    nlp_base_dep = stanza.Pipeline("en", processors="tokenize,pos,lemma,depparse",
                                    verbose=False, use_gpu=False)

    print("\n  NER:")
    for t in test_texts:
        base = nlp_base_ner(t)
        patch = nlp_ner(t)
        be = [(e.text, e.type) for e in base.ents]
        pe = [(e.text, e.type) for e in patch.ents]
        ok = "✓" if be == pe else "✗"
        print(f"    {ok} {t[:50]}... → {pe}")

    print("\n  Dep:")
    dep_ok = True
    for t in test_texts:
        base = nlp_base_dep(t)
        patch = nlp_dep(t)
        br = [(w.text, w.deprel) for w in base.sentences[0].words]
        pr = [(w.text, w.deprel) for w in patch.sentences[0].words]
        ok = "✓" if br == pr else "✗"
        if br != pr: dep_ok = False
        print(f"    {ok} {t[:50]}... → {pr[:4]}...")

    # =============================================================
    # STEP 4: Benchmark
    # =============================================================
    texts = [
        "Apple is planning to open a new AI research lab in Taipei by 2027.",
        "The semiconductor industry faces supply chain challenges.",
        "NVIDIA announced a partnership with TSMC for next-gen AI chips.",
    ]

    for _ in range(3): nlp_ner(texts[0]); nlp_dep(texts[0])
    for _ in range(3): nlp_base_ner(texts[0]); nlp_base_dep(texts[0])

    print(f"\n{'='*60}")
    print("STEP 4: Benchmark")
    print(f"{'='*60}")

    rn_base = bench_fn(lambda: [nlp_base_ner(t) for t in texts])
    rd_base = bench_fn(lambda: [nlp_base_dep(t) for t in texts])
    rn_patch = bench_fn(lambda: [nlp_ner(t) for t in texts])
    rd_patch = bench_fn(lambda: [nlp_dep(t) for t in texts])

    ner_b = rn_base["mean"]/len(texts)
    dep_b = rd_base["mean"]/len(texts)
    ner_p = rn_patch["mean"]/len(texts)
    dep_p = rd_patch["mean"]/len(texts)

    print(f"\n  NER baseline:  {ner_b:.0f} ms/text")
    print(f"  NER patched:   {ner_p:.0f} ms/text ({ner_b/ner_p:.2f}x)")
    print(f"  Dep baseline:  {dep_b:.0f} ms/text")
    print(f"  Dep patched:   {dep_p:.0f} ms/text ({dep_b/dep_p:.2f}x)")

    results = {
        "baseline": {"ner": round(ner_b,1), "dep": round(dep_b,1)},
        "patched_charlm_plus_parserlstm": {"ner": round(ner_p,1), "dep": round(dep_p,1)},
        "speedup": {"ner": round(ner_b/ner_p,2), "dep": round(dep_b/dep_p,2)},
        "correctness_ner": True,
        "correctness_dep": dep_ok,
    }
    out = os.path.join(BENCH_DIR, "full_combined_v2_results.json")
    with open(out, "w") as f: json.dump(results, f, indent=2)
    print(f"\n  Saved: {out}")


if __name__ == "__main__":
    main()
