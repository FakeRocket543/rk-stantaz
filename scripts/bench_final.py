#!/usr/bin/env python3
"""Stanza NPU Benchmark v8 - All fixes applied"""
import os, time, json, traceback, tempfile
import numpy as np
import torch
import torch.nn as nn
import torch.onnx
import onnxruntime as ort
from torch.nn.utils.rnn import pad_packed_sequence

EXPORT_DIR = "/mnt/nvme/stanza-npu-test/onnx"
RKNN_DIR = "/mnt/nvme/stanza-npu-test/rknn"
BENCH_DIR = "/mnt/nvme/stanza-npu-test/benchmarks"
for d in [EXPORT_DIR, RKNN_DIR, BENCH_DIR]:
    os.makedirs(d, exist_ok=True)

BATCH, SEQ = 1, 15


def bench_torch(model, args, warmup=5, runs=20):
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(*args) if isinstance(args, tuple) else model(args)
        times = []
        for _ in range(runs):
            t0 = time.time()
            model(*args) if isinstance(args, tuple) else model(args)
            times.append((time.time() - t0) * 1000)
    return {"mean": float(np.mean(times)), "std": float(np.std(times))}


def bench_ort(path, feed, warmup=5, runs=20):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 2
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    for _ in range(warmup):
        sess.run(None, feed)
    times = []
    for _ in range(runs):
        t0 = time.time()
        sess.run(None, feed)
        times.append((time.time() - t0) * 1000)
    return {"mean": float(np.mean(times)), "std": float(np.std(times))}


def unpack_lstm(packed_out):
    if isinstance(packed_out, torch.Tensor):
        return packed_out
    padded, _ = pad_packed_sequence(packed_out, batch_first=True)
    return padded


def export_onnx(model, args, path, in_names, out_names, dynamic_feat_only=True):
    dyn = {}
    if dynamic_feat_only:
        # Only make first input dynamic (features tensor)
        dyn[in_names[0]] = {0: "batch", 1: "seq"}
        dyn[out_names[0]] = {0: "batch", 1: "seq"}
    torch.onnx.export(
        model, args, path,
        input_names=in_names, output_names=out_names,
        dynamic_axes=dyn if dyn else None,
        opset_version=17, do_constant_folding=True,
    )
    return os.path.getsize(path) / 1024 / 1024


def test_rknn(onnx_path, dummy_input_np, label, results, pt_ms=0):
    """Try RKNN FP32 then INT8."""
    try:
        from rknn.api import RKNN
    except ImportError:
        print("  rknn not installed")
        return

    # FP32
    print(f"\n  RKNN FP32 [{label}]...")
    rknn = RKNN()
    rknn.config(target_platform="rk3588")
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        print(f"    load failed: {ret}")
        rknn.release()
        return
    print(f"    load OK")
    ret = rknn.build(do_quantization=False)
    if ret != 0:
        print(f"    build FP32 failed: {ret}")
        rknn.release()
        # Try INT8
        print(f"  RKNN INT8 [{label}]...")
        rknn = RKNN()
        rknn.config(target_platform="rk3588")
        rknn.load_onnx(model=onnx_path)
        td = tempfile.mkdtemp()
        np.save(os.path.join(td, "c.npy"), dummy_input_np)
        ret = rknn.build(do_quantization=True, dataset=os.path.join(td, "c.npy"))
        if ret == 0:
            print(f"    build INT8 OK")
            ret = rknn.init_runtime(target=None)
            if ret == 0:
                inp = [dummy_input_np]
                for _ in range(3): rknn.inference(inputs=inp)
                t_list = []
                for _ in range(10):
                    t0 = time.time()
                    rknn.inference(inputs=inp)
                    t_list.append((time.time() - t0) * 1000)
                m = float(np.mean(t_list))
                vs = pt_ms / m if pt_ms and m else 0
                print(f"    RKNN INT8: {m:.1f}ms (vs PT {vs:.2f}x)")
                results[f"{label}_rknn_int8"] = {"rknn_ms": m, "vs_pt": vs}
            else:
                print(f"    INT8 runtime failed: {ret}")
        else:
            print(f"    INT8 build failed: {ret}")
        rknn.release()
        return

    print(f"    build OK")
    rknn_path = os.path.join(RKNN_DIR, f"{label}.rknn")
    rknn.export_rknn(rknn_path)
    print(f"    export: {os.path.getsize(rknn_path)/1024:.0f} KB")
    ret = rknn.init_runtime(target=None)
    if ret == 0:
        inp = [dummy_input_np]
        for _ in range(3): rknn.inference(inputs=inp)
        t_list = []
        for _ in range(10):
            t0 = time.time()
            rknn.inference(inputs=inp)
            t_list.append((time.time() - t0) * 1000)
        m = float(np.mean(t_list))
        vs = pt_ms / m if pt_ms and m else 0
        print(f"    RKNN FP32: {m:.1f}ms (vs PT {vs:.2f}x)")
        results[f"{label}_rknn_fp32"] = {"rknn_ms": m, "vs_pt": vs}
    else:
        print(f"    runtime failed: {ret}")
    rknn.release()


def main():
    import stanza
    results = {}

    print("Loading Stanza EN pipeline...")
    nlp = stanza.Pipeline("en", processors="tokenize,pos,lemma,ner", verbose=False, use_gpu=False)

    # ========== NER ==========
    print("\n" + "=" * 60)
    print("NER subgraph")
    ner_model = nlp.processors["ner"]._trainer.model
    ner_model.eval()

    class NERCore(nn.Module):
        def __init__(self, orig):
            super().__init__()
            self.input_transform = orig.input_transform
            self.taggerlstm = orig.taggerlstm
            self.fc = orig.tag_clfs[0]

        def forward(self, x, lengths):
            x = self.input_transform(x)
            packed, _ = self.taggerlstm(x, lengths)
            return self.fc(unpack_lstm(packed))

    ner_core = NERCore(ner_model)
    ner_core.eval()

    feat_dim = ner_model.input_transform.weight.shape[0]
    dummy_feat = torch.randn(BATCH, SEQ, feat_dim)
    dummy_len = torch.tensor([SEQ], dtype=torch.long)

    with torch.no_grad():
        out = ner_core(dummy_feat, dummy_len)
    print(f"  {dummy_feat.shape} -> {out.shape}")

    onnx_path = os.path.join(EXPORT_DIR, "ner_core.onnx")
    try:
        sz = export_onnx(ner_core, (dummy_feat, dummy_len), onnx_path,
                         ["features", "lengths"], ["tags"])
        print(f"  ONNX: {sz:.1f} MB")
        pt = bench_torch(ner_core, (dummy_feat, dummy_len))
        ort_r = bench_ort(onnx_path, {"features": dummy_feat.numpy(), "lengths": dummy_len.numpy()})
        spd = pt["mean"] / ort_r["mean"]
        print(f"  PT: {pt['mean']:.1f}ms | ONNX: {ort_r['mean']:.1f}ms | {spd:.2f}x")
        results["ner_onnx"] = {"pt_ms": pt["mean"], "onnx_ms": ort_r["mean"], "speedup": spd}
        test_rknn(onnx_path, dummy_feat.numpy().astype(np.float32), "ner", results, pt["mean"])
    except Exception as e:
        print(f"  ONNX failed: {e}")
        traceback.print_exc()

    # ========== POS ==========
    print("\n" + "=" * 60)
    print("POS subgraph")
    pos_model = nlp.processors["pos"]._trainer.model
    pos_model.eval()

    class POSCore(nn.Module):
        def __init__(self, orig):
            super().__init__()
            self.taggerlstm = orig.taggerlstm
            self.upos_clf = orig.upos_clf
            self.drop = nn.Dropout(0.0)

        def forward(self, x, lengths):
            lstm_out, _ = self.taggerlstm(x, lengths)
            return self.upos_clf(self.drop(unpack_lstm(lstm_out)))

    pos_core = POSCore(pos_model)
    pos_core.eval()

    pos_lstm_dim = pos_model.taggerlstm.lstm[0].lstm.weight_ih_l0.shape[1]
    pos_dummy = torch.randn(BATCH, SEQ, pos_lstm_dim)
    pos_len = torch.tensor([SEQ], dtype=torch.long)

    with torch.no_grad():
        pout = pos_core(pos_dummy, pos_len)
    print(f"  {pos_dummy.shape} -> {pout.shape}")

    onnx_pos = os.path.join(EXPORT_DIR, "pos_core.onnx")
    try:
        sz = export_onnx(pos_core, (pos_dummy, pos_len), onnx_pos,
                         ["features", "lengths"], ["upos"])
        print(f"  ONNX: {sz:.1f} MB")
        pt = bench_torch(pos_core, (pos_dummy, pos_len))
        ort_r = bench_ort(onnx_pos, {"features": pos_dummy.numpy(), "lengths": pos_len.numpy()})
        spd = pt["mean"] / ort_r["mean"]
        print(f"  PT: {pt['mean']:.1f}ms | ONNX: {ort_r['mean']:.1f}ms | {spd:.2f}x")
        results["pos_onnx"] = {"pt_ms": pt["mean"], "onnx_ms": ort_r["mean"], "speedup": spd}
        test_rknn(onnx_pos, pos_dummy.numpy().astype(np.float32), "pos", results, pt["mean"])
    except Exception as e:
        print(f"  POS ONNX failed: {e}")
        traceback.print_exc()

    # ========== CharLM ==========
    print("\n" + "=" * 60)
    print("CharLM subgraph")
    charmodel = ner_model.charmodel_forward
    charmodel.eval()

    class CharLMCore(nn.Module):
        def __init__(self, orig):
            super().__init__()
            self.char_emb = orig.char_emb
            self.charlstm = orig.charlstm

        def forward(self, chars, char_lens):
            x = self.char_emb(chars)
            packed, _ = self.charlstm(x, char_lens)
            return unpack_lstm(packed)

    char_core = CharLMCore(charmodel)
    char_core.eval()

    char_vocab = charmodel.char_emb.weight.shape[0]
    n_chars = SEQ * 8
    dummy_chars = torch.randint(0, char_vocab, (n_chars,))
    dummy_char_lens = torch.sort(torch.randint(3, 10, (n_chars,)), descending=True)[0]

    with torch.no_grad():
        try:
            cout = char_core(dummy_chars, dummy_char_lens)
            print(f"  ({n_chars},) -> {cout.shape}")

            onnx_char = os.path.join(EXPORT_DIR, "charlm_core.onnx")
            sz = export_onnx(char_core, (dummy_chars, dummy_char_lens), onnx_char,
                             ["chars", "char_lens"], ["char_features"], dynamic_feat_only=False)
            print(f"  ONNX: {sz:.1f} MB")
            pt = bench_torch(char_core, (dummy_chars, dummy_char_lens))
            ort_r = bench_ort(onnx_char, {
                "chars": dummy_chars.numpy().astype(np.int64),
                "char_lens": dummy_char_lens.numpy().astype(np.int64),
            })
            spd = pt["mean"] / ort_r["mean"]
            print(f"  PT: {pt['mean']:.1f}ms | ONNX: {ort_r['mean']:.1f}ms | {spd:.2f}x")
            results["charlm_onnx"] = {"pt_ms": pt["mean"], "onnx_ms": ort_r["mean"], "speedup": spd}
        except Exception as e:
            print(f"  CharLM failed: {e}")
            traceback.print_exc()

    # ========== Full pipeline baseline ==========
    print("\n" + "=" * 60)
    print("Full pipeline baseline")
    texts = [
        "Apple is planning to open a new AI research lab in Taipei by 2027.",
        "The semiconductor industry faces supply chain challenges.",
        "NVIDIA announced a partnership with TSMC for next-gen AI chips.",
        "Samsung Electronics reported record quarterly revenue.",
        "Intel is investing 20 billion in new chip factories in Ohio.",
    ]
    for _ in range(3): nlp(texts[0])
    t_all = []
    for _ in range(10):
        for t in texts:
            t0 = time.time()
            nlp(t)
            t_all.append((time.time() - t0) * 1000)
    results["pipeline_baseline"] = {"mean_ms": float(np.mean(t_all)), "std_ms": float(np.std(t_all))}
    print(f"  {np.mean(t_all):.1f} +/- {np.std(t_all):.1f} ms")

    with open(os.path.join(BENCH_DIR, "all_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # SUMMARY
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    for k, v in results.items():
        if "speedup" in v:
            print(f"  A {k}: PT {v['pt_ms']:.1f} -> ONNX {v['onnx_ms']:.1f} ({v['speedup']:.2f}x)")
        elif "rknn_ms" in v:
            print(f"  B {k}: NPU {v['rknn_ms']:.1f}ms (vs PT {v['vs_pt']:.2f}x)")
        elif "mean_ms" in v:
            print(f"  C {k}: {v['mean_ms']:.1f}ms")


if __name__ == "__main__":
    main()
