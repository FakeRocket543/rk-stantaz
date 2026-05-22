#!/usr/bin/env python3
"""Re-export Stanza ONNX models with proper dynamic axes."""
import os, sys, time
import torch
import torch.nn as nn
import torch.onnx
from torch.nn.utils.rnn import pad_packed_sequence
from torch.nn.utils import rnn as rnn_utils

EXPORT_DIR = "/mnt/nvme/stanza-npu-test/onnx"
os.makedirs(EXPORT_DIR, exist_ok=True)


def unpack_lstm(packed_out):
    if isinstance(packed_out, torch.Tensor):
        return packed_out
    padded, _ = pad_packed_sequence(packed_out, batch_first=True)
    return padded


def export_with_dynamic_axes(model, args, path, in_names, out_names):
    """Export with dynamic batch + seq_len on all axes."""
    dyn = {}
    # First input (features): dynamic batch + seq
    dyn[in_names[0]] = {0: "batch", 1: "seq"}
    # Outputs: dynamic batch + seq
    for name in out_names:
        dyn[name] = {0: "batch", 1: "seq"}
    # Second input (lengths): dynamic batch only (1D tensor)
    if len(in_names) > 1:
        dyn[in_names[1]] = {0: "batch"}
    
    torch.onnx.export(
        model, args, path,
        input_names=in_names, output_names=out_names,
        dynamic_axes=dyn,
        opset_version=17, do_constant_folding=True,
        dynamo=False,
    )
    sz = os.path.getsize(path) / 1024 / 1024
    return sz


def main():
    import stanza

    # ── Load POS-only pipeline ──
    print("Loading Stanza EN (POS)...")
    nlp_pos = stanza.Pipeline("en", processors="tokenize,pos", verbose=False, use_gpu=False)
    pos_model = nlp_pos.processors["pos"]._trainer.model
    pos_model.eval()

    # POS core: taggerlstm → upos_clf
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
    print(f"  POS LSTM input dim: {pos_lstm_dim}")

    pos_dummy = torch.randn(1, 15, pos_lstm_dim)
    pos_len = torch.tensor([15], dtype=torch.long)

    # Warmup to ensure it works
    with torch.no_grad():
        out = pos_core(pos_dummy, pos_len)
    print(f"  POS: {pos_dummy.shape} -> {out.shape}")

    # Export
    onnx_pos = os.path.join(EXPORT_DIR, "pos_core.onnx")
    sz = export_with_dynamic_axes(pos_core, (pos_dummy, pos_len), onnx_pos,
                                   ["features", "lengths"], ["upos"])
    print(f"  POS ONNX: {sz:.1f} MB ✓")

    # ── Load NER pipeline ──
    print("\nLoading Stanza EN (NER)...")
    nlp_ner = stanza.Pipeline("en", processors="tokenize,pos,lemma,ner", verbose=False, use_gpu=False)
    ner_model = nlp_ner.processors["ner"]._trainer.model
    ner_model.eval()

    # NER core: charlm_fwd + word_emb + taggerlstm → tag_clf
    # Get dims from the actual model
    word_emb_dim = ner_model.word_emb.weight.shape[1] if hasattr(ner_model, 'word_emb') else 0
    char_out_dim = 0
    if hasattr(ner_model, 'charmodel_forward'):
        char_out_dim = ner_model.charmodel_forward.charlstm.hidden_size * 2  # bidirectional
    
    # The NER taggerlstm is PackedLSTM, input = word_emb + char_features
    tagger_input_dim = ner_model.taggerlstm.lstm.weight_ih_l0.shape[1]
    print(f"  NER taggerlstm input dim: {tagger_input_dim}")

    # For NER, we only replace the taggerlstm core
    class NERTaggerCore(nn.Module):
        def __init__(self, orig):
            super().__init__()
            self.taggerlstm = orig.taggerlstm
            self.drop = nn.Dropout(0.0)

        def forward(self, x, lengths):
            lstm_out, _ = self.taggerlstm(x, lengths)
            return unpack_lstm(lstm_out)

    ner_core = NERTaggerCore(ner_model)
    ner_core.eval()

    ner_dummy = torch.randn(1, 15, tagger_input_dim)
    ner_len = torch.tensor([15], dtype=torch.long)

    with torch.no_grad():
        nout = ner_core(ner_dummy, ner_len)
    print(f"  NER: {ner_dummy.shape} -> {nout.shape}")

    onnx_ner = os.path.join(EXPORT_DIR, "ner_core.onnx")
    sz = export_with_dynamic_axes(ner_core, (ner_dummy, ner_len), onnx_ner,
                                   ["features", "lengths"], ["out"])
    print(f"  NER ONNX: {sz:.1f} MB ✓")

    # ── Load Depparse pipeline ──
    print("\nLoading Stanza EN (Depparse)...")
    nlp_dep = stanza.Pipeline("en", processors="tokenize,pos,lemma,depparse", verbose=False, use_gpu=False)
    dep_model = nlp_dep.processors["depparse"]._trainer.model
    dep_model.eval()

    # Depparse parserlstm is HighwayLSTM
    parser_input_dim = dep_model.parserlstm.lstm[0].lstm.weight_ih_l0.shape[1]
    print(f"  Dep parserlstm input dim: {parser_input_dim}")

    class DepParserCore(nn.Module):
        def __init__(self, orig):
            super().__init__()
            self.parserlstm = orig.parserlstm
            self.drop = nn.Dropout(0.0)

        def forward(self, x, lengths):
            lstm_out, _ = self.parserlstm(x, lengths)
            return unpack_lstm(lstm_out)

    dep_core = DepParserCore(dep_model)
    dep_core.eval()

    dep_dummy = torch.randn(1, 15, parser_input_dim)
    dep_len = torch.tensor([15], dtype=torch.long)

    with torch.no_grad():
        dout = dep_core(dep_dummy, dep_len)
    print(f"  Dep: {dep_dummy.shape} -> {dout.shape}")

    onnx_dep = os.path.join(EXPORT_DIR, "depparse_core.onnx")
    sz = export_with_dynamic_axes(dep_core, (dep_dummy, dep_len), onnx_dep,
                                   ["features", "lengths"], ["out"])
    print(f"  Dep ONNX: {sz:.1f} MB ✓")

    # ── Verify dynamic shapes ──
    print("\n=== Verify dynamic shapes ===")
    import onnx
    for name in ["pos_core.onnx", "ner_core.onnx", "depparse_core.onnx"]:
        m = onnx.load(os.path.join(EXPORT_DIR, name))
        for inp in m.graph.input:
            dims = [d.dim_value or d.dim_param for d in inp.type.tensor_type.shape.dim]
            print(f"  {name}: {inp.name} {dims}")
    print("\nDone! All models re-exported with dynamic axes.")


if __name__ == "__main__":
    main()
