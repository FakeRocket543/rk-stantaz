#!/usr/bin/env python3
"""
Stanza ONNX Export + Benchmark (Plan A)
Converts Stanza NER/POS BiLSTM-CRF models to ONNX and benchmarks vs PyTorch.
"""
import sys
import os
import time
import json
import traceback
import numpy as np
from collections import OrderedDict

import torch
import torch.onnx

# ============================================================
# Step 1: Export Stanza models to ONNX
# ============================================================

def export_ner_to_onnx(ner_model, save_path, vocab):
    """Export the NER BiLSTM-CRF model to ONNX."""
    ner_model.eval()
    
    # Create dummy input matching the model's expected format
    # Stanza NER expects: (word_input, char_input, charlens, ... )
    # We need to trace through the actual forward pass
    
    # Get model config
    config = ner_model.args if hasattr(ner_model, 'args') else {}
    
    # The NER Tagger model takes a list of sentences
    # We need to use torch.jit.trace with concrete inputs
    
    # Simulate a single-word input
    batch_size = 1
    seq_len = 5
    
    # Word embedding dim
    word_emb_dim = getattr(ner_model, 'word_emb_dim', 100)
    char_emb_dim = getattr(ner_model, 'char_emb_dim', 100)
    hidden_dim = getattr(ner_model, 'hidden_dim', 256)
    
    # Create dummy tensors that match what the model expects
    dummy_word = torch.randint(0, 1000, (batch_size, seq_len))
    dummy_chars = torch.randint(0, 100, (batch_size, seq_len, 20))
    dummy_charlens = torch.full((batch_size, seq_len), 20, dtype=torch.long)
    dummy_wordlens = torch.full((batch_size,), seq_len, dtype=torch.long)
    
    try:
        # Try direct export via the model's forward
        torch.onnx.export(
            ner_model,
            (dummy_word,),
            save_path,
            input_names=["word_input"],
            output_names=["output"],
            dynamic_axes={
                "word_input": {0: "batch", 1: "seq"},
                "output": {0: "batch"},
            },
            opset_version=17,
            do_constant_folding=True,
        )
        print(f"✅ ONNX export success: {save_path}")
        print(f"   Size: {os.path.getsize(save_path) / 1024 / 1024:.1f} MB")
        return True
    except Exception as e:
        print(f"❌ Direct export failed: {e}")
        traceback.print_exc()
        return False


def extract_and_export_model(checkpoint_path, export_dir):
    """Load a Stanza checkpoint and try to export its model."""
    print(f"\n{'='*60}")
    print(f"Loading: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    # Print checkpoint keys to understand structure
    if isinstance(checkpoint, dict):
        print(f"Keys: {list(checkpoint.keys())}")
    
    # Try to get the model object
    model = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
    
    if hasattr(model, 'state_dict'):
        params = dict(model.state_dict())
        print(f"Model params: {len(params)}")
        for name, shape in list(params.items())[:5]:
            print(f"  {name}: {shape.shape}")
        print(f"  ... ({len(params)} total)")
    
    model_name = os.path.basename(os.path.dirname(checkpoint_path))
    export_path = os.path.join(export_dir, f"{model_name}.onnx")
    
    if hasattr(model, 'eval'):
        model.eval()
        success = export_ner_to_onnx(model, export_path, checkpoint.get('vocab', {}))
    else:
        # It's a state dict, need to reconstruct the model
        print(f"⚠️  State dict only, need model class to reconstruct")
        # Save the state dict for later manual reconstruction
        torch.save(model, export_path.replace('.onnx', '_state_dict.pt'))
        print(f"   Saved state dict for manual reconstruction")
        success = False
    
    return {
        'checkpoint': checkpoint_path,
        'model_name': model_name,
        'size_mb': os.path.getsize(checkpoint_path) / 1024 / 1024,
        'export_success': success,
        'export_path': export_path if success else None,
    }


def benchmark_pytorch(pipeline, texts, warmup=3, runs=10):
    """Benchmark PyTorch Stanza pipeline."""
    # Warmup
    for _ in range(warmup):
        for text in texts:
            pipeline(text)
    
    # Benchmark
    times = []
    for _ in range(runs):
        t0 = time.time()
        for text in texts:
            pipeline(text)
        elapsed = time.time() - t0
        times.append(elapsed / len(texts))
    
    return {
        'mean_ms': np.mean(times) * 1000,
        'std_ms': np.std(times) * 1000,
        'min_ms': np.min(times) * 1000,
        'max_ms': np.max(times) * 1000,
    }


def main():
    stanza_cache = os.path.expanduser("~/.cache/stanza/1.12.0/resources")
    
    # Find all .pt model files
    import glob
    models = sorted(glob.glob(f"{stanza_cache}/en/**/*.pt", recursive=True))
    
    print(f"Found {len(models)} English Stanza models")
    for m in models:
        print(f"  {os.path.getsize(m)/1024/1024:8.1f} MB  {m.replace(stanza_cache, '')}")
    
    # Try exporting key models
    export_dir = "/mnt/nvme/stanza-npu-test/onnx"
    results = []
    
    # Focus on NER (biggest impact) and POS
    target_models = [m for m in models if any(t in m for t in ['ner/', 'pos/', 'depparse/'])]
    
    for model_path in target_models:
        result = extract_and_export_model(model_path, export_dir)
        results.append(result)
    
    # Summary
    print(f"\n{'='*60}")
    print("EXPORT SUMMARY")
    print(f"{'='*60}")
    for r in results:
        status = "✅" if r['export_success'] else "❌"
        print(f"  {status} {r['model_name']:20s} ({r['size_mb']:.1f} MB)")
    
    # Save results
    with open("/mnt/nvme/stanza-npu-test/benchmarks/onnx_export.json", "w") as f:
        json.dump(results, f, indent=2, default=str)


if __name__ == "__main__":
    main()
