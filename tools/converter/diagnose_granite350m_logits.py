#!/usr/bin/env python3
"""
diagnose_granite350m_logits.py — Compare NanoForge's logits against a real
transformers forward pass for the SAME prompt, to isolate which part of
the pipeline (embedding scaling, attention, MLP split, residual scaling,
logits scaling) is producing wrong output.

Requires: transformers, torch (same environment used for conversion)

Usage:
  python diagnose_granite350m_logits.py --model <path-to-original-hf-checkpoint>
"""
import argparse
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("Loading real HF model (float32)...")
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()
    tok = AutoTokenizer.from_pretrained(args.model)

    prompt = "int main() {"
    ids = tok(prompt, return_tensors="pt")["input_ids"]
    print(f"Prompt token ids: {ids.tolist()}")

    with torch.no_grad():
        out = model(ids)
        logits = out.logits[0, -1, :]  # last token's logits

    print(f"\nReal HF model logits stats:")
    print(f"  shape: {logits.shape}")
    print(f"  min: {logits.min().item():.4f}  max: {logits.max().item():.4f}")
    print(f"  mean: {logits.mean().item():.4f}  std: {logits.std().item():.4f}")

    top5 = torch.topk(logits, 5)
    print(f"\nTop-5 tokens (real HF model):")
    for val, idx in zip(top5.values, top5.indices):
        tok_str = tok.decode([idx.item()])
        print(f"  id={idx.item():6d}  logit={val.item():8.4f}  token={tok_str!r}")

    argmax_id = logits.argmax().item()
    print(f"\nArgmax token: id={argmax_id}, decoded={tok.decode([argmax_id])!r}")

    # Also check: what id does "!" map to, for comparison
    bang_ids = tok.encode("!", add_special_tokens=False)
    print(f"\n'!' encodes to token id(s): {bang_ids}")

if __name__ == "__main__":
    main()
