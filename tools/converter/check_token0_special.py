#!/usr/bin/env python3
"""Check what token id 0 represents in the real tokenizer/vocab."""
import sys, json
from pathlib import Path

model_path = sys.argv[1] if len(sys.argv) > 1 else \
    r"C:\Users\Win\Documents\Temp\llm_data_v3"

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(model_path)

print(f"Token id 0 decodes to: {tok.decode([0])!r}")
print(f"vocab_size: {tok.vocab_size}")
print(f"bos_token_id: {tok.bos_token_id}")
print(f"eos_token_id: {tok.eos_token_id}")
print(f"pad_token_id: {tok.pad_token_id}")

# Get the actual string for id 0 from the vocab directly
vocab = tok.get_vocab()
id_to_tok = {v: k for k, v in vocab.items()}
print(f"\nRaw vocab entry for id 0: {id_to_tok.get(0)!r}")

# Check ids 0-5 for context
print("\nFirst few vocab entries:")
for i in range(6):
    print(f"  id={i}: {id_to_tok.get(i)!r}")
