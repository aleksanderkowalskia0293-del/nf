#!/usr/bin/env python3
"""
Check whether this tokenizer uses GPT-2 byte-escaping or plain UTF-8 vocab.
v2: wraps all printing in a way that survives Windows console encoding issues.
"""
import sys, json
from pathlib import Path

# Force stdout to handle unicode without crashing on Windows consoles
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

model_path = sys.argv[1] if len(sys.argv) > 1 else \
    r"C:\Users\Win\Documents\Temp\llm_data_v3"

try:
    tok_json_path = Path(model_path) / "tokenizer.json"
    print(f"Reading: {tok_json_path}")

    with open(tok_json_path, encoding='utf-8') as f:
        tok_data = json.load(f)

    model_type = tok_data.get("model", {}).get("type", "unknown")
    print(f"Tokenizer model type: {model_type}")

    vocab = tok_data.get("model", {}).get("vocab", {})
    print(f"Vocab size: {len(vocab)}")

    id_to_tok = {v: k for k, v in vocab.items()}
    print("\nSample vocab entries (id -> token, using repr to avoid console crashes):")
    for i in [0, 1, 2, 100, 500, 1000, 5000]:
        if i in id_to_tok:
            # repr() escapes everything safely, always printable
            print(f"  id={i}: {repr(id_to_tok[i])}")

    pre_tok = tok_data.get("pre_tokenizer", {})
    print(f"\npre_tokenizer type: {pre_tok.get('type', 'none')}")

    decoder = tok_data.get("decoder", {})
    print(f"decoder type: {decoder.get('type', 'none')}")

except Exception as e:
    print(f"ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
