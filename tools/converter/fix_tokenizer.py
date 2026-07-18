#!/usr/bin/env python3
"""
fix_tokenizer.py — Rebuild tokenizer.nft with correct byte decoding.

Granite (and GPT-2 style) tokenizers store tokens using a unicode escape
where each byte 0x00-0xFF maps to a specific unicode character.
This script reads the original tokenizer.json and writes a corrected .nft
where tokens are stored as their actual UTF-8 byte sequences.

Usage:
  python fix_tokenizer.py --tok-dir C:\\Engines\\nanoforge\\weights\\granite_weights
"""
import argparse
import json
import sys
import struct
from pathlib import Path


def bytes_to_unicode():
    """GPT-2 / Granite bytes_to_unicode mapping: byte -> unicode codepoint."""
    bs = list(range(ord('!'), ord('~')+1)) + \
         list(range(ord('¡'), ord('¬')+1)) + \
         list(range(ord('®'), ord('ÿ')+1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    # Returns: unicode_codepoint -> byte_value
    return dict(zip(cs, bs))


def decode_gpt_token(token_str: str, u2b: dict) -> bytes:
    """Convert GPT-style BPE token string to raw bytes."""
    try:
        return bytes(u2b[ord(c)] for c in token_str)
    except KeyError:
        # Not a pure BPE token (e.g. special token) — encode as UTF-8
        return token_str.encode('utf-8', errors='replace')


NFT_MAGIC   = 0x4E465446
NFT_VERSION = 1


def write_nft(path: str, vocab_bytes: list, merges: list,
              bos_id: int, eos_id: int, pad_id: int) -> None:
    with open(path, 'wb') as f:
        f.write(struct.pack('<IIII', NFT_MAGIC, NFT_VERSION, len(vocab_bytes), 0))
        for tok_bytes in vocab_bytes:
            f.write(struct.pack('<H', len(tok_bytes)))
            f.write(tok_bytes)
        f.write(struct.pack('<I', len(merges)))
        for a, b in merges:
            f.write(struct.pack('<II', a, b))


def main():
    parser = argparse.ArgumentParser(description="Fix Granite tokenizer.nft")
    parser.add_argument('--tok-dir', required=True,
                        help='Directory containing tokenizer.json and tokenizer.nft')
    args = parser.parse_args()

    tok_dir = Path(args.tok_dir)
    tok_json_path = tok_dir / 'tokenizer.json'
    nft_out_path  = tok_dir / 'tokenizer.nft'

    if not tok_json_path.exists():
        sys.exit(f"tokenizer.json not found in {tok_dir}")

    print(f"Loading {tok_json_path} ...")
    with open(tok_json_path, encoding='utf-8') as f:
        tok_data = json.load(f)

    u2b = bytes_to_unicode()

    # Extract vocab: {token_str: id}
    model_data = tok_data.get('model', {})
    vocab_dict  = model_data.get('vocab', {})
    if not vocab_dict:
        # Try top-level
        vocab_dict = tok_data.get('vocab', {})

    if not vocab_dict:
        sys.exit("Could not find vocab in tokenizer.json")

    vocab_size = max(vocab_dict.values()) + 1
    print(f"Vocab size: {vocab_size}")

    # Build id -> raw bytes list
    vocab_bytes = [b'<unk>'] * vocab_size
    for token_str, idx in vocab_dict.items():
        if 0 <= idx < vocab_size:
            vocab_bytes[idx] = decode_gpt_token(token_str, u2b)

    # Extract BPE merges: list of "a b" strings
    merges_raw = model_data.get('merges', [])
    print(f"Merges: {len(merges_raw)}")

    # Build merge pairs as (id_a, id_b)
    str_to_id = {v: k for k, v in vocab_dict.items()}
    # We need token_str -> id lookup
    tok_to_id = vocab_dict

    merges = []
    for merge_str in merges_raw:
        if isinstance(merge_str, str):
            parts = merge_str.split(' ', 1)
            if len(parts) == 2:
                ia = tok_to_id.get(parts[0], -1)
                ib = tok_to_id.get(parts[1], -1)
                if ia >= 0 and ib >= 0:
                    merges.append((ia, ib))

    # Get special token ids
    added_tokens = tok_data.get('added_tokens', [])
    special = {}
    for t in added_tokens:
        special[t['content']] = t['id']

    # Also check tokenizer_config.json
    tok_cfg_path = tok_dir / 'tokenizer_config.json'
    bos_id = 0; eos_id = 0; pad_id = 0
    if tok_cfg_path.exists():
        with open(tok_cfg_path) as f:
            tc = json.load(f)
        def get_tok_id(key):
            v = tc.get(key)
            if isinstance(v, int): return v
            if isinstance(v, dict): return v.get('id', 0)
            if isinstance(v, str):  return tok_to_id.get(v, 0)
            return 0
        bos_id = get_tok_id('bos_token')
        eos_id = get_tok_id('eos_token')
        pad_id = get_tok_id('pad_token') or 0

    print(f"bos_id={bos_id}  eos_id={eos_id}  pad_id={pad_id}")

    # Verify round-trip for a few tokens
    test_tokens = ['int', 'Ġmain', 'Ġ()', '{', 'Ċ']
    print("\nToken decode verification:")
    for t in test_tokens:
        if t in tok_to_id:
            idx = tok_to_id[t]
            raw = vocab_bytes[idx]
            try:
                decoded = raw.decode('utf-8')
            except:
                decoded = repr(raw)
            print(f"  '{t}' (id={idx}) -> {repr(decoded)}")

    # Write fixed .nft
    write_nft(str(nft_out_path), vocab_bytes, merges, bos_id, eos_id, pad_id)
    print(f"\nWritten: {nft_out_path}")
    print(f"  {vocab_size} tokens, {len(merges)} merges")
    print("\nDone. Retry inference with the same command.")


if __name__ == '__main__':
    main()
