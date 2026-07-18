#!/usr/bin/env python3
"""Dump the first N vocab entries from a converted .nft file for comparison
against the real tokenizer.json vocab."""
import struct, sys

path = sys.argv[1] if len(sys.argv) > 1 else \
    r"C:\Engines\nanoforge\weights\granite350m\tokenizer.nft"

with open(path, "rb") as f:
    magic, version, n_tokens, reserved = struct.unpack("<IIII", f.read(16))
    print(f"magic=0x{magic:08X} n_tokens={n_tokens}")

    tokens = []
    for i in range(n_tokens):
        nl, = struct.unpack("<H", f.read(2))
        raw = f.read(nl)
        tokens.append(raw)

    n_merges, = struct.unpack("<I", f.read(4))
    print(f"n_merges={n_merges}")

print("\nFirst 10 tokens as stored in .nft (raw bytes, then attempted decode):")
for i in range(10):
    raw = tokens[i]
    try:
        decoded = raw.decode('utf-8')
    except:
        decoded = f"<undecodable: {raw!r}>"
    print(f"  id={i}: raw_bytes={raw!r}  decoded={decoded!r}")
