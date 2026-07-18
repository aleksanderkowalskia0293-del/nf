#!/usr/bin/env python3
"""patch_config.py — Add RoPE settings to existing config.json"""
import json, sys
from pathlib import Path

path = sys.argv[1] if len(sys.argv) > 1 else        r"C:\Engines\nanoforge\weights\granite_weights\config.json"

with open(path) as f:
    cfg = json.load(f)

# Granite 3B 128k uses RoPE with theta=10,000,000
cfg["pos_embedding"] = "rotary"
cfg["rope_theta"]    = 10000000.0

with open(path, "w") as f:
    json.dump(cfg, f, indent=2)

print(f"Patched {path}")
print(f"  pos_embedding = rotary")
print(f"  rope_theta    = {cfg['rope_theta']}")
