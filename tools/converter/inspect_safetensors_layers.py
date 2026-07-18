#!/usr/bin/env python3
"""
inspect_safetensors_layers.py — Directly inspect a .safetensors file's
tensor names, independent of NanoForge's converter, to check the REAL
layer count as stored on disk (bypasses any conversion-time bugs entirely).

Usage:
  python inspect_safetensors_layers.py <path-to-model-dir-or-file>
"""
import sys, json, struct, re
from pathlib import Path

def list_safetensors_keys(path):
    with open(path, "rb") as f:
        header_size, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_size))
    return [k for k in header if k != "__metadata__"]

model_path = sys.argv[1] if len(sys.argv) > 1 else \
    r"C:\Users\Win\Documents\Temp\granite350m"

p = Path(model_path)
if p.is_dir():
    st_files = sorted(p.glob("*.safetensors"))
else:
    st_files = [p]

print(f"Found {len(st_files)} safetensors file(s)")
all_keys = []
for f in st_files:
    keys = list_safetensors_keys(f)
    print(f"  {f.name}: {len(keys)} tensors")
    all_keys.extend(keys)

print()
print(f"Total tensors across all shards: {len(all_keys)}")

# Find all layer indices actually present
layer_indices = set()
for k in all_keys:
    m = re.match(r"model\.layers\.(\d+)\.", k)
    if m:
        layer_indices.add(int(m.group(1)))

if layer_indices:
    print(f"Layer indices found: {min(layer_indices)} to {max(layer_indices)}")
    print(f"Distinct layer count: {len(layer_indices)}")
    full_range = set(range(min(layer_indices), max(layer_indices)+1))
    gaps = full_range - layer_indices
    if gaps:
        print(f"GAPS (missing layer numbers): {sorted(gaps)}")
    else:
        print("No gaps -- contiguous layer range")
else:
    print("No 'model.layers.N.' pattern found -- check key naming")
    print("Sample keys:")
    for k in all_keys[:10]:
        print(f"  {k}")

# Also check config.json's declared layer count for comparison
cfg_path = (p if p.is_dir() else p.parent) / "config.json"
if cfg_path.exists():
    with open(cfg_path) as f:
        cfg = json.load(f)
    print()
    print(f"config.json num_hidden_layers = {cfg.get('num_hidden_layers')}")
