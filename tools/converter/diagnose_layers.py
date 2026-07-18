#!/usr/bin/env python3
"""
diagnose_layers.py — Check for layer-count mismatches between config.json
and the actual tensors stored in a .nfw file.

Usage:
  python diagnose_layers.py <path-to-model.nfw>
"""
import struct, sys, json, re
from pathlib import Path

nfw_path = sys.argv[1] if len(sys.argv) > 1 else \
    r"C:\Engines\nanoforge\weights\granite350m\model.nfw"

cfg_path = Path(nfw_path).parent / "config.json"

print(f"Checking: {nfw_path}")
print(f"Config:   {cfg_path}")
print()

# Read config.json's n_layers
declared_n_layers = None
if cfg_path.exists():
    with open(cfg_path) as f:
        cfg = json.load(f)
    declared_n_layers = cfg.get("n_layers")
    print(f"config.json says n_layers = {declared_n_layers}")
else:
    print("config.json NOT FOUND")
print()

# Scan the .nfw file for all "layers.N." tensor names, find max N
layer_indices = set()
tensor_names = []

with open(nfw_path, "rb") as f:
    magic, version, n, res = struct.unpack("<IIII", f.read(16))
    print(f"File header: magic=0x{magic:08X} version={version} n_tensors={n}")
    print()

    for i in range(n):
        nl, = struct.unpack("<H", f.read(2))
        name = f.read(nl).decode()
        nd, = struct.unpack("<B", f.read(1))
        dims = list(struct.unpack(f"<{nd}i", f.read(4*nd)))
        ne, = struct.unpack("<q", f.read(8))
        dtype = 0
        if version == 2:
            dtype, = struct.unpack("<B", f.read(1))
        tensor_names.append(name)

        m = re.match(r"layers\.(\d+)\.", name)
        if m:
            layer_indices.add(int(m.group(1)))

        bytes_per = 2 if dtype == 1 else 4
        f.seek(ne * bytes_per, 1)

max_layer = max(layer_indices) if layer_indices else -1
min_layer = min(layer_indices) if layer_indices else -1
n_distinct_layers = len(layer_indices)

print(f"Layer indices found in file: {min_layer} to {max_layer}")
print(f"Distinct layer count: {n_distinct_layers}")
print()

if declared_n_layers is not None:
    expected_max = declared_n_layers - 1
    if max_layer == expected_max:
        print(f"OK: max layer index ({max_layer}) matches config.json's "
              f"n_layers-1 ({expected_max})")
    else:
        print(f"*** MISMATCH ***")
        print(f"  config.json says n_layers={declared_n_layers} "
              f"(expects layers 0..{expected_max})")
        print(f"  but file actually contains layers 0..{max_layer}")
        if max_layer > expected_max:
            print(f"  => file has MORE layers than config.json declares")
            print(f"  => FIX: config.json's n_layers should be {max_layer+1}, not {declared_n_layers}")
        else:
            print(f"  => file has FEWER layers than config.json declares")
            print(f"  => some layer's tensors are missing from the file")

# Check for gaps (missing layer numbers in the middle)
if layer_indices:
    full_range = set(range(min_layer, max_layer+1))
    gaps = full_range - layer_indices
    if gaps:
        print()
        print(f"*** GAPS: these layer indices are MISSING entirely: {sorted(gaps)}")

# For the specific failing layer, show what tensors DO exist for it
print()
target_layer = 28
target_tensors = [n for n in tensor_names if n.startswith(f"layers.{target_layer}.")]
print(f"Tensors found for layers.{target_layer}.*: {len(target_tensors)}")
for t in sorted(target_tensors)[:20]:
    print(f"  {t}")

# Compare tensor count for a KNOWN GOOD layer (e.g. layer 0) vs the failing one
print()
layer0_tensors = [n for n in tensor_names if n.startswith("layers.0.")]
print(f"Tensors found for layers.0.* (reference): {len(layer0_tensors)}")
for t in sorted(layer0_tensors):
    print(f"  {t}")
