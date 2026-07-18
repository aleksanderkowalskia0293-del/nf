#!/usr/bin/env python3
"""Run this to diagnose your Granite .nfw file."""
import struct, sys

path = sys.argv[1] if len(sys.argv) > 1 else r"C:\Engines\nanoforge\weights\granite_weights\model.nfw"

print(f"Inspecting: {path}")
with open(path, "rb") as f:
    magic, version, n, res = struct.unpack("<IIII", f.read(16))
    print(f"magic=0x{magic:08X} version={version} n_tensors={n}")
    
    names = []
    for i in range(n):
        nl, = struct.unpack("<H", f.read(2))
        name = f.read(nl).decode()
        nd, = struct.unpack("<B", f.read(1))
        dims = list(struct.unpack(f"<{nd}i", f.read(4*nd)))
        ne, = struct.unpack("<q", f.read(8))
        dtype = 0
        if version == 2:
            dtype, = struct.unpack("<B", f.read(1))
        names.append(name)
        bytes_per = 2 if dtype == 1 else 4
        f.seek(ne * bytes_per, 1)
        if i % 50 == 0:
            print(f"  [{i:4d}/{n}] {name}")
    
    print(f"\nTotal tensors read: {len(names)}")
    
    # Check for critical tensors
    critical = ["embed.weight", "ln_final.weight", "ln_final.bias",
                "layers.0.ln1.weight", "layers.0.attn.q_proj.weight",
                "layers.31.ffn.fc2.weight"]
    print("\nCritical tensor check:")
    for c in critical:
        print(f"  {c:45s} {'OK' if c in names else 'MISSING'}")
    
    # Check if any names are duplicated
    dupes = [n for n in names if names.count(n) > 1]
    if dupes:
        print(f"\nDUPLICATE TENSORS: {set(dupes)}")
    
    print(f"\nFile size: {f.seek(0,2) or 0} bytes")
