"""
diag_convert.py — Run this on your laptop FIRST to see exactly why
convert_gpt2.py produced no output.

Usage:
  python diag_convert.py
"""
import sys

print("Python version:", sys.version)
print()

print("Checking torch...")
try:
    import torch
    print(f"  OK: torch {torch.__version__}")
except ImportError as e:
    print(f"  MISSING: {e}")
    print(f"  Fix: pip install torch --index-url https://download.pytorch.org/whl/cpu")

print()
print("Checking transformers...")
try:
    import transformers
    print(f"  OK: transformers {transformers.__version__}")
except ImportError as e:
    print(f"  MISSING: {e}")
    print(f"  Fix: pip install transformers")

print()
print("Checking model directory contents...")
import os
model_dir = r"C:\Users\Oluś\Documents\Temp\llm_data_v2"
if os.path.isdir(model_dir):
    files = os.listdir(model_dir)
    print(f"  Directory exists: {model_dir}")
    print(f"  Contents ({len(files)} files):")
    for f in sorted(files):
        path = os.path.join(model_dir, f)
        size = os.path.getsize(path)
        print(f"    {f}  ({size:,} bytes)")
    if "model.safetensors" not in files:
        print()
        print("  *** model.safetensors is MISSING from this directory! ***")
        print("  *** This is almost certainly the actual problem. ***")
else:
    print(f"  *** DIRECTORY DOES NOT EXIST: {model_dir} ***")
    print(f"  *** Check the path is correct. ***")

print()
print("If everything above looks OK, try running convert_gpt2.py again")
print("and check BOTH stdout and stderr — sys.exit() messages go to stderr,")
print("which some terminal setups don't show by default.")
