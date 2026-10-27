#!/usr/bin/env python3
"""Re-quantise an existing .nfw (any version) into NFW v4 block-quantised weights.

    python quantize_nfw.py model.nfw model-int4.nfw --quant int4 [--group 32]
                           [--keep-embeddings-f16] [--keep-fp32]

Formats: int8 | int4 | fp8 (E4M3) | fp8_e5m2 | fp4 (E2M1) | nf4
Only 2-D weight matrices (embed/lm_head, *_proj, fc1/fc2, gate) are quantised; norms,
biases and position tables stay f16 (or f32 with --keep-fp32).
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nfw_writer import read_nfw, write_nfw, QUANT_DTYPES, is_quantizable

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--quant", required=True, choices=sorted(QUANT_DTYPES))
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--keep-embeddings-f16", action="store_true")
    ap.add_argument("--keep-fp32", action="store_true", help="non-quantised tensors stay f32 instead of f16")
    ap.add_argument("--scale-fmt", default="auto", choices=["auto", "f16", "pow2"],
                    help="NFW v5 scale storage: f16 | pow2 (2^e, no underflow; costs accuracy on well-scaled tensors) | auto (pow2 only where f16 scales fail)")
    ap.add_argument("--legacy", action="store_true", help="write the pre-v5 (NFW v4) format: f16 scales, old tie-breaking; readable by older builds")
    a = ap.parse_args()
    t = read_nfw(a.src)
    write_nfw(a.dst, t, storage_dtype="float32" if a.keep_fp32 else "float16", quant=a.quant,
              group=a.group, quant_embeddings=not a.keep_embeddings_f16, scale_fmt=a.scale_fmt, legacy=a.legacy)
    # report reconstruction error per tensor class
    r = read_nfw(a.dst); worst = 0.0
    for k, v in t.items():
        if is_quantizable(k, v):
            e = float(np.sqrt(((r[k] - v) ** 2).mean()) / max(np.sqrt((v ** 2).mean()), 1e-30)); worst = max(worst, e)
    with open(a.dst, "rb") as _f: _ver = int.from_bytes(_f.read(8)[4:8], "little")
    print(f"  written NFW v{_ver} (scale-fmt={a.scale_fmt}{', legacy' if a.legacy else ''})")
    print(f"  src {os.path.getsize(a.src)/2**20:.1f} MB -> dst {os.path.getsize(a.dst)/2**20:.1f} MB; "
          f"worst relative RMS error on quantised tensors: {worst:.4f}")

if __name__ == "__main__":
    main()
