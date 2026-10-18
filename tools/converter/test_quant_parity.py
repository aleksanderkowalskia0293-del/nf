#!/usr/bin/env python3
"""Python <-> C++ quantiser parity (D1/D2) and NFW v5 file round-trip.
   usage: python test_quant_parity.py <test_qformat> <test_quant>
Bit-for-bit: codes AND scales from nfw_writer.quantize_matrix must equal quant::quantize_row for
midpoints, negative midpoints, signed zero, and random multi-scale data, in f16 and pow2 scale formats."""
import sys, subprocess, tempfile, os
import numpy as np
import nfw_writer as w

TQ, TQUANT = sys.argv[1], sys.argv[2]
FORMATS = {"int8": w.DTYPE_INT8, "int4": w.DTYPE_INT4, "e4m3": w.DTYPE_FP8_E4M3,
           "e5m2": w.DTYPE_FP8_E5M2, "fp4": w.DTYPE_FP4_E2M1, "nf4": w.DTYPE_NF4}
fails = 0
def check(ok, msg):
    global fails
    if not ok: fails += 1; print("FAIL:", msg)

def cpp_quant(dt, sfmt, a, G):
    N, K = a.shape
    with tempfile.TemporaryDirectory() as d:
        i, o = os.path.join(d, "in.f32"), os.path.join(d, "out.bin")
        a.astype(np.float32).tofile(i)
        subprocess.run([TQ, "quant", str(dt), str(sfmt), "0", i, str(N), str(K), str(G), o], check=True)
        raw = open(o, "rb").read()
    cb = (N * ((K + 1) // 2 if dt in w._4BIT else K) + 1) & ~1
    return raw[:cb], raw[cb:]

def midpoint_inputs(dt):
    div = np.float32(w._DIV[dt])
    if dt in (w.DTYPE_INT8, w.DTYPE_INT4):
        lo, hi = (-127, 127) if dt == w.DTYPE_INT8 else (-8, 7)
        mids = np.arange(lo, hi, dtype=np.float32) + np.float32(0.5)
    else:
        gv, _ = w._grid(dt); mids = ((gv[:-1].astype(np.float64) + gv[1:]) * 0.5).astype(np.float32)
    v = np.concatenate([mids, np.nextafter(mids, np.float32(1e30)), np.nextafter(mids, np.float32(-1e30)),
                        np.array([0.0, -0.0, 1e-9, -1e-9, 1e-30], np.float32)])
    v = np.concatenate([v, -v]); v = v[np.abs(v) <= div]
    pad = (-len(v)) % 31
    v = np.concatenate([v, np.zeros(pad, np.float32)]).reshape(-1, 31)
    return np.concatenate([np.full((v.shape[0], 1), div, np.float32), v], axis=1)     # block amax == div -> scale 1

rng = np.random.default_rng(42)
for name, dt in FORMATS.items():
    for sfmt in (w.SFMT_F16, w.SFMT_POW2):
        a = midpoint_inputs(dt)
        pc, ps = w.quantize_matrix(a, dt, 32, sfmt); cc, cs = cpp_quant(dt, sfmt, a, 32)
        check(pc == cc and ps == cs, f"{name} sfmt={sfmt} midpoint/ties/signed-zero: python != C++ ({sum(x!=y for x,y in zip(pc,cc))} code bytes differ)")
        # random data spanning 1e-30 .. 6e4 so scales (f16 and pow2) are exercised, odd K and group
        for K, G in ((100, 32), (33, 16), (70, 48)):
            amax = 10.0 ** rng.uniform(-30, 4.8, size=(64, 1)); r = (rng.normal(0, 1, (64, K)) * amax).astype(np.float32)
            if sfmt == w.SFMT_F16: r = np.where(np.abs(r) < 1e-7, 0, r).astype(np.float32)      # f16 scales flush below ~1e-7: keep inputs sane
            pc, ps = w.quantize_matrix(r, dt, G, sfmt); cc, cs = cpp_quant(dt, sfmt, r, G)
            check(pc == cc and ps == cs, f"{name} sfmt={sfmt} K={K} G={G} random multi-scale: python != C++")

# D2 (python): no non-zero block decodes to all zeros, bounded error, with pow2 scales
bounds = {"int8": .0085, "int4": .16, "e4m3": .04, "e5m2": .08, "fp4": .20, "nf4": .20}
for name, dt in FORMATS.items():
    for amax in (1e-30, 1e-7, 1e-5, 1e-3, 0.1, 1, 1e3, 6e4):
        x = (rng.uniform(-1, 1, (64, 32)) * amax).astype(np.float32); x[:, 0] = amax
        cb, sb = w.quantize_matrix(x, dt, 32, w.SFMT_POW2); y = w.dequantize_matrix(cb, sb, 64, 32, dt, 32, w.SFMT_POW2)
        rel = np.linalg.norm((y - x).astype(np.float64)) / np.linalg.norm(x.astype(np.float64))
        check(rel < bounds[name] and (np.abs(y).max(axis=1) > 0).all(), f"D2 {name} amax={amax}: relRMS={rel:.3g}")
# auto policy picks pow2 for the failing regime and f16 for well-scaled tensors (no silent accuracy loss)
tiny = (rng.normal(0, 1, (64, 256)) * 1e-7).astype(np.float32); ok_ = (rng.normal(0, 1, (64, 256)) * 1.0).astype(np.float32)
check(w.choose_scale_fmt(tiny, w.DTYPE_FP8_E5M2) == w.SFMT_POW2 and w.choose_scale_fmt(ok_, w.DTYPE_INT8) == w.SFMT_F16, "auto scale policy")

# NFW v5 / v4(legacy) file round trip: python writer -> C++ loader (test_quant dump) == python reader
for legacy in (False, True):
    for q in ("int8", "int4", "fp8", "fp8_e5m2", "fp4", "nf4"):
        for scale in (("auto", "pow2") if not legacy else ("auto",)):
            t = {"layers.0.attn.q_proj.weight": (rng.normal(0, 1, (6, 70)) * 3e-4).astype(np.float32),
                 "layers.0.ln.weight": np.ones(70, np.float32)}
            with tempfile.TemporaryDirectory() as d:
                p, o = os.path.join(d, "m.nfw"), os.path.join(d, "o.f32")
                w.write_nfw(p, t, quant=q, verbose=False, scale_fmt=scale, legacy=legacy)
                ver = int.from_bytes(open(p, "rb").read(8)[4:8], "little"); check(ver == (4 if legacy else 5), f"version {ver}")
                subprocess.run([TQUANT, p, o], check=True, stdout=subprocess.DEVNULL)
                cpp = np.fromfile(o, np.float32); pr = w.read_nfw(p)
                py = np.concatenate([pr[k].ravel() for k in sorted(pr)])
                check(cpp.shape == py.shape and np.array_equal(cpp.view(np.uint32), py.view(np.uint32)),
                      f"file roundtrip {q} scale={scale} legacy={legacy}: C++ loader != python reader")
print("test_quant_parity:", "OK" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
