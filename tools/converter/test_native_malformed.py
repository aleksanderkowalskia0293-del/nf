#!/usr/bin/env python3
"""Malformed / hostile checkpoints must make the NATIVE loader fail with a message, never crash.
Usage: test_native_malformed.py --dump ./moe_logits_dump      (best run with an ASAN/UBSAN build)"""
import argparse, json, struct, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import test_moe_convert as T


def good(fam="llama"):
    cfg, t, _ = T.build(fam, np.random.default_rng(3))
    return cfg, t


def raw_st(header_obj_or_bytes, data=b"", hlen_override=None):
    h = header_obj_or_bytes if isinstance(header_obj_or_bytes, bytes) else json.dumps(header_obj_or_bytes).encode()
    return struct.pack("<Q", len(h) if hlen_override is None else hlen_override) + h + data


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dump", required=True); a = ap.parse_args()
    cases = []  # (label, builder(dir) , expected substring in stderr or None for 'any clean failure')

    def case(label, expect=None):
        def deco(fn): cases.append((label, fn, expect)); return fn
        return deco

    def base(d, cfg=None, t=None, **kw):
        cfg0, t0 = good(); cfg = cfg or cfg0; t = t or t0
        T.write_checkpoint(d, cfg, t, **kw)

    @case("empty directory", "no .safetensors")
    def _(d): d.mkdir(parents=True, exist_ok=True)

    @case("missing config.json", "config.json")
    def _(d):
        base(d); (d / "config.json").unlink()

    @case("truncated data", "outside the file")
    def _(d):
        base(d); f = d / "model.safetensors"; f.write_bytes(f.read_bytes()[:-5000])

    @case("file shorter than 8 bytes", "too short")
    def _(d): d.mkdir(parents=True, exist_ok=True); (d / "model.safetensors").write_bytes(b"abc"); json.dump(good()[0], open(d / "config.json", "w"))

    @case("header length larger than file", "header length")
    def _(d):
        d.mkdir(parents=True, exist_ok=True); (d / "model.safetensors").write_bytes(raw_st({}, b"", hlen_override=10**9)); json.dump(good()[0], open(d / "config.json", "w"))

    @case("header length 2^63", "header length")
    def _(d):
        d.mkdir(parents=True, exist_ok=True); (d / "model.safetensors").write_bytes(raw_st({}, b"", hlen_override=2**63)); json.dump(good()[0], open(d / "config.json", "w"))

    @case("header is not JSON", "JSON")
    def _(d):
        d.mkdir(parents=True, exist_ok=True); (d / "model.safetensors").write_bytes(raw_st(b"{not json")); json.dump(good()[0], open(d / "config.json", "w"))

    @case("JSON nested 10000 deep", "too deep")
    def _(d):
        d.mkdir(parents=True, exist_ok=True); (d / "model.safetensors").write_bytes(raw_st(b"[" * 10000)); json.dump(good()[0], open(d / "config.json", "w"))

    for label, hdr in [
        ("offsets beyond file", {"model.embed_tokens.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 10**12]}}),
        ("negative offset", {"model.embed_tokens.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [-8, 8]}}),
        ("end before begin", {"model.embed_tokens.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [16, 0]}}),
        ("shape/dtype size mismatch", {"model.embed_tokens.weight": {"dtype": "F32", "shape": [3, 3], "data_offsets": [0, 16]}}),
        ("shape overflow", {"model.embed_tokens.weight": {"dtype": "F32", "shape": [2**31 - 1] * 4, "data_offsets": [0, 16]}}),
        ("negative dim", {"model.embed_tokens.weight": {"dtype": "F32", "shape": [-1, 4], "data_offsets": [0, 16]}}),
        ("unknown dtype", {"model.embed_tokens.weight": {"dtype": "F7", "shape": [2, 2], "data_offsets": [0, 16]}}),
        ("missing fields", {"model.embed_tokens.weight": {"dtype": "F32"}}),
    ]:
        def mk(hdr=hdr):
            def f(d):
                d.mkdir(parents=True, exist_ok=True); (d / "model.safetensors").write_bytes(raw_st(hdr, b"\0" * 16)); json.dump(good()[0], open(d / "config.json", "w"))
            return f
        cases.append((label, mk(), None))

    @case("unsupported architecture (gpt2)", "does not support model_type")
    def _(d):
        cfg, t = good(); cfg["model_type"] = "gpt2"; base(d, cfg, t)

    @case("QK-norm tensor present", "QK-norm")
    def _(d):
        cfg, t = good(); t["model.layers.0.self_attn.q_norm.weight"] = np.ones(T.HD, np.float32); base(d, cfg, t)

    @case("Mamba layers", "Mamba")
    def _(d):
        cfg, t = good(); cfg["model_type"] = "granitemoehybrid"; cfg["layer_types"] = ["attention", "mamba"]; base(d, cfg, t)

    @case("quantised (int32) weight", "dtype")
    def _(d):
        cfg, t = good(); base(d, cfg, t)
        f = d / "model.safetensors"; b = f.read_bytes(); n = struct.unpack("<Q", b[:8])[0]
        f.write_bytes(b[:8] + b[8:8 + n].replace(b'"F32"', b'"I32"', 1) + b[8 + n:])

    @case("layer missing vs config", "lacks layer")
    def _(d):
        cfg, t = good(); cfg["num_hidden_layers"] = 5; base(d, cfg, t)

    @case("hidden_size inconsistent with weights")
    def _(d):
        cfg, t = good(); cfg["hidden_size"] = 48; base(d, cfg, t)

    @case("expert count larger than the checkpoint has")
    def _(d):
        cfg, t = build_moe_bad(); base(d, cfg, t)

    def build_moe_bad():
        cfg, t, _ = T.build("mixtral", np.random.default_rng(1)); cfg["num_local_experts"] = T.E + 3
        return cfg, t

    @case("config.json is not an object", "not a JSON object")
    def _(d):
        base(d); json.dump([1, 2, 3], open(d / "config.json", "w"))

    @case("duplicate mapping (two names -> embed)", None)
    def _(d):
        cfg, t = good(); t["embed_tokens.weight"] = t["model.embed_tokens.weight"]; base(d, cfg, t)  # unknown name -> skipped, must still load or fail cleanly

    ok = True
    for label, fn, expect in cases:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "m"; fn(d)
            r = subprocess.run([a.dump, str(d), str(Path(td) / "o.f32")] + [str(x) for x in T.CTX], capture_output=True, text=True)
            crashed = r.returncode < 0 or "AddressSanitizer" in r.stderr or "runtime error" in r.stderr
            loaded = r.returncode == 0
            msg_ok = (expect is None) or (expect.lower() in r.stderr.lower())
            good_case = (not crashed) and (loaded or r.returncode in (3, 4)) and (msg_ok or loaded)
            if expect and loaded: good_case = False   # must have been rejected
            print(f"[{'OK' if good_case else 'FAIL'}] {label:44s} -> {'loaded' if loaded else 'rejected'}{' CRASH' if crashed else ''}")
            if not good_case: print("     rc", r.returncode, r.stderr[-300:].replace("\n", " | ")); ok = False
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
