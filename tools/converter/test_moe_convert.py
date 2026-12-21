#!/usr/bin/env python3
"""
End-to-end MoE check: synthetic HF-style checkpoints -> convert_safetensors.py -> NanoForge engine
vs an independent numpy forward pass written from the HF model definitions.

Families: dense llama (control), mixtral (per-expert names), mixtral fused (transformers>=5 3-D
tensors), qwen2_moe (shared expert + sigmoid gate, one dense layer), granitemoe (fused input_linear),
granitemoehybrid (experts + shared_mlp).

Needs a compiled harness:  g++ -std=c++17 -O2 -mavx2 -mfma -DNF_BUILD_DLL -Iinclude -Iinclude/model \
    -Iinclude/backend -Iinclude/api -Iinclude/agent tests/moe_logits_dump.cpp src/api/nanoforge_api.cpp \
    -o moe_logits_dump -pthread
Usage: test_moe_convert.py --dump ./moe_logits_dump
"""
import argparse, json, struct, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
D, H, KV, L, V, E, K, FF, SFF = 32, 4, 2, 2, 50, 4, 2, 24, 16
HD = D // H
EPS, THETA = 1e-5, 10000.0
CTX = [3, 17, 4, 4, 41, 8, 29]


def round_bf16(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)   # round-to-nearest-even to bf16
    return u.view(np.float32)


def quantize_for(dtype, a):
    """the values a checkpoint of this dtype actually contains (what the reference must use)"""
    if dtype == "F16": return a.astype(np.float16).astype(np.float32)
    if dtype == "BF16": return round_bf16(a)
    return np.asarray(a, np.float32)


def encode(dtype, a):
    a = quantize_for(dtype, a)
    if dtype == "F16": return a.astype(np.float16).tobytes()
    if dtype == "BF16": return (np.ascontiguousarray(a).view(np.uint32) >> 16).astype(np.uint16).tobytes()
    return a.astype(np.float32).tobytes()


def write_safetensors(path, tensors, dtype="F32", misalign=False):
    hdr, off, blobs = {}, 0, []
    for k, a in tensors.items():
        b = encode(dtype, a)
        hdr[k] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        off += len(b); blobs.append(b)
    h = json.dumps(hdr).encode()
    # normal files pad the header to 8 bytes; `misalign` makes the data start 1 mod 4 on purpose
    h += b" " * (((8 - len(h) % 8) % 8) if not misalign else ((2 - len(h)) % 4))
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h)
        for b in blobs: f.write(b)


def build(family, rng):
    """returns (hf_config, tensors, per-layer mlp spec used by the reference)"""
    r = lambda *s, sd=0.25: rng.normal(0, sd, s).astype(np.float32)
    cfg = dict(hidden_size=D, num_attention_heads=H, num_key_value_heads=KV, num_hidden_layers=L,
               vocab_size=V, max_position_embeddings=64, rms_norm_eps=EPS, rope_theta=THETA,
               tie_word_embeddings=False, bos_token_id=1, eos_token_id=2)
    t = {"model.embed_tokens.weight": r(V, D, sd=0.6), "model.norm.weight": 1 + r(D, sd=0.1),
         "lm_head.weight": r(V, D, sd=0.4)}
    spec = []
    bias = family == "qwen2_moe"
    for l in range(L):
        p = f"model.layers.{l}."
        t[p + "input_layernorm.weight"] = 1 + r(D, sd=0.1)
        t[p + "post_attention_layernorm.weight"] = 1 + r(D, sd=0.1)
        t[p + "self_attn.q_proj.weight"] = r(D, D); t[p + "self_attn.k_proj.weight"] = r(KV * HD, D)
        t[p + "self_attn.v_proj.weight"] = r(KV * HD, D); t[p + "self_attn.o_proj.weight"] = r(D, D)
        if bias:
            for n, s in (("q", D), ("k", KV * HD), ("v", KV * HD)): t[p + f"self_attn.{n}_proj.bias"] = r(s, sd=0.1)
        ex = lambda: dict(gate=r(FF, D), up=r(FF, D), down=r(D, FF))   # one SwiGLU MLP
        if family == "llama":
            m = ex(); spec.append(dict(kind="dense", mlp=m))
            t[p + "mlp.gate_proj.weight"], t[p + "mlp.up_proj.weight"], t[p + "mlp.down_proj.weight"] = m["gate"], m["up"], m["down"]
            continue
        if family == "qwen2_moe" and l == 0:   # mlp_only_layers=[0]: a dense layer in a MoE model
            m = ex(); spec.append(dict(kind="dense", mlp=m))
            t[p + "mlp.gate_proj.weight"], t[p + "mlp.up_proj.weight"], t[p + "mlp.down_proj.weight"] = m["gate"], m["up"], m["down"]
            continue
        router = r(E, D, sd=1.0); exps = [ex() for _ in range(E)]
        s = dict(kind="moe", router=router, experts=exps, norm=True, shared=None, sgate=None)
        if family == "mixtral":
            t[p + "block_sparse_moe.gate.weight"] = router
            for e, m in enumerate(exps):
                t[p + f"block_sparse_moe.experts.{e}.w1.weight"] = m["gate"]
                t[p + f"block_sparse_moe.experts.{e}.w3.weight"] = m["up"]
                t[p + f"block_sparse_moe.experts.{e}.w2.weight"] = m["down"]
        elif family == "mixtral_fused":
            t[p + "mlp.gate.weight"] = router
            t[p + "mlp.experts.gate_up_proj"] = np.stack([np.concatenate([m["gate"], m["up"]], 0) for m in exps])
            t[p + "mlp.experts.down_proj"] = np.stack([m["down"] for m in exps])
        elif family == "qwen2_moe":
            s["norm"] = False
            t[p + "mlp.gate.weight"] = router
            for e, m in enumerate(exps):
                t[p + f"mlp.experts.{e}.gate_proj.weight"], t[p + f"mlp.experts.{e}.up_proj.weight"], t[p + f"mlp.experts.{e}.down_proj.weight"] = m["gate"], m["up"], m["down"]
            sh = ex(); s["shared"] = sh; s["sgate"] = r(1, D, sd=0.8)
            t[p + "mlp.shared_expert.gate_proj.weight"], t[p + "mlp.shared_expert.up_proj.weight"], t[p + "mlp.shared_expert.down_proj.weight"] = sh["gate"], sh["up"], sh["down"]
            t[p + "mlp.shared_expert_gate.weight"] = s["sgate"]
        elif family in ("granitemoe", "granitemoehybrid"):
            t[p + "block_sparse_moe.router.layer.weight"] = router
            t[p + "block_sparse_moe.input_linear.weight"] = np.stack([np.concatenate([m["gate"], m["up"]], 0) for m in exps])
            t[p + "block_sparse_moe.output_linear.weight"] = np.stack([m["down"] for m in exps])
            if family == "granitemoehybrid":
                sh = dict(gate=r(SFF, D), up=r(SFF, D), down=r(D, SFF)); s["shared"] = sh
                t[p + "shared_mlp.input_linear.weight"] = np.concatenate([sh["gate"], sh["up"]], 0)
                t[p + "shared_mlp.output_linear.weight"] = sh["down"]
        spec.append(s)
    if family != "llama":
        cfg.update(num_experts_per_tok=K)
        if family in ("mixtral", "mixtral_fused", "granitemoe", "granitemoehybrid"): cfg["num_local_experts"] = E
        if family == "qwen2_moe": cfg.update(num_experts=E, moe_intermediate_size=FF, norm_topk_prob=False)
    cfg["intermediate_size"] = FF
    if family == "granitemoehybrid": cfg["shared_intermediate_size"] = SFF
    cfg["model_type"] = {"mixtral_fused": "mixtral"}.get(family, family)
    return cfg, t, spec


# ---------------- numpy reference (HF semantics) ----------------
f16 = lambda a: np.asarray(a, np.float32).astype(np.float16).astype(np.float32)   # the .nfw stores f16
silu = lambda x: x / (1 + np.exp(-x))
def rms(x, w): return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w
_R = {"f": f16}
def mlp(x, m): return (silu(x @ _R["f"](m["gate"]).T) * (x @ _R["f"](m["up"]).T)) @ _R["f"](m["down"]).T

def reference(t, spec, tokens, has_bias, round16=True):
    R = f16 if round16 else (lambda a: np.asarray(a, np.float32))
    _R["f"] = R
    g = lambda k: R(t[k])
    x = g("model.embed_tokens.weight")[tokens]; T = len(tokens)
    inv = THETA ** (-np.arange(0, HD, 2) / HD); ang = np.outer(np.arange(T), inv); ang = np.concatenate([ang, ang], 1)
    cos, sin = np.cos(ang), np.sin(ang)
    def rope(z):  # z [T, heads, HD]; HF rotate_half
        h = HD // 2; rot = np.concatenate([-z[..., h:], z[..., :h]], -1)
        return z * cos[:, None, :] + rot * sin[:, None, :]
    for l in range(L):
        p = f"model.layers.{l}."
        h = rms(x, g(p + "input_layernorm.weight"))
        lin = lambda n, s: h @ g(p + f"self_attn.{n}_proj.weight").T + (g(p + f"self_attn.{n}_proj.bias") if has_bias else 0)
        q = rope(lin("q", D).reshape(T, H, HD)); k = rope(lin("k", KV).reshape(T, KV, HD)); v = lin("v", KV).reshape(T, KV, HD)
        k = np.repeat(k, H // KV, 1); v = np.repeat(v, H // KV, 1)
        sc = np.einsum("thd,shd->hts", q, k) / np.sqrt(HD); sc = np.where(np.tril(np.ones((T, T), bool)), sc, -1e30)
        pr = np.exp(sc - sc.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
        a = np.einsum("hts,shd->thd", pr, v).reshape(T, D) @ g(p + "self_attn.o_proj.weight").T
        x = x + a
        h = rms(x, g(p + "post_attention_layernorm.weight")); s = spec[l]
        if s["kind"] == "dense": y = mlp(h, s["mlp"])
        else:
            pl = h @ R(s["router"]).T; pp = np.exp(pl - pl.max(-1, keepdims=True)); pp /= pp.sum(-1, keepdims=True)
            y = np.zeros_like(h)
            for i in range(T):
                top = np.argsort(-pp[i], kind="stable")[:K]; w = pp[i, top]; w = w / w.sum() if s["norm"] else w
                for wi, e in zip(w, top): y[i] += wi * mlp(h[i:i+1], s["experts"][e])[0]
            if s["shared"] is not None:
                sy = mlp(h, s["shared"])
                if s["sgate"] is not None: sy = sy / (1 + np.exp(-(h @ R(s["sgate"]).T)))
                y = y + sy
        x = x + y
    return rms(x, g("model.norm.weight"))[-1] @ g("lm_head.weight").T


def run_dump(dump, path, td):
    out = Path(td) / "lg.f32"
    r = subprocess.run([dump, str(path), str(out)] + [str(x) for x in CTX], capture_output=True, text=True)
    if r.returncode: raise RuntimeError(f"engine failed on {path}: {r.stderr[-400:]}")
    return np.fromfile(out, np.float32)


def check(label, got, ref, tol):
    err = np.abs(got - ref).max() / max(1.0, np.abs(ref).max())
    same_top = int(got.argmax()) == int(ref.argmax())
    good = err < tol and same_top
    print(f"[{label:34s}] max rel err {err:.2e}  argmax match {same_top}  {'OK' if good else 'FAIL'}")
    return good


def write_checkpoint(d, cfg, t, dtype="F32", shards=1, misalign=False):
    d.mkdir(parents=True, exist_ok=True)
    names = sorted(t)
    for s in range(shards):
        part = {k: t[k] for k in names[s::shards]}
        fn = "model.safetensors" if shards == 1 else f"model-{s+1:05d}-of-{shards:05d}.safetensors"
        write_safetensors(d / fn, part, dtype, misalign)
    json.dump(cfg, open(d / "config.json", "w"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dump", required=True); a = ap.parse_args()
    ok = True
    fams = ("llama", "mixtral", "mixtral_fused", "qwen2_moe", "granitemoe", "granitemoehybrid")
    print("== converter (.nfw, f16 storage) vs numpy reference")
    for fam in fams:
        rng = np.random.default_rng(sum(map(ord, fam)))
        cfg, t, spec = build(fam, rng)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td); write_checkpoint(td / "in", cfg, t)
            r = subprocess.run([sys.executable, str(HERE / "convert_safetensors.py"), "--model", str(td / "in"),
                                "--out", str(td / "out"), "--no-tok"], capture_output=True, text=True)
            if r.returncode: print(f"[{fam}] CONVERT FAILED\n{r.stdout[-800:]}\n{r.stderr[-800:]}"); ok = False; continue
            got = run_dump(a.dump, next((td / "out").glob("*.nfw")), td)
        ok &= check(fam, got, reference(t, spec, CTX, fam == "qwen2_moe"), 2e-3)

    print("== NATIVE safetensors (no conversion) vs numpy reference on the checkpoint's own values")
    variants = [(f, "F32", 1, False) for f in fams] + [
        ("mixtral_fused", "F16", 1, False), ("mixtral", "BF16", 1, False), ("qwen2_moe", "F16", 1, False),
        ("granitemoehybrid", "BF16", 1, False), ("mixtral_fused", "F32", 3, False), ("qwen2_moe", "F32", 2, False),
        ("mixtral_fused", "F32", 1, True), ("llama", "F16", 1, True)]
    for fam, dt, shards, mis in variants:
        rng = np.random.default_rng(sum(map(ord, fam)))
        cfg, t, spec = build(fam, rng)
        tq = {k: quantize_for(dt, v) for k, v in t.items()}          # what the files really contain
        # the reference must see the same rounded weights (specs hold references into the originals)
        spec_q = []
        for s in spec:
            if s["kind"] == "dense": spec_q.append(dict(s, mlp={k: quantize_for(dt, v) for k, v in s["mlp"].items()}))
            else:
                sq = dict(s, router=quantize_for(dt, s["router"]), experts=[{k: quantize_for(dt, v) for k, v in e.items()} for e in s["experts"]])
                if s["shared"] is not None: sq["shared"] = {k: quantize_for(dt, v) for k, v in s["shared"].items()}
                if s["sgate"] is not None: sq["sgate"] = quantize_for(dt, s["sgate"])
                spec_q.append(sq)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td); write_checkpoint(td / "in", cfg, tq, dt, shards, mis)
            got = run_dump(a.dump, td / "in", td)                       # a DIRECTORY: native path
            if shards == 1 and not mis and dt == "F32":                 # file path form too
                got2 = run_dump(a.dump, td / "in" / "model.safetensors", td)
                ok &= check(fam + " (single file path)", got2, reference(tq, spec_q, CTX, fam == "qwen2_moe", round16=False), 1e-4)
        label = f"{fam} {dt}" + (f" x{shards} shards" if shards > 1 else "") + (" misaligned" if mis else "")
        tol = 1e-4 if dt == "F32" else 3e-3  # F16/BF16 matrices are held in f16; the reference is exact
        ok &= check(label, got, reference(tq, spec_q, CTX, fam == "qwen2_moe", round16=False), tol)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
