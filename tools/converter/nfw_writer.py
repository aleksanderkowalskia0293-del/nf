import struct, numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

NFW_MAGIC=0x4E465746; NFW_VERSION=1; NFW_VERSION2=2; NFW_VERSION3=3; NFW_VERSION4=4; NFW_VERSION5=5
# v5 = v4 + one `sfmt` byte per tensor (after the u16 group): scale slot format, see include/model/quant.hpp
SFMT_F16=0; SFMT_POW2=1
_SFMT_NAMES={"f16":SFMT_F16,"pow2":SFMT_POW2}
NFT_MAGIC=0x4E465446; NFT_VERSION=1
DTYPE_F32=0; DTYPE_F16=1; DTYPE_BF16=2
# v4 block-quantised dtypes (see include/model/quant.hpp)
DTYPE_INT8=3; DTYPE_INT4=4; DTYPE_FP8_E4M3=5; DTYPE_FP8_E5M2=6; DTYPE_FP4_E2M1=7; DTYPE_NF4=8
QUANT_DTYPES={"int8":DTYPE_INT8,"int4":DTYPE_INT4,"fp8":DTYPE_FP8_E4M3,"fp8_e4m3":DTYPE_FP8_E4M3,
              "fp8_e5m2":DTYPE_FP8_E5M2,"fp4":DTYPE_FP4_E2M1,"nf4":DTYPE_NF4}
DEFAULT_GROUP=32
_4BIT=(DTYPE_INT4,DTYPE_FP4_E2M1,DTYPE_NF4)

def _fp8_table(ebits,mbits,bias,ieee_inf):
    t=np.zeros(256,np.float32)
    for v in range(256):
        sgn=-1.0 if v>>7 else 1.0; e=(v>>mbits)&((1<<ebits)-1); m=v&((1<<mbits)-1)
        if e==0: r=m*2.0**(1-bias-mbits)
        elif ieee_inf and e==(1<<ebits)-1: r=np.nan if m else np.inf
        elif (not ieee_inf) and e==(1<<ebits)-1 and m==(1<<mbits)-1: r=np.nan
        else: r=(1+m/(1<<mbits))*2.0**(e-bias)
        t[v]=sgn*r
    return t
_FP4=np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],np.float32)
_NF4=np.array([-1.0,-0.6961928009986877,-0.5250730514526367,-0.39491748809814453,-0.28444138169288635,
    -0.18477343022823334,-0.09105003625154495,0.0,0.07958029955625534,0.16093020141124725,
    0.24611230194568634,0.33791524171829224,0.44070982933044434,0.5626170039176941,
    0.7229568362236023,1.0],np.float32)
_E4M3=_fp8_table(4,3,7,False); _E5M2=_fp8_table(5,2,15,True)
_DIV={DTYPE_INT8:127.,DTYPE_INT4:7.,DTYPE_FP8_E4M3:448.,DTYPE_FP8_E5M2:57344.,DTYPE_FP4_E2M1:6.,DTYPE_NF4:1.}

def _lut(dt):
    return {DTYPE_FP8_E4M3:_E4M3,DTYPE_FP8_E5M2:_E5M2,DTYPE_FP4_E2M1:_FP4,DTYPE_NF4:_NF4}[dt]

def _nearest_code(v, lut):
    """LEGACY (NFW v4 writer, pre-D1): nearest FINITE lut entry, float32 distance ties -> even code."""
    fin=np.where(np.isfinite(lut))[0]; vals=lut[fin]
    order=np.argsort(vals,kind="stable"); sv=vals[order]; si=fin[order]
    pos=np.clip(np.searchsorted(sv,v),1,len(sv)-1)
    lo,hi=sv[pos-1],sv[pos]
    pick_hi=(np.abs(v-hi)<np.abs(v-lo))|((np.abs(v-hi)==np.abs(v-lo))&((si[pos]&1)==0))
    return np.where(pick_hi,si[pos],si[pos-1]).astype(np.uint8)

_NEGZERO={DTYPE_FP8_E4M3:0x80,DTYPE_FP8_E5M2:0x80,DTYPE_FP4_E2M1:8}
def _grid(dt):
    lut=_lut(dt); nz=_NEGZERO.get(dt,-1)
    idx=np.array([i for i in range(len(lut)) if np.isfinite(lut[i]) and i!=nz])
    vals=lut[idx]; order=np.lexsort((idx,vals))
    return vals[order].astype(np.float32), idx[order].astype(np.uint8)

def _grid_encode(v, x, dt):
    """Nearest finite code, exact ties -> even code index (midpoint in float64). Mirrors quant::grid_encode.
    v = scaled values, x = unscaled inputs (exact -0.0 input -> negative-zero code where one exists)."""
    gv,gc=_grid(dt); n=len(gv); v=np.asarray(v,np.float32)
    hi=np.searchsorted(gv,v,side="right"); lo=np.clip(hi-1,0,n-1); hi=np.clip(hi,0,n-1)
    mid=(gv[lo].astype(np.float64)+gv[hi].astype(np.float64))*0.5; d=v.astype(np.float64)
    pick_hi=(d>mid)|((d==mid)&((gc[lo]&1)!=0)&((gc[hi]&1)==0))
    c=np.where(gv[lo]==v,gc[lo],np.where(pick_hi,gc[hi],gc[lo])).astype(np.uint8)
    if dt in _NEGZERO:
        x=np.asarray(x,np.float32); c=np.where((x==0)&np.signbit(x),np.uint8(_NEGZERO[dt]),c).astype(np.uint8)
    return c

def _pow2_scale_u16(amax, div):
    """smallest 2^e with amax/2^e <= div, stored as (e+127)<<7 (upper half of an f32)."""
    r=(amax/np.float32(div)).astype(np.float32)
    m,ex=np.frexp(r)
    e=np.where(m==0.5,ex-1,ex); e=np.where(np.isfinite(r),e,127); e=np.clip(e,-126,127)
    u=((e+127)<<7).astype(np.uint16)
    return np.where(amax>0,u,np.uint16(0x3F80)).astype(np.uint16)

def _scale_to_f32(sc, sfmt):
    if sfmt==SFMT_POW2: return (np.asarray(sc,np.uint16).astype(np.uint32)<<16).view(np.float32)
    return np.asarray(sc,np.uint16).view(np.float16).astype(np.float32)

# relative f16-scale error a format tolerates (~25% of its own RMS quantisation error)
_SCALE_TOL={DTYPE_INT8:1.3e-3,DTYPE_INT4:2.4e-2,DTYPE_FP8_E4M3:6e-3,DTYPE_FP8_E5M2:1.2e-2,DTYPE_FP4_E2M1:2.5e-2,DTYPE_NF4:2.2e-2}
def choose_scale_fmt(arr, dtype, group=DEFAULT_GROUP):
    """auto policy. pow2 scales cost 9-44% extra RMS error on well-scaled tensors (measured), so they are used
    only when f16 scales are demonstrably inadequate for this tensor:
      * any non-zero block's f16 scale flushes to 0 or overflows, or
      * more than 1% of blocks have an f16 scale error above the format's tolerance (_SCALE_TOL)."""
    a=np.asarray(arr,np.float32); N,K=a.shape; nb=(K+group-1)//group; pad=nb*group-K
    ap=np.pad(a,((0,0),(0,pad))) if pad else a
    amax=np.abs(ap.reshape(N,nb,group)).max(axis=2); nz=amax[amax>0]
    if nz.size==0: return SFMT_F16
    s=(nz/np.float32(_DIV[dtype])).astype(np.float32)
    with np.errstate(over="ignore"): h=s.astype(np.float16).astype(np.float32)
    if (h==0).any() or not np.isfinite(h).all(): return SFMT_POW2
    err=np.abs(h-s)/s
    return SFMT_POW2 if (err>_SCALE_TOL[dtype]).mean()>0.01 else SFMT_F16

def quantize_matrix(arr, dtype, group=DEFAULT_GROUP, scale_fmt=SFMT_F16, legacy=False):
    """Block-wise quantise a 2-D [N,K] array. Returns (codes_bytes, scales_bytes).
    Layout matches include/model/quant.hpp: codes (even-padded) then 2-byte scales.
    scale_fmt: SFMT_F16 | SFMT_POW2.  legacy=True: pre-D1 rounding (NFW v4 writer)."""
    a=np.asarray(arr,np.float32); assert a.ndim==2, "quantised tensors must be 2-D"
    assert np.isfinite(a).all(), "inputs must be finite"
    if legacy: assert scale_fmt==SFMT_F16, "legacy mode is f16-scale only"
    N,K=a.shape; nb=(K+group-1)//group
    pad=nb*group-K
    ap=np.pad(a,((0,0),(0,pad))) if pad else a
    blk=ap.reshape(N,nb,group)
    amax=np.abs(blk).max(axis=2)
    if scale_fmt==SFMT_POW2: sc=_pow2_scale_u16(amax,_DIV[dtype])
    else:
        with np.errstate(over="ignore"): sc=np.where(amax>0,amax/_DIV[dtype],1.0).astype(np.float16).view(np.uint16)
    s32=_scale_to_f32(sc,scale_fmt)
    with np.errstate(divide="ignore"): inv=np.where(s32>0,np.float32(1.0)/s32,np.float32(0.0)).astype(np.float32)[:,:,None]
    v=(blk*inv).astype(np.float32).reshape(N,nb*group)[:,:K]
    if dtype==DTYPE_INT8:   c=np.clip(np.rint(v),-127,127).astype(np.int8).view(np.uint8)
    elif dtype==DTYPE_INT4: c=(np.clip(np.rint(v),-8,7)+8).astype(np.uint8)
    elif legacy:            c=_nearest_code(v,_lut(dtype))
    else:                   c=_grid_encode(v,a,dtype)
    if dtype in _4BIT:
        if K&1: c=np.pad(c,((0,0),(0,1)))
        c=(c[:,0::2]|(c[:,1::2]<<4)).astype(np.uint8)
    cb=c.tobytes()
    if len(cb)&1: cb+=b"\0"
    return cb, sc.astype("<u2").tobytes()

def dequantize_matrix(codes, scales, N, K, dtype, group, scale_fmt=SFMT_F16):
    nb=(K+group-1)//group
    rb=(K+1)//2 if dtype in _4BIT else K
    c=np.frombuffer(codes,np.uint8,count=N*rb).reshape(N,rb)
    if dtype in _4BIT:
        u=np.empty((N,rb*2),np.uint8); u[:,0::2]=c&0xF; u[:,1::2]=c>>4; c=u[:,:K]
    s=_scale_to_f32(np.frombuffer(scales,np.uint16,count=N*nb).reshape(N,nb),scale_fmt)
    if dtype==DTYPE_INT8: v=c.view(np.int8).astype(np.float32)
    elif dtype==DTYPE_INT4: v=c.astype(np.float32)-8
    else: v=_lut(dtype)[c]
    return (v*np.repeat(s,group,axis=1)[:,:K]).astype(np.float32)

def quant_payload_bytes(dtype,N,K,group):
    rb=(K+1)//2 if dtype in _4BIT else K
    return ((N*rb+1)&~1)+N*((K+group-1)//group)*2

def is_quantizable(name, arr, skip=("embed.weight","lm_head.weight")):
    """Same rule as WeightMap::is_matrix_weight on the C++ side."""
    a=np.asarray(arr)
    if a.ndim!=2: return False
    return (name in ("embed.weight","lm_head.weight") or name.endswith("_proj.weight")
            or name.endswith(".fc1.weight") or name.endswith(".fc2.weight") or name.endswith(".gate.weight"))

def write_nfw(path, tensors, storage_dtype="float32", verbose=True, aligned=True,
              quant=None, group=DEFAULT_GROUP, quant_embeddings=True, quant_filter=None,
              scale_fmt="auto", legacy=False):
    # aligned=True writes format v3: every tensor's data starts on a 64-byte boundary
    # (keeps 32-byte AVX loads inside one cache line when the file is mmap'd).
    # Use aligned=False for the legacy v1/v2 layout.
    # quant="int8"|"int4"|"fp8"|"fp8_e5m2"|"fp4"|"nf4" writes format v4: weight matrices
    # (is_quantizable) are block-quantised with one f16 scale per `group` elements; all
    # scale_fmt="auto"|"f16"|"pow2" (v5; see choose_scale_fmt). legacy=True writes the pre-D1 v4 format
    # (f16 scales, old tie-breaking) for consumers that predate v5.
    # other tensors keep storage_dtype ("float32"|"float16"). quant_embeddings=False keeps
    # embed/lm_head in storage_dtype (they are the most quantisation-sensitive matrices).
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    n=len(tensors); use_f16=(storage_dtype=="float16")
    qdt=None
    if quant:
        if quant not in QUANT_DTYPES: raise ValueError(f"unknown quant '{quant}' (choose {sorted(QUANT_DTYPES)})")
        qdt=QUANT_DTYPES[quant]; aligned=True
        if group<=0 or group>65535: raise ValueError("group must be in 1..65535")
        if scale_fmt not in ("auto","f16","pow2"): raise ValueError("scale_fmt must be auto|f16|pow2")
        if legacy and scale_fmt not in ("auto","f16"): raise ValueError("legacy (v4) files only support f16 scales")
    version=(NFW_VERSION4 if legacy else NFW_VERSION5) if qdt else (NFW_VERSION3 if aligned else (NFW_VERSION2 if use_f16 else NFW_VERSION))
    total=sum(v.size for v in tensors.values())
    if verbose: print(f"Writing {n} tensors ({total/1e6:.1f}M params) → {path}")
    with open(path,"wb") as f:
        f.write(struct.pack("<IIII",NFW_MAGIC,version,n,0))
        nq=0
        for name,arr in tensors.items():
            do_q=bool(qdt) and is_quantizable(name,arr) and (quant_embeddings or name not in ("embed.weight","lm_head.weight")) \
                 and (quant_filter is None or quant_filter(name,arr))
            if do_q: arr=np.asarray(arr,dtype=np.float32)
            else:    arr=np.asarray(arr,dtype=np.float16 if use_f16 else np.float32)
            name_b=name.encode(); f.write(struct.pack("<H",len(name_b))); f.write(name_b)
            f.write(struct.pack("<B",arr.ndim))
            for d in arr.shape: f.write(struct.pack("<i",int(d)))
            f.write(struct.pack("<q",arr.size))
            if version>=NFW_VERSION3:
                f.write(struct.pack("<B",qdt if do_q else (DTYPE_F16 if use_f16 else DTYPE_F32)))
                hdr=1 + (2 if version>=NFW_VERSION4 else 0)   # [u16 group] + pad-count byte
                if version>=NFW_VERSION4: f.write(struct.pack("<H",group if do_q else 0))
                sf=SFMT_F16
                if do_q and version>=NFW_VERSION5:
                    sf=choose_scale_fmt(arr,qdt,group) if scale_fmt=="auto" else _SFMT_NAMES[scale_fmt]
                if version>=NFW_VERSION5: f.write(struct.pack("<B",sf))
                pad=(-(f.tell()+1))%64            # +1 for the pad-count byte itself
                f.write(struct.pack("<B",pad)); f.write(b"\0"*pad)
            elif use_f16: f.write(struct.pack("<B",DTYPE_F16))
            if do_q:
                cb,sb=quantize_matrix(arr,qdt,group,sf if version>=NFW_VERSION5 else SFMT_F16,legacy=(version<NFW_VERSION5)); f.write(cb); f.write(sb); nq+=1
            else:
                f.write(arr.flatten().tobytes())
    if verbose:
        extra=f"  [{nq} tensors -> {quant} g{group}]" if qdt else ""
        print(f"  Saved {path.stat().st_size/1024/1024:.0f} MB{extra}")

def read_nfw(path):
    t={}
    with open(path,"rb") as f:
        magic,version,n,_=struct.unpack("<IIII",f.read(16))
        for _ in range(n):
            nl,=struct.unpack("<H",f.read(2)); name=f.read(nl).decode()
            nd,=struct.unpack("<B",f.read(1)); dims=list(struct.unpack(f"<{nd}i",f.read(4*nd)))
            ne,=struct.unpack("<q",f.read(8))
            dtype=DTYPE_F32; group=0
            if version>=NFW_VERSION2: dtype,=struct.unpack("<B",f.read(1))
            sfmt=SFMT_F16
            if version>=NFW_VERSION4: group,=struct.unpack("<H",f.read(2))
            if version>=NFW_VERSION5: sfmt,=struct.unpack("<B",f.read(1))
            if version>=NFW_VERSION3:
                pad,=struct.unpack("<B",f.read(1)); f.read(pad)
            if dtype in (DTYPE_INT8,DTYPE_INT4,DTYPE_FP8_E4M3,DTYPE_FP8_E5M2,DTYPE_FP4_E2M1,DTYPE_NF4):
                N=int(np.prod(dims[:-1])); K=dims[-1]; nb=(K+group-1)//group
                rb=(K+1)//2 if dtype in _4BIT else K
                cbytes=(N*rb+1)&~1
                codes=f.read(cbytes); scales=f.read(N*nb*2)
                data=dequantize_matrix(codes,scales,N,K,dtype,group,sfmt)
            elif dtype==DTYPE_BF16:
                data=(np.frombuffer(f.read(ne*2),dtype=np.uint16).astype(np.uint32)<<16).view(np.float32).copy()
            elif dtype==DTYPE_F16:
                data=np.frombuffer(f.read(ne*2),dtype=np.float16).copy().astype(np.float32)
            else:
                data=np.frombuffer(f.read(ne*4),dtype=np.float32).copy()
            t[name]=data.reshape(dims)
    return t

def write_nft(path, vocab, merges, pad_id=0, bos_id=1, eos_id=2, unk_id=3, verbose=True):
    path=Path(path)
    if verbose: print(f"Writing tokenizer ({len(vocab)} tokens) → {path}")
    with open(path,"wb") as f:
        f.write(struct.pack("<IIII",NFT_MAGIC,NFT_VERSION,len(vocab),0))
        for tok in vocab:
            b=tok.encode("utf-8"); f.write(struct.pack("<H",len(b))); f.write(b)
        f.write(struct.pack("<I",len(merges)))
        for a,b in merges: f.write(struct.pack("<II",a,b))

def verify_nfw(original, path, atol=1e-3):
    loaded=read_nfw(path); ok=True
    for name,arr in original.items():
        if name not in loaded: print(f"  MISSING: {name}"); ok=False; continue
        diff=np.abs(arr.astype(np.float32)-loaded[name].astype(np.float32)).max()
        if diff>atol: print(f"  MISMATCH {name}: {diff:.4f}"); ok=False
    if ok: print(f"  Verification passed ({len(original)} tensors)")
    return ok
