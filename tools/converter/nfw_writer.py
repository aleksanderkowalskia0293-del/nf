import struct, numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

NFW_MAGIC=0x4E465746; NFW_VERSION=1; NFW_VERSION2=2; NFW_VERSION3=3; NFW_VERSION4=4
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
    """index of nearest FINITE lut entry for every element of v (ties -> even code)."""
    fin=np.where(np.isfinite(lut))[0]; vals=lut[fin]
    order=np.argsort(vals,kind="stable"); sv=vals[order]; si=fin[order]
    pos=np.clip(np.searchsorted(sv,v),1,len(sv)-1)
    lo,hi=sv[pos-1],sv[pos]
    pick_hi=(np.abs(v-hi)<np.abs(v-lo))|((np.abs(v-hi)==np.abs(v-lo))&((si[pos]&1)==0))
    return np.where(pick_hi,si[pos],si[pos-1]).astype(np.uint8)

def quantize_matrix(arr, dtype, group=DEFAULT_GROUP):
    """Block-wise quantise a 2-D [N,K] array. Returns (codes_bytes, scales_f16_bytes).
    Layout matches include/model/quant.hpp: codes (even-padded) then f16 scales."""
    a=np.asarray(arr,np.float32); assert a.ndim==2, "quantised tensors must be 2-D"
    N,K=a.shape; nb=(K+group-1)//group
    pad=nb*group-K
    ap=np.pad(a,((0,0),(0,pad))) if pad else a
    blk=ap.reshape(N,nb,group)
    amax=np.abs(blk).max(axis=2)
    scale=np.where(amax>0,amax/_DIV[dtype],1.0).astype(np.float16)     # f16 scale, as stored
    s32=scale.astype(np.float32); inv=np.where(s32>0,1.0/s32,0.0)[:,:,None]
    v=(blk*inv).reshape(N,nb*group)[:,:K]
    if dtype==DTYPE_INT8:   c=np.clip(np.rint(v),-127,127).astype(np.int8).view(np.uint8)
    elif dtype==DTYPE_INT4: c=(np.clip(np.rint(v),-8,7)+8).astype(np.uint8)
    else:                   c=_nearest_code(v,_lut(dtype))
    if dtype in _4BIT:
        if K&1: c=np.pad(c,((0,0),(0,1)))
        c=(c[:,0::2]|(c[:,1::2]<<4)).astype(np.uint8)
    cb=c.tobytes()
    if len(cb)&1: cb+=b"\0"
    return cb, scale.tobytes()

def dequantize_matrix(codes, scales, N, K, dtype, group):
    nb=(K+group-1)//group
    rb=(K+1)//2 if dtype in _4BIT else K
    c=np.frombuffer(codes,np.uint8,count=N*rb).reshape(N,rb)
    if dtype in _4BIT:
        u=np.empty((N,rb*2),np.uint8); u[:,0::2]=c&0xF; u[:,1::2]=c>>4; c=u[:,:K]
    s=np.frombuffer(scales,np.float16,count=N*nb).reshape(N,nb).astype(np.float32)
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
              quant=None, group=DEFAULT_GROUP, quant_embeddings=True, quant_filter=None):
    # aligned=True writes format v3: every tensor's data starts on a 64-byte boundary
    # (keeps 32-byte AVX loads inside one cache line when the file is mmap'd).
    # Use aligned=False for the legacy v1/v2 layout.
    # quant="int8"|"int4"|"fp8"|"fp8_e5m2"|"fp4"|"nf4" writes format v4: weight matrices
    # (is_quantizable) are block-quantised with one f16 scale per `group` elements; all
    # other tensors keep storage_dtype ("float32"|"float16"). quant_embeddings=False keeps
    # embed/lm_head in storage_dtype (they are the most quantisation-sensitive matrices).
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    n=len(tensors); use_f16=(storage_dtype=="float16")
    qdt=None
    if quant:
        if quant not in QUANT_DTYPES: raise ValueError(f"unknown quant '{quant}' (choose {sorted(QUANT_DTYPES)})")
        qdt=QUANT_DTYPES[quant]; aligned=True
        if group<=0 or group>65535: raise ValueError("group must be in 1..65535")
    version=NFW_VERSION4 if qdt else (NFW_VERSION3 if aligned else (NFW_VERSION2 if use_f16 else NFW_VERSION))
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
                pad=(-(f.tell()+1))%64            # +1 for the pad-count byte itself
                f.write(struct.pack("<B",pad)); f.write(b"\0"*pad)
            elif use_f16: f.write(struct.pack("<B",DTYPE_F16))
            if do_q:
                cb,sb=quantize_matrix(arr,qdt,group); f.write(cb); f.write(sb); nq+=1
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
            if version>=NFW_VERSION4: group,=struct.unpack("<H",f.read(2))
            if version>=NFW_VERSION3:
                pad,=struct.unpack("<B",f.read(1)); f.read(pad)
            if dtype in (DTYPE_INT8,DTYPE_INT4,DTYPE_FP8_E4M3,DTYPE_FP8_E5M2,DTYPE_FP4_E2M1,DTYPE_NF4):
                N=int(np.prod(dims[:-1])); K=dims[-1]; nb=(K+group-1)//group
                rb=(K+1)//2 if dtype in _4BIT else K
                cbytes=(N*rb+1)&~1
                codes=f.read(cbytes); scales=f.read(N*nb*2)
                data=dequantize_matrix(codes,scales,N,K,dtype,group)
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
