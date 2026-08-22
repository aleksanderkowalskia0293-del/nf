"""Minimal .nfw/.nft writer, used by test/diagnostic scripts."""
import struct
import numpy as np
from pathlib import Path

NFW_MAGIC = 0x4E465746
NFW_VERSION = 1
NFT_MAGIC = 0x4E465446
NFT_VERSION = 1


def write_nfw(path, tensors, storage_dtype="float32", verbose=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(tensors)
    if verbose:
        total = sum(v.size for v in tensors.values())
        print(f"Writing {n} tensors ({total/1e6:.2f}M params) → {path}")
    with open(path, "wb") as f:
        f.write(struct.pack("<IIII", NFW_MAGIC, NFW_VERSION, n, 0))
        for name, arr in tensors.items():
            arr = np.asarray(arr, dtype=np.float32)
            data = arr.flatten()
            name_b = name.encode("utf-8")
            f.write(struct.pack("<H", len(name_b)))
            f.write(name_b)
            f.write(struct.pack("<B", arr.ndim))
            for d in arr.shape:
                f.write(struct.pack("<i", int(d)))
            f.write(struct.pack("<q", data.size))
            f.write(data.tobytes())


def write_nft(path, vocab, merges, pad_id=0, bos_id=1, eos_id=2, unk_id=3, verbose=True):
    path = Path(path)
    if verbose:
        print(f"Writing tokenizer ({len(vocab)} tokens, {len(merges)} merges) → {path}")
    with open(path, "wb") as f:
        f.write(struct.pack("<IIII", NFT_MAGIC, NFT_VERSION, len(vocab), 0))
        for tok in vocab:
            b = tok.encode("utf-8")
            f.write(struct.pack("<H", len(b)))
            f.write(b)
        f.write(struct.pack("<I", len(merges)))
        for a, b in merges:
            f.write(struct.pack("<II", a, b))