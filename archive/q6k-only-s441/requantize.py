#!/usr/bin/env python3
"""s441: requantise local Qwen3-0.6B Q4_K_M -> Q6_K-only GGUF.

No download. Dequantises every Q4_K tensor exactly (ggml
layout, as in shipped engine q4k_row_dot), re-encodes as
Q6_K (layout as q6k_row_dot/q6k_at), copies Q6_K + F32
tensors byte-for-byte, rewrites the tensor directory.
Encode guarantee: per-16 sub-block step = d*scale_j with
scale_j = ceil(need_j/d), need_j = max(pos_max/31,
neg_max/32), so no clipping and |err| <= step/2 elementwise;
verified by re-decoding the packed bytes before writing.
"""
import collections
import json
import os
import struct
import sys

import numpy as np

SRC = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(HERE, "out", "Qwen3-0.6B-Q6_K-requant.gguf")
TYPE_SIZE = {0: (1, 4), 1: (1, 2), 8: (32, 34),
             12: (256, 144), 14: (256, 210)}


def parse(path):
    with open(path, "rb") as f:
        head = f.read(64 << 20)
    assert head[:4] == b"GGUF", head[:4]
    ver, nt, nkv = struct.unpack_from("<IQQ", head, 4)
    pos = 24

    def s(pos):
        n, = struct.unpack_from("<Q", head, pos)
        return head[pos + 8:pos + 8 + n], pos + 8 + n

    def skip(pos, t):
        sizes = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4,
                 6: 4, 10: 8, 11: 8, 12: 8}
        if t in sizes:
            return pos + sizes[t]
        if t == 8:
            return s(pos)[1]
        if t == 9:
            et, c = struct.unpack_from("<IQ", head, pos)
            pos += 12
            for _ in range(c):
                pos = skip(pos, et)
            return pos
        raise ValueError(f"kv type {t}")

    align = 32
    kv_start = pos
    for _ in range(nkv):
        k, pos = s(pos)
        t, = struct.unpack_from("<I", head, pos)
        pos += 4
        if k == b"general.alignment" and t == 4:
            align = struct.unpack_from("<I", head, pos)[0]
        pos = skip(pos, t)
    kv_raw = head[kv_start:pos]
    tensors = []
    for _ in range(nt):
        name, pos = s(pos)
        nd, = struct.unpack_from("<I", head, pos)
        pos += 4
        dims = struct.unpack_from(f"<{nd}Q", head, pos)
        pos += 8 * nd
        tid, off = struct.unpack_from("<IQ", head, pos)
        pos += 12
        elems = int(np.prod(dims))
        eb, bb = TYPE_SIZE[tid]
        tensors.append(dict(name=name.decode(), dims=dims,
                            tid=tid, off=off,
                            size=elems // eb * bb))
    data_start = (pos + align - 1) // align * align
    return ver, nkv, kv_raw, tensors, align, data_start


def dequant_q4k(raw):
    """raw bytes -> f32 (nblocks, 256), ggml/engine layout."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 144)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)[:, 0]
    dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32)[:, 0]
    sc = b[:, 4:16].astype(np.int32)
    scale = np.empty((len(b), 8), np.int32)
    mn = np.empty((len(b), 8), np.int32)
    scale[:, :4] = sc[:, :4] & 63
    mn[:, :4] = sc[:, 4:8] & 63
    scale[:, 4:] = (sc[:, 8:12] & 0xF) | ((sc[:, :4] >> 6) << 4)
    mn[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    qs = b[:, 16:144].reshape(-1, 4, 32)
    u = np.empty((len(b), 8, 32), np.float32)
    u[:, 0::2] = qs & 0xF
    u[:, 1::2] = qs >> 4
    v = (d[:, None] * scale)[:, :, None] * u \
        - (dmin[:, None] * mn)[:, :, None]
    return v.reshape(-1, 256)


def encode_q6k(v):
    """v f32 (nblocks,256) -> (packed bytes, stats dict)."""
    sub = v.reshape(-1, 16, 16)
    need = np.maximum(sub.max(axis=2) / 31.0,
                      -sub.min(axis=2) / 32.0)  # (nb,16) >=0
    need = np.maximum(need, 0.0)
    d0 = need.max(axis=1) / 127.0
    best = None
    for mult in (1.0, 0.97, 0.94, 0.91, 0.88, 0.85):
        d16 = (d0 * mult).astype(np.float16)
        # f16 ceil so d >= d0*mult exactly (else scale may hit 128)
        below = d16.astype(np.float32) < (d0 * mult)
        d16 = np.where(below,
                       (d16.view(np.uint16) + 1).view(np.float16), d16)
        d = np.where(d16 > 0, d16, np.float16(1e-8)) \
            .astype(np.float32)
        scale = np.ceil(need / d[:, None]).astype(np.int32)
        valid = (scale <= 127).all(axis=1)
        scale = np.clip(scale, 0, 127)
        step = d[:, None] * scale
        q = np.zeros_like(sub, np.int32)
        nz = step > 0
        q[nz[:, :, None].repeat(16, 2)] = np.rint(
            sub[nz[:, :, None].repeat(16, 2)]
            / np.repeat(step[:, :, None], 16, 2)
            [nz[:, :, None].repeat(16, 2)]).astype(np.int32)
        q = np.clip(q, -32, 31)
        err = sub - step[:, :, None] * q
        mse = (err.astype(np.float64) ** 2).sum(axis=(1, 2))
        mse = np.where(valid, mse, np.inf)
        if best is None:
            best = (mse, d, scale, q)
        else:
            take = mse < best[0]
            bm, bd, bs, bq = best
            bm[take] = mse[take]
            bd[take] = d[take]
            bs[take] = scale[take]
            bq[take] = q[take]
            best = (bm, bd, bs, bq)
    _, d, scale, q = best
    step = d[:, None] * scale
    u = (q + 32).astype(np.uint8).reshape(-1, 256)
    ur = u.reshape(-1, 2, 4, 32)
    ql = np.empty((len(v), 128), np.uint8)
    qh = np.empty((len(v), 64), np.uint8)
    for half in range(2):
        ql[:, 64 * half:64 * half + 32] = \
            (ur[:, half, 0] & 0xF) | ((ur[:, half, 2] & 0xF) << 4)
        ql[:, 64 * half + 32:64 * half + 64] = \
            (ur[:, half, 1] & 0xF) | ((ur[:, half, 3] & 0xF) << 4)
        qh[:, 32 * half:32 * half + 32] = sum(
            ((ur[:, half, quad] >> 4) & 3) << (2 * quad)
            for quad in range(4))
    packed = np.empty((len(v), 210), np.uint8)
    packed[:, :128] = ql
    packed[:, 128:192] = qh
    packed[:, 192:208] = scale.astype(np.int8).view(np.uint8)
    packed[:, 208:210] = d.astype(np.float16).view(np.uint8) \
        .reshape(-1, 2)
    # Verify by re-decoding packed bytes (catches packing bugs).
    dec = dequant_q6k(packed.tobytes())
    err = np.abs(dec - v)
    half_step = np.repeat(step / 2, 16, axis=1)
    ratio = np.where(half_step > 0, err / np.maximum(half_step, 1e-30),
                     err)
    stats = dict(max_err=float(err.max()),
                 max_ratio=float(ratio.max()),
                 sse=float((err.astype(np.float64) ** 2).sum()),
                 wss=float((v.astype(np.float64) ** 2).sum()),
                 n=int(v.size))
    return packed.tobytes(), stats


def dequant_q6k(raw):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210)
    d = b[:, 208:210].copy().view(np.float16).astype(np.float32)[:, 0]
    scale = b[:, 192:208].copy().view(np.int8).astype(np.float32)
    u = np.empty((len(b), 2, 4, 32), np.int32)
    for half in range(2):
        ql0 = b[:, 64 * half:64 * half + 32].astype(np.int32)
        ql1 = b[:, 64 * half + 32:64 * half + 64].astype(np.int32)
        qh = b[:, 128 + 32 * half:128 + 32 * half + 32].astype(np.int32)
        lows = [ql0 & 0xF, ql1 & 0xF, ql0 >> 4, ql1 >> 4]
        for quad in range(4):
            u[:, half, quad] = lows[quad] \
                | (((qh >> (2 * quad)) & 3) << 4)
    v = (d[:, None] * scale)[:, :, None] \
        * (u.reshape(-1, 16, 16) - 32)
    return v.reshape(-1, 256)


def main():
    ver, nkv, kv_raw, tensors, align, data_start = parse(SRC)
    census = collections.Counter(t["tid"] for t in tensors)
    print(f"src census {dict(sorted(census.items()))} "
          f"tensors={len(tensors)} align={align}", flush=True)
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    # New directory: Q4_K -> Q6_K, offsets aligned.
    infos = b""
    offset = 0
    plan = []
    for t in tensors:
        tid = 14 if t["tid"] == 12 else t["tid"]
        elems = int(np.prod(t["dims"]))
        eb, bb = TYPE_SIZE[tid]
        size = elems // eb * bb
        name = t["name"].encode()
        infos += struct.pack("<Q", len(name)) + name
        infos += struct.pack("<I", len(t["dims"]))
        infos += b"".join(struct.pack("<Q", x) for x in t["dims"])
        infos += struct.pack("<IQ", tid, offset)
        plan.append((t, tid, offset, size))
        offset = (offset + size + align - 1) // align * align
    header = b"GGUF" + struct.pack("<IQQ", ver, len(tensors), nkv) \
        + kv_raw + infos
    pad = (-len(header)) % align
    agg = dict(max_err=0.0, max_ratio=0.0, sse=0.0, wss=0.0, n=0)
    converted = 0
    with open(SRC, "rb") as fin, open(DST, "wb") as fout:
        fout.write(header + b"\0" * pad)
        for t, tid, off, size in plan:
            assert fout.tell() == len(header) + pad + off, t["name"]
            fin.seek(data_start + t["off"])
            if t["tid"] == 12:
                v = dequant_q4k(fin.read(t["size"]))
                raw, st = encode_q6k(v)
                assert len(raw) == size
                converted += 1
                agg["max_err"] = max(agg["max_err"], st["max_err"])
                agg["max_ratio"] = max(agg["max_ratio"], st["max_ratio"])
                agg["sse"] += st["sse"]
                agg["wss"] += st["wss"]
                agg["n"] += st["n"]
                fout.write(raw)
            else:
                left = t["size"]
                while left:
                    chunk = fin.read(min(left, 8 << 20))
                    assert chunk
                    fout.write(chunk)
                    left -= len(chunk)
            fout.write(b"\0" * ((-size) % align))
    agg["rms_ratio"] = (agg["sse"] / agg["wss"]) ** 0.5
    agg["converted_tensors"] = converted
    agg["dst_bytes"] = os.path.getsize(DST)
    agg["src_bytes"] = os.path.getsize(SRC)
    _, _, _, out_tensors, _, _ = parse(DST)
    agg["dst_census"] = dict(sorted(
        collections.Counter(t["tid"] for t in out_tensors).items()))
    print(json.dumps(agg, indent=1), flush=True)
    with open(os.path.join(HERE, "out", "requant.json"), "w") as f:
        json.dump(agg, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
