#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Generate the KSESI003 session conformance vectors (spec KSESI-003.md) into vektor_sesi/.

    python3 -I buat_vektor_sesi.py [OUT_DIR]

Every session is bound to vektor/v1_qwen35.kisi4 (profile family 1: one Gated DeltaNet layer, one attention
layer). Values are synthetic and deterministic, so the output is byte-identical on every run. Each invalid
vector breaks exactly one rule; the content SHA-256 is recomputed after every edit, so only E05 vectors fail
the hash check. MANIFEST.json lists every file with "valid", the expected "rule" and whether the check needs
--verify (E10, value scan) or the model (E08, E09).
"""
import json
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
import kisi_ref  # noqa: E402
import ksesi_ref as K  # noqa: E402

MODEL = os.path.join(HERE, "vektor", "v1_qwen35.kisi4")


def vals(n, seed, code):
    xs = [math.sin(seed * 12.9898 + i * 78.233) * 0.5 for i in range(n)]
    if code == "e":
        return struct.pack("<%de" % n, *xs)
    return struct.pack("<%d%s" % (n, code), *xs)


def blocks_for(model, pos, rec_dt=0, kv_dt=None):
    kv_dt = rec_dt if kv_dt is None else kv_dt
    out = []
    for li, kinds in enumerate(K.model_shapes(model)):
        for kind, shp in sorted(kinds.items()):
            if kind in (3, 4) and pos == 0:
                continue
            shp = [pos if d == "n" else d for d in shp]
            n = 1
            for d in shp:
                n *= d
            dt = rec_dt if kind in (1, 2) else kv_dt
            out.append((li, kind, dt, shp, vals(n, 10 * li + kind, {0: "f", 1: "e", 16: "d"}[dt])))
    return out


def build(model, pos, **kw):
    ids = [(7 * i + 3) % model.vocab for i in range(pos)]
    mh, root = K.model_binding(model)
    return bytearray(K.write_session(ids, blocks_for(model, pos, **kw), model.n_layers, mh, root, cap_hint=4096))


def reseal(b):
    b[120:152] = K.content_sha256(bytes(b))
    return b


def hdr(b, name, value):
    off = {"magic": 0, "version": 8, "flags": 12, "n_blocks": 16, "n_layers": 20, "pos": 24, "n_ids": 32,
           "tab_off": 48, "file_size": 72, "meta_hash64": 80}[name]
    if name == "magic":
        b[0:8] = value
    elif name in ("version", "flags", "n_blocks", "n_layers"):
        struct.pack_into("<I", b, off, value)
    else:
        struct.pack_into("<Q", b, off, value)
    return reseal(b)


def tab(b):
    return struct.unpack_from("<Q", b, 48)[0]


def blk(b, k, field, value):
    off = tab(b) + 64 * k + {"layer": 0, "kind": 4, "dtype": 8, "ndim": 12, "s0": 16, "offset": 32, "bytes": 40}[field]
    struct.pack_into("<Q" if field in ("offset", "bytes") else "<I", b, off, value)
    return reseal(b)


def data_of(b, k):
    return struct.unpack_from("<Q", b, tab(b) + 64 * k + 32)[0]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "vektor_sesi")
    os.makedirs(out, exist_ok=True)
    m = kisi_ref.Kisi(MODEL)
    base = lambda: build(m, 3)  # noqa: E731  blocks: L0 delta(1), L0 conv(2), L1 K(3), L1 V(4)

    def nan_in_state():
        b = base()
        struct.pack_into("<f", b, data_of(b, 0) + 8, float("nan"))
        return reseal(b)

    def truncated():
        b = base()
        return reseal(b[:-16384])            # file_size field now larger than the file

    def overlap():
        b = base()
        return blk(b, 3, "offset", data_of(b, 2))

    def dup():
        b = base()
        struct.pack_into("<II", b, tab(b) + 64 * 3, 1, 3)      # block 3 becomes a second (layer 1, attn_k)
        return reseal(b)

    def recurrent_bf16():
        b = build(m, 3)
        t = tab(b)                               # block 0 = delta_state F32 -> claim BF16 with half the bytes
        n = struct.unpack_from("<Q", b, t + 40)[0]
        struct.pack_into("<I", b, t + 8, 2)
        struct.pack_into("<Q", b, t + 40, n // 2)
        return reseal(b)

    def bad_id():
        b = base()
        struct.pack_into("<I", b, 16384, m.vocab)
        return reseal(b)

    def missing():
        b = build(m, 3)
        nb = struct.unpack_from("<I", b, 16)[0]
        t = tab(b)
        b[t + 64 * (nb - 1):t + 64 * nb] = bytes(64)          # drop attn_v from the table
        struct.pack_into("<I", b, 16, nb - 1)                 # n_blocks
        struct.pack_into("<Q", b, 56, 64 * (nb - 1))           # tab_bytes
        return reseal(b)

    def wrong_shape():
        b = base()
        t = tab(b)
        # conv_state [96, 3] -> [3, 96]: same bytes, wrong shape for the model
        struct.pack_into("<II", b, t + 64 * 1 + 16, 3, 96)
        return reseal(b)

    def reserved():
        b = base()
        b[200] = 1
        return reseal(b)

    def sha_flip():
        b = base()
        b[data_of(b, 0)] ^= 1
        return b

    def ids_ne_pos():
        b = base()
        struct.pack_into("<Q", b, 32, 2)
        return reseal(b)

    def kv_rows():
        b = base()
        t = tab(b)
        struct.pack_into("<I", b, t + 64 * 2 + 16, 2)
        struct.pack_into("<Q", b, t + 64 * 2 + 40, 2 * 2 * 16 * 4)
        return reseal(b)

    cases = [
        ("s_pos0", lambda: build(m, 0), True, None, "pos 0: recurrent blocks only, no KV rows"),
        ("s_f32", base, True, None, "pos 3, every block F32"),
        ("s_f64", lambda: build(m, 3, rec_dt=16), True, None, "pos 3, every block F64"),
        ("s_kv_f16", lambda: build(m, 3, kv_dt=1), True, None, "recurrent F32, KV cache F16"),
        ("x_E01_magic", lambda: hdr(base(), "magic", b"KSESI002"), False, "E01", "wrong magic"),
        ("x_E01_version", lambda: hdr(base(), "version", 2), False, "E01", "version 2"),
        ("x_E02_flags", lambda: hdr(base(), "flags", 1), False, "E02", "flags not zero"),
        ("x_E02_reserved", reserved, False, "E02", "reserved header byte not zero"),
        ("x_E03_truncated", truncated, False, "E03", "file shorter than file_size"),
        ("x_E04_ids_ne_pos", ids_ne_pos, False, "E04", "n_ids differs from pos"),
        ("x_E04_tab_off", lambda: hdr(base(), "tab_off", 16384 + 4 * 3 + 8), False, "E04", "block table misplaced"),
        ("x_E05_content", sha_flip, False, "E05", "one data bit flipped, hash not updated"),
        ("x_E06_duplicate", dup, False, "E06", "two blocks for (layer 1, attn_k)"),
        ("x_E06_kind", lambda: blk(base(), 0, "kind", 9), False, "E06", "unknown block kind 9"),
        ("x_E07_unaligned", lambda: blk(base(), 3, "offset", data_of(base(), 3) + 64), False, "E07",
         "block offset not 16 KiB aligned"),
        ("x_E07_overlap", overlap, False, "E07", "two blocks share bytes"),
        ("x_E07_kv_rows", kv_rows, False, "E07", "KV rows differ from pos"),
        ("x_E08_model", lambda: hdr(base(), "meta_hash64", 0x0123456789ABCDEF), False, "E08",
         "meta_hash64 of another model"),
        ("x_E08_token", bad_id, False, "E08", "token id equal to vocab"),
        ("x_E09_missing", missing, False, "E09", "attn_v block missing"),
        ("x_E09_shape", wrong_shape, False, "E09", "conv_state shape transposed"),
        ("x_E09_bf16_state", recurrent_bf16, False, "E09", "recurrent state stored as BF16"),
        ("x_E10_nan", nan_in_state, False, "E10", "NaN inside the delta state"),
    ]
    man = {"kit": "KSESI003 session conformance", "kit_version": 1, "spec": "KSESI-003.md",
           "model": "../vektor/v1_qwen35.kisi4", "vectors": []}
    for name, f, ok, rule, why in cases:
        data = bytes(f())
        with open(os.path.join(out, name + ".ksesi"), "wb") as fh:
            fh.write(data)
        man["vectors"].append({"file": name + ".ksesi", "valid": ok, "rule": rule, "about": why,
                               "needs_model": rule in ("E08", "E09"), "needs_verify": rule == "E10",
                               "sha256": __import__("hashlib").sha256(data).hexdigest()})
    with open(os.path.join(out, "MANIFEST.json"), "w") as fh:
        json.dump(man, fh, indent=1)
    print("%d session vectors written to %s" % (len(cases), out))


if __name__ == "__main__":
    main()
