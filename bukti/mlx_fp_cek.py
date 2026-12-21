# SPDX-License-Identifier: Apache-2.0
"""Bukti untuk KISI 4.4: nilai mode float MLX (nvfp4, mxfp4, mxfp8) bit-persis dari byte-nya.

Untuk setiap mode x dtype bobot bf16/f16/f32 (matriks acak 48 x 256):
  A  susunan byte: w_q (uint32) dibaca sebagai aliran bit little-endian per baris (seperti QPACK affine),
     scales satu byte per grup
  B  definisi kandidat == mx.dequantize dalam float32:
       kode  : e2m1 (4 bit: s eem; nilai 0, .5, 1, 1.5, 2, 3, 4, 6) atau e4m3fn (8 bit, bias 7, tanpa inf)
       skala : e4m3fn (nvfp4) atau e8m0 = 2^(e - 127) (mx*)
       nilai : fl32(kode x skala)
  C  nvfp4 dengan global_scale: tiga kandidat rumus, dicatat mana yang sama bit dengan MLX
  D  tensor expert Inkling 2 asli (lapis 0 gate_proj, bila MODEL diberikan): definisi B == mx.dequantize, plus
     bentuk dan dtype weight_scale_2, dan baris kode mlx-vlm yang memakainya
Pemakaian: python3 -I mlx_fp_cek.py [MODEL_DIR]
"""
import glob
import json
import os
import sys

import mlx.core as mx
import numpy as np

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def e4m3(b):
    b = b.astype(np.int64)
    s = np.where(b & 0x80, -1.0, 1.0)
    e = (b >> 3) & 0xF
    m = b & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7))
    v = np.where((b & 0x7F) == 0x7F, np.nan, v)
    return (s * v).astype(np.float32)


def e8m0(b):
    b = b.astype(np.int64)
    return np.where(b == 0xFF, np.nan, np.ldexp(1.0, b - 127)).astype(np.float32)


def codes(wq, rows, cols, bits):
    raw = np.array(wq).astype("<u4").tobytes()
    a = np.frombuffer(raw, np.uint8).reshape(rows, -1)
    if bits == 8:
        return a.copy()
    lo, hi = a & 0xF, a >> 4
    return np.stack([lo, hi], axis=-1).reshape(rows, cols)


def dequant_f32(wq, s, gs, grp, bits, mode, global_scale=None):
    kw = dict(group_size=grp, bits=bits, mode=mode)
    if global_scale is not None:
        kw["global_scale"] = global_scale
    try:
        r = mx.dequantize(wq, s, None, dtype=mx.float32, **kw)
        how = "dtype=float32"
    except TypeError:
        r = mx.dequantize(wq, s, None, **kw).astype(mx.float32)
        how = "astype (keluaran MLX dibulatkan ke dtype-nya)"
    return np.array(r), how


MODES = [("nvfp4", 16, 4), ("mxfp4", 32, 4), ("mxfp8", 32, 8)]
DT = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}
mx.random.seed(11)
semua = True
print("mlx", mx.__version__)
for mode, grp, bits in MODES:
    for dn, dt in DT.items():
        w = (mx.random.normal((48, 256)) * 0.05).astype(dt)
        out = mx.quantize(w, group_size=grp, bits=bits, mode=mode)
        wq, s = out[0], out[1]
        mx.eval(wq, s)
        c = codes(wq, 48, 256, bits)
        sb = np.array(s).astype(np.uint8)
        code_v = E2M1[c] if bits == 4 else e4m3(c)
        sc_v = e4m3(sb) if mode == "nvfp4" else e8m0(sb)
        ref = (code_v * np.repeat(sc_v, grp, axis=1)).astype(np.float32)
        got, how = dequant_f32(wq, s, None, grp, bits, mode)
        same = np.array_equal(ref.view(np.uint32), got.astype(np.float32).view(np.uint32))
        if not same:
            # dtype MLX hanya membulatkan hasil: bandingkan setelah pembulatan ke dtype bobot
            rr = np.array(mx.array(ref).astype(dt).astype(mx.float32))
            same_r = np.array_equal(rr.view(np.uint32), got.astype(np.float32).view(np.uint32))
            nb = int(np.sum(ref.view(np.uint32) != got.astype(np.float32).view(np.uint32)))
            print(f"{mode:5s} {dn:8s} B: BEDA {nb}/{ref.size} ({how}); setelah pembulatan ke {dn}: "
                  f"{'SAMA' if same_r else 'BEDA'}  wq {tuple(wq.shape)} {wq.dtype} scales {tuple(s.shape)} {s.dtype}")
            semua = semua and same_r
        else:
            print(f"{mode:5s} {dn:8s} B: SAMA ({how})  wq {tuple(wq.shape)} {wq.dtype} scales {tuple(s.shape)} {s.dtype}")

# C: nvfp4 + global_scale
for dn, dt in DT.items():
    w = (mx.random.normal((48, 256)) * 3.0).astype(dt)
    gsc = mx.array(np.float32(448 * 6) / mx.max(mx.abs(w.astype(mx.float32))).item(), dtype=mx.float32)
    try:
        out = mx.quantize(w, group_size=16, bits=4, mode="nvfp4", global_scale=gsc)
    except TypeError as ex:
        print("C: global_scale tidak didukung oleh mx.quantize di versi ini:", ex)
        break
    wq, s = out[0], out[1]
    mx.eval(wq, s)
    got, how = dequant_f32(wq, s, None, 16, 4, "nvfp4", global_scale=gsc)
    c = codes(wq, 48, 256, 4)
    code_v = E2M1[c]
    sc_v = np.repeat(e4m3(np.array(s).astype(np.uint8)), 16, axis=1)
    g = np.float32(np.array(gsc))
    cand = {
        "A fl32(fl32(k*s) / g)": ((code_v * sc_v).astype(np.float32) / g).astype(np.float32),
        "B fl32(k * fl32(s / g))": (code_v * (sc_v / g).astype(np.float32)).astype(np.float32),
        "C fl32(fl32(k*s) * g)": ((code_v * sc_v).astype(np.float32) * g).astype(np.float32),
        "D fl32(k * fl32(s * g))": (code_v * (sc_v * g).astype(np.float32)).astype(np.float32),
    }
    gv = got.astype(np.float32).view(np.uint32)
    hasil = {k: int(np.sum(v.view(np.uint32) != gv)) for k, v in cand.items()}
    print(f"C nvfp4+global {dn:8s} g={g!r} ({how}): beda per kandidat {hasil}")

# D: tensor Inkling asli
if len(sys.argv) > 1:
    md = sys.argv[1]
    files = sorted(glob.glob(os.path.join(md, "*.safetensors")))
    idx = json.load(open(os.path.join(md, "model.safetensors.index.json")))["weight_map"]
    base = "language_model.model.layers.0.mlp.switch_mlp.gate_proj"
    need = {k: idx[k] for k in (base + ".weight", base + ".scales", base + ".weight_scale_2") if k in idx}
    arr = {}
    for k, f in need.items():
        arr[k] = mx.load(os.path.join(md, f))[k]
    wq, s = arr[base + ".weight"], arr[base + ".scales"]
    print(f"D {base}: weight {tuple(wq.shape)} {wq.dtype}, scales {tuple(s.shape)} {s.dtype}", end="")
    if base + ".weight_scale_2" in arr:
        g2 = arr[base + ".weight_scale_2"]
        print(f", weight_scale_2 {tuple(g2.shape)} {g2.dtype} contoh {np.array(g2.astype(mx.float32)).reshape(-1)[:4]}")
    else:
        print(", weight_scale_2 tidak ada")
    e0q, e0s = wq[0], s[0]   # expert 0
    rows = e0q.shape[0]
    cols = e0q.shape[1] * 8
    got, how = dequant_f32(e0q, e0s, None, 16, 4, "nvfp4")
    c = codes(e0q, rows, cols, 4)
    ref = (E2M1[c] * np.repeat(e4m3(np.array(e0s).astype(np.uint8)), 16, axis=1)).astype(np.float32)
    nb = int(np.sum(ref.view(np.uint32) != got.astype(np.float32).view(np.uint32)))
    print(f"D expert 0 [{rows}x{cols}] definisi B vs mx.dequantize ({how}): {'SAMA' if nb == 0 else f'BEDA {nb}'}")
    semua = semua and nb == 0
    try:
        import mlx_vlm
        root = os.path.dirname(mlx_vlm.__file__)
        for f in glob.glob(os.path.join(root, "**", "*.py"), recursive=True):
            for i, line in enumerate(open(f, errors="replace")):
                if "weight_scale_2" in line or "global_scale" in line:
                    print(f"  mlx-vlm {os.path.relpath(f, root)}:{i + 1}: {line.strip()[:140]}")
    except ImportError:
        print("  mlx_vlm tidak terpasang di python ini")
print("SEMUA COCOK" if semua else "ADA YANG BEDA")
