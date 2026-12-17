#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Logit acuan dari satu berkas KISI 4.2 saja (profil 1, Qwen3.5): berkas .kisi4 -> folder emas untuk cek_logit.py.

    python3 -I alat/buat_emas_kisi.py BERKAS.kisi4 FOLDER_EMAS [--ids ids.i32]

Semua bahan diambil dari berkas itu sendiri: nilai tensor menurut spek 5.6 (ref/kisi_ref.py; BF16, F16, F32 dan
QPACK), config.json dan generation_config.json dari seksi files. Tanpa --ids, teks tetap TEKS_EMAS di bawah
ditokenisasi dengan tokenizer.json tertanam (butuh paket tokenizers). Nilai ditulis sebagai safetensors float32
bernama Hugging Face lalu dijalankan alat/ref_qwen35.py dalam float64 (acuan) dan float32 (patokan toleransi).

MoE (profil 3): acuan juga menulis jejak router ahli_ref64.i32 dan margin_router_ref64.f64 (lihat MANIFEST "moe"),
sehingga engine bisa membandingkan pilihan ahlinya per token per lapis.

Norm: ref_qwen35 memakai rumus HF (1 + w). Bila profil norm_plus_one = 0 (checkpoint MLX, norm tersimpan sebagai
1 + w), alat ini mengurangkan 1 dari n1, n2, qn, kn dan norm_akhir sebelum menulis (tepat dalam float32 untuk
rentang nilai ini); gn (norm bergerbang) tidak pernah diubah. Tensor mtp.* tidak dipakai acuan.
"""
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile

import numpy as np

AKAR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # akar repo
sys.path.insert(0, os.path.join(AKAR, "ref"))
sys.path.insert(0, os.path.join(AKAR, "konverter"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # contoh/alat
import kisi_ref  # noqa: E402
from kisi_konversi import PETA_LAPIS  # noqa: E402
from ref_qwen35 import Qwen35Ref  # noqa: E402

TEKS_EMAS = ("KISI adalah format model terbuka untuk model bahasa rekuren. Satu berkas memuat bobot, tokenizer, "
             "templat chat, sidik SHA-256 dan uji diri, sehingga mesin dapat memeriksa dirinya sebelum melayani. "
             "The same file runs on Metal, on the C reference engine and in the conformance kit, and every engine "
             "must reproduce the gold logits within the stated tolerance. Bobot QPACK dibaca tanpa salinan.")
NORM_1W = {"n1", "n2", "qn", "kn"}
# Nama KISI lapis MoE (dari konverter MLX) -> nama yang dibaca alat/ref_qwen35.py
PETA_MOE = {"mlp.switch_mlp.gate_proj": "mlp.experts.gate_proj", "mlp.switch_mlp.up_proj": "mlp.experts.up_proj",
            "mlp.switch_mlp.down_proj": "mlp.experts.down_proj", "mlp.gate": "mlp.gate.weight",
            "mlp.shared_expert.gate_proj": "mlp.shared_expert.gate_proj.weight",
            "mlp.shared_expert.up_proj": "mlp.shared_expert.up_proj.weight",
            "mlp.shared_expert.down_proj": "mlp.shared_expert.down_proj.weight",
            "mlp.shared_expert_gate": "mlp.shared_expert_gate.weight"}


def nama_hf(n):
    if n == "emb":
        return "model.embed_tokens.weight"
    if n == "norm_akhir":
        return "model.norm.weight"
    if n == "kepala":
        return "lm_head.weight"
    if n.startswith("L") and "." in n:
        l, k = n[1:].split(".", 1)
        if k in PETA_MOE:
            return "model.layers.%s.%s" % (l, PETA_MOE[k])
        for kn, hf in PETA_LAPIS:
            if kn == k:
                return "model.layers.%s.%s" % (l, hf)
    return None


def tulis_st(path, tensors):
    hdr, off = {}, 0
    for k, (bentuk, arr) in tensors.items():
        hdr[k] = {"dtype": "F32", "shape": bentuk, "data_offsets": [off, off + arr.size * 4]}
        off += arr.size * 4
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for bentuk, arr in tensors.values():
            f.write(np.ascontiguousarray(arr, "<f4").tobytes())


def folder_acuan(berkas, tmp):
    """Tulis config.json + model.safetensors (float32, nama HF) dari berkas KISI ke tmp. Mengembalikan Kisi info."""
    k = kisi_ref.Kisi(berkas)
    prof = k.profile or {}
    if prof.get("family") not in (1, "qwen35", 3, "qwen_moe_hybrid"):
        raise SystemExit("hanya profil 1 (Qwen3.5) dan 3 (Qwen3.5-MoE) yang didukung acuan ini")
    npo = int(prof.get("norm_plus_one", 1))
    tens = {}
    for n, t in k.tensors.items():
        hf = nama_hf(n)
        if hf is None:
            continue
        bentuk = list(t["shape"])
        v = np.asarray(k.values(n), np.float32).reshape(bentuk)
        if npo == 0 and (n == "norm_akhir" or n.split(".", 1)[-1] in NORM_1W):
            v = v - np.float32(1.0)
        if n.endswith(".konv"):
            v = v.reshape(bentuk[0], 1, bentuk[1])
            bentuk = [bentuk[0], 1, bentuk[1]]
        tens[hf] = (bentuk, v)
    tulis_st(os.path.join(tmp, "model.safetensors"), tens)
    with open(os.path.join(tmp, "config.json"), "wb") as f:
        f.write(k.file("config.json"))
    files = {nm: k.file(nm) for nm in k.files}
    st = k.selftest
    k.close()
    return files, st, npo


def ids_teks(tok_json, teks):
    from tokenizers import Tokenizer
    return np.array(Tokenizer.from_str(tok_json.decode("utf-8")).encode(teks, add_special_tokens=False).ids, "<i4")


def naik(x):
    if x <= 0:
        return 1e-12
    e = math.floor(math.log10(x))
    return float("%.1g" % (math.ceil(x / 10 ** e) * 10 ** e))


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    berkas, keluar = argv[1], argv[2]
    with tempfile.TemporaryDirectory() as tmp:
        files, _, npo = folder_acuan(berkas, tmp)
        if "--ids" in argv:
            ids = np.fromfile(argv[argv.index("--ids") + 1], "<i4")
        else:
            ids = ids_teks(files["tokenizer.json"], TEKS_EMAS)
        r64, r32 = Qwen35Ref(tmp, np.float64), Qwen35Ref(tmp, np.float32)
        l64, _ = r64.maju(ids)
        l32, _ = r32.maju(ids)
    os.makedirs(keluar, exist_ok=True)
    for n in ("config.json", "generation_config.json"):
        if n in files:
            with open(os.path.join(keluar, n), "wb") as f:
                f.write(files[n])
    ids.astype("<i4").tofile(os.path.join(keluar, "ids.i32"))
    np.asarray(l64, "<f8").tofile(os.path.join(keluar, "logit_ref64_sudut32.f64"))
    if r64.c.E:     # jejak router acuan: ahli terpilih [T, L, top] dan selisih peluang terkecil per token [T]
        np.asarray(r64.ahli_token, "<i4").tofile(os.path.join(keluar, "ahli_ref64.i32"))
        np.asarray(r64.margin_token, "<f8").tofile(os.path.join(keluar, "margin_router_ref64.f64"))
    d = float(np.abs(l32.astype(np.float64) - l64).max())
    with open(berkas, "rb") as f:
        sidik = hashlib.sha256(f.read()).hexdigest()
    srt = np.sort(l64, axis=1)
    man = {"nama": os.path.basename(os.path.normpath(keluar)), "T": int(len(ids)),
           "berkas_kisi": os.path.basename(berkas), "sha256_berkas_kisi": sidik,
           "acuan": "ref_qwen35.py float64 (sudut RoPE float32) atas nilai tensor spek 5.6 dari berkas KISI",
           "norm_plus_one_berkas": npo,
           "toleransi": {"penuh": naik(2 * d)},
           "cocok": {"ref32_vs_ref64": d, "argmax_sama_ref32_ref64": float((l32.argmax(1) == l64.argmax(1)).mean())},
           "selisih_dua_teratas_ref64": {"min": float((srt[:, -1] - srt[:, -2]).min()),
                                         "median": float(np.median(srt[:, -1] - srt[:, -2]))}}
    if r64.c.E:
        man["moe"] = {"ahli": r64.c.E, "aktif": r64.c.top,
                      "margin_router_min_ref64": r64.margin_router,
                      "jejak": "ahli_ref64.i32 [T, L, top] int32 (ahli terpilih, urut peluang turun); "
                               "margin_router_ref64.f64 [T] (selisih peluang ke-k dan ke-(k+1), terkecil di semua lapis)",
                      "catatan": "selisih peluang router terkecil antara ahli ke-k dan ke-(k+1); bila sangat kecil, "
                                 "engine presisi lain boleh memilih ahli lain pada token itu"}
    if "--ids" not in argv:
        man["teks"] = TEKS_EMAS
    man["sha256"] = {}
    for n in sorted(os.listdir(keluar)):
        if n != "MANIFEST.json":
            with open(os.path.join(keluar, n), "rb") as f:
                man["sha256"][n] = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(keluar, "MANIFEST.json"), "w") as f:
        json.dump(man, f, indent=1)
    print("%s: T=%d, float32 vs float64 %.3e, toleransi %.0e, selisih dua teratas min %.3f"
          % (man["nama"], len(ids), d, man["toleransi"]["penuh"], man["selisih_dua_teratas_ref64"]["min"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
