#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Bandingkan logit keluaran engine (mis. Metal bihaba-serve) dengan logit acuan di folder emas/.

    python3 -I cek_logit.py emas/mini_profil2_mlx4 KELUARAN.f32 [--q8] [--toleransi X] [--profil setengah]

KELUARAN: logit prefill seluruh ids.i32, bentuk [T, V], little-endian, f32 (akhiran .f32) atau f64 (.f64).
Tanpa --q8 dibandingkan dengan logit_ref64_sudut32.f64 (model penuh presisi, acuan float64).
Dengan --q8 dibandingkan dengan logit_q8_acuan64.f64 (model *_q8.kisi4, acuan float64 mesin C).

Lulus bila: selisih mutlak maksimum <= toleransi, dan setiap beda argmax hanya terjadi pada token yang
hampir seri (selisih logit acuan kedua token <= 2 x toleransi). Toleransi bawaan dari tabel TOL_BAWAAN
di bawah, atau dari kunci "toleransi" di MANIFEST.json folder acuan.

--profil setengah: untuk engine yang menghitung aktivasi dalam float16/bfloat16 (engine GPU produksi); angka yang
sama dipakai spek 4.3 bagian 6 untuk kelas 3. Lulus bila per token selisih mutlak maks <= 5 % rentang logit acuan
token itu, rata-rata irisan 5 teratas >= 98 %, dan setiap beda argmax hanya pada token hampir seri (selisih logit
acuan kedua token <= 1 % rentang). Angka bisa diubah dengan --rentang, --top5 dan --seri (pecahan, mis. 0.05).
Pustaka standar saja.
"""
import array
import heapq
import json
import os
import sys

TOL_BAWAAN = {  # (penuh, q8): 2 x patokan transformers float32 resmi; q8 dibulatkan ke atas dari hasil CPU float32
    "mini08b": (2.1e-3, 5e-3),
    "mini_bentuk_asli": (3.6e-4, 1e-3),
    "mini_berbagi": (2.2e-4, 1e-3),
}


def baca(path, kode):
    a = array.array(kode)
    with open(path, "rb") as f:
        a.frombytes(f.read())
    if sys.byteorder != "little":
        a.byteswap()
    return a


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    folder, keluaran = argv[0], argv[1]
    q8 = "--q8" in argv
    if "--profil" in argv:
        profil = argv[argv.index("--profil") + 1]
        if profil not in ("penuh", "setengah"):
            print("profil harus penuh atau setengah")
            return 2
        if profil == "setengah":
            return cek_setengah(folder, keluaran, q8, argv)
    nama = os.path.basename(os.path.normpath(folder))
    tol = None
    if "--toleransi" in argv:
        tol = float(argv[argv.index("--toleransi") + 1])
    elif nama in TOL_BAWAAN:
        tol = TOL_BAWAAN[nama][1 if q8 else 0]
    elif os.path.exists(os.path.join(folder, "MANIFEST.json")):
        with open(os.path.join(folder, "MANIFEST.json")) as f:
            tol = (json.load(f).get("toleransi") or {}).get("q8" if q8 else "penuh")
    if tol is None:
        print("toleransi belum diketahui untuk %s, pakai --toleransi" % nama)
        return 2
    with open(os.path.join(folder, "config.json")) as f:
        c = json.load(f)
        V = int((c.get("text_config") or c)["vocab_size"])   # checkpoint resmi Qwen3.5: vocab di text_config
    ids = baca(os.path.join(folder, "ids.i32"), "i")
    T = len(ids)
    acuan = baca(os.path.join(folder, "logit_q8_acuan64.f64" if q8 else "logit_ref64_sudut32.f64"), "d")
    kel = baca(keluaran, "d" if keluaran.endswith(".f64") else "f")
    if len(acuan) != T * V or len(kel) != T * V:
        print("ukuran salah: acuan %d, keluaran %d, harap %d (T=%d, V=%d)" % (len(acuan), len(kel), T * V, T, V))
        return 1
    maks, t_maks, sama, seri, beda = 0.0, 0, 0, 0, 0
    for t in range(T):
        o = t * V
        a1 = a2 = o
        for i in range(o, o + V):
            d = abs(acuan[i] - kel[i])
            if d > maks:
                maks, t_maks = d, t
            if kel[i] > kel[a1]:
                a1 = i
            if acuan[i] > acuan[a2]:
                a2 = i
        if a1 == a2:
            sama += 1
        elif acuan[a2] - acuan[a1] <= 2 * tol:
            seri += 1
        else:
            beda += 1
    lulus = maks <= tol and beda == 0
    print("%s%s: T=%d V=%d | selisih maks %.3e (token %d) | argmax sama %d/%d, hampir seri %d, beda nyata %d"
          % (nama, " q8" if q8 else "", T, V, maks, t_maks, sama, T, seri, beda))
    print("%s (toleransi %.1e)" % ("LULUS" if lulus else "GAGAL", tol))
    return 0 if lulus else 1


def _opsi(argv, nama, bawaan):
    return float(argv[argv.index(nama) + 1]) if nama in argv else bawaan


def _muat(folder, keluaran, q8):
    with open(os.path.join(folder, "config.json")) as f:
        c = json.load(f)
        V = int((c.get("text_config") or c)["vocab_size"])
    T = len(baca(os.path.join(folder, "ids.i32"), "i"))
    acuan = baca(os.path.join(folder, "logit_q8_acuan64.f64" if q8 else "logit_ref64_sudut32.f64"), "d")
    kel = baca(keluaran, "d" if keluaran.endswith(".f64") else "f")
    return T, V, acuan, kel


def cek_setengah(folder, keluaran, q8, argv):
    """Profil presisi-setengah (draf 4.3)."""
    f_rentang, f_top5, f_seri = _opsi(argv, "--rentang", 0.05), _opsi(argv, "--top5", 0.98), _opsi(argv, "--seri", 0.01)
    nama = os.path.basename(os.path.normpath(folder))
    T, V, acuan, kel = _muat(folder, keluaran, q8)
    if len(acuan) != T * V or len(kel) != T * V:
        print("ukuran salah: acuan %d, keluaran %d, harap %d (T=%d, V=%d)" % (len(acuan), len(kel), T * V, T, V))
        return 1
    rasio_maks, t_maks, abs_maks, irisan, sama, seri, beda = 0.0, 0, 0.0, 0, 0, 0, 0
    for t in range(T):
        o = t * V
        ra = acuan[o:o + V]
        rk = kel[o:o + V]
        rentang = max(ra) - min(ra)
        d = max(abs(x - y) for x, y in zip(ra, rk))
        r = d / rentang if rentang > 0 else (0.0 if d == 0 else float("inf"))
        if r > rasio_maks:
            rasio_maks, t_maks = r, t
        abs_maks = max(abs_maks, d)
        ta = heapq.nlargest(5, range(V), key=ra.__getitem__)
        tk = heapq.nlargest(5, range(V), key=rk.__getitem__)
        irisan += len(set(ta) & set(tk))
        if ta[0] == tk[0]:
            sama += 1
        elif ra[ta[0]] - ra[tk[0]] <= f_seri * rentang:
            seri += 1
        else:
            beda += 1
    rata_top5 = irisan / (5.0 * T)
    lulus = rasio_maks <= f_rentang and rata_top5 >= f_top5 and beda == 0
    print("%s%s [presisi-setengah]: T=%d V=%d | selisih maks %.3e = %.2f %% rentang (token %d) | 5 teratas %.1f %% |"
          " argmax sama %d/%d, hampir seri %d, beda nyata %d"
          % (nama, " q8" if q8 else "", T, V, abs_maks, 100 * rasio_maks, t_maks, 100 * rata_top5, sama, T, seri, beda))
    print("%s (batas: selisih <= %.0f %% rentang, 5 teratas >= %.0f %%, seri <= %.0f %% rentang)"
          % ("LULUS" if lulus else "GAGAL", 100 * f_rentang, 100 * f_top5, 100 * f_seri))
    return 0 if lulus else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
