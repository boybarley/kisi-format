#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Hitung ulang data acuan contoh/ dari nol dengan engine acuan numpy (mesin_state.py + ref_qwen35.py).

    python3 -I contoh/alat/hitung_ulang.py [--hanya-state]

Yang dihitung dan dibandingkan bit demi bit dengan isi repo:
  1. emas/mini_profil2_mlx4: logit float64 dari berkas yang hanya memuat profil versi 2 (tanpa config.json).
  2. emas/state_persona_a dan _b: prefill ids[:t + n_user] lalu 64 langkah greedy; token dan logit float64.
  3. state.<persona>.* di models/mini_profil2_mlx4.kisi4: state dihitung dalam float32 dengan presisi simpan
     models/state_persona.json, lalu cek_ids dan cek (spek 4.3 bagian 6). Untuk persona_a, berkas utama sengaja
     memuat cek[0] dengan satu bit diubah (uji S03), jadi cek dibandingkan dengan state_persona.json.
Butuh numpy. Kesamaan bit diuji dengan numpy 2.x di Linux x86-64; pustaka BLAS lain dapat memberi bit terakhir
yang berbeda, dan cek_logit.py / cek_state.py tetap menjadi uji yang mengikat. --hanya-state menjalankan bagian 3 saja.
Kode keluar 0 bila semuanya sama.
"""
import json
import os
import sys
import time

import numpy as np

ALAT = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(ALAT)  # contoh/
sys.path.insert(0, ALAT)
import mesin_state as ms  # noqa: E402  (memasang jalur ref/ dan konverter/ di akar repo)
import kisi_ref  # noqa: E402

UTAMA = os.path.join(C, "models", "mini_profil2_mlx4.kisi4")
PROFIL = os.path.join(C, "models", "mini_profil2_mlx4_profil_saja.kisi4")


def sama_bit(a, b):
    a, b = np.ascontiguousarray(a, np.float64), np.ascontiguousarray(b, np.float64)
    return a.shape == b.shape and np.array_equal(a.view(np.uint64), b.view(np.uint64))


def baca_f64(folder, bentuk):
    return np.fromfile(os.path.join(folder, "logit_ref64_sudut32.f64"), "<f8").reshape(bentuk)


def model():
    e = os.path.join(C, "emas", "mini_profil2_mlx4")
    ids = np.fromfile(os.path.join(e, "ids.i32"), "<i4").tolist()
    m = ms.model_dari_kisi(PROFIL, np.float64)
    z, _ = m.prefill(ids)
    ok = sama_bit(z, baca_f64(e, z.shape))
    print("emas/mini_profil2_mlx4: logit %d x %d sama bit: %s" % (z.shape[0], z.shape[1], ok))
    return ok


def persona():
    m = ms.model_dari_kisi(UTAMA, np.float64)
    hasil = True
    for p in ("persona_a", "persona_b"):
        e = os.path.join(C, "emas", "state_" + p)
        man = json.load(open(os.path.join(e, "MANIFEST.json"), encoding="utf-8"))
        ids = np.fromfile(os.path.join(e, "ids.i32"), "<i4").tolist()
        acuan = np.fromfile(os.path.join(e, "token_acuan.i32"), "<i4").tolist()
        t, nu, n = man["t"], man["n_user"], len(acuan)
        z, st = m.prefill(ids[:t + nu])
        baris, zz, token = [z[t - 1:]], z[-1], []
        for j in range(n):
            g = int(np.argmax(zz))
            token.append(g)
            if j < n - 1:
                zz = m.langkah(g, st)
                baris.append(zz[None, :])
        L = np.concatenate(baris, 0)
        ok_t, ok_l = token == acuan, sama_bit(L, baca_f64(e, L.shape))
        print("emas/state_%s: %d token sama: %s, logit sama bit: %s" % (p, n, ok_t, ok_l))
        hasil = hasil and ok_t and ok_l
    return hasil


def state():
    sp = json.load(open(os.path.join(C, "models", "state_persona.json"), encoding="utf-8"))["persona"]
    k = kisi_ref.Kisi(UTAMA, reader_minor=3)
    hasil = True
    for nama, info in sorted(sp.items()):
        m = ms.model_dari_kisi(PROFIL, np.float32, info["cache"])
        ids = info["ids"]
        _, st = m.prefill(ids[:-1])
        bag = m.ekspor_state(st, info["cache"])
        z = m.langkah(int(ids[-1]), st)
        cek_ids, cek = ms.buat_cek(z)
        ok_s = all(ms.ke_byte(a, dt) == bytes(k.raw("state.%s.%s" % (nama, b))) for b, (dt, _, a) in bag.items())
        ok_c = cek_ids == info["cek_ids"] and cek.astype("<f4").tobytes() == np.array(info["cek"], "<f4").tobytes()
        print("state.%s: %d tensor sama byte: %s, cek_ids dan cek sama bit: %s" % (nama, len(bag), ok_s, ok_c))
        hasil = hasil and ok_s and ok_c
    k.close()
    return hasil


def main():
    t0 = time.time()
    ok = state()
    if "--hanya-state" not in sys.argv:
        ok = model() and ok
        ok = persona() and ok
    print("SEMUA SAMA" if ok else "ADA YANG BEDA", "(%.0f s)" % (time.time() - t0))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
