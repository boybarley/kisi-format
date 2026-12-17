#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Uji state tertanam KISI 4.3 (bagian 6, uji Level 3 S03) untuk engine lain, mis. bihaba-serve.

    python3 -I cek_state.py cek    BERKAS.kisi4 NAMA Z.f32 [--kelas 1|3] [--cek-acuan emas/state_NAMA]
    python3 -I cek_state.py tf     emas/state_NAMA KELUARAN.f32
    python3 -I cek_state.py bebas  emas/state_NAMA TOKEN.i32
    python3 -I cek_state.py banding A.f32 B.f32 --kelas 1|2 [--V 4096]

cek      Z = logit engine (V nilai) sesudah memuat state.NAMA dan memproses ids[t - 1] sendiri. Dibandingkan dengan
         cek_ids/cek di berkas: kelas 1 = 8 id dan nilai f32 sama bit; kelas 3 = aturan normatif spek 6 (5 % dan 1 %
         dari rentang R engine). Bawaan: kelas 3. Juga dicetak status state (S01/S02/ok) dan value_root dari
         ref/kisi_ref.py. GAGAL berarti engine tidak boleh memakai state dan harus menghitung ulang dari ids.
         --cek-acuan: pakai cek benar dari MANIFEST emas (cek_berkas) sebagai ganti cek di berkas; untuk
         persona_a, yang cek[0]-nya di berkas sengaja diubah satu bit, jadi jalur "state dipakai" tetap bisa diuji.
tf       teacher forcing: KELUARAN = logit engine [baris, V] untuk ids[t - 1 ... T - 1] dari emas (muat state, lalu
         proses sisa ids.i32 dengan token acuan), urutan baris sama dengan logit_ref64_sudut32.f64. Profil
         setengah per baris: selisih maks <= 5 % rentang acuan baris itu, rata-rata irisan 5 teratas >= 98 %, beda
         argmax hanya di baris hampir seri (selisih dua teratas acuan <= 1 % rentang). Untuk kelas 3 (lintas engine).
bebas    greedy bebas: TOKEN = 64 token greedy engine sesudah state + giliran user (ids[t ... t + n_user - 1]).
         Lulus bila sama dengan token_acuan.i32 sampai cabang pertama dan cabang itu terjadi di posisi hampir seri
         acuan (selisih logit acuan token acuan dan token engine <= 1 % rentang). Sesudah cabang tidak dibandingkan.
banding  dua keluaran engine yang sama, bentuk sama: A = jalur state, B = prefill penuh sendiri. Kelas 1: sama bit
         (patokan a). Kelas 2: profil setengah dengan B sebagai acuan (patokan e, batas kelompok prefill berbeda).

Berkas logit little-endian f32 (.f32) atau f64 (.f64); token .i32. Pustaka standar saja, kecuali `cek` yang memakai
ref/kisi_ref.py dari repo ini (../ref/).
"""
import array
import heapq
import json
import os
import struct
import sys

AKAR = os.path.dirname(os.path.abspath(__file__))
RENTANG, TOP5, SERI = 0.05, 0.98, 0.01


def baca(path, kode=None):
    if kode is None:
        kode = "i" if path.endswith(".i32") else ("d" if path.endswith(".f64") else "f")
    a = array.array(kode)
    with open(path, "rb") as f:
        a.frombytes(f.read())
    if sys.byteorder != "little":
        a.byteswap()
    return a


def manifest(folder):
    with open(os.path.join(folder, "MANIFEST.json"), encoding="utf-8") as f:
        return json.load(f)


def top8(z):
    return sorted(range(len(z)), key=lambda i: (-z[i], i))[:8]


def kelas3(z, cek_ids, cek):
    """Spek 4.3 bagian 6, kelas 3. Mengembalikan (lulus, teks rincian)."""
    R = max(z) - min(z)
    zk = [z[i] for i in cek_ids]
    s1 = max(abs(zk[k] - cek[k]) for k in range(8))
    a1 = s1 <= 0.05 * R
    a2, tukar = True, 0.0
    for j in range(8):
        for k in range(j + 1, 8):
            if zk[j] < zk[k]:
                tukar = max(tukar, cek[j] - cek[k])
                a2 = a2 and cek[j] - cek[k] <= 0.01 * R
    top1 = max(range(len(z)), key=lambda i: (z[i], -i))
    a3 = top1 == cek_ids[0] or (top1 in cek_ids and cek[0] - cek[cek_ids.index(top1)] <= 0.01 * R)
    teks = ("R=%.4f | selisih maks %.4g = %.2f %% R (aturan 1 %s) | tukar urutan maks %.2f %% R (aturan 2 %s) | "
            "top-1 engine %d (aturan 3 %s)" % (R, s1, 100 * s1 / R if R else 0, "ok" if a1 else "GAGAL",
                                                100 * tukar / R if R else 0, "ok" if a2 else "GAGAL", top1,
                                                "ok" if a3 else "GAGAL"))
    return a1 and a2 and a3, teks


def kelas1(z, cek_ids, cek):
    f32 = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]
    ids = top8(z)
    return ids == list(cek_ids) and [f32(z[i]) for i in ids] == [f32(c) for c in cek]


def setengah(acuan, kel, V, baris_seri=None):
    """Profil setengah per baris. Mengembalikan (lulus, teks)."""
    T = len(acuan) // V
    rasio_maks, t_maks, irisan, sama, seri, beda = 0.0, 0, 0, 0, 0, 0
    for t in range(T):
        ra, rk = acuan[t * V:(t + 1) * V], kel[t * V:(t + 1) * V]
        R = max(ra) - min(ra)
        d = max(abs(x - y) for x, y in zip(ra, rk))
        r = d / R if R > 0 else (0.0 if d == 0 else float("inf"))
        if r > rasio_maks:
            rasio_maks, t_maks = r, t
        ta = heapq.nlargest(5, range(V), key=ra.__getitem__)
        tk = heapq.nlargest(5, range(V), key=rk.__getitem__)
        irisan += len(set(ta) & set(tk))
        if ta[0] == tk[0]:
            sama += 1
        elif ra[ta[0]] - ra[tk[0]] <= SERI * R:
            seri += 1
        else:
            beda += 1
    rata5 = irisan / (5.0 * T)
    lulus = rasio_maks <= RENTANG and rata5 >= TOP5 and beda == 0
    return lulus, ("baris=%d | selisih maks %.2f %% rentang (baris %d) | 5 teratas %.1f %% | argmax sama %d/%d, "
                   "hampir seri %d, beda nyata %d" % (T, 100 * rasio_maks, t_maks, 100 * rata5, sama, T, seri, beda))


def m_cek(argv):
    for d in (os.path.join(AKAR, "ref"), os.path.join(os.path.dirname(AKAR), "ref")):
        if os.path.isfile(os.path.join(d, "kisi_ref.py")):
            sys.path.insert(0, d)
            break
    import kisi_ref
    berkas, nama, zf = argv[0], argv[1], argv[2]
    kls = argv[argv.index("--kelas") + 1] if "--kelas" in argv else "3"
    k = kisi_ref.Kisi(berkas, reader_minor=3)
    status = k.states().get(nama)
    vr = k.value_root()
    if status != "ok":
        print("state %s: %s (state ditolak, hitung ulang dari ids)" % (nama, status))
        k.close()
        return 1
    pre = "state.%s." % nama
    cek_ids = list(struct.unpack("<8i", bytes(k.raw(pre + "cek_ids"))))
    cek = list(struct.unpack("<8f", bytes(k.raw(pre + "cek"))))
    t = k.tensors[pre + "ids"]["shape"][0]
    V = k.vocab
    k.close()
    if "--cek-acuan" in argv:
        cb = manifest(argv[argv.index("--cek-acuan") + 1])["cek_berkas"]
        cek_ids, cek = list(cb["cek_ids"]), [struct.unpack("<f", struct.pack("<f", c))[0] for c in cb["cek"]]
        print("cek dari MANIFEST emas (cek_berkas), bukan dari berkas")
    z = baca(zf)
    if len(z) != V:
        print("ukuran Z salah: %d nilai, harap V = %d" % (len(z), V))
        return 1
    print("state %s: ok, t=%d, value_root %s" % (nama, t, vr))
    if kls == "1":
        lulus = kelas1(z, cek_ids, cek)
        print("kelas 1 (sama bit): %s" % ("LULUS" if lulus else "GAGAL"))
    else:
        lulus, teks = kelas3(z, cek_ids, cek)
        print("kelas 3: %s" % teks)
        print("LULUS" if lulus else "GAGAL")
    if not lulus:
        print("state tidak dipakai: engine menghitung ulang dari ids")
    return 0 if lulus else 1


def m_tf(argv):
    folder, kel_f = argv[0], argv[1]
    man = manifest(folder)
    n, V = man["bentuk_logit"]
    acuan = baca(os.path.join(folder, "logit_ref64_sudut32.f64"), "d")
    kel = baca(kel_f)
    if len(acuan) != n * V or len(kel) != n * V:
        print("ukuran salah: acuan %d, keluaran %d, harap %d (baris %d, V %d)" % (len(acuan), len(kel), n * V, n, V))
        return 1
    lulus, teks = setengah(acuan, kel, V)
    print("%s teacher forcing [profil setengah]: %s" % (man["nama"], teks))
    print("LULUS" if lulus else "GAGAL")
    return 0 if lulus else 1


def m_bebas(argv):
    folder, tok_f = argv[0], argv[1]
    man = manifest(folder)
    n, V = man["bentuk_logit"]
    G = list(baca(os.path.join(folder, "token_acuan.i32"), "i"))
    E = list(baca(tok_f, "i"))
    if len(E) < len(G):
        print("token engine %d, harap %d" % (len(E), len(G)))
        return 1
    acuan = baca(os.path.join(folder, "logit_ref64_sudut32.f64"), "d")
    for j, (g, e) in enumerate(zip(G, E)):
        if g == e:
            continue
        r = man["n_user"] + j
        ra = acuan[r * V:(r + 1) * V]
        R = max(ra) - min(ra)
        sel = ra[g] - ra[e]
        lulus = sel <= SERI * R
        print("%s greedy bebas: sama %d token, cabang di token %d (acuan %d, engine %d): selisih acuan %.2f %% "
              "rentang (%s)" % (man["nama"], j, j, g, e, 100 * sel / R, "hampir seri" if lulus else "bukan seri"))
        print("LULUS" if lulus else "GAGAL")
        return 0 if lulus else 1
    print("%s greedy bebas: %d token sama dengan acuan" % (man["nama"], len(G)))
    print("LULUS")
    return 0


def m_banding(argv):
    a_f, b_f = argv[0], argv[1]
    kls = argv[argv.index("--kelas") + 1] if "--kelas" in argv else None
    V = int(argv[argv.index("--V") + 1]) if "--V" in argv else 4096
    if kls not in ("1", "2"):
        print("--kelas 1 atau 2")
        return 2
    if kls == "1":
        with open(a_f, "rb") as f1, open(b_f, "rb") as f2:
            lulus = f1.read() == f2.read()
        print("kelas 1 (sama bit): %s" % ("LULUS" if lulus else "GAGAL"))
        return 0 if lulus else 1
    a, b = baca(a_f), baca(b_f)
    if len(a) != len(b) or len(a) % V:
        print("ukuran salah: %d dan %d (V %d)" % (len(a), len(b), V))
        return 1
    lulus, teks = setengah(b, a, V)
    print("kelas 2 [profil setengah, acuan = prefill sendiri]: %s" % teks)
    print("LULUS" if lulus else "GAGAL")
    return 0 if lulus else 1


def main(argv):
    mode = {"cek": (m_cek, 3), "tf": (m_tf, 2), "bebas": (m_bebas, 2), "banding": (m_banding, 2)}
    if len(argv) < 1 or argv[0] not in mode or len(argv) - 1 < mode[argv[0]][1]:
        print(__doc__)
        return 2
    return mode[argv[0]][0](argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
