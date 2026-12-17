#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""KISI 4.3: uji konverter --profil 2 untuk aturan penulis W01 dan W02 (spek 4.3 bagian 3). Hanya pustaka standar.

    python3 -I konverter/uji_aturan_43.py FOLDER_HF_QWEN35 [FOLDER_MLX_QWEN35]

FOLDER_HF harus membawa kepala MTP lengkap (mtp.fc + mtp.layers.0.*) dan mrope_section yang cocok dengan rot_dim
(misalnya model mini produksi). Folder asal tidak diubah; tiap kasus dibuat di folder sementara.

(4) mtp_layers = indeks lapis mtp.layers.<i>., tepat 0 .. mtp_layers - 1; 0 berarti tidak ada tensor mtp.*:
  hf_mtp_utuh       : kepala MTP lengkap -> mtp_layers 1 (LULUS)
  hf_mtp_dibuang    : semua mtp.* dihapus, config tetap 1 lapis -> mtp_layers 0, kartu mencatat config 1 (LULUS)
  hf_mtp_dua        : lapis 0 digandakan jadi lapis 1, config 2 -> mtp_layers 2 (LULUS)
  hf_mtp_tanpa_lapis: hanya mtp.fc / mtp.norm, tanpa mtp.layers.* -> GAGAL
  hf_mtp_loncat     : mtp.layers.0.* diganti nama jadi mtp.layers.1.* -> GAGAL
(5) mrope yang tidak cocok dengan rot_dim boleh dibuang dengan catatan hanya bila berkas tidak membawa visual.*:
  hf_mrope_buang    : mrope tidak cocok, tanpa visi -> mrope 0, kartu mrope_dropped (LULUS)
  hf_mrope_visi     : mrope tidak cocok, dengan tensor visi -> GAGAL
  hf_mrope_visi_buang: seperti hf_mrope_visi dengan --visi buang -> tanpa visual.*, mrope dibuang (LULUS)
  hf_mrope_visi_cocok: mrope cocok, dengan tensor visi -> mrope tetap, visual.* ikut (LULUS)
  mlx_mrope_visi    : (bila FOLDER_MLX diberikan) mrope tidak cocok, dengan vision_tower.* -> GAGAL
  mlx_mtp_dibuang   : (bila FOLDER_MLX diberikan) checkpoint tanpa mtp.*, config menyebut lapis MTP -> 0 (LULUS)
Setiap berkas yang lulus diperiksa ulang dengan pembaca acuan 4.3 (verify, termasuk aturan R05).
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(AKAR, "ref"))
import kisi_ref  # noqa: E402
HF = os.path.join(AKAR, "konverter", "kisi_konversi.py")
MLX = os.path.join(AKAR, "konverter", "mlx_ke_kisi.py")
REF = os.path.join(AKAR, "ref", "kisi_ref.py")


def baca_st(path):
    with open(path, "rb") as f:
        b = f.read()
    n = struct.unpack_from("<Q", b, 0)[0]
    hdr = json.loads(b[8:8 + n])
    meta = hdr.pop("__metadata__", None)
    return {k: (v["dtype"], v["shape"], b[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]])
            for k, v in hdr.items()}, meta


def tulis_st(path, t, meta):
    hdr, off, isi = {}, 0, []
    for k, (dt, sh, b) in sorted(t.items()):
        hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(b)]}
        off += len(b)
        isi.append(b)
    if meta:
        hdr["__metadata__"] = meta
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(isi))


def jalankan(*arg):
    r = subprocess.run([sys.executable, "-I"] + list(arg), capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()[-1:]


def salin(tmp, asal, nama, ubah_t=None, ubah_cfg=None):
    d = os.path.join(tmp, nama)
    shutil.copytree(asal, d)
    st = sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
    for f in os.listdir(d):
        if f.endswith(".index.json"):
            os.remove(os.path.join(d, f))
    if ubah_t:
        if len(st) != 1:
            raise SystemExit("uji ini butuh folder dengan satu berkas safetensors")
        t, meta = baca_st(os.path.join(d, st[0]))
        ubah_t(t)
        tulis_st(os.path.join(d, st[0]), t, meta)
    if ubah_cfg:
        with open(os.path.join(d, "config.json")) as f:
            c = json.load(f)
        ubah_cfg(c.get("text_config", c))
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(c, f)
    return d


def periksa(path):
    """-> (lolos verify 4.3, profil, kartu blok profile_v2, nama tensor)."""
    rc, out = jalankan(REF, "verify", path, "--spek", "4.3")
    if rc:
        return False, None, None, None, out
    k = kisi_ref.Kisi(path, reader_minor=3)
    try:
        return True, dict(k.profile), (k.provenance or {}).get("profile_v2") or {}, set(k.tensors), out
    finally:
        k.close()


def rope_cfg(tc):
    r = tc.get("rope_parameters")
    if r is None:
        r = tc["rope_parameters"] = {}
    return r


def main(argv):
    if len(argv) not in (2, 3):
        print(__doc__)
        return 2
    hf, mlx = argv[1], argv[2] if len(argv) == 3 else None
    hasil = []
    with tempfile.TemporaryDirectory() as tmp:
        k_out = [0]

        def konversi(alat, d, *opsi):
            k_out[0] += 1
            keluar = os.path.join(tmp, "o%d.kisi4" % k_out[0])
            rc, out = jalankan(alat, d, keluar, "--profil", "2", *opsi)
            return rc, out, keluar

        def lulus(nama, alat, d, syarat, *opsi):
            rc, out, keluar = konversi(alat, d, *opsi)
            ok, p, kb, nama_t, out2 = (False, None, None, None, []) if rc else periksa(keluar)
            hasil.append((nama, bool(ok and syarat(p, kb, nama_t)), out + (out2 or [])))

        def gagal(nama, alat, d, kata, *opsi):
            rc, out, _ = konversi(alat, d, *opsi)
            hasil.append((nama, rc != 0 and any(kata in x for x in out), out))

        t0, _ = baca_st(os.path.join(hf, sorted(f for f in os.listdir(hf) if f.endswith(".safetensors"))[0]))
        if not any(k.startswith("mtp.layers.0.") for k in t0) or "mtp.fc.weight" not in t0:
            raise SystemExit("FOLDER_HF harus membawa mtp.fc.weight dan mtp.layers.0.*")

        def ada_mtp(nama_t):
            return any(x.startswith("mtp.") for x in nama_t)

        # ---- (4) MTP ----
        lulus("hf_mtp_utuh", HF, salin(tmp, hf, "a"),
              lambda p, kb, n: p["mtp_layers"] == 1 and ada_mtp(n) and "mtp_layers" not in kb)

        def buang_mtp(t):
            for k in [k for k in t if k.startswith("mtp.")]:
                del t[k]
        lulus("hf_mtp_dibuang", HF, salin(tmp, hf, "b", buang_mtp),
              lambda p, kb, n: p["mtp_layers"] == 0 and p["mtp_dedicated_emb"] == 0 and not ada_mtp(n) and
              kb.get("mtp_layers", {}).get("config") == 1)

        def dua(t):
            for k in [k for k in t if k.startswith("mtp.layers.0.")]:
                t["mtp.layers.1." + k[len("mtp.layers.0."):]] = t[k]

        def cfg2(tc):
            tc["mtp_num_hidden_layers"] = 2
        lulus("hf_mtp_dua", HF, salin(tmp, hf, "c", dua, cfg2),
              lambda p, kb, n: p["mtp_layers"] == 2 and "mtp_layers" not in kb)

        def tanpa_lapis(t):
            for k in [k for k in t if k.startswith("mtp.layers.")]:
                del t[k]
        gagal("hf_mtp_tanpa_lapis", HF, salin(tmp, hf, "d", tanpa_lapis), "tanpa satu pun mtp.layers")

        def loncat(t):
            for k in [k for k in t if k.startswith("mtp.layers.0.")]:
                t["mtp.layers.1." + k[len("mtp.layers.0."):]] = t.pop(k)
        gagal("hf_mtp_loncat", HF, salin(tmp, hf, "e", loncat), "indeks lapis MTP")

        # ---- (5) mrope dan visi ----
        def mrope_salah(tc):
            r = rope_cfg(tc)
            ms = list(r.get("mrope_section") or [11, 11, 10])
            r["mrope_section"] = [ms[0] + 1] + ms[1:]
            r["mrope_interleaved"] = True

        def mrope_cocok(tc):
            r = rope_cfg(tc)
            if not r.get("mrope_section"):
                raise SystemExit("FOLDER_HF harus membawa mrope_section yang cocok dengan rot_dim")

        def visi_hf(t):
            t["model.visual.blocks.0.attn.qkv.weight"] = ("BF16", [2, 2], bytes(range(8)))
            t["model.visual.blocks.0.attn.qkv.bias"] = ("BF16", [2], bytes([5, 6, 7, 8]))

        def tanpa_visi(n):
            return not any(x.startswith("visual.") for x in n)

        lulus("hf_mrope_buang", HF, salin(tmp, hf, "f", None, mrope_salah),
              lambda p, kb, n: p["mrope_section"] == [0, 0, 0] and "mrope_dropped" in kb and tanpa_visi(n))
        gagal("hf_mrope_visi", HF, salin(tmp, hf, "g", visi_hf, mrope_salah), "posisi gambar")
        lulus("hf_mrope_visi_buang", HF, salin(tmp, hf, "g2", visi_hf, mrope_salah),
              lambda p, kb, n: p["mrope_section"] == [0, 0, 0] and "mrope_dropped" in kb and tanpa_visi(n),
              "--visi", "buang")
        lulus("hf_mrope_visi_cocok", HF, salin(tmp, hf, "h", visi_hf, mrope_cocok),
              lambda p, kb, n: p["mrope_section"] != [0, 0, 0] and "mrope_dropped" not in kb and not tanpa_visi(n))

        if mlx:
            def visi_mlx(t):
                t["vision_tower.blocks.0.attn.qkv.weight"] = ("BF16", [2, 2], bytes(range(8)))
                t["vision_tower.blocks.0.attn.qkv.bias"] = ("BF16", [2], bytes([5, 6, 7, 8]))
            gagal("mlx_mrope_visi", MLX, salin(tmp, mlx, "i", visi_mlx, mrope_salah), "posisi gambar")

            def cfg1(tc):
                tc["mtp_num_hidden_layers"] = 1
            lulus("mlx_mtp_dibuang", MLX, salin(tmp, mlx, "j", buang_mtp, cfg1),
                  lambda p, kb, n: p["mtp_layers"] == 0 and not ada_mtp(n) and
                  kb.get("mtp_layers", {}).get("config") == 1)

    semua = True
    for nama, ok, out in hasil:
        semua &= ok
        print("%-20s %s   %s" % (nama, "SESUAI" if ok else "TIDAK SESUAI", " | ".join(out)[:150]))
    print("SEMUA %d KASUS SESUAI" % len(hasil) if semua else "ADA KASUS TIDAK SESUAI")
    return 0 if semua else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
