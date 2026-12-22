#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Konverter 0.4: checkpoint MLX (mlx_lm) -> KISI 4.2 (minor 2) dengan menyalin byte, tanpa kuantisasi ulang.

    python3 -I mlx_ke_kisi.py FOLDER_MLX keluar.kisi4 [--selftest uji.json] [--kartu kartu.json]
                              [--norma deteksi|mlx|hf] [--shard GB] [--peta peta.tsv] [--visi bawa|buang]
                              [--mtp-dari FOLDER_HF] [--profil 1|2]

--profil 2 (0.4, KISI 4.3.0): profil versi 2 dalam berkas minor 3 (compat_minor 0), sama dengan kisi_konversi.py
--profil 2: RoPE berskala, daftar EOS, sampling bawaan dari generation_config.json dan lapis MTP ada di profil.
Untuk MoE (keluarga 3) mrope_section ikut juga di ekstensi keluarga 3. Hanya pembaca 4.3 yang menerimanya; bawaan
--profil 1 menghasilkan berkas yang sama byte dengan versi 0.3.

Masukan: folder MLX (config.json + *.safetensors, juga hasil mlx_lm.convert dari model Qwen3.5 / Qwen3.5-MoE /
Qwen3). Setiap bobot terkuantisasi MLX (U32 + .scales + .biases, mode affine) menjadi QPACK dengan byte yang sama;
tensor lain (BF16/F16/F32: norm, konv1d, A_log, dt_bias, ...) disalin apa adanya. Satu-satunya tensor yang dihitung
adalah rope.inv_freq (A.2). config.json, generation_config.json, tokenizer.json, tokenizer_config.json,
special_tokens_map.json dan chat_template.jinja ikut disimpan byte demi byte di seksi files.

Nama: profil 1/2 memakai nama A.2 (L<i>.qkv, ...). Lapis MoE (profil 3, provisional) memakai akhiran nama MLX:
L<i>.mlp.switch_mlp.{gate,up,down}_proj (ahli di dimensi pertama), L<i>.mlp.gate, L<i>.mlp.shared_expert.*,
L<i>.mlp.shared_expert_gate. Tensor MTP ikut sebagai mtp.* (nama tanpa awalan model, misalnya mtp.fc.weight;
lapis -1; byte sumber, terkuantisasi -> QPACK dengan NAMA.scales / NAMA.biases). mlx_lm sendiri membuang mtp.* saat
konversi, jadi kebanyakan checkpoint MLX tidak membawanya; kartu mencatat mtp_num_hidden_layers dan jumlah tensor yang
benar-benar ada. Menara visi (vision_tower.*, model.visual.*) ikut sebagai visual.* (0.3; nama tanpa awalan, lapis
-1, byte sumber; terkuantisasi -> QPACK; tensor > 4 dimensi disimpan rata [d0, sisa] dengan bentuk asli di kartu);
--visi buang memakai perilaku lama. RoPE berskala (YaRN/linear) dicatat di kartu ("rope"); parameternya juga ada di
config.json tertanam. Jenis RoPE lain ditolak. Nama lain yang tidak dikenal membuat konversi gagal, supaya
tidak ada bobot yang hilang diam-diam.

--mtp-dari FOLDER_HF (0.3): mlx_lm membuang kepala MTP. Opsi ini mengambil mtp.* dari folder HF asli model itu
dan menggabungkannya: matriks (>= 2 dimensi, kolom kelipatan grup) dikuantisasi QPACK dengan bit/grup dasar checkpoint
MLX (identik byte dengan mx.quantize), tensor lain disalin. Bila norm model utama tersimpan (1 + w) (norm_plus_one 0),
norm MTP diberi + 1 dengan cara yang sama dengan sanitize mlx_lm (float32 lalu dibulatkan ke dtype sumber), supaya
satu konvensi berlaku untuk seluruh berkas. Kartu mencatat asal MTP dan hasil cek "base": norm akhir dan satu matriks
terkuantisasi checkpoint MLX dibandingkan dengan folder HF. Bila beda, model MLX kemungkinan sudah di-fine-tune dan
kepala MTP base bisa kurang cocok (kartu mencatatnya; uji penerimaan MTP tetap di engine).

Norm: mlx_lm menyimpan norm Qwen3.5 sebagai (1 + w) (sanitize menambah 1 saat membaca HF). --norma deteksi
(bawaan) memakai tata letak konv1d: [C, K, 1] berarti checkpoint MLX -> norm_plus_one = 0 (bobot dipakai apa
adanya), [C, 1, K] berarti folder HF -> norm_plus_one = 1. --norma mlx / hf memaksa salah satunya.

--selftest menanam seksi uji diri (spek 19), misalnya hasil alat/buat_selftest_mlx.py. --shard GB membagi payload
ke berkas shard (spek 18). --peta menulis tabel nama MLX -> nama KISI dan SHA-256 tiap tensor.
Butuh RAM sekitar ukuran keluaran (berkas dibangun di memori, bobot sumber dibaca lewat mmap).
"""
import hashlib
import json
import mmap
import os
import re
import struct
import sys

_SINI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_SINI, "..", "ref"))
sys.path.insert(0, _SINI)
import kisi_ref  # noqa: E402
from kisi_konversi import (BERKAS_IKUT, PETA_LAPIS, Gagal, bentuk_visi, inti_mtp, inti_visi, inv_freq,  # noqa: E402
                           kartu_rope, ke_qpack, pack_profil, profil_dari_config, profil_v2, rope_dari_config)
import kisi_konversi  # noqa: E402

VERSI = "mlx_ke_kisi.py 0.3.1"
VERSI_P2 = "mlx_ke_kisi.py 0.4.1 (profil 2, KISI 4.3.0)"
AWALAN = ("language_model.model.", "model.language_model.", "model.")
BERKAS_IKUT_MLX = tuple(BERKAS_IKUT) + ("special_tokens_map.json",)
# 4.3.5: pengaturan praproses gambar ikut bila menara visi ikut, agar engine memakai visi dari berkas ini saja
BERKAS_VISI = ("preprocessor_config.json", "video_preprocessor_config.json")
ST_DT = ("BF16", "F16", "F32")
DELTA = {"qkv", "z", "b", "a", "konv", "dt_bias", "A_log", "gn", "keluar"}
ATTN = {"q", "k", "v", "o", "qn", "kn"}
MOE = ("mlp.switch_mlp.gate_proj", "mlp.switch_mlp.up_proj", "mlp.switch_mlp.down_proj", "mlp.gate",
       "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
       "mlp.shared_expert_gate")
_HF_KE_KISI = {hf.rsplit(".weight", 1)[0] if hf.endswith(".weight") else hf: k for k, hf in PETA_LAPIS}
# Qwen4 (family 3 dengan ekstensi): modul tambahan per lapis dan di tingkat model. Nama MLX dipertahankan (lampiran
# A.3): L<i>.<nama MLX tanpa .weight>, dan hyper_connection_mixer.* tanpa awalan model.
QWEN4_LAPIS = ("attn_hyper_connection.", "mlp_hyper_connection.", "ple.", "self_attn.indexer.")
QWEN4_MODEL = ("hyper_connection_mixer.",)


QWEN4_SEED = 1234                    # 4.3.3: seed hash n-gram family 3 tetap (bawaan transformers), tidak ada di profil
QWEN4_HC = ("hc_norm", "input_mix_weight_down", "input_mix_weight_up")
QWEN4_PLE = ("conv1d", "key_proj", "value_proj", "norm_conv", "norm_key", "norm_query")
QWEN4_IX = ("index_qk_proj", "q_layernorm", "k_layernorm")


def qwen4(tc):
    """True untuk model Qwen4 (model_type qwen4_moe* atau hyper-connection di config)."""
    return str(tc.get("model_type", "")).startswith("qwen4") or bool(tc.get("hc_count"))


def _prima(n):
    if n < 2 or n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def baris_ngram(e, jenis):
    """{nama tabel: (baris, kolom)} untuk tabel n-gram family 3 (4.3.3 bagian 11.3): kepala j di lapis PLE ke-k punya
    indeks global g = k*G + j dan baris = bilangan prima ke-(g+1) yang >= ngram_vocab_base (sama dengan transformers).
    Baris pengisi make_ngram_vocab_size_divisible_by dan irisan split_ngram_parts tidak ikut."""
    if e["ngram_size"] == 0:
        return {}
    G = (e["ngram_size"] - 1) * e["heads_per_ngram"]
    if G == 0 or e["ple_dim"] % G:
        raise Gagal("ple_embed_dim %d tidak habis dibagi %d kepala n-gram" % (e["ple_dim"], G))
    bits = int.from_bytes(e["ple_layers"], "little")
    hasil, p, k = {}, e["ngram_vocab_base"] - 1, 0
    for l in range(len(jenis)):
        if not bits >> l & 1:
            continue
        for j in range(G):
            p += 1
            while not _prima(p):
                p += 1
            hasil["L%d.ple.ple_embedding.ngram_embedding.%d" % (l, j)] = (p, e["ple_dim"] // G)
        k += 1
    return hasil


def nama_wajib_qwen4(e, jenis):
    """Nama tensor family 3 yang wajib ada menurut 4.3.3 bagian 11 (tanpa .scales/.biases)."""
    wajib = []
    if e["hc_count"] > 0:
        wajib += ["hyper_connection_mixer.%s" % n for n in QWEN4_HC]
    bits = int.from_bytes(e["ple_layers"], "little")
    for l, j in enumerate(jenis):
        if e["hc_count"] > 0:
            wajib += ["L%d.%s_hyper_connection.%s" % (l, b, n) for b in ("attn", "mlp") for n in QWEN4_HC]
        if e["ngram_size"] > 0 and bits >> l & 1:
            wajib += ["L%d.ple.%s" % (l, n) for n in QWEN4_PLE]
            wajib += ["L%d.ple.ple_embedding.ngram_embedding.%d" % (l, h)
                      for h in range((e["ngram_size"] - 1) * e["heads_per_ngram"])]
        if e["ix_heads"] > 0 and j == 6:
            wajib += ["L%d.self_attn.indexer.%s" % (l, n) for n in QWEN4_IX]
    return wajib


def ekstensi_qwen4(tc, n_lapis):
    """Isian ekstensi profil family 3 (spek 11) dari config Qwen4. Nilai yang tidak punya tempat di profil (seed hash
    n-gram, split_ngram_parts, ...) tetap ada di config.json tertanam."""
    def u(k, *alt):
        for kk in (k,) + alt:
            if tc.get(kk) is not None:
                return int(tc[kk])
        raise Gagal("config Qwen4 tanpa %s" % k)
    bits = bytearray(32)
    for i in tc.get("ple_layer_ids") or []:
        li = int(i) - 1                       # ple_layer_ids dihitung dari 1 (sama dengan engine Bihaba)
        if not 0 <= li < n_lapis:
            raise Gagal("ple_layer_ids %s di luar 1..%d" % (i, n_lapis))
        bits[li // 8] |= 1 << (li % 8)
    # output_gate: aktivasi gerbang keluaran DeltaNet; tanpa output_gate_type, transformers memakai hidden_act
    og = str(tc.get("output_gate_type") or tc.get("hidden_act") or "silu")
    if og not in ("silu", "sigmoid"):
        raise Gagal("output_gate_type %s belum didukung (silu atau sigmoid)" % og)
    if u("ngram_size") > 0 and int(tc.get("seed", QWEN4_SEED)) != QWEN4_SEED:
        raise Gagal("seed hash n-gram %s: family 3 (4.3.3) hanya memuat seed %d" % (tc.get("seed"), QWEN4_SEED))
    if u("hc_count") == 1:
        raise Gagal("hc_count 1 tidak sah untuk Qwen4 (transformers meminta > 1)")
    return {"hc_count": u("hc_count"), "hc_lowrank": u("hc_lowrank"), "ple_dim": u("ple_embed_dim"),
            "ple_conv_k": u("ple_conv_kernel_size"), "ngram_size": u("ngram_size"),
            "heads_per_ngram": u("heads_per_ngram"), "ix_heads": u("indexer_n_heads"),
            "ix_kv_heads": u("indexer_kv_heads"), "ix_head_dim": u("indexer_head_dim"),
            "ix_budget": u("indexer_budget"), "ix_compress": u("indexer_compress_ratio"),
            "ngram_vocab_base": u("ngram_vocab_size_base"), "output_gate": 1 if og == "sigmoid" else 0,
            "ple_layers": bytes(bits)}


class Sumber:
    """Semua *.safetensors folder MLX lewat mmap: {nama: (dtype, bentuk, memoryview, berkas)}."""

    def __init__(self, folder):
        self.peta, self._mm = {}, []
        berkas = sorted(f for f in os.listdir(folder) if f.endswith(".safetensors"))
        if not berkas:
            raise Gagal("tidak ada *.safetensors di %s" % folder)
        for nm in berkas:
            f = open(os.path.join(folder, nm), "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            f.close()
            self._mm.append(mm)
            if len(mm) < 8:
                raise Gagal("%s terlalu kecil" % nm)
            n = struct.unpack_from("<Q", mm, 0)[0]
            if n > 100 << 20 or 8 + n > len(mm):
                raise Gagal("%s: header safetensors tidak sah" % nm)
            hdr = json.loads(mm[8:8 + n].decode("utf-8"))
            basis, mv = 8 + n, memoryview(mm)
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                if not (0 <= a <= b <= len(mm) - basis):
                    raise Gagal("%s: tensor %s di luar berkas" % (nm, k))
                if k in self.peta:
                    raise Gagal("tensor %s ganda antar-shard" % k)
                self.peta[k] = (v["dtype"], list(v["shape"]), mv[basis + a:basis + b], nm)

    def tutup(self):
        self.peta = {}
        for mm in self._mm:
            try:
                mm.close()
            except BufferError:
                pass


def nama_kisi(dasar):
    """Nama MLX tanpa .weight/.scales/.biases -> (nama KISI, lapis) atau None bila tidak dikenal."""
    v = inti_visi(dasar)
    if v is not None:
        return v + ".weight", -1
    m = inti_mtp(dasar)
    if m is not None:
        return m + ".weight", -1
    if dasar in ("language_model.lm_head", "lm_head"):
        return "kepala", -1
    inti = None
    for aw in AWALAN:
        if dasar.startswith(aw):
            inti = dasar[len(aw):]
            break
    if inti is None:
        inti = dasar
    if inti == "embed_tokens":
        return "emb", -1
    if inti == "norm":
        return "norm_akhir", -1
    if inti.startswith(QWEN4_MODEL):
        return inti, -1
    if inti.startswith("layers."):
        bag = inti.split(".", 2)
        if len(bag) == 3 and bag[1].isdigit():
            l, akhir = int(bag[1]), bag[2]
            if akhir in _HF_KE_KISI:
                return "L%d.%s" % (l, _HF_KE_KISI[akhir]), l
            if akhir in MOE or akhir.startswith(QWEN4_LAPIS):
                return "L%d.%s" % (l, akhir), l
    return None


def kuantisasi_cfg(cfg):
    q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    if not isinstance(q, dict):
        raise Gagal("config: quantization harus objek")
    mode = q.get("mode", "affine")
    if mode != "affine":
        raise Gagal('mode kuantisasi "%s" bukan affine; QPACK hanya untuk affine MLX' % mode)
    return q


def bit_grup(q, jalur):
    """bits/group_size untuk modul MLX `jalur` (tanpa .weight): override per jalur, lalu global."""
    o = q.get(jalur)
    if isinstance(o, dict):
        if o.get("mode", "affine") != "affine":
            raise Gagal("%s: mode kuantisasi bukan affine" % jalur)
        return int(o.get("bits", q.get("bits", 0))), int(o.get("group_size", q.get("group_size", 0)))
    return int(q.get("bits", 0)), int(q.get("group_size", 0))


def _plus_satu(dt, data):
    """w + 1 seperti sanitize mlx_lm: dijumlah float32, dibulatkan (ke genap terdekat) ke dtype sumber."""
    import numpy as np
    x = kisi_konversi._ke_f32(dt, data).astype(np.float32) + np.float32(1.0)
    return kisi_konversi._f32_ke(dt, x.astype(np.float32))


def norm_mtp(inti):
    """RMSNorm (1 + w) di kepala MTP Qwen3.5: pre_fc_norm_*, input/post_attention_layernorm, q/k_norm, mtp.norm.
    Norm bergerbang DeltaNet (linear_attn.norm) memakai w apa adanya, sama dengan model utama."""
    akhir = inti[:-len(".weight")].rsplit(".", 1)[-1] if inti.endswith(".weight") else ""
    return "norm" in akhir and ".linear_attn." not in inti


def mtp_dari_hf(folder_hf, p, q, tc, st_mlx, modul, kisi_ke_dasar):
    """-> (tensor baru, baris peta, blok kartu). Lihat --mtp-dari di atas."""
    with open(os.path.join(folder_hf, "config.json"), encoding="utf-8") as f:
        cfg_hf = json.load(f)
    tch = cfg_hf.get("text_config") if isinstance(cfg_hf.get("text_config"), dict) else cfg_hf
    for kunci in ("hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads", "head_dim"):
        if tch.get(kunci) != tc.get(kunci):
            raise Gagal("--mtp-dari: %s folder HF (%s) beda dengan checkpoint MLX (%s); bukan model yang sama"
                        % (kunci, tch.get(kunci), tc.get(kunci)))
    hf = kisi_konversi.baca_safetensors(folder_hf)
    bits, grup = int(q.get("bits", 0)), int(q.get("group_size", 0))
    if bits not in kisi_ref.QBITS or grup not in (32, 64, 128):
        raise Gagal("--mtp-dari: checkpoint MLX tanpa bits/group_size dasar yang sah")
    baru, peta, norm_plus = [], [], 0
    for k in sorted(hf):
        inti = inti_mtp(k)
        if inti is None:
            continue
        dt, bentuk, data = hf[k]
        if dt not in ST_DT:
            raise Gagal("--mtp-dari: %s dtype %s belum didukung" % (k, dt))
        if len(inti.encode("utf-8")) + len(".scales") > kisi_ref.NAME_LEN:
            raise Gagal("--mtp-dari: nama terlalu panjang: %s" % inti)
        if len(bentuk) >= 2 and bentuk[-1] % grup == 0 and bentuk[-1] * bits % 32 == 0:
            qb, sb, bb = ke_qpack(dt, bentuk, data, bits, grup)
            sbentuk = bentuk[:-1] + [bentuk[-1] // grup]
            baru.append((inti, "QPACK", list(bentuk), qb, -1, {"bits": bits, "group": grup,
                                                               "scales": inti + ".scales", "biases": inti + ".biases"}))
            baru.append((inti + ".scales", dt, sbentuk, sb, -1))
            baru.append((inti + ".biases", dt, sbentuk, bb, -1))
            peta.extend([("hf:" + k, inti), ("hf:" + k + " (skala)", inti + ".scales"),
                         ("hf:" + k + " (bias)", inti + ".biases")])
        else:
            if len(bentuk) == 1 and norm_mtp(inti) and p["norm_plus_one"] == 0:
                data = _plus_satu(dt, data)
                norm_plus += 1
            baru.append((inti, dt, list(bentuk), data, -1))
            peta.append(("hf:" + k, inti))
    if not baru:
        raise Gagal("--mtp-dari: folder HF tidak membawa tensor mtp.*")

    # cek base: norm akhir dan satu matriks terkuantisasi, dari folder HF dengan cara mlx_lm
    banding = []
    nm_norm = kisi_ke_dasar.get("norm_akhir")
    hf_norm = kisi_konversi.cari(hf, "norm.weight")
    if nm_norm and hf_norm is not None:
        dt, _, mv, _ = st_mlx[modul[nm_norm]["weight"]]
        harap = _plus_satu(hf_norm[0], hf_norm[2]) if p["norm_plus_one"] == 0 else hf_norm[2]
        banding.append(("norm_akhir", dt == hf_norm[0] and bytes(mv) == bytes(harap)))
    for nk in sorted(kisi_ke_dasar, key=lambda n: (len(n), n)):
        m = modul[kisi_ke_dasar[nk]]
        if not nk.startswith("L") or "scales" not in m or "." not in nk:
            continue
        lap, akhir = nk.split(".", 1)
        hf_nm = dict(PETA_LAPIS).get(akhir)
        sumber = kisi_konversi.cari(hf, "layers.%s.%s" % (lap[1:], hf_nm)) if hf_nm else None
        if sumber is None:
            continue
        b2, g2 = bit_grup(q, kisi_ke_dasar[nk])
        qb, sb, bb = ke_qpack(sumber[0], sumber[1], sumber[2], b2, g2)
        sama = (bytes(st_mlx[m["weight"]][2]) == qb and bytes(st_mlx[m["scales"]][2]) == sb and
                bytes(st_mlx[m["biases"]][2]) == bb)
        banding.append((nk, sama))
        break
    cocok = bool(banding) and all(x for _, x in banding)
    kartu = {"source": "hf (--mtp-dari %s)" % os.path.basename(os.path.normpath(folder_hf)),
             "hf_tensors": sum(1 for k in hf if inti_mtp(k) is not None),
             "quantization": {"bits": bits, "group_size": grup, "same_as": "mlx.core.quantize 0.32.5"},
             "norm_plus_one_applied": norm_plus,
             "base_check": {"compared": [n for n, _ in banding], "match": cocok}}
    if not cocok:
        kartu["base_check"]["note"] = ("bobot checkpoint MLX beda dengan folder HF: model kemungkinan sudah di-fine-tune "
                                       "(atau folder HF bukan base-nya); kepala MTP base bisa kurang cocok, ukur "
                                       "tingkat penerimaan draft di engine sebelum dipakai")
    return baru, peta, kartu


# ---------------------------------------------------------------------------------------------- Inkling 2 (KISI 4.4 draf)
VERSI_INK = "mlx_ke_kisi.py 0.5.1 (keluarga 4, KISI 4.4 draf 2)"
INK_MODEL = {"language_model.model.embed_tokens": "emb", "language_model.lm_head": "kepala",
             "language_model.model.norm": "norm_akhir", "language_model.model.embed_norm": "embed_norm",
             "language_model.model.final_input.query": "final_input.query",
             "language_model.model.message_queries": "message_queries"}
INK_DRAFTER = ("layers.", "markov_head.", "fuse_weight", "mask_embed", "norm.weight")
INK_MODE = {"affine": 1, "nvfp4": 2, "mxfp4": 3, "mxfp8": 4}


def _ink_nama(k):
    """Nama MLX Inkling 2 -> (nama KISI, lapis, akhiran pendamping atau None), None untuk drafter, atau Gagal.

    4.4 bagian 3.4: awalan language_model.model.layers.<i>. menjadi L<i>., satu .weight di akhir dibuang; pendamping
    .scales / .biases / .weight_scale_2 menempel pada nama itu; menara visi vision_tower.* -> visual.* (A.6)."""
    for akh in (".scales", ".biases", ".weight_scale_2"):
        if k.endswith(akh):
            r = _ink_nama(k[:-len(akh)] + ".weight")
            return None if r is None else (r[0], r[1], akh[1:])
    if k.startswith("vision_tower."):
        return "visual." + k[len("vision_tower."):], -1, None
    if k.startswith(INK_DRAFTER):
        return None
    dasar = k[:-len(".weight")] if k.endswith(".weight") else k
    if dasar in INK_MODEL:
        return INK_MODEL[dasar], -1, None
    m = re.match(r"language_model\.model\.layers\.(\d+)\.(.+)$", dasar)
    if m:
        return "L%s.%s" % (m.group(1), m.group(2)), int(m.group(1)), None
    raise Gagal("Inkling 2: nama tensor tidak dikenal %s" % k)


def _ink_cfg_q(q, jalur):
    o = q.get(jalur)
    o = o if isinstance(o, dict) else q
    mode = o.get("mode", q.get("mode", "affine"))
    if mode not in INK_MODE:
        raise Gagal("%s: mode kuantisasi %s tidak dikenal" % (jalur, mode))
    return INK_MODE[mode], int(o.get("bits", q.get("bits", 0))), int(o.get("group_size", q.get("group_size", 0)))


def _gen_cfg(folder):
    jalur = os.path.join(folder, "generation_config.json")
    if not os.path.isfile(jalur):
        return {}
    with open(jalur, encoding="utf-8") as f:
        return json.load(f)


def konversi_inkling(folder, keluar, cfg, selftest=None, kartu=None, shard_gb=None, peta=None):
    """Inkling 2 (model_type inkling2_loop) -> KISI minor 4, profil keluarga 4 versi 2 (4.4 draf 2)."""
    tc = cfg.get("text_config") or {}
    lc = tc.get("loop_config") or {}
    vc = cfg.get("vision_config")
    # W06: sumber yang tidak bisa ditulis
    for k, bad in (("q_bias", True), ("o_bias", True), ("is_varloop", True)):
        if (lc if k == "is_varloop" else tc).get(k) is bad:
            raise Gagal("Inkling 2: %s true tidak didukung keluarga 4 (W06)" % k)
    if int(tc.get("n_shared_experts") or 0):
        raise Gagal("Inkling 2: n_shared_experts > 0 tidak didukung keluarga 4 (W06)")
    for a, b in (("swa_head_dim", "head_dim"), ("swa_num_attention_heads", "num_attention_heads"),
                 ("swa_num_key_value_heads", "num_key_value_heads")):
        if a in tc and tc[a] != tc[b]:
            raise Gagal("Inkling 2: %s (%s) berbeda dari %s (%s) (W06)" % (a, tc[a], b, tc[b]))
    q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    L, D, V = int(tc["num_hidden_layers"]), int(tc["hidden_size"]), int(tc["vocab_size"])
    E, K_, FF = int(tc["n_routed_experts"]), int(tc["num_experts_per_tok"]), int(tc["intermediate_size"])
    lokal = [int(i) for i in tc.get("local_layer_ids") or []]
    win = int(tc.get("sliding_window_size") or 0)
    src = Sumber(folder)
    st = src.peta
    grup, drafter = {}, []
    for k in st:
        r = _ink_nama(k)
        if r is None:
            drafter.append(k)
            continue
        nk, lapis, pend = r
        g = grup.setdefault(nk, {"lapis": lapis})
        g[pend or "weight"] = k
    tensors, baris_peta, n_q, mode_pakai = [], [], 0, {}
    for nk in sorted(grup, key=lambda x: (grup[x]["lapis"], x)):
        g = grup[nk]
        lapis = g["lapis"]
        kw = g.get("weight")
        if kw is None:
            raise Gagal("%s: pendamping tanpa bobot" % nk)
        dt, bentuk, mv, _ = st[kw]
        if "scales" in g:
            jalur = kw[:-len(".weight")] if kw.endswith(".weight") else kw
            mode, bits, grp = _ink_cfg_q(q, jalur)
            sdt, sb, smv, _ = st[g["scales"]]
            if dt != "U32":
                raise Gagal("%s: bobot terkuantisasi harus U32" % kw)
            kolom = bentuk[-1] * 32 // bits
            logis = bentuk[:-1] + [kolom]
            if sb != bentuk[:-1] + [kolom // grp]:
                raise Gagal("%s: bentuk skala %s, harap %s" % (kw, sb, bentuk[:-1] + [kolom // grp]))
            qd = {"mode": mode, "bits": bits, "group": grp, "scales": nk + ".scales", "biases": None}
            if mode == 1:
                if "biases" not in g or sdt not in ST_DT or st[g["biases"]][0] != sdt or "weight_scale_2" in g:
                    raise Gagal("%s: affine butuh .scales dan .biases dtype sama" % kw)
                qd["biases"] = nk + ".biases"
            else:
                if sdt != "U8" or "biases" in g or (mode != 2 and "weight_scale_2" in g):
                    raise Gagal("%s: mode %s butuh skala U8 tanpa .biases" % (kw, mode))
                if "weight_scale_2" in g:
                    qd["biases"] = nk + ".weight_scale_2"
            tensors.append((nk, "QPACK", logis, mv, lapis, qd))
            tensors.append((nk + ".scales", sdt, sb, smv, lapis))
            baris_peta += [(kw, nk), (g["scales"], nk + ".scales")]
            if qd["biases"]:
                src_b = g["biases"] if mode == 1 else g["weight_scale_2"]
                bdt, bb, bmv, _ = st[src_b]
                if mode == 2 and (bdt != "F32" or bb != (bentuk[:-2] or [1])):
                    raise Gagal("%s: weight_scale_2 harus F32 %s" % (kw, bentuk[:-2] or [1]))
                tensors.append((qd["biases"], bdt, bb, bmv, lapis))
                baris_peta.append((src_b, qd["biases"]))
            n_q += 1
            nm_mode = "%s %d-bit g%d" % ({v: k for k, v in INK_MODE.items()}[mode], bits, grp)
            mode_pakai[nm_mode] = mode_pakai.get(nm_mode, 0) + 1
        else:
            if dt not in ST_DT:
                raise Gagal("%s: dtype %s belum didukung" % (kw, dt))
            if "biases" in g or "weight_scale_2" in g:
                raise Gagal("%s: pendamping tanpa skala" % kw)
            tensors.append((nk, dt, bentuk, mv, lapis))
            baris_peta.append((kw, nk))
    visi_nama = [t[0] for t in tensors if t[0].startswith("visual.")]
    berkas = []
    for nm in BERKAS_IKUT_MLX + (BERKAS_VISI + ("processor_config.json",) if visi_nama else ()):
        jalur = os.path.join(folder, nm)
        if os.path.isfile(jalur):
            with open(jalur, "rb") as f:
                berkas.append((nm, f.read()))
    ada = {b[0] for b in berkas}
    if visi_nama and not ("config.json" in ada and ada & {"preprocessor_config.json", "processor_config.json"}):
        raise Gagal("Inkling 2 dengan visual.*: config.json dan preprocessor_config.json atau processor_config.json "
                    "wajib ikut (W06); berkas .json di folder: %s"
                    % ", ".join(sorted(x for x in os.listdir(folder) if x.endswith(".json"))))
    eos = cfg.get("eos_token_id", tc.get("eos_token_id"))
    eos = eos if isinstance(eos, list) else ([] if eos is None else [eos])
    gen = _gen_cfg(folder)
    ge = gen.get("eos_token_id")
    for x in (ge if isinstance(ge, list) else [] if ge is None else [ge]):
        if x not in eos:
            eos.append(x)
    eos = [int(x) for x in eos][:8]
    smp = {}
    if gen.get("do_sample", True) is not False:
        for k in ("temperature", "top_p", "min_p", "repetition_penalty", "presence_penalty"):
            if gen.get(k) is not None:
                smp[k] = float(gen[k])
        if gen.get("top_k") is not None:
            smp["top_k"] = int(gen["top_k"])
    flags = (1 if tc.get("use_gate_bias") else 0) | (2 if tc.get("use_value_norm_no_gamma") else 0)
    prof = kisi_ref.profile_family4(
        n_layers=L, dim=D, ffn=FF, vocab=V, heads=int(tc["num_attention_heads"]),
        kv_heads=int(tc["num_key_value_heads"]), head_dim=int(tc["head_dim"]), conv_k=int(tc.get("sconv_kernel_size", 0)),
        has_tokenizer=0, max_context=int(tc.get("model_max_length", 0)), bos_id=kisi_ref.NONE32,
        eos_id=eos[0] if eos else kisi_ref.NONE32, eps=float(tc.get("rms_norm_eps", 1e-6)),
        num_experts=E, top_k=K_, shared_experts=0, window=win, local_layers=lokal,
        loop_start=int(lc.get("core_start", 0)), loop_end=int(lc.get("core_end", 0)),
        loop_passes=int(lc.get("num_passes", 1)), loop_gate_rank=int(lc.get("gate_rank", 0)),
        d_rel=int(tc["d_rel"]), rel_extent=int(tc["rel_extent"]),
        attn_res_block=int(tc["n_layers_per_attn_res_block"]), attn_res_norm=1 if tc.get("attn_res_normalize_values") else 0,
        vocab_unpadded=int(tc.get("unpadded_vocab_size", V)), log_n_floor=int(tc.get("log_scaling_n_floor", 0)),
        flags=flags, final_softcap=float(tc["final_logit_softcapping"]), gate_softcap=float(tc["mlp_gate_softcap"]),
        up_softcap=float(tc["mlp_up_softcap"]), route_scale=float(tc["route_scale"]),
        log_alpha=float(tc["log_scaling_alpha"]), qk_clip=float(tc["qk_l2_clip_threshold"]),
        rel_clip=float(tc["rel_l2_clip_threshold"]))
    prof = kisi_ref.profile_v2(prof, eos_ids=eos, **smp)
    lapis = [{"kind": 7, "heads": int(tc["num_attention_heads"]), "num_experts": E, "expert_dim": FF, "top_k": K_,
              "window": win if i in lokal else 0} for i in range(L)]
    mc = cfg.get("mtp_config") or {}
    kartu_obj = {"license": "lihat model asal",
                 "source": {"format": "mlx", "config_model_type": cfg.get("model_type"),
                            "quantized_tensors": dict(sorted(mode_pakai.items()))},
                 "converter": VERSI_INK,
                 "copy": "bobot, skala, bias dan weight_scale_2 disalin byte demi byte dari safetensors MLX",
                 "profile_v2": {"mtp_layers": int(mc.get("num_hidden_layers") or 0),
                                "mtp_dropped": ("drafter blok Inkling (%d tensor: layers.*, markov_head.*, mask_embed, "
                                                "fuse_weight, norm.weight) tidak ditulis: tidak ada implementasi rujukan "
                                                "(drafter inkling_mtp mlx-vlm 0.8.5 tidak memuatnya), KISI 4.4 bagian 3.4"
                                                % len(drafter)) if drafter else None},
                 "family4": "keluarga 4 (inkling2_loop), KISI 4.4 draf 2: perhitungan = model inkling2 mlx-vlm 0.8.5"}
    if visi_nama:
        kartu_obj["visi"] = {"tensors": len(visi_nama), "names": "visual.* (vision_tower.* tanpa awalan, lapis -1)",
                             "config": "vision_config di config.json tertanam (4.4 bagian 3.4)"}
    if kartu:
        with open(kartu, encoding="utf-8") as f:
            kartu_obj.update(json.load(f))
    st_obj = None
    if selftest:
        with open(selftest, encoding="utf-8") as f:
            st_obj = json.load(f)
    n = kisi_ref.write_kisi(keluar, dim=D, heads=int(tc["num_attention_heads"]), vocab=V, tensors=tensors, layers=lapis,
                            tokenizer=None, provenance=kartu_obj, minor=4, profile=prof, digests=True,
                            files=berkas or None, selftest=st_obj, num_experts=E, expert_dim=FF, top_k=K_,
                            shard_bytes=int(shard_gb * (1 << 30)) if shard_gb else None, page_align=16384)
    if peta:
        sha = {t[0]: hashlib.sha256(t[3]).hexdigest() for t in tensors}
        with open(peta, "w", encoding="utf-8") as f:
            f.write("mlx\tkisi\tsha256\n")
            for a, b in baris_peta:
                f.write("%s\t%s\t%s\n" % (a, b, sha[b]))
            for a in sorted(drafter):
                f.write("%s\t(dibuang: drafter)\t-\n" % a)
    del tensors
    src.tutup()
    return n, len(baris_peta), len(drafter)


def konversi(folder, keluar, selftest=None, kartu=None, norma="deteksi", shard_gb=None, peta=None, visi="bawa",
             mtp_dari=None, profil_versi=1):
    with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("model_type") == "inkling2_loop":
        if visi != "bawa" or mtp_dari or norma != "deteksi":
            raise Gagal("Inkling 2: --visi, --mtp-dari dan --norma tidak berlaku (keluarga 4)")
        return konversi_inkling(folder, keluar, cfg, selftest=selftest, kartu=kartu, shard_gb=shard_gb, peta=peta)
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    tc = dict(tc)
    ne = int(tc.get("num_experts") or 0)
    if ne and not tc.get("intermediate_size"):
        tc["intermediate_size"] = tc.get("moe_intermediate_size") or 0
    cfg2 = dict(cfg)
    if "text_config" in cfg2:
        cfg2["text_config"] = tc
    else:
        cfg2 = tc
    p, jenis = profil_dari_config(cfg2)
    q4 = qwen4(tc)
    if q4 and not ne:
        raise Gagal("Qwen4 tanpa num_experts belum didukung")
    rope = rope_dari_config(cfg2)
    padat = p["family"] == 2
    q = kuantisasi_cfg(cfg)
    src = Sumber(folder)
    st = src.peta
    D, V = p["dim"], p["vocab"]

    # kelompokkan per modul
    modul, dibuang, visi_utuh, visi_ada = {}, [], {}, 0
    for k, (dt, bentuk, mv, nm) in st.items():
        if inti_visi(k) is not None:
            visi_ada += 1
            if visi == "buang":
                dibuang.append(k)
                continue
        for akh in (".weight", ".scales", ".biases"):
            if k.endswith(akh):
                dasar, jenis_t = k[:-len(akh)], akh[1:]
                break
        else:
            if inti_mtp(k) is not None:
                raise Gagal("tensor MTP tanpa akhiran .weight/.scales/.biases: %s" % k)
            if inti_visi(k) is not None:              # visi: .bias dan sejenisnya, nama dipakai utuh
                visi_utuh[k] = inti_visi(k)
                continue
            dasar, jenis_t = k, "weight"          # dt_bias, A_log
        modul.setdefault(dasar, {})[jenis_t] = k
    tak_dikenal = sorted(d for d in modul if nama_kisi(d) is None)
    if tak_dikenal:
        raise Gagal("nama tensor MLX tidak dikenal (%d): %s" % (len(tak_dikenal), ", ".join(tak_dikenal[:8])))

    tensors, baris_peta, tak_terpakai = [], [], []
    kisi_ke_dasar = {}
    for dasar in sorted(modul):
        nk, lapis = nama_kisi(dasar)
        if nk in kisi_ke_dasar:
            raise Gagal("dua tensor MLX menjadi %s: %s, %s" % (nk, kisi_ke_dasar[nk], dasar))
        kisi_ke_dasar[nk] = dasar
    if p["tie"] and "kepala" in kisi_ke_dasar:
        tak_terpakai.append(kisi_ke_dasar.pop("kepala"))     # sama dengan mlx_lm: lm_head diabaikan bila tie
    kisi_ke_dasar_awal = dict(kisi_ke_dasar)

    # jenis lapis dari tensor yang benar-benar ada, harus sama dengan config
    for l, j in enumerate(jenis):
        ada_delta = ("L%d.qkv" % l) in kisi_ke_dasar
        ada_attn = ("L%d.q" % l) in kisi_ke_dasar
        if padat:
            if not ada_attn or ada_delta:
                raise Gagal("lapis %d: Qwen3 padat butuh tensor atensi saja" % l)
        elif ada_delta == ada_attn or (j == 5) != ada_delta:
            raise Gagal("lapis %d: jenis di config (%s) tidak cocok dengan tensor di checkpoint"
                        % (l, "DeltaNet" if j == 5 else "atensi"))

    # norma
    konv = [st[modul[kisi_ke_dasar[n]]["weight"]][1] for n in kisi_ke_dasar if n.endswith(".konv")]
    if padat:
        p["norm_plus_one"], asal_norma = 0, "Qwen3: RMSNorm biasa"
    elif norma == "deteksi":
        if not konv:
            raise Gagal("tidak ada konv1d untuk mendeteksi tata letak; pakai --norma mlx atau hf")
        mlx = all(len(b) == 3 and b[2] == 1 and b[1] != 1 for b in konv)
        hf = all(len(b) == 3 and b[1] == 1 for b in konv)
        if mlx == hf:
            raise Gagal("tata letak konv1d campur/tak jelas %s; pakai --norma mlx atau hf" % konv[:2])
        p["norm_plus_one"] = 0 if mlx else 1
        asal_norma = ("deteksi: konv1d [C,K,1] (sanitize mlx_lm sudah dijalankan) -> norm (1+w) tersimpan, "
                      "norm_plus_one 0") if mlx else "deteksi: konv1d [C,1,K] (gaya HF) -> norm_plus_one 1"
    else:
        p["norm_plus_one"] = 0 if norma == "mlx" else 1
        asal_norma = "dipaksa --norma %s" % norma

    def tambah(nk, lapis, harap=None):
        dasar = kisi_ke_dasar.pop(nk, None)
        if dasar is None:
            raise Gagal("tensor %s tidak ada di checkpoint" % nk)
        m = modul[dasar]
        kw = m.get("weight")
        if kw is None:
            raise Gagal("%s: tidak ada .weight" % dasar)
        dt, bentuk, mv, _ = st[kw]
        if "scales" in m:
            if dt != "U32" or "biases" not in m:
                raise Gagal("%s: bobot terkuantisasi harus U32 dengan .scales dan .biases (affine)" % dasar)
            bits, grup = bit_grup(q, dasar)          # kunci override mlx_lm = jalur modul = nama tanpa .weight
            sdt, sb, smv, _ = st[m["scales"]]
            bdt, bb, bmv, _ = st[m["biases"]]
            kolom = bentuk[-1] * 32 // bits if bits else 0
            logis = bentuk[:-1] + [kolom]
            if (bits not in kisi_ref.QBITS or grup not in (32, 64, 128) or bentuk[-1] * 32 % bits or
                    kolom % grup or sb != bentuk[:-1] + [kolom // grup] or bb != sb or sdt != bdt or
                    sdt not in ST_DT):
                raise Gagal("%s: kuantisasi tidak cocok dengan config (bits %s, grup %s, bentuk %s, skala %s %s)"
                            % (dasar, bits, grup, bentuk, sdt, sb))
            if harap is not None and logis != harap:
                raise Gagal("%s: bentuk %s, harap %s" % (dasar, logis, harap))
            tensors.append((nk, "QPACK", logis, mv, lapis, {"bits": bits, "group": grup, "scales": nk + ".scales",
                                                              "biases": nk + ".biases"}))
            tensors.append((nk + ".scales", sdt, sb, smv, lapis))
            tensors.append((nk + ".biases", bdt, bb, bmv, lapis))
            baris_peta.extend([(kw, nk), (m["scales"], nk + ".scales"), (m["biases"], nk + ".biases")])
        else:
            if dt not in ST_DT:
                raise Gagal("%s: dtype %s belum didukung" % (kw, dt))
            if nk.endswith(".konv") and len(bentuk) == 3:
                if bentuk[2] == 1:
                    bentuk = [bentuk[0], bentuk[1]]         # MLX [C, K, 1]
                elif bentuk[1] == 1:
                    bentuk = [bentuk[0], bentuk[2]]         # HF [C, 1, K]: byte sama
            if harap is not None and bentuk != harap:
                raise Gagal("%s: bentuk %s, harap %s" % (kw, bentuk, harap))
            tensors.append((nk, dt, bentuk, mv, lapis))
            baris_peta.append((kw, nk))

    tambah("emb", -1, [V, D])
    hc = q4 and int(tc.get("hc_count") or 0) > 0   # 4.3.3: hc_count > 0 -> tanpa n1, n2, norm_akhir
    if q4:
        e4 = ekstensi_qwen4(tc, len(jenis))
        wajib = nama_wajib_qwen4(e4, jenis)
        kurang = [n for n in wajib if n not in kisi_ke_dasar]
        if kurang:
            jenis_k = "tabel n-gram PLE" if any("ngram_embedding" in n for n in kurang) else "tensor Qwen4 wajib"
            raise Gagal("%s tidak ada (%d): %s" % (jenis_k, len(kurang), ", ".join(kurang[:8])))
        for nk, (baris, kolom) in baris_ngram(e4, jenis).items():
            dasar = kisi_ke_dasar[nk]
            bentuk = st[modul[dasar]["weight"]][1]
            bits_t = bit_grup(q, dasar)[0] if "scales" in modul[dasar] else 0
            kol = bentuk[-1] * 32 // bits_t if bits_t else bentuk[-1]
            if len(bentuk) != 2 or bentuk[0] != baris or kol != kolom:
                raise Gagal("tabel n-gram %s: bentuk %s, harap [%d, %d] (baris prima dari ngram_vocab_size_base)"
                            % (nk, [bentuk[0], kol], baris, kolom))
        wajib = set(wajib)
        asing = sorted(n for n in kisi_ke_dasar if not n.endswith((".scales", ".biases")) and n not in wajib and
                       (n.startswith(QWEN4_MODEL) or re.match(r"L\d+\.(%s)" % "|".join(map(re.escape, QWEN4_LAPIS)), n)))
        if asing:
            raise Gagal("tensor Qwen4 di luar profil (%d): %s" % (len(asing), ", ".join(asing[:8])))
        lebih = sorted(n for n in kisi_ke_dasar if hc and (n == "norm_akhir" or re.match(r"L\d+\.n[12]$", n)))
        if lebih:
            raise Gagal("hc_count > 0 tetapi checkpoint punya %s" % ", ".join(lebih[:8]))
    if not hc:                                       # hyper_connection_mixer menggantikan norm akhir
        tambah("norm_akhir", -1, [D])
    if not p["tie"]:
        tambah("kepala", -1, [V, D])
    tensors.append(("rope.inv_freq", "F32", [p["rot_dim"] // 2], inv_freq(p["rope_theta"], p["rot_dim"]), -1))
    for l, j in enumerate(jenis):
        for kn, _hf in PETA_LAPIS:
            if (j == 5 and kn in ATTN) or (j == 6 and kn in DELTA):
                continue
            if ne and kn in ("ffn_gate", "ffn_up", "ffn_down"):
                continue
            if hc and kn in ("n1", "n2"):            # hc_norm di hyper-connection menggantikan n1/n2
                continue
            tambah("L%d.%s" % (l, kn), l)
        if ne:
            for akh in MOE:
                if "shared" in akh and ("L%d.%s" % (l, akh)) not in kisi_ke_dasar:
                    continue
                tambah("L%d.%s" % (l, akh), l)
        if q4:
            for nk in sorted(n for n in kisi_ke_dasar if n.startswith("L%d." % l) and
                             n[len("L%d." % l):].startswith(QWEN4_LAPIS)):
                tambah(nk, l)
    if q4:
        for nk in sorted(n for n in kisi_ke_dasar if n.startswith(QWEN4_MODEL)):
            tambah(nk, -1)
    mtp = sorted(n for n in kisi_ke_dasar if n.startswith("mtp."))
    for nk in mtp:
        tambah(nk, -1)
    mtp_kartu = None
    if mtp_dari:
        if mtp:
            raise Gagal("--mtp-dari: checkpoint MLX sudah membawa tensor mtp.*; pilih salah satu sumber")
        baru, peta_mtp, mtp_kartu = mtp_dari_hf(mtp_dari, p, q, tc, st, modul, dict(kisi_ke_dasar_awal))
        tensors.extend(baru)
        baris_peta.extend(peta_mtp)
        mtp = sorted(t[0] for t in baru if not t[0].endswith((".scales", ".biases")))
    visi_nama = sorted(n for n in kisi_ke_dasar if n.startswith("visual."))
    for k, nk in visi_utuh.items():
        visi_nama.append(nk)
        kisi_ke_dasar[nk] = k
        modul[k] = {"weight": k}
    visi_rata = {}
    for nk in sorted(visi_nama):
        if len(nk.encode("utf-8")) + len(".scales") > kisi_ref.NAME_LEN:
            raise Gagal("nama tensor visi terlalu panjang (> %d byte): %s" % (kisi_ref.NAME_LEN, nk))
        kw = modul[kisi_ke_dasar[nk]]["weight"]
        dt, bentuk, mv, berkas_st = st[kw]
        if len(bentuk) > 4:
            if "scales" in modul[kisi_ke_dasar[nk]]:
                raise Gagal("%s: tensor visi terkuantisasi > 4 dimensi belum didukung" % kw)
            visi_rata[nk] = list(bentuk)
            st[kw] = (dt, bentuk_visi(bentuk), mv, berkas_st)
        tambah(nk, -1)
    if kisi_ke_dasar:
        raise Gagal("tensor tidak terpakai: %s" % ", ".join(sorted(kisi_ke_dasar.values())[:8]))

    lapis = [{"kind": j, "heads": p["nv"] if j == 5 else p["heads"]} for j in jenis]
    profil = pack_profil(p)
    hdr_moe = {}
    if ne:
        top = int(tc.get("num_experts_per_tok") or 0)
        mf = int(tc.get("moe_intermediate_size") or 0)
        sf = int(tc.get("shared_expert_intermediate_size") or 0)
        if not (1 <= top <= ne and mf >= 1):
            raise Gagal("config MoE tidak lengkap (num_experts_per_tok, moe_intermediate_size)")
        for x in lapis:
            x.update(num_experts=ne, expert_dim=mf, top_k=top)
        p3 = dict(p)
        p3["family"] = 3
        e = dict.fromkeys(kisi_ref.PROFILE3_KEYS, 0)
        e.update(num_experts=ne, top_k=top, moe_ffn=mf, shared_ffn=sf, norm_topk=1 if tc.get("norm_topk_prob", True)
                 else 0, ple_layers=bytes(32))
        if q4:
            e.update(e4)
        if profil_versi == 2 and kisi_konversi.mrope_profil(rope, p):  # profil 2: blok dan ekstensi sama (R05)
            e["mrope0"], e["mrope1"], e["mrope2"] = kisi_konversi.mrope_profil(rope, p)
        b1 = kisi_ref._PROFILE.pack(*[p3[k] for k in kisi_ref.PROFILE_KEYS])
        b3 = kisi_ref._PROFILE3.pack(*[e[k] for k in kisi_ref.PROFILE3_KEYS])
        profil = b1 + bytes(128 - len(b1)) + b3
        profil += bytes(kisi_ref.PROFILE3_BYTES - len(profil))
        hdr_moe = {"num_experts": ne, "expert_dim": mf, "top_k": top}

    kartu_obj = {"license": "lihat model asal",
                 "source": {"format": "mlx", "config_model_type": tc.get("model_type"),
                            "quantization": {k: v for k, v in q.items() if not isinstance(v, dict)},
                            "quantization_overrides": sum(1 for v in q.values() if isinstance(v, dict)),
                            "dropped_tensors": len(dibuang)},
                 "converter": VERSI, "copy": "bobot, skala dan bias disalin byte demi byte dari safetensors MLX",
                 "norm": asal_norma}
    if rope["type"] != "default":
        kartu_obj["rope"] = kartu_rope(rope, "config.json")
        kartu_obj["rope"]["mlx_lm"] = ("mlx_lm 0.32.2 YarnRoPE mengabaikan attention_factor dan truncate dari config"
                                       if rope["type"] == "yarn" else "sama dengan mlx_lm")
    if visi_ada:
        kartu_obj["visi"] = {"tensors_in_source": visi_ada, "tensors": len(visi_nama), "carried": bool(visi_nama),
                             "names": "visual.* (nama sumber tanpa awalan model, lapis -1, byte sumber; "
                                      "terkuantisasi -> QPACK)",
                             "source_layout": "mlx",
                             "note": "tensor visi dan preprocessor_config.json ikut; engine yang mendukung visi KISI "
                                     "memakainya dari berkas ini" if visi_nama else "dibuang (--visi buang)"}
        if visi_rata:
            kartu_obj["visi"]["reshaped"] = visi_rata
    n_mtp = int(tc.get("mtp_num_hidden_layers") or 0)
    if n_mtp or mtp:
        kartu_obj["mtp"] = {"layers": n_mtp, "dedicated_embeddings": bool(tc.get("mtp_use_dedicated_embeddings")),
                            "tensors": len(mtp), "names": "mtp.* (nama tanpa awalan model, lapis -1)",
                            "norm": ("disalin apa adanya; mlx_lm tidak memproses mtp.* (sanitize membuangnya), jadi "
                                     "norm MTP bisa masih gaya HF walau norm_plus_one model utama 0: periksa asalnya")
                            if p["norm_plus_one"] == 0 else "disalin apa adanya; konvensi sama dengan model utama"}
        if n_mtp and not mtp:
            kartu_obj["mtp"]["note"] = "config menyebut lapis MTP, tetapi checkpoint tidak membawa tensor mtp.*"
        if mtp_kartu:
            kartu_obj["mtp"]["norm"] = ("norm MTP dari HF diberi + 1 seperti sanitize mlx_lm; konvensi sama dengan model "
                                        "utama" if p["norm_plus_one"] == 0 else "disalin apa adanya")
            kartu_obj["mtp"].update(mtp_kartu)
    if kartu:
        with open(kartu, encoding="utf-8") as f:
            ext = json.load(f)
        if not isinstance(ext, dict):
            raise Gagal("kartu harus objek JSON")
        kartu_obj.update(ext)
    berkas = []
    for nm in BERKAS_IKUT_MLX + (BERKAS_VISI if visi_nama else ()):
        jalur = os.path.join(folder, nm)
        if os.path.isfile(jalur):
            with open(jalur, "rb") as f:
                berkas.append((nm, f.read()))
    st_obj = None
    if selftest:
        with open(selftest, encoding="utf-8") as f:
            st_obj = json.load(f)
    p_tok = dict(p)
    p_tok["has_tokenizer"] = 0
    if profil_versi == 2:
        profil, kartu_obj["profile_v2"] = profil_v2(profil, p, cfg, folder, rope, kisi_konversi.mtp_lapis(mtp),
                                                    tc.get("mtp_use_dedicated_embeddings"), n_mtp, bool(visi_nama))
        kartu_obj["converter"] = VERSI_P2
        if "rope" in kartu_obj:
            kartu_obj["rope"]["note"] = ("penskalaan RoPE ada di profil versi 2 (KISI 4.3.0); rope.inv_freq = "
                                         "frekuensi dasar")
    n = kisi_ref.write_kisi(keluar, dim=D, heads=p["heads"], vocab=V, tensors=tensors, layers=lapis, tokenizer=None,
                            provenance=kartu_obj, minor=3 if profil_versi == 2 else 2, profile=profil, digests=True, files=berkas or None,
                            selftest=st_obj, shard_bytes=int(shard_gb * (1 << 30)) if shard_gb else None,
                            page_align=16384, **hdr_moe)
    if peta:
        sha = {t[0]: hashlib.sha256(t[3]).hexdigest() for t in tensors}
        with open(peta, "w", encoding="utf-8") as f:
            f.write("mlx\tkisi\tsha256\n")
            for a, b in baris_peta:
                f.write("%s\t%s\t%s\n" % (a, b, sha[b]))
            f.write("(dihitung)\trope.inv_freq\t%s\n" % sha["rope.inv_freq"])
            for a in sorted(dibuang + tak_terpakai):
                f.write("%s\t(dibuang)\t-\n" % a)
    del tensors
    src.tutup()
    return n, len(baris_peta), len(dibuang) + len(tak_terpakai)


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    opsi = lambda n: argv[argv.index(n) + 1] if n in argv else None
    norma = opsi("--norma") or "deteksi"
    if norma not in ("deteksi", "mlx", "hf"):
        print("GAGAL: --norma harus deteksi, mlx atau hf", file=sys.stderr)
        return 2
    shard = float(opsi("--shard")) if opsi("--shard") else None
    visi = opsi("--visi") or "bawa"
    mtp_dari = opsi("--mtp-dari")
    profil_versi = opsi("--profil") or "1"
    if profil_versi not in ("1", "2"):
        print("GAGAL: --profil harus 1 atau 2", file=sys.stderr)
        return 2
    if visi not in ("bawa", "buang"):
        print("GAGAL: --visi harus bawa atau buang", file=sys.stderr)
        return 2
    try:
        n, salin, buang = konversi(argv[1], argv[2], selftest=opsi("--selftest"), kartu=opsi("--kartu"),
                                   norma=norma, shard_gb=shard, peta=opsi("--peta"), visi=visi,
                                   mtp_dari=mtp_dari, profil_versi=int(profil_versi))
    except (Gagal, OSError, ValueError, KeyError) as e:
        print("GAGAL: %s" % e, file=sys.stderr)
        return 1
    print("OK %s (%d byte): %d tensor disalin, %d dibuang" % (argv[2], n, salin, buang))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
