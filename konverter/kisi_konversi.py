#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Konverter purwarupa 0.5: folder Hugging Face (config.json + *.safetensors) -> KISI0004.

Profil yang didukung: Qwen3.5 (model_type qwen3_5*, keluarga 1) dan Qwen3 padat (model_type qwen3, keluarga 2).
Bobot disalin byte demi byte (F32/F16/BF16 tidak diubah), atau dikuantisasi:

    python3 -I kisi_konversi.py FOLDER_HF keluar.kisi4                 # minor 1, presisi asli
    python3 -I kisi_konversi.py FOLDER_HF keluar.kisi4 --minor2        # minor 2: sidik SHA-256, berkas ikut
    python3 -I kisi_konversi.py FOLDER_HF keluar.kisi4 --qpack [BIT] [--grup G]
                                    # minor 2, QPACK (bawaan kuantisasi): BIT 2,3,4,5,6,8 (bawaan 4), G 32/64/128
                                    # (bawaan 64). Byte-identik dengan mx.quantize MLX (mode affine).
    python3 -I kisi_konversi.py FOLDER_HF keluar.kisi4 --q8            # minor 1, Q8_0 (byte-identik GGML)
    tambahan: [--kartu kartu.json] [--visi bawa|buang] [--profil 1|2]

--profil 2 (0.5, KISI 4.3.0): tulis profil versi 2 dalam berkas minor 3 (compat_minor 0): RoPE berskala (YaRN,
linear, mrope), daftar EOS dan nilai sampling bawaan dari generation_config.json, serta jumlah lapis MTP ada di
profil, bukan hanya di config.json tertanam. Hanya pembaca 4.3 (kisi_ref.py --spek 4.3) yang menerimanya; bawaan
tetap --profil 1 supaya pembaca 4.2 tetap bisa membuka hasilnya.

Kuantisasi butuh numpy. Pada --minor2/--qpack, config.json, generation_config.json, tokenizer.json,
tokenizer_config.json dan chat_template.jinja dari folder asal (yang ada) ikut disimpan byte demi byte (seksi files).

MTP (0.3): pada --minor2/--qpack, tensor mtp.* (multi-token prediction Qwen3.5, mtp_num_hidden_layers) ikut
dengan nama HF tanpa awalan model (mtp.fc.weight, mtp.layers.0.self_attn.q_proj.weight, ...), lapis -1, dtype sama
dengan sumber; dengan --qpack matriks 2-D-nya menjadi QPACK (pendamping NAMA.scales / NAMA.biases). Minor 1 tetap
membuangnya. Kartu asal mencatat mtp.layers dan jumlah tensor.

RoPE (0.4): rope_parameters/rope_scaling dibaca (konverter/rope_kisi.py). Profil versi 1 hanya membawa theta dan
rot_dim, jadi model dengan RoPE berskala (YaRN, linear) SELALU ditulis minor 2 dengan config.json tertanam (seksi
files, dijaga SHA-256), dan kartu mencatat blok "rope" berisi nilai yang dipakai (termasuk attention_factor turunan).
Jenis RoPE lain (dynamic, llama3, longrope, ...) ditolak, karena berkasnya akan salah hitung tanpa kentara.

Visi (0.4): pada minor 2 tensor menara visi (model.visual.*) ikut sebagai visual.* (nama tanpa awalan model, lapis
-1, byte sumber, tidak dikuantisasi); tensor > 4 dimensi (patch_embed konv3d) disimpan rata [d0, sisa] dan bentuk
aslinya dicatat di kartu ("visi"). --visi buang memakai perilaku lama. Model KISI tetap teks saja sampai engine
memakai tensor itu.

Batas purwarupa (lihat RANCANGAN.md): seksi tokenizer KISI belum diisi (tok_ada = 0; mesin membaca tokenizer.json
dari folder asal atau dari seksi files), seluruh berkas dibangun di memori (belum streaming), GGUF belum.
"""
import json
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
import kisi_ref  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rope_kisi  # noqa: E402

PETA_LAPIS = [  # nama KISI (L<i>.x) <- nama HF (layers.<i>.y), sama dengan KQ_PETA_LAPIS di kisi_qwen35.c
    ("n1", "input_layernorm.weight"), ("n2", "post_attention_layernorm.weight"),
    ("ffn_gate", "mlp.gate_proj.weight"), ("ffn_up", "mlp.up_proj.weight"), ("ffn_down", "mlp.down_proj.weight"),
    ("qkv", "linear_attn.in_proj_qkv.weight"), ("z", "linear_attn.in_proj_z.weight"),
    ("b", "linear_attn.in_proj_b.weight"), ("a", "linear_attn.in_proj_a.weight"),
    ("konv", "linear_attn.conv1d.weight"), ("dt_bias", "linear_attn.dt_bias"), ("A_log", "linear_attn.A_log"),
    ("gn", "linear_attn.norm.weight"), ("keluar", "linear_attn.out_proj.weight"),
    ("q", "self_attn.q_proj.weight"), ("k", "self_attn.k_proj.weight"), ("v", "self_attn.v_proj.weight"),
    ("o", "self_attn.o_proj.weight"), ("qn", "self_attn.q_norm.weight"), ("kn", "self_attn.k_norm.weight"),
]
AWALAN = ("model.language_model.", "model.", "")
ST_DTYPE = {"F32": "F32", "F16": "F16", "BF16": "BF16"}
MATRIKS_Q8 = {"ffn_gate", "ffn_up", "ffn_down", "qkv", "z", "keluar", "q", "k", "v", "o"}


class Gagal(Exception):
    pass


def baca_safetensors(folder):
    """{nama: (dtype, bentuk, bytes)} dari semua shard, dengan pemeriksaan seperlunya (berkas tidak tepercaya)."""
    hasil = {}
    berkas = sorted(f for f in os.listdir(folder) if f.endswith(".safetensors"))
    if not berkas:
        raise Gagal("tidak ada *.safetensors di %s" % folder)
    for nm in berkas:
        with open(os.path.join(folder, nm), "rb") as f:
            data = f.read()
        if len(data) < 8:
            raise Gagal("%s terlalu kecil" % nm)
        n = struct.unpack_from("<Q", data, 0)[0]
        if n > 100 << 20 or 8 + n > len(data):
            raise Gagal("%s: header safetensors tidak sah" % nm)
        hdr = json.loads(data[8:8 + n].decode("utf-8"))
        basis = 8 + n
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            if not (0 <= a <= b <= len(data) - basis):
                raise Gagal("%s: tensor %s di luar berkas" % (nm, k))
            if k in hasil:
                raise Gagal("tensor %s ganda antar-shard" % k)
            hasil[k] = (v["dtype"], list(v["shape"]), data[basis + a:basis + b])
    return hasil


def cari(st, akhir):
    for aw in AWALAN:
        if aw + akhir in st:
            return st[aw + akhir]
    return None


AWALAN_MTP = ("language_model.model.", "model.language_model.", "language_model.", "model.", "")


def inti_mtp(k):
    """'mtp.x' bila k adalah tensor MTP (dengan atau tanpa awalan model), selain itu None."""
    for aw in AWALAN_MTP:
        if k.startswith(aw + "mtp."):
            return k[len(aw):]
    return None


AWALAN_VISI = ("model.visual.", "visual.", "language_model.vision_tower.", "vision_tower.",
               "model.vision_tower.")


def inti_visi(k):
    """'visual.x' bila k adalah tensor menara visi (HF model.visual.* atau MLX vision_tower.*), selain itu None."""
    for aw in AWALAN_VISI:
        if k.startswith(aw):
            return "visual." + k[len(aw):]
    return None


def bentuk_visi(bentuk):
    """KISI menyimpan paling banyak 4 dimensi: tensor visi > 4 dimensi disimpan rata [d0, sisa] (byte sama)."""
    if len(bentuk) <= 4:
        return list(bentuk)
    sisa = 1
    for d in bentuk[1:]:
        sisa *= d
    return [bentuk[0], sisa]


def rope_dari_config(cfg):
    c = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    try:
        return rope_kisi.baca_rope(c, padat=c.get("model_type", "") == "qwen3")
    except rope_kisi.GagalRope as e:
        raise Gagal(str(e))


def kartu_rope(r, sumber):
    k = rope_kisi.kartu_rope(r)
    if r["type"] != "default":
        k["note"] = ("profil versi 1 hanya membawa rope_theta dan rot_dim; penskalaan RoPE ada di %s tertanam "
                     "(seksi files) dan di blok ini. Engine wajib memakainya (rancangan profil versi 2)" % sumber)
    return k


def num(c, k, d):
    v = c.get(k, d)
    return d if v is None else v


def profil_dari_config(cfg):
    c = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    mt = c.get("model_type", "")
    padat = mt == "qwen3"
    if not padat and not mt.startswith(("qwen3_5", "qwen4_moe")):
        raise Gagal('model_type "%s" belum didukung (qwen3, qwen3_5*, qwen4_moe*)' % mt)
    if c.get("hidden_act", "silu") != "silu":
        raise Gagal("hidden_act selain silu belum didukung")
    if padat and (c.get("attention_bias") or c.get("use_sliding_window")):
        raise Gagal("attention_bias / sliding window belum didukung")
    p = dict.fromkeys(kisi_ref.PROFILE_KEYS, 0)
    p.update(family=2 if padat else 1, version=1, attn_plain=1 if padat else 0)
    p["dim"] = int(num(c, "hidden_size", 0))
    p["n_layers"] = int(num(c, "num_hidden_layers", 0))
    p["ffn"] = int(num(c, "intermediate_size", 0))
    p["vocab"] = int(num(c, "vocab_size", 0))
    p["heads"] = int(num(c, "num_attention_heads", 0))
    p["kv_heads"] = int(num(c, "num_key_value_heads", p["heads"]))
    p["head_dim"] = int(num(c, "head_dim", p["dim"] // max(p["heads"], 1)))
    p["nk"] = int(num(c, "linear_num_key_heads", 0))
    p["nv"] = int(num(c, "linear_num_value_heads", 0))
    p["dk"] = int(num(c, "linear_key_head_dim", 0))
    p["dv"] = int(num(c, "linear_value_head_dim", 0))
    p["conv_k"] = int(num(c, "linear_conv_kernel_dim", 0 if padat else 4))
    p["eps"] = float(num(c, "rms_norm_eps", 1e-6))
    p["eps_l2"] = 1e-6
    r = rope_dari_config(cfg)
    p["rope_theta"] = r["theta"]
    p["rot_dim"] = r["rot_dim"]
    tie = c.get("tie_word_embeddings", cfg.get("tie_word_embeddings"))
    p["tie"] = 1 if tie else 0
    p["norm_plus_one"] = 0 if padat else 1
    p["angle_f32"] = 1
    p["max_context"] = int(num(c, "max_position_embeddings", 0))
    bos = num(c, "bos_token_id", num(cfg, "bos_token_id", -1))
    eos = c.get("eos_token_id", cfg.get("eos_token_id"))
    if isinstance(eos, list):
        eos = eos[0] if eos else None
    p["bos_id"] = bos if isinstance(bos, int) and 0 <= bos < p["vocab"] else 0xFFFFFFFF
    p["eos_id"] = eos if isinstance(eos, int) and 0 <= eos < p["vocab"] else 0xFFFFFFFF
    lt = c.get("layer_types")
    iv = int(num(c, "full_attention_interval", 4))
    jenis = []
    for l in range(p["n_layers"]):
        j = lt[l] if isinstance(lt, list) and l < len(lt) else None
        attn = True if padat else (j == "full_attention" if j else (iv > 0 and (l + 1) % iv == 0))
        if j and j not in ("full_attention", "linear_attention"):
            raise Gagal('jenis lapis "%s" tidak dikenal' % j)
        jenis.append(6 if attn else 5)
    if not all(p[k] for k in ("dim", "n_layers", "ffn", "vocab", "heads", "kv_heads", "head_dim", "rot_dim")):
        raise Gagal("config.json: hiperparameter tidak lengkap")
    return p, jenis


def pack_profil(p):
    b = kisi_ref._PROFILE.pack(*[p[k] for k in kisi_ref.PROFILE_KEYS])
    return b + b"\0" * (kisi_ref.PROFILE_BYTES - len(b))


SAMPLING_V2 = ("temperature", "top_p", "min_p", "repetition_penalty", "presence_penalty")


def _gen_config(folder):
    jalur = os.path.join(folder, "generation_config.json")
    if not os.path.isfile(jalur):
        return {}
    with open(jalur, encoding="utf-8") as f:
        g = json.load(f)
    return g if isinstance(g, dict) else {}


def _ids(x):
    return [x] if isinstance(x, int) and not isinstance(x, bool) else \
        [i for i in x if isinstance(i, int) and not isinstance(i, bool)] if isinstance(x, list) else []


def mrope_profil(rope, p):
    """mrope_section yang sah untuk profil 2 (3 bagian, jumlah = rot_dim / 2), atau [] bila tidak ada/tidak cocok."""
    ms = rope.get("mrope_section") or []
    return list(ms) if len(ms) == 3 and sum(ms) == p["rot_dim"] // 2 else []


def mtp_lapis(nama_mtp):
    """KISI 4.3.0 (R05, penegasan Boy 16 Des): mtp_layers = banyaknya indeks lapis mtp.layers.<i>. pada tensor mtp.* yang
    benar-benar dibawa, dan indeks itu harus tepat 0 .. mtp_layers - 1. Tanpa tensor mtp.* hasilnya 0, walaupun config
    menyebut lapis MTP (checkpoint yang kepala MTP-nya sudah dibuang ditulis 0)."""
    if not nama_mtp:
        return 0
    idx, salah = kisi_ref.mtp_layer_indices(nama_mtp)
    if salah:
        raise Gagal("nama lapis MTP tidak sah (mtp.layers.<i>. dengan i desimal tanpa nol di depan): %s" % salah[0])
    if not idx:
        raise Gagal("tensor mtp.* tanpa satu pun mtp.layers.<i>.*: kepala MTP tidak lengkap; lengkapi atau buang "
                    "semua tensor mtp.*")
    if idx != set(range(len(idx))):
        raise Gagal("indeks lapis MTP %s tidak tepat 0 .. %d" % (sorted(idx), len(idx) - 1))
    return len(idx)


def profil_v2(profil, p, cfg, folder, rope, mtp_layers, mtp_dedicated, mtp_config=0, visi=False):
    """KISI 4.3.0: profil versi 1 (byte) -> versi 2. Mengembalikan (byte profil, blok kartu "profile_v2").

    EOS: eos_token_id config dulu (yang pertama = eos_id), lalu tambahan dari generation_config.json, tanpa ganda,
    paling banyak 8. Sampling dari generation_config.json (do_sample false -> tidak ditentukan). Nilai di luar
    batas aturan R05 membuat konversi gagal, supaya berkas tidak membawa bawaan yang salah.

    mtp_layers dihitung pemanggil dengan mtp_lapis() dari tensor yang dibawa; mtp_config (angka di config) hanya
    dicatat di kartu bila berbeda. mrope_section yang tidak cocok dengan rot_dim boleh dibuang (dengan catatan di
    kartu) hanya bila berkas tidak membawa tensor visual.*; bila membawa (visi=True), konversi gagal, karena mrope
    menentukan posisi gambar."""
    c = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    g = _gen_config(folder)
    V = p["vocab"]
    eos = []
    for x in _ids(c.get("eos_token_id", cfg.get("eos_token_id"))) + _ids(g.get("eos_token_id")):
        if 0 <= x < V and x not in eos:
            eos.append(x)
    kartu = {"version": 2, "spec": kisi_ref.SPEC_43}
    if len(eos) > 8:
        kartu["eos_dropped"] = eos[8:]
        eos = eos[:8]
    if eos and p["eos_id"] != eos[0]:
        # eos_id versi 1 kosong (config tanpa eos), generation_config punya: eos_id ikut daftar
        b = bytearray(profil)
        struct.pack_into("<I", b, 4 * kisi_ref.PROFILE_KEYS.index("eos_id"), eos[0])
        profil = bytes(b)
    f = {"eos_ids": eos, "rope_type": {"default": 0, "linear": 1, "yarn": 2}[rope["type"]],
         "rope_factor": rope.get("factor", 1.0) if rope["type"] != "default" else 1.0}
    if rope["type"] == "yarn":
        f.update(yarn_beta_fast=rope["beta_fast"], yarn_beta_slow=rope["beta_slow"],
                 yarn_attn_factor=rope["attn_factor"], rope_orig_ctx=rope["orig_ctx"],
                 rope_flags=1 if rope["truncate"] else 0)
    ms = mrope_profil(rope, p)
    if ms:
        f.update(mrope_section=ms, mrope_interleaved=1 if rope.get("mrope_interleaved") else 0)
    elif rope.get("mrope_section"):
        if visi:
            raise Gagal("mrope_section %s tidak cocok dengan rot_dim %d, dan berkas membawa tensor visual.*: mrope "
                        "menentukan posisi gambar, jadi tidak boleh dibuang (perbaiki config, atau --visi buang)"
                        % (list(rope["mrope_section"]), p["rot_dim"]))
        kartu["mrope_dropped"] = {"mrope_section": rope["mrope_section"], "rot_dim": p["rot_dim"],
                                  "reason": "jumlahnya bukan rot_dim / 2 (config warisan model lain); untuk teks "
                                            "saja posisi ketiga bagian sama, jadi RoPE biasa memberi hasil yang sama"}
    if g.get("do_sample") is False:
        kartu["sampling"] = "do_sample false: nilai sampling tidak ditentukan"
    else:
        for k in SAMPLING_V2:
            x = g.get(k)
            if isinstance(x, (int, float)) and not isinstance(x, bool):
                f[k] = float(x)
        tk = g.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk > 0:
            if tk > V:
                raise Gagal("generation_config top_k %d lebih besar dari vocab" % tk)
            f["top_k"] = tk
        ok = {"temperature": lambda x: x >= 0, "top_p": lambda x: 0 < x <= 1, "min_p": lambda x: 0 <= x <= 1,
              "repetition_penalty": lambda x: x > 0, "presence_penalty": lambda x: True}
        for k in SAMPLING_V2:
            if k in f and not (f[k] == f[k] and abs(f[k]) != float("inf") and ok[k](f[k])):
                raise Gagal("generation_config %s = %r di luar batas" % (k, f[k]))
        kartu["sampling"] = {k: f[k] for k in SAMPLING_V2 + ("top_k",) if k in f}
    if mtp_layers:
        f.update(mtp_layers=mtp_layers, mtp_dedicated_emb=1 if mtp_dedicated else 0)
    if mtp_layers != mtp_config:
        kartu["mtp_layers"] = {"profile": mtp_layers, "config": mtp_config,
                               "note": "mtp_layers dihitung dari indeks mtp.layers.<i> tensor yang dibawa, bukan dari "
                                       "config; 0 berarti berkas tidak membawa tensor mtp.*"}
    kartu["eos_ids"] = eos
    return kisi_ref.profile_v2(profil, **f), kartu


def inv_freq(theta, rot):
    """Sama persis dengan kq_hitung_inv_freq (C): pangkat float64 dari float32, lalu dibulatkan ke float32."""
    import math
    tf = struct.unpack("<f", struct.pack("<f", theta))[0]
    out = []
    for i in range(rot // 2):
        # (float)(2*i) / (float)rot di C = pembagian float32 = hasil bagi float64 yang dibulatkan ke float32
        e = struct.unpack("<f", struct.pack("<f", (2.0 * i) / rot))[0]
        pw = struct.unpack("<f", struct.pack("<f", math.pow(tf, e)))[0]
        out.append(struct.unpack("<f", struct.pack("<f", 1.0 / pw))[0])
    return struct.pack("<%df" % len(out), *out)


def ke_q8(dtype, bentuk, data):
    import numpy as np
    if dtype == "F32":
        w = np.frombuffer(data, "<f4").astype(np.float32)
    elif dtype == "F16":
        w = np.frombuffer(data, "<f2").astype(np.float32)
    else:
        w = (np.frombuffer(data, "<u2").astype(np.uint32) << 16).view(np.float32)
    g = w.reshape(-1, 32)
    amax = np.abs(g).max(axis=1)
    d = (amax / 127.0).astype(np.float16)
    df = d.astype(np.float32)
    inv = np.where(df > 0, 1.0 / np.where(df > 0, df, 1), 0).astype(np.float32)
    q = np.clip(np.rint(g * inv[:, None]), -127, 127).astype(np.int8)   # round-half-even seperti np.rint
    blk = np.empty((g.shape[0], 34), np.uint8)
    blk[:, :2] = d.view(np.uint8).reshape(-1, 2)
    blk[:, 2:] = q.view(np.uint8)
    return blk.tobytes()


def _ke_f32(dtype, data):
    import numpy as np
    if dtype == "F32":
        return np.frombuffer(data, "<f4").astype(np.float32)
    if dtype == "F16":
        return np.frombuffer(data, "<f2").astype(np.float32)
    return (np.frombuffer(data, "<u2").astype(np.uint32) << 16).view(np.float32)


def _f32_ke(dtype, x):
    """float32 -> bytes dtype sumber, dibulatkan ke terdekat-genap (seperti astype MLX)."""
    import numpy as np
    x = np.ascontiguousarray(x, np.float32)
    if dtype == "F32":
        return x.astype("<f4").tobytes()
    if dtype == "F16":
        return x.astype("<f2").tobytes()
    u = x.view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


def ke_qpack(dtype, bentuk, data, bits, grup, baris_per_potong=2048):
    """Kuantisasi affine persis mx.quantize (MLX 0.32.5): -> (q_bytes, scales_bytes, biases_bytes).

    Per grup: skala = max((max-min)/(2^b-1), 1e-7) dengan tanda dari sisi bermagnitudo lebih besar, tepi (min atau max)
    dipetakan tepat ke bilangan bulat, bias = tepi (atau 0 bila tepi dibulatkan ke 0). Semua dalam float32,
    skala dan bias lalu dibulatkan ke dtype sumber. Diuji identik byte dengan mx.quantize pada 192 kombinasi.
    """
    import numpy as np
    cols = bentuk[-1]
    rows = len(data) // (cols * {"F32": 4, "F16": 2, "BF16": 2}[dtype])
    n = np.float32(2 ** bits - 1)
    qs, ss, bs = [], [], []
    for r0 in range(0, rows, baris_per_potong):
        r1 = min(rows, r0 + baris_per_potong)
        isz = {"F32": 4, "F16": 2, "BF16": 2}[dtype]
        x = _ke_f32(dtype, data[r0 * cols * isz:r1 * cols * isz]).reshape(r1 - r0, cols // grup, grup)
        wmin, wmax = x.min(-1), x.max(-1)
        mask = np.abs(wmin) > np.abs(wmax)
        s = np.maximum((wmax - wmin) / n, np.float32(1e-7)).astype(np.float32)
        s = np.where(mask, s, -s).astype(np.float32)
        tepi = np.where(mask, wmin, wmax).astype(np.float32)
        q0 = np.rint(tepi / s).astype(np.float32)
        s = np.where(q0 != 0, (tepi / np.where(q0 != 0, q0, 1)).astype(np.float32), s).astype(np.float32)
        b = np.where(q0 == 0, np.float32(0), tepi).astype(np.float32)
        q = np.clip(np.rint((x - b[..., None]) / s[..., None]), 0, n).astype(np.uint32).reshape(r1 - r0, cols)
        qs.append(kisi_ref.qpack_pack(q, bits))
        ss.append(_f32_ke(dtype, s))
        bs.append(_f32_ke(dtype, b))
    return b"".join(qs), b"".join(ss), b"".join(bs)


BERKAS_IKUT = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
               "chat_template.jinja")


def konversi(folder, keluar, q8=False, kartu=None, qpack=None, grup=64, minor2=False, visi="bawa", profil=1):
    with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    if str(tc.get("model_type", "")).startswith("qwen4"):  # family 3 (spek 4.3.3 bagian 11): hanya dari MLX
        raise Gagal("Qwen4 (family 3) belum didukung dari safetensors HF; pakai mlx_ke_kisi.py")
    p, jenis = profil_dari_config(cfg)
    rope = rope_dari_config(cfg)
    if profil == 2:
        if q8:
            raise Gagal("--profil 2 menulis minor 3; Q8_0 hanya untuk minor 1 (pakai --qpack 8)")
        minor2 = True                         # jalur minor >= 2 (berkas ikut, sidik); ditulis sebagai minor 3
    minor2_dipaksa = rope["type"] != "default" and not (qpack or minor2)
    if minor2_dipaksa:
        minor2 = True
        print("catatan: RoPE %s (factor %g) tidak muat di profil versi 1; ditulis minor 2 dengan config.json "
              "tertanam" % (rope["type"], rope["factor"]), file=sys.stderr)
    st = baca_safetensors(folder)
    D, V = p["dim"], p["vocab"]
    tensors = []

    def tambah(nama_kisi, sumber, lapis, bentuk_harap=None, bisa_q8=False):
        if sumber is None:
            raise Gagal("tensor sumber untuk %s tidak ada" % nama_kisi)
        dt, bentuk, data = sumber
        if dt not in ST_DTYPE:
            raise Gagal("%s: dtype safetensors %s belum didukung" % (nama_kisi, dt))
        if len(bentuk) == 3 and bentuk[1] == 1:          # konv1d HF [C,1,K] -> [C][K]
            bentuk = [bentuk[0], bentuk[2]]
        if bentuk_harap is not None and bentuk != bentuk_harap:
            raise Gagal("%s: bentuk %s, harap %s" % (nama_kisi, bentuk, bentuk_harap))
        if qpack and bisa_q8 and len(bentuk) == 2 and bentuk[1] % grup == 0 and bentuk[1] * qpack % 32 == 0:
            qb, sb, bb = ke_qpack(dt, bentuk, data, qpack, grup)
            sd = ST_DTYPE[dt]
            sbentuk = [bentuk[0], bentuk[1] // grup]
            tensors.append((nama_kisi, "QPACK", bentuk, qb, lapis, {"bits": qpack, "group": grup,
                            "scales": nama_kisi + ".scales", "biases": nama_kisi + ".biases"}))
            tensors.append((nama_kisi + ".scales", sd, sbentuk, sb, lapis))
            tensors.append((nama_kisi + ".biases", sd, sbentuk, bb, lapis))
        elif q8 and bisa_q8 and len(bentuk) == 2 and bentuk[1] % 32 == 0:
            tensors.append((nama_kisi, "Q8_0", bentuk, ke_q8(dt, bentuk, data), lapis))
        else:
            tensors.append((nama_kisi, ST_DTYPE[dt], bentuk, data, lapis))

    tambah("emb", cari(st, "embed_tokens.weight"), -1, [V, D], bisa_q8=True)
    tambah("norm_akhir", cari(st, "norm.weight"), -1, [D])
    if not p["tie"]:
        tambah("kepala", st.get("lm_head.weight"), -1, [V, D], bisa_q8=True)
    tensors.append(("rope.inv_freq", "F32", [p["rot_dim"] // 2], inv_freq(p["rope_theta"], p["rot_dim"]), -1))
    for l, j in enumerate(jenis):
        for kisi_nm, hf_nm in PETA_LAPIS:
            delta_saja = kisi_nm in ("qkv", "z", "b", "a", "konv", "dt_bias", "A_log", "gn", "keluar")
            attn_saja = kisi_nm in ("q", "k", "v", "o", "qn", "kn")
            if (j == 5 and attn_saja) or (j == 6 and delta_saja):
                continue
            tambah("L%d.%s" % (l, kisi_nm), cari(st, "layers.%d.%s" % (l, hf_nm)), l, bisa_q8=kisi_nm in MATRIKS_Q8)
    mtp = []
    if qpack or minor2:                       # minor 2: tensor MTP ikut sebagai mtp.* (lapis -1, dtype sumber)
        for k in sorted(st):
            inti = inti_mtp(k)
            if inti is not None:
                sumber = st[k]
                tambah(inti, sumber, -1, bisa_q8=len(sumber[1]) == 2)
                mtp.append(inti)
    visi_ikut, visi_rata, visi_ada = [], {}, 0
    for k in sorted(st):
        inti = inti_visi(k)
        if inti is None:
            continue
        visi_ada += 1
        if not (qpack or minor2) or visi == "buang":
            continue
        dt, bentuk, data = st[k]
        if len(inti.encode("utf-8")) > kisi_ref.NAME_LEN:
            raise Gagal("nama tensor visi terlalu panjang (> %d byte): %s" % (kisi_ref.NAME_LEN, inti))
        if dt not in ST_DTYPE:
            raise Gagal("%s: dtype safetensors %s belum didukung" % (k, dt))
        b2 = bentuk_visi(bentuk)
        if b2 != list(bentuk):
            visi_rata[inti] = list(bentuk)
        tensors.append((inti, ST_DTYPE[dt], b2, data, -1))
        visi_ikut.append(inti)
    p["has_tokenizer"] = 0
    lapis = [{"kind": j, "heads": p["nv"] if j == 5 else p["heads"]} for j in jenis]
    kartu_obj = {"license": "lihat model asal", "source": {"format": "safetensors", "config_model_type":
                 (cfg.get("text_config") or cfg).get("model_type")}, "converter": "kisi_konversi.py 0.1 (purwarupa)",
                 "q8": bool(q8)}
    c_t = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    n_mtp = int(num(c_t, "mtp_num_hidden_layers", 0))
    if n_mtp or mtp:
        kartu_obj["mtp"] = {"layers": n_mtp, "dedicated_embeddings": bool(c_t.get("mtp_use_dedicated_embeddings")),
                            "tensors": len(mtp), "carried": bool(qpack or minor2),
                            "names": "mtp.* (nama HF tanpa awalan, lapis -1)",
                            "norm": "disalin apa adanya; konvensi sama dengan model utama (norm_plus_one)"}
    if rope["type"] != "default" and profil == 2:
        kartu_obj["rope"] = rope_kisi.kartu_rope(rope)
        kartu_obj["rope"]["note"] = "penskalaan RoPE ada di profil versi 2 (KISI 4.3.0); rope.inv_freq = frekuensi dasar"
    elif rope["type"] != "default":           # RoPE biasa: kartu sama dengan 0.3 (cukup profil versi 1)
        kartu_obj["rope"] = kartu_rope(rope, "config.json")
        if minor2_dipaksa:
            kartu_obj["rope"]["minor2_forced"] = True
    if visi_ada:
        kartu_obj["visi"] = {"tensors_in_source": visi_ada, "tensors": len(visi_ikut), "carried": bool(visi_ikut),
                             "names": "visual.* (nama sumber tanpa awalan model, lapis -1, byte sumber)",
                             "source_layout": "hf",
                             "note": "engine KISI saat ini teks saja; tensor visi disimpan untuk dipakai nanti tanpa "
                                     "konversi ulang" if visi_ikut else "dibuang (minor 1 atau --visi buang)"}
        if visi_rata:
            kartu_obj["visi"]["reshaped"] = visi_rata
    profil_b = pack_profil(p)
    if profil == 2:
        profil_b, kartu_obj["profile_v2"] = profil_v2(profil_b, p, cfg, folder, rope, mtp_lapis(mtp),
                                                       c_t.get("mtp_use_dedicated_embeddings"), n_mtp,
                                                       bool(visi_ikut))
    versi = "kisi_konversi.py 0.5 (purwarupa, profil 2)" if profil == 2 else "kisi_konversi.py 0.4 (purwarupa)"
    if qpack:
        kartu_obj["converter"] = versi
        kartu_obj["quantization"] = {"format": "QPACK", "mode": "affine", "bits": qpack, "group_size": grup,
                                     "same_as": "mlx.core.quantize 0.32.5"}
    elif minor2:
        kartu_obj["converter"] = versi
    if kartu:
        with open(kartu, encoding="utf-8") as f:
            ext = json.load(f)
        if not isinstance(ext, dict):
            raise Gagal("kartu harus objek JSON")
        kartu_obj.update(ext)
    if qpack or minor2:
        berkas = []
        for nm in BERKAS_IKUT:
            jalur = os.path.join(folder, nm)
            if os.path.isfile(jalur):
                with open(jalur, "rb") as f:
                    berkas.append((nm, f.read()))
        return kisi_ref.write_kisi(keluar, dim=D, heads=p["heads"], vocab=V, tensors=tensors, layers=lapis,
                                   tokenizer=None, provenance=kartu_obj, minor=3 if profil == 2 else 2,
                                   profile=profil_b, digests=True, files=berkas or None, page_align=16384)
    return kisi_ref.write_kisi(keluar, dim=D, heads=p["heads"], vocab=V, tensors=tensors, layers=lapis, tokenizer=None,
                               provenance=kartu_obj, minor=1, profile=profil_b, page_align=16384)


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    kartu = argv[argv.index("--kartu") + 1] if "--kartu" in argv else None
    qpack, grup = None, 64
    if "--qpack" in argv:
        i = argv.index("--qpack")
        qpack = int(argv[i + 1]) if i + 1 < len(argv) and argv[i + 1].isdigit() else 4
        if qpack not in (2, 3, 4, 5, 6, 8):
            print("GAGAL: --qpack BIT harus 2, 3, 4, 5, 6 atau 8", file=sys.stderr)
            return 2
    if "--grup" in argv:
        grup = int(argv[argv.index("--grup") + 1])
        if grup not in (32, 64, 128):
            print("GAGAL: --grup harus 32, 64 atau 128", file=sys.stderr)
            return 2
    visi = argv[argv.index("--visi") + 1] if "--visi" in argv and argv.index("--visi") + 1 < len(argv) else "bawa"
    if visi not in ("bawa", "buang"):
        print("GAGAL: --visi harus bawa atau buang", file=sys.stderr)
        return 2
    profil = argv[argv.index("--profil") + 1] if "--profil" in argv and argv.index("--profil") + 1 < len(argv) else "1"
    if profil not in ("1", "2"):
        print("GAGAL: --profil harus 1 atau 2", file=sys.stderr)
        return 2
    if qpack and "--q8" in argv:
        print("GAGAL: pilih --qpack atau --q8, tidak keduanya", file=sys.stderr)
        return 2
    try:
        n = konversi(argv[1], argv[2], q8="--q8" in argv, kartu=kartu, qpack=qpack, grup=grup,
                     minor2="--minor2" in argv, visi=visi, profil=int(profil))
    except (Gagal, OSError, ValueError, KeyError) as e:
        print("GAGAL: %s" % e, file=sys.stderr)
        return 1
    print("OK %s (%d byte)" % (argv[2], n))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
