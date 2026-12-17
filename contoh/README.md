# Example models (Level 3)

Apache-2.0. Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh.

Two small KISI 4.3 files with **random weights** (generated from a fixed seed, not a trained model), float64
reference logits, and the embedded-state test S03. They let an engine check Level 3 without downloading a real
model. Spec 4.3 section 9 uses them for the S03 test.

## Files

| Path | What it is |
| :--- | :--- |
| `models/mini_profil2_mlx4.kisi4` | Minor 3, version 2 profile, QPACK 4-bit group 64 (MLX layout). Carries two embedded states, `persona_a` and `persona_b`, a self-test and the original config files |
| `models/mini_profil2_mlx4_profil_saja.kisi4` | The same model **without** the files section (no `config.json`), self-test or state. Same `value_root`. A correct engine gives the same logits from the profile alone |
| `models/state_persona.json` | Summary of both personas: prompt ids, `t`, correct `cek`, the bit changed in `persona_a` |
| `emas/mini_profil2_mlx4/` | Reference logits (float64, RoPE angles in float32) for a 151-token text: `ids.i32`, `logit_ref64_sudut32.f64`, `MANIFEST.json` |
| `emas/state_persona_a/`, `emas/state_persona_b/` | System prompt + user turn + 63 reference tokens (`ids.i32`), 64 greedy reference tokens (`token_acuan.i32`), reference logits from row `t − 1`, and `MANIFEST.json` (texts, `t`, near-tie rows, correct `cek`) |
| `cek_logit.py` | Compares an engine's prefill logits with the reference (`--profil setengah` for f16/bf16 engines) |
| `cek_state.py` | State tests: `cek` (S03 class 1 or 3), `tf` (teacher forcing), `bebas` (free greedy), `banding` (state path versus own prefill) |
| `alat/hitung_ulang.py` | Recomputes all reference data above from the model files and compares it bit for bit (see below) |
| `alat/mesin_state.py` | numpy reference engine for the embedded state: builds the model from one KISI file and its version 2 profile, exports and imports `state.*`, computes `cek` |
| `alat/ref_qwen35.py` | numpy forward pass of Qwen3.5 text models (float64 or float32, token by token), following transformers 5.27.1 |
| `alat/buat_emas_kisi.py` | Helpers used by `mesin_state.py`; run alone, it writes reference logits for a KISI 4.2 file with a version 1 profile |

`cek_logit.py` and `cek_state.py` use the Python standard library only; `cek_state.py cek` reads the file with
`../ref/kisi_ref.py`. Their messages are in Indonesian (`LULUS` = pass, `GAGAL` = fail). The scripts in `alat/`
need numpy.

## The model

Qwen3.5-shaped, 2 layers (one DeltaNet layer, then one full-attention layer): hidden size 1024, head dim 256, rotary
dim 64, 8 attention heads (2 KV), DeltaNet 16 key and 16 value heads of 128, convolution 4, FFN 3584, vocabulary
4096, separate output head, and one MTP layer (15 `mtp.*` tensors). Weights are drawn from seed 20261216, scaled so
the top two logits are clearly apart. The byte-level BPE tokenizer (4096 tokens) was trained on the specification
texts; the chat template is a plain ChatML template.

Version 2 profile: YaRN factor 4 (`rope_orig_ctx` 262144, beta 32/1, attention factor 1.1386, truncate), mrope
section [11, 11, 10] interleaved, `eos_ids` [2, 0], sampling defaults (temperature 0.7, top_p 0.8, top_k 20, min_p 0,
presence penalty 1.5, repetition penalty 1.0), `mtp_layers` 1. `value_root`
`7f9074642670f84de246e499c9c02028fff0ec16ae39dc4ceb9b386120b4b40c`.

The provenance card's `license` field says "lihat model asal" ("see the source model"); the source is this random
model, under the Apache-2.0 license of this repository.

## Personas (embedded state)

| | `persona_a` | `persona_b` |
| :--- | :--- | :--- |
| System prompt | bookshop assistant (Indonesian), `t` = 73 | KISI rules for engine builders (English), `t` = 417 |
| User turn and answer prompt | 27 tokens | 44 tokens |
| State precision | delta F32, konv F32, k F32, v F32 | delta F32, konv **BF16**, k **F16**, v **F16** |
| `cek` in the file | **one bit changed** (sign bit of `cek[0]`, 1.21 · *R*): the state must be rejected and the engine recomputes from `ids` | correct: another engine must pass class 3 |

The correct `cek` of `persona_a` is in `emas/state_persona_a/MANIFEST.json` (`cek_berkas`), so `cek_state.py cek
--cek-acuan` can also test the path where that state is used.

## Running the checks

Write your engine's output as little-endian f32 (`.f32`) or f64 (`.f64`) logits, tokens as `.i32`, then:

```sh
python3 -I ../ref/kisi_ref.py --spek 4.3 verify models/mini_profil2_mlx4.kisi4

# Logits of a prefill of emas/mini_profil2_mlx4/ids.i32, shape [151, 4096]
python3 -I cek_logit.py emas/mini_profil2_mlx4 OUT.f32 --profil setengah     # f16/bf16 engines
python3 -I cek_logit.py emas/mini_profil2_mlx4 OUT.f32                       # f32 engines (tolerance 8e-5)

# Embedded state, S03: logits (4096 values) after loading state.NAME and processing ids[t - 1] yourself
python3 -I cek_state.py cek models/mini_profil2_mlx4.kisi4 persona_b Z_B.f32              # class 3: pass
python3 -I cek_state.py cek models/mini_profil2_mlx4.kisi4 persona_a Z_A.f32              # must fail
python3 -I cek_state.py cek models/mini_profil2_mlx4.kisi4 persona_a Z_A.f32 --cek-acuan emas/state_persona_a

# Teacher forcing and free greedy after the state and the user turn
python3 -I cek_state.py tf    emas/state_persona_b TF_B.f32
python3 -I cek_state.py bebas emas/state_persona_b GREEDY_B.i32

# Your own state path versus your own full prefill (class 1: bit-identical)
python3 -I cek_state.py banding STATE.f32 PREFILL.f32 --kelas 1
```

Each command explains its arguments when run without them, and the docstrings at the top of the scripts describe
the pass criteria. The normative state rules are spec 4.3 section 6.

## Recomputing the reference data

The reference logits, the greedy tokens of both personas and the embedded states with their `cek` were computed
with the numpy engine in `alat/`. To recompute them all from the model files and compare bit for bit:

```sh
python3 -I alat/hitung_ulang.py                # about a minute; ends with SEMUA SAMA ("all equal")
python3 -I alat/hitung_ulang.py --hanya-state  # embedded states and cek only
```

The logits come from `models/mini_profil2_mlx4_profil_saja.kisi4` (the version 2 profile alone) and the states
are computed in float32 with the storage precision of each persona. For `persona_a` the recomputed `cek` is
compared with the correct one in `models/state_persona.json`, since the file carries the changed bit. Bit
equality was checked with numpy 2 on Linux x86-64; another BLAS can change the last bit of some values, so the
binding checks for an engine remain `cek_logit.py` and `cek_state.py` with their tolerances.
