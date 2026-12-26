# KISI — open model file format

KISI is an open single-file format for neural network models. One file holds the weights, the tokenizer, the chat
template and a model profile (RoPE type and scaling, EOS list, sampling defaults, MTP layers), together with a
SHA-256 digest for every tensor, one root hash over the whole model, an optional Ed25519 signature, a self-test any
engine can run, and an optional precomputed state for a system prompt. The file is memory-mappable and its metadata
is checked before any weight byte is used. A `value_root` identifies a model by its values, independent of shards
and byte layout, so two files that hold the same model have the same identity.

This repository holds the specification, a reference reader and writer in pure Python, the conformance kits,
prototype converters and small example models with reference logits. It is separate from any engine.

## Status

| Document | Version | Status |
| :--- | :--- | :--- |
| [`spek/KISI-FORMAT-4.4.md`](spek/KISI-FORMAT-4.4.md) | 4.4.0 | **Final, 27 Dec 2026.** A delta over 4.3.4: read the three together. Minor 4: QPACK float modes nvfp4 / mxfp4 / mxfp8, affine 1-bit, and profile family 4 for Inkling 2 |
| [`spek/KISI-FORMAT-4.3.md`](spek/KISI-FORMAT-4.3.md) | 4.3.4 | **Final, 19 Dec 2026.** A delta over 4.2.0: read the two together. Freezes profile family 3 (section 11, 4.3.3); in minor 3, `heads` need not divide `dim` (section 12, 4.3.4) |
| [`spek/KISI-FORMAT-4.2.md`](spek/KISI-FORMAT-4.2.md) | 4.2.0 | **Final.** The base text that 4.3 amends |
| [`spek/KSESI-003.md`](spek/KSESI-003.md) | KSESI003 1.0 | Draft: portable conversation sessions for KISI models |

Container magic `KISI0004`, `format_minor` 0 … 4. A valid minor 0 … 3 file is valid under 4.4 with the same contents
and the same values, and a 4.4 reader runs kit 4 with three verdicts changed (vectors about "a minor newer than 3",
listed in kit 5's `MANIFEST.json`). A valid minor 0, 1 or 2 file is valid under 4.3 with the
same contents and the same values. 4.3.1, 4.3.2 and 4.3.3 change no reader rule, rule ID, file layout, kit vector or
reader behaviour. 4.3.4 relaxes one rule (H06 in minor 3, for models such as Qwen3.5-27B): every 4.3.3 file stays
valid with the same values, and a 4.3.3 reader rejects the newly allowed files.

## Testing a new reader

A reader is any command that exits 0 to accept a file and non-zero to reject it. The runner feeds it every vector
of a kit and reports the result per `format_minor`. Everything below needs Python 3 and the standard library only.

```sh
cd kesesuaian
M="python3 -I ../ref/kisi_ref.py"     # the reference reader; put your own reader command here

# Kit 5 (KISI 4.4): 44 vectors, 4 valid and 40 invalid; then kit 4 as read by a 4.4 reader
python3 -I jalankan.py vektor44 --reader "mine=$M check {} --spek 4.4" --dump "mine=$M dump {} --spek 4.4"
python3 -I jalankan.py vektor43 --override vektor44/MANIFEST.json --reader "mine=$M check {} --spek 4.4" \
    --dump "mine=$M dump {} --spek 4.4"

# Kit 4 (KISI 4.3): 99 vectors, 20 valid and 79 invalid
python3 -I jalankan.py vektor43 --reader "mine=$M check {} --spek 4.3" \
    --verify "mine=$M verify {} --spek 4.3" --dump "mine=$M dump {} --spek 4.3"

# Kit 3 (KISI 4.2), run by a 4.3 reader: 135 vectors, verdicts adjusted for 4.3 by --override
python3 -I jalankan.py vektor --override vektor43/MANIFEST.json --reader "mine=$M check {} --spek 4.3" \
    --verify "mine=$M verify {} --spek 4.3" --dump "mine=$M dump {} --spek 4.3"

# Session vectors (KSESI003), optional
python3 -I jalankan_sesi.py

# Rebuild kit 4 and kit 5 and check that every vector is byte-identical
python3 -I buat_vektor43.py /tmp/v43 vektor && diff -r vektor43 /tmp/v43
python3 -I buat_vektor44.py /tmp/v44 vektor43 && diff -r vektor44 /tmp/v44
```

`--spek 4.3` and `--spek 4.4` are options of the reference reader; leave it out for a reader that does not take it. `--verify`
covers the payload-hash rule D03 and `--dump` the Level 2 value comparison (spec 4.2 section 14, 4.3 Appendix A.7).
The rule each invalid vector breaks is in `MANIFEST.json` (`rule`), for readers that also compare rule IDs.

Conformance levels (spec 4.2 section 14, amended by 4.3 section 9):

- **Level 1 (container):** accepts every valid vector and rejects every invalid one.
- **Level 2 (values):** also reproduces the shapes, dtypes, layers and value digests of every valid vector, and
  under 4.3 the version 2 profile keys, `value_root` and `states`.
- **Level 3 (engine):** runs the model and passes the file's self-test or external reference logits. For 4.3 this
  includes the embedded state test S03, run with the example models in [`contoh/`](contoh/README.md).

A reader states what it meets and which minors, for example **"KISI 4.3 Level 2, minors 0–3"**.

Minor-2 vectors are signed with a published test key (`kesesuaian/vektor42.py`, `TEST_KEY`). It is public on
purpose: never trust it for anything.

## Implementations

| Implementation | Language | Claim |
| :--- | :--- | :--- |
| [`ref/kisi_ref.py`](ref/kisi_ref.py) | Python | Reference reader and writer: `check`, `verify`, `dump`, `tensor`, `value-root`. `--spek 4.3` reads minor 3 and `--spek 4.4` minor 4; without them, it is exactly the 4.2 reader |
| [bihaba-serve](https://github.com/boybarley/bihaba-serve) | C++/Metal | Independent second reader. KISI 4.4 Level 2, minors 0–4: kit 5 44/44 and kit 4 (as a 4.4 reader) 99/99 on Linux and macOS. Level 3 with the example models in `contoh/` passed, and Inkling 2 Mini from a `.kisi4` gives the same greedy tokens and engine state as from its MLX folder. The engine runs Qwen3.5 dense and MoE hybrid models, Qwen4 MoE and Inkling 2 |

4.3 became final when bihaba-serve passed kit 4 as an independent second reader, and 4.4 when it passed kit 5. To add your implementation, open
an issue or a pull request with your claim and the runner output.

## Measured results

Embedded system-prompt state on Qwen3.5-0.8B (4-bit, Apple M1 Max, system prompt of 868 tokens), measured by
bihaba-serve. The model weights are not part of this repository.

- **Through the server (main figure):** first token in **49 ms with the embedded state versus 288 ms without
  (5.85x, rounded 5.9x).** One HTTP request to `/v1/chat/completions` with `max_tokens` 1 and `temperature` 0, the
  first request after the server starts; includes HTTP, tokenisation and the chat template. One run. Comparison:
  the same prompt with one letter added at the front, so no prefix matches and the server runs a full prefill of
  891 tokens.
- **Engine only (controlled measurement):** 44.3 ms versus 268.2 ms (6.05x) with `bihaba-kisi --state-ttft`,
  median of 5 runs after one warm-up, `prefill_chunk` 2048 (the server setting). Loading the state takes 5.8 ms,
  2.3 % of the 252.7 ms prefill it replaces.
- **Exactness:** the embedded state followed by a user turn is bit-identical to a full prefill of the same prompt.

Limits of the claim: a server that is already running reuses the system prompt from a snapshot in RAM (about
0.4 ms), so the gain is on the first request after loading a model, after a restart, on another machine, or for a
new persona. These are single-machine figures from one implementation.

## Map

| Path | What it is |
| :--- | :--- |
| `spek/` | Specification texts (CC BY 4.0, see [`spek/LICENSE`](spek/LICENSE)) |
| `ref/kisi_ref.py` | Reference reader and writer |
| `ref/ed25519_ref.py` | Ed25519 (RFC 8032) used by the reference code for signatures |
| `ref/ksesi_ref.py` | KSESI003 session reader and writer |
| `kesesuaian/` | Conformance kits ("kesesuaian" is Indonesian for conformance); see [`kesesuaian/README.md`](kesesuaian/README.md) |
| `kesesuaian/vektor44/` | Kit 5 (spec 4.4.0): 44 vectors with `MANIFEST.json`, including the kit-4 overrides for a 4.4 reader |
| `kesesuaian/vektor43/` | Kit 4 (spec 4.3.0 … 4.3.4): 99 vectors with `MANIFEST.json` |
| `kesesuaian/vektor/` | Kit 3 (spec 4.2.0): 135 vectors, 15 valid and 120 invalid |
| `kesesuaian/vektor_sesi/` | 23 KSESI003 session vectors (rules E01 … E10) |
| `kesesuaian/jalankan.py`, `jalankan_sesi.py` | Runners: test any reader command against the kits |
| `kesesuaian/buat_vektor*.py`, `vektor42.py` | Builders: every vector rebuilds byte-identically on any machine |
| `kesesuaian/adaptor/periksa_c.c` | Example adaptor that wraps a C validator for the runner |
| `konverter/` | Prototype converters: Hugging Face safetensors → KISI (`kisi_konversi.py`), MLX checkpoints → KISI by byte copy (`mlx_ke_kisi.py`, `--profil 2` for 4.3, Qwen4 as profile family 3, Inkling 2 as profile family 4), RoPE scaling helpers (`rope_kisi.py`) and the writer-rule tests W01/W02 (`uji_aturan_43.py`). Comments and messages are in Indonesian |
| `contoh/` | Example models with random weights, float64 reference logits and state tests: `cek_logit.py`, `cek_state.py`; see [`contoh/README.md`](contoh/README.md) |
| `contoh/alat/` | numpy reference engine that recomputes the reference data of `contoh/` bit for bit (`hitung_ulang.py`) |
| `bukti/` | Evidence cited by spec 4.2 (section 5.6, Appendix A.3): MLX quantised weights are stored byte for byte and give the same f32 values (`mlx_ke_kisi_cek.py`, needs MLX; output in `mlx_ke_kisi_hasil.txt`); see [`bukti/README.md`](bukti/README.md) |
| `SHA256SUMS` | SHA-256 of every other file in the repository |

The reference code and the kits need Python 3 and the standard library only. numpy is used when present to speed
up dequantisation, and the converters and `contoh/alat/` need it.

## Proposing changes

Open an issue first. Say which text and section it touches, what you expect and what the text says now, and
attach a file or a short script that shows the case when you can.

- **Errors in the text** (ambiguity, a contradiction, a rule the kit does not test) are fixed in the current
  version and listed in its change appendix.
- **Format changes** go into the next minor version. A change is accepted with the reference reader updated, new
  conformance vectors that break exactly one rule each, the existing vectors left byte-identical, and an
  independent second reader passing the new kit before the text is called final. This is how 4.1, 4.2, 4.3 and
  4.4 were finalised.
- Pull requests are welcome for the reference code, the kits, the converters and the examples. Run both kits
  before you open one and keep the vectors byte-identical unless the change is about them.

By contributing you agree that text contributions are licensed under CC BY 4.0 and code and vectors under
Apache-2.0, as below.

## Citing

See [`CITATION.cff`](CITATION.cff). Cite the version you implement, for example "KISI model file format 4.4.0".

> Boy Barley (2026). *KISI model file format* (4.4.0). Zenodo. https://doi.org/10.5281/zenodo.25662249
>
> Earlier text: Boy Barley (2026). *KISI model file format* (4.3.4). Zenodo. https://doi.org/10.5281/zenodo.25401295
>
> Earlier text: Boy Barley (2026). *KISI model file format* (4.3.3). Zenodo. https://doi.org/10.5281/zenodo.25385822
>
> Earlier text: Boy Barley (2026). *KISI model file format* (4.3.2). Zenodo. https://doi.org/10.5281/zenodo.25334537

## License

- Specification text (`spek/`): Creative Commons Attribution 4.0 International (CC BY 4.0), see
  [`spek/LICENSE`](spek/LICENSE).
- Reference code, converters, conformance vectors, examples and evidence (`ref/`, `konverter/`, `kesesuaian/`,
  `contoh/`, `bukti/`):
  Apache License 2.0, see [`LICENSE`](LICENSE).
- Attribution and third-party notes: [`NOTICE`](NOTICE).

Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh.
