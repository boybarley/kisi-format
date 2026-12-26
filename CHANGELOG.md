# Changelog

Dates are 2026. Full change lists are in each text's change appendix.

## KISI 4.4.0 — final, 27 Dec

Archived on Zenodo: https://doi.org/10.5281/zenodo.25662249

- New minor 4 (`spek/KISI-FORMAT-4.4.md`, a delta over 4.3.4): QPACK float modes nvfp4, mxfp4 and mxfp8 (values
  equal to `mx.dequantize` bit for bit, section 7), nvfp4 global scales, affine 1-bit, layer kind 7 and profile
  family 4 for Inkling 2 (`inkling2_loop`). The block drafter in the Inkling 2 checkpoint is not part of 4.4.
  Writer recommendation, not a rule: tensors of 16 KiB or more on a 16 KiB boundary, so an engine can map them
  without copying.
- A valid minor 0 … 3 file is valid under 4.4 with the same contents and values.
- Kit version 5 (`kesesuaian/vektor44/`, `buat_vektor44.py`): 44 vectors, 4 valid and 40 invalid, plus three
  kit-4 verdicts that change for a 4.4 reader. Kits 3 and 4 are unchanged.
- `ref/kisi_ref.py --spek 4.4`: kit 5 44/44, Level 2 4/4; kit 4 as a 4.4 reader 99/99, Level 2 21/21.
- Second reader: bihaba-serve (C++) passes the same on Linux and macOS. Level 3: Inkling 2 Mini 4-bit from a
  `.kisi4` gives 64 of 64 greedy tokens equal to its MLX folder on four prompts, with the engine state after every
  visit byte-identical, decode within 1.2 % and loading 0.2 s instead of 2.2 s without copying weights.
- `konverter/mlx_ke_kisi.py` 0.5.2: Inkling 2 to profile family 4 by byte copy, the drafter dropped and recorded in
  the provenance card; tensors of 16 KiB or more aligned to 16 KiB for every family; `processor_config.json`
  accepted as the image settings file.

## Converter, 19 Dec (no specification change)

- `konverter/mlx_ke_kisi.py`: with the vision tower kept, `preprocessor_config.json` and
  `video_preprocessor_config.json` are embedded too (section 17), so an engine can run image input from the file
  alone. The provenance card note says so.

## KISI 4.3.4 — final, 19 Dec

- Rule H06 relaxed for files read as minor 3: `heads` need not divide `dim` (new section 12). The head size is the
  profile's `head_dim`; Qwen3.5-27B has `dim` 5120 and 24 heads of 256 and could not be written before. Minor 0 … 2
  keep the 4.2 rule. Every 4.3.3 file stays valid with the same values; a 4.3.3 reader rejects the new files (H06).
- `ref/kisi_ref.py` follows the new rule. Kit version 4 gains `v3_heads_not_dividing_dim` (valid) and `n3_H06_1`
  (minor 2: H06): 99 vectors, the other 97 byte-identical. Kit 3 unchanged.

## KISI 4.3.3 — final, 18 Dec

- Profile family 3 (`qwen_moe_hybrid`) is frozen: new section 11 fixes field meanings and the mapping from
  Hugging Face configs, fixes the n-gram hash seed at 1234, and makes the tensor names normative (replacing the
  informative 4.2 Appendix A.3). The two layout questions of its draft were closed from the checkpoint headers (11.4).
- New writer rules W03 (seed) and W04 (names and n-gram table shapes). No reader rule, rule ID, file layout or kit
  vector changes.
- `konverter/mlx_ke_kisi.py`: Qwen4 MoE (`qwen4_moe*`) as family 3, from the bihaba-convert change, with W03, W04
  (missing, extra and wrongly shaped family 3 tensors refused), `output_gate` 0 for SiLU, and `hc_count` 1 refused.

## KISI 4.3.2 — final, 18 Dec

- Revision 2 of 4.3.0, for publication: wording only. Working names of internal test packages and notes are
  replaced by the folder `contoh/` of this repository; the second reader is named only as an implementation, in
  the status line and in section 9. Long lines are wrapped at 120 columns.
- No rule, rule ID, file layout, kit vector or reader behaviour changes: a 4.3.0 reader is a 4.3.2 reader.
- KSESI-003: status "draft, published for comment"; wording only.

## Repository — first public release, 18 Dec 2026

- Published as `kisi-format` with spec 4.3.2. The texts of 4.3.0 and 4.3.1 are not published separately; their
  changes are listed in Appendix D of 4.3.2.
- New `contoh/`: two example models with random weights, float64 reference logits and the embedded-state test
  S03 (`cek_logit.py`, `cek_state.py`), and `contoh/alat/`, the numpy engine that recomputes that data bit for
  bit (`hitung_ulang.py`).
- New `bukti/`: the MLX quantisation check that spec 4.2 section 5.6 cites (`mlx_ke_kisi_cek.py` and its output).
- New `CITATION.cff` and `SHA256SUMS`.

## KISI 4.3.1 — final, 17 Dec

- Revision 1 of 4.3.0. Section 9: the S03 test needs a bit change that moves `cek[0]` by more than 0.05 · *R*, and
  the test material carries the correct `cek`. Level 3 state results of bihaba-serve (Metal) on the example models
  in `contoh/` added to the conformance note.
- No rule, rule ID, file layout, kit vector or reader behaviour changes: a 4.3.0 reader is a 4.3.1 reader. Kit
  version 4 and `ref/kisi_ref.py` are unchanged.

## KISI 4.3.0 — final, 17 Dec

- Format minor 3: architecture profile version 2 (RoPE type and scaling such as YaRN, linear and mrope; EOS list;
  sampling defaults; MTP layer count), strict JSON in minor-3 provenance cards and self-tests (rules J01 … J03),
  `value_root` (a model identity over its values, independent of shards and byte layout), embedded state
  `state.<name>.*`, MTP and vision tensor names.
- Text: `spek/KISI-FORMAT-4.3.md`, a delta over 4.2.0.
- Reference reader: `ref/kisi_ref.py --spek 4.3`.
- Conformance kit version 4: 97 vectors (19 valid, 78 invalid). Kit 3 runs unchanged under 4.3 with `--override`.
- Final after bihaba-serve (C++) passed kit 4 on Linux and macOS: "KISI 4.3 Level 2, minors 0–3".
- Converters: `--profil 2` writes minor-3 files with a version 2 profile.

## KISI 4.2.0 — final

- Format minor 2: per-tensor SHA-256 and one root hash, optional Ed25519 signature, embedded original files,
  self-test, QPACK (MLX-compatible 2 … 8-bit quantisation), shards, `compat_minor` forward compatibility.
- Conformance kit version 3: 135 vectors (15 valid, 120 invalid), 58 rules.

## KSESI003 1.0 — draft

- Session format for KISI models: token history, fixed-size recurrent state and attention key/value rows.
  23 session vectors.

## KISI 4.1.0

- First English normative text, rule identifiers for every mechanical check, first conformance kit.
  Replaced by 4.2.0; its text is not part of this repository.
