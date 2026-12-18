# KISI Format Specification 4.3.4 (delta over 4.2.0)

Status of this revision: **final 4.3.4, 19 Dec 2026, approved by Boy.** It relaxes one reader rule: in a file read
as minor 3, `heads` need not divide `dim` (section 12), so models whose attention width differs from `dim`, such as
Qwen3.5-27B, can be written. Every file valid under 4.3.3 stays valid with the same values. A 4.3.3 reader rejects
the newly allowed files with H06; a 4.3.4 reader accepts them. Kit version 4 gains two vectors.

Status of 4.3.3: **final, 18 Dec 2026, approved by Boy.** It freezes profile family 3 and fixes its
field meanings and tensor names (section 11). It changes no reader rule, rule ID, file layout or kit vector: a
4.3.2 reader is a 4.3.3 reader. It adds writer rules W03 and W04. The layout questions of its draft were closed
before approval (section 11.4).

Status of 4.3.2: **final, 18 Dec 2026, approved by Boy.** Revision 2 of the final 4.3.0 text, for
publication: it changes wording only. Revision 1 (4.3.1, 17 Dec 2026) reworded the S03 test of section 9 after the
Level 3 results with the example models in `contoh/`, and added those results to the conformance note. No rule, rule
ID, file layout, kit vector or reader behaviour changes in either revision: a 4.3.0 reader is a 4.3.2 reader.
Changes are listed at the end of Appendix D.

Status of 4.3.0: **final, 17 Dec 2026.** Boy approved the five open points of section 10 on 16 Dec 2026, with two
clarifications from the second reader (writer rules W01 and W02), and on 16 Dec 2026 froze the text for
implementation. On 17 Dec 2026 Boy accepted the fixes A1 … A6 found by the second reader while implementing it (section
10, points 6 … 12), and on the same day had the five points the second reader raised on that text
applied (points 13 … 17), then two decisions on the result (points 18 and 19). On 17 Dec 2026 the independent
second reader (bihaba-serve, C++, section 9) passed kit version 4 (97 vectors and Level 2) on Linux and macOS with no
open finding on the text, as for 4.1 and 4.2, so 4.3 is final (conformance in section 9).
Container `KISI0004`, `format_minor` 0, 1, 2 and 3.
Text license: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Reference code and test vectors: Apache-2.0.
Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh.

This document lists only what changes from `KISI-FORMAT-4.2.md`. Everything else in 4.2 applies unchanged; read the
two together.

Minor 3 makes a KISI file describe the model's mathematics by itself. In 4.2, a model with scaled RoPE (YaRN,
linear) needed `config.json` inside the file to be run correctly, and the EOS list and sampling defaults lived only
in `generation_config.json`. Minor 3 puts them in the profile (version 2), makes the JSON sections strict, and adds a
`value_root` that identifies a model by its values, independent of shards, cards and byte layout.

Backward compatibility: a valid minor 0, 1 or 2 file is valid under 4.3 with the same contents and the same values.
A 4.3 reader runs the whole 4.2 kit (section 9 below).

Reference implementation: `ref/kisi_ref.py --spek 4.3` (`Kisi(path, reader_minor=3)`); without `--spek 4.3` the
same file is exactly the 4.2 reader. Writers: `konverter/kisi_konversi.py --profil 2` and
`konverter/mlx_ke_kisi.py --profil 2`.

## 1. Versioning (amends 2.1, 2.2, 2.4)

- Minor 3 is defined here. A 4.3 reader implements minors 0 … 3.
- Minor 3 has the same section slots (11 in use, slots 11 … 15 zero), the same dtypes (codes 0 … 8) and the same
  layer kinds as minor 2. Everything minor 2 allows, minor 3 allows.
- Writers SHOULD still use the lowest minor that can hold the file. Profile version 2 and the strict JSON rules
  require minor 3 (or a later minor read as minor 3).
- A file with a version 2 profile MUST NOT have a `compat_minor` that a 4.2 reader accepts (that is, 2) (rule R02):
  a 4.2 reader would compute wrong RoPE or stop at the wrong token without the new fields, so it must not open the
  file. A later minor with `compat_minor` 3 is read as minor 3 by a 4.3 reader and may carry a version 2 profile.

## 2. Header (amends 4.4, 4.5, rules H04 and H07)

- Minor 3 uses the minor 2 header. `compat_minor` (offset 488) is 0, or *m* with 2 ≤ *m* < 3, that is 0 or 2.
- In a minor 3 file read natively: header padding 0, `flags` (380) 0, `pad` (420) 0 and bytes 492 … 16383 are 0.
- H04 for a 4.3 reader: `format_minor` ≤ 3, or 2 ≤ `compat_minor` ≤ 3 for a later minor (4.5 unchanged).
- Shard headers (18) carry `format_minor` 3.

## 3. Profile version 2 (amends section 11; rules R02 and R05)

Families 1, 2 and 3 MAY use `version` 2 in a file read as minor 3. The size stays 256 bytes (families 1, 2) or 512 bytes
(family 3). Every version 1 field and rule (R03, R04) stays. Version 2 adds one 112-byte common block:

- families 1 and 2: at profile offset **120** (right after the version 1 fields);
- family 3: at profile offset **256** (offsets 128 … 251 hold the family 3 extension).

All other bytes up to the end of the profile MUST be 0 (R02).

| Block offset | Profile offset (fam. 1/2) | Field | Type | Meaning |
| ---: | ---: | :--- | :--- | :--- |
| 0 | 120 | `rope_type` | u32 | 0 default, 1 linear, 2 YaRN |
| 4 | 124 | `rope_factor` | f32 | scaling factor; 1.0 for default |
| 8 | 128 | `yarn_beta_fast` | f32 | YaRN only, else 0 |
| 12 | 132 | `yarn_beta_slow` | f32 | YaRN only, else 0 |
| 16 | 136 | `yarn_attn_factor` | f32 | YaRN only, else 0: the **effective** factor (from the config, or `0.1·ln(factor) + 1`) |
| 20 | 140 | `rope_orig_ctx` | u32 | YaRN only, else 0: `original_max_position_embeddings` |
| 24 | 144 | `mrope_section` | 3 × u32 | all 0, or summing to `rot_dim / 2` |
| 36 | 156 | `mrope_interleaved` | u32 | 0 or 1; 0 when there is no mrope_section |
| 40 | 160 | `n_eos` | u32 | 0 … 8 |
| 44 | 164 | `eos_ids` | 8 × u32 | first `n_eos` used, rest 0 |
| 76 | 196 | `temperature`, `top_p`, `min_p`, `repetition_penalty`, `presence_penalty` | 5 × f32 | sampling defaults; NaN = unset |
| 96 | 216 | `top_k` | u32 | 0 = unset |
| 100 | 220 | `mtp_layers` | u32 | number of MTP layers: the indices `mtp.layers.<i>.` are exactly 0 … `mtp_layers` − 1 |
| 104 | 224 | `mtp_dedicated_emb` | u32 | 0 or 1 |
| 108 | 228 | `rope_flags` | u32 | bit 0 = YaRN `truncate` (default on); other bits 0 |

Rule R05 (all must hold):

1. `rope_type` ∈ {0, 1, 2}.
   - 0: `rope_factor` has the bit pattern of 1.0 (0x3F800000); the four YaRN fields and `rope_flags` have bit
     pattern 0.
   - 1: `rope_factor` finite and > 0; the YaRN fields and `rope_flags` have bit pattern 0.
   - 2: `rope_factor`, both betas and `yarn_attn_factor` finite and > 0; `rope_orig_ctx` > 0; only bit 0 of
     `rope_flags` may be set.
2. `mrope_section` all 0 with `mrope_interleaved` 0, or its sum equals `rot_dim / 2` with `mrope_interleaved` 0 or 1.
   Family 3: equal to `mrope0 … mrope2` of the extension.
3. `n_eos` ≤ 8; the used ids are distinct and < `vocab`; unused slots are 0. With `n_eos` ≥ 1, `eos_ids[0]` equals
   the version 1 `eos_id`; with `n_eos` 0, `eos_id` is 0xFFFFFFFF.
4. Sampling: an unset value is the f32 bit pattern **0x7FC00000** and no other NaN (so that equal models give equal
   bytes and equal `value_root`). Set values are finite with `temperature` ≥ 0, 0 < `top_p` ≤ 1, 0 ≤ `min_p` ≤ 1,
   `repetition_penalty` > 0, `presence_penalty` any. `top_k` ≤ `vocab`.
5. `mtp_layers` is matched against layer indices, not against a tensor count. Every tensor name that starts with
   `mtp.layers.` continues with a canonical decimal index (no sign, no leading zero, at most 9 digits) and a dot,
   and the set of those indices is exactly {0, …, `mtp_layers` − 1}. `mtp_layers` 0 means the file holds no
   tensor named `mtp.*` at all, so a head with `mtp.fc.weight` but no `mtp.layers.<i>.*` is invalid.
   `mtp_layers` ≤ 256. `mtp_dedicated_emb` is 0 or 1, and 0 when `mtp_layers` is 0.

Wherever this section says a field "is 0", the field's 4 bytes are 0. For an f32 field this rejects −0.0
(`0x80000000`), as R05.4 already fixes the single unset NaN pattern.

The Level 2 output of the version 2 fields is defined in Appendix A.7.

Meaning (normative):

- **RoPE.** `rope.inv_freq` keeps its 4.2 meaning: the **base** frequencies `1 / theta^(2i/rot_dim)` (A.2), for
  every `rope_type`. An engine computes the effective frequencies from the profile. The normative formula is
  `konverter/rope_kisi.py`, which matches transformers 5.27.1 bit for bit (checked in 8 of 8 cases).
  YaRN multiplies cos and sin by `yarn_attn_factor`. A conforming engine gets the same effective frequencies from
  the profile as from the original `config.json`; this was checked bit for bit, also for a factor (2.7) and a beta
  (28.3) that f32 cannot hold exactly and with `truncate` off.
- **mrope.** For text-only input the three position streams are equal, so mrope gives the same result as plain
  RoPE. The fields are carried for models with vision positions. A converter MUST NOT write an mrope_section that
  breaks rule 2 (some configs inherit one from another model size). Rule **W02** (writers): "A writer MAY drop an
  mrope_section that does not match rot_dim, recording this in the provenance card, only when the file carries no
  vision tensors. When the file carries vision tensors (`visual.*`), a mismatching mrope_section MUST make the
  writer fail, because it determines image positions." The reference converters record a dropped value as
  `profile_v2.mrope_dropped`.
- **EOS.** Generation stops at any of `eos_ids`. Converters take the config's `eos_token_id` first (it stays
  `eos_id`), then the ids of `generation_config.json`, without duplicates.
- **Sampling defaults** are the model author's recommendation. They change nothing in the model's values; an
  engine or user may override them. With `do_sample: false` in `generation_config.json` converters leave them unset.
- **MTP.** Tensor names in Appendix A.4 below. Rule **W01** (writers): "When `mtp_layers` > 0, the indices *i* of
  tensors named `mtp.layers.<i>.…` MUST be exactly 0 … `mtp_layers` − 1. When `mtp_layers` is 0, the file MUST
  NOT contain tensors named `mtp.*`. Writers MUST derive `mtp_layers` from the tensors actually present, not from
  the source configuration; a source whose configuration declares MTP layers whose weights are missing is written
  with `mtp_layers` 0 and a note in the provenance card." This covers most mlx_lm conversions, which drop the MTP
  head; the reference converters record the configured value as `profile_v2.mtp_layers`. A reader enforces the
  file side of W01 through R05.5.

R02 for a 4.3 reader: a known family is 256 or 512 bytes, `version` 1 (any minor) or 2 (a file read as minor 3:
minor 3, or a later minor with `compat_minor` 3), a version 2 profile never with `compat_minor` 2, and every byte
outside the used ranges is 0. A version 2 profile in a minor 0 … 2 file, or in a file with `compat_minor` 2, breaks
R02. A minor 4 file with `compat_minor` 3 and a version 2 profile is valid.

R02 (size, version, `compat_minor` and bytes outside the used ranges) is checked before R05, so a profile that
breaks both is reported as R02.

## 4. Strict JSON (amends sections 9 and 19; rules J01 … J03)

In a file read as minor 3 or later, the provenance card (section 9) and the self-test (section 19) MUST be strict
JSON. Minor 0 … 2 files keep the 4.2 rules, so old files stay valid. Embedded files (section 17) are not affected:
`config.json` and friends are copied byte for byte from their source and often contain `null`.

| ID | Rule |
| :--- | :--- |
| J01 | no byte order mark; valid UTF-8; no `NaN`, `Infinity` or `-Infinity`; no number, integer or not, whose value as an IEEE-754 double is infinite (`1e999`, `-1e999`, a 400-digit integer); no repeated key in any object; no string with an unpaired surrogate escape (`"\ud800"`) |
| J02 | no `null` anywhere |
| J03 | integer fields are JSON integers: in the self-test `version`, every id in `ids`, `input_ids`, `greedy_ids` and the first element of every `top` pair; `1.0`, `2e0` and `true` are rejected |

A reader checks a card or self-test of a minor 3 file in this order:

1. **J01, raw part** (needs no parser, so it applies to malformed text too): byte order mark, invalid UTF-8,
   `NaN` / `Infinity` / `-Infinity` outside strings, numbers (integer or not) whose value as an IEEE-754 double is
   infinite, unpaired surrogate escapes.
2. **Syntax** (4.2 rule): P01 for the card, V01 for the self-test.
3. **J01, repeated keys** (needs the parsed object).
4. **J02** (`null`), then **J03** (integer fields).
5. Self-test: an object with version 1 (V01, kept from 4.2), then the content rules P02/V02.

A file that breaks rules at several steps is reported with the first step's rule.

## 5. `value_root` (new section 20)

`value_root` identifies the model by what it computes, not by how its bytes are laid out. Two files with the same
`value_root` hold the same tensors with the same values and the same profile, whatever their shards, card,
self-test, signature, tokenizer section or payload order.

```
value_root = SHA-256( "KISI-VALUE-ROOT-1\0"                                (18 bytes)
                      || all bytes of the profile section (nothing if there is none)
                      || if the file has a profile section of family 1, 2 or 3 with version 1, and embeds "config.json":
                           "config.json\0" || SHA-256 of config.json       (RoPE scaling lived there before 4.3)
                      || for each tensor in ascending order of its UTF-8 name, except names starting "state.":
                           u16 name length, name,
                           u8 dtype length, dtype name in ASCII,
                           u8 qbits, u16 qgroup, i32 layer,                (0, 0 for non-QPACK tensors)
                           u8 ndim, ndim × u64 dims,
                           32-byte SHA-256 of the tensor's bytes )
```

A file without a profile section, or with a profile of any other family (opaque to this reader), does not add
`config.json`. A later minor that defines a new family states its own rule; it cannot change the value_root of
files this reader accepts.

All integers little-endian, no padding. The tensor SHA-256 is the one in `tensor_ext` when the file has digests;
otherwise it is computed. A verifying reader (D03) checks it first. `state.*` tensors are left out because embedded
state binds itself to `value_root` (section 6). The card, self-test, signature and tokenizer are left out because
the root hash (section 15) already binds the file; `value_root` binds the model.

A 4.3 reader adds `"value_root"` (lowercase hex) to its Level 2 output. Checked properties: the same
model whole and in 6 shards has the same `value_root`; copies that differ only in the card have
the same `value_root`; two models with equal weights and different RoPE have different ones. Profile version 1 and
version 2 files of the same model differ, because the profile bytes differ.

KSESI (informative until KSESI-004): a session header SHOULD carry the model's `value_root` next to its root hash,
and a reader accepts the session when either matches. A session with a different `value_root` is rejected.

## 6. Embedded state: `state.<name>.*` (new Appendix A.5, normative for files that use it)

A file MAY carry precomputed prompt state (for example a system prompt). All its tensors are at layer −1 and are
named `state.<name>.<part>`, with `<name>` matching `[a-z0-9_]{1,32}`. A state covers `t` prompt tokens, t ≥ 2:

| Tensor | Dtype | Shape | Content |
| :--- | :--- | :--- | :--- |
| `state.<n>.ids` | I32 | [t] | prompt tokens, template tokens included; t ≥ 2 |
| `state.<n>.pos` | I32 | [1] | t − 1: the state covers `ids[0 … t − 2]` |
| `state.<n>.delta.L<i>` | F32 | as KSESI `delta_state` | per DeltaNet layer |
| `state.<n>.konv.L<i>` | F32, F16 or BF16 | as KSESI `conv_state` | per DeltaNet layer |
| `state.<n>.k.L<i>`, `state.<n>.v.L<i>` | each F32, F16 or BF16 | [t − 1, kv_heads, head_dim] | per attention layer |
| `state.<n>.cek_ids`, `state.<n>.cek` | I32, F32 | [8] | top-8 logits after processing `ids[t − 1]` on top of the state |

`delta` is F32. Each `konv`, `k` and `v` part is F32, F16 or BF16 on its own: parts of one state may differ in
dtype. As in KSESI-003, the DeltaNet memory is multiplied by the decay gate on every token, so rounding it would
add up over the prompt. KSESI-003 also requires F32 or F64 for `conv_state`; 4.3 allows F16 and BF16 for `konv` on
purpose, because it holds only the last `conv_k` − 1 inputs and is never multiplied again. Aligning KSESI on this
point is left to KSESI-004.
The per-layer parts follow the layer kinds of the `layers` section: kinds 2 (delta) and 5 (qdelta) have
`delta.L<i>` and `konv.L<i>`; kinds 3 (attention) and 6 (qattn) have `k.L<i>` and `v.L<i>`. A file with a layer of
any other kind cannot carry state (S01).

`state.<name>.*` holds the state after the first t − 1 tokens of `ids` (`pos` = t − 1). A reader that uses the
state processes `ids[t − 1]` itself and compares its top-8 logits with `cek`: bit-identical when the state was
written by the same engine with the same path and precision (class 1), within the cross-engine tolerance otherwise
(class 3). On a mismatch the reader recomputes from `ids` and does not use the state.

Class 3 tolerance (normative). `cek_ids` lists the reference top 8 ids in descending order of `cek`. Let *z* be the
engine's logits after processing `ids[t − 1]` on top of the state and *R* = max(*z*) − min(*z*) over the whole
vocabulary: the engine's own range at that position, because the file carries only the top 8 reference logits.
`cek` passes class 3 when all three hold:

1. for every *k* in 0 … 7: |*z*[`cek_ids[k]`] − `cek[k]`| ≤ 0.05 · *R*;
2. for every *j* < *k* with *z*[`cek_ids[j]`] < *z*[`cek_ids[k]`] (an order differing from `cek_ids`):
   `cek[j]` − `cek[k]` ≤ 0.01 · *R* (a near-tie pair);
3. the engine's top-1 (argmax of *z*) is `cek_ids[0]`, or a `cek_ids[k]` with `cek[0]` − `cek[k]` ≤ 0.01 · *R*.

Ids outside `cek_ids` are not compared, except that the engine's top-1 must be one of `cek_ids` (rule 3). Taking
*R* from the engine does not let a wrong engine pass by widening its own range: rule 1 compares with the absolute
values in `cek`, so an engine whose logits are scaled up fails rule 1, and the bound moves only by that scale error
itself. The
numbers are those of the half-precision profile of `cek_logit.py --profil setengah` (5 % of the range, near-tie 1 %
of the range), so there is no new threshold; that tool takes the range from the reference logits of the whole
vocabulary, which a state does not carry.

The card holds a `state` object: per name, the engine that made it, its precision (dtypes and accumulation, for
example "kv f16, accumulate f32") and the model's `value_root`. An engine MUST reject a state whose `value_root` is
not the file's, MUST check that `ids` is a prefix of the prompt before using it, and MAY use a state whose precision
differs from its own when `cek` passes class 3 (otherwise it recomputes from `ids`). Engines that do not know
`state.*` ignore it (unknown names are valid since 4.2).

| ID | Rule (per state name, checked in this order) |
| :--- | :--- |
| S01 | the state's tensors break the table above: a part missing or unknown, a dtype, shape or layer other than listed (shapes from the profile as in KSESI-003 section 3, so a file without a profile of family 1, 2 or 3 cannot carry state), `pos` ≠ t − 1, or t < 2 |
| S02 | the card has no `state` entry for the name, or the entry's `value_root` is not the file's: it is compared as an exact string with the file's `value_root` in lowercase hex (64 characters), so uppercase hex or a value that is not a string is S02 |

S01 and S02 reject the state, not the file: the file stays valid (Level 1 accepts it, `valid: true` in the kit), in
line with engines that do not know `state.*` and ignore it. A 4.3 reader adds
`"states": {"<name>": "ok" | "S01" | "S02"}` to its Level 2 output, one entry per name, for a file of any minor
(0 … 3) that has `state.*` tensors, as it adds `value_root` for every minor. The key is left out when the file has
no `state.*` tensor, so the Level 2 output of files without state does not change.

S03 is not a reader rule, because a reader does not run the model. It is a Level 3 engine test, like the self-test:
load the state, process `ids[t − 1]`, compare with `cek`. When `cek` does not pass its class, the state is not used
and the engine recomputes from `ids`; the file stays valid.

## 7. MTP and vision names (new Appendices A.4 and A.6)

- A.4 **MTP.** Hugging Face names without the model prefix, at layer −1: `mtp.fc.weight`, `mtp.layers.0.…`,
  `mtp.norm.weight`, …; quantised matrices are QPACK with `NAME.scales` / `NAME.biases`. Norms follow the main
  model's `norm_plus_one` convention. The profile's `mtp_layers` and `mtp_dedicated_emb` (version 2) say how many
  layers there are (indices `mtp.layers.0.` … `mtp.layers.<mtp_layers − 1>.`, rule R05.5) and whether they have
  their own embeddings.
- A.6 **Vision** (informative). `visual.*`: source names without the model prefix (`vision_tower.*` and
  `model.visual.*` become `visual.*`), layer −1, source bytes, quantised matrices as QPACK. A tensor with more than
  four dimensions is stored flat `[d0, rest]` and its original shape is listed in the card under `visi.reshaped`.

## 8. Rule table (amends section 13)

| ID | 4.3 change |
| :--- | :--- |
| H04 | a 4.3 reader: `format_minor` ≤ 3, or 2 ≤ `compat_minor` ≤ 3 |
| H06 | 4.3.4: in a file read as minor 3, `heads` ≥ 1 without the 4.2 condition that it divides `dim`; minor 0 … 2 unchanged (section 12) |
| H07 | minor 3 read natively: `flags`, `pad` and bytes 492 … 16383 are 0, `compat_minor` is 0 or 2 |
| H10 | minor 3: slots 11 … 15 are 0 (unchanged count of 11 slots) |
| T04 | minor 3: dtype codes 0 … 8 (as minor 2) |
| R02 | profile version 2 only in a file read as minor 3 and never with compat_minor 2; bytes outside the used ranges 0; checked before R05 |
| R05 | new: profile version 2 fields (section 3) |
| J01 | new: strict JSON syntax, including numbers that are infinite as a double (section 4) |
| J02 | new: no null (section 4) |
| J03 | new: integer fields are integers (section 4) |
| S01 | new: embedded state with a wrong part, dtype (`delta` not F32), shape or layer, a layer kind other than 2, 3, 5 or 6, `pos` ≠ t − 1, or t < 2; rejects the state, not the file (section 6) |
| S02 | new: embedded state not bound to the file's `value_root` by the card (exact lowercase hex); rejects the state, not the file (section 6) |
| W01 | new, writers: `mtp_layers` from the MTP layer indices actually written (section 3) |
| W02 | new, writers: mrope_section dropped only without `visual.*`; with vision tensors the writer fails (section 3) |
| W03 | new in 4.3.3, writers: family 3 with `ngram_size` > 0 only from a source whose n-gram seed is 1234 (section 11.2) |
| W04 | new in 4.3.3, writers: family 3 tensor names and n-gram table shapes complete, no `n1`, `n2`, `norm_akhir` when `hc_count` > 0 (section 11.3) |

## 9. Conformance (amends section 14)

- Kit version 4: `kesesuaian/vektor43/`, 99 vectors (20 valid, 79 invalid), built by `buat_vektor43.py`
  byte-identically on every machine. Twelve of them (2 valid, 10 invalid) test the MTP layer indices of R05.5.
  Level 2 compares the whole output, including the version 2 profile keys of Appendix A.7, `value_root` and
  `states`.
- The rebuild of 17 Dec 2026 adds 17 vectors and leaves the other 76 byte-identical: A2 (`v3_unknown_family_config`;
  `v3_signed` is the file without a profile), A3 (`n3_R02_5`), A4 (`n3_R05_36`), A5 (`n3_J01_10` … `n3_J01_16`,
  `n3_P01_1`, `n3_V01_2`) and section 6 (`v3_state_ok`, `v3_state_t1`, `v3_state_shape`, `v3_state_pos`,
  `v3_state_root`: valid files whose `states` are ok, S01 or S02).
- The second rebuild of 17 Dec 2026 (v3) adds 3 vectors and leaves the other 93 byte-identical:
  `v3_compat4_profile2` (minor 4, `compat_minor` 3, version 2 profile: valid, point 13), `n3_J01_17` (a 400-digit
  integer in the card, point 14) and `v3_state_minor2` (a minor 2 file with state: `states` ok, point 15).
- The third rebuild (v4) adds `v3_state_delta_f16` (a `delta` part in F16: `states` S01, file valid, point 18) and
  leaves the other 96 byte-identical.
- The rebuild of 19 Dec 2026 (4.3.4) adds `v3_heads_not_dividing_dim` (minor 3, `dim` 64 with 3 heads: valid) and
  `n3_H06_1` (the same at minor 2: H06) and leaves the other 97 byte-identical. Kit 3 is unchanged: its vector with
  `heads` not dividing `dim` is a minor 0 file and stays invalid.
- S03 is tested at Level 3 with the example models in `contoh/`, not in `MANIFEST.json`: a persona whose `cek[0]` has
  one bit changed that moves it by more than 0.05 · *R* (the state is not used, and the answer equals a prefill from
  `ids`), and a persona of another precision that passes class 3. A change smaller than 0.05 · *R*, such as a low
  mantissa bit, is rejected only in class 1 and still passes class 3, so it does not test the rejection path of another
  engine. The example changes the sign bit of `cek[0]` (a change of 1.21 · *R*).
- The test material carries the correct `cek` of the persona whose `cek` was changed (`cek_berkas` in
  `contoh/emas/state_persona_a/MANIFEST.json`, read by `cek_state.py --cek-acuan`), so the path where the state is used
  can be tested on that persona without a second model file.
- Writer rules W01 and W02 (MTP from layer indices, mrope with vision) are tested by `konverter/uji_aturan_43.py`
  (11 cases).
- A 4.3 reader also runs the 4.2 kit (`vektor/`, kit 3, unchanged) with
  `jalankan.py vektor --override vektor43/MANIFEST.json`. Under 4.3, `n2_H04_1` (a plain minor 3 file) becomes valid
  and `v2_compat3` becomes invalid (H07: a minor 3 file is read natively); seven other vectors are still rejected,
  by a different rule; valid dumps gain `value_root`. `buat_vektor43.py` refuses to build if any other kit 3
  vector changes its verdict.
- A reader claims, for example, "KISI 4.3 Level 2, minors 0–3".
- Conformance when 4.3 became final (17 Dec 2026): the bihaba-serve reader (C++) claims "KISI 4.3 Level 2, minors
  0–3". Kit 4: 97/97, Level 2 19/19, rule IDs 78/78, on Linux and on macOS (SHA-256 through CommonCrypto, same
  results). Kit 3 under 4.3 (with `--override`) and as a 4.2 reader: pass, Level 2 15/15. The reference reader
  `ref/kisi_ref.py --spek 4.3` gives the same results. The Bihaba engine using that reader stays identical to its
  qwen35 engine in greedy, speculative and sampled decoding, at the same decode speed (+0.0 %).
- Level 3 state with the example models in `contoh/` (17 Dec 2026, informative): the bihaba-kisi engine (Metal, f16
  activations, f16 KV and konv buffers, f32 DeltaNet memory, f32 accumulation) gives `states` ok for both personas and
  none for the file without state, logits within the half-precision profile from the version 2 profile alone (0.16 % of
  the range, the same bits with and without `config.json`), rejects the persona with the changed `cek` (1.21 · *R*) and
  recomputes from `ids`, passes class 3 on the other persona (0.07 % of *R*), teacher forcing (at most 0.21 % of the
  range) and 64 greedy tokens equal to the reference on both personas. Loading its own state and continuing with a
  user turn is bit-identical to its own prefill of the whole prompt (class 1), on a 2-layer model.

## 10. Decided points (approved by Boy, 16 Dec 2026)

1. `n_eos` = 0 is allowed when the model has no EOS (`eos_id` 0xFFFFFFFF). An earlier draft said 1 … 8.
2. Strict JSON only for minor 3 files, so valid 4.2 files stay valid.
3. One NaN bit pattern (0x7FC00000) for "unset", so equal models give equal bytes.
4. `mtp_layers` is matched against the layer indices `mtp.layers.<i>.`, exactly 0 … `mtp_layers` − 1, not against
   a tensor count; `mtp_layers` 0 means no `mtp.*` tensors. A checkpoint whose MTP tensors were dropped is written
   with 0, not with the config value (clarification from the second reader).
5. An mrope_section that does not fit `rot_dim` may be dropped, with a note on the card, only when the file carries
   no `visual.*` tensors; with vision tensors the converter refuses, because mrope sets the image positions
   (clarification from the second reader). Seen in the mini MoE config, which inherits [11, 11, 10] while `rot_dim` is
   32.

Fixes found by the second reader while implementing the text (accepted by Boy, 17 Dec 2026):

6. A1: the Level 2 output of profile version 2 is written down as Appendix A.7 (normative), as the reference reader
   and kit already had it.
7. A2: `value_root` adds `config.json` only for a profile of family 1, 2 or 3 with version 1 (section 5). Before, the
   text said "profile version < 2", which also took in opaque profiles of unknown families.
8. A3: a version 2 profile with `compat_minor` 2 breaks R02 (sections 1 and 3, rule table; worded as in point 13).
   The header alone is valid (H07 allows `compat_minor` 2); what is wrong is its combination with the profile.
9. A4: "is 0" in R05 means the 4 bytes are 0, so −0.0 is rejected; `rope_factor` 1.0 is its bit pattern (section 3).
10. A5: the five-step order of section 4 replaces "Readers check J01 … J03 before P02 and V01/V02". The `version`
    check of the self-test stays V01 (the 4.2 ID does not move) and sits in step 5.
11. A6: embedded state holds t − 1 tokens and `cek` is checked after the engine processes `ids[t − 1]` (section 6):
    the table changed (k/v [t − 1, kv_heads, head_dim], `pos` = t − 1, t ≥ 2), a state of another precision may be
    used when `cek` passes class 3 (replacing "MAY use it only when its precision equals the engine's"), and the
    class 3 tolerance refers to KSESI-003 with the near-tie rule. The proposal's n is written t, as in the table.
12. Rule IDs for embedded state: S01 and S02 reject the state, not the file; the Level 2 output gains `states`, left
    out for files without state. S03 is a Level 3 engine test, not a reader rule.

Points from the second reader on this text (kit 4 of 93 vectors passed; applied at Boy's request, 17 Dec 2026):

13. R02 is worded as "a file with a version 2 profile MUST NOT have a `compat_minor` that a 4.2 reader accepts (that
    is, 2)". A later minor with `compat_minor` 3 may carry a version 2 profile (`v3_compat4_profile2`). The
    reference reader already behaved this way.
14. J01: "no number, integer or not, whose value as an IEEE-754 double is infinite"; a 400-digit integer is J01
    (`n3_J01_17`).
15. Embedded state (section 6): each part is F32, F16 or BF16 on its own (`delta` F32 only, point 18); layer kinds
    2 and 5 carry delta/konv, 3 and 6 carry k/v, other kinds give S01; the card's `value_root` is compared as an exact
    lowercase hex string; `states` is output for files of every minor that carry `state.*` (`v3_state_minor2`).
16. The class 3 tolerance of `cek` is written out (section 6): 5 % and 1 % of the engine's own logit range at that
    position, with the numbers of the half-precision profile and no new tensor.
17. R02 is checked before R05 (section 3); `n3_R02_2`, which also breaks R05, stays as it is.

Decisions on the result (the second reader passed kit 4 of 96 vectors; applied 17 Dec 2026):

18. Embedded `delta` state is F32 only, in line with KSESI-003 section 2.3 and E09 (`v3_state_delta_f16` gives S01).
    `konv`, `k` and `v` stay F32, F16 or BF16. For `konv` the difference from KSESI-003 (`conv_state` F32 or F64) is
    intended, and the alignment is noted for KSESI-004; KSESI-003 is not changed.
19. The class 3 range *R* stays the engine's own, without a reference-range tensor; section 6 says why this does not
    loosen the test for an engine with scaled logits. Condition 3 (the engine's top-1 is one of `cek_ids`) is
    confirmed by the second reader.

Not in 4.3 (decided order: MTP first, kernel layout last): kernel-ready layouts (a `layouts` section),
ternary as a QPACK mode for `besar_hemat`, KSESI-004 with `value_root`, and the "router locked" Level 3 test for
MoE.

## 11. Profile family 3 frozen (amends section 11 and Appendix A.3)

From 4.3.3, profile family 3 (`qwen_moe_hybrid`) is **frozen**. Its byte layout, its version 1 and version 2 forms
and rules R02 … R05 stay as in 4.2 section 11 and section 3 of this text. This section fixes what the fields mean,
which values are not in the profile, and the tensor names. It changes no reader rule and no kit vector: a 4.3.2
reader is a 4.3.3 reader. The sentence "provisional: may change until the first public model uses it" in 4.2
section 11 no longer applies.

### 11.1 Field meanings and the Hugging Face source

Keys are those of `text_config` in the source `config.json` (or the top level when there is none).

| Profile field | Source | Meaning |
|---|---|---|
| `num_experts`, `top_k` | `num_experts`, `num_experts_per_tok` | as the header (R04) |
| `moe_ffn`, `shared_ffn` | `moe_intermediate_size`, `shared_expert_intermediate_size` | `shared_ffn` 0: no shared expert |
| `norm_topk` | `norm_topk_prob` (absent: 1) | 1: the top-k router weights are renormalised to sum 1 |
| `hc_count`, `hc_lowrank` | `hc_count`, `hc_lowrank` | 0: no hyper-connections; otherwise `hc_count` ≥ 2 |
| `ple_dim`, `ple_conv_k` | `ple_embed_dim`, `ple_conv_kernel_size` | |
| `ngram_size`, `heads_per_ngram`, `ngram_vocab_base` | `ngram_size`, `heads_per_ngram`, `ngram_vocab_size_base` | 0: no n-gram embedding |
| `ix_heads`, `ix_kv_heads`, `ix_head_dim`, `ix_budget`, `ix_compress` | `indexer_n_heads`, `indexer_kv_heads`, `indexer_head_dim`, `indexer_budget`, `indexer_compress_ratio` | `ix_heads` 0: no indexer |
| `output_gate` | `output_gate_type`, or `hidden_act` when it is absent | activation of the gated RMSNorm on the DeltaNet output: 0 = SiLU, 1 = sigmoid. Any other activation cannot be written |
| `ple_layers` | `ple_layer_ids` | bit *i* is set when *i* + 1 is in `ple_layer_ids` (the ids count layers from 1) |
| `mrope0 … mrope2` | `rope_parameters.mrope_section` | as section 3 |

The n-gram embedding treats `eos_id` (family 1 layout; for a version 2 profile `eos0`, which is the same value) as
the segment separator. A source whose `eos_token_id` is a list gives its first element.

### 11.2 Values that are not in the profile

- **n-gram hash seed.** Every family 3 file with `ngram_size` > 0 computes with seed **1234**, the Hugging Face
  default. A converter MUST refuse a source whose `seed` is present and not 1234 (writer rule W03). Profile bytes
  252 … 255 stay zero (R02). A later minor may give them a meaning only in files that a 4.3 reader rejects, so the
  `value_root` of every file a 4.3 reader accepts keeps covering everything the model computes (section 5).
- `split_ngram_parts` and `make_ngram_vocab_size_divisible_by` describe how a Hugging Face checkpoint stores the
  n-gram table (section 11.3). They do not change what the model computes and are not stored.
- An embedded `config.json` (4.2 section 17) stays optional. Engines MUST NOT take a value that this section fixes
  from it.

### 11.3 Tensor names (normative for family 3; replaces 4.2 Appendix A.3)

Names keep the MLX module paths, so a conversion from MLX is a byte copy (`bukti/mlx_ke_kisi_cek.py`). D is `dim`,
H = `hc_count`, R = `hc_lowrank`, E = `num_experts`, G = (`ngram_size` − 1) · `heads_per_ngram`. A QPACK tensor has
companions `.scales` and `.biases` (4.2 section 5.6); shapes below are logical shapes.

Model level (layer −1): `emb`, `kepala` (absent when `tie` = 1), `rope.inv_freq`, as Appendix A.2. When H = 0:
`norm_akhir [D]`. When H > 0, `norm_akhir` is absent and the model has
`hyper_connection_mixer.hc_norm [H·D]`, `hyper_connection_mixer.input_mix_weight_down [R][H·D]` and
`hyper_connection_mixer.input_mix_weight_up [H·D][R]`.

Per layer *i*, every layer:

- DeltaNet (kind 5) and attention (kind 6) tensors as Appendix A.2. When H > 0, `Li.n1` and `Li.n2` are absent.
- Mixture of experts: `Li.mlp.gate [E][D]` (the router, BF16 or QPACK), `Li.mlp.switch_mlp.gate_proj [E][moe_ffn][D]`,
  `Li.mlp.switch_mlp.up_proj [E][moe_ffn][D]`, `Li.mlp.switch_mlp.down_proj [E][D][moe_ffn]`; when `shared_ffn` > 0
  also `Li.mlp.shared_expert.{gate,up}_proj [shared_ffn][D]`, `Li.mlp.shared_expert.down_proj [D][shared_ffn]` and
  `Li.mlp.shared_expert_gate [1][D]`. `Li.ffn_*` are absent.
- When H > 0, for *b* in `attn` and `mlp`: `Li.b_hyper_connection.hc_norm [H·D]`,
  `Li.b_hyper_connection.input_mix_weight_down [R + H][H·D]` and `Li.b_hyper_connection.input_mix_weight_up [H·D][R]`.
  Rows 0 … R − 1 of `input_mix_weight_down` are the down projection; rows R … R + H − 1 are the block injection
  weights (`block_inject_weight` in Hugging Face checkpoints), row R + *k* for stream *k*. The model-level
  `hyper_connection_mixer.input_mix_weight_down` has no injection rows.

Layer *i* with bit *i* of `ple_layers` set (only when `ngram_size` > 0):
`Li.ple.conv1d [H·D][ple_conv_k][1]`, `Li.ple.key_proj [H·D][ple_dim]`, `Li.ple.value_proj [D][ple_dim]`,
`Li.ple.norm_conv [H·D]`, `Li.ple.norm_key [H·D]`, `Li.ple.norm_query [H·D]`, and
`Li.ple.ple_embedding.ngram_embedding.j [V_j][ple_dim / G]` for *j* = 0 … G − 1. Head *j* of this layer has global
index *g* = *k* · G + *j*, where *k* counts the set bits of `ple_layers` below *i*; V_j is the (*g* + 1)-th prime
≥ `ngram_vocab_base`. A Hugging Face checkpoint stores the G heads of a layer as one table, in the order of
*j*, padded to a multiple of `make_ngram_vocab_size_divisible_by` and cut into `split_ngram_parts` shards; a
converter from it cuts that table at the head boundaries and drops the padding rows, which are never read.

Attention layer *i* (kind 6) when `ix_heads` > 0: `Li.self_attn.indexer.index_qk_proj [(ix_heads + ix_kv_heads) ·
ix_head_dim][D]`, `Li.self_attn.indexer.q_layernorm [ix_head_dim]`, `Li.self_attn.indexer.k_layernorm [ix_head_dim]`.

MTP (`mtp.*`) and vision (`visual.*`) tensors follow Appendices A.4 and A.6.

Writer rule W04: a family 3 file holds exactly the tensors of this section that its profile calls for, the
n-gram tables with exactly the shapes above, plus
`mtp.*`, `visual.*` and `state.*` tensors where those appendices allow them. A converter MUST refuse a source that
lacks one of them, or that has `input_layernorm`, `post_attention_layernorm` or a final `norm` when H > 0.

### 11.4 Layout questions closed on 18 Dec 2026

The draft of this revision left two layout questions open. Both were answered from the file headers of the MLX
4-bit checkpoint of Qwen4-35B-A3B (`hc_count` 4, `hc_lowrank` 256, `ngram_size` 3, `heads_per_ngram` 8,
`ngram_vocab_size_base` 10000000, `ple_embed_dim` 2048, `ple_layer_ids` [2]):

- O1, n-gram tables: layer 1 has 16 tables `ngram_embedding.0 … 15` of [10000019 … 10000339][128] rows and columns,
  the first 16 primes ≥ 10000000 in order, as section 11.3 computes them. `split_ngram_parts` (128) and the padding
  to a multiple of 512 do not appear.
- O2, hyper-connections: per-layer `input_mix_weight_down` [260][8192] with the injection rows last, and the mixer
  [256][8192] (section 11.3).

## 12. `heads` and `dim` (amends section 4, rule H06)

4.2 section 4 requires the header field `heads` to divide `dim`. That holds for models whose attention width
(`heads` · `head_dim`) equals `dim`, but not in general: Qwen3.5-27B has `dim` 5120 and 24 attention heads of
`head_dim` 256. The head size never comes from `dim` / `heads`; it is the profile field `head_dim`, and the tensor
shapes follow from it.

From 4.3.4, in a file read as minor 3 (natively, or as `compat_minor` 3 of a newer file), H06 requires only
`heads` ≥ 1 for this field; the other H06 ranges are unchanged. Files read as minor 0, 1 or 2 keep the 4.2 rule. A
writer that writes such a model writes minor 3. A 4.3.0 … 4.3.3 reader rejects these files with H06, a safe refusal:
no reader reads them with wrong values.

## Appendix A.7. Level 2 output for a version 2 profile (normative)

A 4.3 reader adds these keys to the `profile` object of its Level 2 output, after the version 1 keys. Values are
compared as JSON values; an f32 field is output as the number it holds (any decimal form that parses back to the
same f32 is equal).

| Key | Value |
| :--- | :--- |
| `rope_type` | string: `"default"`, `"linear"` or `"yarn"` |
| `rope_factor` | number |
| `yarn_beta_fast`, `yarn_beta_slow`, `yarn_attn_factor` | number; present only when `rope_type` is `"yarn"` |
| `rope_orig_ctx` | integer; present only when `rope_type` is `"yarn"` |
| `yarn_truncate` | integer 0 or 1 (bit 0 of `rope_flags`); present only when `rope_type` is `"yarn"`. `rope_flags` itself is not output |
| `mrope_section` | array of 3 integers (`[0, 0, 0]` when unused) |
| `mrope_interleaved` | integer 0 or 1 |
| `eos_ids` | array of the first `n_eos` ids only (`[]` when `n_eos` is 0); `n_eos` itself is not output |
| `temperature`, `top_p`, `min_p`, `repetition_penalty`, `presence_penalty` | number, or `null` when unset (bit pattern `0x7FC00000`) |
| `top_k`, `mtp_layers`, `mtp_dedicated_emb` | integer |

A family 3 profile also outputs its extension keys, including `mrope0`, `mrope1` and `mrope2`. These repeat
`mrope_section` on purpose: the extension keys keep their 4.2 form, so a 4.2 tool comparing them still matches.

`null` here is Level 2 output, not file content: J02 applies to the card and the self-test, not to reader output.

## Appendix D. Changes from 4.2.0

- Minor 3: profile version 2 (RoPE scaling, mrope, EOS list, sampling defaults, MTP), rules R05 and R02 extended.
- Strict JSON for the card and self-test of minor 3 files: rules J01 … J03.
- `value_root` (section 20) in Level 2 output.
- Embedded state convention `state.<name>.*`, MTP and vision names (appendices A.4 … A.6).
- H04, H07, H10, T04 extended to minor 3. Kit version 4 (`vektor43/`, 97 vectors); kit 3 unchanged.
- MTP layers are counted by index (R05.5). New writer rules W01 (MTP from the layer indices written) and W02 (no
  mrope drop with vision tensors).
- Fixes A1 … A6 (17 Dec 2026): Level 2 output of profile version 2 (Appendix A.7); `config.json` in `value_root`
  only for version 1 profiles of known families; R02 for a version 2 profile with `compat_minor` 2; "is 0" means
  bit pattern 0 in R05; the five-step check order of section 4; embedded state after t − 1 tokens with `cek` checked
  by the engine, and rules S01, S02 (Level 2 `states`) and the Level 3 test S03. Kit version 4 rebuilt: 93 vectors.
- Second reader's points 13 … 17 (17 Dec 2026): R02 worded as "not the `compat_minor` a 4.2 reader accepts (2)",
  J01 for any number infinite as a double, state dtypes per part, layer kinds and lowercase hex `value_root`,
  `states` for every minor, the class 3 tolerance written out, R02 before R05. Kit version 4 rebuilt: 96 vectors.
- Decisions 18 and 19: embedded `delta` state F32 only (konv's difference from KSESI-003 intended, alignment in
  KSESI-004); class 3 range from the engine, with the reason in section 6. Kit version 4 rebuilt: 97 vectors.
- Final on 17 Dec 2026, after the second reader passed kit version 4 (section 9).
- Revision 4.3.1 (17 Dec 2026, approved by Boy): section 9 says which bit change the S03 test needs (one that
  moves `cek[0]` by more than 0.05 · *R*) and that the test material carries the correct `cek`; the Level 3
  results with the example models are added to the conformance note. No rule, kit vector or reader behaviour changes.
- Revision 4.3.2 (18 Dec 2026, approved by Boy): wording for publication only. Working names of internal test packages
  and notes are replaced by the folder `contoh/` of this repository; the second reader is named only as an
  implementation, in the status line and in section 9. No rule, kit vector or reader behaviour changes.
- Revision 4.3.3 (18 Dec 2026, approved by Boy): profile family 3 is frozen (section 11). Field meanings and
  the source mapping (11.1), the n-gram hash seed fixed at 1234 and the values not stored (11.2), and normative
  tensor names that replace the informative 4.2 Appendix A.3 (11.3): no `n1`, `n2` or `norm_akhir` when `hc_count`
  > 0, `ple_layer_ids` counted from 1, router BF16 or QPACK. New writer rules W03 (seed) and W04 (names, n-gram
  table shapes). Layout questions closed from the Qwen4-35B-A3B headers (11.4). No reader rule, rule ID, file
  layout or kit vector changes.
- Revision 4.3.4 (19 Dec 2026, approved by Boy): H06 for minor 3 no longer requires `heads` to divide `dim`
  (section 12), found when converting Qwen3.5-27B. Kit version 4 rebuilt: 99 vectors, the other 97 byte-identical.
  No other rule, rule ID or file layout changes; every 4.3.3 file stays valid with the same values.
