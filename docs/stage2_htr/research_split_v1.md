# Stage 2 Real-Manuscript Research Split (`research_v1`)

Locked on **3 December 2026** over the **2,005 verified Old Nepali manuscript lines across 108 manuscripts** (`data/verified_manuscript_lines/manifest.csv`, SHA-256 `0b26c0ee...`).

- **Configuration:** [`configs/manuscripts/research_split_v1.json`](../../configs/manuscripts/research_split_v1.json) (`sha256: f368df57...`)
- **Generator & auditor:** [`src/manuscripts/build_research_splits.py`](../../src/manuscripts/build_research_splits.py)
- **Local generated outputs:** `data/verified_manuscript_lines/splits/research_v1/` (reproducible with `python -m src.manuscripts.build_research_splits`)

## Split Summary

| Split / Slice | Lines | Share | Manuscripts | Archival Groups | Code Points | `>2,560 px` @ `h=96` | Stride-8 CTC Fails |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`train`** | **1,447** | 72.2% | 73 | 41 | 76,797 | 16 | 0 |
| **`val`** | **249** | 12.4% | 15 | 11 | 12,324 | 0 | 0 |
| **`test`** (all held-out) | **309** | 15.4% | 20 | 12 | 14,302 | 0 | 0 |
| `test_unexposed` (excl. `LD_0001_0001`) | **294** | 14.7% | 19 | 11 | 13,465 | 0 | 0 |
| `pilot_test_23` (pilot compatibility slice) | **23** | 1.1% | 3 | 2 | 1,196 | 0 | 0 |

### Archive Family Distribution

| Archive Family | `train` | `val` | `test` | `test_unexposed` |
| --- | ---: | ---: | ---: | ---: |
| `DNA` (National Archives letters/decrees) | 422 | 113 | 105 | 105 |
| `K` (Deeds, reports, royal orders) | 316 | 62 | 55 | 55 |
| `EAP760` (Gayālāl Family Papers) | 228 | 16 | 78 | 78 |
| `Archive_ELP` (`E`, `L`, `LD`, `PD`, `PN`) | 268 | 38 | 32 | 17 |
| `CISAPANI` (Cisāpānī Gaḍhī *dhaddā* register) | 152 | 0 | 0 | 0 |
| `MUSTANG` (*Kingdom of Lo*) | 48 | 12 | 8 | 8 |
| `AN102` (*Ancient Nepal* No. 102) | 1 | 0 | 22 | 22 |
| `Tsum` (Tsum Valley deeds/receipts) | 12 | 0 | 9 | 9 |
| `JOSHI` (Joshi Family Decree) | 0 | 8 | 0 | 0 |

## Grouping & Anti-Leakage Design

All 108 manuscripts are partitioned into **64 archival/hand groups** (`17` multi-document archival/correspondence/scribe clusters + `47` independent singleton manuscripts). Every group resides strictly inside one split:

- **Same clerical register / hand:** All 13 `CISAPANI_*` entries (`cisapani_dhadda_register`, 152 lines, sharing verbatim clerk certification lines) are kept together in `train`.
- **Same author / correspondence series:** Lokaramaṇa Upādhyāya (`DNA_0001_0068`, `0002_0016`, `0002_0109`, `0005_0028`), Candraśekhara Upādhyāya (`DNA_0002_0054`, `0085`, `0111`), Jagatsera Khatrī Chetrī (`DNA_0003_0047`, `0004_0009`), Vīrajaṅga Sāha (`K_0188_0057`, `K_0281_0041`), `E_1448_0044`/`0046`, `L_0922_0002`/`0003`, `L_1200_0009A/B/C/G/I`, `L_1200_0010`/`0029`, `MUSTANG_MHR_229`/`230`.
- **Same microfilm / local village / dossier series:** `K_0348` Kulamāna Girī deeds (shared scribe Jīvarāja Pādhyā), `K_0282` Bādikoṭ deeds (`0004`–`0006`), `K_0282` Khairā deeds (`0008`–`0010`), `EAP760/1/2` court dossier (`train`) strictly separated from `EAP760/1/3` private letters (`test`).
- **Pilot compatibility & external exposure:** All 4 pilot-train manuscripts remain in `train`, pilot-val (`PD_0002_0001`) remains in `val`, and all 3 pilot-test manuscripts (`LD_0001_0001`, `Tsum_0001_0009`/`0010`) remain in `test`. Because `LD_0001_0001` (Royal Land Grant, VS 1889) is documented in Sarawgi et al. (2025) Figure 1, `test_unexposed.csv` (**294 lines across 19 independent manuscripts**) serves as the primary leak-free held-out evaluation benchmark alongside `test.csv` and `pilot_test_23.csv`.

## Audit Findings (`audit_report.json`)

1. **Zero leakage invariants (all `true`):**
   - `group_disjoint_across_splits`: `true`
   - `document_disjoint_across_splits`: `true`
   - `crop_sha256_disjoint_across_splits`: `true`
   - `pilot_split_leakage_free`: `true`
   - Cross-split identical normalized lines (`>= 15` chars): **`0`**
   - `MANTRA-Synth100k` overlap across all 100,000 synthetic lines: **`0` exact matches**, **`0` normalized (`>= 8` char) matches**, and only **`4`** 24-char prefix hits — all from the stock Shah royal *praśasti* invocation (`स्वस्तिश्रीगिरिराजचक्रचूडामणिनरनारायणेत्यादि...`).
2. **Unicode & Unified Stage 2 Charset (`charset_stage2_unified.json`):**
   - **0** non-NFC lines across all 2,005 real lines.
   - **103-character unified vocabulary** (`104` classes incl. `<BLANK>`): `97` `MANTRA-Synth100k` characters + `6` real diplomatic characters (`•` U+2022 [813], `∙` U+2219 [614], `ZWJ` U+200D [63], `|` U+007C [14], `x` U+0078 [3], `\` U+005C [2]).
   - **0** unseen characters in `val` or `test` relative to `train` (`100%` real-character coverage in `train`).
3. **Diplomatic mark coverage in `test_unexposed`:** `21` *daṇḍa* (`।`), `88` `•`, `137` `∙`, `918` *virāma* (`्`), `162` ZWNJ, and `5` ZWJ.
4. **PP-OCRv6 Small Width & CTC Feasibility (`h=96`, `16+16` side padding, stride `8`):**
   - **`0`** stride-8 CTC length failures across all 2,005 lines.
   - **`0`** lines exceed 2,560 px in `val` or `test`. The **16** ultra-wide lines exceeding 2,560 px at `h=96` (`14` in `DNA_0010_0117`, `1` in `K_0297_0047`, `1` in `CISAPANI_04_MU477`) are all in `train`; Stage 2 training configs should either raise `max_width` or explicitly account for these 16 training crops.

## Locked Output Fingerprints (`SHA-256`)

| Artifact (`data/verified_manuscript_lines/splits/research_v1/`) | SHA-256 |
| --- | --- |
| `split_manifest.csv` | `b397da53b48731d636e0ac2686bea49a34123575dde5aa8c5c9496b51607a422` |
| `train.csv` | `5471f0a5bb1ef9e1a54af1636187d108c9a587ddafc780d80426ab0a83525ec5` |
| `val.csv` | `b02a1d70865ede8ab696addfaddbcd67756ba21fdf8d7ed6bf0313d65449f2bc` |
| `test.csv` | `1ec27812f27aa3c94bfa43aa9b62d442c8ae60030a399fb64ab32e4f3b707248` |
| `test_unexposed.csv` | `007ad1d68fecc38281892c9b444d3724ca17571a459d48d87eb36f5bc1d0c789` |
| `pilot_test_23.csv` | `37572fcff2673bfc80401385f360bdc5a3d6d60b5edd7b472f70a76045eb667d` |
| `document_groups.csv` | `21e11e6cb6f17d78a7f567c0564c6ed37ba14c7eaa4db21427ca63c0af7338d8` |
| `charset_stage2_unified.json` | `d18ab88238ed282e777e36f992e925ebff35e473b98fe47536e85eb528953e22` |
