# Gliss engine, CLI, presets, and verification

> **Alpha pre-release:** `v0.1.0-alpha.1` is the first public alpha of Gliss, powered by the `gliss-v5.3-beta1-clean-10ms` neural pitch engine. Core model quality and multi-host compilers passed the original on-disk Tier-0 verification across 26 Chinese/Japanese benchmarks, while CLI flags, preset names, and project layout may still evolve before v1.0.

**Gliss** is a neural singing pitch-contour generator based on **2D Musical RoPE Conformer + 10 ms Physical-Frame Conv-DiT Flow Matching (OT-CFM) + 16D Phrase Style VAE**. Given a plain UTAU `.ust` score, it generates expressive, in-tune singing pitch curves and compiles them through the unified **PBIR-v1** intermediate representation into:

- **UTAU Mode2 (`.ust`)** — Mandarin CVVC (`cvv_chinese` and `tieba_cvvc`) and Japanese VCV/CV Mode2, with legacy Mode1 tags stripped.
- **OpenUtau (`.ustx`)** — selectable `pure_mode2` editable control points or `pure_pitd` lossless native cosine carrier plus residual curve.
- **Synthesizer V Studio (`.svp`)** — linear-mode `pitchDelta` (±1200 cents), VCV prefix stripping, breath-exit filtering, and phoneset metadata.

For the interactive OpenUtau-Lunai plugin, use [OPENUTAU_PLUGIN.md](OPENUTAU_PLUGIN.md). This page retains the original engine and command-line guide.

## Architecture overview (Gliss v5.3)

```text
Input .ust
  └─> Phonology & Prosody Engine (`src/zh_phonology.py`)
        • Mandarin Tone 1..4 + Neutral + Contextual Tone-3 / 一·不 Sandhi
        • Cross-lingual Onset (32) / Rhyme (40) + Japanese Kana/Loanword/ー parser
        • Song-wide Metric Beat-Phase & Breath-Phrase Topology
  └─> GlissV5Model (`src/gliss_v5_model.py`, 31.13M params)
        • 6-Layer 2D Musical-RoPE Conformer Note Encoder
        • 16D Variational Phrase Style Latent `z_style` (Free-Bits KL)
        • Voiced-Only Soft-Boundary Length Regulator -> 10ms (100 Hz) physical timeline
        • 6-Layer Tri-Scale Conv-DiT (50ms / 170ms / 330ms) OT-CFM Flow Decoder
        • 4-Way REST Isolation (cosine carrier, voiced-only boundary_smooth,
          NaN-safe voiced-key FrameRoPEAttention + dw_vib_long masking, per-step ODE masking)
  └─> Continuous 10ms Song-Space Soft Regularizer (`src/pbir.py`)
        • Carrier-relative single-pass guard -> sub-3c cross-note seams
  └─> PBIR-v1 Multi-Host Compilers (`src/pbir.py`, `src/pbir_compilers.py`)
        • .ust (Mode2 / ZH CVVC) | .ustx (`pure_mode2` / `pure_pitd`) | .svp (linear)
```

## Installation

```bash
git clone https://github.com/cylin577/Gliss-OpenUtau.git
cd Gliss-OpenUtau
python -m pip install -r requirements.txt
```

For an isolated CUDA installation with uv, follow [README.md](../README.md#cuda-from-source-with-uv). Download the pretrained `Gliss v5.3` checkpoint (`gliss_v0.1.0_alpha1_v53.pt`, approximately 119 MiB) from the [upstream GitHub Release](https://github.com/Lanhuace-Wan/Gliss/releases/tag/v0.1.0-alpha.1).

## Quickstart: `gliss_infer.py`

### Mandarin Chinese `.ust`

This exports CVVC `.ust`, Tieba `.ust`, selectable `.ustx`, `.svp`, and `.pbir.json` outputs:

```bash
# Export BOTH pure_mode2 and pure_pitd .ustx files (default)
python gliss_infer.py \
  --input your_zh_song.ust \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang zh \
  --preset balanced \
  --ustx-mode both \
  --out-dir ./gliss_out/zh_song

# Optional: supply Hanzi lyrics (.txt) for exact Mandarin tone & sandhi conditioning
python gliss_infer.py \
  --input your_zh_song.ust \
  --hanzi your_zh_lyrics.txt \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang zh \
  --ustx-mode pure_mode2
```

### Japanese VCV/CV `.ust`

```bash
# Export pure Mode2 editable .ustx
python gliss_infer.py \
  --input your_ja_song.ust \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang ja \
  --preset ratio2 \
  --ustx-mode pure_mode2 \
  --out-dir ./gliss_out/ja_song

# Or export 0.00c-lossless pure pitd .ustx
python gliss_infer.py \
  --input your_ja_song.ust \
  --ckpt gliss_v0.1.0_alpha1_v53.pt \
  --lang ja \
  --preset ratio2 \
  --ustx-mode pure_pitd \
  --out-dir ./gliss_out/ja_song
```

### Recompile an existing PBIR-v1 file

```bash
python src/pbir_compilers.py --in-pbir song.pbir.json --out-ustx song_mode2.ustx --ustx-mode pure_mode2
python src/pbir_compilers.py --in-pbir song.pbir.json --out-ustx song_pitd.ustx --ustx-mode pure_pitd
python src/pbir_compilers.py --in-pbir song.pbir.json --out-svp song.svp
```

### OpenUtau `.ustx` mode guide

| `--ustx-mode` | Output file | Representation | Best for |
| --- | --- | --- | --- |
| `pure_mode2` | `*_mode2.ustx` | Clean Mode2 control points only (`curves: []`) | Manual pitch editing and fine-tuning |
| `pure_pitd` | `*_pure_pitd.ustx` | Smooth native cosine carrier + 5-tick residual `pitd` | Exact 0.00-cent lossless playback of neural contours |
| `both` (default) | Both files | Generates both side by side | A/B comparison |

The original compiler guarantees include `curves: []` and zero `pitd` for pure Mode2, accurate `snap_first` without `;y0` overwrites, and continuous 5-tick residual PITD for lossless mode.

### Style presets

- **Chinese (`--lang zh`)**: `balanced` (default), `rich_ornament`, `gentle_lyric`.
- **Japanese (`--lang ja`)**: `ratio1` (human-dominant), `ratio2` (default, balanced tri-source), `ratio3` (studio Mode2 craft), `ratio4` (SV-human hybrid), `ratio5` (SV neural vibrato).

## Original Tier-0 verification metrics (Gliss v5.3, Ep 5 Best EMA)

- **Validation:** `val_composite_score = 0.17931`, `val_loss = 0.32937`, standalone ODE sustain intonation median error **1.4 cents**, onset ornament rate **65.6%**, body plunge below -70 cents **4.4%**.
- **On-disk roundtrip audit:** **26 / 26 PASS** across Chinese and Japanese full-song benchmarks: zero legacy Mode1 tags, invalid `jw/qw/xw` CVVC aliases, stripped `[VC]` PBY, OpenUtau `snap_first` `;y0` overwrites, or snapped `breath_exit` notes; 100% linear-mode `.svp` outputs had stripped VCV prefixes.

| Benchmark track (representative preset) | Seam jump P95 | Mode2 rtRMSE | Native vibrato | Sustain center | `pure_pitd` P99 5-tick step | On-disk audit |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Chinese Ballad A (`1_balanced`) | 1.62c | 6.62c | 67.9% | 4.99c | 28.0c | PASS |
| Chinese Glissando B (`1_balanced`) | 2.53c | 6.98c | 84.4% | 3.09c | 33.0c | PASS |
| Chinese Toneless Pinyin Long (`1_balanced`) | 2.44c | 7.85c | 87.9% | 4.24c | 43.0c | PASS |
| Japanese Pop A (`ratio2`) | 0.46c | 6.51c | 37.0% | 1.92c | 27.0c | PASS |
| Japanese Low-Range VCV Long (`ratio2`, 31 breath exits, 48s rest) | 7.91c | 6.98c | 25.0% | 2.49c | 36.0c | PASS |

These are the original upstream metrics, not a new benchmark of the OpenUtau plugin or DirectML backend.

## Repository structure

```text
Gliss-OpenUtau/
├── gliss_infer.py               # One-command CLI for .ust -> .ust / .ustx / .svp / .pbir.json
├── requirements.txt             # Core Python dependencies
├── plugin/Gliss.ComputePitch/   # OpenUtau-Lunai batch-edit plugin
├── server/gliss_server.py       # Local HTTP inference server
├── packaging/gliss_server.spec  # Shared onedir PyInstaller build
├── tests/                       # HTTP unit tests and frozen-server smoke test
├── LICENSE                      # MIT License
└── src/
    ├── gliss_v5_model.py        # 10ms Conv-DiT Flow Matching + Style VAE architecture
    ├── infer_gliss_v5.py        # Breath-phrase chunking, song-level inference & Tier-0 audit
    ├── pbir.py                  # PBIR-v1 IR, regularizer, Mode2 & ZH CVVC compiler
    ├── pbir_compilers.py        # OpenUtau .ustx & SynthV .svp compilers
    ├── zh_phonology.py          # Mandarin tone/sandhi & Japanese Kana/Romaji engine
    ├── ust_pitch_injector.py    # UTAU Mode2 serializer & sanitizer
    ├── train_gliss_v5_1_bold.py # Training pipeline (set GLISS_WORK_ROOT)
    ├── gliss_model.py           # Shared interval encoding & prosody target helpers
    ├── confluence_engine.py     # Optional upstream prosody confluence utilities
    ├── infer_gliss_ust.py       # Legacy contour utilities used by confluence_engine
    ├── extract_gliss_corpus.py  # Corpus feature extractor
    └── pitch_decomposer.py      # Acoustic F0 & dataset parser utilities
```

## License and data

Released under the [MIT License](../LICENSE). Third-party vocal corpora and song `.ust` test scores are not redistributed. See [NOTICE.md](../NOTICE.md) for credits and runtime-project links.
