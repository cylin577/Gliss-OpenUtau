# Gliss for OpenUtau-Lunai

> **Alpha software:** Gliss v0.1.0-alpha.1 and this OpenUtau integration are still evolving. Expect rough edges, changing controls, and platform-specific issues. The DirectML package is experimental and its inference correctness is unverified.

Gliss generates expressive singing pitch contours with a 2D Musical RoPE Conformer, a 10 ms Conv-DiT flow-matching decoder, and a phrase-style VAE. This repository adds an **OpenUtau-Lunai batch-edit plugin** and a **local inference server** to the original Gliss engine and its UTAU/OpenUtau/Synthesizer V command-line tools.

## Features

- **Gliss: Compute Pitch** writes generated contours into OpenUtau-Lunai's editable PITD curve as one undoable edit.
- Chinese and Japanese lyrics, language auto-detection, style presets, seed, refinement, smoothing, tension, and guidance controls.
- Standalone server packages for Windows and Linux, x64 and ARM64; Python and PyTorch are bundled.
- CPU packages are smoke-tested against the real upstream checkpoint. An experimental Windows x64 DirectML package is also built.
- The original `.ust` to `.ust`, `.ustx`, `.svp`, and PBIR workflow remains available; see [the engine guide](docs/GLISS_ENGINE.md).

## Downloads

Get packages from [GitHub Releases](https://github.com/cylin577/Gliss-OpenUtau/releases). `<version>` is the release tag.

| Package file | Platform | Backend | Status |
| --- | --- | --- | --- |
| `gliss-server-<version>-windows-x64-cpu.zip` | Windows x64 | CPU | Supported |
| `gliss-server-<version>-windows-arm64-cpu.zip` | Windows ARM64 | CPU | Supported |
| `gliss-server-<version>-linux-x64-cpu.zip` | Linux x64 | CPU | Supported |
| `gliss-server-<version>-linux-arm64-cpu.zip` | Linux ARM64 | CPU | Supported |
| `gliss-server-<version>-windows-x64-directml.zip` | Windows x64 | DirectML | **Experimental; correctness unverified** |

Plugin-only packages contain `Gliss.ComputePitch/`, documentation, LICENSE, and NOTICE, without a server:

| Package file | Platform |
| --- | --- |
| `gliss-plugin-<version>-windows-x64.zip` | Windows x64 |
| `gliss-plugin-<version>-windows-arm64.zip` | Windows ARM64 |
| `gliss-plugin-<version>-linux-x64.zip` | Linux x64 |
| `gliss-plugin-<version>-linux-arm64.zip` | Linux ARM64 |

The managed plugin DLL is RID-neutral and identical across platforms; the four names exist for convenience.

**The checkpoint is separate and is not included in any ZIP.** Download [`gliss_v0.1.0_alpha1_v53.pt`](https://github.com/Lanhuace-Wan/Gliss/releases/download/v0.1.0-alpha.1/gliss_v0.1.0_alpha1_v53.pt) (124,661,896 bytes) from Lanhuace-Wan's upstream release. Its SHA-256 is:

```text
64e1502d59b9d1abe71a2b21ca6f0137ff0f2fa7c1d7af0d5fb48c415b28e081
```

There is **no prebuilt CUDA package**. CUDA users should follow the source installation below.

## Quick start

1. **Install [OpenUtau-Lunai](https://github.com/keirokeer/OpenUtau-lunai).** This plugin targets that fork, not an arbitrary OpenUtau build.
2. **Download and verify the checkpoint above.** On Linux, run `sha256sum gliss_v0.1.0_alpha1_v53.pt`. On Windows PowerShell, run `Get-FileHash .\gliss_v0.1.0_alpha1_v53.pt -Algorithm SHA256`. Compare the full value before starting the server.
3. **Unzip one matching server package.** Copy its `plugin/Gliss.ComputePitch` folder into OpenUtau-Lunai's `Plugins` directory:
   - Linux: `~/.local/share/OpenUtau-Lunai/Plugins/`
   - Windows installed: `Documents/OpenUtau-Lunai/Plugins/`
   - Portable: `OpenUtau-Lunai-Data/Plugins/`
4. **Start the server from the unzipped package root:**
   ```bash
   # Linux CPU
   ./gliss-server/gliss-server --ckpt /path/to/gliss_v0.1.0_alpha1_v53.pt --device cpu

   # Windows CPU (PowerShell)
   .\gliss-server\gliss-server.exe --ckpt C:\path\to\gliss_v0.1.0_alpha1_v53.pt --device cpu
   ```
   Wait for `Serving at http://127.0.0.1:8765`. Keep this process running while using the plugin.
5. **Generate pitch in Lunai:** select notes, then choose **Piano roll → Batch Edits → External → Gliss: Compute Pitch** and press **Run**. Non-contiguous selections and Ctrl+A are split into contiguous phrases, each inferred independently without cross-gap context. The result appears in PITD without replacing curves in gaps or on unselected notes; Ctrl+Z undoes the whole edit.

See [plugin installation, controls, API, and limitations](docs/OPENUTAU_PLUGIN.md) before using remote servers or selections across tempo changes.

## CUDA from source with uv

CUDA has no binary release because its PyTorch/CUDA dependency set is driver-specific. Install [Astral uv](https://docs.astral.sh/uv/), then clone and install:

```bash
git clone https://github.com/cylin577/Gliss-OpenUtau.git
cd Gliss-OpenUtau
uv venv --python 3.12 .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
uv pip install -r requirements.txt --torch-backend=cu128
python server/gliss_server.py --ckpt gliss_v0.1.0_alpha1_v53.pt --device cuda
```

`--torch-backend` is a **uv pip preview option**, and the accepted values depend on your uv version. `cu128` (CUDA 12.8) works on current and older uv builds; newer uv releases also accept newer backends such as `cu129`, `cu130` and `cu132`. Run `uv pip install --help` and check the listed values if `cu128` is rejected, or upgrade uv with `uv self update`. Pick the newest backend your NVIDIA driver supports. The server fails fast if explicit `--device cuda` is requested but CUDA is unavailable. `auto` selects CUDA when available and otherwise CPU.

## Experimental DirectML

DirectML is **Windows x64 only**. `torch-directml` is in maintenance mode and this package is pinned to torch 2.4.1 / torchvision 0.19.1. Gliss calls `F.scaled_dot_product_attention` in `src/gliss_v5_model.py` (lines 455 and 689), so **DirectML inference correctness is unverified**; CI checks packaging and startup help, not GPU inference.

Run it explicitly with:

```powershell
.\gliss-server\gliss-server.exe --ckpt C:\path\to\gliss_v0.1.0_alpha1_v53.pt --device directml
```

`auto` never selects DirectML. If DirectML fails or produces bad output, use the Windows x64 CPU package instead.

## Controls and HTTP API

The plugin exposes language, style preset, refinement steps (4–128), random seed, smoothing, optional tension (0.4–1.8), optional CFG guidance (0.5–4.0), and server URL. Defaults come from the detected language: `balanced` for Chinese and `ratio2` for Japanese.

The server provides:

- `GET /health` → `{"status":"ok","version":1,"workers":N}` where N is `--workers` (default 1).
- `POST /infer` → accepts version, language, preset, inference controls, and a Mode2 UST string; returns one 64-point contour and matching time grid per input note.
- Up to `--workers` inferences run in parallel on separate model instances; when all workers are busy, requests get `409 server_busy`. Errors use a structured `error.code` and `error.message` response.

## Server concurrency

`--workers N` (default 1) loads N independent copies of the model. Each inference takes the next worker round-robin and holds it until inference finishes, so up to N inferences run at the same time. Requests arriving when every worker is busy wait up to 1 second, then receive `409 server_busy`. `--workers 1` serializes inference (the previous behavior) and pins PyTorch to one thread with `torch.set_num_threads(1)`. Each worker holds a full checkpoint copy, so memory scales with N — pick N to match your CPU cores and RAM, e.g. `--device cpu --workers 2` on a multicore machine.

The full request schema and all caveats are in [docs/OPENUTAU_PLUGIN.md](docs/OPENUTAU_PLUGIN.md).

## Development and documentation

- [OpenUtau plugin guide](docs/OPENUTAU_PLUGIN.md)
- [Local and CI builds](docs/BUILD.md)
- [Original Gliss architecture, CLI, presets, and metrics](docs/GLISS_ENGINE.md)
- [Third-party credits and notices](NOTICE.md)

Run the checkpoint-free unit tests with `python -m unittest discover -s tests -v`.

## Credits

- **cylin577** — OpenUtau-Lunai plugin, inference-server integration, and standalone packaging.
- **Lanhuace-Wan** — original [Gliss](https://github.com/Lanhuace-Wan/Gliss), model architecture, and checkpoint.
- **OpenUtau contributors** — [OpenUtau](https://github.com/stakira/OpenUtau).
- **keirokeer** — the [OpenUtau-Lunai fork](https://github.com/keirokeer/OpenUtau-lunai) used as the plugin host.

## License

The repository is released under the [MIT License](LICENSE), retaining the original Lanhuace-Wan copyright notice. Third-party projects and the separately downloaded checkpoint remain under their respective terms; see [NOTICE.md](NOTICE.md).
