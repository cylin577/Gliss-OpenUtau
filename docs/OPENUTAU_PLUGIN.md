# OpenUtau-Lunai plugin: Gliss: Compute Pitch

The plugin is a thin client. It sends selected notes as a Mode2 UST over HTTP and writes the returned contours into the project's PITD curve. Inference runs in the separate Gliss server, so the same plugin can use a local CPU server or a remote CUDA server without being rebuilt.

## Install a standalone package

Download a full server package or a plugin-only package from [Gliss-OpenUtau Releases](https://github.com/cylin577/Gliss-OpenUtau/releases):

- Full server CPU: `gliss-server-<version>-windows-x64-cpu.zip`, `gliss-server-<version>-windows-arm64-cpu.zip`, `gliss-server-<version>-linux-x64-cpu.zip`, or `gliss-server-<version>-linux-arm64-cpu.zip`
- Experimental full server: `gliss-server-<version>-windows-x64-directml.zip` (Windows x64 only; inference correctness unverified)
- Plugin only: `gliss-plugin-<version>-windows-x64.zip`, `gliss-plugin-<version>-windows-arm64.zip`, `gliss-plugin-<version>-linux-x64.zip`, or `gliss-plugin-<version>-linux-arm64.zip`

Each full server ZIP contains `gliss-server/`, `plugin/Gliss.ComputePitch/`, documentation, LICENSE, and NOTICE. Each plugin-only ZIP contains `Gliss.ComputePitch/` with the plugin, documentation, LICENSE, and NOTICE, but no server. The managed plugin DLL is RID-neutral and identical across the four plugin-only names; the platform names exist only for convenience.

No ZIP contains the checkpoint. A full server or separate source installation still needs the [upstream checkpoint](https://github.com/Lanhuace-Wan/Gliss/releases/download/v0.1.0-alpha.1/gliss_v0.1.0_alpha1_v53.pt); verify SHA-256 `64e1502d59b9d1abe71a2b21ca6f0137ff0f2fa7c1d7af0d5fb48c415b28e081` before use.

Copy the whole `Gliss.ComputePitch` directory from a plugin-only ZIP, or `plugin/Gliss.ComputePitch` from a full server ZIP, into the host's `Plugins` folder:

| OpenUtau-Lunai installation | Plugin parent directory |
| --- | --- |
| Linux | `~/.local/share/OpenUtau-Lunai/Plugins/` |
| Windows installed | `Documents/OpenUtau-Lunai/Plugins/` |
| Windows portable | `OpenUtau-Lunai-Data/Plugins/` |

The plugin's runtime files are `Gliss.ComputePitch.dll`, `.deps.json`, `.runtimeconfig.json`, and `.pdb`; plugin-only ZIPs also include documentation and license files. The directory deliberately does not bundle Avalonia or `OpenUtau.Core.dll`: the host supplies those, and a private copy would break type identity. Lunai discovers batch edits recursively; no manifest is needed. Restart Lunai after copying the plugin if it was open.

## Start the server

From the unzipped package root:

```bash
# Linux CPU
./gliss-server/gliss-server --ckpt /path/to/gliss_v0.1.0_alpha1_v53.pt --device cpu

# Windows CPU (PowerShell)
.\gliss-server\gliss-server.exe --ckpt C:\path\to\gliss_v0.1.0_alpha1_v53.pt --device cpu

# Windows x64 experimental DirectML (PowerShell)
.\gliss-server\gliss-server.exe --ckpt C:\path\to\gliss_v0.1.0_alpha1_v53.pt --device directml
```

For a CUDA installation, use the source setup in [README.md](../README.md#cuda-from-source-with-uv). No CUDA binary is published.

Flags:

- `--ckpt` (required): path to the Gliss v5 checkpoint.
- `--device`: `auto` (default), `cpu`, `cuda`, or `directml`. `auto` chooses CUDA when available, otherwise CPU; it never chooses DirectML. Explicit `cuda` fails fast when unavailable. Explicit `directml` lazily imports torch-directml and reports an install hint when missing.
- `--workers`: default `1` (minimum 1). Loads this many independent model instances and runs inferences in parallel, round-robin across workers. When every worker is busy, new requests wait up to 1 second and then receive `409 server_busy`. Each worker holds a full copy of the checkpoint, so memory scales with `--workers`.
- `--host`: default `127.0.0.1`.
- `--port`: default `8765`.

The checkpoint loads once per worker and stays in memory. `Serving at http://...` means the server is ready. `curl http://127.0.0.1:8765/health` should return `{"status":"ok","version":1,"workers":1}`.

DirectML is maintenance-mode software pinned to torch 2.4.1 and torchvision 0.19.1. Gliss uses scaled dot-product attention, and DirectML correctness has not been verified. If it fails, switch to the CPU package.

## Use the plugin

1. Open a project in OpenUtau-Lunai.
2. Select one or more phrases; non-contiguous selections and Ctrl+A are supported. The selection is split at every gap into contiguous runs.
3. Choose **Piano roll → Batch Edits → External → Gliss: Compute Pitch** (also available from the selected-notes context menu).
4. Adjust the controls and press **Run**. Each run is inferred independently, without context from notes across a gap.
5. Returned pitch appears as PITD points. Existing PITD in gaps and on unselected notes is left untouched. The whole edit is one undo group named `gliss.compute_pitch`; Ctrl+Z removes it in one step. A failed response or note-count mismatch writes nothing.

After a successful run, settings are saved as `settings.json` inside the installed `Gliss.ComputePitch` plugin directory.

## Controls

| Control | Behavior |
| --- | --- |
| Language | Auto detect treats 3 or more kana as Japanese, otherwise Chinese. Select Chinese or Japanese explicitly if needed. |
| Style preset | Chinese: `balanced`, `rich_ornament`, `gentle_lyric`. Japanese: `ratio1` through `ratio5`. `(default)` selects `balanced` or `ratio2` after language detection. |
| Refinement steps | 4–128; 16 is the default. More steps are slower and can produce finer contours. |
| Random seed | Reusing the same seed, selection, and settings reproduces a take. |
| Smoothing | Smooth applies the 10 ms cross-note regularizer; Raw keeps unregularized model output. |
| Override tension | Optional 0.4–1.8 expressiveness override; unchecked uses the preset. |
| Override guidance (CFG) | Optional 0.5–4.0 score-guidance override; unchecked uses the preset. |
| Server | HTTP(S) base URL, default `http://127.0.0.1:8765`. A remote server must bind an accessible interface, such as `--host 0.0.0.0`. |

## HTTP API

### `GET /health`

Returns `{"status":"ok","version":1,"workers":N}` where N is the `--workers` count.

### `POST /infer`

Content-Type is `application/json`. Example request:

```json
{
  "version": 1,
  "lang": "auto",
  "preset": "balanced",
  "steps": 16,
  "seed": 42,
  "tension": null,
  "cfg": null,
  "regularize": "10ms_clean",
  "ust": "[#SETTING]\nTempo=120\n[#0]\nLyric=あ\nNoteNum=60\nLength=480\n[#TRACKEND]\n"
}
```

`version` is optional but must be 1 when present. `lang` is `auto`, `zh`, or `ja`; `regularize` is `10ms_clean` or `none`; `steps` is an integer from 4 to 128; tension and CFG accept null or their documented numeric ranges.

Success returns `version`, detected `lang`, effective `preset`, and `notes`. Each note contains `index`, `dur_ms`, `length_ticks`, `pitch_contour_64`, and `grid_tau_ms`. Singing notes have 64 contour values in 0.1-semitone units and 64 matching millisecond grid positions; rests and breath notes use null for both arrays.

Errors have the form `{"error":{"code":"...","message":"..."}}`:

- 400 `bad_request`
- 404 `not_found`
- 409 `server_busy` when all workers are busy (after waiting up to 1 second)
- 500 `infer_failed`

## Concurrency

`--workers N` starts N independent model instances. Each inference takes a free worker (round-robin) and holds it for the duration of inference, so up to N inferences run in parallel. Requests arriving while all workers are busy wait up to 1 second; if none frees up, they get `409 server_busy`.

`--workers 1` (the default) serializes inference exactly as before and pins PyTorch to one thread via `torch.set_num_threads(1)`. With `--workers > 1`, every worker is a full copy of the checkpoint, so RAM usage scales roughly linearly with N; pick N to match your CPU cores and memory budget.

The body limit is 8 MiB. The server accepts plain HTTP without authentication or encryption; do not expose it to the public internet.

## Limitations

- **Independent phrases.** Non-contiguous selections and Ctrl+A are split into contiguous runs. Each run is inferred independently with no cross-gap context; PITD in gaps and on unselected notes is not replaced.
- **PITD, not PITO.** The plugin writes normal editable PITD. Tracks routed to rendered PITO may not audibly use that curve; PITO is not written.
- **Tempo changes.** Only the BPM at the first note of each run enters its temporary UST. A run spanning tempo changes can develop millisecond timing and contour drift.
- **Selection context.** Unselected neighbors are not sent, so previous/next-note context is lost. Select a whole phrase for natural scoops and landings.
- **Short and silent notes.** Notes shorter than 20 ticks are skipped on writeback. Rests and breath notes receive no curve points.
- **DirectML.** Packaging is checked in CI, but real DirectML inference and numerical correctness are not.
- **Plugin GUI.** Automated checks build the C# project and test the server contract; they do not exercise the GUI in a live OpenUtau-Lunai session.

## Build from source

The default reference path is `plugin/Gliss.ComputePitch/refs/OpenUtau.Core.dll`, which is gitignored. Prefer an explicit portable property:

```bash
dotnet build plugin/Gliss.ComputePitch/Gliss.ComputePitch.csproj -c Release \
  -p:OpenUtauCorePath=/absolute/path/to/OpenUtau.Core.dll
```

If the DLL is missing, MSBuild stops with an error explaining this property. Copy the four plugin outputs from `plugin/Gliss.ComputePitch/bin/Release/net10.0/` into the install directory. See [BUILD.md](BUILD.md) for the pinned Lunai commit, backend dependency commands, and frozen-server builds.

Run checkpoint-free tests from the repository root:

```bash
python -m unittest discover -s tests -v
```
