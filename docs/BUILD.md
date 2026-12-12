# Building Gliss for OpenUtau-Lunai

## Prerequisites

- Python 3.12 and [Astral uv](https://docs.astral.sh/uv/)
- .NET SDK 10.0 for the plugin
- PyInstaller 6.22.3 and pyinstaller-hooks-contrib 2026.11 for frozen servers
- The separately downloaded upstream checkpoint for real inference smoke tests

Never commit checkpoints, `.venv*`, `bin/`, `obj/`, `build/`, `dist/`, `artifacts/`, `release/`, `.openutau-lunai/`, or plugin `refs/` content; these are gitignored.

## Build against pinned OpenUtau-Lunai

CI builds `OpenUtau.Core` from keirokeer/OpenUtau-lunai commit `60fed8ca675bacf342b07831f754000224fb2c90`:

```bash
git clone https://github.com/keirokeer/OpenUtau-lunai.git .openutau-lunai
git -C .openutau-lunai checkout 60fed8ca675bacf342b07831f754000224fb2c90
dotnet build .openutau-lunai/OpenUtau.Core/OpenUtau.Core.csproj \
  -c Release --nologo -p:OpenUtauOnnxBackend=Cpu

dotnet build plugin/Gliss.ComputePitch/Gliss.ComputePitch.csproj \
  -c Release --nologo \
  -p:OpenUtauCorePath="$PWD/.openutau-lunai/OpenUtau.Core/bin/Release/net10.0/OpenUtau.Core.dll"
```

`OpenUtauOnnxBackend=Cpu` is present in the pinned Lunai project and avoids pulling a host-specific GPU ONNX backend for this reference build. The plugin's `OpenUtauCorePath` property is overridable. Without it, MSBuild looks for `plugin/Gliss.ComputePitch/refs/OpenUtau.Core.dll`; missing references produce an actionable build error.

The plugin artifact consists only of:

```text
Gliss.ComputePitch.dll
Gliss.ComputePitch.deps.json
Gliss.ComputePitch.runtimeconfig.json
Gliss.ComputePitch.pdb
```

Do not add Avalonia or OpenUtau.Core.dll to the plugin directory; the host must provide them.

CI also stages these outputs with `docs/OPENUTAU_PLUGIN.md`, `LICENSE`, and `NOTICE.md` in the four plugin-only ZIPs listed below. The managed DLL is RID-neutral and identical across platforms; the four names exist for convenience and do not require four builds.

## Unit tests

From the repository root:

```bash
python -m unittest discover -s tests -v
```

These tests use stubbed inference and need no checkpoint or GPU. CI runs them both in the general test job and inside each matrix build environment.

## Local frozen-server build

### CPU (Linux x64, Windows x64, and other PyPI-supported CPU hosts)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt torch==2.15.0 --torch-backend=cpu \
  pyinstaller==6.22.3 pyinstaller-hooks-contrib==2026.11
.venv/bin/python -m PyInstaller --noconfirm --clean --distpath dist --workpath build packaging/gliss_server.spec
# Windows: use .venv\Scripts\python.exe instead of .venv/bin/python
```

The shared `packaging/gliss_server.spec` creates a **onedir**, console application at `dist/gliss-server/gliss-server` (or `gliss-server.exe`). It is intentionally not onefile and does not use UPX.

### Windows ARM64 CPU

Windows ARM64 PyTorch wheels come from the PyTorch CPU index rather than PyPI:

```bash
uv pip install --python .venv --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple -r requirements.txt torch==2.15.0 \
  pyinstaller==6.22.3 pyinstaller-hooks-contrib==2026.11
```

Run PyInstaller with `.venv\Scripts\python.exe` on an ARM64 Windows host or runner. Do not claim an x64 host can produce a native ARM64 executable merely by changing a PyInstaller flag.

### Experimental Windows x64 DirectML

Install all constraints in one resolver transaction, then freeze on Windows x64:

```bash
uv pip install --python .venv -r requirements.txt torch==2.4.1 torchvision==0.19.1 \
  torch-directml==0.2.5.dev240914 'numpy<2' \
  pyinstaller==6.22.3 pyinstaller-hooks-contrib==2026.11
.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --distpath dist --workpath build packaging/gliss_server.spec
```

When torch-directml is importable, the spec adds its hidden import, `DirectML.dll`, and `torch_directml_native.*.pyd`. Assertions fail the build if either native-file pattern is missing. DirectML inference is not covered by the CPU smoke test and its correctness remains unverified.

### CUDA development installation

CUDA packages are intentionally not published as binaries:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
uv pip install -r requirements.txt --torch-backend=cu128
python server/gliss_server.py --ckpt gliss_v0.1.0_alpha1_v53.pt --device cuda
```

The uv backend option is a preview feature, and accepted values depend on the uv version: `cu128` works on current and older builds, while newer uv releases also accept `cu129`, `cu130` and `cu132`. Upgrade with `uv self update` or check `uv pip install --help` if `cu128` is rejected, and pick the newest backend your driver supports. Backend-specific pins belong in the install command or CI matrix, not in the cross-platform requirements file.

## Frozen CPU smoke test

The real smoke test needs the verified 124,661,896-byte checkpoint with SHA-256 `64e1502d59b9d1abe71a2b21ca6f0137ff0f2fa7c1d7af0d5fb48c415b28e081`:

```bash
python tests/smoke_frozen_server.py \
  --server dist/gliss-server/gliss-server \
  --ckpt /path/to/gliss_v0.1.0_alpha1_v53.pt \
  --device cpu
```

It starts the frozen process on an ephemeral port, waits up to 180 seconds for `/health`, posts a real two-note request at four refinement steps with a 240-second request timeout, verifies both 64-value contours and grids, and always terminates the server. On failure it prints the captured server log. Keep the checkpoint outside the workspace in CI.

## CI layout

`.github/workflows/build.yml` runs on main pushes, pull requests, `v*` tags, and manual dispatch:

1. **test** installs CPU torch on Ubuntu 24.04 and runs unit tests without a checkpoint.
2. **plugin** builds the pinned Lunai Core reference once, uploads the four raw plugin outputs for full server packages, and creates four plugin-only ZIPs. The managed DLL is RID-neutral, so all platform-named ZIPs contain the same build.
3. **build-server** runs a non-fail-fast five-row matrix: Windows x64/ARM64 CPU, Linux x64/ARM64 CPU, and Windows x64 experimental DirectML. It verifies torch versions, reruns tests, freezes the server, stages plugin and docs, and packages the ZIP.
4. CPU rows download the checkpoint into runner temp storage, verify size and SHA-256, and run the frozen inference smoke test. DirectML runs `--help` and native-file checks only.
5. **release** runs only for `v*` tags, requires exactly nine ZIPs (five server and four plugin-only), and creates a GitHub Release. Tags containing a hyphen become prereleases.

Linux server packaging uses `zip -y` to preserve symlinks; Windows uses Compress-Archive. Every server package has a 1.9 GiB guard. Package names are:

```text
gliss-server-<version>-<target>-<backend>.zip
gliss-plugin-<version>-windows-x64.zip
gliss-plugin-<version>-windows-arm64.zip
gliss-plugin-<version>-linux-x64.zip
gliss-plugin-<version>-linux-arm64.zip
```

The plugin-only DLL is identical across all four platform names because it is managed and RID-neutral. Non-tag builds use `dev-<run_number>-<run_attempt>` as `<version>`; tags use the tag name.

## Publish a release

After CI is green on main and the checkpoint has been verified locally or in CI:

```bash
git tag v0.1.0-alpha.2
git push origin v0.1.0-alpha.2
```

Use a new tag; do not move the inherited `v0.1.0-alpha.1` tag. The tag workflow builds all packages and publishes them with generated release notes. A hyphen in the tag marks the GitHub Release as a prerelease.
