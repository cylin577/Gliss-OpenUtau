# Shared onedir build for CPU and the experimental Windows DirectML package.
import importlib.util
from pathlib import Path

repo_root = Path(SPECPATH).resolve().parent
pathex = [str(repo_root), str(repo_root / "src")]
binaries = []
hiddenimports = []

directml_spec = importlib.util.find_spec("torch_directml")
if directml_spec is not None:
    hiddenimports.append("torch_directml")
    directml_dir = Path(directml_spec.origin).resolve().parent
    directml_dlls = list(directml_dir.glob("DirectML.dll"))
    native_modules = list(directml_dir.parent.glob("torch_directml_native.*.pyd"))
    assert directml_dlls, "torch_directml/DirectML.dll was not found; refusing an incomplete DirectML build"
    assert native_modules, "torch_directml_native.*.pyd was not found; refusing an incomplete DirectML build"
    binaries.extend((str(path), "torch_directml") for path in directml_dlls)
    binaries.extend((str(path), ".") for path in native_modules)

analysis = Analysis(
    [str(repo_root / "server" / "gliss_server.py")],
    pathex=pathex,
    binaries=binaries,
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(analysis.pure)
exe = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="gliss-server",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)
collect = COLLECT(
    exe,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    name="gliss-server",
)
