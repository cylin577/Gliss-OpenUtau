# Credits and third-party notices

This file provides attribution; it does not replace the license terms of any included or separately downloaded component.

## Gliss and OpenUtau integration

- **Lanhuace-Wan** created the original [Gliss project](https://github.com/Lanhuace-Wan/Gliss), its neural pitch engine, and the `gliss_v0.1.0_alpha1_v53.pt` checkpoint. The repository's MIT copyright notice belongs to Lanhuace-Wan.
- **cylin577** developed the OpenUtau-Lunai plugin, HTTP inference-server integration, packaging, and associated build automation in [Gliss-OpenUtau](https://github.com/cylin577/Gliss-OpenUtau).
- **OpenUtau contributors** created [OpenUtau](https://github.com/stakira/OpenUtau).
- **keirokeer** maintains the [OpenUtau-Lunai fork](https://github.com/keirokeer/OpenUtau-lunai), including the host APIs against which this plugin is built.

The checkpoint is downloaded separately from Lanhuace-Wan's upstream release and is not redistributed in this repository or the standalone ZIP packages. Consult the upstream project for its terms.

## Runtime projects

Standalone server packages contain or use code from the following projects. Their names and upstream links are provided for credit; each project retains its own copyright and license.

- [Python](https://www.python.org/) and the Python standard library
- [PyTorch](https://github.com/pytorch/pytorch)
- [NumPy](https://github.com/numpy/numpy), [SciPy](https://github.com/scipy/scipy), [PyYAML](https://github.com/yaml/pyyaml), and [pypinyin](https://github.com/mozillazg/python-pinyin)
- [PyInstaller](https://github.com/pyinstaller/pyinstaller) and its bundled runtime components
- [torch-directml](https://github.com/microsoft/DirectML) and Microsoft DirectML in the experimental Windows x64 DirectML package

The plugin targets [.NET](https://github.com/dotnet/runtime), [Avalonia](https://github.com/AvaloniaUI/Avalonia), and OpenUtau-Lunai. Standalone packages include only the four Gliss plugin build outputs; the host supplies .NET, Avalonia, and OpenUtau.Core.dll. Dependency license files included by PyInstaller or dependency wheels remain part of their respective distributions.
