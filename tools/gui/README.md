# RuGufo launcher

A local browser panel for selecting model files, saving presets and starting or
stopping one GUFO API server. GigaChat4 uses the native RuGufo provider.

## Windows preview

Extract the complete package, then double-click `RuGufo.cmd`.
The panel opens at `http://127.0.0.1:8091`; its API defaults to port 8081.
Settings and launcher logs live in `%LOCALAPPDATA%/RuGufo`.
Existing GUFO settings are separate and can be imported with **Import**.

Choose a GigaChat4 preset, select the existing Q4_K_M GGUF, then press **Start**.
The MTP head is inside this GGUF: leave sidecar and projector fields empty.
The presets enable reasoning and offer MTP width 3 or speculation disabled.
Current MTP verification accelerates greedy requests; sampled requests use the
ordinary target sampler. One active session is supported. Prefix caching,
vision and tool calling are not yet enabled for GigaChat4 in this preview.

**Stop** stops the model; **Exit launcher** also closes the panel's server.
Other model families retain their existing settings and inference providers.
Selecting a family does not download weights or move existing files.

## Source checkout

Build the executable using [BUILD-WINDOWS.md](../../BUILD-WINDOWS.md), then:

```powershell
python -m venv build/gui-env
build/gui-env/Scripts/python -m pip install -r tools/gui/requirements.txt
.\RuGufo.cmd
```

Select the resulting `gufo.exe` in the panel. Keep its runtime DLLs beside it.
To use a different panel port:

```powershell
powershell -File tools/windows/start-rugufo.ps1 -Port 8092
```

Run the launcher tests with:

```powershell
build/gui-env/Scripts/python tests/tools/rugufo_launcher_test.py
```

The panel binds to localhost and protects its API with a per-process token.
It launches argument lists without a shell. Its file picker can read local
paths to locate models; do not expose the panel through a public reverse proxy.
See [ORIGIN.md](ORIGIN.md) for the launcher source and license attribution.
