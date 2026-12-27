# Teleion PBR Texture & Blender Forge

**Deterministic Python + Blender 4.3 procedural studio pipeline** generating seamless `1024px` 5-map PBR texture packs, procedural hero `.glb` 3D meshes with OPTIX/EEVEE Next turntables, bit-exact `48 kHz` procedural stereo soundtracks, and automated hardware-GPU Playwright playtest + 16x9 / 9x16 FFmpeg capture. Includes a Google Colab GPU Studio notebook and a multi-stage GPU Docker build.

- **Live Playable Cloud Demo:** [https://teleion-game-forge.ta-amps.workers.dev/](https://teleion-game-forge.ta-amps.workers.dev/)
- **Teleion Labs Org-Brain:** [https://start.teleionlabs.com/?utm_source=partner&utm_campaign=org_brain](https://start.teleionlabs.com/?utm_source=partner&utm_campaign=org_brain)
- **Interactive Texture Catalog:** `textures/TEXTURE_VAULT_CATALOG.html`
- **License:** MIT (`LICENSE`)

---

## Visual Preview

![Blender 4.3 RTX 3060 PBR & 4 Hero GLB Turntable Showcase](previews/blender_pbr_showcase.png)

> **Lightweight Git Note:** This repository ships `256x256` preview thumbnails for all `12` procedural PBR packs (`60` maps) and `4` CC0 Poly Haven packs (`12` maps) so `textures/TEXTURE_VAULT_CATALOG.html` renders live immediately while keeping the git clone compact. Run `python3 tools/procedural_pbr_texture_forge.py` to regenerate full `1024x1024` seamless maps locally, and `blender --background --python tools/blender_3d_asset_forge.py` to compile all `4` hero `.glb` models.

---

## Verified RTX 3060 / Studio Pipeline Benchmarks (`[MEASURED VERIFIED]`)

All figures below come directly from verified local manifests (`textures/manifest.json`, `cc0_external_textures/manifest.json`, `assets_3d/manifest.json`) and automated playtest telemetry on Ubuntu Linux (`Intel Core i7-11700`, `NVIDIA GeForce RTX 3060 12 GiB`, `Blender 4.3.2`, `Python 3.14.4`).

### Procedural PBR Texture Vault (`textures/manifest.json`)

- **Grid Cell:** `studio_pbr_1024_rtx3060` (`config/texture_forge_grid.json`)
- **Materials Generated:** `12` seamless packs x `5` maps each (`albedo`, `normal`, `roughness`, `metallic`, plus `emissive` or `ao`) = **`60` x `1024x1024` PNG maps**
- **Total Generation Time:** **`52.579s`** (`~4.38s` per full 5-map `1024px` seamless pack, wrap-seam verified)
- **CC0 Poly Haven Companion Set (`cc0_external_textures/manifest.json`):** `4` CC0-1.0 material packs (`12` maps: `blue_metal_plate`, `brown_floor_tiles`, `aerial_grass_rock`, `bark_bluegum`)

### Headless Blender 4.3.2 Procedural Hero GLB Assets (`assets_3d/manifest.json`)

| Hero Asset ID | Category | Vertices | Polygons | Triangles | Material Slots | Compile Time | GLB Size (Generated) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `interceptor_craft` | Aerospace Vehicle | 2,992 | 2,976 | 5,904 | 4 | **2.818s** | 5.32 MiB |
| `sentinel_mech` | Articulated Automaton | 3,208 | 3,196 | 6,304 | 4 | **4.404s** | 4.57 MiB |
| `obsidian_portal_gate` | Architectural Monolith | 3,040 | 3,082 | 5,996 | 4 | **8.454s** | 10.22 MiB |
| `aether_reactor_core` | Energy Relic | 6,072 | 6,070 | 12,004 | 5 | **6.345s** | 7.80 MiB |

### Automated GPU Playtest, Audio Mixer & Media Muxer (`config/recording_grid.json`)

| Stage | Verified Specification |
| --- | --- |
| **Live GPU Capture** | `15/15` browser targets passed (`1280x720`, `22.0s` each, `0` console/page/request errors on RTX 3060 ANGLE GL ES 3.2) |
| **Procedural Stereo Audio** | `48,000 Hz` 16-bit stereo WAV, `0` clipping samples, genuine stereo separation, bit-exact SHA-256 deterministic output |
| **FFmpeg Dual Delivery** | `16x9` H.264/AAC master (`1280x720`, `yuv420p`, CRF `18`) + `9x16` vertical social cut (`1080x1920`, `30 FPS`) with FFprobe SHA-256 verification |

---

## Architecture

```mermaid
flowchart LR
  TFGrid["config/texture_forge_grid.json"] --> TexForge["tools/procedural_pbr_texture_forge.py"]
  TexForge --> Vault["textures/* + manifest.json + TEXTURE_VAULT_CATALOG.html"]
  Vault --> BlenderForge["tools/blender_3d_asset_forge.py (Blender 4.3 Headless)"]
  TFGrid --> BlenderForge
  BlenderForge --> GLB["assets_3d/*.glb + Turntable Renders"]

  RecGrid["config/recording_grid.json"] --> Orch["tools/playtest_and_record_orchestrator.py"]
  Orch --> Browser["Playwright Chromium + window.__FORGE_GAME__"]
  Browser --> Mixer["tools/procedural_game_audio_mixer.py (48 kHz Stereo WAV)"]
  Browser --> Mux["FFmpeg 16x9 + 9x16 Muxer & FFprobe Verifier"]
  Mixer --> Mux
```

```text
teleion-pbr-texture-and-blender-forge/
├── config/
│   ├── texture_forge_grid.json                  # PBR synthesis + Blender 4.3 studio grid
│   └── recording_grid.json                      # Capture, audio synth, and FFmpeg muxing grid
├── tools/
│   ├── procedural_pbr_texture_forge.py          # Seamless 1024px 5-map PBR generator + seam audit
│   ├── blender_3d_asset_forge.py                # Headless Blender 4.3 GLB builder + turntable renderer
│   ├── procedural_game_audio_mixer.py           # Deterministic 48 kHz event-synced stereo WAV mixer
│   └── playtest_and_record_orchestrator.py      # Playwright GPU capture + FFmpeg 16x9/9x16 + reports
├── textures/
│   ├── TEXTURE_VAULT_CATALOG.html               # Interactive PBR vault browser
│   ├── manifest.json                            # Verified 1024px studio run manifest
│   └── <12_materials>/*.png                     # Lightweight 256px preview thumbnails
├── cc0_external_textures/
│   ├── manifest.json                            # CC0-1.0 Poly Haven attribution manifest
│   └── <4_materials>/*.jpg                      # Lightweight 256px preview thumbnails
├── assets_3d/
│   └── manifest.json                            # Verified Blender 4.3 GLB mesh receipts (no .glb blobs)
├── deploy/
│   ├── colab/Teleion_Game_Forge_Colab_GPU_Studio.ipynb
│   └── containers/Dockerfile.game-forge
├── tests/
│   └── test_game_forge_engines_and_harness.py   # Pytest suite (grids, audio, FFmpeg, Playwright, AST gates)
├── previews/
│   └── blender_pbr_showcase.png                 # Lightweight turntable preview (<= 500 KB)
└── requirements.txt
```

---

## Quick Start

### 1. Install Dependencies & Run Unit Tests

```bash
git clone https://github.com/Amarel-Taylor-Scott/teleion-pbr-texture-and-blender-forge.git
cd teleion-pbr-texture-and-blender-forge

python3 -m pip install -r requirements.txt
playwright install chromium

# Syntax check + full pytest suite (grid, audio, FFmpeg muxing, Playwright canvas capture, AST gates)
python3 -m py_compile tools/*.py tests/*.py
pytest -q
```

### 2. Browse the Interactive PBR Texture Vault Locally

```bash
python3 -m http.server 8080
# Open http://127.0.0.1:8080/textures/TEXTURE_VAULT_CATALOG.html
```

### 3. Regenerate All 12 Seamless `1024px` PBR Packs (60 PNG Maps)

```bash
python3 tools/procedural_pbr_texture_forge.py --grid config/texture_forge_grid.json
```

#### Check an alpha-tested cutout

Use the optional mask tool to compare ordinary and coverage-adjusted mip levels. It accepts a grayscale PNG or the alpha channel of an RGBA or LA image. Use a new output directory and select the inclusive cutoff byte and number of lower levels explicitly.

```bash
python3 tools/alpha_coverage.py mask.png output-masks --cutoff 128 --levels 4
```

This example needs an input at least 16 pixels on its longer side. Each level is box-filtered directly from the source, including partial pixel weights for odd dimensions. The tool writes grayscale masks and a `coverage.csv` with source, ordinary and fitted pass counts. Divide each count by its own level's pixel count before comparing coverage.

The fit uses a single scale per level and half-up byte rounding. Equal samples stay together. An unchanged level wins ties. If two improvements tie, the smaller passing count wins. Compare against the [DirectXTex coverage concept](https://github.com/microsoft/DirectXTex/wiki/ScaleMipMapsAlphaForCoverage) for context. This implementation uses a discrete pixel count. Retaining that count cannot guarantee connected stems or matching silhouettes. Inspect small features separately.

### 4. Generate All 4 Hero `.glb` Models & Turntable Showcase in Blender 4.3+

```bash
blender --background --python tools/blender_3d_asset_forge.py
```

### 5. Run Dry-Run Playtest Plan or Cloud GPU Containers

```bash
# Non-destructive playtest capture plan check
python3 tools/playtest_and_record_orchestrator.py --dry-run

# Build multi-stage GPU-ready container image
docker build -f deploy/containers/Dockerfile.game-forge -t teleion-game-forge:latest .
```

Or open `deploy/colab/Teleion_Game_Forge_Colab_GPU_Studio.ipynb` directly in Google Colab (`T4` / `L4` / `A100`) for cloud Blender OPTIX + PBR generation.

---

## Controls & AI Autopilot Harness Contract (`window.__FORGE_GAME__`)

Any HTML5/WebGL2/WebGPU game can plug into `tools/playtest_and_record_orchestrator.py` by exposing `window.__FORGE_GAME__`:

```js
window.__FORGE_GAME__ = {
  setAutopilot: (enabled) => { /* toggle deterministic autopilot */ },
  reset: (seed) => { /* deterministic seed reset */ },
  getCaptureCanvas: () => canvasElement,
  getTelemetry: () => ({ frame, fps, score, entities, drawCalls }),
  getAudioEvents: () => [{ t: 0.42, type: "boost", intensity: 1.0 }]
};
```

The orchestrator automatically serves the target over loopback `127.0.0.1`, appends `?autopilot=1&seed=<seed>`, records raw `MediaRecorder` video from `getCaptureCanvas()`, synthesizes synced `48 kHz` stereo WAV audio from `getAudioEvents()`, muxes `16x9` + `9x16` H.264/AAC deliverables via FFmpeg, and writes SHA-256 verified telemetry reports.

---

## Roadmap

- Add KTX2 / Basis Universal GPU texture compression export mode in `procedural_pbr_texture_forge.py`
- Add automated LOD0/LOD1/LOD2 decimation and UCX collision proxy generation in `blender_3d_asset_forge.py`
- Add procedural impulse-response convolution reverb profiles to `procedural_game_audio_mixer.py`
- Add multi-target parallel Chromium worker orchestration for sub-60s full-studio capture runs

---

## Related Teleion Game Forge MIT Repositories

- `teleion-destructible-worlds-3d`: 6 custom WebGL2 3D engines + 7 playable 3D worlds
- `teleion-2d-lighting-and-destruction-kit`: 5 custom 2D/2.5D engines + 8 playable games
- `teleion-native-sdf-and-rust-fracture`: Native C++17 SDF raymarcher, zero-crate Rust `1.55M` shards/sec 3D fracture solver, RTX 3060 WebGPU lab, and Godot 4.3+ starter

## License

MIT License. Copyright (c) 2026 Taylor Scott Amarel / Teleion Labs. See [LICENSE](LICENSE).
External Poly Haven textures referenced in `cc0_external_textures/` are licensed under **CC0-1.0 Public Domain**.
