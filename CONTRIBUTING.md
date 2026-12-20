# Contributing to Teleion PBR Texture & Blender Forge

Thank you for contributing to **Teleion PBR Texture & Blender Forge**. This repository houses the procedural seamless PBR material generator, headless Blender 4.3 GLB asset studio, deterministic procedural stereo audio mixer, automated hardware-GPU Playwright playtest/capture orchestrator, Colab GPU notebook, and multi-stage Dockerfile.

## Engineering Principles

1. **Configuration Settings Grids (`config/*.json`)**:
   - Declare resolutions, FBM octaves, Sobel weights, camera rig orbits, FFmpeg bitrates, CRF targets, and audio synthesis envelopes inside `config/texture_forge_grid.json` and `config/recording_grid.json`.
   - Maintain `ZeroHardcodedValuesAstGate` compliance across `tools/procedural_game_audio_mixer.py` and `tools/playtest_and_record_orchestrator.py`.
2. **Domain-Agnostic Primitives**:
   - Keep tool modules, class names, and grid axes universal and reusable across any 3D or simulation target (`RecordingGrid`, `AudioWaveformSynthesizer`, `ArtifactMuxer`, `CapturePipeline`, `TelemetryEvaluator`).
3. **Deterministic Reproducibility**:
   - Procedural texture synthesis and stereo audio mixing must remain bit-exact deterministic for identical seeds and inputs.
4. **No Heavy Binary Blobs in Git**:
   - Do not commit `*.glb`, `*.mp4`, `*.wav`, or >`2 MB` image files. Regenerate full `1024px` PBR sets and `.glb` meshes locally or in Colab/Docker via the scripts in `tools/`.

## Local CI Verification

Before opening a Pull Request, run:

```bash
python3 -m py_compile tools/*.py tests/*.py
pytest -q
```

## Licensing

Contributions are licensed under the [MIT License](LICENSE).
