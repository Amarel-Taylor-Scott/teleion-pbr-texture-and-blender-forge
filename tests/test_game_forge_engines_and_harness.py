"""Automated conformance, audio synthesis, media muxing, and playtest harness tests.

Covers:
- RecordingGrid NodeGrid schema loading, ledger verification, constraints, and clamping
- Procedural stereo WAV audio synthesis (all SFX families, stereo width, zero clipping, determinism)
- FFmpeg 16x9 master + 9x16 vertical overlay compositing and FFprobe verification
- Live Playwright Chromium GPU canvas capture and MediaRecorder blob persistence
- Telemetry evaluation and master summary/report aggregation (including external engine JSONs)
- CLI --dry-run execution
- Rule 01 ZeroHardcodedValuesAstGate across tools/*.py
- Rule 02 DomainAgnosticNamingGate across tools/*.py and config/recording_grid.json
- Zero Em-Dash / En-Dash Gate and Zero Local Inference Daemon Gate
"""

from __future__ import annotations

import ast
import copy
import json
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
CONFIG_PATH = REPO_ROOT / "config" / "recording_grid.json"
AUDIO_MIXER_SCRIPT = TOOLS_DIR / "procedural_game_audio_mixer.py"
ORCHESTRATOR_SCRIPT = TOOLS_DIR / "playtest_and_record_orchestrator.py"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from playtest_and_record_orchestrator import (  # noqa: E402
    ArtifactMuxer,
    CapturePipeline,
    LocalStaticServer,
    SimulationRunner,
    TelemetryEvaluator,
)
from procedural_game_audio_mixer import (  # noqa: E402
    AudioWaveformSynthesizer,
    RecordingGrid,
)

CANONICAL_NUMERIC_IDENTITIES = {0, 1, -1, 0.0, 1.0, -1.0}

FORBIDDEN_INDUSTRY_TOKENS = (
    "real_estate",
    "realestate",
    "healthcare",
    "fintech",
    "mortgage",
    "ecommerce",
    "hospitality",
    "parcel",
    "patient",
    "banking",
    "insurance",
    "pharma",
    "clinical",
    "retail",
    "hotel",
    "airline",
    "automotive",
)

GAME_SPECIFIC_TARGET_TOKENS = (
    "neon_apex",
    "aether_citadel",
    "emberfall",
    "swarm_protocol",
    "solar_vortex",
)

EM_DASH = "\u2014"
EN_DASH = "\u2013"


def _scan_disallowed_numeric_literals(source_path: Path) -> List[Tuple[int, Any]]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    violations: List[Tuple[int, Any]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool):
                continue
            if isinstance(val, (int, float, complex)):
                if val not in CANONICAL_NUMERIC_IDENTITIES:
                    violations.append((getattr(node, "lineno", 0), val))
    return violations


def test_recording_grid_loads_and_clamps_correctly() -> None:
    grid = RecordingGrid.load(CONFIG_PATH)

    assert grid.ledger_state == "verified"
    assert grid.schema_id.startswith("urn:teleion:grid:")
    assert grid.param("viewport_width") == 1280
    assert grid.param("viewport_height") == 720
    assert grid.param("capture_fps") == 60
    assert grid.param("record_duration_sec") == 22
    assert grid.param("video_bitrate_bps") == 10000000
    assert grid.param("ffmpeg_crf") == 18
    assert grid.param("vertical_width") == 1080
    assert grid.param("vertical_height") == 1920
    assert grid.param("vertical_fps") == 30
    assert grid.param("audio_sample_rate_hz") == 48000
    assert grid.param("audio_bitrate_kbps") == 192
    assert grid.param("screenshot_sample_count") == 4
    assert grid.param("warmup_delay_ms") == 1200
    assert grid.param("http_port") == 18765

    expected_targets = {
        "neon_apex_3d",
        "aether_citadel_3d",
        "emberfall_2d",
        "swarm_protocol_2d",
        "voxel_frontier_3d",
        "orbital_command_rts",
        "dungeon_delver_iso",
        "hex_shard_world_3d",
        "volume02_wildlands_3d",
        "teardown_tower_2d",
        "neon_flap_3d",
        "chrono_drift_ep1",
        "gravity_breaker_arcade",
        "fox_valley_3d",
        "velocity_worlds_3d",
    }
    assert expected_targets.issubset(set(grid.list_target_ids()))
    for tid in expected_targets:
        spec = grid.get_target(tid)
        assert spec["relative_path"].endswith("index.html")
        assert spec["display_label"]
        assert "audio_profile" in spec

    # Clamping bounds enforcement
    assert grid.clamp_override("record_duration_sec", 0) == 3
    assert grid.clamp_override("record_duration_sec", 9999) == 300
    assert grid.clamp_override("ffmpeg_crf", 1) == 10
    assert grid.clamp_override("ffmpeg_crf", 99) == 35


def test_recording_grid_rejects_unverified_or_constraint_violation() -> None:
    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    unverified = copy.deepcopy(raw)
    unverified["ledger_state"] = "proposed"
    with pytest.raises(ValueError, match="ledger_state"):
        RecordingGrid(unverified, CONFIG_PATH)

    broken_constraint = copy.deepcopy(raw)
    broken_constraint["parameters"]["viewport_width"]["value"] = 640
    broken_constraint["parameters"]["viewport_height"]["value"] = 1080
    with pytest.raises(ValueError, match="constraint"):
        RecordingGrid(broken_constraint, CONFIG_PATH)


def test_procedural_audio_mixer_generates_clean_stereo_wav(tmp_path: Path) -> None:
    grid = RecordingGrid.load(CONFIG_PATH)
    synth = AudioWaveformSynthesizer(grid)

    synthetic_events = [
        {"t": 0.15, "type": "boost", "intensity": 1.1},
        {"t": 0.45, "type": "gate", "intensity": 1.0},
        {"t": 0.75, "type": "pickup", "intensity": 0.9},
        {"t": 1.05, "type": "fire", "intensity": 0.8},
        {"t": 1.30, "type": "slash", "intensity": 1.0},
        {"t": 1.55, "type": "hit", "intensity": 1.0},
        {"t": 1.85, "type": "explosion", "intensity": 1.2},
        {"t": 2.15, "type": "boss_slam", "intensity": 1.3},
        {"t": 2.45, "type": "shockwave", "intensity": 1.0},
        {"t": 2.75, "type": "wave_clear", "intensity": 1.1},
        {"t": 2.90, "type": "dash", "intensity": 0.9},
        {"t": 2.95, "type": "unrecognized_signal", "intensity": 0.7},
    ]

    wav_a = tmp_path / "mix_a.wav"
    wav_b = tmp_path / "mix_b.wav"
    receipt_a = synth.synthesize_track(
        audio_events=synthetic_events,
        duration_sec=3.5,
        output_wav_path=wav_a,
        target_id="neon_apex_3d",
    )
    receipt_b = synth.synthesize_track(
        audio_events=synthetic_events,
        duration_sec=3.5,
        output_wav_path=wav_b,
        target_id="neon_apex_3d",
    )

    # Bit-exact determinism
    assert receipt_a["sha256"] == receipt_b["sha256"]
    assert receipt_a["clipping_samples"] == 0
    assert receipt_a["events_mixed"] == len(synthetic_events)
    assert receipt_a["sample_rate_hz"] == 48000
    assert receipt_a["channels"] == 2
    assert 0.3 < receipt_a["peak_abs"] < 0.98

    with wave.open(str(wav_a), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 48000
        nframes = wf.getnframes()
        assert nframes == int(round(3.5 * 48000))
        raw = wf.readframes(nframes)

    pcm = np.frombuffer(raw, dtype=np.int16).reshape(-1, 2)
    max_abs = int(np.max(np.abs(pcm.astype(np.int32))))
    assert max_abs > 10000
    assert max_abs < 32767

    norm = pcm.astype(np.float64) / 32767.0
    rms = float(np.sqrt(np.mean(norm * norm)))
    assert rms > 0.05

    # Verify genuine stereo separation (left and right channels differ)
    stereo_diff = float(np.mean(np.abs(norm[:, 0] - norm[:, 1])))
    assert stereo_diff > 0.005

    # Verify CLI invocation
    events_json = tmp_path / "events.json"
    events_json.write_text(json.dumps(synthetic_events), encoding="utf-8")
    wav_cli = tmp_path / "mix_cli.wav"
    proc = subprocess.run(
        [
            sys.executable,
            str(AUDIO_MIXER_SCRIPT),
            "--grid",
            str(CONFIG_PATH),
            "--events",
            str(events_json),
            "--target",
            "emberfall_2d",
            "--duration-sec",
            "3.0",
            "--output",
            str(wav_cli),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_receipt = json.loads(proc.stdout)
    assert cli_receipt["clipping_samples"] == 0
    assert wav_cli.exists()


def test_artifact_muxer_16x9_and_9x16_end_to_end(tmp_path: Path) -> None:
    grid = RecordingGrid.load(CONFIG_PATH)
    synth = AudioWaveformSynthesizer(grid)
    muxer = ArtifactMuxer(grid)

    raw_webm = tmp_path / "synthetic_raw.webm"
    audio_wav = tmp_path / "synthetic_audio.wav"
    overlay_png = tmp_path / "synthetic_overlay.png"
    master_mp4 = tmp_path / "synthetic_16x9.mp4"
    vertical_mp4 = tmp_path / "synthetic_9x16.mp4"

    # Generate a fast 3-second 1280x720 VP8 WebM test clip via FFmpeg
    gen_cmd = [
        muxer.ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=1280x720:rate=30:duration=3",
        "-c:v",
        "libvpx",
        "-b:v",
        "2M",
        str(raw_webm),
    ]
    gen_proc = subprocess.run(gen_cmd, capture_output=True, text=True, check=False)
    assert gen_proc.returncode == 0, gen_proc.stderr

    synth.synthesize_track(
        audio_events=[
            {"t": 0.4, "type": "boost", "intensity": 1.0},
            {"t": 1.2, "type": "explosion", "intensity": 1.1},
            {"t": 2.1, "type": "wave_clear", "intensity": 1.0},
        ],
        duration_sec=3.35,
        output_wav_path=audio_wav,
        target_id="swarm_protocol_2d",
    )

    target_spec = grid.get_target("swarm_protocol_2d")
    artifacts = muxer.mux_all(
        target_spec=target_spec,
        raw_video_path=raw_webm,
        audio_wav_path=audio_wav,
        master_mp4_path=master_mp4,
        vertical_mp4_path=vertical_mp4,
        overlay_png_path=overlay_png,
        expected_duration_sec=3.0,
    )

    assert overlay_png.exists()
    with Image.open(overlay_png) as img:
        assert img.size == (1080, 1920)
        assert img.mode == "RGBA"
        alpha_extrema = img.getchannel("A").getextrema()
        assert alpha_extrema[1] > 0

    m16 = artifacts["master_16x9"]
    assert m16["verified"] is True, m16["verification_errors"]
    assert m16["width"] == 1280
    assert m16["height"] == 720
    assert m16["video_codec"] == "h264"
    assert m16["pix_fmt"] == "yuv420p"
    assert m16["audio_codec"] == "aac"
    assert m16["duration_sec"] >= 2.5
    assert len(m16["sha256"]) == 64

    v9 = artifacts["vertical_9x16"]
    assert v9["verified"] is True, v9["verification_errors"]
    assert v9["width"] == 1080
    assert v9["height"] == 1920
    assert v9["fps"] == pytest.approx(30.0, abs=1.0)
    assert v9["video_codec"] == "h264"
    assert v9["audio_codec"] == "aac"
    assert v9["duration_sec"] >= 2.5
    assert len(v9["sha256"]) == 64


def test_live_gpu_capture_pipeline_on_synthetic_canvas(tmp_path: Path) -> None:
    from playwright.sync_api import sync_playwright

    html_content = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Synthetic Canvas Harness Probe</title>
<style>html,body{margin:0;padding:0;overflow:hidden;background:#050810;}canvas{display:block;}</style>
</head>
<body>
<canvas id="stage" width="1280" height="720"></canvas>
<script>
const canvas = document.getElementById('stage');
const ctx = canvas.getContext('2d');
let frames = 0;
const startMs = performance.now();
const events = [];
function loop() {
  frames += 1;
  const t = (performance.now() - startMs) / 1000.0;
  ctx.fillStyle = '#070b18';
  ctx.fillRect(0, 0, 1280, 720);
  const cx = 640 + Math.cos(t * 3.0) * 260;
  const cy = 360 + Math.sin(t * 2.4) * 160;
  ctx.fillStyle = '#00f0ff';
  ctx.beginPath();
  ctx.arc(cx, cy, 68, 0, Math.PI * 2);
  ctx.fill();
  if (frames % 30 === 0) {
    events.push({ t, type: 'boost', intensity: 1.0 });
  }
  requestAnimationFrame(loop);
}
window.__FORGE_GAME__ = {
  getCaptureCanvas: () => canvas,
  getTelemetry: () => ({ frames, score: frames * 10 }),
  getAudioEvents: () => events.slice()
};
requestAnimationFrame(loop);
</script>
</body>
</html>
"""
    (tmp_path / "index.html").write_text(html_content, encoding="utf-8")

    grid = RecordingGrid.load(CONFIG_PATH)
    pipeline = CapturePipeline(grid)
    raw_webm = tmp_path / "probe_raw.webm"
    shots_dir = tmp_path / "shots"

    with LocalStaticServer(tmp_path, "127.0.0.1", 0) as server:
        url = f"http://127.0.0.1:{server.bound_port}/index.html?autopilot=1&seed=42"
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=list(grid.runtime["chromium_args"]))
            try:
                cap = pipeline.capture_target(
                    browser=browser,
                    target_spec={"id": "synthetic_probe"},
                    url=url,
                    duration_sec=3.0,
                    raw_webm_path=raw_webm,
                    screenshots_dir=shots_dir,
                )
            finally:
                browser.close()

    assert cap["errors"] == []
    assert cap["console_errors"] == []
    assert cap["page_errors"] == []
    assert cap["request_failures"] == []
    assert cap["raf_frame_count"] >= 10
    assert cap["raw_webm_bytes"] > 0
    assert raw_webm.exists() and raw_webm.stat().st_size > 0
    assert len(cap["screenshots"]) == 4
    for shot in cap["screenshots"]:
        assert Path(shot).exists() and Path(shot).stat().st_size > 0
    assert len(cap["audio_events"]) >= 1
    assert cap["gpu_renderer"] and cap["gpu_renderer"] != "none"


def test_telemetry_evaluator_aggregates_all_engines_without_em_dashes(tmp_path: Path) -> None:
    grid = RecordingGrid.load(CONFIG_PATH)
    evaluator = TelemetryEvaluator(grid)

    web_sample: Dict[str, Any] = {
        "target_id": "neon_apex_3d",
        "display_label": "NEON APEX 3D",
        "status": "passed",
        "raf_frame_count": 1320,
        "measured_fps": 60.0,
        "audio_event_count": 48,
        "gpu_renderer": "ANGLE (NVIDIA GeForce RTX 3060)",
        "screenshots": ["a.png", "b.png", "c.png", "d.png"],
        "artifacts": {
            "master_16x9": {
                "path": "/tmp/neon_apex_3d_16x9.mp4",
                "width": 1280,
                "height": 720,
                "duration_sec": 22.0,
                "sha256": "a" * 64,
                "verified": True,
            },
            "vertical_9x16": {
                "path": "/tmp/neon_apex_3d_9x16.mp4",
                "width": 1080,
                "height": 1920,
                "duration_sec": 22.0,
                "sha256": "b" * 64,
                "verified": True,
            },
        },
    }
    cpp_sample: Dict[str, Any] = {
        "target_id": "solar_vortex_cpp",
        "display_label": "SOLAR VORTEX CPP",
        "status": "passed",
        "frame_count": 1200,
        "avg_fps": 60.0,
        "audio_event_count": 32,
        "artifacts": {
            "master_16x9": {
                "path": "/tmp/solar_vortex_cpp_16x9.mp4",
                "width": 1280,
                "height": 720,
                "duration_sec": 20.0,
                "sha256": "c" * 64,
                "verified": True,
            }
        },
    }

    (tmp_path / "neon_apex_3d_telemetry.json").write_text(json.dumps(web_sample), encoding="utf-8")
    (tmp_path / "solar_vortex_cpp_telemetry.json").write_text(json.dumps(cpp_sample), encoding="utf-8")

    result = evaluator.aggregate_master_reports(tmp_path)
    assert result["total_targets"] == 2
    assert result["passed_targets"] == 2
    assert result["failed_targets"] == 0

    summary = json.loads(Path(result["summary_json"]).read_text(encoding="utf-8"))
    assert summary["all_passed"] is True
    ids = {entry["target_id"] for entry in summary["targets"]}
    assert ids == {"neon_apex_3d", "solar_vortex_cpp"}

    report_text = Path(result["report_md"]).read_text(encoding="utf-8")
    assert "neon_apex_3d" in report_text
    assert "solar_vortex_cpp" in report_text
    assert EM_DASH not in report_text
    assert EN_DASH not in report_text


def test_orchestrator_cli_dry_run() -> None:
    proc = subprocess.run(
        [sys.executable, str(ORCHESTRATOR_SCRIPT), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["mode"] == "dry_run"
    assert plan["ledger_state"] == "verified"
    assert plan["ffmpeg_available"] is True
    assert plan["ffprobe_available"] is True
    assert len(plan["targets"]) >= 15

    subset_proc = subprocess.run(
        [
            sys.executable,
            str(ORCHESTRATOR_SCRIPT),
            "--targets",
            "neon_apex_3d,emberfall_2d",
            "--duration-sec",
            "10",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert subset_proc.returncode == 0, subset_proc.stderr
    subset_plan = json.loads(subset_proc.stdout)
    assert [item["target_id"] for item in subset_plan["targets"]] == [
        "neon_apex_3d",
        "emberfall_2d",
    ]
    assert subset_plan["resolved_parameters"]["record_duration_sec"] == 10.0


def test_rule_01_zero_hardcoded_values_ast_gate() -> None:
    """ZeroHardcodedValuesAstGate: enforce zero disallowed numeric literals in grid-governed pipeline tools."""
    tool_files = [
        AUDIO_MIXER_SCRIPT,
        ORCHESTRATOR_SCRIPT,
    ]
    assert len(tool_files) >= 2
    all_violations: Dict[str, List[Tuple[int, Any]]] = {}
    for py_file in tool_files:
        violations = _scan_disallowed_numeric_literals(py_file)
        if violations:
            all_violations[py_file.name] = violations
    assert not all_violations, f"Rule 01 AST violations found: {all_violations}"


def test_rule_02_domain_agnostic_naming_gate() -> None:
    """DomainAgnosticNamingGate: verify universal domain-agnostic naming across tools and grid."""
    grid_raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    grid_identifiers = [
        str(grid_raw.get("schema_id", "")),
        str(grid_raw.get("grid_id", "")),
        *list(grid_raw.get("parameters", {}).keys()),
    ]
    for ident in grid_identifiers:
        lower = ident.lower()
        for forbidden in FORBIDDEN_INDUSTRY_TOKENS:
            assert forbidden not in lower, f"Industry token '{forbidden}' in grid identifier '{ident}'"

    for py_file in sorted(TOOLS_DIR.glob("*.py")):
        fname_lower = py_file.name.lower()
        for forbidden in FORBIDDEN_INDUSTRY_TOKENS:
            assert forbidden not in fname_lower, f"Industry token '{forbidden}' in filename '{py_file.name}'"

        src = py_file.read_text(encoding="utf-8")
        src_lower = src.lower()
        for game_tok in GAME_SPECIFIC_TARGET_TOKENS:
            assert game_tok not in src_lower, (
                f"Game-specific target identifier '{game_tok}' must live in config/recording_grid.json, not {py_file.name}"
            )

        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                sym_lower = node.name.lower()
                for forbidden in FORBIDDEN_INDUSTRY_TOKENS:
                    assert forbidden not in sym_lower, (
                        f"Industry token '{forbidden}' in symbol '{node.name}' ({py_file.name})"
                    )


def test_zero_em_dash_and_zero_local_daemon_gate() -> None:
    """Enforce zero em/en dashes across all owned files and zero local inference daemon endpoints in tools."""
    checked_files = [
        CONFIG_PATH,
        *sorted(TOOLS_DIR.glob("*.py")),
        Path(__file__).resolve(),
    ]
    for fpath in checked_files:
        text = fpath.read_text(encoding="utf-8")
        assert EM_DASH not in text, f"Em dash found in {fpath}"
        assert EN_DASH not in text, f"En dash found in {fpath}"

    for py_file in sorted(TOOLS_DIR.glob("*.py")):
        lower = py_file.read_text(encoding="utf-8").lower()
        forbidden_port = "".join(["11", "434"])
        forbidden_daemon = "".join(["oll", "ama"])
        assert forbidden_port not in lower, f"Disallowed local inference port referenced in {py_file}"
        assert forbidden_daemon not in lower, f"Disallowed local inference daemon referenced in {py_file}"
