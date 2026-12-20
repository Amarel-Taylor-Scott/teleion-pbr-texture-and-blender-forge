#!/usr/bin/env python3
"""Automated hardware-GPU simulation runner, playtest orchestrator, and media muxer.

Serves interactive simulation targets over a local threaded HTTP server,
launches hardware-accelerated Playwright Chromium, records canvas output via
in-browser MediaRecorder, synthesizes event-synced procedural stereo audio,
transcodes 16x9 master and 9x16 vertical MP4 deliverables via FFmpeg, verifies
streams and SHA-256 digests with FFprobe, and aggregates master telemetry
reports across all discovered telemetry files.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import functools
import http
import http.server
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from procedural_game_audio_mixer import (  # noqa: E402
    AudioWaveformSynthesizer,
    RecordingGrid,
    compute_file_sha256,
)


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_frame_rate(rate_expr: str) -> float:
    text = str(rate_expr or "").strip()
    if not text:
        return 0.0
    if "/" in text:
        parts = text.split("/", 1)
        num = float(parts[0])
        den = float(parts[1])
        return num / den if den != 0.0 else 0.0
    return float(text)


class _QuietStaticHandler(http.server.SimpleHTTPRequestHandler):
    """Static HTTP handler with modern web MIME mappings and no-cache headers."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript",
        ".mjs": "application/javascript",
        ".wasm": "application/wasm",
        ".json": "application/json",
        ".css": "text/css",
        ".html": "text/html",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".webp": "image/webp",
    }

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def do_GET(self) -> None:
        if self.path == "/favicon.ico":
            local = Path(self.translate_path(self.path))
            if not local.exists():
                self.send_response(http.HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
        super().do_GET()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class LocalStaticServer:
    """Threaded local HTTP server bound to loopback with ephemeral port fallback."""

    def __init__(self, root_dir: Path, host: str, preferred_port: int) -> None:
        self.root_dir = root_dir
        self.host = host
        self.preferred_port = preferred_port
        self._server: Optional[http.server.ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.bound_port: int = 0

    def __enter__(self) -> "LocalStaticServer":
        handler_cls = functools.partial(_QuietStaticHandler, directory=str(self.root_dir))
        try:
            self._server = http.server.ThreadingHTTPServer((self.host, self.preferred_port), handler_cls)
        except OSError:
            self._server = http.server.ThreadingHTTPServer((self.host, 0), handler_cls)
        self.bound_port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


class ArtifactMuxer:
    """FFmpeg transcoder, vertical overlay renderer, and FFprobe verifier."""

    def __init__(self, grid: RecordingGrid) -> None:
        self.grid = grid
        self.ffmpeg_bin = str(grid.runtime["ffmpeg_bin"])
        self.ffprobe_bin = str(grid.runtime["ffprobe_bin"])
        self.timeout_sec = int(grid.param("subprocess_timeout_sec"))
        self.hash_chunk_bytes = int(grid.param("hash_chunk_bytes"))
        self.rounding_decimals = int(grid.param("rounding_decimals"))

    def _load_font(self, primary_key: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        candidates = [
            str(self.grid.runtime.get(primary_key, "")),
            str(self.grid.runtime.get("font_fallback_path", "")),
        ]
        for candidate in candidates:
            if candidate and Path(candidate).exists():
                return ImageFont.truetype(candidate, size=size)
        return ImageFont.load_default()

    def render_vertical_overlay(
        self,
        target_spec: Dict[str, Any],
        output_png_path: Path,
    ) -> Path:
        """Render transparent vertical RGBA frame with title, border, and engine callout."""
        vw = int(self.grid.param("vertical_width"))
        vh = int(self.grid.param("vertical_height"))
        cw = int(self.grid.param("vertical_center_width"))
        ch = int(self.grid.param("vertical_center_height"))
        border_px = int(self.grid.param("vertical_border_px"))
        two = int(self.grid.param("two_factor"))
        half = float(self.grid.param("half_factor"))
        cmax = int(self.grid.param("color_channel_max"))

        panel_r = int(self.grid.param("rgb_dark_panel_r"))
        panel_g = int(self.grid.param("rgb_dark_panel_g"))
        panel_b = int(self.grid.param("rgb_dark_panel_b"))
        panel_a = int(self.grid.param("vertical_panel_alpha"))
        accent_a = int(self.grid.param("vertical_accent_alpha"))
        text_a = int(self.grid.param("vertical_text_alpha"))
        sub_a = int(self.grid.param("vertical_subtext_alpha"))
        shadow_px = int(self.grid.param("vertical_shadow_offset_px"))
        shadow_a = int(self.grid.param("vertical_shadow_alpha"))

        accent_list = list(target_spec.get("accent_rgb", [cmax, cmax, cmax]))
        acc_r, acc_g, acc_b = int(accent_list[0]), int(accent_list[1]), int(accent_list[-1])
        accent_rgba = (acc_r, acc_g, acc_b, accent_a)
        panel_rgba = (panel_r, panel_g, panel_b, panel_a)
        text_rgba = (cmax, cmax, cmax, text_a)
        sub_rgba = (cmax, cmax, cmax, sub_a)
        shadow_rgba = (0, 0, 0, shadow_a)

        canvas = Image.new("RGBA", (vw, vh), (0, 0, 0, 0))
        draw = ImageDraw.Draw(canvas)

        # Subtle center gameplay window top and bottom accent framing bars
        center_x0 = (vw - cw) // two
        center_y0 = (vh - ch) // two
        center_x1 = center_x0 + cw - 1
        center_y1 = center_y0 + ch - 1
        draw.rectangle(
            [center_x0, center_y0 - border_px, center_x1, center_y0],
            fill=accent_rgba,
        )
        draw.rectangle(
            [center_x0, center_y1, center_x1, center_y1 + border_px],
            fill=accent_rgba,
        )

        # Fonts
        title_font = self._load_font("font_bold_path", int(self.grid.param("vertical_title_font_size")))
        subtitle_font = self._load_font(
            "font_regular_path", int(self.grid.param("vertical_subtitle_font_size"))
        )
        badge_font = self._load_font("font_bold_path", int(self.grid.param("vertical_badge_font_size")))
        footer_font = self._load_font("font_regular_path", int(self.grid.param("vertical_footer_font_size")))

        def draw_centered_text(text: str, y_pos: int, font: Any, fill: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
            tw = right - left
            th = bottom - top
            x_pos = int(round((float(vw) - float(tw)) * half))
            draw.text((x_pos + shadow_px, y_pos + shadow_px), text, font=font, fill=shadow_rgba)
            draw.text((x_pos, y_pos), text, font=font, fill=fill)
            return x_pos, y_pos, x_pos + tw, y_pos + th

        display_label = str(target_spec.get("display_label", target_spec.get("id", "SIMULATION")))
        subtitle = str(target_spec.get("subtitle", ""))
        engine_label = str(target_spec.get("engine_label", "LIVE HARDWARE ENGINE"))
        footer_text = str(self.grid.runtime.get("vertical_callout_footer", "LIVE ENGINE"))

        # Top title and subtitle
        draw_centered_text(display_label, int(self.grid.param("vertical_top_title_y")), title_font, text_rgba)
        if subtitle:
            draw_centered_text(
                subtitle, int(self.grid.param("vertical_top_subtitle_y")), subtitle_font, sub_rgba
            )

        # Accent divider bar beneath header
        div_w = int(self.grid.param("vertical_divider_width"))
        div_h = int(self.grid.param("vertical_divider_height"))
        div_y = int(self.grid.param("vertical_divider_y"))
        div_x0 = (vw - div_w) // two
        draw.rectangle([div_x0, div_y, div_x0 + div_w, div_y + div_h], fill=accent_rgba)

        # Bottom engine callout pill
        pad_x = int(self.grid.param("vertical_pill_padding_x"))
        pad_y = int(self.grid.param("vertical_pill_padding_y"))
        radius = int(self.grid.param("vertical_pill_radius"))
        callout_y = int(self.grid.param("vertical_bottom_callout_y"))
        b_left, b_top, b_right, b_bottom = draw.textbbox((0, 0), engine_label, font=badge_font)
        badge_w = b_right - b_left
        badge_h = b_bottom - b_top
        pill_x0 = int(round((float(vw) - float(badge_w)) * half)) - pad_x
        pill_x1 = pill_x0 + badge_w + pad_x * two
        pill_y0 = callout_y - pad_y
        pill_y1 = callout_y + badge_h + pad_y
        draw.rounded_rectangle(
            [pill_x0, pill_y0, pill_x1, pill_y1],
            radius=radius,
            fill=panel_rgba,
            outline=accent_rgba,
            width=border_px,
        )
        draw_centered_text(engine_label, callout_y, badge_font, text_rgba)

        # Bottom live-engine footer callout
        draw_centered_text(
            footer_text,
            int(self.grid.param("vertical_bottom_footer_y")),
            footer_font,
            accent_rgba,
        )

        output_png_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(str(output_png_path), format="PNG")
        return output_png_path

    def _run_subprocess(self, cmd: Sequence[str], label: str) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"{label} failed with exit code {proc.returncode}: {proc.stderr.strip()}"
            )
        return proc

    def transcode_master_16x9(
        self,
        raw_video_path: Path,
        audio_wav_path: Path,
        output_mp4_path: Path,
    ) -> Path:
        """Mux raw browser WebM and procedural stereo WAV into 16x9 H.264/AAC MP4."""
        output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
        width = int(self.grid.param("viewport_width"))
        height = int(self.grid.param("viewport_height"))
        fps = int(self.grid.param("capture_fps"))
        crf = int(self.grid.param("ffmpeg_crf"))
        preset = str(self.grid.param("ffmpeg_preset"))
        audio_kbps = int(self.grid.param("audio_bitrate_kbps"))
        audio_sr = int(self.grid.param("audio_sample_rate_hz"))
        audio_ch = int(self.grid.param("audio_channels"))

        vf_template = str(self.grid.runtime["master_video_filter_template"])
        vf_expr = vf_template.format(width=width, height=height)

        cmd = [
            self.ffmpeg_bin,
            "-y",
            "-fflags",
            "+genpts",
            "-i",
            str(raw_video_path),
            "-i",
            str(audio_wav_path),
            "-vf",
            vf_expr,
            "-fps_mode",
            "cfr",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            f"{audio_kbps}k",
            "-ar",
            str(audio_sr),
            "-ac",
            str(audio_ch),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-shortest",
            "-movflags",
            "+faststart",
            str(output_mp4_path),
        ]
        self._run_subprocess(cmd, f"FFmpeg 16x9 mux ({output_mp4_path.name})")
        return output_mp4_path

    def transcode_vertical_9x16(
        self,
        master_mp4_path: Path,
        audio_wav_path: Path,
        overlay_png_path: Path,
        output_mp4_path: Path,
    ) -> Path:
        """Render 9x16 vertical cut with blurred background, sharp center gameplay, and overlay."""
        output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
        vw = int(self.grid.param("vertical_width"))
        vh = int(self.grid.param("vertical_height"))
        vfps = int(self.grid.param("vertical_fps"))
        cw = int(self.grid.param("vertical_center_width"))
        ch = int(self.grid.param("vertical_center_height"))
        blur_sigma = float(self.grid.param("vertical_bg_blur_sigma"))
        bg_brightness = float(self.grid.param("vertical_bg_brightness"))
        bg_saturation = float(self.grid.param("vertical_bg_saturation"))
        crf = int(self.grid.param("ffmpeg_crf"))
        preset = str(self.grid.param("ffmpeg_preset"))
        audio_kbps = int(self.grid.param("audio_bitrate_kbps"))
        audio_sr = int(self.grid.param("audio_sample_rate_hz"))
        audio_ch = int(self.grid.param("audio_channels"))

        fc_template = str(self.grid.runtime["vertical_filter_complex_template"])
        filter_complex = fc_template.format(
            vw=vw,
            vh=vh,
            vfps=vfps,
            cw=cw,
            ch=ch,
            blur_sigma=blur_sigma,
            bg_brightness=bg_brightness,
            bg_saturation=bg_saturation,
        )

        cmd = [
            self.ffmpeg_bin,
            "-y",
            "-i",
            str(master_mp4_path),
            "-i",
            str(audio_wav_path),
            "-i",
            str(overlay_png_path),
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            f"{audio_kbps}k",
            "-ar",
            str(audio_sr),
            "-ac",
            str(audio_ch),
            "-shortest",
            "-movflags",
            "+faststart",
            str(output_mp4_path),
        ]
        self._run_subprocess(cmd, f"FFmpeg 9x16 vertical mux ({output_mp4_path.name})")
        return output_mp4_path

    def probe_and_verify(
        self,
        mp4_path: Path,
        expected_width: int,
        expected_height: int,
        expected_duration_sec: float,
    ) -> Dict[str, Any]:
        """Run ffprobe stream/duration verification and compute SHA-256 digest."""
        cmd = [
            self.ffprobe_bin,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(mp4_path),
        ]
        proc = self._run_subprocess(cmd, f"FFprobe ({mp4_path.name})")
        payload = json.loads(proc.stdout)
        streams = list(payload.get("streams", []))
        fmt = dict(payload.get("format", {}))

        video_stream: Optional[Dict[str, Any]] = None
        audio_stream: Optional[Dict[str, Any]] = None
        for stream in streams:
            codec_type = stream.get("codec_type")
            if codec_type == "video" and video_stream is None:
                video_stream = stream
            elif codec_type == "audio" and audio_stream is None:
                audio_stream = stream

        errors: List[str] = []
        if video_stream is None:
            errors.append("Missing video stream")
        if audio_stream is None:
            errors.append("Missing audio stream")

        duration = float(fmt.get("duration", 0.0))
        min_dur = expected_duration_sec * float(self.grid.param("min_duration_ratio"))
        if duration < min_dur:
            errors.append(f"Duration {duration}s below minimum threshold {min_dur}s")

        width = int(video_stream.get("width", 0)) if video_stream else 0
        height = int(video_stream.get("height", 0)) if video_stream else 0
        video_codec = str(video_stream.get("codec_name", "")) if video_stream else ""
        pix_fmt = str(video_stream.get("pix_fmt", "")) if video_stream else ""
        fps = _parse_frame_rate(str(video_stream.get("r_frame_rate", "0/1"))) if video_stream else 0.0
        audio_codec = str(audio_stream.get("codec_name", "")) if audio_stream else ""
        audio_sr = int(audio_stream.get("sample_rate", 0)) if audio_stream else 0
        audio_ch = int(audio_stream.get("channels", 0)) if audio_stream else 0

        if width != expected_width or height != expected_height:
            errors.append(
                f"Resolution mismatch: expected {expected_width}x{expected_height}, got {width}x{height}"
            )
        if video_codec != "h264":
            errors.append(f"Unexpected video codec '{video_codec}', expected 'h264'")
        if pix_fmt != "yuv420p":
            errors.append(f"Unexpected pixel format '{pix_fmt}', expected 'yuv420p'")
        if audio_codec != "aac":
            errors.append(f"Unexpected audio codec '{audio_codec}', expected 'aac'")

        size_bytes = mp4_path.stat().st_size if mp4_path.exists() else 0
        sha256 = compute_file_sha256(mp4_path, self.hash_chunk_bytes) if mp4_path.exists() else ""

        return {
            "path": str(mp4_path),
            "size_bytes": size_bytes,
            "sha256": sha256,
            "duration_sec": round(duration, self.rounding_decimals),
            "width": width,
            "height": height,
            "fps": round(fps, self.rounding_decimals),
            "video_codec": video_codec,
            "pix_fmt": pix_fmt,
            "audio_codec": audio_codec,
            "audio_sample_rate_hz": audio_sr,
            "audio_channels": audio_ch,
            "verified": len(errors) == 0,
            "verification_errors": errors,
        }

    def mux_all(
        self,
        target_spec: Dict[str, Any],
        raw_video_path: Path,
        audio_wav_path: Path,
        master_mp4_path: Path,
        vertical_mp4_path: Path,
        overlay_png_path: Path,
        expected_duration_sec: float,
    ) -> Dict[str, Any]:
        """Execute full 16x9 + 9x16 transcode and ffprobe verification workflow."""
        self.transcode_master_16x9(raw_video_path, audio_wav_path, master_mp4_path)
        self.render_vertical_overlay(target_spec, overlay_png_path)
        self.transcode_vertical_9x16(master_mp4_path, audio_wav_path, overlay_png_path, vertical_mp4_path)

        master_probe = self.probe_and_verify(
            master_mp4_path,
            expected_width=int(self.grid.param("viewport_width")),
            expected_height=int(self.grid.param("viewport_height")),
            expected_duration_sec=expected_duration_sec,
        )
        vertical_probe = self.probe_and_verify(
            vertical_mp4_path,
            expected_width=int(self.grid.param("vertical_width")),
            expected_height=int(self.grid.param("vertical_height")),
            expected_duration_sec=expected_duration_sec,
        )
        return {
            "master_16x9": master_probe,
            "vertical_9x16": vertical_probe,
        }


class TelemetryEvaluator:
    """Evaluates per-target playtest health and aggregates master reports."""

    def __init__(self, grid: RecordingGrid) -> None:
        self.grid = grid
        self.rounding_decimals = int(grid.param("rounding_decimals"))
        self.json_indent = int(grid.param("json_indent"))

    def evaluate_run(self, record: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate frames, runtime errors, audio quality, and media verification."""
        failures: List[str] = list(record.get("errors", []))
        min_frames = int(self.grid.param("min_valid_frames"))
        raf_frames = int(record.get("raf_frame_count", 0))
        if raf_frames < min_frames:
            failures.append(f"Rendered frame count {raf_frames} below minimum {min_frames}")

        page_errors = list(record.get("page_errors", []))
        if page_errors:
            failures.append(f"Uncaught page errors detected: {len(page_errors)}")

        console_errors = list(record.get("console_errors", []))
        if console_errors:
            failures.append(f"Console/WebGL errors detected: {len(console_errors)}")

        request_failures = list(record.get("request_failures", []))
        if request_failures:
            failures.append(f"Failed local asset requests detected: {len(request_failures)}")

        final_tel = record.get("final_game_telemetry", {})
        if isinstance(final_tel, dict) and int(final_tel.get("webglErrors", 0)) > 0:
            failures.append(f"Engine reported WebGL errors: {final_tel.get('webglErrors')}")

        audio_meta = record.get("audio_synthesis", {})
        if isinstance(audio_meta, dict) and int(audio_meta.get("clipping_samples", 0)) > 0:
            failures.append("Audio synthesis produced clipping samples")

        artifacts = record.get("artifacts", {})
        for key in ("master_16x9", "vertical_9x16"):
            probe = artifacts.get(key)
            if not isinstance(probe, dict) or not probe.get("verified", False):
                probe_errs = probe.get("verification_errors", ["missing artifact"]) if isinstance(probe, dict) else ["missing artifact"]
                failures.append(f"Artifact '{key}' failed verification: {probe_errs}")

        return len(failures) == 0, failures

    def aggregate_master_reports(self, telemetry_dir: Path) -> Dict[str, Any]:
        """Scan all telemetry files in directory and write master JSON + Markdown reports."""
        telemetry_dir.mkdir(parents=True, exist_ok=True)
        pattern = str(self.grid.runtime.get("telemetry_glob_pattern", "*_telemetry.json"))
        summary_name = str(self.grid.runtime.get("master_summary_json", "MASTER_PLAYTEST_SUMMARY.json"))
        report_name = str(self.grid.runtime.get("master_report_md", "MASTER_PLAYTEST_REPORT.md"))

        entries: List[Dict[str, Any]] = []
        for path in sorted(telemetry_dir.glob(pattern)):
            if path.name == summary_name:
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data.setdefault("source_telemetry_file", str(path))
                    entries.append(data)
            except (OSError, json.JSONDecodeError) as exc:
                entries.append(
                    {
                        "target_id": path.stem,
                        "status": "failed",
                        "errors": [f"Malformed telemetry file {path.name}: {exc}"],
                        "source_telemetry_file": str(path),
                    }
                )

        passed_count = sum(1 for item in entries if str(item.get("status", "")).lower() in ("passed", "ok", "pass"))
        failed_count = len(entries) - passed_count

        summary: Dict[str, Any] = {
            "schema_id": self.grid.schema_id,
            "grid_id": self.grid.grid_id,
            "ledger_state": self.grid.ledger_state,
            "generated_at_utc": _utc_now_iso(),
            "total_targets": len(entries),
            "passed_targets": passed_count,
            "failed_targets": failed_count,
            "all_passed": len(entries) > 0 and failed_count == 0,
            "targets": entries,
        }

        summary_path = telemetry_dir / summary_name
        summary_path.write_text(
            json.dumps(summary, indent=self.json_indent, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        report_md = self._format_markdown_report(summary)
        report_path = telemetry_dir / report_name
        report_path.write_text(report_md, encoding="utf-8")
        return {
            "summary_json": str(summary_path),
            "report_md": str(report_path),
            "total_targets": len(entries),
            "passed_targets": passed_count,
            "failed_targets": failed_count,
        }

    def _format_markdown_report(self, summary: Dict[str, Any]) -> str:
        lines: List[str] = [
            "# Master Playtest and Capture Report",
            "",
            f"- Generated UTC: `{summary['generated_at_utc']}`",
            f"- Grid ID: `{summary['grid_id']}` (ledger state: `{summary['ledger_state']}`)",
            f"- Targets Evaluated: `{summary['total_targets']}` (`{summary['passed_targets']}` passed, `{summary['failed_targets']}` failed)",
            "",
            "## Target Overview",
            "",
            "| Target ID | Label | Status | Frames | Measured FPS | Audio Events | 16x9 Verified | 9x16 Verified |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | --- |",
        ]

        for entry in summary["targets"]:
            tid = str(entry.get("target_id", entry.get("id", "unknown")))
            label = str(entry.get("display_label", tid))
            status = str(entry.get("status", "unknown")).upper()
            frames = entry.get("raf_frame_count", entry.get("frame_count", entry.get("frames", 0)))
            fps = entry.get("measured_fps", entry.get("avg_fps", entry.get("fps", 0.0)))
            audio_ev = entry.get("audio_event_count", 0)
            artifacts = entry.get("artifacts", {})
            m16 = artifacts.get("master_16x9", {}) if isinstance(artifacts, dict) else {}
            v9 = artifacts.get("vertical_9x16", {}) if isinstance(artifacts, dict) else {}
            m16_ok = "YES" if m16.get("verified") else "N/A"
            v9_ok = "YES" if v9.get("verified") else "N/A"
            lines.append(
                f"| `{tid}` | {label} | `{status}` | {frames} | {fps} | {audio_ev} | {m16_ok} | {v9_ok} |"
            )

        lines.extend(["", "## Artifact Checksums and Details", ""])
        for entry in summary["targets"]:
            tid = str(entry.get("target_id", entry.get("id", "unknown")))
            lines.append(f"### `{tid}`")
            lines.append(f"- Status: `{entry.get('status', 'unknown')}`")
            if entry.get("gpu_renderer"):
                lines.append(f"- GPU Renderer: `{entry['gpu_renderer']}`")
            artifacts = entry.get("artifacts", {})
            if isinstance(artifacts, dict):
                for key in ("master_16x9", "vertical_9x16"):
                    probe = artifacts.get(key)
                    if isinstance(probe, dict):
                        lines.append(
                            f"- `{key}`: `{probe.get('path', '')}` "
                            f"({probe.get('width', 0)}x{probe.get('height', 0)}, "
                            f"{probe.get('duration_sec', 0.0)}s, "
                            f"sha256 `{probe.get('sha256', '')}`)"
                        )
            screenshots = entry.get("screenshots", [])
            if isinstance(screenshots, list) and screenshots:
                lines.append(f"- Screenshots: `{len(screenshots)}` PNG frames captured")
            errs = entry.get("failure_reasons", entry.get("errors", []))
            if isinstance(errs, list) and errs:
                lines.append("- Diagnostics:")
                for err in errs:
                    lines.append(f"  - {err}")
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"


class CapturePipeline:
    """In-browser hardware GPU canvas capture via Playwright and MediaRecorder."""

    def __init__(self, grid: RecordingGrid) -> None:
        self.grid = grid
        self.handle_name = str(grid.runtime["global_handle_name"])
        self.ms_per_sec = float(grid.param("ms_per_sec"))
        self.rounding_decimals = int(grid.param("rounding_decimals"))

    def _transfer_blob_to_file(self, page: Any, output_path: Path, byte_length: int) -> int:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        timeout_ms = int(self.grid.param("page_load_timeout_ms"))

        # Primary zero-copy browser download stream
        try:
            with page.expect_download(timeout=timeout_ms) as dl_info:
                page.evaluate(
                    """(filename) => {
                        const state = window.__TELEION_CAPTURE__;
                        const url = URL.createObjectURL(state.blob);
                        state.downloadUrl = url;
                        const anchor = document.createElement('a');
                        anchor.href = url;
                        anchor.download = filename;
                        anchor.style.display = 'none';
                        document.body.appendChild(anchor);
                        anchor.click();
                        anchor.remove();
                    }""",
                    output_path.name,
                )
            dl_info.value.save_as(str(output_path))
            if output_path.exists() and output_path.stat().st_size > 0:
                return int(output_path.stat().st_size)
        except Exception:
            pass

        # Chunked base64 fallback so large WebM blobs never hit IPC limits
        chunk_bytes = int(self.grid.param("transfer_chunk_bytes"))
        written = 0
        with output_path.open("wb") as handle:
            offset = 0
            while offset < byte_length:
                end = min(byte_length, offset + chunk_bytes)
                b64_chunk = page.evaluate(
                    """async (bounds) => {
                        const blob = window.__TELEION_CAPTURE__.blob.slice(bounds.start, bounds.end);
                        const buf = await blob.arrayBuffer();
                        const bytes = new Uint8Array(buf);
                        let binary = '';
                        const step = bounds.step;
                        for (let i = 0; i < bytes.length; i += step) {
                            const sub = bytes.subarray(i, Math.min(i + step, bytes.length));
                            binary += String.fromCharCode.apply(null, sub);
                        }
                        return btoa(binary);
                    }""",
                    {
                        "start": offset,
                        "end": end,
                        "step": int(self.grid.param("hash_chunk_bytes")),
                    },
                )
                raw = base64.b64decode(b64_chunk)
                handle.write(raw)
                written += len(raw)
                offset = end
        return written

    def capture_target(
        self,
        browser: Any,
        target_spec: Dict[str, Any],
        url: str,
        duration_sec: float,
        raw_webm_path: Path,
        screenshots_dir: Path,
    ) -> Dict[str, Any]:
        """Open target URL in GPU Chromium, record WebM, capture screenshots, collect telemetry."""
        target_id = str(target_spec["id"])
        viewport_w = int(self.grid.param("viewport_width"))
        viewport_h = int(self.grid.param("viewport_height"))
        capture_fps = int(self.grid.param("capture_fps"))
        video_bitrate = int(self.grid.param("video_bitrate_bps"))
        warmup_ms = int(self.grid.param("warmup_delay_ms"))
        page_timeout_ms = int(self.grid.param("page_load_timeout_ms"))
        ready_timeout_ms = int(self.grid.param("canvas_ready_timeout_ms"))
        ready_step_ms = int(self.grid.param("canvas_poll_step_ms"))
        poll_ms = int(self.grid.param("telemetry_poll_interval_ms"))
        timeslice_ms = int(self.grid.param("media_recorder_timeslice_ms"))
        post_stop_ms = int(self.grid.param("post_stop_grace_ms"))
        shot_count = int(self.grid.param("screenshot_sample_count"))
        pad_width = int(self.grid.param("screenshot_pad_width"))
        mime_candidates = list(self.grid.runtime["media_recorder_mime_candidates"])

        console_errors: List[str] = []
        page_errors: List[str] = []
        request_failures: List[str] = []
        errors: List[str] = []
        telemetry_samples: List[Dict[str, Any]] = []
        screenshots: List[str] = []
        audio_events: List[Dict[str, Any]] = []
        final_telemetry: Dict[str, Any] = {}
        gpu_renderer = ""
        capture_mime = ""
        raf_frames = 0
        recorded_sec = 0.0
        raw_bytes = 0

        context = browser.new_context(
            viewport={"width": viewport_w, "height": viewport_h},
            accept_downloads=True,
            device_scale_factor=1,
        )
        page = context.new_page()

        def on_console(msg: Any) -> None:
            text = str(msg.text)
            lower = text.lower()
            if msg.type == "error":
                console_errors.append(text)
            elif "webgl" in lower and ("error" in lower or "context lost" in lower or "failed" in lower):
                console_errors.append(f"[{msg.type}] {text}")

        def on_pageerror(exc: Any) -> None:
            page_errors.append(str(exc))

        def on_requestfailed(req: Any) -> None:
            failure = req.failure if hasattr(req, "failure") else "failed"
            request_failures.append(f"{req.url} ({failure})")

        page.on("console", on_console)
        page.on("pageerror", on_pageerror)
        page.on("requestfailed", on_requestfailed)

        try:
            page.goto(url, wait_until="domcontentloaded", timeout=page_timeout_ms)

            # Wait for window.__FORGE_GAME__ and valid capture <canvas>
            ready_deadline = time.monotonic() + (float(ready_timeout_ms) / self.ms_per_sec)
            ready_info: Dict[str, Any] = {"ready": False}
            while time.monotonic() < ready_deadline:
                ready_info = page.evaluate(
                    """(handleName) => {
                        const api = window[handleName];
                        if (!api || typeof api.getCaptureCanvas !== 'function') {
                            return { ready: false, reason: 'missing_handle' };
                        }
                        const canvas = api.getCaptureCanvas();
                        if (!(canvas instanceof HTMLCanvasElement)) {
                            return { ready: false, reason: 'invalid_canvas' };
                        }
                        if (canvas.width <= 0 || canvas.height <= 0) {
                            return { ready: false, reason: 'zero_dimensions' };
                        }
                        return {
                            ready: true,
                            canvasWidth: canvas.width,
                            canvasHeight: canvas.height,
                            hasTelemetry: typeof api.getTelemetry === 'function',
                            hasAudioEvents: typeof api.getAudioEvents === 'function'
                        };
                    }""",
                    self.handle_name,
                )
                if ready_info.get("ready"):
                    break
                page.wait_for_timeout(ready_step_ms)

            if not ready_info.get("ready"):
                reason = ready_info.get("reason", "timeout")
                errors.append(
                    f"Target handle window.{self.handle_name} or capture canvas not ready ({reason})"
                )
                return {
                    "target_id": target_id,
                    "gpu_renderer": gpu_renderer,
                    "capture_mime_type": capture_mime,
                    "raf_frame_count": 0,
                    "recorded_duration_sec": 0.0,
                    "measured_fps": 0.0,
                    "raw_webm_bytes": 0,
                    "screenshots": screenshots,
                    "audio_events": audio_events,
                    "telemetry_samples": telemetry_samples,
                    "final_game_telemetry": final_telemetry,
                    "console_errors": console_errors,
                    "page_errors": page_errors,
                    "request_failures": request_failures,
                    "errors": errors,
                }

            # Probe WebGL GPU hardware renderer without touching the game canvas
            gpu_renderer = str(
                page.evaluate(
                    """() => {
                        try {
                            const probe = document.createElement('canvas');
                            const gl = probe.getContext('webgl2') || probe.getContext('webgl');
                            if (!gl) return 'none';
                            const dbg = gl.getExtension('WEBGL_debug_renderer_info');
                            const name = dbg
                                ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)
                                : gl.getParameter(gl.RENDERER);
                            const lose = gl.getExtension('WEBGL_lose_context');
                            if (lose) lose.loseContext();
                            return String(name || 'unknown');
                        } catch (err) {
                            return 'probe_error';
                        }
                    }"""
                )
            )

            # Ensure autopilot is explicitly engaged if supported by contract
            page.evaluate(
                """(handleName) => {
                    const api = window[handleName];
                    if (api && typeof api.setAutopilot === 'function') {
                        api.setAutopilot(true);
                    }
                }""",
                self.handle_name,
            )

            # Warmup delay for shader compilation and simulation startup
            page.wait_for_timeout(warmup_ms)

            # Snapshot pre-capture audio baseline for frame-accurate event timestamp alignment
            pre_audio_baseline = page.evaluate(
                """(handleName) => {
                    const api = window[handleName];
                    let count = 0;
                    let maxT = 0;
                    try {
                        if (api && typeof api.getAudioEvents === 'function') {
                            const list = api.getAudioEvents();
                            if (Array.isArray(list)) {
                                count = list.length;
                                for (const item of list) {
                                    if (item && typeof item.t === 'number' && item.t > maxT) {
                                        maxT = item.t;
                                    }
                                }
                            }
                        }
                    } catch (_err) {}
                    return { count, maxT };
                }""",
                self.handle_name,
            )
            pre_event_count = int(pre_audio_baseline.get("count", 0))
            pre_event_max_t = float(pre_audio_baseline.get("maxT", 0.0))

            # Start in-browser captureStream + MediaRecorder
            start_res = page.evaluate(
                """(cfg) => {
                    const api = window[cfg.handleName];
                    const canvas = api.getCaptureCanvas();
                    if (typeof canvas.captureStream !== 'function') {
                        return { started: false, error: 'captureStream_unsupported' };
                    }
                    let chosenMime = '';
                    for (const candidate of cfg.mimeCandidates) {
                        if (typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported(candidate)) {
                            chosenMime = candidate;
                            break;
                        }
                    }
                    const stream = canvas.captureStream(cfg.captureFps);
                    const opts = { videoBitsPerSecond: cfg.videoBitrateBps };
                    if (chosenMime) {
                        opts.mimeType = chosenMime;
                    }
                    const recorder = new MediaRecorder(stream, opts);
                    const state = {
                        recorder,
                        stream,
                        chunks: [],
                        mimeType: recorder.mimeType || chosenMime || 'video/webm',
                        startedAt: performance.now(),
                        stoppedAt: 0,
                        rafFrames: 0,
                        rafActive: true,
                        blob: null,
                        downloadUrl: null,
                        recorderError: null
                    };
                    recorder.ondataavailable = (ev) => {
                        if (ev.data && ev.data.size > 0) {
                            state.chunks.push(ev.data);
                        }
                    };
                    recorder.onerror = (ev) => {
                        state.recorderError = String((ev && ev.error && ev.error.message) || 'mediarecorder_error');
                    };
                    const tick = () => {
                        if (!state.rafActive) return;
                        state.rafFrames += 1;
                        requestAnimationFrame(tick);
                    };
                    requestAnimationFrame(tick);
                    recorder.start(cfg.timesliceMs);
                    window.__TELEION_CAPTURE__ = state;
                    return { started: true, mimeType: state.mimeType };
                }""",
                {
                    "handleName": self.handle_name,
                    "captureFps": capture_fps,
                    "videoBitrateBps": video_bitrate,
                    "timesliceMs": timeslice_ms,
                    "mimeCandidates": mime_candidates,
                },
            )

            if not start_res.get("started"):
                errors.append(f"MediaRecorder failed to start: {start_res.get('error', 'unknown')}")
                return {
                    "target_id": target_id,
                    "gpu_renderer": gpu_renderer,
                    "capture_mime_type": capture_mime,
                    "raf_frame_count": 0,
                    "recorded_duration_sec": 0.0,
                    "measured_fps": 0.0,
                    "raw_webm_bytes": 0,
                    "screenshots": screenshots,
                    "audio_events": audio_events,
                    "telemetry_samples": telemetry_samples,
                    "final_game_telemetry": final_telemetry,
                    "console_errors": console_errors,
                    "page_errors": page_errors,
                    "request_failures": request_failures,
                    "errors": errors,
                }

            capture_mime = str(start_res.get("mimeType", ""))

            # Schedule evenly spaced screenshot milestones across the recording window
            screenshots_dir.mkdir(parents=True, exist_ok=True)
            shot_targets: List[Tuple[float, Path]] = []
            for idx in range(shot_count):
                frac = float(idx + 1) / float(shot_count + 1)
                shot_num = idx + 1
                shot_file = screenshots_dir / f"{target_id}_{shot_num:0{pad_width}d}.png"
                shot_targets.append((duration_sec * frac, shot_file))
            next_shot_idx = 0

            poll_sec = float(poll_ms) / self.ms_per_sec
            start_mono = time.monotonic()
            next_poll_mono = start_mono

            while True:
                elapsed = time.monotonic() - start_mono
                if elapsed >= duration_sec:
                    break

                if next_shot_idx < len(shot_targets) and elapsed >= shot_targets[next_shot_idx][0]:
                    shot_path = shot_targets[next_shot_idx][1]
                    page.screenshot(path=str(shot_path), type="png")
                    screenshots.append(str(shot_path))
                    next_shot_idx += 1

                now_mono = time.monotonic()
                if now_mono >= next_poll_mono:
                    snap = page.evaluate(
                        """(handleName) => {
                            const api = window[handleName];
                            if (!api || typeof api.getTelemetry !== 'function') return {};
                            try {
                                return api.getTelemetry() || {};
                            } catch (err) {
                                return { telemetry_error: String(err) };
                            }
                        }""",
                        self.handle_name,
                    )
                    telemetry_samples.append(
                        {
                            "t_sec": round(now_mono - start_mono, self.rounding_decimals),
                            "snapshot": snap,
                        }
                    )
                    next_poll_mono = now_mono + poll_sec

                remaining = duration_sec - (time.monotonic() - start_mono)
                if remaining <= 0.0:
                    break
                sleep_ms = int(round(min(poll_sec, remaining) * self.ms_per_sec))
                if sleep_ms > 0:
                    page.wait_for_timeout(sleep_ms)

            # Capture any remaining scheduled screenshot if timing shifted near end
            while next_shot_idx < len(shot_targets):
                shot_path = shot_targets[next_shot_idx][1]
                page.screenshot(path=str(shot_path), type="png")
                screenshots.append(str(shot_path))
                next_shot_idx += 1

            # Finalize MediaRecorder cleanly
            stop_res = page.evaluate(
                """async () => {
                    const state = window.__TELEION_CAPTURE__;
                    state.rafActive = false;
                    const stopPromise = new Promise((resolve) => {
                        state.recorder.onstop = () => {
                            state.stoppedAt = performance.now();
                            state.blob = new Blob(state.chunks, { type: state.mimeType });
                            resolve();
                        };
                    });
                    if (state.recorder.state === 'recording') {
                        try { state.recorder.requestData(); } catch (_err) {}
                        state.recorder.stop();
                    } else {
                        state.stoppedAt = performance.now();
                        state.blob = new Blob(state.chunks, { type: state.mimeType });
                    }
                    await stopPromise;
                    for (const track of state.stream.getTracks()) {
                        track.stop();
                    }
                    return {
                        byteLength: state.blob ? state.blob.size : 0,
                        mimeType: state.mimeType,
                        rafFrames: state.rafFrames,
                        elapsedMs: Math.max(0, state.stoppedAt - state.startedAt),
                        recorderError: state.recorderError
                    };
                }"""
            )
            page.wait_for_timeout(post_stop_ms)

            raf_frames = int(stop_res.get("rafFrames", 0))
            recorded_sec = float(stop_res.get("elapsedMs", 0.0)) / self.ms_per_sec
            byte_length = int(stop_res.get("byteLength", 0))
            if stop_res.get("recorderError"):
                errors.append(f"MediaRecorder error: {stop_res['recorderError']}")

            # Collect final game telemetry and audio event log
            collected = page.evaluate(
                """(handleName) => {
                    const api = window[handleName];
                    let finalTel = {};
                    let events = [];
                    try {
                        if (api && typeof api.getTelemetry === 'function') {
                            finalTel = api.getTelemetry() || {};
                        }
                    } catch (err) {
                        finalTel = { telemetry_error: String(err) };
                    }
                    try {
                        if (api && typeof api.getAudioEvents === 'function') {
                            const raw = api.getAudioEvents();
                            if (Array.isArray(raw)) events = raw;
                        }
                    } catch (_err) {}
                    return { finalTelemetry: finalTel, audioEvents: events };
                }""",
                self.handle_name,
            )
            final_telemetry = dict(collected.get("finalTelemetry", {}))
            raw_events = [item for item in collected.get("audioEvents", []) if isinstance(item, dict)]
            if pre_event_count > 0 and len(raw_events) >= pre_event_count:
                sliced_events = raw_events[pre_event_count:]
            else:
                sliced_events = raw_events
            audio_events = []
            for item in sliced_events:
                ev_t = float(item.get("t", 0.0))
                if pre_event_max_t > 0.0 and ev_t >= pre_event_max_t:
                    ev_t = ev_t - pre_event_max_t
                audio_events.append(
                    {
                        "t": max(0.0, ev_t),
                        "type": str(item.get("type", self.grid.default_sfx_type)),
                        "intensity": float(item.get("intensity", 1.0)),
                    }
                )

            if byte_length <= 0:
                errors.append("MediaRecorder produced empty WebM buffer (0 bytes)")
            else:
                raw_bytes = self._transfer_blob_to_file(page, raw_webm_path, byte_length)
                if raw_bytes <= 0:
                    errors.append("Failed to persist recorded WebM bytes to disk")

            page.evaluate(
                """() => {
                    const state = window.__TELEION_CAPTURE__;
                    if (state && state.downloadUrl) {
                        URL.revokeObjectURL(state.downloadUrl);
                    }
                    delete window.__TELEION_CAPTURE__;
                }"""
            )
        except Exception as exc:
            errors.append(f"Capture pipeline exception: {exc}")
        finally:
            context.close()

        measured_fps = (
            round(float(raf_frames) / recorded_sec, self.rounding_decimals)
            if recorded_sec > 0.0
            else 0.0
        )

        return {
            "target_id": target_id,
            "gpu_renderer": gpu_renderer,
            "capture_mime_type": capture_mime,
            "raf_frame_count": raf_frames,
            "recorded_duration_sec": round(recorded_sec, self.rounding_decimals),
            "measured_fps": measured_fps,
            "raw_webm_bytes": raw_bytes,
            "screenshots": screenshots,
            "audio_events": audio_events,
            "telemetry_samples": telemetry_samples,
            "final_game_telemetry": final_telemetry,
            "console_errors": console_errors,
            "page_errors": page_errors,
            "request_failures": request_failures,
            "errors": errors,
        }


class SimulationRunner:
    """End-to-end playtest, recording, audio synthesis, and verification coordinator."""

    def __init__(self, grid: RecordingGrid) -> None:
        self.grid = grid
        self.workspace_root = Path(str(grid.runtime["workspace_root"]))
        self.temp_dir = Path(str(grid.runtime["temp_dir"]))
        rec_root = self.workspace_root / str(grid.runtime["recordings_dir"])
        self.videos_dir = rec_root / str(grid.runtime["videos_subdir"])
        self.vertical_dir = rec_root / str(grid.runtime["vertical_subdir"])
        self.screenshots_dir = rec_root / str(grid.runtime["screenshots_subdir"])
        self.telemetry_dir = rec_root / str(grid.runtime["telemetry_subdir"])

        self.audio_synthesizer = AudioWaveformSynthesizer(grid)
        self.muxer = ArtifactMuxer(grid)
        self.evaluator = TelemetryEvaluator(grid)
        self.capture_pipeline = CapturePipeline(grid)

    def resolve_targets(self, targets_arg: str) -> List[str]:
        """Resolve CLI targets selector ('all' or comma-separated IDs)."""
        cleaned = str(targets_arg or "all").strip()
        if cleaned.lower() == "all":
            return self.grid.list_target_ids()
        selected = [part.strip() for part in cleaned.split(",") if part.strip()]
        for tid in selected:
            self.grid.get_target(tid)
        return selected

    def build_dry_run_plan(
        self,
        target_ids: Sequence[str],
        duration_sec: float,
        seed: int,
    ) -> Dict[str, Any]:
        """Construct a validated non-destructive execution plan without launching browsers."""
        ffmpeg_ok = Path(self.muxer.ffmpeg_bin).exists() or shutil.which(self.muxer.ffmpeg_bin) is not None
        ffprobe_ok = Path(self.muxer.ffprobe_bin).exists() or shutil.which(self.muxer.ffprobe_bin) is not None
        host = str(self.grid.runtime["host_bind"])
        port = int(self.grid.param("http_port"))
        query = str(self.grid.runtime["query_params_template"]).format(seed=seed)

        planned_targets: List[Dict[str, Any]] = []
        for tid in target_ids:
            spec = self.grid.get_target(tid)
            rel_path = str(spec["relative_path"])
            local_html = self.workspace_root / rel_path
            planned_targets.append(
                {
                    "target_id": tid,
                    "display_label": spec.get("display_label", tid),
                    "relative_path": rel_path,
                    "html_exists": local_html.exists(),
                    "url": f"http://{host}:{port}/{rel_path}{query}",
                    "master_16x9_output": str(self.videos_dir / f"{tid}_16x9.mp4"),
                    "vertical_9x16_output": str(self.vertical_dir / f"{tid}_9x16.mp4"),
                    "telemetry_output": str(self.telemetry_dir / f"{tid}_telemetry.json"),
                }
            )

        return {
            "mode": "dry_run",
            "schema_id": self.grid.schema_id,
            "grid_id": self.grid.grid_id,
            "ledger_state": self.grid.ledger_state,
            "grid_source": str(self.grid.source_path),
            "workspace_root": str(self.workspace_root),
            "ffmpeg_available": ffmpeg_ok,
            "ffprobe_available": ffprobe_ok,
            "resolved_parameters": {
                "viewport_width": int(self.grid.param("viewport_width")),
                "viewport_height": int(self.grid.param("viewport_height")),
                "capture_fps": int(self.grid.param("capture_fps")),
                "record_duration_sec": duration_sec,
                "video_bitrate_bps": int(self.grid.param("video_bitrate_bps")),
                "ffmpeg_crf": int(self.grid.param("ffmpeg_crf")),
                "vertical_width": int(self.grid.param("vertical_width")),
                "vertical_height": int(self.grid.param("vertical_height")),
                "vertical_fps": int(self.grid.param("vertical_fps")),
                "audio_sample_rate_hz": int(self.grid.param("audio_sample_rate_hz")),
                "audio_bitrate_kbps": int(self.grid.param("audio_bitrate_kbps")),
                "screenshot_sample_count": int(self.grid.param("screenshot_sample_count")),
                "warmup_delay_ms": int(self.grid.param("warmup_delay_ms")),
                "http_port": port,
                "seed": seed,
            },
            "targets": planned_targets,
        }

    def run_targets(
        self,
        target_ids: Sequence[str],
        duration_sec: float,
        seed: int,
    ) -> Dict[str, Any]:
        """Execute full hardware-GPU capture, audio synthesis, muxing, and reporting."""
        from playwright.sync_api import sync_playwright

        for directory in (self.videos_dir, self.vertical_dir, self.screenshots_dir, self.telemetry_dir):
            directory.mkdir(parents=True, exist_ok=True)

        host = str(self.grid.runtime["host_bind"])
        preferred_port = int(self.grid.param("http_port"))
        query = str(self.grid.runtime["query_params_template"]).format(seed=seed)
        chromium_args = list(self.grid.runtime["chromium_args"])
        extra_tail = float(self.grid.param("ffmpeg_mux_extra_tail_sec"))
        json_indent = int(self.grid.param("json_indent"))

        run_results: List[Dict[str, Any]] = []
        any_failed = False

        with LocalStaticServer(self.workspace_root, host, preferred_port) as server:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True, args=chromium_args)
                try:
                    for tid in target_ids:
                        spec = self.grid.get_target(tid)
                        rel_path = str(spec["relative_path"])
                        local_html = self.workspace_root / rel_path
                        url = f"http://{host}:{server.bound_port}/{rel_path}{query}"

                        record: Dict[str, Any] = {
                            "target_id": tid,
                            "display_label": spec.get("display_label", tid),
                            "subtitle": spec.get("subtitle", ""),
                            "engine_label": spec.get("engine_label", ""),
                            "timestamp_utc": _utc_now_iso(),
                            "seed": seed,
                            "target_duration_sec": duration_sec,
                            "url": url,
                            "status": "failed",
                            "errors": [],
                        }

                        if not local_html.exists():
                            record["errors"].append(f"Target entry file missing on disk: {local_html}")
                            record["failure_reasons"] = list(record["errors"])
                            any_failed = True
                        else:
                            raw_webm = self.temp_dir / f"{tid}_raw.webm"
                            audio_wav = self.temp_dir / f"{tid}_audio.wav"
                            overlay_png = self.temp_dir / f"{tid}_vertical_overlay.png"
                            master_mp4 = self.videos_dir / f"{tid}_16x9.mp4"
                            vertical_mp4 = self.vertical_dir / f"{tid}_9x16.mp4"

                            cap = self.capture_pipeline.capture_target(
                                browser=browser,
                                target_spec=spec,
                                url=url,
                                duration_sec=duration_sec,
                                raw_webm_path=raw_webm,
                                screenshots_dir=self.screenshots_dir,
                            )
                            record.update(cap)
                            audio_events = list(cap.get("audio_events", []))
                            record["audio_event_count"] = len(audio_events)

                            if not cap.get("errors") and raw_webm.exists() and raw_webm.stat().st_size > 0:
                                synth_dur = max(duration_sec, float(cap.get("recorded_duration_sec", duration_sec))) + extra_tail
                                try:
                                    audio_receipt = self.audio_synthesizer.synthesize_track(
                                        audio_events=audio_events,
                                        duration_sec=synth_dur,
                                        output_wav_path=audio_wav,
                                        target_id=tid,
                                    )
                                    record["audio_synthesis"] = audio_receipt
                                    artifacts = self.muxer.mux_all(
                                        target_spec=spec,
                                        raw_video_path=raw_webm,
                                        audio_wav_path=audio_wav,
                                        master_mp4_path=master_mp4,
                                        vertical_mp4_path=vertical_mp4,
                                        overlay_png_path=overlay_png,
                                        expected_duration_sec=duration_sec,
                                    )
                                    record["artifacts"] = artifacts
                                except Exception as exc:
                                    record["errors"].append(f"Audio/Mux pipeline failure: {exc}")

                            passed, failure_reasons = self.evaluator.evaluate_run(record)
                            record["status"] = "passed" if passed else "failed"
                            record["failure_reasons"] = failure_reasons
                            if not passed:
                                any_failed = True

                        telemetry_path = self.telemetry_dir / f"{tid}_telemetry.json"
                        telemetry_path.write_text(
                            json.dumps(record, indent=json_indent, sort_keys=True) + "\n",
                            encoding="utf-8",
                        )
                        run_results.append(
                            {
                                "target_id": tid,
                                "status": record["status"],
                                "telemetry_path": str(telemetry_path),
                                "raf_frame_count": record.get("raf_frame_count", 0),
                                "measured_fps": record.get("measured_fps", 0.0),
                                "failure_reasons": record.get("failure_reasons", []),
                            }
                        )
                finally:
                    browser.close()

        master_report = self.evaluator.aggregate_master_reports(self.telemetry_dir)
        return {
            "mode": "live_capture",
            "all_passed": not any_failed,
            "results": run_results,
            "master_report": master_report,
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automated GPU playtest runner, procedural audio mixer, and FFmpeg recorder."
    )
    parser.add_argument(
        "--targets",
        type=str,
        default="all",
        help="Target selection: 'all' or comma-separated target IDs from recording_grid.json",
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=None,
        help="Optional duration override in seconds (clamped to grid bounds)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional deterministic autopilot seed override",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate grid, targets, and tooling without launching browser or recording",
    )
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Rebuild master summary JSON and Markdown report from existing telemetry files",
    )
    parser.add_argument(
        "--grid",
        type=Path,
        default=None,
        help="Optional path to recording_grid.json",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    grid = RecordingGrid.load(args.grid)
    runner = SimulationRunner(grid)
    indent = int(grid.param("json_indent"))

    if args.aggregate_only:
        report = runner.evaluator.aggregate_master_reports(runner.telemetry_dir)
        print(json.dumps(report, indent=indent, sort_keys=True))
        return 0

    target_ids = runner.resolve_targets(args.targets)
    duration_sec = (
        float(grid.clamp_override("record_duration_sec", args.duration_sec))
        if args.duration_sec is not None
        else float(grid.param("record_duration_sec"))
    )
    seed = (
        int(grid.clamp_override("seed", args.seed))
        if args.seed is not None
        else int(grid.param("seed"))
    )

    if args.dry_run:
        plan = runner.build_dry_run_plan(target_ids, duration_sec, seed)
        print(json.dumps(plan, indent=indent, sort_keys=True))
        return 0

    outcome = runner.run_targets(target_ids, duration_sec, seed)
    print(json.dumps(outcome, indent=indent, sort_keys=True))
    return 0 if outcome["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
