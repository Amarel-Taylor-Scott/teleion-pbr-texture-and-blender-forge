#!/usr/bin/env python3
"""Procedural stereo audio synthesizer and NodeGrid loader.

Synthesizes a studio-clean, clipping-free stereo PCM WAV combining a
profile-driven musical bed (sidechained synth pad, detuned arpeggio,
sub-bass pulse, and soft-clipped drum groove) with sample-accurate
event-synced sound effects. Every numeric parameter is resolved from an
external verified NodeGrid configuration file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import wave
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal


DEFAULT_GRID_RELATIVE_PARTS = ("config", "recording_grid.json")
VERIFIED_LEDGER_STATE = "verified"


def default_grid_path() -> Path:
    """Resolve the default recording grid path relative to this script."""
    repo_root = Path(__file__).resolve().parent.parent
    result = repo_root
    for part in DEFAULT_GRID_RELATIVE_PARTS:
        result = result / part
    return result


def compute_file_sha256(file_path: Path, chunk_bytes: int) -> str:
    """Compute a streaming SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


class RecordingGrid:
    """Validated NodeGrid configuration container with bounds clamping."""

    def __init__(self, payload: Dict[str, Any], source_path: Path) -> None:
        self.source_path = source_path
        self.payload = payload
        self.schema_id = str(payload.get("schema_id", ""))
        self.grid_id = str(payload.get("grid_id", ""))
        self.generation = int(payload.get("generation", 0))
        self.ledger_state = str(payload.get("ledger_state", ""))
        self.parameters: Dict[str, Dict[str, Any]] = dict(payload.get("parameters", {}))
        self.constraints: List[Dict[str, Any]] = list(payload.get("constraints", []))
        self.runtime: Dict[str, Any] = dict(payload.get("runtime", {}))
        self.targets: Dict[str, Dict[str, Any]] = dict(payload.get("targets", {}))
        self.sfx_profiles: Dict[str, Dict[str, Any]] = dict(payload.get("sfx_profiles", {}))
        self.sfx_aliases: Dict[str, str] = dict(payload.get("sfx_aliases", {}))
        self.default_sfx_type: str = str(payload.get("default_sfx_type", "hit"))
        self._resolved: Dict[str, Any] = {}
        self._validate_and_resolve()

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "RecordingGrid":
        """Load and validate a RecordingGrid JSON file."""
        grid_path = Path(path) if path is not None else default_grid_path()
        if not grid_path.exists():
            raise FileNotFoundError(f"Recording grid file not found: {grid_path}")
        raw = json.loads(grid_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Recording grid root payload must be a JSON object")
        return cls(raw, grid_path)

    def _validate_and_resolve(self) -> None:
        if not self.schema_id:
            raise ValueError("Recording grid missing schema_id")
        if not self.grid_id:
            raise ValueError("Recording grid missing grid_id")
        if self.ledger_state != VERIFIED_LEDGER_STATE:
            raise ValueError(
                f"Recording grid ledger_state must be '{VERIFIED_LEDGER_STATE}', got '{self.ledger_state}'"
            )
        if not self.parameters:
            raise ValueError("Recording grid contains no parameter definitions")

        for name, spec in self.parameters.items():
            self._resolved[name] = self._clamp_value(name, spec.get("value"), spec)

        self.validate_constraints()

    def _clamp_value(self, name: str, raw_value: Any, spec: Dict[str, Any]) -> Any:
        axis_type = spec.get("type")
        if axis_type == "integer_range":
            low = int(spec["low"])
            high = int(spec["high"])
            if low > high:
                raise ValueError(f"Inverted bounds for integer_range '{name}': {low} > {high}")
            val = int(round(float(raw_value)))
            return max(low, min(high, val))
        if axis_type == "float_range":
            low_f = float(spec["low"])
            high_f = float(spec["high"])
            if low_f > high_f:
                raise ValueError(f"Inverted bounds for float_range '{name}': {low_f} > {high_f}")
            val_f = float(raw_value)
            return max(low_f, min(high_f, val_f))
        if axis_type == "choice":
            choices = list(spec.get("choices", []))
            if not choices:
                raise ValueError(f"Choice axis '{name}' has empty choices")
            if raw_value not in choices:
                raise ValueError(f"Value '{raw_value}' not in allowed choices for '{name}': {choices}")
            return raw_value
        if axis_type == "boolean":
            return bool(raw_value)
        raise ValueError(f"Unsupported axis type '{axis_type}' for parameter '{name}'")

    def validate_constraints(self) -> None:
        """Verify all declared cross-parameter relational constraints."""
        for rule in self.constraints:
            left_key = str(rule["left"])
            right_key = str(rule["right"])
            op = str(rule["operator"])
            left_val = self.param(left_key)
            right_val = self.param(right_key)
            passed = False
            if op == ">":
                passed = left_val > right_val
            elif op == ">=":
                passed = left_val >= right_val
            elif op == "<":
                passed = left_val < right_val
            elif op == "<=":
                passed = left_val <= right_val
            elif op == "==":
                passed = left_val == right_val
            elif op == "!=":
                passed = left_val != right_val
            else:
                raise ValueError(f"Unsupported constraint operator '{op}'")
            if not passed:
                rule_id = rule.get("id", f"{left_key} {op} {right_key}")
                raise ValueError(
                    f"Grid constraint '{rule_id}' violated: {left_key}={left_val} {op} {right_key}={right_val}"
                )

    def param(self, name: str) -> Any:
        """Retrieve a validated, bounds-clamped parameter value."""
        if name not in self._resolved:
            raise KeyError(f"Unknown grid parameter: '{name}'")
        return self._resolved[name]

    def clamp_override(self, name: str, raw_value: Any) -> Any:
        """Clamp an external override against the declared parameter bounds."""
        if name not in self.parameters:
            raise KeyError(f"Cannot override unknown grid parameter: '{name}'")
        return self._clamp_value(name, raw_value, self.parameters[name])

    def list_target_ids(self) -> List[str]:
        """Return ordered target identifiers configured in the grid."""
        return list(self.targets.keys())

    def get_target(self, target_id: str) -> Dict[str, Any]:
        """Retrieve target configuration metadata by identifier."""
        if target_id not in self.targets:
            available = ", ".join(self.list_target_ids())
            raise KeyError(f"Unknown target '{target_id}'. Available targets: {available}")
        return dict(self.targets[target_id])

    def resolve_sfx_profile(self, event_type: str) -> Tuple[str, Dict[str, Any]]:
        """Normalize an event type via aliases and return its synthesis profile."""
        normalized = str(event_type or "").strip().lower()
        canonical = self.sfx_aliases.get(normalized, normalized)
        if canonical in self.sfx_profiles:
            return canonical, dict(self.sfx_profiles[canonical])
        fallback = self.default_sfx_type
        return fallback, dict(self.sfx_profiles[fallback])


class AudioWaveformSynthesizer:
    """Deterministic procedural stereo soundtrack and SFX synthesizer."""

    def __init__(self, grid: RecordingGrid) -> None:
        self.grid = grid
        self.sample_rate = int(grid.param("audio_sample_rate_hz"))
        self.channels = int(grid.param("audio_channels"))
        self.half = float(grid.param("half_factor"))
        self.two = float(grid.param("two_factor"))
        self.four = float(grid.param("four_factor"))
        self.order = int(grid.param("butterworth_order"))
        self.nyquist_guard = float(grid.param("nyquist_guard_ratio"))
        self.min_filter_hz = float(grid.param("min_filter_hz"))

    def _midi_to_hz(self, midi_note: float) -> float:
        a4_note = float(self.grid.param("midi_a4_note"))
        a4_hz = float(self.grid.param("midi_a4_hz"))
        semitones_per_oct = float(self.grid.param("semitones_per_octave"))
        oct_ratio = float(self.grid.param("octave_ratio"))
        return a4_hz * (oct_ratio ** ((midi_note - a4_note) / semitones_per_oct))

    def _cents_to_ratio(self, cents: float) -> float:
        oct_ratio = float(self.grid.param("octave_ratio"))
        cents_per_oct = float(self.grid.param("cents_per_octave"))
        return oct_ratio ** (cents / cents_per_oct)

    def _pan_gains(self, pan: float) -> Tuple[float, float]:
        clamped = max(-1.0, min(1.0, float(pan)))
        angle = (clamped + 1.0) * (math.pi * self.half * self.half)
        return math.cos(angle), math.sin(angle)

    def _clamp_cutoff(self, cutoff_hz: float) -> float:
        max_hz = float(self.sample_rate) * self.nyquist_guard
        return max(self.min_filter_hz, min(max_hz, float(cutoff_hz)))

    def _filter_lowpass(self, data: np.ndarray, cutoff_hz: float) -> np.ndarray:
        nyquist = float(self.sample_rate) * self.half
        wn = self._clamp_cutoff(cutoff_hz) / nyquist
        sos = signal.butter(self.order, wn, btype="lowpass", output="sos")
        return signal.sosfilt(sos, data, axis=0)

    def _filter_highpass(self, data: np.ndarray, cutoff_hz: float) -> np.ndarray:
        nyquist = float(self.sample_rate) * self.half
        wn = self._clamp_cutoff(cutoff_hz) / nyquist
        sos = signal.butter(self.order, wn, btype="highpass", output="sos")
        return signal.sosfilt(sos, data, axis=0)

    def _filter_bandpass(self, data: np.ndarray, low_hz: float, high_hz: float) -> np.ndarray:
        nyquist = float(self.sample_rate) * self.half
        clamped_low = self._clamp_cutoff(low_hz)
        clamped_high = self._clamp_cutoff(high_hz)
        if clamped_high <= clamped_low:
            return self._filter_lowpass(data, clamped_high)
        sos = signal.butter(
            self.order,
            [clamped_low / nyquist, clamped_high / nyquist],
            btype="bandpass",
            output="sos",
        )
        return signal.sosfilt(sos, data, axis=0)

    def _oscillator(self, phase_cycles: np.ndarray, wave_kind: str) -> np.ndarray:
        if wave_kind == "sawtooth":
            return self.two * (phase_cycles - np.floor(phase_cycles + self.half))
        if wave_kind == "triangle":
            return self.four * np.abs(phase_cycles - np.floor(phase_cycles + self.half)) - 1.0
        if wave_kind == "triangle_saw":
            saw = self.two * (phase_cycles - np.floor(phase_cycles + self.half))
            tri = self.four * np.abs(phase_cycles - np.floor(phase_cycles + self.half)) - 1.0
            return (saw + tri) * self.half
        if wave_kind == "pulse":
            duty = float(self.grid.param("arp_pulse_duty"))
            return np.where((phase_cycles % 1.0) < duty, 1.0, -1.0)
        return np.sin(phase_cycles * math.tau)

    def _attack_ramp(self, length: int, attack_sec: float) -> np.ndarray:
        attack_samples = max(1, min(length, int(round(attack_sec * self.sample_rate))))
        ramp = np.ones(length, dtype=np.float64)
        ramp[:attack_samples] = np.linspace(0.0, 1.0, attack_samples, endpoint=True)
        return ramp

    def _add_mono_panned(
        self,
        bus: np.ndarray,
        start_idx: int,
        mono: np.ndarray,
        pan: float,
        gain: float,
    ) -> None:
        total = bus.shape[0]
        if start_idx >= total or mono.size == 0:
            return
        end_idx = min(total, start_idx + mono.size)
        valid_len = end_idx - start_idx
        if valid_len <= 0:
            return
        segment = mono[:valid_len] * gain
        if self.channels == 1:
            bus[start_idx:end_idx, 0] += segment
            return
        left_g, right_g = self._pan_gains(pan)
        bus[start_idx:end_idx, 0] += segment * left_g
        bus[start_idx:end_idx, 1] += segment * right_g

    def _add_stereo(
        self,
        bus: np.ndarray,
        start_idx: int,
        stereo: np.ndarray,
        gain: float,
    ) -> None:
        total = bus.shape[0]
        if start_idx >= total or stereo.shape[0] == 0:
            return
        end_idx = min(total, start_idx + stereo.shape[0])
        valid_len = end_idx - start_idx
        if valid_len <= 0:
            return
        if self.channels == 1:
            mono = (stereo[:valid_len, 0] + stereo[:valid_len, 1]) * self.half
            bus[start_idx:end_idx, 0] += mono * gain
            return
        bus[start_idx:end_idx, :] += stereo[:valid_len, :] * gain

    def _synth_kick(self) -> np.ndarray:
        dur = float(self.grid.param("kick_duration_sec"))
        length = max(1, int(round(dur * self.sample_rate)))
        t = np.arange(length, dtype=np.float64) / float(self.sample_rate)
        start_hz = float(self.grid.param("kick_start_hz"))
        end_hz = float(self.grid.param("kick_end_hz"))
        pitch_rate = float(self.grid.param("kick_pitch_decay_rate"))
        amp_rate = float(self.grid.param("kick_amp_decay_rate"))
        drive = float(self.grid.param("kick_drive"))
        attack_sec = float(self.grid.param("kick_attack_sec"))

        inst_hz = end_hz + (start_hz - end_hz) * np.exp(-pitch_rate * t)
        phase = np.cumsum(inst_hz) * (math.tau / float(self.sample_rate))
        env = np.exp(-amp_rate * t) * self._attack_ramp(length, attack_sec)
        raw = np.sin(phase) * env
        return np.tanh(raw * drive) / math.tanh(drive)

    def _synth_snare(self, rng: np.random.Generator) -> np.ndarray:
        dur = float(self.grid.param("snare_duration_sec"))
        length = max(1, int(round(dur * self.sample_rate)))
        t = np.arange(length, dtype=np.float64) / float(self.sample_rate)
        tone_hz = float(self.grid.param("snare_tone_hz"))
        low_hz = float(self.grid.param("snare_bandpass_low_hz"))
        high_hz = float(self.grid.param("snare_bandpass_high_hz"))
        noise_rate = float(self.grid.param("snare_decay_rate"))
        tone_rate = float(self.grid.param("snare_tone_decay_rate"))
        tone_mix = float(self.grid.param("snare_tone_mix"))
        attack_sec = float(self.grid.param("kick_attack_sec"))

        noise = rng.standard_normal(length)
        filtered_noise = self._filter_bandpass(noise, low_hz, high_hz)
        noise_env = np.exp(-noise_rate * t)
        body = np.sin(math.tau * tone_hz * t) * np.exp(-tone_rate * t)
        mixed = filtered_noise * noise_env * (1.0 - tone_mix) + body * tone_mix
        return mixed * self._attack_ramp(length, attack_sec)

    def _synth_hihat(self, rng: np.random.Generator) -> np.ndarray:
        dur = float(self.grid.param("hihat_duration_sec"))
        length = max(1, int(round(dur * self.sample_rate)))
        t = np.arange(length, dtype=np.float64) / float(self.sample_rate)
        hp_hz = float(self.grid.param("hihat_highpass_hz"))
        rate = float(self.grid.param("hihat_decay_rate"))
        noise = rng.standard_normal(length)
        bright = self._filter_highpass(noise, hp_hz)
        return bright * np.exp(-rate * t)

    def _build_music_bed(
        self,
        total_samples: int,
        profile: Dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        bpm = float(profile.get("bpm", self.grid.param("default_bpm")))
        root_midi = int(profile.get("root_midi", self.grid.param("default_root_midi")))
        scale = [int(v) for v in profile.get("scale_semitones", [0])]
        arp_pattern = [int(v) for v in profile.get("arp_pattern", [0])]
        chord_prog = profile.get("chord_progression", [[0]])
        kick_steps = set(int(v) for v in profile.get("kick_steps", [0]))
        snare_steps = set(int(v) for v in profile.get("snare_steps", []))
        hihat_steps = set(int(v) for v in profile.get("hihat_steps", []))
        bass_steps = set(int(v) for v in profile.get("bass_steps", [0]))
        arp_wave = str(profile.get("arp_wave", "sawtooth"))
        arp_cutoff = float(
            profile.get("arp_filter_cutoff_hz", self.grid.param("arp_filter_cutoff_hz"))
        )

        beats_per_bar = int(self.grid.param("beats_per_bar"))
        subdivs = int(self.grid.param("subdivisions_per_beat"))
        steps_per_bar = beats_per_bar * subdivs
        sec_per_min = float(self.grid.param("sec_per_minute"))
        step_sec = sec_per_min / (bpm * float(subdivs))
        step_samples = max(1, int(round(step_sec * self.sample_rate)))
        total_steps = int(math.ceil(float(total_samples) / float(step_samples))) + 1

        pad_bus = np.zeros((total_samples, self.channels), dtype=np.float64)
        arp_bus = np.zeros((total_samples, self.channels), dtype=np.float64)
        bass_bus = np.zeros((total_samples, self.channels), dtype=np.float64)
        drum_bus = np.zeros((total_samples, self.channels), dtype=np.float64)
        sidechain = np.ones(total_samples, dtype=np.float64)

        # Build lush bar-synced chord pad bed
        bar_samples = step_samples * steps_per_bar
        num_bars = int(math.ceil(float(total_samples) / float(bar_samples))) + 1
        pad_detune = self._cents_to_ratio(float(self.grid.param("pad_detune_cents")))
        pad_lfo_hz = float(self.grid.param("pad_lfo_hz"))
        pad_lfo_depth = float(self.grid.param("pad_lfo_depth"))
        pad_cutoff = float(self.grid.param("pad_cutoff_hz"))
        pad_attack = float(self.grid.param("master_fade_in_sec"))

        for bar_idx in range(num_bars):
            start_idx = bar_idx * bar_samples
            if start_idx >= total_samples:
                break
            seg_len = min(bar_samples, total_samples - start_idx)
            chord = chord_prog[bar_idx % len(chord_prog)]
            t_seg = np.arange(seg_len, dtype=np.float64) / float(self.sample_rate)
            bar_env = self._attack_ramp(seg_len, pad_attack)
            bar_env *= np.flip(self._attack_ramp(seg_len, pad_attack))
            norm_voice = 1.0 / float(max(1, len(chord)))
            for voice_idx, semi in enumerate(chord):
                freq = self._midi_to_hz(float(root_midi + int(semi)))
                osc_a = self._oscillator(freq * t_seg, "triangle")
                osc_b = self._oscillator(freq * pad_detune * t_seg, "sine")
                voice = (osc_a + osc_b) * self.half * bar_env
                pan_sign = 1.0 if (voice_idx % int(self.two) == 0) else -1.0
                pan_pos = pan_sign * self.half
                self._add_mono_panned(pad_bus, start_idx, voice, pan_pos, norm_voice)

        t_all = np.arange(total_samples, dtype=np.float64) / float(self.sample_rate)
        lfo = 1.0 - pad_lfo_depth * self.half * (1.0 + np.sin(math.tau * pad_lfo_hz * t_all))
        pad_bus = self._filter_lowpass(pad_bus, pad_cutoff) * lfo[:, np.newaxis]

        # Precompute one-shot percussion instruments
        kick_shot = self._synth_kick()
        snare_shot = self._synth_snare(rng)
        hihat_shot = self._synth_hihat(rng)
        kick_gain = float(self.grid.param("kick_gain"))
        snare_gain = float(self.grid.param("snare_gain"))
        hihat_gain = float(self.grid.param("hihat_gain"))
        hihat_pan = float(self.grid.param("hihat_pan"))

        duck_depth = float(self.grid.param("sidechain_duck_depth"))
        duck_len = max(1, int(round(float(self.grid.param("sidechain_release_sec")) * self.sample_rate)))
        duck_curve = 1.0 - duck_depth * np.linspace(1.0, 0.0, duck_len, endpoint=True)

        arp_detune = self._cents_to_ratio(float(self.grid.param("arp_detune_cents")))
        arp_dur = float(self.grid.param("arp_decay_sec"))
        arp_len = max(1, int(round(arp_dur * self.sample_rate)))
        arp_t = np.arange(arp_len, dtype=np.float64) / float(self.sample_rate)
        arp_env = np.exp(-float(self.grid.param("arp_decay_rate")) * arp_t) * self._attack_ramp(
            arp_len, float(self.grid.param("arp_attack_sec"))
        )
        arp_pan_depth = float(self.grid.param("arp_pan_depth"))

        bass_dur = float(self.grid.param("bass_decay_sec"))
        bass_len = max(1, int(round(bass_dur * self.sample_rate)))
        bass_t = np.arange(bass_len, dtype=np.float64) / float(self.sample_rate)
        bass_env = np.exp(-float(self.grid.param("bass_decay_rate")) * bass_t) * self._attack_ramp(
            bass_len, float(self.grid.param("arp_attack_sec"))
        )
        bass_shift = float(self.grid.param("bass_octave_shift"))
        bass_harm = float(self.grid.param("bass_harmonic_mix"))
        bass_drive = float(self.grid.param("bass_drive"))
        oct_ratio = float(self.grid.param("octave_ratio"))

        for step_idx in range(total_steps):
            sample_pos = step_idx * step_samples
            if sample_pos >= total_samples:
                break
            step_in_bar = step_idx % steps_per_bar
            bar_idx = step_idx // steps_per_bar
            chord = chord_prog[bar_idx % len(chord_prog)]
            chord_root_offset = int(chord[0])

            # Driving synthwave arpeggio step
            pat_deg = arp_pattern[step_idx % len(arp_pattern)]
            scale_semi = scale[pat_deg % len(scale)]
            arp_midi = float(root_midi + chord_root_offset + scale_semi)
            arp_hz = self._midi_to_hz(arp_midi)
            osc_left = self._oscillator(arp_hz * arp_t, arp_wave) * arp_env
            osc_right = self._oscillator(arp_hz * arp_detune * arp_t, arp_wave) * arp_env
            pan_sign = 1.0 if (step_idx % int(self.two) == 0) else -1.0
            self._add_mono_panned(arp_bus, sample_pos, osc_left, pan_sign * arp_pan_depth, self.half)
            self._add_mono_panned(arp_bus, sample_pos, osc_right, -pan_sign * arp_pan_depth, self.half)

            # Sub-bass pulse
            if step_in_bar in bass_steps:
                bass_hz = self._midi_to_hz(float(root_midi + chord_root_offset) + bass_shift)
                sub = np.sin(math.tau * bass_hz * bass_t)
                harm = np.sin(math.tau * bass_hz * oct_ratio * bass_t) * bass_harm
                bass_sig = np.tanh((sub + harm) * bass_drive) / math.tanh(bass_drive)
                self._add_mono_panned(bass_bus, sample_pos, bass_sig * bass_env, 0.0, 1.0)

            # Kick + sidechain ducking
            if step_in_bar in kick_steps:
                self._add_mono_panned(drum_bus, sample_pos, kick_shot, 0.0, kick_gain)
                end_duck = min(total_samples, sample_pos + duck_len)
                seg = end_duck - sample_pos
                sidechain[sample_pos:end_duck] = np.minimum(
                    sidechain[sample_pos:end_duck], duck_curve[:seg]
                )

            # Snare
            if step_in_bar in snare_steps:
                self._add_mono_panned(drum_bus, sample_pos, snare_shot, 0.0, snare_gain)

            # Hi-hat
            if step_in_bar in hihat_steps:
                hat_pan = hihat_pan if (step_idx % int(self.two) == 0) else -hihat_pan
                self._add_mono_panned(drum_bus, sample_pos, hihat_shot, hat_pan, hihat_gain)

        # Warm filter + subtle stereo Haas width delay on arpeggio
        arp_bus = self._filter_lowpass(arp_bus, arp_cutoff)
        delay_samples = max(1, int(round(float(self.grid.param("stereo_delay_sec")) * self.sample_rate)))
        delay_wet = float(self.grid.param("stereo_delay_wet"))
        if self.channels > 1 and delay_samples < total_samples:
            delayed = np.zeros_like(arp_bus)
            delayed[delay_samples:, 0] = arp_bus[:-delay_samples, 1]
            delayed[delay_samples:, 1] = arp_bus[:-delay_samples, 0]
            arp_bus = arp_bus + delayed * delay_wet

        sc = sidechain[:, np.newaxis]
        combined = (
            pad_bus * float(self.grid.param("pad_gain")) * sc
            + arp_bus * float(self.grid.param("arp_gain")) * sc
            + bass_bus * float(self.grid.param("sub_bass_gain")) * sc
            + drum_bus
        )
        return combined

    def _synth_sfx_clip(
        self,
        spec: Dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        generator = str(spec.get("generator", "metallic_hit"))
        dur = float(spec["duration_sec"])
        length = max(1, int(round(dur * self.sample_rate)))
        t = np.arange(length, dtype=np.float64) / float(self.sample_rate)
        attack = self._attack_ramp(length, float(self.grid.param("sfx_attack_sec")))
        stereo = np.zeros((length, int(self.two)), dtype=np.float64)

        if generator == "resonant_sweep":
            start_hz = float(spec["start_hz"])
            end_hz = float(spec["end_hz"])
            power = float(spec["sweep_power"])
            harm_ratio = float(spec["harmonic_ratio"])
            f_low = float(spec["filter_low_hz"])
            f_high = float(spec["filter_high_hz"])
            decay_rate = float(spec["decay_rate"])
            pan_sweep = float(spec["pan_sweep"])

            progress = np.linspace(0.0, 1.0, length, endpoint=True) ** power
            inst_hz = start_hz + (end_hz - start_hz) * progress
            phase = np.cumsum(inst_hz) * (math.tau / float(self.sample_rate))
            core = (
                np.sin(phase)
                + self._oscillator(phase / math.tau, "sawtooth") * self.half
                + np.sin(phase * harm_ratio) * self.half
            )
            filtered = self._filter_bandpass(core, f_low, f_high)
            env = np.exp(-decay_rate * t) * attack * (1.0 - progress * self.half + self.half)
            sig = filtered * env
            pan_vec = np.linspace(-pan_sweep, pan_sweep, length, endpoint=True)
            angle = (pan_vec + 1.0) * (math.pi * self.half * self.half)
            stereo[:, 0] = sig * np.cos(angle)
            stereo[:, 1] = sig * np.sin(angle)
            return stereo

        if generator == "crystalline_chime":
            base_hz = float(spec["base_hz"])
            chord_semis = [float(v) for v in spec["chord_semitones"]]
            stagger_sec = float(spec["stagger_sec"])
            decay_rate = float(spec["decay_rate"])
            shimmer_ratio = float(spec["shimmer_ratio"])
            shimmer_mix = float(spec["shimmer_mix"])
            pan_spread = float(spec["pan_spread"])
            oct_ratio = float(self.grid.param("octave_ratio"))
            semis_oct = float(self.grid.param("semitones_per_octave"))
            norm = 1.0 / float(max(1, len(chord_semis)))

            for idx, semi in enumerate(chord_semis):
                offset = int(round(float(idx) * stagger_sec * self.sample_rate))
                if offset >= length:
                    break
                rem = length - offset
                t_note = np.arange(rem, dtype=np.float64) / float(self.sample_rate)
                hz = base_hz * (oct_ratio ** (semi / semis_oct))
                note_env = np.exp(-decay_rate * t_note) * self._attack_ramp(
                    rem, float(self.grid.param("sfx_attack_sec"))
                )
                tone = (
                    np.sin(math.tau * hz * t_note)
                    + np.sin(math.tau * hz * shimmer_ratio * t_note) * shimmer_mix
                ) * note_env * norm
                pan_sign = 1.0 if (idx % int(self.two) == 0) else -1.0
                left_g, right_g = self._pan_gains(pan_sign * pan_spread)
                stereo[offset:, 0] += tone * left_g
                stereo[offset:, 1] += tone * right_g
            return stereo

        if generator == "laser_whoosh":
            start_hz = float(spec["start_hz"])
            end_hz = float(spec["end_hz"])
            b_low = float(spec["band_low_hz"])
            b_high = float(spec["band_high_hz"])
            decay_rate = float(spec["decay_rate"])
            noise_mix = float(spec["noise_mix"])
            pan = float(spec["pan"])

            env = np.exp(-decay_rate * t) * attack
            inst_hz = end_hz + (start_hz - end_hz) * np.exp(-decay_rate * t)
            phase = np.cumsum(inst_hz) * (math.tau / float(self.sample_rate))
            tone = np.sin(phase) * env
            air = self._filter_bandpass(rng.standard_normal(length), b_low, b_high) * env
            mono = tone * (1.0 - noise_mix) + air * noise_mix
            left_g, right_g = self._pan_gains(pan)
            stereo[:, 0] = mono * left_g
            stereo[:, 1] = mono * right_g
            return stereo

        if generator == "metallic_hit":
            carrier_hz = float(spec["carrier_hz"])
            mod_ratio = float(spec["mod_ratio"])
            mod_index = float(spec["mod_index"])
            decay_rate = float(spec["decay_rate"])
            click_mix = float(spec["click_mix"])
            click_hp = float(spec["click_highpass_hz"])

            env = np.exp(-decay_rate * t) * attack
            mod_sig = np.sin(math.tau * carrier_hz * mod_ratio * t) * mod_index * env
            fm = np.sin(math.tau * carrier_hz * t + mod_sig) * env
            click = self._filter_highpass(rng.standard_normal(length), click_hp) * (env * env)
            mono = fm * (1.0 - click_mix) + click * click_mix
            stereo[:, 0] = mono
            stereo[:, 1] = mono
            return stereo

        if generator == "sub_explosion":
            sub_start = float(spec["sub_start_hz"])
            sub_end = float(spec["sub_end_hz"])
            sub_rate = float(spec["sub_decay_rate"])
            noise_cut = float(spec["noise_cutoff_hz"])
            noise_rate = float(spec["noise_decay_rate"])
            noise_mix = float(spec["noise_mix"])
            drive = float(spec["drive"])

            inst_hz = sub_end + (sub_start - sub_end) * np.exp(-sub_rate * t)
            phase = np.cumsum(inst_hz) * (math.tau / float(self.sample_rate))
            sub = np.sin(phase) * np.exp(-sub_rate * t) * attack
            noise_l = self._filter_lowpass(rng.standard_normal(length), noise_cut) * np.exp(-noise_rate * t)
            noise_r = self._filter_lowpass(rng.standard_normal(length), noise_cut) * np.exp(-noise_rate * t)
            raw_l = sub * (1.0 - noise_mix) + noise_l * noise_mix
            raw_r = sub * (1.0 - noise_mix) + noise_r * noise_mix
            denom = math.tanh(drive)
            stereo[:, 0] = np.tanh(raw_l * drive) / denom
            stereo[:, 1] = np.tanh(raw_r * drive) / denom
            return stereo

        # Default / stereo_shockwave
        start_hz = float(spec["start_hz"])
        end_hz = float(spec["end_hz"])
        phase_offset_hz = float(spec["phase_offset_hz"])
        decay_rate = float(spec["decay_rate"])
        noise_cut = float(spec["noise_cutoff_hz"])
        noise_mix = float(spec["noise_mix"])

        progress = np.linspace(0.0, 1.0, length, endpoint=True)
        sweep_hz = start_hz + (end_hz - start_hz) * np.sin(math.pi * progress)
        phase_l = np.cumsum(sweep_hz) * (math.tau / float(self.sample_rate))
        phase_r = np.cumsum(sweep_hz + phase_offset_hz) * (math.tau / float(self.sample_rate))
        env = np.exp(-decay_rate * t) * attack
        wash_l = self._filter_lowpass(rng.standard_normal(length), noise_cut) * env
        wash_r = self._filter_lowpass(rng.standard_normal(length), noise_cut) * env
        stereo[:, 0] = (np.sin(phase_l) * env) * (1.0 - noise_mix) + wash_l * noise_mix
        stereo[:, 1] = (np.sin(phase_r) * env) * (1.0 - noise_mix) + wash_r * noise_mix
        return stereo

    def synthesize_track(
        self,
        audio_events: Sequence[Dict[str, Any]],
        duration_sec: float,
        output_wav_path: Path,
        target_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Synthesize full stereo track and write 16-bit PCM WAV file."""
        clamped_dur = float(self.grid.clamp_override("record_duration_sec", duration_sec))
        total_samples = max(1, int(round(clamped_dur * self.sample_rate)))
        rng = np.random.default_rng(int(self.grid.param("noise_seed")))

        audio_profile: Dict[str, Any] = {}
        if target_id is not None and target_id in self.grid.targets:
            audio_profile = dict(self.grid.targets[target_id].get("audio_profile", {}))

        music_bed = self._build_music_bed(total_samples, audio_profile, rng)
        sfx_bus = np.zeros((total_samples, self.channels), dtype=np.float64)

        min_int = float(self.grid.param("min_intensity"))
        max_int = float(self.grid.param("max_intensity"))
        max_events = int(self.grid.param("max_events_per_run"))
        mixed_count = 0
        type_histogram: Dict[str, int] = {}

        for event in list(audio_events)[:max_events]:
            if not isinstance(event, dict):
                continue
            ev_t = float(event.get("t", 0.0))
            if ev_t < 0.0 or ev_t >= clamped_dur:
                continue
            raw_type = str(event.get("type", self.grid.default_sfx_type))
            canonical_type, spec = self.grid.resolve_sfx_profile(raw_type)
            intensity = max(min_int, min(max_int, float(event.get("intensity", 1.0))))
            clip = self._synth_sfx_clip(spec, rng)
            start_idx = int(round(ev_t * self.sample_rate))
            self._add_stereo(sfx_bus, start_idx, clip, float(spec["gain"]) * intensity)
            mixed_count += 1
            type_histogram[canonical_type] = type_histogram.get(canonical_type, 0) + 1

        master = (
            music_bed * float(self.grid.param("music_bed_gain"))
            + sfx_bus * float(self.grid.param("sfx_master_gain"))
        )

        # Remove DC bias
        master = master - np.mean(master, axis=0, keepdims=True)

        # Smooth fade-in and fade-out
        fade_in_samples = max(
            1, min(total_samples, int(round(float(self.grid.param("master_fade_in_sec")) * self.sample_rate)))
        )
        fade_out_samples = max(
            1, min(total_samples, int(round(float(self.grid.param("master_fade_out_sec")) * self.sample_rate)))
        )
        fade_in = np.linspace(0.0, 1.0, fade_in_samples, endpoint=True)[:, np.newaxis]
        fade_out = np.linspace(1.0, 0.0, fade_out_samples, endpoint=True)[:, np.newaxis]
        master[:fade_in_samples, :] *= fade_in
        master[total_samples - fade_out_samples :, :] *= fade_out

        # Soft-knee tanh mastering limiter + controlled peak normalization
        drive = float(self.grid.param("master_drive"))
        limited = np.tanh(master * drive) / math.tanh(drive)
        peak = float(np.max(np.abs(limited))) if limited.size else 0.0
        target_peak = float(self.grid.param("master_target_peak"))
        eps = float(self.grid.param("rms_floor_epsilon"))
        if peak > eps:
            limited = limited * (target_peak / peak)

        pcm_max = int(self.grid.param("pcm_int16_max"))
        scaled = np.clip(np.round(limited * float(pcm_max)), -pcm_max, pcm_max).astype(np.int16)
        clipping_samples = int(np.sum(np.abs(scaled.astype(np.int32)) >= pcm_max))

        output_wav_path = Path(output_wav_path)
        output_wav_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_wav_path), "wb") as wav_file:
            wav_file.setnchannels(self.channels)
            wav_file.setsampwidth(int(self.grid.param("audio_sample_width_bytes")))
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(scaled.tobytes())

        rms = float(np.sqrt(np.mean(limited * limited))) if limited.size else 0.0
        rms_dbfs = float(self.grid.param("db_scale_factor")) * math.log10(max(rms, eps))
        final_peak = float(np.max(np.abs(limited))) if limited.size else 0.0
        decimals = int(self.grid.param("rounding_decimals"))

        return {
            "output_wav_path": str(output_wav_path),
            "sample_rate_hz": self.sample_rate,
            "channels": self.channels,
            "duration_sec": round(clamped_dur, decimals),
            "frame_count": total_samples,
            "events_received": len(audio_events),
            "events_mixed": mixed_count,
            "event_histogram": dict(sorted(type_histogram.items())),
            "peak_abs": round(final_peak, decimals),
            "rms_dbfs": round(rms_dbfs, decimals),
            "clipping_samples": clipping_samples,
            "sha256": compute_file_sha256(output_wav_path, int(self.grid.param("hash_chunk_bytes"))),
        }


def _load_events_file(events_path: Optional[Path]) -> List[Dict[str, Any]]:
    if events_path is None:
        return []
    raw = json.loads(events_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict) and isinstance(raw.get("audio_events"), list):
        return [item for item in raw["audio_events"] if isinstance(item, dict)]
    return []


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Synthesize procedural stereo WAV audio from a RecordingGrid and event log."
    )
    parser.add_argument("--grid", type=Path, default=None, help="Path to recording_grid.json")
    parser.add_argument("--events", type=Path, default=None, help="Path to JSON audio events array")
    parser.add_argument("--target", type=str, default=None, help="Target ID for musical profile lookup")
    parser.add_argument("--duration-sec", type=float, default=None, help="Target track duration in seconds")
    parser.add_argument("--output", type=Path, required=True, help="Output stereo PCM WAV file path")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    grid = RecordingGrid.load(args.grid)
    duration = (
        float(args.duration_sec)
        if args.duration_sec is not None
        else float(grid.param("record_duration_sec"))
    )
    events = _load_events_file(args.events)
    synthesizer = AudioWaveformSynthesizer(grid)
    receipt = synthesizer.synthesize_track(
        audio_events=events,
        duration_sec=duration,
        output_wav_path=args.output,
        target_id=args.target,
    )
    print(json.dumps(receipt, indent=int(grid.param("json_indent")), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
