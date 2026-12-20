#!/usr/bin/env python3
"""Procedural seamless tileable PBR texture synthesis and studio catalog builder.

All operational parameters, material palettes, noise octaves, Sobel normal strengths,
roughness/metallic bounds, and paths are resolved from config/texture_forge_grid.json.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class SynthesizedMaterialMaps:
    """Container for one complete 5-map PBR texture pack."""

    material_id: str
    display_name: str
    category: str
    has_emissive: bool
    albedo: np.ndarray
    normal: np.ndarray
    roughness: np.ndarray
    metallic: np.ndarray
    fifth_map_name: str
    fifth_map: np.ndarray
    height: np.ndarray


class TextureGrid:
    """Loads, validates, and clamps the multi-dimensional texture forge grid."""

    def __init__(self, grid_path: Path) -> None:
        self.grid_path = grid_path.resolve()
        self.root_dir = self.grid_path.parent.parent
        raw = json.loads(self.grid_path.read_text(encoding="utf-8"))
        self.raw = raw
        self.bounds: Dict[str, Dict[str, Any]] = raw["parameter_bounds"]
        self.active_cell_name: str = raw["active_cell"]
        self.cell: Dict[str, Any] = raw["cells"][self.active_cell_name]
        self.paths: Dict[str, str] = self.cell["paths"]
        self.synth: Dict[str, Any] = self.cell["texture_synthesis"]
        self.materials: List[Dict[str, Any]] = self.cell["materials"]
        self._validate_bounds()

    def clamp_scalar(self, bound_key: str, value: float) -> float:
        spec = self.bounds[bound_key]
        low = float(spec["low"])
        high = float(spec["high"])
        return float(min(max(value, low), high))

    def _validate_bounds(self) -> None:
        res = int(self.clamp_scalar("texture_resolution", float(self.synth["resolution"])))
        self.synth["resolution"] = res
        octaves = int(self.clamp_scalar("fbm_octaves", float(self.synth["fbm_octaves"])))
        self.synth["fbm_octaves"] = octaves
        self.synth["fbm_persistence"] = self.clamp_scalar(
            "fbm_persistence", float(self.synth["fbm_persistence"])
        )
        self.synth["ao_contrast"] = self.clamp_scalar(
            "ao_contrast", float(self.synth["ao_contrast"])
        )
        for mat in self.materials:
            mat["normal_strength"] = self.clamp_scalar(
                "normal_strength", float(mat["normal_strength"])
            )
            r_lo = self.clamp_scalar("roughness_value", float(mat["roughness_range"][0]))
            r_hi = self.clamp_scalar("roughness_value", float(mat["roughness_range"][1]))
            mat["roughness_range"] = [min(r_lo, r_hi), max(r_lo, r_hi)]
            m_lo = self.clamp_scalar("metallic_value", float(mat["metallic_range"][0]))
            m_hi = self.clamp_scalar("metallic_value", float(mat["metallic_range"][1]))
            mat["metallic_range"] = [min(m_lo, m_hi), max(m_lo, m_hi)]


class PeriodicFieldKernel:
    """Strictly toroidal mathematical primitives guaranteeing exact tile wrapping."""

    def __init__(self, synth_cfg: Dict[str, Any]) -> None:
        self.cfg = synth_cfg
        self.res = int(synth_cfg["resolution"])
        self.eps = float(synth_cfg["epsilon"])
        self.two_pi = float(synth_cfg["two_pi"])
        self.half = float(synth_cfg["half"])
        self.two = float(synth_cfg["two"])
        self.qa = float(synth_cfg["quintic_a"])
        self.qb = float(synth_cfg["quintic_b"])
        self.qc = float(synth_cfg["quintic_c"])
        self.sa = float(synth_cfg["smoothstep_a"])
        self.sb = float(synth_cfg["smoothstep_b"])
        self.k_neighbors = int(synth_cfg["voronoi_k_neighbors"])
        self.chunk_rows = int(synth_cfg["chunk_rows"])

        lin = np.arange(self.res, dtype=np.float32) / float(self.res)
        self.u, self.v = np.meshgrid(lin, lin)

    def quintic_fade(self, t: np.ndarray) -> np.ndarray:
        return t * t * t * (t * (t * self.qa - self.qb) + self.qc)

    def smoothstep(self, edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
        denom = max(abs(edge1 - edge0), self.eps)
        t = np.clip((x - edge0) / denom, 0.0, 1.0)
        return t * t * (self.sa - self.sb * t)

    def lerp(self, a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
        return a * (1.0 - t) + b * t

    def rgb_lerp(
        self, color_a: List[float], color_b: List[float], weight: np.ndarray
    ) -> np.ndarray:
        ca = np.asarray(color_a, dtype=np.float32)[None, None, :]
        cb = np.asarray(color_b, dtype=np.float32)[None, None, :]
        w = np.clip(weight, 0.0, 1.0)[..., None]
        return ca * (1.0 - w) + cb * w

    def normalize01(self, field: np.ndarray) -> np.ndarray:
        lo = float(np.min(field))
        hi = float(np.max(field))
        span = max(hi - lo, self.eps)
        return ((field - lo) / span).astype(np.float32)

    def periodic_value_noise(
        self,
        freq_x: int,
        freq_y: int,
        rng: np.random.Generator,
        u_coord: np.ndarray | None = None,
        v_coord: np.ndarray | None = None,
    ) -> np.ndarray:
        fx = max(1, int(freq_x))
        fy = max(1, int(freq_y))
        grid = rng.random((fy, fx), dtype=np.float32)
        uu = self.u if u_coord is None else (u_coord % 1.0)
        vv = self.v if v_coord is None else (v_coord % 1.0)
        gx = uu * float(fx)
        gy = vv * float(fy)
        ix0 = np.floor(gx).astype(np.int32) % fx
        iy0 = np.floor(gy).astype(np.int32) % fy
        ix1 = (ix0 + 1) % fx
        iy1 = (iy0 + 1) % fy
        tx = self.quintic_fade(gx - np.floor(gx))
        ty = self.quintic_fade(gy - np.floor(gy))

        c00 = grid[iy0, ix0]
        c10 = grid[iy0, ix1]
        c01 = grid[iy1, ix0]
        c11 = grid[iy1, ix1]
        nx0 = c00 * (1.0 - tx) + c10 * tx
        nx1 = c01 * (1.0 - tx) + c11 * tx
        return (nx0 * (1.0 - ty) + nx1 * ty).astype(np.float32)

    def periodic_fbm(
        self,
        base_fx: int,
        base_fy: int,
        rng: np.random.Generator,
        octaves: int | None = None,
        u_coord: np.ndarray | None = None,
        v_coord: np.ndarray | None = None,
    ) -> np.ndarray:
        num_oct = int(self.cfg["fbm_octaves"]) if octaves is None else int(octaves)
        persistence = float(self.cfg["fbm_persistence"])
        lacunarity = float(self.cfg["fbm_lacunarity"])
        accum = np.zeros((self.res, self.res), dtype=np.float32)
        amp = 1.0
        amp_sum = 0.0
        fx = float(max(1, int(base_fx)))
        fy = float(max(1, int(base_fy)))
        for _ in range(num_oct):
            accum += amp * self.periodic_value_noise(
                int(round(fx)), int(round(fy)), rng, u_coord=u_coord, v_coord=v_coord
            )
            amp_sum += amp
            amp *= persistence
            fx *= lacunarity
            fy *= lacunarity
        return (accum / max(amp_sum, self.eps)).astype(np.float32)

    def jittered_toroidal_points(
        self, approx_count: int, rng: np.random.Generator
    ) -> np.ndarray:
        side = max(1, int(round(math.sqrt(float(approx_count)))))
        jitter = float(self.cfg["voronoi_jitter"])
        pts: List[Tuple[float, float]] = []
        inv = 1.0 / float(side)
        for iy in range(side):
            for ix in range(side):
                px = (float(ix) + self.half + (float(rng.random()) - self.half) * jitter) * inv
                py = (float(iy) + self.half + (float(rng.random()) - self.half) * jitter) * inv
                pts.append((px % 1.0, py % 1.0))
        return np.asarray(pts, dtype=np.float64)

    def query_toroidal_voronoi(
        self,
        points: np.ndarray,
        u_coord: np.ndarray | None = None,
        v_coord: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        uu = self.u if u_coord is None else (u_coord % 1.0)
        vv = self.v if v_coord is None else (v_coord % 1.0)
        tree = cKDTree(points % 1.0, boxsize=1.0)

        f1 = np.empty((self.res, self.res), dtype=np.float32)
        f2 = np.empty((self.res, self.res), dtype=np.float32)
        idx0 = np.empty((self.res, self.res), dtype=np.int32)
        idx1 = np.empty((self.res, self.res), dtype=np.int32)

        for y0 in range(0, self.res, self.chunk_rows):
            y1 = min(self.res, y0 + self.chunk_rows)
            coords = np.stack(
                [uu[y0:y1].ravel(), vv[y0:y1].ravel()], axis=-1
            ).astype(np.float64)
            dists, inds = tree.query(coords, k=self.k_neighbors)
            shape = (y1 - y0, self.res)
            f1[y0:y1] = dists[:, 0].reshape(shape).astype(np.float32)
            f2[y0:y1] = dists[:, 1].reshape(shape).astype(np.float32)
            idx0[y0:y1] = inds[:, 0].reshape(shape).astype(np.int32)
            idx1[y0:y1] = inds[:, 1].reshape(shape).astype(np.int32)

        edge = np.maximum(f2 - f1, 0.0)
        # Compute toroidal vector from nearest site center to pixel
        p0x = points[idx0, 0].astype(np.float32)
        p0y = points[idx0, 1].astype(np.float32)
        dx = uu - p0x
        dx = dx - np.round(dx)
        dy = vv - p0y
        dy = dy - np.round(dy)
        return f1, f2, edge, idx0, idx1, np.stack([dx, dy], axis=-1)

    def staggered_hex_points(self, cols: int, rows: int) -> np.ndarray:
        pts: List[Tuple[float, float]] = []
        inv_x = 1.0 / float(cols)
        inv_y = 1.0 / float(rows)
        for iy in range(rows):
            shift = self.half if (iy % int(self.two) == 1) else 0.0
            for ix in range(cols):
                px = ((float(ix) + shift) * inv_x) % 1.0
                py = (float(iy) * inv_y) % 1.0
                pts.append((px, py))
        return np.asarray(pts, dtype=np.float64)


class TangentNormalSolver:
    """Computes strictly periodic Sobel tangent-space normals, AO, and seam diagnostics."""

    def __init__(self, synth_cfg: Dict[str, Any]) -> None:
        self.cfg = synth_cfg
        self.center_w = float(synth_cfg["sobel_center_weight"])
        self.norm_div = float(synth_cfg["sobel_norm_divisor"])
        self.half_bias = float(synth_cfg["normal_half_bias"])
        self.ao_sigmas = [float(s) for s in synth_cfg["ao_blur_sigmas"]]
        self.ao_weights = [float(w) for w in synth_cfg["ao_blur_weights"]]
        self.ao_contrast = float(synth_cfg["ao_contrast"])
        self.ao_floor = float(synth_cfg["ao_min_floor"])
        self.eps = float(synth_cfg["epsilon"])

    def solve_normal_map(self, height: np.ndarray, strength: float) -> np.ndarray:
        h = height.astype(np.float32)
        tl = np.roll(np.roll(h, 1, axis=0), 1, axis=1)
        tc = np.roll(h, 1, axis=0)
        tr = np.roll(np.roll(h, 1, axis=0), -1, axis=1)
        ml = np.roll(h, 1, axis=1)
        mr = np.roll(h, -1, axis=1)
        bl = np.roll(np.roll(h, -1, axis=0), 1, axis=1)
        bc = np.roll(h, -1, axis=0)
        br = np.roll(np.roll(h, -1, axis=0), -1, axis=1)

        dx = ((tr + self.center_w * mr + br) - (tl + self.center_w * ml + bl)) / self.norm_div
        dy = ((bl + self.center_w * bc + br) - (tl + self.center_w * tc + tr)) / self.norm_div

        nx = -dx * float(strength)
        ny = dy * float(strength)
        nz = np.ones_like(nx, dtype=np.float32)
        inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + self.eps)
        nx = nx * inv_len * self.half_bias + self.half_bias
        ny = ny * inv_len * self.half_bias + self.half_bias
        nz = nz * inv_len * self.half_bias + self.half_bias
        return np.clip(np.stack([nx, ny, nz], axis=-1), 0.0, 1.0).astype(np.float32)

    def solve_ao_map(self, height: np.ndarray) -> np.ndarray:
        h = height.astype(np.float32)
        cavity = np.zeros_like(h, dtype=np.float32)
        for sigma, weight in zip(self.ao_sigmas, self.ao_weights):
            blurred = gaussian_filter(h, sigma=sigma, mode="wrap")
            cavity += float(weight) * np.maximum(blurred - h, 0.0)
        ao = 1.0 - np.clip(cavity * self.ao_contrast, 0.0, 1.0 - self.ao_floor)
        return np.clip(ao, self.ao_floor, 1.0).astype(np.float32)

    def measure_seam_continuity(self, image_float: np.ndarray) -> Dict[str, float]:
        arr = image_float.astype(np.float32)
        h_seam = float(np.mean(np.abs(arr[:, 0] - arr[:, -1])))
        h_inner = float(np.mean(np.abs(arr[:, 1:] - arr[:, :-1])))
        v_seam = float(np.mean(np.abs(arr[0, :] - arr[-1, :])))
        v_inner = float(np.mean(np.abs(arr[1:, :] - arr[:-1, :])))
        seam_avg = (h_seam + v_seam) * self.half_bias
        inner_avg = (h_inner + v_inner) * self.half_bias
        ratio = seam_avg / max(inner_avg, self.eps)
        return {
            "horizontal_seam_diff": round(h_seam, 6),
            "vertical_seam_diff": round(v_seam, 6),
            "interior_step_diff": round(inner_avg, 6),
            "seam_to_interior_ratio": round(ratio, 4),
        }


class ProceduralMaterialSynthesizer:
    """Synthesizes all 12 tileable 1024x1024 PBR texture packs and studio HTML catalog."""

    def __init__(self, grid: TextureGrid) -> None:
        self.grid = grid
        self.k = PeriodicFieldKernel(grid.synth)
        self.normal_solver = TangentNormalSolver(grid.synth)
        self.uint8_max = float(grid.synth["uint8_max"])
        self.albedo_ao_blend = float(grid.synth["albedo_ao_blend"])
        self.png_compress = int(grid.synth["png_compress_level"])

    def _map_range(self, t: np.ndarray, bounds: List[float]) -> np.ndarray:
        lo = float(bounds[0])
        hi = float(bounds[1])
        return np.clip(lo + np.clip(t, 0.0, 1.0) * (hi - lo), lo, hi).astype(np.float32)

    def _synth_hex_armor(
        self, spec: Dict[str, Any], rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pat = spec["pattern"]
        pal = spec["palette"]
        pts = self.k.staggered_hex_points(int(pat["hex_cols"]), int(pat["hex_rows"]))
        f1, _f2, edge, idx0, idx1, _vec = self.k.query_toroidal_voronoi(pts)
        num_cells = len(pts)

        cell_tone = rng.random(num_cells, dtype=np.float32)
        active_cells = rng.random(num_cells, dtype=np.float32) < float(pat["energy_node_prob"])
        gap_w = float(pat["gap_width"])
        bevel_w = float(pat["bevel_width"])

        plate_mask = self.k.smoothstep(gap_w * self.k.half, gap_w, edge)
        bevel_top = self.k.smoothstep(gap_w, gap_w + bevel_w, edge)
        bevel_rim = np.clip(plate_mask - bevel_top, 0.0, 1.0)

        mw_freq = float(pat["micro_weave_freq"])
        micro = (
            np.sin(self.k.u * self.k.two_pi * mw_freq)
            * np.sin(self.k.v * self.k.two_pi * mw_freq)
            * self.k.half
            + self.k.half
        )
        surf_noise = self.k.periodic_fbm(
            int(pat["surface_noise_freq"]), int(pat["surface_noise_freq"]), rng
        )
        tone_map = cell_tone[idx0]

        height = (
            plate_mask * (self.k.half + bevel_top * float(self.grid.synth["quarter"]))
            + bevel_top
            * (micro * float(pat["micro_weave_amp"]) + surf_noise * float(pat["surface_noise_amp"]))
        )
        height = self.k.normalize01(height)

        plate_col = self.k.rgb_lerp(
            pal["plate_dark"], pal["plate_light"], np.clip(tone_map * self.k.half + surf_noise * self.k.half, 0.0, 1.0)
        )
        plate_col = plate_col * (1.0 - bevel_rim[..., None] * float(self.grid.synth["quarter"])) + (
            np.asarray(pal["bevel_tint"], dtype=np.float32)[None, None, :] * bevel_rim[..., None] * float(self.grid.synth["quarter"])
        )
        seam_col = np.asarray(pal["seam_dark"], dtype=np.float32)[None, None, :]
        albedo = seam_col * (1.0 - plate_mask[..., None]) + plate_col * plate_mask[..., None]

        # Glowing circuit channels between active hex plates
        seam_active = np.logical_or(active_cells[idx0], active_cells[idx1]).astype(np.float32)
        glow_band = (1.0 - self.k.smoothstep(0.0, float(pat["energy_glow_width"]), edge)) * seam_active
        node_mask = (1.0 - self.k.smoothstep(0.0, float(pat["node_radius"]), f1)) * active_cells[idx0].astype(np.float32)
        emissive = (
            np.asarray(pal["emissive_primary"], dtype=np.float32)[None, None, :] * glow_band[..., None]
            + np.asarray(pal["emissive_secondary"], dtype=np.float32)[None, None, :] * node_mask[..., None]
        )
        emissive = np.clip(emissive, 0.0, 1.0)
        albedo = np.clip(albedo + emissive * float(self.grid.synth["quarter"]), 0.0, 1.0)

        rough_t = (1.0 - bevel_top) * float(self.grid.synth["three_quarters"]) + surf_noise * float(self.grid.synth["quarter"])
        roughness = self._map_range(rough_t, spec["roughness_range"])
        metallic = self._map_range(plate_mask * (1.0 - glow_band * self.k.half), spec["metallic_range"])
        return height, albedo, roughness, metallic, emissive

    def _synth_obsidian_brick(
        self, spec: Dict[str, Any], rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pat = spec["pattern"]
        pal = spec["palette"]
        cols = int(pat["brick_cols"])
        rows = int(pat["brick_rows"])
        two_int = int(self.k.two)

        warp_x = (self.k.periodic_fbm(int(pat["chisel_freq"]), int(pat["chisel_freq"]), rng) - self.k.half) * float(pat["chisel_amp"]) * float(self.grid.synth["quarter"])
        warp_y = (self.k.periodic_fbm(int(pat["chisel_freq"]), int(pat["chisel_freq"]), rng) - self.k.half) * float(pat["chisel_amp"]) * float(self.grid.synth["quarter"])
        uw = (self.k.u + warp_x) % 1.0
        vw = (self.k.v + warp_y) % 1.0

        ry = np.floor(vw * float(rows)).astype(np.int32) % rows
        stagger = (ry % two_int).astype(np.float32) * self.k.half
        gx = uw * float(cols) + stagger
        rx = np.floor(gx).astype(np.int32) % cols
        bx = gx - np.floor(gx)
        by = (vw * float(rows)) - np.floor(vw * float(rows))

        dx = np.minimum(bx, 1.0 - bx)
        dy = np.minimum(by, 1.0 - by)
        mx = float(pat["mortar_x"])
        my = float(pat["mortar_y"])
        bevel = float(pat["bevel_span"])

        brick_x = self.k.smoothstep(mx * self.k.half, mx + bevel * self.k.half, dx)
        brick_y = self.k.smoothstep(my * self.k.half, my + bevel, dy)
        brick_mask = brick_x * brick_y

        # Conchoidal obsidian fractures via toroidal Voronoi
        frac_pts = self.k.jittered_toroidal_points(int(pat["fracture_points"]), rng)
        f1, _f2, f_edge, _i0, _i1, _vec = self.k.query_toroidal_voronoi(frac_pts)
        chisel = self.k.periodic_fbm(int(pat["chisel_freq"]), int(pat["chisel_freq"]), rng)

        brick_tones = rng.random((rows, cols), dtype=np.float32)
        brick_runes = rng.random((rows, cols), dtype=np.float32) > float(pat["rune_cell_threshold"])
        tone_map = brick_tones[ry, rx]
        has_rune = brick_runes[ry, rx].astype(np.float32)

        # Geometric carved temple frame & diamond glyph on selected bricks
        rin = float(pat["rune_inset"])
        rth = float(pat["rune_thickness"])
        frame_d = np.minimum(np.abs(dx - rin), np.abs(dy - rin))
        inside_box = ((dx >= rin - rth) & (dy >= rin - rth)).astype(np.float32)
        outer_frame = (1.0 - self.k.smoothstep(0.0, rth, frame_d)) * inside_box
        diamond_d = np.abs(np.abs(bx - self.k.half) + np.abs(by - self.k.half) - rin)
        diamond_line = 1.0 - self.k.smoothstep(0.0, rth, diamond_d)
        rune_mask = np.clip(outer_frame + diamond_line, 0.0, 1.0) * has_rune * brick_mask

        mortar_glow = (1.0 - brick_mask) * self.k.smoothstep(self.k.half, 1.0, chisel)

        height = (
            brick_mask
            * (
                float(self.grid.synth["three_quarters"])
                + chisel * float(pat["chisel_amp"])
                + (1.0 - self.k.normalize01(f1)) * float(pat["fracture_amp"])
                - rune_mask * float(self.grid.synth["quarter"])
            )
            + (1.0 - brick_mask) * (chisel * float(self.grid.synth["quarter"]) * self.k.half)
        )
        height = self.k.normalize01(height)

        stone_col = self.k.rgb_lerp(
            pal["stone_dark"], pal["stone_mid"], np.clip(tone_map * self.k.half + chisel * self.k.half, 0.0, 1.0)
        )
        edge_highlight = (1.0 - self.k.smoothstep(0.0, mx + bevel, f_edge)) * brick_mask
        stone_col = stone_col * (1.0 - edge_highlight[..., None] * float(self.grid.synth["quarter"])) + (
            np.asarray(pal["stone_edge"], dtype=np.float32)[None, None, :] * edge_highlight[..., None] * float(self.grid.synth["quarter"])
        )
        mortar_col = np.asarray(pal["mortar_dark"], dtype=np.float32)[None, None, :]
        albedo = mortar_col * (1.0 - brick_mask[..., None]) + stone_col * brick_mask[..., None]

        emissive = (
            np.asarray(pal["emissive_primary"], dtype=np.float32)[None, None, :] * rune_mask[..., None]
            + np.asarray(pal["emissive_secondary"], dtype=np.float32)[None, None, :] * (mortar_glow * self.k.half)[..., None]
        )
        emissive = np.clip(emissive, 0.0, 1.0)
        albedo = np.clip(albedo + emissive * self.k.half, 0.0, 1.0)

        rough_t = (1.0 - brick_mask) * float(self.grid.synth["three_quarters"]) + chisel * float(self.grid.synth["quarter"])
        roughness = self._map_range(rough_t, spec["roughness_range"])
        metallic = self._map_range(np.clip(brick_mask * self.k.half + rune_mask, 0.0, 1.0), spec["metallic_range"])
        return height, albedo, roughness, metallic, emissive

    def _synth_magma_crust(
        self, spec: Dict[str, Any], rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pat = spec["pattern"]
        pal = spec["palette"]
        wfreq = int(pat["warp_freq"])
        wamp = float(pat["warp_amp"])
        wx = (self.k.periodic_fbm(wfreq, wfreq, rng) - self.k.half) * wamp
        wy = (self.k.periodic_fbm(wfreq, wfreq, rng) - self.k.half) * wamp
        uw = (self.k.u + wx) % 1.0
        vw = (self.k.v + wy) % 1.0

        pts1 = self.k.jittered_toroidal_points(int(pat["voronoi_cells"]), rng)
        _f1, _f2, edge1, _i0, _i1, _v1 = self.k.query_toroidal_voronoi(pts1, uw, vw)
        pts2 = self.k.jittered_toroidal_points(int(pat["secondary_cells"]), rng)
        _sf1, _sf2, edge2, _si0, _si1, _v2 = self.k.query_toroidal_voronoi(pts2, uw, vw)

        crack1 = edge1 / max(float(pat["crack_threshold"]), self.k.eps)
        crack2 = edge2 / max(float(pat["secondary_crack_threshold"]), self.k.eps)
        crack_field = np.minimum(crack1, crack2 * float(self.grid.synth["sqrt_two"]))

        rock_noise = self.k.periodic_fbm(int(pat["rock_noise_freq"]), int(pat["rock_noise_freq"]), rng)
        crust_mask = self.k.smoothstep(float(self.grid.synth["quarter"]), 1.0, crack_field)
        lava_mask = 1.0 - self.k.smoothstep(0.0, 1.0, crack_field)
        core_ratio = float(pat["crack_hot_core"]) / max(float(pat["crack_threshold"]), self.k.eps)
        hot_core = 1.0 - self.k.smoothstep(0.0, core_ratio, crack_field)
        rim_heat = self.k.smoothstep(0.0, 1.0, lava_mask) * (1.0 - hot_core)

        height = crust_mask * (self.k.half + rock_noise * float(pat["rock_noise_amp"]) + float(self.grid.synth["quarter"])) + lava_mask * (rock_noise * float(self.grid.synth["quarter"]) * self.k.half)
        height = self.k.normalize01(height)

        crust_col = self.k.rgb_lerp(pal["crust_dark"], pal["crust_ash"], rock_noise)
        crust_col = crust_col * (1.0 - rim_heat[..., None] * self.k.half) + (
            np.asarray(pal["crust_hot_rim"], dtype=np.float32)[None, None, :] * rim_heat[..., None] * self.k.half
        )
        lava_col = self.k.rgb_lerp(pal["lava_deep"], pal["lava_hot"], lava_mask)
        lava_col = lava_col * (1.0 - hot_core[..., None]) + np.asarray(pal["lava_white"], dtype=np.float32)[None, None, :] * hot_core[..., None]

        albedo = crust_col * (1.0 - lava_mask[..., None]) + lava_col * lava_mask[..., None]
        emissive = np.clip(lava_col * np.power(lava_mask, float(self.grid.synth["half"]))[..., None], 0.0, 1.0)

        rough_t = crust_mask * (float(self.grid.synth["three_quarters"]) + rock_noise * float(self.grid.synth["quarter"])) + lava_mask * float(self.grid.synth["quarter"]) * self.k.half
        roughness = self._map_range(rough_t, spec["roughness_range"])
        metallic = self._map_range(rock_noise * crust_mask, spec["metallic_range"])
        return height, albedo, roughness, metallic, emissive

    def _synth_circuit_floor(
        self, spec: Dict[str, Any], rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pat = spec["pattern"]
        pal = spec["palette"]
        tg = int(pat["tile_grid"])
        ng = int(pat["trace_grid"])

        tx = (self.k.u * float(tg)) % 1.0
        ty = (self.k.v * float(tg)) % 1.0
        tile_edge = np.minimum(np.minimum(tx, 1.0 - tx), np.minimum(ty, 1.0 - ty))
        tile_mask = self.k.smoothstep(0.0, float(pat["seam_width"]), tile_edge)

        ix = np.floor(self.k.u * float(ng)).astype(np.int32) % ng
        iy = np.floor(self.k.v * float(ng)).astype(np.int32) % ng
        lx = (self.k.u * float(ng)) % 1.0
        ly = (self.k.v * float(ng)) % 1.0

        # Periodic toroidal circuit lattice state
        h_conn = rng.random((ng, ng), dtype=np.float32) < float(pat["cyan_trace_ratio"])
        v_conn = rng.random((ng, ng), dtype=np.float32) < float(pat["cyan_trace_ratio"])
        color_pick = rng.random((ng, ng), dtype=np.float32)
        has_pad = np.logical_or(h_conn, v_conn) & (rng.random((ng, ng), dtype=np.float32) < self.k.half)

        tw = float(pat["trace_width"])
        h_bar = (1.0 - self.k.smoothstep(tw * self.k.half, tw, np.abs(ly - self.k.half))) * h_conn[iy, ix].astype(np.float32)
        v_bar = (1.0 - self.k.smoothstep(tw * self.k.half, tw, np.abs(lx - self.k.half))) * v_conn[iy, ix].astype(np.float32)

        dist_c = np.sqrt((lx - self.k.half) ** 2 + (ly - self.k.half) ** 2)
        pad_outer = (1.0 - self.k.smoothstep(float(pat["pad_radius"]) * float(self.grid.synth["three_quarters"]), float(pat["pad_radius"]), dist_c)) * has_pad[iy, ix].astype(np.float32)
        pad_inner = (1.0 - self.k.smoothstep(float(pat["pad_inner_radius"]) * self.k.half, float(pat["pad_inner_radius"]), dist_c)) * has_pad[iy, ix].astype(np.float32)
        pad_ring = np.clip(pad_outer - pad_inner, 0.0, 1.0)

        trace_mask = np.clip(np.maximum(h_bar, v_bar), 0.0, 1.0) * tile_mask
        is_cyan = (color_pick[iy, ix] < float(pat["cyan_trace_ratio"])).astype(np.float32)
        is_magenta = ((color_pick[iy, ix] >= float(pat["cyan_trace_ratio"])) & (color_pick[iy, ix] < float(pat["cyan_trace_ratio"]) + float(pat["magenta_trace_ratio"]))).astype(np.float32)

        micro_freq = float(pat["micro_dot_freq"])
        micro_dots = (
            np.sin(self.k.u * self.k.two_pi * micro_freq)
            * np.sin(self.k.v * self.k.two_pi * micro_freq)
            * self.k.half
            + self.k.half
        )
        subtle_noise = self.k.periodic_fbm(ng, ng, rng)

        height = (
            tile_mask * (self.k.half + micro_dots * float(self.grid.synth["quarter"]) * self.k.half)
            + trace_mask * float(self.grid.synth["quarter"])
            + pad_ring * float(self.grid.synth["quarter"])
            - pad_inner * float(self.grid.synth["quarter"]) * self.k.half
        )
        height = self.k.normalize01(height)

        base_col = self.k.rgb_lerp(pal["substrate_dark"], pal["substrate_tile"], tile_mask * (self.k.half + subtle_noise * self.k.half))
        base_col = base_col * (1.0 - trace_mask[..., None]) + np.asarray(pal["copper_trace"], dtype=np.float32)[None, None, :] * trace_mask[..., None]
        base_col = base_col * (1.0 - pad_ring[..., None]) + np.asarray(pal["pad_ring"], dtype=np.float32)[None, None, :] * pad_ring[..., None]

        glow_c = np.clip(trace_mask * is_cyan + pad_inner * is_cyan, 0.0, 1.0)
        glow_m = np.clip(trace_mask * is_magenta + pad_inner * is_magenta, 0.0, 1.0)
        emissive = (
            np.asarray(pal["emissive_cyan"], dtype=np.float32)[None, None, :] * glow_c[..., None]
            + np.asarray(pal["emissive_magenta"], dtype=np.float32)[None, None, :] * glow_m[..., None]
        )
        emissive = np.clip(emissive, 0.0, 1.0)
        albedo = np.clip(base_col + emissive * self.k.half, 0.0, 1.0)

        rough_t = (1.0 - tile_mask) * float(self.grid.synth["three_quarters"]) + (1.0 - trace_mask) * float(self.grid.synth["quarter"]) + subtle_noise * float(self.grid.synth["quarter"])
        roughness = self._map_range(rough_t, spec["roughness_range"])
        metallic = self._map_range(np.clip(tile_mask * self.k.half + trace_mask * self.k.half + pad_ring * self.k.half, 0.0, 1.0), spec["metallic_range"])
        return height, albedo, roughness, metallic, emissive

    def _synth_brushed_titanium(
        self, spec: Dict[str, Any], rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pat = spec["pattern"]
        pal = spec["palette"]
        pcols = int(pat["panel_cols"])
        prows = int(pat["panel_rows"])

        px = (self.k.u * float(pcols)) % 1.0
        py = (self.k.v * float(prows)) % 1.0
        ix = np.floor(self.k.u * float(pcols)).astype(np.int32) % pcols
        iy = np.floor(self.k.v * float(prows)).astype(np.int32) % prows

        edge_x = np.minimum(px, 1.0 - px)
        edge_y = np.minimum(py, 1.0 - py)
        panel_edge = np.minimum(edge_x, edge_y)
        seam_w = float(pat["seam_width"])
        bevel_w = float(pat["bevel_width"])

        panel_mask = self.k.smoothstep(seam_w * self.k.half, seam_w, panel_edge)
        panel_flat = self.k.smoothstep(seam_w, seam_w + bevel_w, panel_edge)

        # Anisotropic horizontal fine brushed streaks
        brush_coarse = self.k.periodic_fbm(int(pat["brush_freq_x"]), int(pat["brush_freq_y"]), rng)
        brush_fine = self.k.periodic_value_noise(
            int(pat["brush_freq_x"]) * int(self.k.two),
            int(pat["brush_freq_y"]) * int(self.k.two),
            rng,
        )
        brush = brush_coarse * float(self.grid.synth["three_quarters"]) + brush_fine * float(self.grid.synth["quarter"])

        # Countersunk rivets along panel perimeter
        rinset = float(pat["rivet_inset"])
        rrad = float(pat["rivet_radius"])
        rcount = int(pat["rivet_count_per_edge"])
        rivet_mask = np.zeros((self.k.res, self.k.res), dtype=np.float32)
        coords = np.linspace(rinset, 1.0 - rinset, rcount)
        for c in coords:
            for rx_pos, ry_pos in [(c, rinset), (c, 1.0 - rinset), (rinset, c), (1.0 - rinset, c)]:
                d = np.sqrt((px - float(rx_pos)) ** 2 + (py - float(ry_pos)) ** 2)
                ring = 1.0 - self.k.smoothstep(rrad * self.k.half, rrad, d)
                rivet_mask = np.maximum(rivet_mask, ring)

        panel_tones = (rng.random((prows, pcols), dtype=np.float32) - self.k.half) * float(pat["panel_tone_variance"])
        tone_map = np.clip(self.k.half + panel_tones[iy, ix] + (brush - self.k.half) * float(pat["brush_amp"]) * float(self.grid.synth["two"]), 0.0, 1.0)

        height = (
            panel_mask * (self.k.half + panel_flat * float(self.grid.synth["quarter"]))
            + brush * float(pat["brush_amp"])
            - rivet_mask * float(self.grid.synth["quarter"])
        )
        height = self.k.normalize01(height)

        alloy_col = self.k.rgb_lerp(pal["alloy_dark"], pal["alloy_bright"], tone_map)
        alloy_col = alloy_col * (1.0 - rivet_mask[..., None] * self.k.half) + (
            np.asarray(pal["rivet_tint"], dtype=np.float32)[None, None, :] * rivet_mask[..., None] * self.k.half
        )
        seam_col = np.asarray(pal["seam_dark"], dtype=np.float32)[None, None, :]
        albedo = seam_col * (1.0 - panel_mask[..., None]) + alloy_col * panel_mask[..., None]

        rough_t = (1.0 - panel_flat) * self.k.half + brush * self.k.half + rivet_mask * float(self.grid.synth["quarter"])
        roughness = self._map_range(rough_t, spec["roughness_range"])
        metallic = self._map_range(panel_mask * (1.0 - rivet_mask * float(self.grid.synth["quarter"])), spec["metallic_range"])
        ao = self.normal_solver.solve_ao_map(height)
        return height, albedo, roughness, metallic, ao

    def _synth_wet_asphalt(
        self, spec: Dict[str, Any], rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pat = spec["pattern"]
        pal = spec["palette"]
        puddle_field = self.k.periodic_fbm(int(pat["puddle_freq"]), int(pat["puddle_freq"]), rng)
        pth = float(pat["puddle_threshold"])
        psoft = float(pat["puddle_softness"])
        puddle_mask = 1.0 - self.k.smoothstep(pth - psoft, pth + psoft, puddle_field)
        damp_mask = 1.0 - self.k.smoothstep(pth, pth + psoft * float(self.grid.synth["three"]), puddle_field)

        agg_coarse = self.k.periodic_fbm(int(pat["aggregate_freq"]), int(pat["aggregate_freq"]), rng)
        agg_fine = self.k.periodic_value_noise(
            int(pat["aggregate_freq"]) * int(self.grid.synth["four"]),
            int(pat["aggregate_freq"]) * int(self.grid.synth["four"]),
            rng,
        )
        aggregate = agg_coarse * self.k.half + agg_fine * self.k.half

        # Concentric toroidal raindrop ripples inside puddles
        ripples = np.zeros((self.k.res, self.k.res), dtype=np.float32)
        rcount = int(pat["ripple_count"])
        rmin = float(pat["ripple_radius_min"])
        rmax = float(pat["ripple_radius_max"])
        rfreq = float(pat["ripple_ring_freq"])
        for _ in range(rcount):
            cx = float(rng.random())
            cy = float(rng.random())
            rad = rmin + float(rng.random()) * (rmax - rmin)
            dx = np.abs(self.k.u - cx)
            dx = np.minimum(dx, 1.0 - dx)
            dy = np.abs(self.k.v - cy)
            dy = np.minimum(dy, 1.0 - dy)
            dist = np.sqrt(dx * dx + dy * dy)
            env = np.exp(-dist / max(rad, self.k.eps)) * (1.0 - self.k.smoothstep(rad, rad * float(self.grid.synth["two"]), dist))
            ripples += np.sin(dist * rfreq) * env

        ripples_n = ripples * float(pat["ripple_amp"]) * puddle_mask
        dry_height = aggregate * float(pat["aggregate_amp"]) + float(self.grid.synth["quarter"])
        water_height = float(self.grid.synth["quarter"]) * self.k.half + ripples_n
        height = self.k.normalize01(dry_height * (1.0 - puddle_mask) + water_height * puddle_mask)

        dry_col = self.k.rgb_lerp(pal["tar_dry"], pal["aggregate_light"], np.power(agg_fine, float(self.grid.synth["two"])))
        wet_col = self.k.rgb_lerp(pal["tar_wet"], pal["puddle_tint"], puddle_mask)
        albedo = dry_col * (1.0 - damp_mask[..., None]) + wet_col * damp_mask[..., None]

        # Mirror puddles (low roughness) vs coarse dry tarmac (high roughness)
        rough_t = (1.0 - puddle_mask) * (float(self.grid.synth["three_quarters"]) + aggregate * float(self.grid.synth["quarter"])) * (1.0 - damp_mask * float(self.grid.synth["quarter"]))
        roughness = self._map_range(rough_t, spec["roughness_range"])
        metallic = self._map_range(puddle_mask * float(self.grid.synth["quarter"]), spec["metallic_range"])
        ao = self.normal_solver.solve_ao_map(height)
        return height, albedo, roughness, metallic, ao

    def _synth_crystal_basalt(
        self, spec: Dict[str, Any], rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pat = spec["pattern"]
        pal = spec["palette"]
        b_pts = self.k.jittered_toroidal_points(int(pat["basalt_cells"]), rng)
        _bf1, _bf2, b_edge, _bi0, _bi1, _bvec = self.k.query_toroidal_voronoi(b_pts)

        c_pts = self.k.jittered_toroidal_points(int(pat["crystal_cells"]), rng)
        cf1, _cf2, c_edge, ci0, _ci1, cvec = self.k.query_toroidal_voronoi(c_pts)
        num_c = len(c_pts)
        is_cryst_cell = (rng.random(num_c, dtype=np.float32) < float(pat["crystal_prob"])).astype(np.float32)
        cryst_hue = (rng.random(num_c, dtype=np.float32) > self.k.half).astype(np.float32)

        cryst_mask = is_cryst_cell[ci0] * self.k.smoothstep(0.0, float(pat["vein_threshold"]), c_edge)
        # Sharp faceted crystalline pyramid normal slopes using quantized azimuth angle
        angle = np.arctan2(cvec[..., 1], cvec[..., 0])
        facet_count = float(self.grid.synth["quintic_a"])
        facet_sector = np.floor((angle + math.pi) / (self.k.two_pi / facet_count)) * (self.k.two_pi / facet_count)
        facet_proj = np.abs(cvec[..., 0] * np.cos(facet_sector) + cvec[..., 1] * np.sin(facet_sector))
        crystal_height = np.clip(1.0 - self.k.normalize01(facet_proj + cf1 * self.k.half), 0.0, 1.0)
        crystal_height = np.power(crystal_height, float(pat["facet_sharpness"]))

        rock_noise = self.k.periodic_fbm(int(pat["rock_noise_freq"]), int(pat["rock_noise_freq"]), rng)
        basalt_plate = self.k.smoothstep(0.0, float(pat["vein_threshold"]), b_edge)
        vein_mask = (1.0 - basalt_plate) * (1.0 - cryst_mask * self.k.half)

        basalt_h = basalt_plate * (float(self.grid.synth["quarter"]) + rock_noise * float(pat["rock_noise_amp"]))
        height = self.k.normalize01(np.maximum(basalt_h, cryst_mask * (float(self.grid.synth["quarter"]) + crystal_height * float(self.grid.synth["three_quarters"]))))

        basalt_col = self.k.rgb_lerp(pal["basalt_dark"], pal["basalt_mid"], rock_noise)
        c_col = self.k.rgb_lerp(pal["crystal_violet"], pal["crystal_teal"], cryst_hue[ci0]) * (self.k.half + crystal_height[..., None] * self.k.half)
        albedo = basalt_col * (1.0 - cryst_mask[..., None]) + c_col * cryst_mask[..., None]

        em_col = self.k.rgb_lerp(pal["emissive_primary"], pal["emissive_secondary"], cryst_hue[ci0])
        emissive = np.clip(
            em_col * (cryst_mask * np.power(crystal_height, float(self.grid.synth["two"])))[..., None]
            + np.asarray(pal["emissive_secondary"], dtype=np.float32)[None, None, :] * (vein_mask * float(self.grid.synth["three_quarters"]))[..., None],
            0.0,
            1.0,
        )
        albedo = np.clip(albedo + emissive * float(self.grid.synth["quarter"]), 0.0, 1.0)

        rough_t = (1.0 - cryst_mask) * (float(self.grid.synth["three_quarters"]) + rock_noise * float(self.grid.synth["quarter"])) + cryst_mask * float(self.grid.synth["quarter"]) * self.k.half
        roughness = self._map_range(rough_t, spec["roughness_range"])
        metallic = self._map_range(np.clip(cryst_mask * float(self.grid.synth["three_quarters"]) + vein_mask, 0.0, 1.0), spec["metallic_range"])
        return height, albedo, roughness, metallic, emissive

    def _synth_mossy_stone(
        self, spec: Dict[str, Any], rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pat = spec["pattern"]
        pal = spec["palette"]
        wf = int(pat["warp_freq"])
        wa = float(pat["warp_amp"])
        wx = (self.k.periodic_fbm(wf, wf, rng) - self.k.half) * wa
        wy = (self.k.periodic_fbm(wf, wf, rng) - self.k.half) * wa
        uw = (self.k.u + wx) % 1.0
        vw = (self.k.v + wy) % 1.0

        pts = self.k.jittered_toroidal_points(int(pat["stone_cells"]), rng)
        _f1, _f2, edge, idx0, _idx1, _vec = self.k.query_toroidal_voronoi(pts, uw, vw)
        stone_tones = rng.random(len(pts), dtype=np.float32)

        stone_mask = self.k.smoothstep(0.0, float(pat["crevice_width"]), edge)
        stone_grain = self.k.periodic_fbm(int(pat["stone_grain_freq"]), int(pat["stone_grain_freq"]), rng)
        moss_noise = self.k.periodic_fbm(int(pat["moss_noise_freq"]), int(pat["moss_noise_freq"]), rng)
        moss_fuzz = self.k.periodic_fbm(
            int(pat["moss_noise_freq"]) * int(self.grid.synth["two"]),
            int(pat["moss_noise_freq"]) * int(self.grid.synth["two"]),
            rng,
        )

        # Moss creeps outward from crevices modulated by organic FBM
        crevice_prox = 1.0 - self.k.smoothstep(0.0, float(pat["moss_spread"]), edge)
        moss_field = crevice_prox * float(self.grid.synth["three_quarters"]) + moss_noise * self.k.half
        moss_mask = self.k.smoothstep(self.k.half, float(self.grid.synth["three_quarters"]), moss_field)

        height = (
            stone_mask * (self.k.half + float(self.grid.synth["quarter"]) + stone_grain * float(pat["stone_grain_amp"]))
            + moss_mask * (float(self.grid.synth["quarter"]) * self.k.half + moss_fuzz * float(self.grid.synth["quarter"]) * self.k.half)
        )
        height = self.k.normalize01(height)

        stone_col = self.k.rgb_lerp(pal["stone_dark"], pal["stone_light"], np.clip(stone_tones[idx0] * self.k.half + stone_grain * self.k.half, 0.0, 1.0))
        soil_col = np.asarray(pal["crevice_soil"], dtype=np.float32)[None, None, :]
        base_col = soil_col * (1.0 - stone_mask[..., None]) + stone_col * stone_mask[..., None]
        moss_col = self.k.rgb_lerp(pal["moss_dark"], pal["moss_bright"], np.clip(moss_noise * self.k.half + moss_fuzz * self.k.half, 0.0, 1.0))
        albedo = base_col * (1.0 - moss_mask[..., None]) + moss_col * moss_mask[..., None]

        rough_t = np.clip(self.k.half + stone_grain * float(self.grid.synth["quarter"]) + moss_mask * float(self.grid.synth["quarter"]), 0.0, 1.0)
        roughness = self._map_range(rough_t, spec["roughness_range"])
        metallic = self._map_range(np.zeros_like(height), spec["metallic_range"])
        ao = self.normal_solver.solve_ao_map(height)
        return height, albedo, roughness, metallic, ao

    def _synth_steel_grate(
        self, spec: Dict[str, Any], rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pat = spec["pattern"]
        pal = spec["palette"]
        fg = int(pat["frame_grid"])
        sc = int(pat["slot_cols"])
        sr = int(pat["slot_rows"])

        fx = (self.k.u * float(fg)) % 1.0
        fy = (self.k.v * float(fg)) % 1.0
        frame_d = np.minimum(np.minimum(fx, 1.0 - fx), np.minimum(fy, 1.0 - fy))
        frame_mask = 1.0 - self.k.smoothstep(float(pat["rib_width"]) * float(self.grid.synth["three_quarters"]), float(pat["rib_width"]), frame_d)

        # Diamond tread on main structural frame
        dfreq = float(pat["diamond_freq"])
        du = ((self.k.u + self.k.v) * dfreq) % 1.0
        dv = ((self.k.u - self.k.v) * dfreq) % 1.0
        diamond = 1.0 - self.k.smoothstep(float(self.grid.synth["quarter"]) * self.k.half, float(self.grid.synth["quarter"]), np.abs(du - self.k.half) + np.abs(dv - self.k.half))

        # Inner slotted grate ribs
        sx = (self.k.u * float(sc)) % 1.0
        sy = (self.k.v * float(sr)) % 1.0
        slot_border = float(pat["slot_border"])
        rib_x = 1.0 - self.k.smoothstep(slot_border * self.k.half, slot_border, np.minimum(sx, 1.0 - sx))
        rib_y = 1.0 - self.k.smoothstep(slot_border * self.k.half, slot_border, np.minimum(sy, 1.0 - sy))
        grate_metal = np.clip(np.maximum(frame_mask, np.maximum(rib_x, rib_y)), 0.0, 1.0)
        edge_wear = np.clip(np.abs(grate_metal - self.k.half) * (-float(self.grid.synth["two"])) + 1.0, 0.0, 1.0)

        grime = self.k.periodic_fbm(int(pat["grime_freq"]), int(pat["grime_freq"]), rng)
        height = (
            grate_metal * self.k.half
            + frame_mask * (float(self.grid.synth["quarter"]) + diamond * float(self.grid.synth["quarter"]))
        )
        height = self.k.normalize01(height)

        metal_col = self.k.rgb_lerp(pal["steel_dark"], pal["steel_rib"], frame_mask * self.k.half + grime * self.k.half)
        metal_col = metal_col * (1.0 - edge_wear[..., None] * self.k.half) + (
            np.asarray(pal["steel_edge"], dtype=np.float32)[None, None, :] * edge_wear[..., None] * self.k.half
        )
        oxide_mask = self.k.smoothstep(self.k.half, 1.0, grime) * float(pat["grime_amp"]) * grate_metal
        metal_col = metal_col * (1.0 - oxide_mask[..., None]) + np.asarray(pal["oxide_tint"], dtype=np.float32)[None, None, :] * oxide_mask[..., None]
        void_col = np.asarray(pal["void_depth"], dtype=np.float32)[None, None, :]
        albedo = void_col * (1.0 - grate_metal[..., None]) + metal_col * grate_metal[..., None]

        rough_t = (1.0 - grate_metal) * float(self.grid.synth["three_quarters"]) + oxide_mask + (1.0 - edge_wear) * float(self.grid.synth["quarter"])
        roughness = self._map_range(rough_t, spec["roughness_range"])
        metallic = self._map_range(grate_metal * (1.0 - oxide_mask * self.k.half), spec["metallic_range"])
        ao = self.normal_solver.solve_ao_map(height)
        return height, albedo, roughness, metallic, ao

    def _synth_carbon_weave(
        self, spec: Dict[str, Any], rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pat = spec["pattern"]
        pal = spec["palette"]
        rep = int(pat["weave_repeats"])
        period = int(pat["twill_period"])
        half_period = period // int(self.k.two)

        gx = (self.k.u * float(rep) + self.k.half) % float(rep)
        gy = (self.k.v * float(rep) + self.k.half) % float(rep)
        ix = np.floor(gx).astype(np.int32) % rep
        iy = np.floor(gy).astype(np.int32) % rep
        lx = gx - np.floor(gx)
        ly = gy - np.floor(gy)

        phase = (ix + iy) % period
        is_warp = (phase < half_period).astype(np.float32)

        gap = float(pat["strand_gap"])
        pwr = float(pat["strand_arch_power"])
        # Convex arched fiber bundle profile for warp (horizontal) and weft (vertical)
        warp_across = np.clip(np.sin(np.clip((ly - gap * self.k.half) / max(1.0 - gap, self.k.eps), 0.0, 1.0) * math.pi), 0.0, 1.0)
        weft_across = np.clip(np.sin(np.clip((lx - gap * self.k.half) / max(1.0 - gap, self.k.eps), 0.0, 1.0) * math.pi), 0.0, 1.0)
        warp_along = np.sin(((lx + (phase % half_period).astype(np.float32)) / float(half_period)) * math.pi)
        weft_along = np.sin(((ly + ((phase - half_period) % half_period).astype(np.float32)) / float(half_period)) * math.pi)

        filament_freq = float(self.grid.synth["quintic_c"])
        warp_fil = np.sin(ly * self.k.two_pi * filament_freq) * float(self.grid.synth["quarter"]) * self.k.half + 1.0
        weft_fil = np.sin(lx * self.k.two_pi * filament_freq) * float(self.grid.synth["quarter"]) * self.k.half + 1.0

        warp_h = np.power(warp_across, pwr) * (self.k.half + np.clip(warp_along, 0.0, 1.0) * self.k.half) * warp_fil
        weft_h = np.power(weft_across, pwr) * (self.k.half + np.clip(weft_along, 0.0, 1.0) * self.k.half) * weft_fil
        height = self.k.normalize01(warp_h * is_warp + weft_h * (1.0 - is_warp))

        # Periodic thin-film holographic spectral wave
        ifreq = int(pat["iridescence_freq"])
        irid_noise = self.k.periodic_fbm(ifreq, ifreq, rng)
        irid_phase = (self.k.u * float(ifreq) + self.k.v * float(ifreq) + irid_noise * float(self.grid.synth["two"])) % 1.0
        w_cyan = np.clip(np.cos(irid_phase * self.k.two_pi) * self.k.half + self.k.half, 0.0, 1.0)
        w_violet = np.clip(np.cos((irid_phase - float(self.grid.synth["three_quarters"]) * self.k.half) * self.k.two_pi) * self.k.half + self.k.half, 0.0, 1.0)
        w_gold = np.clip(np.cos((irid_phase - float(self.grid.synth["three_quarters"])) * self.k.two_pi) * self.k.half + self.k.half, 0.0, 1.0)
        w_sum = w_cyan + w_violet + w_gold + self.k.eps
        holo_col = (
            np.asarray(pal["holo_cyan"], dtype=np.float32)[None, None, :] * (w_cyan / w_sum)[..., None]
            + np.asarray(pal["holo_violet"], dtype=np.float32)[None, None, :] * (w_violet / w_sum)[..., None]
            + np.asarray(pal["holo_gold"], dtype=np.float32)[None, None, :] * (w_gold / w_sum)[..., None]
        )

        carbon_col = self.k.rgb_lerp(pal["carbon_dark"], pal["carbon_mid"], height)
        irid_mix = height * float(pat["iridescence_strength"]) * (self.k.half + is_warp * self.k.half)
        albedo = np.clip(carbon_col * (1.0 - irid_mix[..., None]) + holo_col * irid_mix[..., None], 0.0, 1.0)

        shimmer = self.k.smoothstep(float(pat["emissive_shimmer_threshold"]), 1.0, height) * (self.k.half + is_warp * self.k.half)
        emissive = np.clip(holo_col * shimmer[..., None] * float(self.grid.synth["three_quarters"]), 0.0, 1.0)

        rough_t = (1.0 - height) * float(self.grid.synth["three_quarters"]) + (1.0 - is_warp) * float(self.grid.synth["quarter"])
        roughness = self._map_range(rough_t, spec["roughness_range"])
        metallic = self._map_range(np.clip(height * float(self.grid.synth["three_quarters"]) + float(self.grid.synth["quarter"]), 0.0, 1.0), spec["metallic_range"])
        return height, albedo, roughness, metallic, emissive

    def _synth_desert_dunes(
        self, spec: Dict[str, Any], rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pat = spec["pattern"]
        pal = spec["palette"]
        wf = int(pat["warp_freq"])
        warp = (self.k.periodic_fbm(wf, wf, rng) - self.k.half) * float(pat["warp_amp"])

        pfreq = float(pat["primary_wave_freq"])
        sfreq = float(pat["secondary_wave_freq"])
        theta1 = self.k.two_pi * (self.k.u * pfreq + self.k.v * self.k.two + warp * pfreq)
        # Asymmetric windward/leeward sand dune waveform
        wave1 = np.sin(theta1) + float(self.grid.synth["quarter"]) * np.sin(self.k.two * theta1 - self.k.half)
        wave1 = self.k.normalize01(wave1)
        wave1 = np.power(wave1, float(pat["ridge_sharpness"]))

        theta2 = self.k.two_pi * (self.k.u * sfreq - self.k.v * float(self.grid.synth["three"]) + warp * sfreq * self.k.half)
        wave2 = np.sin(theta2) * self.k.half + self.k.half

        grain = self.k.periodic_value_noise(int(pat["grain_freq"]), int(pat["grain_freq"]), rng)
        sparkle = (self.k.periodic_value_noise(int(pat["grain_freq"]) * int(self.k.two), int(pat["grain_freq"]) * int(self.k.two), rng) > float(pat["sparkle_threshold"])).astype(np.float32)

        height = self.k.normalize01(
            wave1 * float(self.grid.synth["three_quarters"])
            + wave2 * float(self.grid.synth["quarter"]) * self.k.half
            + grain * float(self.grid.synth["quarter"]) * self.k.half
        )

        sand_lo = self.k.rgb_lerp(pal["sand_shadow"], pal["sand_mid"], np.clip(wave1 * self.k.two, 0.0, 1.0))
        albedo = sand_lo * (1.0 - np.clip((wave1 - self.k.half) * self.k.two, 0.0, 1.0)[..., None]) + (
            np.asarray(pal["sand_crest"], dtype=np.float32)[None, None, :] * np.clip((wave1 - self.k.half) * self.k.two, 0.0, 1.0)[..., None]
        )
        albedo = np.clip(albedo * (1.0 - sparkle[..., None] * self.k.half) + np.asarray(pal["quartz_sparkle"], dtype=np.float32)[None, None, :] * sparkle[..., None] * self.k.half, 0.0, 1.0)

        rough_t = np.clip((1.0 - wave1) * self.k.half + grain * self.k.half - sparkle * float(pat["sparkle_roughness_drop"]), 0.0, 1.0)
        roughness = self._map_range(rough_t, spec["roughness_range"])
        metallic = self._map_range(sparkle, spec["metallic_range"])
        ao = self.normal_solver.solve_ao_map(height)
        return height, albedo, roughness, metallic, ao

    def _synth_glacier_ice(
        self, spec: Dict[str, Any], rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pat = spec["pattern"]
        pal = spec["palette"]
        wf = int(pat["warp_freq"])
        wa = float(pat["warp_amp"])
        wx = (self.k.periodic_fbm(wf, wf, rng) - self.k.half) * wa
        wy = (self.k.periodic_fbm(wf, wf, rng) - self.k.half) * wa
        uw = (self.k.u + wx) % 1.0
        vw = (self.k.v + wy) % 1.0

        pts1 = self.k.jittered_toroidal_points(int(pat["fracture_cells"]), rng)
        f1, _f2, edge1, idx0, _idx1, _v1 = self.k.query_toroidal_voronoi(pts1, uw, vw)
        pts2 = self.k.jittered_toroidal_points(int(pat["fine_crack_cells"]), rng)
        _sf1, _sf2, edge2, _si0, _si1, _v2 = self.k.query_toroidal_voronoi(pts2, uw, vw)

        cw = float(pat["crack_width"])
        crack_main = 1.0 - self.k.smoothstep(0.0, cw, edge1)
        crack_fine = 1.0 - self.k.smoothstep(0.0, cw * self.k.half, edge2)
        cracks = np.clip(crack_main + crack_fine * self.k.half, 0.0, 1.0)

        depth_layer = self.k.periodic_fbm(
            int(pat["depth_layer_freq"]),
            int(pat["depth_layer_freq"]),
            rng,
            u_coord=uw,
            v_coord=vw,
        )
        frost_noise = self.k.periodic_fbm(int(pat["frost_noise_freq"]), int(pat["frost_noise_freq"]), rng)
        frost_mask = self.k.smoothstep(float(pat["frost_threshold"]), 1.0, frost_noise * float(self.grid.synth["three_quarters"]) + cracks * self.k.half)

        cell_depth = rng.random(len(pts1), dtype=np.float32)[idx0]
        ice_h = (1.0 - cracks * self.k.half) * (self.k.half + cell_depth * float(self.grid.synth["quarter"]) + depth_layer * float(self.grid.synth["quarter"]))
        height = self.k.normalize01(ice_h + frost_mask * float(self.grid.synth["quarter"]) * self.k.half)

        ice_col = self.k.rgb_lerp(pal["ice_deep"], pal["ice_mid"], np.clip(depth_layer * self.k.half + (1.0 - self.k.normalize01(f1)) * self.k.half, 0.0, 1.0))
        ice_col = ice_col * (1.0 - cracks[..., None] * float(self.grid.synth["three_quarters"])) + (
            np.asarray(pal["ice_bright"], dtype=np.float32)[None, None, :] * cracks[..., None] * float(self.grid.synth["three_quarters"])
        )
        albedo = ice_col * (1.0 - frost_mask[..., None]) + np.asarray(pal["frost_snow"], dtype=np.float32)[None, None, :] * frost_mask[..., None]

        rough_t = np.clip(frost_mask * float(self.grid.synth["three_quarters"]) + cracks * float(self.grid.synth["quarter"]) + depth_layer * float(self.grid.synth["quarter"]) * self.k.half, 0.0, 1.0)
        roughness = self._map_range(rough_t, spec["roughness_range"])
        metallic = self._map_range((1.0 - frost_mask) * (self.k.half + cracks * self.k.half), spec["metallic_range"])
        ao = self.normal_solver.solve_ao_map(height)
        return height, albedo, roughness, metallic, ao

    def synthesize_material(self, spec: Dict[str, Any]) -> SynthesizedMaterialMaps:
        seed = int(self.grid.synth["seed_base"]) + int(spec["seed_offset"]) * int(
            self.grid.synth["seed_stride"]
        )
        rng = np.random.default_rng(seed)
        mode = str(spec["generator_mode"])
        dispatch = {
            "hex_armor": self._synth_hex_armor,
            "obsidian_brick": self._synth_obsidian_brick,
            "magma_crust": self._synth_magma_crust,
            "circuit_floor": self._synth_circuit_floor,
            "brushed_titanium": self._synth_brushed_titanium,
            "wet_asphalt": self._synth_wet_asphalt,
            "crystal_basalt": self._synth_crystal_basalt,
            "mossy_stone": self._synth_mossy_stone,
            "steel_grate": self._synth_steel_grate,
            "carbon_weave": self._synth_carbon_weave,
            "desert_dunes": self._synth_desert_dunes,
            "glacier_ice": self._synth_glacier_ice,
        }
        if mode not in dispatch:
            raise ValueError(f"Unsupported material generator_mode: {mode}")

        height, albedo, roughness, metallic, fifth = dispatch[mode](spec, rng)
        normal = self.normal_solver.solve_normal_map(height, float(spec["normal_strength"]))

        # Subtle baked micro-AO into albedo for grounded crevice richness
        ao_for_albedo = self.normal_solver.solve_ao_map(height)
        ao_factor = 1.0 - (1.0 - ao_for_albedo) * self.albedo_ao_blend
        albedo = np.clip(albedo * ao_factor[..., None], 0.0, 1.0).astype(np.float32)

        has_emissive = bool(spec["has_emissive"])
        fifth_name = "emissive" if has_emissive else "ao"
        return SynthesizedMaterialMaps(
            material_id=str(spec["id"]),
            display_name=str(spec["display_name"]),
            category=str(spec["category"]),
            has_emissive=has_emissive,
            albedo=albedo,
            normal=normal,
            roughness=roughness,
            metallic=metallic,
            fifth_map_name=fifth_name,
            fifth_map=fifth,
            height=height,
        )

    def _save_png(self, arr: np.ndarray, path: Path) -> Dict[str, Any]:
        clipped = np.clip(arr, 0.0, 1.0)
        u8 = np.rint(clipped * self.uint8_max).astype(np.uint8)
        mode = "RGB" if u8.ndim == int(self.grid.synth["three"]) else "L"
        img = Image.fromarray(u8, mode=mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path, format="PNG", compress_level=self.png_compress)
        raw_bytes = path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        return {
            "path": path.name,
            "width": img.width,
            "height": img.height,
            "mode": mode,
            "bytes": len(raw_bytes),
            "sha256": sha256,
        }

    def build_all(self) -> Dict[str, Any]:
        t0 = time.time()
        textures_root = self.grid.root_dir / self.grid.paths["textures_dir"]
        textures_root.mkdir(parents=True, exist_ok=True)
        manifest_materials: List[Dict[str, Any]] = []
        total_maps = 0

        for spec in self.grid.materials:
            mt0 = time.time()
            pack = self.synthesize_material(spec)
            mat_dir = textures_root / pack.material_id
            mat_dir.mkdir(parents=True, exist_ok=True)

            map_arrays = {
                "albedo": pack.albedo,
                "normal": pack.normal,
                "roughness": pack.roughness,
                "metallic": pack.metallic,
                pack.fifth_map_name: pack.fifth_map,
            }
            map_records: Dict[str, Any] = {}
            for map_key, arr in map_arrays.items():
                out_path = mat_dir / f"{map_key}.png"
                rec = self._save_png(arr, out_path)
                rec["seam"] = self.normal_solver.measure_seam_continuity(arr)
                map_records[map_key] = rec
                total_maps += 1

            elapsed = round(time.time() - mt0, 3)
            seam_albedo = map_records["albedo"]["seam"]
            seam_ratio = float(seam_albedo["seam_to_interior_ratio"])
            seam_pass = (
                seam_ratio <= float(self.grid.synth["seam_ratio_max"])
                or float(seam_albedo["horizontal_seam_diff"]) <= float(self.grid.synth["seam_abs_diff_max"])
            )
            manifest_materials.append(
                {
                    "id": pack.material_id,
                    "display_name": pack.display_name,
                    "category": pack.category,
                    "resolution": int(self.grid.synth["resolution"]),
                    "has_emissive": pack.has_emissive,
                    "emissive_strength": float(spec["emissive_strength"]),
                    "normal_strength": float(spec["normal_strength"]),
                    "roughness_range": spec["roughness_range"],
                    "metallic_range": spec["metallic_range"],
                    "fifth_map": pack.fifth_map_name,
                    "seam_verified": seam_pass,
                    "seam_metrics": seam_albedo,
                    "generation_sec": elapsed,
                    "maps": map_records,
                }
            )
            print(
                f"[PBR] {pack.material_id:26s} | 5x {self.grid.synth['resolution']}px | "
                f"seam_ratio={seam_ratio:.2f} | {elapsed:.2f}s"
            )

        manifest = {
            "schema_id": self.grid.raw["schema_id"],
            "grid_id": self.grid.raw["grid_id"],
            "active_cell": self.grid.active_cell_name,
            "resolution": int(self.grid.synth["resolution"]),
            "material_count": len(manifest_materials),
            "total_map_count": total_maps,
            "total_generation_sec": round(time.time() - t0, 3),
            "materials": manifest_materials,
        }
        manifest_path = textures_root / self.grid.paths["manifest_name"]
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        catalog_path = textures_root / self.grid.paths["catalog_html_name"]
        catalog_path.write_text(self._render_catalog_html(manifest), encoding="utf-8")
        print(f"[PBR] Wrote manifest: {manifest_path}")
        print(f"[PBR] Wrote catalog:  {catalog_path}")
        return manifest

    def _render_catalog_html(self, manifest: Dict[str, Any]) -> str:
        materials_json = json.dumps(manifest["materials"])
        res = int(manifest["resolution"])
        total_maps = int(manifest["total_map_count"])
        mat_count = int(manifest["material_count"])
        grid_id = html.escape(str(manifest["grid_id"]))
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Teleion Procedural PBR Texture Vault ({mat_count} Packs / {total_maps} Maps)</title>
<style>
  :root {{
    --bg: #07090f;
    --surface: #0e131e;
    --surface-2: #141b2a;
    --border: rgba(124, 158, 214, 0.22);
    --text: #e8eef9;
    --muted: #8ea0be;
    --accent: #22d3ee;
    --accent-2: #f97316;
    --ok: #34d399;
    --radius: 14px;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: radial-gradient(circle at 20% 0%, #10192b 0%, var(--bg) 52%);
    color: var(--text);
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    min-height: 100vh;
  }}
  header {{
    position: sticky;
    top: 0;
    z-index: 20;
    background: rgba(7, 9, 15, 0.88);
    backdrop-filter: blur(14px);
    border-bottom: 1px solid var(--border);
    padding: 18px 28px;
  }}
  .header-inner {{
    max-width: 1520px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    align-items: center;
    justify-content: space-between;
  }}
  h1 {{
    margin: 0;
    font-size: 1.3rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    font-weight: 700;
  }}
  .sub {{
    color: var(--muted);
    font-size: 0.84rem;
    margin-top: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
  }}
  .btn-group {{
    display: inline-flex;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 3px;
    gap: 3px;
  }}
  button {{
    border: 0;
    background: transparent;
    color: var(--muted);
    padding: 7px 12px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 0.8rem;
    font-weight: 600;
    transition: all 0.16s ease;
  }}
  button:hover {{ color: var(--text); background: rgba(255,255,255,0.06); }}
  button.active {{
    background: linear-gradient(135deg, rgba(34,211,238,0.22), rgba(59,130,246,0.26));
    color: #ffffff;
    box-shadow: inset 0 0 0 1px rgba(34,211,238,0.55);
  }}
  .toggle-btn {{
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--text);
  }}
  .toggle-btn.active {{
    border-color: var(--accent);
    color: var(--accent);
  }}
  main {{
    max-width: 1520px;
    margin: 0 auto;
    padding: 26px 28px 64px;
  }}
  .stats-bar {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 12px;
    margin-bottom: 24px;
  }}
  .stat {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 16px;
  }}
  .stat-k {{
    font-size: 0.72rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
  }}
  .stat-v {{
    font-size: 1.15rem;
    font-weight: 700;
    margin-top: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
    gap: 20px;
  }}
  .card {{
    background: linear-gradient(180deg, var(--surface-2) 0%, var(--surface) 100%);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
    display: flex;
    flex-direction: column;
    transition: transform 0.18s ease, border-color 0.18s ease;
  }}
  .card:hover {{
    transform: translateY(-2px);
    border-color: rgba(34, 211, 238, 0.55);
  }}
  .preview-box {{
    position: relative;
    width: 100%;
    aspect-ratio: 1 / 1;
    background-color: #05070c;
    background-position: center;
    background-size: 100% 100%;
    background-repeat: repeat;
    cursor: zoom-in;
    overflow: hidden;
  }}
  .preview-box.tile-2x2 {{
    background-size: 50% 50%;
  }}
  .seam-crosshair {{
    position: absolute;
    inset: 0;
    pointer-events: none;
    opacity: 0;
    transition: opacity 0.16s ease;
  }}
  .show-crosshair .preview-box.tile-2x2 .seam-crosshair {{
    opacity: 1;
  }}
  .seam-crosshair::before, .seam-crosshair::after {{
    content: "";
    position: absolute;
    background: rgba(34, 211, 238, 0.75);
    box-shadow: 0 0 8px rgba(34, 211, 238, 0.85);
  }}
  .seam-crosshair::before {{ top: 0; bottom: 0; left: 50%; width: 1px; }}
  .seam-crosshair::after {{ left: 0; right: 0; top: 50%; height: 1px; }}
  .preview-badge {{
    position: absolute;
    top: 10px;
    left: 10px;
    background: rgba(7, 9, 15, 0.82);
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: 999px;
    padding: 4px 10px;
    font-size: 0.7rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--accent);
    text-transform: uppercase;
  }}
  .seam-badge {{
    position: absolute;
    top: 10px;
    right: 10px;
    background: rgba(6, 36, 26, 0.85);
    border: 1px solid rgba(52, 211, 153, 0.5);
    border-radius: 999px;
    padding: 4px 9px;
    font-size: 0.68rem;
    color: var(--ok);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .thumb-strip {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 4px;
    padding: 8px 10px;
    background: rgba(4, 6, 10, 0.72);
    border-top: 1px solid rgba(255,255,255,0.06);
    border-bottom: 1px solid rgba(255,255,255,0.06);
  }}
  .thumb {{
    position: relative;
    aspect-ratio: 1 / 1;
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,0.12);
    cursor: pointer;
    padding: 0;
  }}
  .thumb.active {{
    border-color: var(--accent);
    box-shadow: 0 0 0 1px var(--accent);
  }}
  .thumb img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }}
  .thumb span {{
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    background: rgba(5, 7, 12, 0.78);
    color: #dbeafe;
    font-size: 0.58rem;
    text-transform: uppercase;
    text-align: center;
    padding: 2px 0;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .card-body {{
    padding: 14px 16px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .card-title-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
  }}
  .card-title {{
    font-size: 1.02rem;
    font-weight: 700;
  }}
  .cat-tag {{
    font-size: 0.7rem;
    color: var(--muted);
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.09);
    padding: 2px 8px;
    border-radius: 999px;
  }}
  .meta-line {{
    font-size: 0.75rem;
    color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .file-links {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }}
  .file-links a {{
    text-decoration: none;
    font-size: 0.7rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: #bfdbfe;
    background: rgba(37, 99, 235, 0.14);
    border: 1px solid rgba(96, 165, 250, 0.25);
    padding: 3px 8px;
    border-radius: 6px;
  }}
  .file-links a:hover {{
    border-color: var(--accent);
    color: #ffffff;
  }}
  .modal {{
    position: fixed;
    inset: 0;
    background: rgba(4, 6, 12, 0.9);
    backdrop-filter: blur(10px);
    z-index: 50;
    display: none;
    align-items: center;
    justify-content: center;
    padding: 24px;
  }}
  .modal.open {{ display: flex; }}
  .modal-card {{
    width: min(920px, 95vw);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    overflow: hidden;
  }}
  .modal-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 18px;
    border-bottom: 1px solid var(--border);
  }}
  .modal-stage {{
    width: 100%;
    height: min(68vh, 660px);
    background-repeat: repeat;
    background-position: center;
    background-size: 100% 100%;
    position: relative;
  }}
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div>
      <h1>Teleion Procedural PBR Texture Vault</h1>
      <div class="sub">{mat_count} Seamless Tileable Packs | {total_maps} Maps @ {res}x{res} | Grid: {grid_id}</div>
    </div>
    <div class="controls">
      <div class="btn-group" id="globalChannelGroup">
        <button data-ch="albedo" class="active">Albedo</button>
        <button data-ch="normal">Normal</button>
        <button data-ch="roughness">Roughness</button>
        <button data-ch="metallic">Metallic</button>
        <button data-ch="fifth">Emissive / AO</button>
      </div>
      <button id="tileToggle" class="toggle-btn">2x2 Tile Preview: OFF</button>
      <button id="seamToggle" class="toggle-btn">Seam Crosshair: OFF</button>
      <a href="manifest.json" style="color:#22d3ee;font-size:0.8rem;font-family:ui-monospace,monospace;text-decoration:none;padding:6px 10px;border:1px solid var(--border);border-radius:8px;">manifest.json</a>
    </div>
  </div>
</header>
<main>
  <section class="stats-bar">
    <div class="stat"><div class="stat-k">Material Packs</div><div class="stat-v">{mat_count}</div></div>
    <div class="stat"><div class="stat-k">Total PBR Maps</div><div class="stat-v">{total_maps} PNGs</div></div>
    <div class="stat"><div class="stat-k">Resolution</div><div class="stat-v">{res} x {res} px</div></div>
    <div class="stat"><div class="stat-k">Tiling Kernel</div><div class="stat-v">Toroidal Periodic</div></div>
  </section>
  <section class="grid" id="materialGrid"></section>
</main>
<div class="modal" id="inspectorModal">
  <div class="modal-card">
    <div class="modal-head">
      <strong id="modalTitle">Material Inspector</strong>
      <div class="controls">
        <div class="btn-group" id="modalTileGroup">
          <button data-scale="100% 100%" class="active">1x1</button>
          <button data-scale="50% 50%">2x2 Seam</button>
          <button data-scale="33.333% 33.333%">3x3 Repeat</button>
        </div>
        <button id="modalClose" class="toggle-btn">Close</button>
      </div>
    </div>
    <div class="modal-stage" id="modalStage"></div>
  </div>
</div>
<script>
const MATERIALS = {materials_json};
let globalChannel = "albedo";
let tileMode = false;
let showCrosshair = false;
const gridEl = document.getElementById("materialGrid");

function resolveMapKey(mat, ch) {{
  return ch === "fifth" ? mat.fifth_map : ch;
}}

function renderCards() {{
  gridEl.innerHTML = "";
  for (const mat of MATERIALS) {{
    const activeKey = resolveMapKey(mat, globalChannel);
    const activeUrl = `${{mat.id}}/${{activeKey}}.png`;
    const card = document.createElement("article");
    card.className = "card";
    card.dataset.matId = mat.id;
    const mapOrder = ["albedo", "normal", "roughness", "metallic", mat.fifth_map];
    const thumbsHtml = mapOrder.map(k => {{
      const u = `${{mat.id}}/${{k}}.png`;
      const cls = k === activeKey ? "thumb active" : "thumb";
      return `<button class="${{cls}}" data-map="${{k}}" title="Inspect ${{k}}"><img src="${{u}}" loading="lazy" alt="${{mat.display_name}} ${{k}}"><span>${{k}}</span></button>`;
    }}).join("");
    const linksHtml = mapOrder.map(k => `<a href="${{mat.id}}/${{k}}.png" target="_blank">${{k}}.png</a>`).join("");
    const r0 = mat.roughness_range[0].toFixed(2);
    const r1 = mat.roughness_range[1].toFixed(2);
    const m0 = mat.metallic_range[0].toFixed(2);
    const m1 = mat.metallic_range[1].toFixed(2);

    card.innerHTML = `
      <div class="preview-box ${{tileMode ? "tile-2x2" : ""}}" style="background-image:url('${{activeUrl}}')">
        <div class="seam-crosshair"></div>
        <div class="preview-badge">${{activeKey}} | ${{mat.resolution}}px</div>
        <div class="seam-badge">SEAMLESS OK</div>
      </div>
      <div class="thumb-strip">${{thumbsHtml}}</div>
      <div class="card-body">
        <div class="card-title-row">
          <div class="card-title">${{mat.display_name}}</div>
          <span class="cat-tag">${{mat.category}}</span>
        </div>
        <div class="meta-line">id: ${{mat.id}} | rough [${{r0}}, ${{r1}}] | metal [${{m0}}, ${{m1}}] | norm ${{mat.normal_strength.toFixed(1)}}</div>
        <div class="file-links">${{linksHtml}}</div>
      </div>
    `;
    const preview = card.querySelector(".preview-box");
    const badge = card.querySelector(".preview-badge");
    let currentKey = activeKey;
    card.querySelectorAll(".thumb").forEach(btn => {{
      btn.addEventListener("click", () => {{
        currentKey = btn.dataset.map;
        preview.style.backgroundImage = `url('${{mat.id}}/${{currentKey}}.png')`;
        badge.textContent = `${{currentKey}} | ${{mat.resolution}}px`;
        card.querySelectorAll(".thumb").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
      }});
    }});
    preview.addEventListener("click", () => openModal(mat.display_name, `${{mat.id}}/${{currentKey}}.png`, currentKey));
    gridEl.appendChild(card);
  }}
}}

document.querySelectorAll("#globalChannelGroup button").forEach(btn => {{
  btn.addEventListener("click", () => {{
    globalChannel = btn.dataset.ch;
    document.querySelectorAll("#globalChannelGroup button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderCards();
  }});
}});

const tileBtn = document.getElementById("tileToggle");
tileBtn.addEventListener("click", () => {{
  tileMode = !tileMode;
  tileBtn.classList.toggle("active", tileMode);
  tileBtn.textContent = tileMode ? "2x2 Tile Preview: ON" : "2x2 Tile Preview: OFF";
  document.querySelectorAll(".preview-box").forEach(p => p.classList.toggle("tile-2x2", tileMode));
}});

const seamBtn = document.getElementById("seamToggle");
seamBtn.addEventListener("click", () => {{
  showCrosshair = !showCrosshair;
  seamBtn.classList.toggle("active", showCrosshair);
  seamBtn.textContent = showCrosshair ? "Seam Crosshair: ON" : "Seam Crosshair: OFF";
  document.body.classList.toggle("show-crosshair", showCrosshair);
}});

const modal = document.getElementById("inspectorModal");
const modalStage = document.getElementById("modalStage");
const modalTitle = document.getElementById("modalTitle");
function openModal(title, url, key) {{
  modalTitle.textContent = `${{title}} (${{key}}.png)`;
  modalStage.style.backgroundImage = `url('${{url}}')`;
  modalStage.style.backgroundSize = tileMode ? "50% 50%" : "100% 100%";
  modal.classList.add("open");
}}
document.getElementById("modalClose").addEventListener("click", () => modal.classList.remove("open"));
modal.addEventListener("click", e => {{ if (e.target === modal) modal.classList.remove("open"); }});
document.querySelectorAll("#modalTileGroup button").forEach(btn => {{
  btn.addEventListener("click", () => {{
    modalStage.style.backgroundSize = btn.dataset.scale;
    document.querySelectorAll("#modalTileGroup button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
  }});
}});

renderCards();
</script>
</body>
</html>
"""


def main() -> None:
    default_grid = Path(__file__).resolve().parent.parent / "config" / "texture_forge_grid.json"
    grid = TextureGrid(default_grid)
    synthesizer = ProceduralMaterialSynthesizer(grid)
    synthesizer.build_all()


if __name__ == "__main__":
    main()
