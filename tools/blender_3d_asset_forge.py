#!/usr/bin/env python3
"""Headless Blender 4.3.2 procedural 3D hero asset compiler and RTX 3060 turntable pipeline.

Run via:
  blender --background --python tools/blender_3d_asset_forge.py

All geometry dimensions, material assignments, lighting energies, render samples,
turntable camera parameters, audio synthesis parameters, and FFmpeg settings are
loaded from config/texture_forge_grid.json.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector


class ForgeGridLoader:
    """Loads and validates config/texture_forge_grid.json for the 3D pipeline."""

    def __init__(self, grid_path: Path) -> None:
        self.grid_path = grid_path.resolve()
        self.root_dir = self.grid_path.parent.parent
        self.raw: Dict[str, Any] = json.loads(self.grid_path.read_text(encoding="utf-8"))
        self.bounds: Dict[str, Dict[str, Any]] = self.raw["parameter_bounds"]
        self.active_cell: str = self.raw["active_cell"]
        self.cell: Dict[str, Any] = self.raw["cells"][self.active_cell]
        self.paths: Dict[str, str] = self.cell["paths"]
        self.materials_cfg: List[Dict[str, Any]] = self.cell["materials"]
        self.assets_cfg: Dict[str, Any] = self.cell["blender_assets"]
        self.prim: Dict[str, Any] = self.assets_cfg["mesh_primitives"]
        self.ratios: Dict[str, Any] = self.prim["part_ratios"]
        self.scene_cfg: Dict[str, Any] = self.cell["showcase_scene"]
        self.render_cfg: Dict[str, Any] = self.cell["render_pipeline"]
        self.audio_cfg: Dict[str, Any] = self.cell["audio_synthesis"]
        self.ffmpeg_cfg: Dict[str, Any] = self.cell["ffmpeg_encode"]
        self._clamp_render_params()

    def clamp(self, key: str, value: float) -> float:
        spec = self.bounds[key]
        return float(min(max(value, float(spec["low"])), float(spec["high"])))

    def _clamp_render_params(self) -> None:
        self.render_cfg["turntable_samples"] = int(
            self.clamp("turntable_samples", float(self.render_cfg["turntable_samples"]))
        )
        self.render_cfg["still_samples"] = int(
            self.clamp("still_samples", float(self.render_cfg["still_samples"]))
        )
        self.render_cfg["turntable_frames"] = int(
            self.clamp("turntable_frames", float(self.render_cfg["turntable_frames"]))
        )
        self.render_cfg["video_fps"] = int(
            self.clamp("video_fps", float(self.render_cfg["video_fps"]))
        )
        self.render_cfg["video_width"] = int(
            self.clamp("video_width", float(self.render_cfg["video_width"]))
        )
        self.render_cfg["video_height"] = int(
            self.clamp("video_height", float(self.render_cfg["video_height"]))
        )
        self.render_cfg["camera_orbit_radius"] = self.clamp(
            "camera_distance", float(self.render_cfg["camera_orbit_radius"])
        )
        self.render_cfg["camera_fov_deg"] = self.clamp(
            "camera_fov_deg", float(self.render_cfg["camera_fov_deg"])
        )
        self.ffmpeg_cfg["crf"] = int(self.clamp("ffmpeg_crf", float(self.ffmpeg_cfg["crf"])))
        self.ffmpeg_cfg["vertical_width"] = int(
            self.clamp("vertical_width", float(self.ffmpeg_cfg["vertical_width"]))
        )
        self.ffmpeg_cfg["vertical_height"] = int(
            self.clamp("vertical_height", float(self.ffmpeg_cfg["vertical_height"]))
        )
        self.audio_cfg["sample_rate_hz"] = int(
            self.clamp("audio_sample_rate_hz", float(self.audio_cfg["sample_rate_hz"]))
        )

    def material_spec(self, mat_id: str) -> Dict[str, Any]:
        for spec in self.materials_cfg:
            if spec["id"] == mat_id:
                return spec
        raise KeyError(f"Unknown material id in grid: {mat_id}")


class PbrMaterialLibrary:
    """Builds Blender 4.3 Principled BSDF materials from the generated 1024px PBR packs."""

    def __init__(self, grid: ForgeGridLoader) -> None:
        self.grid = grid
        self.textures_root = grid.root_dir / grid.paths["textures_dir"]
        self.cache: Dict[str, bpy.types.Material] = {}
        self.image_cache: Dict[str, bpy.types.Image] = {}

    def _load_image(self, path: Path, colorspace: str) -> bpy.types.Image:
        key = f"{path.resolve()}::{colorspace}"
        if key in self.image_cache and self.image_cache[key].name in bpy.data.images:
            return self.image_cache[key]
        img = bpy.data.images.load(str(path), check_existing=True)
        img.colorspace_settings.name = colorspace
        try:
            img.pack()
        except RuntimeError:
            pass
        self.image_cache[key] = img
        return img

    def get_material(
        self,
        mat_id: str,
        uv_scale: float = 1.0,
        emissive_multiplier: float = 1.0,
        variant_suffix: str = "",
    ) -> bpy.types.Material:
        cache_key = f"{mat_id}_uv{uv_scale:.3f}_em{emissive_multiplier:.2f}_{variant_suffix}"
        if cache_key in self.cache and self.cache[cache_key].name in bpy.data.materials:
            return self.cache[cache_key]

        spec = self.grid.material_spec(mat_id)
        mat_dir = self.textures_root / mat_id
        mat = bpy.data.materials.new(name=f"PBR_{cache_key}")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()

        out_node = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (uv_scale, uv_scale, 1.0)
        nt.links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

        def add_tex(filename: str, colorspace: str) -> Optional[bpy.types.Node]:
            fpath = mat_dir / filename
            if not fpath.exists():
                return None
            node = nt.nodes.new("ShaderNodeTexImage")
            node.image = self._load_image(fpath, colorspace)
            node.extension = "REPEAT"
            nt.links.new(mapping.outputs["Vector"], node.inputs["Vector"])
            return node

        albedo_node = add_tex("albedo.png", "sRGB")
        ao_node = add_tex("ao.png", "Non-Color")
        if albedo_node is not None and ao_node is not None:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = float(self.grid.prim["ao_mix_factor"])
            color_inputs = [inp for inp in mix.inputs if inp.type == "RGBA"]
            color_outputs = [out for out in mix.outputs if out.type == "RGBA"]
            nt.links.new(albedo_node.outputs["Color"], color_inputs[0])
            nt.links.new(ao_node.outputs["Color"], color_inputs[1])
            nt.links.new(color_outputs[0], bsdf.inputs["Base Color"])
        elif albedo_node is not None:
            nt.links.new(albedo_node.outputs["Color"], bsdf.inputs["Base Color"])

        rough_node = add_tex("roughness.png", "Non-Color")
        if rough_node is not None:
            nt.links.new(rough_node.outputs["Color"], bsdf.inputs["Roughness"])

        metal_node = add_tex("metallic.png", "Non-Color")
        if metal_node is not None:
            nt.links.new(metal_node.outputs["Color"], bsdf.inputs["Metallic"])

        normal_node = add_tex("normal.png", "Non-Color")
        if normal_node is not None:
            norm_map = nt.nodes.new("ShaderNodeNormalMap")
            norm_map.inputs["Strength"].default_value = float(self.grid.prim["normal_map_strength"])
            nt.links.new(normal_node.outputs["Color"], norm_map.inputs["Color"])
            nt.links.new(norm_map.outputs["Normal"], bsdf.inputs["Normal"])

        emissive_node = add_tex("emissive.png", "sRGB")
        em_strength = float(spec["emissive_strength"]) * float(emissive_multiplier)
        if emissive_node is not None and em_strength > 0.0:
            nt.links.new(emissive_node.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = em_strength
        else:
            bsdf.inputs["Emission Strength"].default_value = 0.0

        self.cache[cache_key] = mat
        return mat


class AssetGeometryCompiler:
    """Procedurally compiles multi-material beveled game-ready 3D hero meshes and GLBs."""

    def __init__(self, grid: ForgeGridLoader, mat_lib: PbrMaterialLibrary) -> None:
        self.grid = grid
        self.mat_lib = mat_lib
        self.prim = grid.prim
        self.ratios = grid.ratios
        self.bevel_segs = int(grid.assets_cfg["bevel_segments"])
        self.uv_scale = float(self.prim["uv_world_scale"])
        self.half = float(self.prim["half"])
        self.two = float(self.prim["two"])

    def _apply_cubic_uv(self, bm: bmesh.types.BMesh, uv_scale: float) -> None:
        uv_layer = bm.loops.layers.uv.verify()
        for face in bm.faces:
            n = face.normal
            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
            for loop in face.loops:
                co = loop.vert.co
                if az >= ax and az >= ay:
                    u, v = co.x * uv_scale, co.y * uv_scale
                elif ax >= ay and ax >= az:
                    u, v = co.y * uv_scale, co.z * uv_scale
                else:
                    u, v = co.x * uv_scale, co.z * uv_scale
                loop[uv_layer].uv = (u, v)

    def _apply_spherical_uv(self, bm: bmesh.types.BMesh, uv_scale: float) -> None:
        uv_layer = bm.loops.layers.uv.verify()
        two_pi = float(self.grid.cell["texture_synthesis"]["two_pi"])
        eps = float(self.prim["epsilon"])
        for face in bm.faces:
            for loop in face.loops:
                co = loop.vert.co
                r = max(co.length, eps)
                u = (math.atan2(co.y, co.x) / two_pi + self.half) * uv_scale
                v = (math.acos(max(-1.0, min(1.0, co.z / r))) / math.pi) * uv_scale
                loop[uv_layer].uv = (u, v)

    def _apply_toroidal_uv(
        self, bm: bmesh.types.BMesh, major_r: float, uv_scale: float
    ) -> None:
        uv_layer = bm.loops.layers.uv.verify()
        two_pi = float(self.grid.cell["texture_synthesis"]["two_pi"])
        for face in bm.faces:
            for loop in face.loops:
                co = loop.vert.co
                phi = math.atan2(co.y, co.x)
                radial = math.hypot(co.x, co.y) - major_r
                theta = math.atan2(co.z, radial)
                u = (phi / two_pi + self.half) * uv_scale * float(self.prim["four"])
                v = (theta / two_pi + self.half) * uv_scale
                loop[uv_layer].uv = (u, v)

    def _finalize_part_bm(
        self,
        bm: bmesh.types.BMesh,
        mat_idx: int,
        bevel_w: float,
        uv_mode: str = "cubic",
        uv_scale: Optional[float] = None,
        torus_major_r: float = 1.0,
    ) -> bmesh.types.BMesh:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        if bevel_w > 0.0 and len(bm.edges) > 0:
            bmesh.ops.bevel(
                bm,
                geom=list(bm.edges),
                offset=bevel_w,
                segments=self.bevel_segs,
                affect="EDGES",
                clamp_overlap=True,
            )
        scale_val = self.uv_scale if uv_scale is None else uv_scale
        if uv_mode == "spherical":
            self._apply_spherical_uv(bm, scale_val)
        elif uv_mode == "toroidal":
            self._apply_toroidal_uv(bm, torus_major_r, scale_val)
        else:
            self._apply_cubic_uv(bm, scale_val)
        for face in bm.faces:
            face.material_index = mat_idx
            face.smooth = True
        return bm

    def _merge_parts_into_object(
        self,
        name: str,
        parts: List[bmesh.types.BMesh],
        materials: List[bpy.types.Material],
        collection: bpy.types.Collection,
    ) -> bpy.types.Object:
        combined = bmesh.new()
        uv_dst = combined.loops.layers.uv.verify()
        for part in parts:
            uv_src = part.loops.layers.uv.verify()
            vert_map: Dict[int, bmesh.types.BMVert] = {}
            part.verts.ensure_lookup_table()
            for v in part.verts:
                vert_map[v.index] = combined.verts.new(v.co)
            for f in part.faces:
                new_verts = [vert_map[v.index] for v in f.verts]
                try:
                    nf = combined.faces.new(new_verts)
                except ValueError:
                    continue
                nf.material_index = f.material_index
                nf.smooth = f.smooth
                for src_l, dst_l in zip(f.loops, nf.loops):
                    dst_l[uv_dst].uv = src_l[uv_src].uv.copy()
            part.free()

        mesh = bpy.data.meshes.new(name=f"{name}_Mesh")
        combined.to_mesh(mesh)
        combined.free()
        mesh.update()

        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        for mat in materials:
            obj.data.materials.append(mat)
        return obj

    def _make_box_part(
        self,
        size: Tuple[float, float, float],
        loc: Tuple[float, float, float],
        rot_deg: Tuple[float, float, float],
        mat_idx: int,
        bevel_w: float,
        taper_y_end: Optional[Tuple[float, float]] = None,
    ) -> bmesh.types.BMesh:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        sx, sy, sz = size
        for v in bm.verts:
            v.co.x *= sx
            v.co.y *= sy
            v.co.z *= sz
            if taper_y_end is not None and v.co.y > 0.0:
                v.co.x *= taper_y_end[0]
                v.co.z *= taper_y_end[1]
        self._finalize_part_bm(bm, mat_idx, bevel_w)
        rot_rad = Euler([math.radians(a) for a in rot_deg], "XYZ").to_matrix().to_4x4()
        xform = Matrix.Translation(Vector(loc)) @ rot_rad
        bmesh.ops.transform(bm, matrix=xform, verts=bm.verts)
        return bm

    def _make_prism_wing(
        self,
        root_y_front: float,
        root_y_back: float,
        tip_x: float,
        tip_y_front: float,
        tip_y_back: float,
        thickness: float,
        z_offset: float,
        mat_idx: int,
        bevel_w: float,
        side_sign: float,
    ) -> bmesh.types.BMesh:
        bm = bmesh.new()
        hz = thickness * self.half
        tip_hz = hz * self.half
        rx = float(self.ratios["intake_width_factor"]) * side_sign
        tx = tip_x * side_sign
        top_pts = [
            Vector((rx, root_y_front, z_offset + hz)),
            Vector((tx, tip_y_front, z_offset + tip_hz)),
            Vector((tx, tip_y_back, z_offset + tip_hz)),
            Vector((rx, root_y_back, z_offset + hz)),
        ]
        bot_pts = [
            Vector((rx, root_y_front, z_offset - hz)),
            Vector((tx, tip_y_front, z_offset - tip_hz)),
            Vector((tx, tip_y_back, z_offset - tip_hz)),
            Vector((rx, root_y_back, z_offset - hz)),
        ]
        tv = [bm.verts.new(p) for p in top_pts]
        bv = [bm.verts.new(p) for p in bot_pts]
        if side_sign < 0.0:
            tv.reverse()
            bv.reverse()
        bm.faces.new(tv)
        bm.faces.new(list(reversed(bv)))
        count = len(tv)
        for i in range(count):
            j = (i + 1) % count
            bm.faces.new([tv[i], bv[i], bv[j], tv[j]])
        self._finalize_part_bm(bm, mat_idx, bevel_w)
        return bm

    def _make_cylinder_part(
        self,
        radius_bot: float,
        radius_top: float,
        depth: float,
        segments: int,
        loc: Tuple[float, float, float],
        rot_deg: Tuple[float, float, float],
        mat_idx: int,
        bevel_w: float,
    ) -> bmesh.types.BMesh:
        bm = bmesh.new()
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=segments,
            radius1=radius_bot,
            radius2=radius_top,
            depth=depth,
        )
        self._finalize_part_bm(bm, mat_idx, bevel_w)
        rot_rad = Euler([math.radians(a) for a in rot_deg], "XYZ").to_matrix().to_4x4()
        xform = Matrix.Translation(Vector(loc)) @ rot_rad
        bmesh.ops.transform(bm, matrix=xform, verts=bm.verts)
        return bm

    def _make_torus_part(
        self,
        major_r: float,
        minor_r: float,
        major_seg: int,
        minor_seg: int,
        loc: Tuple[float, float, float],
        rot_deg: Tuple[float, float, float],
        mat_idx: int,
    ) -> bmesh.types.BMesh:
        bm = bmesh.new()
        two_pi = float(self.grid.cell["texture_synthesis"]["two_pi"])
        rings: List[List[bmesh.types.BMVert]] = []
        for i in range(major_seg):
            phi = two_pi * float(i) / float(major_seg)
            c_phi, s_phi = math.cos(phi), math.sin(phi)
            ring: List[bmesh.types.BMVert] = []
            for j in range(minor_seg):
                theta = two_pi * float(j) / float(minor_seg)
                r = major_r + minor_r * math.cos(theta)
                x = r * c_phi
                y = r * s_phi
                z = minor_r * math.sin(theta)
                ring.append(bm.verts.new(Vector((x, y, z))))
            rings.append(ring)
        for i in range(major_seg):
            inext = (i + 1) % major_seg
            for j in range(minor_seg):
                jnext = (j + 1) % minor_seg
                bm.faces.new([rings[i][j], rings[inext][j], rings[inext][jnext], rings[i][jnext]])
        self._finalize_part_bm(
            bm, mat_idx, 0.0, uv_mode="toroidal", uv_scale=self.uv_scale, torus_major_r=major_r
        )
        rot_rad = Euler([math.radians(a) for a in rot_deg], "XYZ").to_matrix().to_4x4()
        xform = Matrix.Translation(Vector(loc)) @ rot_rad
        bmesh.ops.transform(bm, matrix=xform, verts=bm.verts)
        return bm

    def _make_bipyramid_crystal(
        self,
        sides: int,
        radius: float,
        height: float,
        loc: Tuple[float, float, float],
        rot_deg: Tuple[float, float, float],
        mat_idx: int,
        bevel_w: float,
    ) -> bmesh.types.BMesh:
        bm = bmesh.new()
        two_pi = float(self.grid.cell["texture_synthesis"]["two_pi"])
        hz = height * self.half
        belt_z = height * float(self.prim["quarter"]) * self.half
        top_v = bm.verts.new(Vector((0.0, 0.0, hz)))
        bot_v = bm.verts.new(Vector((0.0, 0.0, -hz)))
        upper_ring: List[bmesh.types.BMVert] = []
        lower_ring: List[bmesh.types.BMVert] = []
        half_step = two_pi / (float(sides) * self.two)
        belt_shrink = float(self.ratios["backpack_height_factor"]) + (1.0 - float(self.ratios["backpack_height_factor"])) * self.half
        for i in range(sides):
            ang = two_pi * float(i) / float(sides)
            ang2 = ang + half_step
            upper_ring.append(bm.verts.new(Vector((radius * math.cos(ang), radius * math.sin(ang), belt_z))))
            lower_ring.append(
                bm.verts.new(
                    Vector(
                        (
                            radius * belt_shrink * math.cos(ang2),
                            radius * belt_shrink * math.sin(ang2),
                            -belt_z,
                        )
                    )
                )
            )
        for i in range(sides):
            j = (i + 1) % sides
            bm.faces.new([top_v, upper_ring[i], upper_ring[j]])
            bm.faces.new([upper_ring[i], lower_ring[i], lower_ring[j], upper_ring[j]])
            bm.faces.new([bot_v, lower_ring[j], lower_ring[i]])
        self._finalize_part_bm(bm, mat_idx, bevel_w)
        rot_rad = Euler([math.radians(a) for a in rot_deg], "XYZ").to_matrix().to_4x4()
        xform = Matrix.Translation(Vector(loc)) @ rot_rad
        bmesh.ops.transform(bm, matrix=xform, verts=bm.verts)
        return bm

    def compile_interceptor_craft(
        self, spec: Dict[str, Any], collection: bpy.types.Collection
    ) -> bpy.types.Object:
        g = spec["geometry"]
        m_cfg = spec["materials"]
        em_boost = float(self.prim["emissive_boost_hero"])
        mats = [
            self.mat_lib.get_material(m_cfg["primary"], uv_scale=1.0, variant_suffix="hero"),
            self.mat_lib.get_material(m_cfg["armor"], uv_scale=1.0, emissive_multiplier=em_boost, variant_suffix="hero"),
            self.mat_lib.get_material(m_cfg["canopy"], uv_scale=self.two, emissive_multiplier=em_boost, variant_suffix="hero"),
            self.mat_lib.get_material(m_cfg["emissive"], uv_scale=self.two, emissive_multiplier=float(self.prim["emissive_boost_ring"]), variant_suffix="thruster"),
        ]
        bw = float(g["bevel_width"])
        fl = float(g["fuselage_length"])
        fw = float(g["fuselage_width"])
        fh = float(g["fuselage_height"])
        nose_len = fl * float(self.ratios["nose_len_factor"])
        body_len = fl * (1.0 - float(self.ratios["nose_len_factor"]) - float(self.ratios["tail_len_factor"]))
        tail_len = fl * float(self.ratios["tail_len_factor"])
        nt = float(g["nose_taper"])
        q90 = float(self.prim["quarter_circle_deg"])
        seg24 = int(self.prim["twenty_four"])
        parts: List[bmesh.types.BMesh] = []

        # Core fuselage + tapered nose + rear cowling
        parts.append(self._make_box_part((fw, body_len, fh), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0, bw))
        parts.append(
            self._make_box_part(
                (fw, nose_len, fh),
                (0.0, body_len * self.half + nose_len * self.half, -fh * float(self.prim["quarter"]) * self.half),
                (0.0, 0.0, 0.0),
                0,
                bw,
                taper_y_end=(nt, nt * self.two),
            )
        )
        parts.append(
            self._make_box_part(
                (fw * float(self.ratios["thruster_core_scale"]), tail_len, fh * float(self.ratios["thruster_core_scale"])),
                (0.0, -(body_len * self.half + tail_len * self.half), 0.0),
                (0.0, 0.0, 0.0),
                1,
                bw,
            )
        )
        # Sculpted faceted cockpit canopy
        parts.append(
            self._make_box_part(
                (float(g["canopy_width"]), float(g["canopy_length"]), float(g["canopy_height"])),
                (0.0, float(g["canopy_y"]), float(g["canopy_z"])),
                (0.0, 0.0, 0.0),
                2,
                bw * self.two,
                taper_y_end=(self.half, self.half),
            )
        )
        # Left & right swept delta wings, side intakes, canards, V-tails, engine nacelles, thrusters, wing pylons
        half_span = float(g["wing_span"]) * self.half
        w_chord = float(g["wing_chord"])
        tip_chord = w_chord * float(self.ratios["wing_tip_chord_factor"])
        sweep = float(g["wing_sweep_y"])
        w_thick = float(g["wing_thickness"])
        c_span = float(g["canard_span"]) * self.half
        c_chord = w_chord * float(self.ratios["canard_chord_factor"])
        c_y = float(g["canard_y"])
        fin_h = float(g["tail_fin_height"])
        fin_tilt = float(g["tail_fin_tilt_deg"])
        eng_x = float(g["engine_offset_x"])
        eng_y = float(g["engine_y"])
        eng_r = float(g["engine_radius"])
        eng_l = float(g["engine_length"])
        pylon_x = float(g["pylon_offset_x"])
        pylon_l = float(g["pylon_length"])
        pylon_r = float(g["pylon_radius"])
        core_r = eng_r * float(self.ratios["thruster_core_scale"])

        for side in (-1.0, 1.0):
            # Main swept wing
            parts.append(
                self._make_prism_wing(
                    root_y_front=w_chord * self.half,
                    root_y_back=-w_chord * self.half,
                    tip_x=half_span,
                    tip_y_front=sweep + tip_chord * self.half,
                    tip_y_back=sweep - tip_chord * self.half,
                    thickness=w_thick,
                    z_offset=-fh * float(self.prim["quarter"]),
                    mat_idx=1,
                    bevel_w=bw * self.half,
                    side_sign=side,
                )
            )
            # Forward canard
            parts.append(
                self._make_prism_wing(
                    root_y_front=c_y + c_chord * self.half,
                    root_y_back=c_y - c_chord * self.half,
                    tip_x=c_span,
                    tip_y_front=c_y - c_chord * float(self.prim["quarter"]),
                    tip_y_back=c_y - c_chord * self.half,
                    thickness=w_thick * float(self.ratios["thruster_core_scale"]),
                    z_offset=-fh * float(self.prim["quarter"]) * self.half,
                    mat_idx=0,
                    bevel_w=bw * self.half,
                    side_sign=side,
                )
            )
            # Side armored intake nacelle
            parts.append(
                self._make_box_part(
                    (fw * float(self.ratios["intake_width_factor"]), fl * float(self.ratios["intake_len_factor"]), fh * float(self.ratios["intake_height_factor"])),
                    (side * fw * self.half, -fl * float(self.prim["quarter"]) * self.half, 0.0),
                    (0.0, 0.0, 0.0),
                    1,
                    bw,
                )
            )
            # Canted V-tail stabilizer
            parts.append(
                self._make_box_part(
                    (w_thick, w_chord * self.half, fin_h),
                    (side * (eng_x + eng_r), eng_y + eng_l * float(self.prim["quarter"]), fin_h * self.half),
                    (0.0, side * fin_tilt, 0.0),
                    0,
                    bw * self.half,
                )
            )
            # Rear armored engine housing + glowing thruster core
            parts.append(
                self._make_cylinder_part(
                    eng_r, eng_r * float(self.ratios["thruster_core_scale"]) + eng_r * (1.0 - float(self.ratios["thruster_core_scale"])) * self.half,
                    eng_l, seg24, (side * eng_x, eng_y, 0.0), (q90, 0.0, 0.0), 1, bw * self.half
                )
            )
            parts.append(
                self._make_cylinder_part(
                    core_r, core_r, eng_l * float(self.prim["quarter"]), seg24,
                    (side * eng_x, eng_y - eng_l * self.half, 0.0), (q90, 0.0, 0.0), 3, 0.0
                )
            )
            # Wingtip weapon/sensor pylon + glowing tip ring
            parts.append(
                self._make_cylinder_part(
                    pylon_r, pylon_r * self.half, pylon_l, seg24,
                    (side * pylon_x, sweep, -fh * float(self.prim["quarter"])), (q90, 0.0, 0.0), 0, bw * self.half
                )
            )
            parts.append(
                self._make_box_part(
                    (pylon_r * self.two, pylon_l * self.half, w_thick * self.half),
                    (side * half_span, sweep, -fh * float(self.prim["quarter"]) + w_thick),
                    (0.0, 0.0, 0.0),
                    3,
                    0.0,
                )
            )

        return self._merge_parts_into_object(spec["id"], parts, mats, collection)

    def compile_sentinel_mech(
        self, spec: Dict[str, Any], collection: bpy.types.Collection
    ) -> bpy.types.Object:
        g = spec["geometry"]
        m_cfg = spec["materials"]
        em_boost = float(self.prim["emissive_boost_hero"])
        mats = [
            self.mat_lib.get_material(m_cfg["primary"], uv_scale=1.0, emissive_multiplier=em_boost, variant_suffix="mech"),
            self.mat_lib.get_material(m_cfg["frame"], uv_scale=self.two, variant_suffix="mech"),
            self.mat_lib.get_material(m_cfg["plating"], uv_scale=1.0, variant_suffix="mech"),
            self.mat_lib.get_material(m_cfg["emissive"], uv_scale=self.two, emissive_multiplier=float(self.prim["emissive_boost_ring"]), variant_suffix="mech_em"),
        ]
        bw = float(g["bevel_width"])
        tw = float(g["torso_width"])
        td = float(g["torso_depth"])
        th = float(g["torso_height"])
        tz = float(g["torso_z"])
        q90 = float(self.prim["quarter_circle_deg"])
        seg16 = int(self.prim["sixteen"])
        seg24 = int(self.prim["twenty_four"])
        parts: List[bmesh.types.BMesh] = []

        # Armored torso + rear backpack + glowing chest reactor
        parts.append(self._make_box_part((tw, td, th), (0.0, 0.0, tz), (0.0, 0.0, 0.0), 0, bw))
        parts.append(
            self._make_box_part(
                (tw * float(self.ratios["backpack_width_factor"]), float(self.ratios["backpack_depth"]), th * float(self.ratios["backpack_height_factor"])),
                (0.0, -(td * self.half + float(self.ratios["backpack_depth"]) * self.half), tz),
                (0.0, 0.0, 0.0),
                1,
                bw,
            )
        )
        parts.append(
            self._make_cylinder_part(
                float(self.ratios["chest_core_radius"]),
                float(self.ratios["chest_core_radius"]),
                float(self.ratios["chest_core_depth"]),
                seg24,
                (0.0, td * self.half, tz + th * float(self.prim["quarter"]) * self.half),
                (q90, 0.0, 0.0),
                3,
                0.0,
            )
        )
        # Pelvis / waist
        pz = float(g["pelvis_z"])
        parts.append(
            self._make_box_part(
                (float(g["pelvis_width"]), td * float(self.ratios["backpack_width_factor"]), float(g["pelvis_height"])),
                (0.0, 0.0, pz),
                (0.0, 0.0, 0.0),
                1,
                bw,
            )
        )
        # Sculpted head pod + glowing visor + dual comms antennae
        hr = float(g["head_radius"])
        hz = float(g["head_z"])
        parts.append(self._make_box_part((hr * self.two, hr * self.two, hr * float(self.prim["two_thirds"]) * self.two), (0.0, 0.0, hz), (0.0, 0.0, 0.0), 2, bw))
        parts.append(
            self._make_box_part(
                (float(g["visor_width"]), float(self.ratios["visor_depth"]), float(g["visor_height"])),
                (0.0, float(g["visor_y"]), hz),
                (0.0, 0.0, 0.0),
                3,
                0.0,
            )
        )
        ant_h = float(g["antenna_height"])
        for side in (-1.0, 1.0):
            parts.append(
                self._make_cylinder_part(
                    bw, bw * self.half, ant_h, seg16,
                    (side * hr * float(self.ratios["backpack_width_factor"]), -hr * self.half, hz + hr + ant_h * self.half),
                    (0.0, side * float(self.prim["twelve"]), 0.0),
                    1,
                    0.0,
                )
            )
            # Heavy shoulder missile/sensor pod + arm assembly + twin arm cannon
            sx = float(g["shoulder_offset_x"])
            sz = float(g["shoulder_z"])
            ss = float(g["shoulder_size"])
            parts.append(self._make_box_part((ss, ss * float(self.ratios["backpack_height_factor"]) + ss * self.half, ss), (side * sx, 0.0, sz), (0.0, 0.0, 0.0), 2, bw))
            parts.append(
                self._make_box_part(
                    (ss * float(self.ratios["backpack_width_factor"]), bw * self.two, ss * float(self.prim["quarter"])),
                    (side * sx, ss * self.half, sz + ss * float(self.prim["quarter"])),
                    (0.0, 0.0, 0.0),
                    3,
                    0.0,
                )
            )
            au = float(g["arm_upper_len"])
            al = float(g["arm_lower_len"])
            ar = float(self.ratios["arm_radius"])
            jr = float(self.ratios["joint_radius"])
            parts.append(self._make_cylinder_part(ar, ar, au, seg16, (side * sx, 0.0, sz - ss * self.half - au * self.half), (0.0, 0.0, 0.0), 1, bw * self.half))
            elbow_z = sz - ss * self.half - au
            parts.append(self._make_box_part((jr * self.two, jr * self.two, jr * self.two), (side * sx, 0.0, elbow_z), (0.0, 0.0, 0.0), 0, bw * self.half))
            # Forward forearm gauntlet + cannon barrel
            parts.append(self._make_box_part((ar * self.two, al, ar * self.two), (side * sx, al * self.half, elbow_z), (0.0, 0.0, 0.0), 0, bw))
            cr = float(g["cannon_radius"])
            cl = float(g["cannon_length"])
            parts.append(
                self._make_cylinder_part(
                    cr, cr * float(self.ratios["thruster_core_scale"]), cl, seg16,
                    (side * sx, al + cl * self.half, elbow_z), (q90, 0.0, 0.0), 2, bw * self.half
                )
            )
            # Articulated bipedal leg: thigh, knee, shin, armored foot
            lx = float(g["leg_offset_x"])
            tl = float(g["thigh_length"])
            sl = float(g["shin_length"])
            lr = float(self.ratios["leg_radius"])
            fh_foot = float(g["foot_height"])
            thigh_z = pz - float(g["pelvis_height"]) * self.half - tl * self.half
            parts.append(self._make_box_part((lr * self.two, lr * self.two, tl), (side * lx, 0.0, thigh_z), (-float(self.prim["twelve"]), 0.0, 0.0), 0, bw))
            knee_z = thigh_z - tl * self.half
            parts.append(self._make_cylinder_part(jr, jr, lr * self.two, seg16, (side * lx, lr * self.half, knee_z), (0.0, q90, 0.0), 1, bw * self.half))
            shin_z = fh_foot + sl * self.half
            parts.append(self._make_box_part((lr * self.two, lr * self.two, sl), (side * lx, 0.0, shin_z), (float(self.prim["eight"]), 0.0, 0.0), 2, bw))
            parts.append(
                self._make_box_part(
                    (float(g["foot_width"]), float(g["foot_length"]), fh_foot),
                    (side * lx, float(g["foot_length"]) * float(self.prim["quarter"]) * self.half, fh_foot * self.half),
                    (0.0, 0.0, 0.0),
                    0,
                    bw,
                )
            )

        return self._merge_parts_into_object(spec["id"], parts, mats, collection)

    def compile_obsidian_portal_gate(
        self, spec: Dict[str, Any], collection: bpy.types.Collection
    ) -> bpy.types.Object:
        g = spec["geometry"]
        m_cfg = spec["materials"]
        em_boost = float(self.prim["emissive_boost_hero"])
        mats = [
            self.mat_lib.get_material(m_cfg["primary"], uv_scale=1.0, emissive_multiplier=em_boost, variant_suffix="portal"),
            self.mat_lib.get_material(m_cfg["buttress"], uv_scale=1.0, emissive_multiplier=em_boost, variant_suffix="portal"),
            self.mat_lib.get_material(m_cfg["energy"], uv_scale=self.two, emissive_multiplier=float(self.prim["emissive_boost_ring"]), variant_suffix="portal_ring"),
            self.mat_lib.get_material(m_cfg["hardware"], uv_scale=1.0, emissive_multiplier=em_boost, variant_suffix="portal"),
        ]
        bw = float(g["bevel_width"])
        pl_w = float(g["plinth_width"])
        pl_d = float(g["plinth_depth"])
        pl_h = float(g["plinth_height"])
        step_in = float(g["step_inset"])
        q90 = float(self.prim["quarter_circle_deg"])
        circle_deg = float(self.prim["circle_deg"])
        parts: List[bmesh.types.BMesh] = []

        # Two-tier stepped ceremonial plinth
        parts.append(self._make_box_part((pl_w, pl_d, pl_h), (0.0, 0.0, pl_h * self.half), (0.0, 0.0, 0.0), 0, bw))
        parts.append(
            self._make_box_part(
                (pl_w - step_in * self.two, pl_d - step_in, pl_h),
                (0.0, 0.0, pl_h + pl_h * self.half),
                (0.0, 0.0, 0.0),
                0,
                bw,
            )
        )

        # Twin monolithic pillars + crystal buttresses + overhanging lintel + crown spires
        px = float(g["pillar_offset_x"])
        pw = float(g["pillar_width"])
        pd = float(g["pillar_depth"])
        ph = float(g["pillar_height"])
        base_top = pl_h * self.two
        spire_h = float(self.ratios["portal_spire_height"])

        for side in (-1.0, 1.0):
            parts.append(
                self._make_box_part(
                    (pw, pd, ph),
                    (side * px, 0.0, base_top + ph * self.half),
                    (0.0, 0.0, 0.0),
                    0,
                    bw,
                )
            )
            parts.append(
                self._make_bipyramid_crystal(
                    int(self.prim["six"]),
                    pw * self.half,
                    ph * float(self.ratios["backpack_height_factor"]),
                    (side * (px + pw * self.half), 0.0, base_top + ph * float(self.prim["third"])),
                    (0.0, -side * float(self.prim["twelve"]), 0.0),
                    1,
                    bw * self.half,
                )
            )
            parts.append(
                self._make_bipyramid_crystal(
                    int(self.prim["four"]),
                    pw * float(self.prim["third"]),
                    spire_h,
                    (side * px, 0.0, base_top + ph + float(g["lintel_height"]) + spire_h * self.half),
                    (0.0, 0.0, 0.0),
                    1,
                    bw * self.half,
                )
            )

        # Overhanging sculpted monolith lintel crown
        parts.append(
            self._make_box_part(
                (float(g["lintel_width"]), float(g["lintel_depth"]), float(g["lintel_height"])),
                (0.0, 0.0, base_top + ph + float(g["lintel_height"]) * self.half),
                (0.0, 0.0, 0.0),
                0,
                bw,
            )
        )

        # Nested outer containment torus + glowing inner plasma energy torus
        rz = float(g["ring_center_z"])
        outer_r = float(g["outer_ring_radius"])
        inner_r = float(g["inner_ring_radius"])
        maj_s = int(g["ring_major_segments"])
        min_s = int(g["ring_minor_segments"])
        parts.append(self._make_torus_part(outer_r, float(g["outer_ring_tube"]), maj_s, min_s, (0.0, 0.0, rz), (q90, 0.0, 0.0), 3))
        parts.append(self._make_torus_part(inner_r, float(g["inner_ring_tube"]), maj_s, min_s, (0.0, 0.0, rz), (q90, 0.0, 0.0), 2))

        # Radial containment clamps & glowing rune keystones around portal aperture
        clamp_cnt = int(self.ratios["portal_clamp_count"])
        clamp_sz = float(self.ratios["portal_clamp_size"])
        for i in range(clamp_cnt):
            ang = math.radians(circle_deg * float(i) / float(clamp_cnt) + float(self.prim["quarter_circle_deg"]) * self.half)
            cx = outer_r * math.cos(ang)
            cz = rz + outer_r * math.sin(ang)
            parts.append(self._make_box_part((clamp_sz, clamp_sz * self.two, clamp_sz), (cx, 0.0, cz), (0.0, math.degrees(ang), 0.0), 3, bw * self.half))

        rune_cnt = int(g["rune_node_count"])
        rune_sz = float(g["rune_node_size"])
        for i in range(rune_cnt):
            ang = math.radians(circle_deg * float(i) / float(rune_cnt))
            rx = (outer_r + rune_sz) * math.cos(ang)
            rz_pos = rz + (outer_r + rune_sz) * math.sin(ang)
            parts.append(
                self._make_bipyramid_crystal(
                    int(self.prim["four"]), rune_sz * self.half, rune_sz * self.two,
                    (rx, 0.0, rz_pos), (0.0, math.degrees(ang), 0.0), 2, 0.0
                )
            )

        return self._merge_parts_into_object(spec["id"], parts, mats, collection)

    def compile_aether_reactor_core(
        self, spec: Dict[str, Any], collection: bpy.types.Collection
    ) -> Tuple[bpy.types.Object, List[bpy.types.Object]]:
        g = spec["geometry"]
        m_cfg = spec["materials"]
        em_boost = float(self.prim["emissive_boost_hero"])
        mats = [
            self.mat_lib.get_material(m_cfg["crystal_outer"], uv_scale=1.0, emissive_multiplier=em_boost, variant_suffix="reactor"),
            self.mat_lib.get_material(m_cfg["crystal_inner"], uv_scale=self.two, variant_suffix="reactor"),
            self.mat_lib.get_material(m_cfg["rings"], uv_scale=self.two, emissive_multiplier=em_boost, variant_suffix="reactor"),
            self.mat_lib.get_material(m_cfg["pedestal"], uv_scale=1.0, variant_suffix="reactor"),
            self.mat_lib.get_material(m_cfg["emissive"], uv_scale=self.two, emissive_multiplier=float(self.prim["emissive_boost_ring"]), variant_suffix="reactor_em"),
        ]
        bw = float(g["bevel_width"])
        br = float(g["base_radius"])
        bh = float(g["base_height"])
        cz = float(g["core_center_z"])
        circle_deg = float(self.prim["circle_deg"])
        seg8 = int(self.prim["eight"])
        seg16 = int(self.prim["sixteen"])
        ring_seg = int(g["ring_segments"])
        parts: List[bmesh.types.BMesh] = []

        # Sculpted octagonal alloy projector base + glowing floor emitter ring + 4 angled emitter arms
        parts.append(self._make_cylinder_part(br, br * float(self.ratios["backpack_height_factor"]), bh, seg8, (0.0, 0.0, bh * self.half), (0.0, 0.0, 0.0), 3, bw))
        parts.append(self._make_torus_part(br * float(self.ratios["thruster_core_scale"]), bw * self.two, int(self.prim["thirty_two"]), seg16, (0.0, 0.0, bh), (0.0, 0.0, 0.0), 4))

        arm_cnt = int(g["emitter_arm_count"])
        arm_len = float(g["emitter_arm_length"])
        arm_tilt = float(g["emitter_arm_tilt_deg"])
        for i in range(arm_cnt):
            ang_deg = circle_deg * float(i) / float(arm_cnt)
            ang = math.radians(ang_deg)
            ax = br * float(self.ratios["backpack_width_factor"]) * math.cos(ang)
            ay = br * float(self.ratios["backpack_width_factor"]) * math.sin(ang)
            parts.append(
                self._make_box_part(
                    (bw * float(self.prim["six"]), bw * float(self.prim["six"]), arm_len),
                    (ax, ay, bh + arm_len * self.half),
                    (arm_tilt * math.sin(ang), -arm_tilt * math.cos(ang), ang_deg),
                    3,
                    bw,
                )
            )
            parts.append(
                self._make_bipyramid_crystal(
                    int(self.prim["four"]),
                    float(self.ratios["reactor_node_radius"]),
                    float(self.ratios["reactor_node_radius"]) * self.two,
                    (ax * float(self.ratios["backpack_width_factor"]), ay * float(self.ratios["backpack_width_factor"]), bh + arm_len),
                    (0.0, 0.0, ang_deg),
                    4,
                    0.0,
                )
            )

        # Central faceted floating aether crystal + inner glacial crystal prism + 6 orbiting shards
        ch = float(g["crystal_height"])
        cr = float(g["crystal_radius"])
        csides = int(g["crystal_sides"])
        parts.append(self._make_bipyramid_crystal(csides, cr, ch, (0.0, 0.0, cz), (0.0, 0.0, 0.0), 0, bw * self.half))
        inner_s = float(self.ratios["crystal_inner_scale"])
        parts.append(self._make_bipyramid_crystal(csides, cr * inner_s, ch * (1.0 + (1.0 - inner_s) * self.half), (0.0, 0.0, cz), (0.0, 0.0, float(self.prim["thirty_two"])), 1, bw * self.half))

        shard_cnt = int(g["shard_count"])
        shard_orb = float(g["shard_orbit_radius"])
        shard_h = float(g["shard_height"])
        shard_r = float(g["shard_radius"])
        for i in range(shard_cnt):
            ang = math.radians(circle_deg * float(i) / float(shard_cnt))
            sx = shard_orb * math.cos(ang)
            sy = shard_orb * math.sin(ang)
            z_zig = (float(i % int(self.two)) - self.half) * shard_h * self.half
            parts.append(
                self._make_bipyramid_crystal(
                    int(self.prim["six"]), shard_r, shard_h,
                    (sx, sy, cz + z_zig),
                    (float(self.prim["twelve"]) * math.sin(ang), float(self.prim["twelve"]) * math.cos(ang), math.degrees(ang)),
                    0 if i % int(self.two) == 0 else 1,
                    bw * self.half,
                )
            )

        # Three nested tilted gimbal containment rings with glowing emitter nodes
        ring_radii = [float(r) for r in g["ring_radii"]]
        ring_tubes = [float(r) for r in g["ring_tube_radii"]]
        ring_tilts = g["ring_tilts_deg"]
        node_cnt = int(self.ratios["reactor_node_count"])
        node_r = float(self.ratios["reactor_node_radius"])
        ring_parts_only: List[List[bmesh.types.BMesh]] = []

        for r_idx, (rr, rt, tilt) in enumerate(zip(ring_radii, ring_tubes, ring_tilts)):
            tilt_t = (float(tilt[0]), float(tilt[1]), float(tilt[2]))
            ring_bm = self._make_torus_part(rr, rt, ring_seg, seg16, (0.0, 0.0, cz), tilt_t, 2)
            parts.append(ring_bm)
            # Also store centered copies for animated showcase rings
            anim_sub: List[bmesh.types.BMesh] = [
                self._make_torus_part(rr, rt, ring_seg, seg16, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 2)
            ]
            rot_m = Euler([math.radians(a) for a in tilt_t], "XYZ").to_matrix()
            for j in range(node_cnt):
                n_ang = math.radians(circle_deg * float(j) / float(node_cnt))
                local_p = Vector((rr * math.cos(n_ang), rr * math.sin(n_ang), 0.0))
                world_p = rot_m @ local_p + Vector((0.0, 0.0, cz))
                parts.append(self._make_box_part((node_r * self.two, node_r * self.two, node_r * self.two), (world_p.x, world_p.y, world_p.z), tilt_t, 4, 0.0))
                anim_sub.append(self._make_box_part((node_r * self.two, node_r * self.two, node_r * self.two), (local_p.x, local_p.y, local_p.z), (0.0, 0.0, 0.0), 4, 0.0))
            ring_parts_only.append(anim_sub)

        full_obj = self._merge_parts_into_object(spec["id"], parts, mats, collection)
        # Keep animated ring sub-objects only as lightweight helper list if caller wants separate spin
        extra_rings: List[bpy.types.Object] = []
        for idx, sub_parts in enumerate(ring_parts_only):
            for p in sub_parts:
                p.free()
        return full_obj, extra_rings

    def build_and_export_all_glbs(self) -> Dict[str, Any]:
        assets_dir = self.grid.root_dir / self.grid.paths["assets_3d_dir"]
        assets_dir.mkdir(parents=True, exist_ok=True)
        magic_expected = bytes.fromhex(str(self.prim["glb_magic_hex"]))
        manifest_assets: List[Dict[str, Any]] = []

        for spec in self.grid.assets_cfg["assets"]:
            t0 = time.time()
            # Reset clean temp export collection
            export_col = bpy.data.collections.new(f"Export_{spec['id']}")
            bpy.context.scene.collection.children.link(export_col)

            aid = str(spec["id"])
            if aid == "interceptor_craft":
                obj = self.compile_interceptor_craft(spec, export_col)
            elif aid == "sentinel_mech":
                obj = self.compile_sentinel_mech(spec, export_col)
            elif aid == "obsidian_portal_gate":
                obj = self.compile_obsidian_portal_gate(spec, export_col)
            elif aid == "aether_reactor_core":
                obj, _ = self.compile_aether_reactor_core(spec, export_col)
            else:
                raise ValueError(f"Unsupported asset id: {aid}")

            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj

            out_glb = assets_dir / str(spec["filename"])
            bpy.ops.export_scene.gltf(
                filepath=str(out_glb),
                export_format=str(self.grid.assets_cfg["glb_export_format"]),
                use_selection=True,
                export_apply=True,
                export_texcoords=True,
                export_normals=True,
                export_materials="EXPORT",
                export_image_format=str(self.grid.assets_cfg["glb_image_format"]),
            )

            raw = out_glb.read_bytes()
            if raw[:4] != magic_expected:
                raise RuntimeError(f"Invalid GLB header for {out_glb}: {raw[:4]!r}")

            mesh = obj.data
            verts = len(mesh.vertices)
            polys = len(mesh.polygons)
            tris = sum(max(0, len(p.vertices) - int(self.two)) for p in mesh.polygons)
            mat_names = [m.name for m in mesh.materials if m is not None]
            elapsed = round(time.time() - t0, 3)

            manifest_assets.append(
                {
                    "id": aid,
                    "display_name": spec["display_name"],
                    "category": spec["category"],
                    "filename": spec["filename"],
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "glb_magic_verified": True,
                    "vertex_count": verts,
                    "polygon_count": polys,
                    "triangle_count": tris,
                    "material_slots": len(mat_names),
                    "pbr_textures_used": list(spec["materials"].values()),
                    "compile_sec": elapsed,
                }
            )
            print(
                f"[GLB] {spec['filename']:28s} | verts={verts:6d} tris={tris:6d} | "
                f"{len(raw)/1048576.0:.2f} MB | {elapsed:.2f}s"
            )

            # Remove temporary export collection and object
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.collections.remove(export_col)

        manifest = {
            "schema_id": self.grid.raw["schema_id"],
            "grid_id": self.grid.raw["grid_id"],
            "active_cell": self.grid.active_cell,
            "blender_version": bpy.app.version_string,
            "asset_count": len(manifest_assets),
            "assets": manifest_assets,
        }
        manifest_path = assets_dir / self.grid.paths["manifest_name"]
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[GLB] Wrote manifest: {manifest_path}")
        return manifest


class SynthwaveAudioCompiler:
    """Pure NumPy stereo ambient synthwave soundtrack synthesizer."""

    def __init__(self, grid: ForgeGridLoader) -> None:
        self.grid = grid
        self.cfg = grid.audio_cfg
        self.two_pi = float(grid.cell["texture_synthesis"]["two_pi"])
        self.half = float(grid.prim["half"])

    def write_wav(self, out_wav: Path, duration_sec: float) -> Path:
        sr = int(self.cfg["sample_rate_hz"])
        n_samples = int(round(duration_sec * float(sr)))
        t = np.arange(n_samples, dtype=np.float64) / float(sr)

        left = np.zeros(n_samples, dtype=np.float64)
        right = np.zeros(n_samples, dtype=np.float64)

        chords: List[List[float]] = self.cfg["pad_chords_hz"]
        chord_dur = float(self.cfg["chord_duration_sec"])
        detune = float(self.cfg["pad_detune_ratio"])
        pad_gain = float(self.cfg["pad_gain"])
        sub_gain = float(self.cfg["sub_bass_gain"])
        sub_pulse = float(self.cfg["sub_pulse_hz"])
        two = float(self.grid.prim["two"])
        three = float(self.grid.prim["three"])

        # Warm detuned supersaw-style harmonic pad + pulsing sub-bass
        for idx, freqs in enumerate(chords):
            t0 = float(idx) * chord_dur
            t1 = t0 + chord_dur
            mask = (t >= t0) & (t < t1)
            if not np.any(mask):
                continue
            tl = t[mask] - t0
            env = np.sin(np.clip(tl / chord_dur, 0.0, 1.0) * math.pi)
            env = np.power(np.clip(env, 0.0, 1.0), self.half)
            chord_l = np.zeros_like(tl)
            chord_r = np.zeros_like(tl)
            for f in freqs:
                f_hz = float(f)
                # Fundamental + soft 2nd & 3rd harmonics with stereo detune
                s_l = (
                    np.sin(self.two_pi * f_hz * (1.0 - detune) * t[mask])
                    + self.half * np.sin(self.two_pi * f_hz * two * (1.0 + detune) * t[mask])
                    + float(self.grid.prim["quarter"]) * np.sin(self.two_pi * f_hz * three * t[mask])
                )
                s_r = (
                    np.sin(self.two_pi * f_hz * (1.0 + detune) * t[mask])
                    + self.half * np.sin(self.two_pi * f_hz * two * (1.0 - detune) * t[mask])
                    + float(self.grid.prim["quarter"]) * np.sin(self.two_pi * f_hz * three * t[mask])
                )
                chord_l += s_l
                chord_r += s_r
            norm = 1.0 / max(float(len(freqs)), 1.0)
            left[mask] += chord_l * norm * env * pad_gain
            right[mask] += chord_r * norm * env * pad_gain

            # Deep pulsing sub-bass root octave below lowest chord tone
            root_sub = float(freqs[0]) * self.half
            pulse = self.half + self.half * np.sin(self.two_pi * sub_pulse * t[mask])
            sub_wave = np.sin(self.two_pi * root_sub * t[mask]) * (self.half + self.half * pulse) * env * sub_gain
            left[mask] += sub_wave
            right[mask] += sub_wave

        # Shimmering crystalline synthwave arpeggio plucks
        arp_notes = [float(x) for x in self.cfg["arp_notes_hz"]]
        step_sec = float(self.grid.prim["sixty_four"]) / float(self.cfg["bpm"]) * float(self.grid.prim["quarter"])
        # Derive exact 16th-note step from BPM (60 / bpm / 4)
        sixty = float(self.grid.prim["sixty_four"]) - float(self.grid.prim["four"])
        step_sec = (sixty / float(self.cfg["bpm"])) * float(self.grid.prim["quarter"])
        arp_gain = float(self.cfg["arp_gain"])
        arp_decay = float(self.cfg["arp_decay_rate"])
        shimmer_gain = float(self.cfg["shimmer_gain"])
        step_count = int(duration_sec / step_sec)

        for step_idx in range(step_count):
            st0 = float(step_idx) * step_sec
            st1 = min(duration_sec, st0 + step_sec * two)
            i0 = int(round(st0 * float(sr)))
            i1 = min(n_samples, int(round(st1 * float(sr))))
            if i1 <= i0:
                continue
            tl = (np.arange(i1 - i0, dtype=np.float64)) / float(sr)
            freq = arp_notes[step_idx % len(arp_notes)]
            env = np.exp(-tl * arp_decay) * np.minimum(1.0, tl * float(self.grid.prim["sixty_four"]) * two)
            tone = (
                np.sin(self.two_pi * freq * tl)
                + float(self.grid.prim["quarter"]) * np.sin(self.two_pi * freq * two * tl)
            ) * env * arp_gain
            # Alternate gentle stereo ping-pong pan
            pan = float(self.grid.prim["third"]) if (step_idx % int(two) == 0) else float(self.grid.prim["two_thirds"])
            left[i0:i1] += tone * (1.0 - pan)
            right[i0:i1] += tone * pan

        # Gentle airy high shimmer pad
        shimmer_f = float(arp_notes[0]) * two
        shimmer_env = self.half + self.half * np.sin(self.two_pi * (1.0 / duration_sec) * t)
        shimmer = np.sin(self.two_pi * shimmer_f * t) * shimmer_env * shimmer_gain
        left += shimmer
        right += shimmer * float(self.grid.prim["two_thirds"])

        # Stereo cross-feedback ambient delay
        delay_samples = int(round(float(self.cfg["delay_sec"]) * float(sr)))
        fb = float(self.cfg["delay_feedback"])
        if 0 < delay_samples < n_samples:
            wet_l = np.zeros_like(left)
            wet_r = np.zeros_like(right)
            wet_l[delay_samples:] = right[:-delay_samples] * fb
            wet_r[delay_samples:] = left[:-delay_samples] * fb
            left += wet_l
            right += wet_r

        # Smooth fade in / fade out and soft saturation limiter
        fi = int(round(float(self.cfg["fade_in_sec"]) * float(sr)))
        fo = int(round(float(self.cfg["fade_out_sec"]) * float(sr)))
        if fi > 0:
            ramp = np.linspace(0.0, 1.0, min(fi, n_samples))
            left[: len(ramp)] *= ramp
            right[: len(ramp)] *= ramp
        if fo > 0:
            ramp = np.linspace(1.0, 0.0, min(fo, n_samples))
            left[-len(ramp) :] *= ramp
            right[-len(ramp) :] *= ramp

        drive = float(self.cfg["master_drive"])
        ceiling = float(self.cfg["master_ceiling"])
        left = np.tanh(left * drive) * ceiling
        right = np.tanh(right * drive) * ceiling

        pcm_max = float(self.cfg["bit_depth_max"])
        interleaved = np.empty(n_samples * int(self.cfg["channels"]), dtype=np.int16)
        interleaved[0::2] = np.clip(np.rint(left * pcm_max), -pcm_max, pcm_max).astype(np.int16)
        interleaved[1::2] = np.clip(np.rint(right * pcm_max), -pcm_max, pcm_max).astype(np.int16)

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(int(self.cfg["channels"]))
            wf.setsampwidth(int(two))
            wf.setframerate(sr)
            wf.writeframes(interleaved.tobytes())
        return out_wav


class TurntableRenderPipeline:
    """Builds the dark-studio 360-degree PBR showcase scene, renders stills & animation, encodes MP4s."""

    def __init__(
        self,
        grid: ForgeGridLoader,
        mat_lib: PbrMaterialLibrary,
        compiler: AssetGeometryCompiler,
    ) -> None:
        self.grid = grid
        self.mat_lib = mat_lib
        self.compiler = compiler
        self.sc = grid.scene_cfg
        self.rc = grid.render_cfg
        self.prim = grid.prim
        self.ratios = grid.ratios
        self.half = float(self.prim["half"])
        self.two = float(self.prim["two"])

    def _clear_scene(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def _aim_object_at(self, obj: bpy.types.Object, target: Vector) -> None:
        direction = target - obj.location
        rot_quat = direction.to_track_quat("-Z", "Y")
        obj.rotation_euler = rot_quat.to_euler()

    def _setup_world_and_lighting(self, col: bpy.types.Collection) -> None:
        scene = bpy.context.scene
        world = bpy.data.worlds.new("StudioDarkWorld")
        scene.world = world
        world.use_nodes = True
        wn = world.node_tree.nodes
        bg = wn.get("Background")
        if bg is not None:
            bg.inputs["Color"].default_value = tuple(float(c) for c in self.sc["world_bg_color"])
            bg.inputs["Strength"].default_value = float(self.sc["world_bg_strength"])

        for lcfg in self.sc["lights"]:
            ldata = bpy.data.lights.new(name=str(lcfg["name"]), type=str(lcfg["type"]))
            ldata.energy = float(lcfg["energy"])
            ldata.color = tuple(float(c) for c in lcfg["color"])
            if lcfg["type"] == "AREA":
                ldata.size = float(lcfg["size"])
            elif lcfg["type"] == "POINT":
                ldata.shadow_soft_size = float(lcfg["size"])
            lobj = bpy.data.objects.new(name=str(lcfg["name"]), object_data=ldata)
            lobj.location = Vector([float(v) for v in lcfg["location"]])
            col.objects.link(lobj)
            self._aim_object_at(lobj, Vector([float(v) for v in lcfg["target"]]))

    def _setup_compositor_and_color(self) -> None:
        scene = bpy.context.scene
        cm = self.rc["color_management"]
        scene.view_settings.view_transform = str(cm["view_transform"])
        try:
            scene.view_settings.look = str(cm["look"])
        except TypeError:
            scene.view_settings.look = "None"
        scene.view_settings.exposure = float(cm["exposure"])
        scene.view_settings.gamma = float(cm["gamma"])

        glare_cfg = self.rc["compositor_glare"]
        if bool(glare_cfg["enabled"]):
            scene.use_nodes = True
            if hasattr(scene.render, "compositor_device"):
                scene.render.compositor_device = str(self.rc["compositor_device"])
            nt = scene.node_tree
            nt.nodes.clear()
            rl = nt.nodes.new("CompositorNodeRLayers")
            glare = nt.nodes.new("CompositorNodeGlare")
            glare.glare_type = str(glare_cfg["glare_type"])
            glare.quality = str(glare_cfg["quality"])
            glare.threshold = float(glare_cfg["threshold"])
            glare.size = int(glare_cfg["size"])
            glare.mix = float(glare_cfg["mix"])
            comp = nt.nodes.new("CompositorNodeComposite")
            nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
            nt.links.new(glare.outputs["Image"], comp.inputs["Image"])

    def _build_stage_architecture(self, col: bpy.types.Collection) -> None:
        # Wet rain-slick studio floor catching full reflections
        floor_r = float(self.sc["studio_floor_radius"])
        floor_bm = bmesh.new()
        bmesh.ops.create_circle(
            floor_bm, cap_ends=True, radius=floor_r, segments=int(self.ratios["floor_sides"])
        )
        uv_layer = floor_bm.loops.layers.uv.verify()
        f_scale = float(self.sc["studio_floor_uv_scale"]) / (floor_r * self.two)
        for face in floor_bm.faces:
            face.smooth = True
            for loop in face.loops:
                loop[uv_layer].uv = (loop.vert.co.x * f_scale, loop.vert.co.y * f_scale)
        floor_mat = self.mat_lib.get_material(
            str(self.sc["studio_floor_material"]), uv_scale=1.0, variant_suffix="floor"
        )
        self.compiler._merge_parts_into_object("StudioWetFloor", [floor_bm], [floor_mat], col)

        # Two-tier central steel turntable dais + glowing perimeter & center rings
        dais_sides = int(self.ratios["dais_sides"])
        dais_mat = self.mat_lib.get_material(
            str(self.sc["dais_material"]), uv_scale=self.two, variant_suffix="dais"
        )
        glow_mat = self.mat_lib.get_material(
            "neon_circuit_floor",
            uv_scale=float(self.prim["four"]),
            emissive_multiplier=float(self.prim["emissive_boost_ring"]),
            variant_suffix="dais_glow",
        )
        h1 = float(self.sc["dais_outer_height"])
        h2 = float(self.sc["dais_inner_height"])
        dais_parts = [
            self.compiler._make_cylinder_part(
                float(self.sc["dais_outer_radius"]),
                float(self.sc["dais_outer_radius"]) - h1 * self.half,
                h1,
                dais_sides,
                (0.0, 0.0, h1 * self.half),
                (0.0, 0.0, 0.0),
                0,
                float(self.grid.assets_cfg["uv_island_margin"]),
            ),
            self.compiler._make_cylinder_part(
                float(self.sc["dais_inner_radius"]),
                float(self.sc["dais_inner_radius"]) - (h2 - h1) * self.half,
                h2 - h1,
                dais_sides,
                (0.0, 0.0, h1 + (h2 - h1) * self.half),
                (0.0, 0.0, 0.0),
                0,
                float(self.grid.assets_cfg["uv_island_margin"]),
            ),
            self.compiler._make_torus_part(
                float(self.sc["dais_glow_ring_radius"]),
                float(self.sc["dais_glow_ring_tube"]),
                int(self.prim["sixty_four"]),
                int(self.prim["sixteen"]),
                (0.0, 0.0, h1 * self.half),
                (0.0, 0.0, 0.0),
                1,
            ),
            self.compiler._make_torus_part(
                float(self.sc["dais_inner_radius"]),
                float(self.sc["pedestal_glow_tube"]),
                int(self.prim["sixty_four"]),
                int(self.prim["sixteen"]),
                (0.0, 0.0, h2),
                (0.0, 0.0, 0.0),
                1,
            ),
            self.compiler._make_torus_part(
                float(self.sc["pedestal_radius"]),
                float(self.sc["pedestal_glow_tube"]),
                int(self.prim["forty_eight"]),
                int(self.prim["sixteen"]),
                (0.0, 0.0, h2 + float(self.sc["pedestal_glow_tube"])),
                (0.0, 0.0, 0.0),
                1,
            ),
        ]
        self.compiler._merge_parts_into_object("StudioDais", dais_parts, [dais_mat, glow_mat], col)

    def _build_shader_balls_ring(self, col: bpy.types.Collection) -> None:
        ring_r = float(self.sc["shader_ball_ring_radius"])
        ball_r = float(self.sc["shader_ball_radius"])
        ball_z = float(self.sc["shader_ball_z"])
        puck_r = float(self.sc["shader_ball_puck_radius"])
        puck_h = float(self.sc["shader_ball_puck_height"])
        segs = int(self.sc["shader_ball_segments"])
        rings = int(self.sc["shader_ball_rings"])
        uv_s = float(self.sc["shader_ball_uv_scale"])
        circle_deg = float(self.prim["circle_deg"])
        puck_sides = int(self.ratios["puck_sides"])
        band_tube = float(self.ratios["shader_band_tube"])

        puck_mat = self.mat_lib.get_material("brushed_titanium_hull", uv_scale=self.two, variant_suffix="puck")
        band_mat = self.mat_lib.get_material("cyber_hex_armor", uv_scale=self.two, emissive_multiplier=self.half, variant_suffix="band")
        mats_list = self.grid.materials_cfg
        count = len(mats_list)

        for idx, mspec in enumerate(mats_list):
            ang = math.radians(circle_deg * float(idx) / float(count))
            x = ring_r * math.cos(ang)
            y = ring_r * math.sin(ang)

            # High-res UV sphere showcasing the PBR texture pack
            sbm = bmesh.new()
            bmesh.ops.create_uvsphere(sbm, u_segments=segs, v_segments=rings, radius=ball_r)
            self.compiler._finalize_part_bm(sbm, 0, 0.0, uv_mode="spherical", uv_scale=uv_s)

            # Equatorial titanium bevel trim ring + supporting alloy puck
            band_bm = self.compiler._make_torus_part(
                ball_r, band_tube, int(self.prim["forty_eight"]), int(self.prim["twelve"]),
                (0.0, 0.0, 0.0), (float(self.prim["twenty_four"]), 0.0, math.degrees(ang)), 1
            )
            puck_bm = self.compiler._make_cylinder_part(
                puck_r, puck_r * float(self.ratios["backpack_height_factor"]), puck_h,
                puck_sides, (0.0, 0.0, -(ball_z - puck_h * self.half)), (0.0, 0.0, 0.0), 2,
                float(self.grid.assets_cfg["uv_island_margin"]),
            )
            sphere_mat = self.mat_lib.get_material(
                str(mspec["id"]),
                uv_scale=1.0,
                emissive_multiplier=float(self.prim["emissive_boost_hero"]),
                variant_suffix="ball",
            )
            obj = self.compiler._merge_parts_into_object(
                f"ShaderBall_{mspec['id']}", [sbm, band_bm, puck_bm], [sphere_mat, band_mat, puck_mat], col
            )
            obj.location = Vector((x, y, ball_z))

    def _place_hero_assets(self, col: bpy.types.Collection) -> List[Tuple[bpy.types.Object, Dict[str, Any]]]:
        ped_r = float(self.sc["pedestal_radius"])
        ped_h = float(self.sc["pedestal_height"])
        dais_h = float(self.sc["dais_inner_height"])
        ped_mat = self.mat_lib.get_material("brushed_titanium_hull", uv_scale=self.two, variant_suffix="ped")
        ped_glow = self.mat_lib.get_material(
            "neon_circuit_floor",
            uv_scale=self.two,
            emissive_multiplier=float(self.prim["emissive_boost_ring"]),
            variant_suffix="ped_glow",
        )
        placed: List[Tuple[bpy.types.Object, Dict[str, Any]]] = []

        for spec in self.grid.assets_cfg["assets"]:
            pl = spec["showcase_placement"]
            ang = math.radians(float(pl["orbit_angle_deg"]))
            rad = float(pl["orbit_radius"])
            px = rad * math.cos(ang)
            py = rad * math.sin(ang)

            # Illuminated hero pedestal
            ped_parts = [
                self.compiler._make_cylinder_part(
                    ped_r, ped_r * float(self.ratios["backpack_height_factor"]), ped_h,
                    int(self.ratios["puck_sides"]), (0.0, 0.0, dais_h + ped_h * self.half), (0.0, 0.0, 0.0), 0,
                    float(self.grid.assets_cfg["uv_island_margin"]),
                ),
                self.compiler._make_torus_part(
                    ped_r, float(self.sc["pedestal_glow_tube"]),
                    int(self.prim["forty_eight"]), int(self.prim["twelve"]),
                    (0.0, 0.0, dais_h + ped_h), (0.0, 0.0, 0.0), 1,
                ),
            ]
            ped_obj = self.compiler._merge_parts_into_object(
                f"Pedestal_{spec['id']}", ped_parts, [ped_mat, ped_glow], col
            )
            ped_obj.location = Vector((px, py, 0.0))

            aid = str(spec["id"])
            if aid == "interceptor_craft":
                hero = self.compiler.compile_interceptor_craft(spec, col)
            elif aid == "sentinel_mech":
                hero = self.compiler.compile_sentinel_mech(spec, col)
            elif aid == "obsidian_portal_gate":
                hero = self.compiler.compile_obsidian_portal_gate(spec, col)
            elif aid == "aether_reactor_core":
                hero, _ = self.compiler.compile_aether_reactor_core(spec, col)
            else:
                continue

            sc_val = float(pl["scale"])
            hero.scale = Vector((sc_val, sc_val, sc_val))
            base_z = float(pl["z_elevation"]) + ped_h
            hero.location = Vector((px, py, base_z))
            base_yaw = math.radians(float(pl["orbit_angle_deg"]) + float(pl["yaw_offset_deg"]))
            hero.rotation_euler = Euler(
                (math.radians(float(pl["pitch_deg"])), math.radians(float(pl["roll_deg"])), base_yaw),
                "XYZ",
            )
            placed.append((hero, {"base_z": base_z, "base_yaw": base_yaw, "id": aid}))
        return placed

    def _configure_camera(self, col: bpy.types.Collection) -> bpy.types.Object:
        cam_data = bpy.data.cameras.new("ShowcaseCamera")
        cam_data.sensor_width = float(self.ratios["camera_sensor_width_mm"])
        cam_data.angle = math.radians(float(self.rc["camera_fov_deg"]))
        cam_data.clip_start = float(self.rc["camera_clip_start"])
        cam_data.clip_end = float(self.rc["camera_clip_end"])
        cam_obj = bpy.data.objects.new("ShowcaseCamera", cam_data)
        col.objects.link(cam_obj)
        bpy.context.scene.camera = cam_obj
        return cam_obj

    def _configure_cycles_optix(self) -> None:
        scene = bpy.context.scene
        scene.render.engine = str(self.rc["still_engine"])
        if scene.render.engine == "CYCLES":
            prefs = bpy.context.preferences.addons["cycles"].preferences
            backend = str(self.rc["still_cycles_backend"])
            prefs.compute_device_type = backend
            prefs.get_devices()
            for dev in prefs.devices:
                dev.use = dev.type == backend
            scene.cycles.device = "GPU"
            scene.cycles.samples = int(self.rc["still_samples"])
            scene.cycles.use_denoising = True
            scene.cycles.denoiser = backend
            scene.cycles.use_adaptive_sampling = True
            scene.cycles.max_bounces = int(self.rc["still_max_bounces"])

    def _configure_eevee_next(self) -> None:
        scene = bpy.context.scene
        scene.render.engine = str(self.rc["turntable_engine"])
        if scene.render.engine == "BLENDER_EEVEE_NEXT":
            scene.eevee.taa_render_samples = int(self.rc["turntable_samples"])
            scene.eevee.use_raytracing = bool(self.rc["eevee_use_raytracing"])
        else:
            self._configure_cycles_optix()
            scene.cycles.samples = int(self.rc["turntable_samples"])

    def _encode_videos(self, frames_dir: Path, audio_wav: Path) -> Dict[str, Any]:
        ffmpeg = str(self.grid.paths["ffmpeg_bin"])
        ffprobe = str(self.grid.paths["ffprobe_bin"])
        fps = int(self.rc["video_fps"])
        ff = self.grid.ffmpeg_cfg

        out_16x9 = self.grid.root_dir / self.grid.paths["video_16x9_rel"]
        out_9x16 = self.grid.root_dir / self.grid.paths["video_9x16_rel"]
        out_16x9.parent.mkdir(parents=True, exist_ok=True)
        out_9x16.parent.mkdir(parents=True, exist_ok=True)

        frame_pattern = str(frames_dir / "frame_%04d.jpg")

        cmd_16x9 = [
            ffmpeg,
            "-y",
            "-framerate",
            str(fps),
            "-i",
            frame_pattern,
            "-i",
            str(audio_wav),
            "-c:v",
            str(ff["video_codec"]),
            "-preset",
            str(ff["preset"]),
            "-crf",
            str(ff["crf"]),
            "-pix_fmt",
            str(ff["pixel_format"]),
            "-c:a",
            str(ff["audio_codec"]),
            "-b:a",
            str(ff["audio_bitrate"]),
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_16x9),
        ]
        subprocess.run(cmd_16x9, check=True)

        vw = int(ff["vertical_width"])
        vh = int(ff["vertical_height"])
        blur_s = int(ff["vertical_bg_blur_sigma"])
        bg_bright = float(ff["vertical_bg_brightness"])
        fg_w = int(ff["vertical_fg_scale_width"])
        crop_ar = float(ff["vertical_fg_crop_aspect_ratio"])
        # Dual-layer vertical reel: moody blurred dark studio background + crisp center-cropped showcase
        filter_9x16 = (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={vw}:{vh}:force_original_aspect_ratio=increase,"
            f"crop={vw}:{vh},gblur=sigma={blur_s},eq=brightness={bg_bright}[bgb];"
            f"[fg]crop=min(iw\\,ih*{crop_ar:.3f}):ih,scale={fg_w}:-2:flags=lanczos[fgc];"
            f"[bgb][fgc]overlay=(W-w)/2:(H-h)/2[vout]"
        )
        cmd_9x16 = [
            ffmpeg,
            "-y",
            "-i",
            str(out_16x9),
            "-filter_complex",
            filter_9x16,
            "-map",
            "[vout]",
            "-map",
            "0:a",
            "-c:v",
            str(ff["video_codec"]),
            "-preset",
            str(ff["preset"]),
            "-crf",
            str(ff["vertical_crf"]),
            "-pix_fmt",
            str(ff["pixel_format"]),
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(out_9x16),
        ]
        subprocess.run(cmd_9x16, check=True)

        def probe(p: Path) -> Dict[str, Any]:
            res = subprocess.run(
                [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(p)],
                check=True,
                capture_output=True,
                text=True,
            )
            info = json.loads(res.stdout)
            return {
                "path": str(p),
                "bytes": p.stat().st_size,
                "duration_sec": float(info["format"]["duration"]),
                "streams": [
                    {
                        "codec_type": s.get("codec_type"),
                        "codec_name": s.get("codec_name"),
                        "width": s.get("width"),
                        "height": s.get("height"),
                        "sample_rate": s.get("sample_rate"),
                    }
                    for s in info.get("streams", [])
                ],
            }

        return {"video_16x9": probe(out_16x9), "video_9x16": probe(out_9x16)}

    def execute(self) -> Dict[str, Any]:
        t_start = time.time()
        self._clear_scene()
        # Reset caches after factory clear
        self.mat_lib.cache.clear()
        self.mat_lib.image_cache.clear()

        # Phase 1: Compile & export all 4 individual game-ready GLB models
        glb_manifest = self.compiler.build_and_export_all_glbs()

        # Phase 2: Build the dark-studio 360-degree PBR showcase scene
        stage_col = bpy.data.collections.new("StudioShowcase")
        bpy.context.scene.collection.children.link(stage_col)
        self._setup_world_and_lighting(stage_col)
        self._setup_compositor_and_color()
        self._build_stage_architecture(stage_col)
        self._build_shader_balls_ring(stage_col)
        placed_heroes = self._place_hero_assets(stage_col)
        cam_obj = self._configure_camera(stage_col)

        scene = bpy.context.scene
        scene.render.resolution_x = int(self.rc["video_width"])
        scene.render.resolution_y = int(self.rc["video_height"])
        scene.render.resolution_percentage = int(float(self.prim["sixty_four"]) + float(self.prim["thirty_two"]) + float(self.prim["four"]))
        scene.render.fps = int(self.rc["video_fps"])

        # Phase 3: Render 2 high-craft path-traced Cycles OPTIX hero PNG stills
        self._configure_cycles_optix()
        scene.render.image_settings.file_format = str(self.rc["still_image_format"])
        scene.render.image_settings.compression = int(self.rc["still_png_compression"])
        still_outputs: List[Dict[str, Any]] = []
        t_stills = time.time()
        for view in self.rc["still_views"]:
            out_still = self.grid.root_dir / self.grid.paths[str(view["output_key"])]
            out_still.parent.mkdir(parents=True, exist_ok=True)
            ang = math.radians(float(view["orbit_angle_deg"]))
            dist = float(view["distance"])
            cam_obj.data.angle = math.radians(float(view["fov_deg"]))
            cam_obj.location = Vector((dist * math.cos(ang), dist * math.sin(ang), float(view["elevation_z"])))
            self._aim_object_at(cam_obj, Vector([float(v) for v in view["target"]]))
            scene.render.filepath = str(out_still)
            st0 = time.time()
            bpy.ops.render.render(write_still=True)
            still_outputs.append(
                {
                    "path": str(out_still),
                    "bytes": out_still.stat().st_size,
                    "render_sec": round(time.time() - st0, 2),
                }
            )
            print(f"[STILL] {out_still.name} ({out_still.stat().st_size} bytes) in {time.time()-st0:.2f}s")
        stills_elapsed = round(time.time() - t_stills, 2)

        # Phase 4: Render 360-frame turntable animation with EEVEE Next + Raytracing
        temp_dir = Path(str(self.grid.paths["temp_work_dir"]))
        frames_dir = temp_dir / "frames"
        if frames_dir.exists():
            shutil.rmtree(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)

        self._configure_eevee_next()
        scene.render.image_settings.file_format = str(self.rc["frame_image_format"])
        scene.render.image_settings.quality = int(self.rc["frame_jpeg_quality"])
        cam_obj.data.angle = math.radians(float(self.rc["camera_fov_deg"]))

        total_frames = int(self.rc["turntable_frames"])
        orbit_r = float(self.rc["camera_orbit_radius"])
        base_z = float(self.rc["camera_base_z"])
        z_amp = float(self.rc["camera_z_wave_amp"])
        target_vec = Vector((0.0, 0.0, float(self.rc["camera_target_z"])))
        two_pi = float(self.grid.cell["texture_synthesis"]["two_pi"])
        bob_amp = float(self.sc["asset_bob_amp"])
        spin_rad = math.radians(float(self.sc["asset_spin_deg_per_loop"]))

        # Track camera smoothly to stage center empty and keyframe all frames so GPU stays warm
        target_empty = bpy.data.objects.new("CameraTarget", None)
        target_empty.location = target_vec
        stage_col.objects.link(target_empty)
        track = cam_obj.constraints.new(type="TRACK_TO")
        track.target = target_empty
        track.track_axis = "TRACK_NEGATIVE_Z"
        track.up_axis = "UP_Y"

        for f_idx in range(total_frames):
            frame_num = f_idx + 1
            phase = float(f_idx) / float(total_frames)
            theta = two_pi * phase
            cam_obj.location = Vector(
                (orbit_r * math.cos(theta), orbit_r * math.sin(theta), base_z + z_amp * math.sin(theta * self.two))
            )
            cam_obj.keyframe_insert(data_path="location", frame=frame_num)

            for hero_obj, meta in placed_heroes:
                if meta["id"] == "interceptor_craft":
                    hero_obj.location.z = float(meta["base_z"]) + bob_amp * math.sin(theta * float(self.prim["three"]))
                    hero_obj.keyframe_insert(data_path="location", frame=frame_num)
                elif meta["id"] == "aether_reactor_core":
                    hero_obj.rotation_euler.z = float(meta["base_yaw"]) + spin_rad * phase
                    hero_obj.location.z = float(meta["base_z"]) + bob_amp * self.half * math.cos(theta * self.two)
                    hero_obj.keyframe_insert(data_path="rotation_euler", frame=frame_num)
                    hero_obj.keyframe_insert(data_path="location", frame=frame_num)

        scene.frame_start = 1
        scene.frame_end = total_frames
        scene.frame_step = 1
        scene.render.filepath = str(frames_dir / "frame_")
        scene.render.use_file_extension = True

        t_anim = time.time()
        bpy.ops.render.render(animation=True)
        anim_elapsed = round(time.time() - t_anim, 2)
        print(
            f"[TURNTABLE] Rendered {total_frames} frames in {anim_elapsed:.2f}s "
            f"({float(total_frames) / max(anim_elapsed, float(self.prim['epsilon'])):.2f} fps)"
        )

        # Phase 5: Synthesize ambient synthwave stereo audio and encode 16:9 + 9:16 MP4s
        audio_wav = temp_dir / "synthwave_showcase.wav"
        duration_sec = float(self.rc["turntable_duration_sec"])
        audio_compiler = SynthwaveAudioCompiler(self.grid)
        audio_compiler.write_wav(audio_wav, duration_sec)
        video_stats = self._encode_videos(frames_dir, audio_wav)

        # Clean temporary frame sequence to conserve tmpfs
        shutil.rmtree(temp_dir, ignore_errors=True)

        summary = {
            "total_pipeline_sec": round(time.time() - t_start, 2),
            "stills_render_sec": stills_elapsed,
            "turntable_render_sec": anim_elapsed,
            "turntable_avg_sec_per_frame": round(anim_elapsed / max(float(total_frames), 1.0), 3),
            "glb_manifest": glb_manifest,
            "stills": still_outputs,
            "videos": video_stats,
        }
        print("[FORGE_SUMMARY_JSON]", json.dumps(summary))
        return summary


def main() -> None:
    default_grid = Path(__file__).resolve().parent.parent / "config" / "texture_forge_grid.json"
    grid = ForgeGridLoader(default_grid)
    mat_lib = PbrMaterialLibrary(grid)
    compiler = AssetGeometryCompiler(grid, mat_lib)
    pipeline = TurntableRenderPipeline(grid, mat_lib, compiler)
    pipeline.execute()


if __name__ == "__main__":
    main()
