#!/usr/bin/env python3
"""
=============================================================================
VRM 3D Avatar Rendering Engine & Modular Framework (vrm_viewer.py)
=============================================================================
A decoupled, extensible Python module for loading and rendering VRM 1.0 / 0.x
avatars and VRMA animations using OpenGL 3.3+ and GLFW, designed to integrate
directly into any application's render loop (live2d-py style) or be customized
at runtime without modifying library internals.

Quick Start:
  >>> import vrm_viewer as vrm
  >>> vrm.glInit()
  >>> model = vrm.Model("Somalyvia.vrm")
  >>> model.Resize(width, height)
  >>> model.SetOutline(enabled=True, width=0.0025)
  >>> model.SetExpression("happy", 0.8)
  >>> # In your main render loop:
  >>> model.Drag(cursor_x, cursor_y)
  >>> model.Update(dt)
  >>> model.Draw()
=============================================================================
"""

from __future__ import annotations

import os
import sys
import math
import time
import json
import io
import base64
import struct
import ctypes
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

try:
	from OpenGL import GL
	from OpenGL.GL.shaders import compileProgram, compileShader
except ImportError:
	GL = None
	compileProgram = compileShader = None


# =============================================================================
# 1. REGISTRY, CONSTANTS & GLOBALS
# =============================================================================

VRM_CACHE: Dict[str, Dict[str, Any]] = {}
VRMA_CACHE: Dict[str, Dict[str, Any]] = {}
_ACTIVE_VRM_MODEL: Optional["VRMModel"] = None
_GLOBAL_HEAD_FOLLOWING: bool = True

MAX_MORPH_TARGETS: int = 64
MORPH_TEX_WIDTH: int = 1024

# Cross-version aliases between VRM 0.x and VRM 1.0 expression preset names
_EXPRESSION_ALIASES: Dict[str, Tuple[str, ...]] = {
	"happy": ("happy", "joy"),
	"joy": ("happy", "joy"),
	"angry": ("angry",),
	"sad": ("sad", "sorrow"),
	"sorrow": ("sad", "sorrow"),
	"relaxed": ("relaxed", "fun"),
	"fun": ("relaxed", "fun"),
	"surprised": ("surprised", "surprise"),
	"surprise": ("surprised", "surprise"),
	"neutral": ("neutral",),
	"aa": ("aa", "a"),
	"a": ("aa", "a"),
	"ih": ("ih", "i"),
	"i": ("ih", "i"),
	"ou": ("ou", "u"),
	"u": ("ou", "u"),
	"ee": ("ee", "e"),
	"e": ("ee", "e"),
	"oh": ("oh", "o"),
	"o": ("oh", "o"),
	"blink": ("blink",),
	"blinkleft": ("blinkleft", "blink_l"),
	"blink_l": ("blinkleft", "blink_l"),
	"blinkright": ("blinkright", "blink_r"),
	"blink_r": ("blinkright", "blink_r"),
	"lookup": ("lookup",),
	"lookdown": ("lookdown",),
	"lookleft": ("lookleft",),
	"lookright": ("lookright",),
}


def get_active_vrm_model() -> Optional["VRMModel"]:
	return _ACTIVE_VRM_MODEL


def set_active_vrm_model(model: Optional["VRMModel"]):
	global _ACTIVE_VRM_MODEL
	_ACTIVE_VRM_MODEL = model


def _try(fn, *a, **kw):
	try:
		return fn(*a, **kw)
	except Exception:
		return None


# =============================================================================
# 2. 3D MATH & QUATERNION UTILITIES
# =============================================================================

_QID = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


class Quat:
	@staticmethod
	def norm(q: np.ndarray) -> np.ndarray:
		n = float(np.linalg.norm(q))
		return (q / n).astype(np.float32) if n >= 1e-6 else _QID.copy()

	@staticmethod
	def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
		x1, y1, z1, w1 = a
		x2, y2, z2, w2 = b
		return np.array([
			w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
			w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
			w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
			w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
		], dtype=np.float32)

	@staticmethod
	def conj(q: np.ndarray) -> np.ndarray:
		return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float32)

	@staticmethod
	def rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
		return Quat.mul(
			Quat.mul(q, np.array([v[0], v[1], v[2], 0.0], dtype=np.float32)),
			Quat.conj(q)
		)[:3]

	@staticmethod
	def euler(yaw: float, pitch: float, roll: float = 0.0) -> np.ndarray:
		cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
		cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
		cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
		return np.array([
			cy * sp * cr + sy * cp * sr,
			sy * cp * cr - cy * sp * sr,
			cy * cp * sr - sy * sp * cr,
			cy * cp * cr + sy * sp * sr
		], dtype=np.float32)

	@staticmethod
	def from_axis_angle(axis: Sequence[float], angle_rad: float) -> np.ndarray:
		ax = np.asarray(axis, dtype=np.float32)
		n = float(np.linalg.norm(ax))
		if n < 1e-6:
			return _QID.copy()
		ax /= n
		s = math.sin(angle_rad * 0.5)
		c = math.cos(angle_rad * 0.5)
		return np.array([ax[0] * s, ax[1] * s, ax[2] * s, c], dtype=np.float32)

	@staticmethod
	def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
		q0, q1 = Quat.norm(q0), Quat.norm(q1)
		dot = float(np.dot(q0, q1))
		if dot < 0.0:
			q1, dot = -q1, -dot
		if dot > 0.9995:
			return Quat.norm(q0 + t * (q1 - q0))
		th0 = np.arccos(np.clip(dot, -1.0, 1.0))
		s0 = np.sin(th0)
		th = th0 * t
		return Quat.norm((np.cos(th) - dot * np.sin(th) / s0) * q0 + (np.sin(th) / s0) * q1)

	@staticmethod
	def from_mat3(R: np.ndarray) -> np.ndarray:
		tr = float(np.trace(R))
		if tr > 0.0:
			s = math.sqrt(tr + 1.0) * 2.0
			q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
		elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
			s = math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) * 2.0
			q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
		elif R[1, 1] > R[2, 2]:
			s = math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2])) * 2.0
			q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
		else:
			s = math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1])) * 2.0
			q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
		return Quat.norm(np.array(q, dtype=np.float32))


# =============================================================================
# 3. GLTF / GLB / VRM PARSER
# =============================================================================

class VrmParser:
	@staticmethod
	def read_glb_bytes(raw_bytes: bytes, source_label: str = "<memory>") -> Tuple[Dict[str, Any], bytes]:
		if len(raw_bytes) < 12 or struct.unpack("<III", raw_bytes[:12])[0] != 0x46546C67:
			raise ValueError(f"Invalid GLB/VRM magic header in: {source_label}")
		data, blob = None, b""
		offset = 12
		total_len = len(raw_bytes)
		while offset + 8 <= total_len:
			clen, ctype = struct.unpack("<II", raw_bytes[offset:offset + 8])
			offset += 8
			cbytes = raw_bytes[offset:offset + clen]
			offset += clen
			if ctype == 0x4E4F534A:
				data = json.loads(cbytes.decode("utf-8"))
			elif ctype == 0x004E4942:
				blob = cbytes
		if data is None:
			raise ValueError(f"Missing JSON chunk in GLB/VRM: {source_label}")
		return data, blob

	@staticmethod
	def read_glb(filepath: str) -> Tuple[Dict[str, Any], bytes]:
		with open(filepath, "rb") as f:
			return VrmParser.read_glb_bytes(f.read(), source_label=filepath)

	@staticmethod
	def accessor_data(gltf: Dict[str, Any], blob: bytes, acc_idx: int) -> np.ndarray:
		acc = gltf["accessors"][acc_idx]
		count = acc["count"]
		cmap = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
		tcnt = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
		ctype, dtype, comps = acc["componentType"], cmap[acc["componentType"]], tcnt[acc["type"]]

		def read_bv(bv_i, boff, n, dt, cp):
			bv = gltf["bufferViews"][bv_i]
			off = bv.get("byteOffset", 0) + boff
			isz = np.dtype(dt).itemsize * cp
			st = bv.get("byteStride", isz)
			if st == isz:
				return np.frombuffer(blob, dtype=dt, count=n * cp, offset=off).reshape((n, cp)).copy()
			arr = np.empty((n, cp), dtype=dt)
			for i in range(n):
				arr[i] = np.frombuffer(blob, dtype=dt, count=cp, offset=off + i * st)
			return arr

		out = (
			read_bv(acc["bufferView"], acc.get("byteOffset", 0), count, dtype, comps)
			if "bufferView" in acc
			else np.zeros((count, comps), dtype=dtype)
		)
		if "sparse" in acc and acc["sparse"]["count"] > 0:
			sp = acc["sparse"]
			idx = read_bv(
				sp["indices"]["bufferView"],
				sp["indices"].get("byteOffset", 0),
				sp["count"],
				cmap[sp["indices"]["componentType"]],
				1
			).ravel()
			out[idx] = read_bv(
				sp["values"]["bufferView"],
				sp["values"].get("byteOffset", 0),
				sp["count"],
				dtype,
				comps
			)
		if acc.get("normalized", False) and ctype in (5120, 5121, 5122, 5123):
			out = out.astype(np.float32) / {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}[ctype]
			if ctype in (5120, 5122):
				out = np.maximum(out, -1.0)
		if acc["type"] == "MAT4":
			return out.reshape((count, 4, 4)).transpose(0, 2, 1).copy()
		return out if comps > 1 else out.ravel()

	@staticmethod
	def bone_map(gltf: Dict[str, Any]) -> Dict[str, int]:
		exts = gltf.get("extensions", {})
		for key in ("VRMC_vrm_animation", "VRMC_vrm"):
			if key in exts:
				return {
					k: v["node"]
					for k, v in exts[key].get("humanoid", {}).get("humanBones", {}).items()
					if "node" in v
				}
		if "VRM" in exts:
			return {
				e["bone"]: e["node"]
				for e in exts["VRM"].get("humanoid", {}).get("humanBones", [])
				if "bone" in e and "node" in e
			}
		return {}

	@staticmethod
	def trs_to_mat4(t: np.ndarray, q: np.ndarray, s: np.ndarray) -> np.ndarray:
		x, y, z, w = q
		xx, yy, zz = x * x, y * y, z * z
		xy, xz, yz = x * y, x * z, y * z
		wx, wy, wz = w * x, w * y, w * z
		sx, sy, sz = s
		return np.array([
			[(1.0 - 2.0 * (yy + zz)) * sx, 2.0 * (xy - wz) * sy, 2.0 * (xz + wy) * sz, t[0]],
			[2.0 * (xy + wz) * sx, (1.0 - 2.0 * (xx + zz)) * sy, 2.0 * (yz - wx) * sz, t[1]],
			[2.0 * (xz - wy) * sx, 2.0 * (yz + wx) * sz, (1.0 - 2.0 * (xx + yy)) * sz, t[2]],
			[0.0, 0.0, 0.0, 1.0]
		], dtype=np.float32)

	@staticmethod
	def node_trs(node: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
		if "matrix" in node:
			m = np.array(node["matrix"], dtype=np.float32).reshape((4, 4)).T
			M = m[:3, :3]
			s = np.linalg.norm(M, axis=0).astype(np.float32)
			if np.linalg.det(M) < 0:
				s[0] = -s[0]
			R = np.column_stack([
				M[:, i] / s[i] if abs(s[i]) > 1e-6 else np.eye(3, dtype=np.float32)[:, i]
				for i in range(3)
			])
			return m[:3, 3].copy(), Quat.from_mat3(R), s
		return (
			np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float32),
			Quat.norm(np.array(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float32)),
			np.array(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float32)
		)

	@staticmethod
	def compute_rest_transforms(nodes: List[Dict[str, Any]], parent: List[int], base_t, base_r, base_s):
		n = len(nodes)
		gr, gm = [None] * n, [None] * n

		def get_r(i):
			if gr[i] is None:
				p = parent[i]
				gr[i] = Quat.norm(Quat.mul(get_r(p), base_r[i]) if p >= 0 else base_r[i].copy())
			return gr[i]

		def get_m(i):
			if gm[i] is None:
				p = parent[i]
				lm = VrmParser.trs_to_mat4(base_t[i], base_r[i], base_s[i])
				gm[i] = get_m(p) @ lm if p >= 0 else lm
			return gm[i]

		for i in range(n):
			get_r(i)
			get_m(i)
		return gr, [m[:3, 3].copy() for m in gm]


# =============================================================================
# 4. GLSL SHADER MANAGER
# =============================================================================

DEFAULT_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in uvec4 in_joints;
layout(location = 4) in vec4 in_weights;

uniform mat4 u_mvp;
uniform mat4 u_model;
uniform mat4 u_node_mat;
uniform samplerBuffer u_bone_tex;
uniform sampler2D u_bone_tex_2d;
uniform int u_num_bones;
uniform int u_has_skin;
uniform int u_use_bone_tex_2d;
uniform int u_is_outline;
uniform float u_outline_width;

uniform sampler2D u_morph_tex;
uniform int u_num_morphs;
uniform int u_morph_tex_width;
uniform float u_morph_weights[64];

out vec3 v_normal;
out vec2 v_uv;
out vec3 v_world_pos;

mat4 get_bone_matrix(uint idx) {
	int i = int(idx);
	if (i < 0 || i >= u_num_bones) return mat4(1.0);
	if (u_use_bone_tex_2d == 1) {
		return mat4(
			texelFetch(u_bone_tex_2d, ivec2(0, i), 0),
			texelFetch(u_bone_tex_2d, ivec2(1, i), 0),
			texelFetch(u_bone_tex_2d, ivec2(2, i), 0),
			texelFetch(u_bone_tex_2d, ivec2(3, i), 0)
		);
	}
	int b = i * 4;
	return mat4(
		texelFetch(u_bone_tex, b),
		texelFetch(u_bone_tex, b + 1),
		texelFetch(u_bone_tex, b + 2),
		texelFetch(u_bone_tex, b + 3)
	);
}

vec3 get_morph_delta(int vertex_id, int morph_idx) {
	int linear_idx = vertex_id * u_num_morphs + morph_idx;
	int tx = linear_idx % u_morph_tex_width;
	int ty = linear_idx / u_morph_tex_width;
	return texelFetch(u_morph_tex, ivec2(tx, ty), 0).xyz;
}

void main() {
	vec3 morph_offset = vec3(0.0);
	for (int m = 0; m < u_num_morphs; ++m) {
		float w = u_morph_weights[m];
		if (abs(w) > 1e-4) {
			morph_offset += get_morph_delta(gl_VertexID, m) * w;
		}
	}

	float nlen = length(in_normal);
	vec3 safe_norm = (nlen > 1e-5) ? (in_normal / nlen) : vec3(0.0, 0.0, 1.0);
	vec3 extrude = (u_is_outline == 1) ? (safe_norm * u_outline_width) : vec3(0.0);

	vec4 pos = vec4(in_position + morph_offset + extrude, 1.0);
	vec3 norm = in_normal;

	if (u_has_skin == 1) {
		if (dot(in_weights, vec4(1.0)) > 1e-4) {
			mat4 sm = in_weights.x * get_bone_matrix(in_joints.x)
					+ in_weights.y * get_bone_matrix(in_joints.y)
					+ in_weights.z * get_bone_matrix(in_joints.z)
					+ in_weights.w * get_bone_matrix(in_joints.w);
			pos = sm * pos;
			norm = mat3(sm) * norm;
		}
	} else {
		pos = u_node_mat * pos;
		norm = mat3(u_node_mat) * norm;
	}

	gl_Position = u_mvp * pos;
	v_world_pos = (u_model * pos).xyz;
	v_normal = mat3(u_model) * norm;
	v_uv = in_uv;
}
"""

DEFAULT_FRAGMENT_SHADER = """
#version 330 core
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_world_pos;

uniform sampler2D u_tex;
uniform int u_has_tex;
uniform int u_alpha_mode;
uniform int u_is_outline;
uniform vec4 u_base_color;
uniform float u_alpha_cutoff;

// Configurable toon lighting & outline uniforms
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_ambient_color;
uniform vec3 u_shadow_tint;
uniform float u_shadow_threshold;
uniform float u_shadow_softness;
uniform vec3 u_rim_color;
uniform float u_rim_strength;
uniform float u_rim_power;
uniform vec3 u_outline_color;
uniform int u_outline_tint_albedo;

out vec4 f_color;

void main() {
	vec4 albedo = ((u_has_tex == 1) ? texture(u_tex, v_uv) : vec4(1.0)) * u_base_color;

	if (u_alpha_mode == 0) {
		albedo.a = 1.0;
	} else if (u_alpha_mode == 1) {
		if (albedo.a < u_alpha_cutoff) discard;
		albedo.a = 1.0;
	} else if (albedo.a < 0.01) {
		discard;
	}

	if (u_is_outline == 1) {
		vec3 out_rgb = (u_outline_tint_albedo == 1) ? (albedo.rgb * u_outline_color) : u_outline_color;
		f_color = vec4(out_rgb, albedo.a);
		return;
	}

	float ln = length(v_normal);
	vec3 n = (ln > 1e-5) ? (v_normal / ln) : vec3(0.0, 0.0, 1.0);
	float ldir_len = length(u_light_dir);
	vec3 ldir = (ldir_len > 1e-5) ? (u_light_dir / ldir_len) : normalize(vec3(0.4, 0.8, 1.0));

	float ndl = dot(n, ldir);
	float half_soft = max(0.001, u_shadow_softness);
	float toon = smoothstep(u_shadow_threshold - half_soft, u_shadow_threshold + half_soft, ndl);

	vec3 lit_color = albedo.rgb * mix(u_shadow_tint, u_light_color, toon) + albedo.rgb * u_ambient_color;
	float rim = pow(1.0 - max(dot(n, vec3(0.0, 0.0, 1.0)), 0.0), max(0.1, u_rim_power))
			  * smoothstep(-0.2, 0.4, ndl);
	vec3 final_rgb = lit_color + u_rim_color * rim * u_rim_strength;

	f_color = vec4(final_rgb, albedo.a);
}
"""

# Backward-compatible module-level shader strings
VERTEX_SHADER = DEFAULT_VERTEX_SHADER
FRAGMENT_SHADER = DEFAULT_FRAGMENT_SHADER


class VrmShaderManager:
	BUILTIN_UNIFORM_NAMES = (
		"u_mvp", "u_model", "u_node_mat", "u_bone_tex", "u_bone_tex_2d", "u_num_bones",
		"u_has_skin", "u_use_bone_tex_2d", "u_mouth_weight", "u_blink_weight",
		"u_tex", "u_has_tex", "u_base_color", "u_alpha_mode", "u_alpha_cutoff",
		"u_is_outline", "u_outline_width", "u_outline_color", "u_outline_tint_albedo",
		"u_morph_tex", "u_num_morphs", "u_morph_tex_width", "u_morph_weights",
		"u_light_dir", "u_light_color", "u_ambient_color", "u_shadow_tint",
		"u_shadow_threshold", "u_shadow_softness", "u_rim_color", "u_rim_strength",
		"u_rim_power", "u_time", "u_resolution"
	)
	UNIFORM_NAMES = BUILTIN_UNIFORM_NAMES

	def __init__(self, vertex_src: Optional[str] = None, fragment_src: Optional[str] = None):
		self.program: Optional[int] = None
		self.vertex_src: str = vertex_src if vertex_src is not None else VERTEX_SHADER
		self.fragment_src: str = fragment_src if fragment_src is not None else FRAGMENT_SHADER
		self.uniforms: Dict[str, int] = {}
		self._custom_loc_cache: Dict[str, int] = {}

	def compile(self, vertex_src: Optional[str] = None, fragment_src: Optional[str] = None) -> int:
		if compileProgram is None or GL is None:
			raise RuntimeError("PyOpenGL is not available")
		v_src = vertex_src if vertex_src is not None else self.vertex_src
		f_src = fragment_src if fragment_src is not None else self.fragment_src

		# Compile atomically so a failed recompile does not destroy an active valid program
		new_prog = compileProgram(
			compileShader(v_src, GL.GL_VERTEX_SHADER),
			compileShader(f_src, GL.GL_FRAGMENT_SHADER)
		)
		if self.program:
			_try(GL.glDeleteProgram, self.program)

		self.program = new_prog
		self.vertex_src = v_src
		self.fragment_src = f_src
		self.uniforms = {n: GL.glGetUniformLocation(self.program, n) for n in self.BUILTIN_UNIFORM_NAMES}
		self._custom_loc_cache.clear()
		return self.program

	def compile_from_files(self, vertex_path: Optional[str] = None, fragment_path: Optional[str] = None) -> int:
		v_src = None
		f_src = None
		if vertex_path is not None:
			with open(vertex_path, "r", encoding="utf-8") as vf:
				v_src = vf.read()
		if fragment_path is not None:
			with open(fragment_path, "r", encoding="utf-8") as ff:
				f_src = ff.read()
		return self.compile(vertex_src=v_src, fragment_src=f_src)

	def get_uniform_location(self, name: str) -> int:
		if name in self.uniforms:
			return self.uniforms[name]
		if name in self._custom_loc_cache:
			return self._custom_loc_cache[name]
		if self.program is None or GL is None:
			return -1
		loc = GL.glGetUniformLocation(self.program, name)
		self._custom_loc_cache[name] = loc
		return loc

	def release(self):
		if self.program and GL is not None:
			_try(GL.glDeleteProgram, self.program)
		self.program = None
		self.uniforms.clear()
		self._custom_loc_cache.clear()


# =============================================================================
# 5. CORE VRM MODEL ENGINE
# =============================================================================

class VRMModel:
	"""
	Core 3D Avatar Model Engine (compatible with live2d.Model API and extended
	with shader injection, lighting/outline controls, full VRM blendshapes,
	bone overrides, 3D LookAt, camera framing, and VRMA playback controls).
	"""

	def __init__(
		self,
		vrm_path: Optional[str] = None,
		vertex_src: Optional[str] = None,
		fragment_src: Optional[str] = None,
	):
		self.current_model_path: Optional[str] = None
		self.is_vrm0: bool = False
		self.num_nodes: int = 0
		self.nodes: List[Dict[str, Any]] = []
		self.parent: List[int] = []
		self.bone_map: Dict[str, int] = {}
		self.base_t: List[np.ndarray] = []
		self.base_r: List[np.ndarray] = []
		self.base_s: List[np.ndarray] = []
		self.rest_gr: List[np.ndarray] = []
		self.rest_gp: List[np.ndarray] = []
		self.skins: List[Any] = []

		self.draw_calls: List[Any] = []
		self._vaos: List[int] = []
		self._vbos: List[int] = []
		self._textures: List[int] = []
		self.bone_buf: int = 0
		self.bone_tex: int = 0
		self._use_bone_tex_2d: bool = False

		# Shader & rendering customization state
		self.shader_mgr: VrmShaderManager = VrmShaderManager(vertex_src=vertex_src, fragment_src=fragment_src)
		self._custom_uniforms: Dict[str, Any] = {}
		self.on_before_draw: Optional[Callable[["VRMModel"], None]] = None
		self.on_after_draw: Optional[Callable[["VRMModel"], None]] = None

		# Toon lighting parameters
		self.light_dir: Tuple[float, float, float] = (0.4, 0.8, 1.0)
		self.light_color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
		self.ambient_color: Tuple[float, float, float] = (0.0, 0.0, 0.0)
		self.shadow_tint: Tuple[float, float, float] = (0.58, 0.42, 0.78)
		self.shadow_threshold: float = 0.05
		self.shadow_softness: float = 0.15
		self.rim_color: Tuple[float, float, float] = (0.32, 0.14, 0.52)
		self.rim_strength: float = 0.25
		self.rim_power: float = 4.0

		# Toon outline parameters
		self.outline_enabled: bool = False
		self.outline_width: float = 0.0025
		self.outline_color: Tuple[float, float, float] = (0.22, 0.14, 0.32)
		self.outline_tint_albedo: bool = True

		# Multi-expression / blendshape state
		self._expressions: Dict[str, Dict[str, Any]] = {}
		self._expr_canonical: Dict[str, str] = {}
		self._expr_weights: Dict[str, float] = {}
		self._expr_targets: Dict[str, float] = {}
		self._expr_fade_speed: Dict[str, float] = {}
		self._mesh_morph_slots: Dict[int, int] = {}
		self._mesh_morph_weights: Dict[int, np.ndarray] = {}
		self._lip_sync_vowels: Dict[str, float] = {}

		# Animation & clip state
		self.clips: List[Dict[str, Any]] = []
		self.clip_idx: int = 0
		self.clip_elapsed: float = 0.0
		self.blend_duration: float = 0.35
		self.blend_time: float = 0.0
		self.prev_pose: Optional[Any] = None
		self.anim_enabled: bool = True
		self.anim_paused: bool = False
		self.anim_speed: float = 1.0
		self.auto_cycle: bool = False
		self._current_clip_loop: bool = True
		self._return_to_idle_on_end: bool = True
		self.on_clip_end: Optional[Callable[["VRMModel", str], None]] = None

		# Procedural facial & idle animation state
		self.head_following: bool = _GLOBAL_HEAD_FOLLOWING
		self.auto_blink: bool = True
		self.auto_breath: bool = True
		self.breath_intensity: float = 1.0
		self.mouth_weight: float = 0.0
		self.blink_weight: float = 0.0
		self._mouth_target: float = 0.0
		self._speaking_mouth_active: bool = False
		self._speaking_phase: float = 0.0
		self._speaking_blend: float = 0.0
		self._speaking_cycle_sec: float = 0.22

		# Procedural bone overrides & 3D LookAt
		self._bone_rot_overrides: Dict[str, Tuple[np.ndarray, bool]] = {}
		self._bone_trans_overrides: Dict[str, Tuple[np.ndarray, bool]] = {}
		self._look_at_target: Optional[np.ndarray] = None

		self.cur_yaw: float = 0.0
		self.cur_pitch: float = 0.0
		self.target_yaw: float = 0.0
		self.target_pitch: float = 0.0

		# Viewport, model transform & camera state
		self.viewport_w: int = 500
		self.viewport_h: int = 725
		self.scale: float = 3.5
		self.pan_x: float = 0.0
		self.pan_y: float = 0.20
		self.yaw: float = math.radians(-10)
		self.pitch: float = 0.0
		self.yaw_sign: float = 1.0
		self.pitch_sign: float = -1.0

		self._cam_eye: Optional[np.ndarray] = None
		self._cam_target: Optional[np.ndarray] = None
		self._cam_fov: float = 35.0
		self._cam_near: float = 0.05
		self._cam_far: float = 50.0

		self.skin_mats: List[np.ndarray] = []
		self.global_mats: List[np.ndarray] = []
		self.skin_tbos: List[np.ndarray] = []

		self._last_update_t: float = time.monotonic()
		self._start_time: float = time.time()

		if vrm_path:
			self.LoadModel(vrm_path)

	def __enter__(self) -> "VRMModel":
		return self

	def __exit__(self, exc_type, exc_val, exc_tb):
		self.Release()
		return False

	# -------------------------------------------------------------------------
	# Model Loading & Lifecycle
	# -------------------------------------------------------------------------

	def _finalize_model_load(self, gltf: Dict[str, Any], blob: bytes, source_label: str, discover_dir: Optional[str] = None):
		if self.shader_mgr.program is None:
			self.shader_mgr.compile()
		self._init_bone_buffers()
		self._load_vrm_geometry_from_gltf(gltf, blob)
		self.current_model_path = source_label
		self.yaw = (math.pi if self.is_vrm0 else 0.0) + math.radians(-10)
		self.pitch_sign = 1.0 if self.is_vrm0 else -1.0
		if discover_dir and os.path.isdir(discover_dir):
			self._discover_vrma_clips_in_dir(discover_dir)
		# Initialize rest pose matrices immediately so queries before first Update() work
		self.skin_mats, self.global_mats = self._compute_pose(0.0, 0.0, 0.0)
		self.skin_tbos = [np.ascontiguousarray(m.transpose(0, 2, 1), dtype=np.float32) for m in self.skin_mats]
		set_active_vrm_model(self)

	def LoadModel(self, filepath: str) -> bool:
		if not os.path.exists(filepath):
			return False
		self.Release(release_shader=False)
		gltf, blob = VrmParser.read_glb(filepath)
		vd = os.path.dirname(os.path.abspath(filepath))
		self._finalize_model_load(gltf, blob, filepath, discover_dir=vd)
		return True

	def LoadModelFromBytes(
		self,
		data: bytes,
		source_name: str = "memory.vrm",
		discover_dir: Optional[str] = None,
	) -> bool:
		if not data:
			return False
		self.Release(release_shader=False)
		gltf, blob = VrmParser.read_glb_bytes(data, source_label=source_name)
		self._finalize_model_load(gltf, blob, source_name, discover_dir=discover_dir)
		return True

	def LoadModelJson(self, filepath: str) -> bool:
		return self.LoadModel(filepath)

	# -------------------------------------------------------------------------
	# Shader, Lighting, Outline & Render Hooks
	# -------------------------------------------------------------------------

	def SetShaders(
		self,
		vertex_src: Optional[str] = None,
		fragment_src: Optional[str] = None,
		vertex_path: Optional[str] = None,
		fragment_path: Optional[str] = None,
	) -> bool:
		if vertex_path is not None or fragment_path is not None:
			if GL is not None:
				self.shader_mgr.compile_from_files(vertex_path=vertex_path, fragment_path=fragment_path)
			else:
				if vertex_path is not None:
					with open(vertex_path, "r", encoding="utf-8") as vf:
						self.shader_mgr.vertex_src = vf.read()
				if fragment_path is not None:
					with open(fragment_path, "r", encoding="utf-8") as ff:
						self.shader_mgr.fragment_src = ff.read()
			return True

		if GL is not None:
			self.shader_mgr.compile(vertex_src=vertex_src, fragment_src=fragment_src)
		else:
			if vertex_src is not None:
				self.shader_mgr.vertex_src = vertex_src
			if fragment_src is not None:
				self.shader_mgr.fragment_src = fragment_src
		return True

	def ResetShaders(self) -> bool:
		return self.SetShaders(vertex_src=DEFAULT_VERTEX_SHADER, fragment_src=DEFAULT_FRAGMENT_SHADER)

	def SetLighting(
		self,
		direction: Optional[Sequence[float]] = None,
		color: Optional[Sequence[float]] = None,
		ambient: Optional[Sequence[float]] = None,
		shadow_tint: Optional[Sequence[float]] = None,
		shadow_threshold: Optional[float] = None,
		shadow_softness: Optional[float] = None,
		rim_color: Optional[Sequence[float]] = None,
		rim_strength: Optional[float] = None,
		rim_power: Optional[float] = None,
	):
		if direction is not None:
			self.light_dir = (float(direction[0]), float(direction[1]), float(direction[2]))
		if color is not None:
			self.light_color = (float(color[0]), float(color[1]), float(color[2]))
		if ambient is not None:
			self.ambient_color = (float(ambient[0]), float(ambient[1]), float(ambient[2]))
		if shadow_tint is not None:
			self.shadow_tint = (float(shadow_tint[0]), float(shadow_tint[1]), float(shadow_tint[2]))
		if shadow_threshold is not None:
			self.shadow_threshold = float(shadow_threshold)
		if shadow_softness is not None:
			self.shadow_softness = float(shadow_softness)
		if rim_color is not None:
			self.rim_color = (float(rim_color[0]), float(rim_color[1]), float(rim_color[2]))
		if rim_strength is not None:
			self.rim_strength = float(rim_strength)
		if rim_power is not None:
			self.rim_power = float(rim_power)

	def SetOutline(
		self,
		enabled: bool = True,
		width: Optional[float] = None,
		color: Optional[Sequence[float]] = None,
		tint_with_albedo: Optional[bool] = None,
	):
		self.outline_enabled = bool(enabled)
		if width is not None:
			self.outline_width = max(0.0, float(width))
		if color is not None:
			self.outline_color = (float(color[0]), float(color[1]), float(color[2]))
		if tint_with_albedo is not None:
			self.outline_tint_albedo = bool(tint_with_albedo)

	def SetCustomUniform(self, name: str, value: Any):
		self._custom_uniforms[str(name)] = value

	def RemoveCustomUniform(self, name: str):
		self._custom_uniforms.pop(str(name), None)

	def ClearCustomUniforms(self):
		self._custom_uniforms.clear()

	def SetRenderHooks(
		self,
		on_before_draw: Optional[Callable[["VRMModel"], None]] = None,
		on_after_draw: Optional[Callable[["VRMModel"], None]] = None,
	):
		self.on_before_draw = on_before_draw
		self.on_after_draw = on_after_draw

	def _upload_custom_uniforms(self):
		if GL is None or self.shader_mgr.program is None:
			return
		for name, val in self._custom_uniforms.items():
			loc = self.shader_mgr.get_uniform_location(name)
			if loc < 0:
				continue
			if isinstance(val, bool):
				GL.glUniform1i(loc, int(val))
			elif isinstance(val, int):
				GL.glUniform1i(loc, val)
			elif isinstance(val, float):
				GL.glUniform1f(loc, val)
			elif isinstance(val, np.ndarray):
				if val.shape == (4, 4):
					GL.glUniformMatrix4fv(loc, 1, GL.GL_TRUE, val.astype(np.float32, copy=False))
				elif val.shape == (3, 3):
					GL.glUniformMatrix3fv(loc, 1, GL.GL_TRUE, val.astype(np.float32, copy=False))
				else:
					flat = val.astype(np.float32).ravel()
					if len(flat) == 1:
						GL.glUniform1f(loc, float(flat[0]))
					elif len(flat) == 2:
						GL.glUniform2f(loc, float(flat[0]), float(flat[1]))
					elif len(flat) == 3:
						GL.glUniform3f(loc, float(flat[0]), float(flat[1]), float(flat[2]))
					elif len(flat) == 4:
						GL.glUniform4f(loc, float(flat[0]), float(flat[1]), float(flat[2]), float(flat[3]))
			elif isinstance(val, (tuple, list)):
				if len(val) == 1:
					GL.glUniform1f(loc, float(val[0]))
				elif len(val) == 2:
					GL.glUniform2f(loc, float(val[0]), float(val[1]))
				elif len(val) == 3:
					GL.glUniform3f(loc, float(val[0]), float(val[1]), float(val[2]))
				elif len(val) == 4:
					GL.glUniform4f(loc, float(val[0]), float(val[1]), float(val[2]), float(val[3]))

	# -------------------------------------------------------------------------
	# Viewport, Camera & Transform Controls
	# -------------------------------------------------------------------------

	def Resize(self, width: int, height: int):
		self.viewport_w = max(1, int(width))
		self.viewport_h = max(1, int(height))

	def SetScale(self, scale: float):
		self.scale = max(0.4, min(6.0, float(scale)))

	def SetOffset(self, x: float, y: float):
		self.pan_x = float(x)
		self.pan_y = float(y)

	def SetYaw(self, yaw_radians: float):
		self.yaw = float(yaw_radians)

	def SetPitch(self, pitch_radians: float):
		self.pitch = float(pitch_radians)

	def SetCamera(
		self,
		eye: Optional[Sequence[float]] = None,
		target: Optional[Sequence[float]] = None,
		fov: Optional[float] = None,
		near: Optional[float] = None,
		far: Optional[float] = None,
	):
		if eye is not None:
			self._cam_eye = np.array([float(eye[0]), float(eye[1]), float(eye[2])], dtype=np.float32)
		if target is not None:
			self._cam_target = np.array([float(target[0]), float(target[1]), float(target[2])], dtype=np.float32)
		if fov is not None:
			self._cam_fov = max(5.0, min(140.0, float(fov)))
		if near is not None:
			self._cam_near = max(0.001, float(near))
		if far is not None:
			self._cam_far = max(self._cam_near + 0.1, float(far))

	def ResetCamera(self):
		self._cam_eye = None
		self._cam_target = None
		self._cam_fov = 35.0
		self._cam_near = 0.05
		self._cam_far = 50.0

	def SetCameraPreset(self, preset: str):
		p = preset.strip().lower()
		if p == "face":
			self.SetCamera(eye=(0.0, 1.48, 0.95), target=(0.0, 1.46, 0.0), fov=28.0)
		elif p == "bust":
			self.SetCamera(eye=(0.0, 1.38, 1.55), target=(0.0, 1.34, 0.0), fov=30.0)
		elif p in ("half", "upper"):
			self.SetCamera(eye=(0.0, 1.22, 2.25), target=(0.0, 1.15, 0.0), fov=33.0)
		elif p in ("full", "body"):
			self.SetCamera(eye=(0.0, 0.95, 3.60), target=(0.0, 0.90, 0.0), fov=35.0)
		else:
			self.ResetCamera()

	# -------------------------------------------------------------------------
	# Expressions, BlendShapes & Lip-Sync Controls
	# -------------------------------------------------------------------------

	def _resolve_expression_name(self, name: str) -> Optional[str]:
		key = str(name).strip().lower()
		if key in self._expr_canonical:
			return self._expr_canonical[key]
		for alias in _EXPRESSION_ALIASES.get(key, ()):
			if alias in self._expr_canonical:
				return self._expr_canonical[alias]
		return None

	def GetExpressions(self) -> List[str]:
		return list(self._expressions.keys())

	def GetExpression(self, name: str) -> float:
		canon = self._resolve_expression_name(name)
		if canon is None:
			return 0.0
		return float(self._expr_weights.get(canon, 0.0))

	def SetExpression(self, name: str, weight: float, duration: float = 0.0) -> bool:
		canon = self._resolve_expression_name(name)
		if canon is None:
			return False
		w = max(0.0, min(1.0, float(weight)))
		if self._expressions[canon].get("isBinary", False):
			w = 1.0 if w >= 0.5 else 0.0
		self._expr_targets[canon] = w
		if duration <= 1e-4:
			self._expr_weights[canon] = w
			self._expr_fade_speed[canon] = 0.0
		else:
			self._expr_fade_speed[canon] = 1.0 / float(duration)
		return True

	def ResetExpressions(self, duration: float = 0.15):
		for canon in list(self._expressions.keys()):
			self._expr_targets[canon] = 0.0
			if duration <= 1e-4:
				self._expr_weights[canon] = 0.0
				self._expr_fade_speed[canon] = 0.0
			else:
				self._expr_fade_speed[canon] = 1.0 / float(duration)

	def SetMouthOpen(self, value: float):
		"""Set real-time mouth openness (0.0 to 1.0), e.g., from microphone RMS or TTS audio."""
		self._speaking_mouth_active = False
		self._mouth_target = max(0.0, min(1.0, float(value)))

	def SetLipSync(self, vowels: Dict[str, float]):
		"""Set per-phoneme vowel weights (e.g. {'aa': 0.7, 'oh': 0.2}) for phoneme lip-sync."""
		self._lip_sync_vowels = {
			str(k).strip().lower(): max(0.0, min(1.0, float(v)))
			for k, v in vowels.items()
		}

	def ClearLipSync(self):
		self._lip_sync_vowels.clear()

	def SetAutoBlink(self, enable: bool):
		self.auto_blink = bool(enable)

	def SetAutoBreath(self, enable: bool):
		self.auto_breath = bool(enable)

	def SetBreathIntensity(self, intensity: float):
		self.breath_intensity = max(0.0, min(3.0, float(intensity)))

	def SetHeadFollowing(self, enable: bool):
		self.head_following = bool(enable)

	def SetParamById(self, param_id: str, value: float, weight: float = 1.0):
		pid = str(param_id).lower()
		val = float(value) * float(weight)
		if "mouth" in pid or pid in ("parammouthopeny", "parammouthform"):
			self._mouth_target = max(0.0, min(1.0, val))
		else:
			self.SetExpression(param_id, val)

	def SetParameterValue(self, param_id: str, value: float, weight: float = 1.0):
		self.SetParamById(param_id, value, weight)

	def SetSaveParamById(self, param_id: str, value: float, weight: float = 1.0):
		self.SetParamById(param_id, value, weight)

	def SetSpeakingMouth(self, active: bool):
		was = self._speaking_mouth_active
		self._speaking_mouth_active = bool(active)
		if self._speaking_mouth_active and not was:
			self._speaking_phase = self._speaking_blend = 0.0
		elif not self._speaking_mouth_active and was:
			self._mouth_target = 0.0

	# -------------------------------------------------------------------------
	# Bone Overrides, 3D LookAt & Cursor Drag
	# -------------------------------------------------------------------------

	def GetBoneNames(self) -> List[str]:
		return list(self.bone_map.keys())

	def GetNodeNames(self) -> List[str]:
		return [nd.get("name", f"node_{i}") for i, nd in enumerate(self.nodes)]

	def _get_model_matrix(self) -> np.ndarray:
		cy, sy = math.cos(self.yaw), math.sin(self.yaw)
		cp, sp = math.cos(self.pitch), math.sin(self.pitch)
		px, py = self.pan_x, self.pan_y
		rot_y = np.array([
			[cy, 0.0, sy, 0.0],
			[0.0, 1.0, 0.0, 0.0],
			[-sy, 0.0, cy, 0.0],
			[0.0, 0.0, 0.0, 1.0],
		], dtype=np.float32)
		rot_x = np.array([
			[1.0, 0.0, 0.0, 0.0],
			[0.0, cp, -sp, 0.0],
			[0.0, sp, cp, 0.0],
			[0.0, 0.0, 0.0, 1.0],
		], dtype=np.float32)
		m = rot_y @ rot_x
		m[0, 3] = px
		m[1, 3] = py
		return m

	def GetBoneWorldPosition(self, bone_name: str) -> Optional[np.ndarray]:
		ni = self.bone_map.get(bone_name)
		if ni is None or ni >= len(self.global_mats) or self.global_mats[ni] is None:
			return None
		local_pos = np.ones(4, dtype=np.float32)
		local_pos[:3] = self.global_mats[ni][:3, 3]
		world_pos = self._get_model_matrix() @ local_pos
		return world_pos[:3].copy()

	def SetBoneRotation(
		self,
		bone_name: str,
		rotation: Sequence[float],
		additive: bool = True,
		is_degrees: bool = False,
	) -> bool:
		if bone_name not in self.bone_map:
			return False
		vals = [float(v) for v in rotation]
		if len(vals) == 3:
			if is_degrees:
				vals = [math.radians(v) for v in vals]
			q = Quat.euler(vals[0], vals[1], vals[2])
		elif len(vals) == 4:
			q = Quat.norm(np.array(vals, dtype=np.float32))
		else:
			raise ValueError("rotation must be 3 Euler angles (yaw, pitch, roll) or 4 quaternion components (x, y, z, w)")
		self._bone_rot_overrides[bone_name] = (q, bool(additive))
		return True

	def SetBoneTranslation(
		self,
		bone_name: str,
		offset: Sequence[float],
		additive: bool = True,
	) -> bool:
		if bone_name not in self.bone_map:
			return False
		v = np.array([float(offset[0]), float(offset[1]), float(offset[2])], dtype=np.float32)
		self._bone_trans_overrides[bone_name] = (v, bool(additive))
		return True

	def ClearBoneOverride(self, bone_name: str):
		self._bone_rot_overrides.pop(bone_name, None)
		self._bone_trans_overrides.pop(bone_name, None)

	def ClearBoneOverrides(self):
		self._bone_rot_overrides.clear()
		self._bone_trans_overrides.clear()

	def LookAt(self, world_pos: Sequence[float]):
		"""Direct head and eyes smoothly toward a 3D world coordinate."""
		self._look_at_target = np.array([float(world_pos[0]), float(world_pos[1]), float(world_pos[2])], dtype=np.float32)

	def ClearLookAt(self):
		self._look_at_target = None

	def Drag(self, x: float, y: float):
		if self._look_at_target is not None:
			return
		if not self.head_following:
			self.target_yaw = 0.0
			self.target_pitch = 0.0
			return
		if abs(x) > 1.05 or abs(y) > 1.05:
			nx = max(-1.0, min(1.0, (x / float(self.viewport_w)) * 2.0 - 1.0))
			ny = max(-1.0, min(1.0, 1.0 - (y / float(self.viewport_h)) * 2.0))
		else:
			nx, ny = float(x), float(y)
		self.target_yaw = self.yaw_sign * nx * 0.55
		self.target_pitch = self.pitch_sign * ny * 0.40

	# -------------------------------------------------------------------------
	# Animation & VRMA Management
	# -------------------------------------------------------------------------

	def LoadVRMA(self, filepath: str, clip_name: Optional[str] = None) -> bool:
		if not os.path.exists(filepath):
			return False
		try:
			gltf, blob = VrmParser.read_glb(filepath)
			bname = clip_name if clip_name else os.path.basename(filepath)
			self._load_vrma_from_gltf(gltf, blob, bname)
			return True
		except Exception:
			return False

	def LoadVRMAFromBytes(self, data: bytes, clip_name: str = "custom.vrma") -> bool:
		if not data:
			return False
		try:
			gltf, blob = VrmParser.read_glb_bytes(data, source_label=clip_name)
			self._load_vrma_from_gltf(gltf, blob, clip_name)
			return True
		except Exception:
			return False

	def UnloadVRMA(self, clip_name: str) -> bool:
		target = clip_name.lower().strip()
		before = len(self.clips)
		self.clips = [c for c in self.clips if c["name"].lower() != target]
		if self.clip_idx >= len(self.clips):
			self.clip_idx = 0
			self.clip_elapsed = 0.0
		return len(self.clips) < before

	def ClearClips(self):
		self.clips.clear()
		self.clip_idx = 0
		self.clip_elapsed = 0.0
		self.prev_pose = None
		self.blend_time = 0.0

	def GetClipNames(self) -> List[str]:
		return [c["name"] for c in self.clips]

	def GetCurrentClip(self) -> Optional[str]:
		if not self.clips or self.clip_idx >= len(self.clips):
			return None
		return self.clips[self.clip_idx]["name"]

	def GetClipDuration(self, clip_name: Optional[str] = None) -> float:
		if not self.clips:
			return 0.0
		if clip_name is None:
			return float(self.clips[self.clip_idx]["dur"])
		target = clip_name.lower().strip()
		for c in self.clips:
			if c["name"].lower() == target:
				return float(c["dur"])
		return 0.0

	def GetClipProgress(self) -> float:
		if not self.clips:
			return 0.0
		dur = self.clips[self.clip_idx]["dur"]
		if dur <= 1e-6:
			return 0.0
		return max(0.0, min(1.0, self.clip_elapsed / dur))

	def SetAnimationSpeed(self, speed: float):
		self.anim_speed = max(0.0, min(10.0, float(speed)))

	def PauseAnimation(self, paused: bool = True):
		self.anim_paused = bool(paused)

	def ResumeAnimation(self):
		self.anim_paused = False

	def IsAnimationPaused(self) -> bool:
		return self.anim_paused

	def SetBlendDuration(self, seconds: float):
		self.blend_duration = max(0.0, min(5.0, float(seconds)))

	def SetClipEndCallback(self, callback: Optional[Callable[["VRMModel", str], None]]):
		self.on_clip_end = callback

	def StartMotion(self, group: str, index: Optional[int] = None, priority: int = 3) -> bool:
		return self.PlayClip(group)

	def StartRandomMotion(self, group: str, priority: int = 3) -> bool:
		return self.PlayClip(group)

	def StopAllMotions(self):
		self._speaking_mouth_active = False
		self._mouth_target = 0.0
		self.PlayClip("Idle.vrma", loop=True)

	def PlayClip(
		self,
		clip_name: str,
		loop: Optional[bool] = None,
		blend_duration: Optional[float] = None,
		return_to_idle: bool = True,
	) -> bool:
		target = clip_name.lower().split("#")[0].strip()
		for i, c in enumerate(self.clips):
			cn = c["name"].lower().split("#")[0].strip()
			if cn == target or cn == target + ".vrma" or cn.startswith(target):
				if loop is None:
					self._current_clip_loop = cn.startswith("idle") or self.auto_cycle
				else:
					self._current_clip_loop = bool(loop)
				self._return_to_idle_on_end = bool(return_to_idle)
				if i == self.clip_idx and target.startswith("idle"):
					return True
				self._switch_clip(i, blend_duration=blend_duration)
				return True
		return False

	# -------------------------------------------------------------------------
	# Hit Testing, Update & Multi-Pass Rendering
	# -------------------------------------------------------------------------

	def HitPart(self, x: float, y: float, return_all: bool = False) -> Any:
		if GL is None:
			return [] if return_all else False
		px = max(0, min(self.viewport_w - 1, int(x)))
		py = max(0, min(self.viewport_h - 1, self.viewport_h - 1 - int(y)))
		try:
			rgba = GL.glReadPixels(px, py, 1, 1, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
			alpha = rgba[3] if isinstance(rgba, (bytes, bytearray)) else int(np.asarray(rgba).ravel()[3])
		except Exception:
			alpha = 255
		hit = alpha > 10
		if return_all:
			return ["HitPartBody"] if hit else []
		return hit

	def _update_expressions_and_morphs(self, dt: float):
		# Smoothly step user-controlled expression weights toward targets
		for canon, tgt in self._expr_targets.items():
			cur = self._expr_weights.get(canon, 0.0)
			speed = self._expr_fade_speed.get(canon, 0.0)
			if speed <= 0.0 or abs(tgt - cur) < 1e-4:
				self._expr_weights[canon] = tgt
			else:
				step = speed * dt
				if tgt > cur:
					self._expr_weights[canon] = min(tgt, cur + step)
				else:
					self._expr_weights[canon] = max(tgt, cur - step)

		# Determine if active expressions override procedural blink or mouth
		block_blink = False
		block_mouth = False
		for canon, w in self._expr_weights.items():
			if w > 0.05:
				meta = self._expressions.get(canon, {})
				if meta.get("overrideBlink") == "block" or canon in ("blink", "blinkleft", "blinkright"):
					block_blink = True
				if meta.get("overrideMouth") == "block":
					block_mouth = True

		# Accumulate active expression weights (including auto-blink, lip-sync, speaking mouth)
		effective: Dict[str, float] = dict(self._expr_weights)

		if not block_blink and self.blink_weight > 1e-4:
			if "blink" in self._expressions:
				effective["blink"] = max(effective.get("blink", 0.0), self.blink_weight)
			else:
				for side in ("blinkleft", "blinkright"):
					if side in self._expressions:
						effective[side] = max(effective.get(side, 0.0), self.blink_weight)

		if not block_mouth:
			if self._lip_sync_vowels:
				for vname, vw in self._lip_sync_vowels.items():
					canon = self._resolve_expression_name(vname)
					if canon is not None:
						effective[canon] = max(effective.get(canon, 0.0), vw)
			elif self.mouth_weight > 1e-4:
				mouth_canon = self._resolve_expression_name("aa") or self._resolve_expression_name("oh")
				if mouth_canon is not None:
					effective[mouth_canon] = max(effective.get(mouth_canon, 0.0), self.mouth_weight)

		# Reset and compute per-mesh morph slot weight arrays
		for m_idx, arr in self._mesh_morph_weights.items():
			arr.fill(0.0)

		for canon, w in effective.items():
			if abs(w) <= 1e-5:
				continue
			meta = self._expressions.get(canon)
			if not meta:
				continue
			for m_idx, slot_idx, bind_w in meta["slots"]:
				arr = self._mesh_morph_weights.get(m_idx)
				if arr is not None and 0 <= slot_idx < len(arr):
					arr[slot_idx] = min(2.0, arr[slot_idx] + w * bind_w)

	def Update(self, dt: Optional[float] = None):
		now = time.monotonic()
		if dt is None:
			dt = max(0.001, min(0.05, now - self._last_update_t))
		self._last_update_t = now
		elapsed = time.time() - self._start_time

		if self._speaking_mouth_active:
			self._speaking_phase = (self._speaking_phase + dt * (2.0 * math.pi / self._speaking_cycle_sec)) % (2.0 * math.pi)
			self._speaking_blend = min(1.0, self._speaking_blend + dt * 24.0)
			val = 0.5 * (1.0 - math.cos(self._speaking_phase))
			self.mouth_weight += (val - self.mouth_weight) * self._speaking_blend
		else:
			tgt = self._mouth_target
			self.mouth_weight += (tgt - self.mouth_weight) * (1.0 - math.exp(-dt * 32.0))
			if abs(tgt - self.mouth_weight) < 0.002:
				self.mouth_weight = tgt

		if self.auto_blink:
			bp = elapsed % 3.8
			self.blink_weight = math.sin((bp / 0.14) * math.pi) if bp < 0.14 else 0.0
		else:
			self.blink_weight = 0.0

		self._update_expressions_and_morphs(dt)

		# Resolve LookAt target (3D world space takes precedence over 2D Drag if active)
		if self._look_at_target is not None and self.head_following:
			head_pos = self.GetBoneWorldPosition("head")
			if head_pos is None:
				head_pos = np.array([self.pan_x, 1.45 + self.pan_y, 0.0], dtype=np.float32)
			diff = self._look_at_target - head_pos
			# Transform direction into model-local space by undoing model yaw
			cy, sy = math.cos(-self.yaw), math.sin(-self.yaw)
			lx = cy * diff[0] + sy * diff[2]
			lz = -sy * diff[0] + cy * diff[2]
			ly = diff[1]
			horiz = max(1e-4, math.hypot(lx, lz))
			raw_yaw = math.atan2(lx, lz)
			raw_pitch = -math.atan2(ly, horiz)
			tyaw = max(-0.75, min(0.75, raw_yaw))
			tpitch = max(-0.55, min(0.55, raw_pitch))
		else:
			tyaw = self.target_yaw if self.head_following else 0.0
			tpitch = self.target_pitch if self.head_following else 0.0

		self.skin_mats, self.global_mats = self._compute_pose(dt, tyaw, tpitch, elapsed=elapsed)
		self.skin_tbos = [np.ascontiguousarray(m.transpose(0, 2, 1), dtype=np.float32) for m in self.skin_mats]

	def _render_primitives(self, u: Dict[str, int], is_outline_pass: bool):
		GL.glUniform1i(u["u_is_outline"], 1 if is_outline_pass else 0)
		if is_outline_pass:
			GL.glCullFace(GL.GL_FRONT)
		else:
			GL.glCullFace(GL.GL_BACK)

		last_skin = -2
		last_mesh = -2
		for (
			vao, count, mode, has_idx, tex_id, color, a_mode, a_cut, dbl,
			morph_tex_id, num_morphs, m_idx, s_idx, n_idx
		) in self.draw_calls:
			# Skip transparent/blended primitives during outline pass to avoid halo artifacts
			if is_outline_pass and a_mode == 2:
				continue

			if is_outline_pass:
				GL.glEnable(GL.GL_CULL_FACE)
			elif dbl:
				GL.glDisable(GL.GL_CULL_FACE)
			else:
				GL.glEnable(GL.GL_CULL_FACE)

			GL.glDepthMask(GL.GL_FALSE if a_mode == 2 else GL.GL_TRUE)
			GL.glUniform1i(u["u_alpha_mode"], a_mode)
			GL.glUniform1f(u["u_alpha_cutoff"], a_cut)

			if 0 <= s_idx < len(self.skin_tbos):
				GL.glUniform1i(u["u_has_skin"], 1)
				if s_idx != last_skin:
					cm = self.skin_tbos[s_idx]
					if self._use_bone_tex_2d:
						GL.glActiveTexture(GL.GL_TEXTURE2)
						GL.glBindTexture(GL.GL_TEXTURE_2D, self.bone_tex)
						GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA32F, 4, len(cm), 0, GL.GL_RGBA, GL.GL_FLOAT, cm)
					else:
						GL.glBindBuffer(GL.GL_TEXTURE_BUFFER, self.bone_buf)
						GL.glBufferData(GL.GL_TEXTURE_BUFFER, cm.nbytes, cm, GL.GL_DYNAMIC_DRAW)
						GL.glActiveTexture(GL.GL_TEXTURE1)
						GL.glBindTexture(GL.GL_TEXTURE_BUFFER, self.bone_tex)
						GL.glTexBuffer(GL.GL_TEXTURE_BUFFER, GL.GL_RGBA32F, self.bone_buf)
					GL.glUniform1i(u["u_num_bones"], len(cm))
					last_skin = s_idx
			else:
				GL.glUniform1i(u["u_has_skin"], 0)
				GL.glUniformMatrix4fv(u["u_node_mat"], 1, GL.GL_TRUE, self.global_mats[n_idx])

			# Bind multi-expression morph texture and weights per mesh
			if morph_tex_id and num_morphs > 0 and u.get("u_num_morphs", -1) >= 0:
				GL.glUniform1i(u["u_num_morphs"], num_morphs)
				if m_idx != last_mesh:
					GL.glActiveTexture(GL.GL_TEXTURE3)
					GL.glBindTexture(GL.GL_TEXTURE_2D, morph_tex_id)
					w_arr = self._mesh_morph_weights.get(m_idx)
					if w_arr is not None and u.get("u_morph_weights", -1) >= 0:
						GL.glUniform1fv(u["u_morph_weights"], len(w_arr), w_arr)
					last_mesh = m_idx
			elif u.get("u_num_morphs", -1) >= 0:
				GL.glUniform1i(u["u_num_morphs"], 0)

			GL.glUniform4f(u["u_base_color"], *color)
			if tex_id:
				GL.glActiveTexture(GL.GL_TEXTURE0)
				GL.glBindTexture(GL.GL_TEXTURE_2D, tex_id)
				GL.glUniform1i(u["u_tex"], 0)
				GL.glUniform1i(u["u_has_tex"], 1)
			else:
				GL.glUniform1i(u["u_has_tex"], 0)

			GL.glBindVertexArray(vao)
			if has_idx:
				GL.glDrawElements(mode, count, GL.GL_UNSIGNED_INT, None)
			else:
				GL.glDrawArrays(mode, 0, count)

	def Draw(self):
		if GL is None or not self.draw_calls or self.shader_mgr.program is None:
			return

		if self.on_before_draw is not None:
			self.on_before_draw(self)

		GL.glViewport(0, 0, self.viewport_w, self.viewport_h)
		GL.glUseProgram(self.shader_mgr.program)

		model_mat = self._get_model_matrix()
		eye = self._cam_eye if self._cam_eye is not None else np.array([0.0, 1.25, self.scale], dtype=np.float32)
		target = self._cam_target if self._cam_target is not None else np.array([0.0, 1.15, 0.0], dtype=np.float32)
		view = self._look_at(eye, target)
		proj = self._perspective(self._cam_fov, self.viewport_w / float(self.viewport_h), self._cam_near, self._cam_far)

		u = self.shader_mgr.uniforms
		GL.glUniformMatrix4fv(u["u_mvp"], 1, GL.GL_TRUE, proj @ view @ model_mat)
		GL.glUniformMatrix4fv(u["u_model"], 1, GL.GL_TRUE, model_mat)
		GL.glUniform1f(u["u_mouth_weight"], self.mouth_weight)
		GL.glUniform1f(u["u_blink_weight"], self.blink_weight)
		GL.glUniform1i(u["u_use_bone_tex_2d"], 1 if self._use_bone_tex_2d else 0)
		GL.glUniform1i(u["u_bone_tex"], 1)
		GL.glUniform1i(u["u_bone_tex_2d"], 2)
		GL.glUniform1i(u["u_morph_tex"], 3)
		GL.glUniform1i(u["u_morph_tex_width"], MORPH_TEX_WIDTH)

		# Lighting & outline uniforms
		GL.glUniform3f(u["u_light_dir"], *self.light_dir)
		GL.glUniform3f(u["u_light_color"], *self.light_color)
		GL.glUniform3f(u["u_ambient_color"], *self.ambient_color)
		GL.glUniform3f(u["u_shadow_tint"], *self.shadow_tint)
		GL.glUniform1f(u["u_shadow_threshold"], self.shadow_threshold)
		GL.glUniform1f(u["u_shadow_softness"], self.shadow_softness)
		GL.glUniform3f(u["u_rim_color"], *self.rim_color)
		GL.glUniform1f(u["u_rim_strength"], self.rim_strength)
		GL.glUniform1f(u["u_rim_power"], self.rim_power)
		GL.glUniform1f(u["u_outline_width"], self.outline_width)
		GL.glUniform3f(u["u_outline_color"], *self.outline_color)
		GL.glUniform1i(u["u_outline_tint_albedo"], 1 if self.outline_tint_albedo else 0)

		if u.get("u_time", -1) >= 0:
			GL.glUniform1f(u["u_time"], float(time.time() - self._start_time))
		if u.get("u_resolution", -1) >= 0:
			GL.glUniform2f(u["u_resolution"], float(self.viewport_w), float(self.viewport_h))

		self._upload_custom_uniforms()

		# Optional Pass 1: Inverted-hull toon outline pass
		if self.outline_enabled and self.outline_width > 0.0:
			self._render_primitives(u, is_outline_pass=True)

		# Pass 2: Main shaded avatar pass
		self._render_primitives(u, is_outline_pass=False)

		GL.glCullFace(GL.GL_BACK)
		GL.glDepthMask(GL.GL_TRUE)
		GL.glActiveTexture(GL.GL_TEXTURE0)

		if self.on_after_draw is not None:
			self.on_after_draw(self)

	def Release(self, release_shader: bool = True):
		if GL is not None:
			for arr, fn in (
				(self._vaos, GL.glDeleteVertexArrays),
				(self._vbos, GL.glDeleteBuffers),
				(self._textures, GL.glDeleteTextures),
			):
				if arr:
					_try(fn, len(arr), np.array(arr, dtype=np.uint32))
					arr.clear()
			if self.bone_buf:
				_try(GL.glDeleteBuffers, 1, np.array([self.bone_buf], dtype=np.uint32))
				self.bone_buf = 0
			if self.bone_tex:
				_try(GL.glDeleteTextures, 1, np.array([self.bone_tex], dtype=np.uint32))
				self.bone_tex = 0
			if release_shader:
				self.shader_mgr.release()
		self.draw_calls.clear()
		self._expressions.clear()
		self._expr_canonical.clear()
		self._expr_weights.clear()
		self._expr_targets.clear()
		self._expr_fade_speed.clear()
		self._mesh_morph_slots.clear()
		self._mesh_morph_weights.clear()
		self.clips.clear()

	def Dispose(self):
		self.Release(release_shader=True)

	# -------------------------------------------------------------------------
	# Internal Geometry, Morph Texture & Animation Helpers
	# -------------------------------------------------------------------------

	def _init_bone_buffers(self):
		self.bone_buf = int(GL.glGenBuffers(1))
		self.bone_tex = int(GL.glGenTextures(1))
		self._use_bone_tex_2d = False
		try:
			GL.glBindBuffer(GL.GL_TEXTURE_BUFFER, self.bone_buf)
			GL.glBufferData(GL.GL_TEXTURE_BUFFER, 64, None, GL.GL_DYNAMIC_DRAW)
			GL.glActiveTexture(GL.GL_TEXTURE1)
			GL.glBindTexture(GL.GL_TEXTURE_BUFFER, self.bone_tex)
			GL.glTexBuffer(GL.GL_TEXTURE_BUFFER, GL.GL_RGBA32F, self.bone_buf)
			GL.glBindTexture(GL.GL_TEXTURE_BUFFER, 0)
			GL.glBindBuffer(GL.GL_TEXTURE_BUFFER, 0)
			GL.glActiveTexture(GL.GL_TEXTURE0)
		except Exception:
			_try(GL.glBindBuffer, GL.GL_TEXTURE_BUFFER, 0)
			_try(GL.glDeleteTextures, 1, np.array([self.bone_tex], dtype=np.uint32))
			self.bone_tex = int(GL.glGenTextures(1))
			self._use_bone_tex_2d = True
			GL.glActiveTexture(GL.GL_TEXTURE2)
			GL.glBindTexture(GL.GL_TEXTURE_2D, self.bone_tex)
			for p, v in (
				(GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST),
				(GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST),
				(GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE),
				(GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE),
			):
				GL.glTexParameteri(GL.GL_TEXTURE_2D, p, v)
			GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
			GL.glActiveTexture(GL.GL_TEXTURE0)

	def _parse_vrm_expressions(self, gltf: Dict[str, Any]):
		exts = gltf.get("extensions", {})
		raw_exprs: Dict[str, Dict[str, Any]] = {}

		if "VRMC_vrm" in exts:
			expr_root = exts["VRMC_vrm"].get("expressions", {})
			for group_key in ("preset", "custom"):
				for ename, edef in expr_root.get(group_key, {}).items():
					binds = []
					for b in edef.get("morphTargetBinds", []):
						ni = b.get("node")
						if ni is not None and 0 <= ni < self.num_nodes and "mesh" in self.nodes[ni]:
							binds.append((self.nodes[ni]["mesh"], int(b["index"]), float(b.get("weight", 1.0))))
					raw_exprs[ename] = {
						"binds": binds,
						"isBinary": bool(edef.get("isBinary", False)),
						"overrideBlink": str(edef.get("overrideBlink", "none")),
						"overrideLookAt": str(edef.get("overrideLookAt", "none")),
						"overrideMouth": str(edef.get("overrideMouth", "none")),
					}
		elif "VRM" in exts:
			for grp in exts["VRM"].get("blendShapeMaster", {}).get("blendShapeGroups", []):
				pr = str(grp.get("presetName", "")).strip()
				nm = str(grp.get("name", "")).strip()
				ename = pr if (pr and pr.lower() != "unknown") else nm
				if not ename:
					continue
				binds = []
				for b in grp.get("binds", []):
					if b.get("mesh") is not None:
						binds.append((int(b["mesh"]), int(b["index"]), float(b.get("weight", 100.0)) / 100.0))
				raw_exprs[ename] = {
					"binds": binds,
					"isBinary": bool(grp.get("isBinary", False)),
					"overrideBlink": "none",
					"overrideLookAt": "none",
					"overrideMouth": "none",
				}

		# Collect unique morph target indices per mesh (capped at MAX_MORPH_TARGETS)
		mesh_targets: Dict[int, List[int]] = {}
		for edef in raw_exprs.values():
			for m_idx, t_idx, _ in edef["binds"]:
				lst = mesh_targets.setdefault(m_idx, [])
				if t_idx not in lst and len(lst) < MAX_MORPH_TARGETS:
					lst.append(t_idx)

		mesh_target_to_slot: Dict[int, Dict[int, int]] = {
			m_idx: {t_idx: slot for slot, t_idx in enumerate(sorted(t_list))}
			for m_idx, t_list in mesh_targets.items()
		}

		for ename, edef in raw_exprs.items():
			canon = ename.lower()
			slots = []
			for m_idx, t_idx, bw in edef["binds"]:
				slot = mesh_target_to_slot.get(m_idx, {}).get(t_idx)
				if slot is not None:
					slots.append((m_idx, slot, bw))
			self._expressions[ename] = {
				"slots": slots,
				"isBinary": edef["isBinary"],
				"overrideBlink": edef["overrideBlink"],
				"overrideLookAt": edef["overrideLookAt"],
				"overrideMouth": edef["overrideMouth"],
			}
			self._expr_canonical[canon] = ename
			self._expr_weights[ename] = 0.0
			self._expr_targets[ename] = 0.0
			self._expr_fade_speed[ename] = 0.0

		return mesh_target_to_slot

	def _load_vrm_geometry_from_gltf(self, gltf: Dict[str, Any], blob: bytes):
		exts = gltf.get("extensions", {})
		self.is_vrm0 = ("VRMC_vrm" not in exts and "VRMC_vrm_animation" not in exts) and ("VRM" in exts)
		self.bone_map = VrmParser.bone_map(gltf)
		self.nodes = gltf.get("nodes", [])
		self.num_nodes = len(self.nodes)
		self.parent = [-1] * self.num_nodes

		for i, nd in enumerate(self.nodes):
			for c in nd.get("children", []):
				self.parent[c] = i

		trs = [VrmParser.node_trs(nd) for nd in self.nodes]
		self.base_t = [x[0] for x in trs]
		self.base_r = [x[1] for x in trs]
		self.base_s = [x[2] for x in trs]
		self.rest_gr, self.rest_gp = VrmParser.compute_rest_transforms(
			self.nodes, self.parent, self.base_t, self.base_r, self.base_s
		)

		self.skins = [
			(
				sk["joints"],
				VrmParser.accessor_data(gltf, blob, sk["inverseBindMatrices"]).astype(np.float32)
				if "inverseBindMatrices" in sk
				else np.broadcast_to(np.eye(4, dtype=np.float32), (len(sk["joints"]), 4, 4)).copy()
			)
			for sk in gltf.get("skins", [])
		]

		mesh_target_to_slot = self._parse_vrm_expressions(gltf)

		samplers, images = gltf.get("samplers", []), gltf.get("images", [])
		GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
		textures = []

		for tex in gltf.get("textures", []):
			src, img = tex.get("source"), None
			if src is not None and 0 <= src < len(images):
				info = images[src]
				if "bufferView" in info:
					bv = gltf["bufferViews"][info["bufferView"]]
					img = Image.open(
						io.BytesIO(blob[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]])
					).convert("RGBA")
				elif info.get("uri", "").startswith("data:") and "," in info["uri"]:
					img = Image.open(io.BytesIO(base64.b64decode(info["uri"].split(",", 1)[1]))).convert("RGBA")
			if img is None:
				textures.append(0)
				continue
			tid = int(GL.glGenTextures(1))
			self._textures.append(tid)
			GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
			GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, img.width, img.height, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, img.tobytes())
			GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
			sp = samplers[tex["sampler"]] if "sampler" in tex and tex["sampler"] < len(samplers) else {}
			for pn, pk, pd in (
				(GL.GL_TEXTURE_WRAP_S, "wrapS", GL.GL_REPEAT),
				(GL.GL_TEXTURE_WRAP_T, "wrapT", GL.GL_REPEAT),
				(GL.GL_TEXTURE_MIN_FILTER, "minFilter", GL.GL_LINEAR_MIPMAP_LINEAR),
				(GL.GL_TEXTURE_MAG_FILTER, "magFilter", GL.GL_LINEAR),
			):
				GL.glTexParameteri(GL.GL_TEXTURE_2D, pn, sp.get(pk, pd))
			textures.append(tid)

		vrm0_mats = exts.get("VRM", {}).get("materialProperties", [])
		materials = gltf.get("materials", [])
		mesh_prims = {}

		for m_idx, mesh in enumerate(gltf.get("meshes", [])):
			prims_out = []
			slot_map = mesh_target_to_slot.get(m_idx, {})
			num_morphs = len(slot_map)
			if num_morphs > 0:
				self._mesh_morph_slots[m_idx] = num_morphs
				self._mesh_morph_weights[m_idx] = np.zeros(num_morphs, dtype=np.float32)

			for prim in mesh.get("primitives", []):
				attrs = prim["attributes"]
				if "POSITION" not in attrs:
					continue
				pos = VrmParser.accessor_data(gltf, blob, attrs["POSITION"]).astype(np.float32)
				nv = len(pos)
				if nv == 0:
					continue

				norm = (
					VrmParser.accessor_data(gltf, blob, attrs["NORMAL"]).astype(np.float32)
					if "NORMAL" in attrs
					else np.tile([0.0, 0.0, 1.0], (nv, 1)).astype(np.float32)
				)
				uv = (
					VrmParser.accessor_data(gltf, blob, attrs["TEXCOORD_0"]).astype(np.float32)
					if "TEXCOORD_0" in attrs
					else np.zeros((nv, 2), dtype=np.float32)
				)
				joints = (
					VrmParser.accessor_data(gltf, blob, attrs["JOINTS_0"]).astype(np.uint32)
					if "JOINTS_0" in attrs
					else np.zeros((nv, 4), dtype=np.uint32)
				)
				weights = (
					VrmParser.accessor_data(gltf, blob, attrs["WEIGHTS_0"]).astype(np.float32)
					if "WEIGHTS_0" in attrs
					else np.zeros((nv, 4), dtype=np.float32)
				)

				# Pack all active blendshape morph targets for this primitive into a 2D RGBA32F texture
				morph_tex_id = 0
				targets = prim.get("targets", [])
				if num_morphs > 0 and targets:
					morph_tensor = np.zeros((nv, num_morphs, 4), dtype=np.float32)
					for t_idx, slot in slot_map.items():
						if 0 <= t_idx < len(targets) and "POSITION" in targets[t_idx]:
							morph_tensor[:, slot, :3] = VrmParser.accessor_data(
								gltf, blob, targets[t_idx]["POSITION"]
							).astype(np.float32)
					flat_texels = morph_tensor.reshape((-1, 4))
					tex_h = max(1, (len(flat_texels) + MORPH_TEX_WIDTH - 1) // MORPH_TEX_WIDTH)
					padded = np.zeros((tex_h * MORPH_TEX_WIDTH, 4), dtype=np.float32)
					padded[:len(flat_texels)] = flat_texels
					padded = np.ascontiguousarray(padded.reshape((tex_h, MORPH_TEX_WIDTH, 4)), dtype=np.float32)

					morph_tex_id = int(GL.glGenTextures(1))
					self._textures.append(morph_tex_id)
					GL.glActiveTexture(GL.GL_TEXTURE3)
					GL.glBindTexture(GL.GL_TEXTURE_2D, morph_tex_id)
					GL.glTexImage2D(
						GL.GL_TEXTURE_2D, 0, GL.GL_RGBA32F,
						MORPH_TEX_WIDTH, tex_h, 0, GL.GL_RGBA, GL.GL_FLOAT, padded
					)
					for pn, pv in (
						(GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST),
						(GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST),
						(GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE),
						(GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE),
					):
						GL.glTexParameteri(GL.GL_TEXTURE_2D, pn, pv)
					GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
					GL.glActiveTexture(GL.GL_TEXTURE0)

				vao = int(GL.glGenVertexArrays(1))
				self._vaos.append(vao)
				GL.glBindVertexArray(vao)

				fdata = np.ascontiguousarray(np.hstack([pos, norm, uv, weights]), dtype=np.float32)
				vbo_f = int(GL.glGenBuffers(1))
				self._vbos.append(vbo_f)
				GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo_f)
				GL.glBufferData(GL.GL_ARRAY_BUFFER, fdata.nbytes, fdata, GL.GL_STATIC_DRAW)

				# Stride = (3 + 3 + 2 + 4) * 4 bytes = 48 bytes
				for loc, cnt, off in ((0, 3, 0), (1, 3, 12), (2, 2, 24), (4, 4, 32)):
					GL.glEnableVertexAttribArray(loc)
					GL.glVertexAttribPointer(loc, cnt, GL.GL_FLOAT, GL.GL_FALSE, 48, ctypes.c_void_p(off))

				jdata = np.ascontiguousarray(joints, dtype=np.uint32)
				vbo_j = int(GL.glGenBuffers(1))
				self._vbos.append(vbo_j)
				GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo_j)
				GL.glBufferData(GL.GL_ARRAY_BUFFER, jdata.nbytes, jdata, GL.GL_STATIC_DRAW)
				GL.glEnableVertexAttribArray(3)
				GL.glVertexAttribIPointer(3, 4, GL.GL_UNSIGNED_INT, 0, ctypes.c_void_p(0))

				has_idx, cnt = "indices" in prim, nv
				if has_idx:
					idxs = np.ascontiguousarray(VrmParser.accessor_data(gltf, blob, prim["indices"]), dtype=np.uint32)
					cnt = len(idxs)
					ebo = int(GL.glGenBuffers(1))
					self._vbos.append(ebo)
					GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, ebo)
					GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, idxs.nbytes, idxs, GL.GL_STATIC_DRAW)

				GL.glBindVertexArray(0)

				tid, color, a_mode, a_cut, dbl = 0, (1.0, 1.0, 1.0, 1.0), 0, 0.5, False
				if "material" in prim and 0 <= prim["material"] < len(materials):
					mi = prim["material"]
					mat = materials[mi]
					pbr = mat.get("pbrMetallicRoughness", {})
					if "baseColorFactor" in pbr:
						color = tuple(float(c) for c in pbr["baseColorFactor"])
					if "baseColorTexture" in pbr and 0 <= pbr["baseColorTexture"]["index"] < len(textures):
						tid = textures[pbr["baseColorTexture"]["index"]]
					if tid == 0 and mi < len(vrm0_mats):
						mp = vrm0_mats[mi]
						ti = mp.get("textureProperties", {}).get("_MainTex")
						if ti is not None and 0 <= ti < len(textures):
							tid = textures[ti]
						if "_Color" in mp.get("vectorProperties", {}):
							color = tuple(float(c) for c in mp["vectorProperties"]["_Color"])
					a_mode = {"OPAQUE": 0, "MASK": 1, "BLEND": 2}.get(mat.get("alphaMode", "OPAQUE"), 0)
					a_cut, dbl = float(mat.get("alphaCutoff", 0.5)), bool(mat.get("doubleSided", False))

				prims_out.append((
					vao, cnt, prim.get("mode", GL.GL_TRIANGLES), has_idx,
					tid, color, a_mode, a_cut, dbl, morph_tex_id, num_morphs, m_idx
				))
			mesh_prims[m_idx] = prims_out

		self.draw_calls = [
			(*e, nd.get("skin", -1), ni)
			for ni, nd in enumerate(self.nodes)
			if "mesh" in nd
			for e in mesh_prims.get(nd["mesh"], [])
		]
		# Render opaque/masked primitives first, alpha-blended primitives last
		self.draw_calls = [dc for dc in self.draw_calls if dc[6] != 2] + [dc for dc in self.draw_calls if dc[6] == 2]

	def _discover_vrma_clips_in_dir(self, vd: str):
		for fn in sorted(os.listdir(vd)):
			if fn.lower().endswith(".vrma"):
				try:
					self.LoadVRMA(os.path.join(vd, fn))
				except Exception:
					pass

		if self.clips:
			self.clip_idx = next(
				(i for t in ("sitgreet.vrma", "idle.vrma") for i, c in enumerate(self.clips) if c["name"].lower().split("#")[0] == t),
				0
			)
			self.clip_elapsed = 0.0
			self._current_clip_loop = True

	def _load_vrma_from_gltf(self, gltf: Dict[str, Any], blob: bytes, bname: str):
		snodes = gltf.get("nodes", [])
		sparent = [-1] * len(snodes)
		for i, nd in enumerate(snodes):
			for c in nd.get("children", []):
				sparent[c] = i

		strs = [VrmParser.node_trs(nd) for nd in snodes]
		sbt, sbr, sbs = [x[0] for x in strs], [x[1] for x in strs], [x[2] for x in strs]
		sgr, sgp = VrmParser.compute_rest_transforms(snodes, sparent, sbt, sbr, sbs)
		exts = gltf.get("extensions", {})
		src_vrm0 = ("VRMC_vrm" not in exts and "VRMC_vrm_animation" not in exts) and ("VRM" in exts)

		cq = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32) if (self.is_vrm0 != src_vrm0) else _QID.copy()
		cqi = Quat.conj(cq)

		vmap = VrmParser.bone_map(gltf)
		n2b = {ni: bn for bn, ni in vmap.items()}
		hscale = 1.0
		if "hips" in vmap and "hips" in self.bone_map and abs(float(sgp[vmap["hips"]][1])) > 1e-4:
			hscale = float(self.rest_gp[self.bone_map["hips"]][1]) / float(sgp[vmap["hips"]][1])

		anims = gltf.get("animations", [])

		for ai, anim in enumerate(anims):
			samps, tracks, min_t, max_t = anim.get("samplers", []), [], None, 0.0
			for ch in anim.get("channels", []):
				sn, path = ch["target"].get("node"), ch["target"].get("path")
				bn = n2b.get(sn)
				if path not in ("rotation", "translation", "scale") or bn not in self.bone_map:
					continue
				dn, sp = self.bone_map[bn], samps[ch["sampler"]]
				interp = sp.get("interpolation", "LINEAR")
				times = VrmParser.accessor_data(gltf, blob, sp["input"]).astype(np.float32)
				raw = VrmParser.accessor_data(gltf, blob, sp["output"]).astype(np.float32)
				vals = raw[1::3].copy() if (interp == "CUBICSPLINE" and len(raw) == len(times) * 3) else raw
				if len(times) == 0 or len(vals) != len(times):
					continue
				min_t = float(times[0]) if min_t is None else min(min_t, float(times[0]))
				max_t = max(max_t, float(times[-1]))

				if path == "rotation":
					r0i, g, gi, dp = Quat.conj(sbr[sn]), sgr[sn], Quat.conj(sgr[sn]), self.parent[dn]
					dpg = self.rest_gr[dp] if dp >= 0 else _QID.copy()
					dpgi = Quat.conj(dpg)
					vals = np.array([
						Quat.norm(Quat.mul(Quat.mul(Quat.mul(
							dpgi,
							Quat.mul(Quat.mul(cq, Quat.mul(Quat.mul(g, Quat.mul(r0i, Quat.norm(v))), gi)), cqi)
						), dpg), self.base_r[dn]))
						for v in vals
					], dtype=np.float32)
				elif path == "translation":
					if bn != "hips":
						continue
					sp_i, dp_i = sparent[sn], self.parent[dn]
					spg = sgr[sp_i] if sp_i >= 0 else _QID.copy()
					dpgi = Quat.conj(self.rest_gr[dp_i]) if dp_i >= 0 else _QID.copy()
					vals = np.array([
						self.base_t[dn] + Quat.rot(dpgi, Quat.rot(cq, Quat.rot(spg, v - sbt[sn])) * hscale)
						for v in vals
					], dtype=np.float32)

				tracks.append((dn, path, interp, times, vals))

			if tracks:
				dur = max(0.0, max_t - (min_t or 0.0))
				cname = bname if len(anims) == 1 else f"{bname}#{ai + 1}"
				# Replace existing clip if loaded with identical name
				self.clips = [c for c in self.clips if c["name"] != cname]
				self.clips.append({
					"name": cname,
					"tracks": tracks,
					"min_t": min_t or 0.0,
					"dur": dur,
					"play_dur": dur if dur > 0.0 else 3.0
				})

	def _eval_clip(self, clip: Dict[str, Any], t_eval: float):
		ct = [t.copy() for t in self.base_t]
		cr = [r.copy() for r in self.base_r]
		cs = [s.copy() for s in self.base_s]

		for ni, path, interp, times, vals in clip["tracks"]:
			if len(times) == 1 or t_eval <= float(times[0]):
				val = vals[0]
			elif t_eval >= float(times[-1]):
				val = vals[-1]
			else:
				idx = max(0, min(int(np.searchsorted(times, t_eval, side="right")) - 1, len(times) - 2))
				if interp == "STEP":
					val = vals[idx]
				else:
					sdt = float(times[idx + 1] - times[idx])
					a = float((t_eval - times[idx]) / sdt) if sdt > 1e-6 else 0.0
					val = Quat.slerp(vals[idx], vals[idx + 1], a) if path == "rotation" else (1.0 - a) * vals[idx] + a * vals[idx + 1]

			if path == "rotation":
				cr[ni] = val
			elif path == "translation":
				ct[ni] = val
			elif path == "scale":
				cs[ni] = val

		return ct, cr, cs

	def _switch_clip(self, new_idx: int, blend_duration: Optional[float] = None):
		if self.clips:
			bd = self.blend_duration if blend_duration is None else max(0.0, float(blend_duration))
			c = self.clips[self.clip_idx]
			if bd > 0.0:
				self.prev_pose = self._eval_clip(
					c,
					c["min_t"] + ((self.clip_elapsed % c["dur"]) if c["dur"] > 0.0 else 0.0)
				)
				self.blend_time = bd
			else:
				self.prev_pose = None
				self.blend_time = 0.0
			self.clip_idx = new_idx % len(self.clips)
			self.clip_elapsed = 0.0

	def _apply_world_delta(self, cr: List[np.ndarray], bone_name: str, wq: np.ndarray):
		ni = self.bone_map.get(bone_name)
		if ni is None:
			return
		pi = self.parent[ni]
		if pi >= 0:
			r, anc = cr[pi], self.parent[pi]
			while anc >= 0:
				r = Quat.mul(cr[anc], r)
				anc = self.parent[anc]
			p_cur = Quat.norm(r)
			ld = Quat.mul(Quat.mul(Quat.conj(p_cur), wq), p_cur)
		else:
			ld = wq
		cr[ni] = Quat.norm(Quat.mul(ld, cr[ni]))

	def _compute_pose(self, dt: float, tyaw: float, tpitch: float, elapsed: float = 0.0):
		anim_dt = 0.0 if self.anim_paused else (dt * self.anim_speed)

		if self.anim_enabled and self.clips:
			self.clip_elapsed += anim_dt
			c = self.clips[self.clip_idx]
			if self.auto_cycle and len(self.clips) > 1 and self.clip_elapsed >= c["play_dur"]:
				finished_name = c["name"]
				self.prev_pose = self._eval_clip(c, c["min_t"] + c["dur"])
				self.blend_time = self.blend_duration
				self.clip_idx = (self.clip_idx + 1) % len(self.clips)
				self.clip_elapsed = 0.0
				c = self.clips[self.clip_idx]
				if self.on_clip_end is not None:
					self.on_clip_end(self, finished_name)
			elif c["dur"] > 0.0 and self.clip_elapsed >= c["dur"]:
				finished_name = c["name"]
				if not self._current_clip_loop and not c["name"].lower().startswith("idle.vrma"):
					if self.on_clip_end is not None:
						self.on_clip_end(self, finished_name)
					if self._return_to_idle_on_end and any(cl["name"].lower().startswith("idle") for cl in self.clips):
						self.PlayClip("Idle.vrma", loop=True)
						c = self.clips[self.clip_idx]
					else:
						self.clip_elapsed = c["dur"]
				else:
					ct0, cr0, _ = self._eval_clip(c, c["min_t"])
					ct1, cr1, _ = self._eval_clip(c, c["min_t"] + c["dur"])
					is_seamless = all(float(np.dot(r0, r1)) > 0.999 for r0, r1 in zip(cr0, cr1))
					if not is_seamless and self.blend_duration > 0.0:
						self.prev_pose = self._eval_clip(c, c["min_t"] + c["dur"])
						self.blend_time = self.blend_duration
					self.clip_elapsed %= c["dur"]
					if self.on_clip_end is not None:
						self.on_clip_end(self, finished_name)

			t_eval = c["min_t"] + (
				min(self.clip_elapsed, c["dur"]) if (not self._current_clip_loop and c["dur"] > 0.0)
				else ((self.clip_elapsed % c["dur"]) if c["dur"] > 0.0 else 0.0)
			)
			ct, cr, cs = self._eval_clip(c, t_eval)

			if self.blend_time > 0.0 and self.prev_pose is not None:
				self.blend_time = max(0.0, self.blend_time - dt)
				a = 1.0 - (self.blend_time / max(1e-6, self.blend_duration))
				pt, pr, ps = self.prev_pose
				for i in range(self.num_nodes):
					ct[i] = (1.0 - a) * pt[i] + a * ct[i]
					cr[i] = Quat.slerp(pr[i], cr[i], a)
					cs[i] = (1.0 - a) * ps[i] + a * cs[i]
				if self.blend_time <= 0.0:
					self.prev_pose = None
		else:
			ct = [t.copy() for t in self.base_t]
			cr = [r.copy() for r in self.base_r]
			cs = [s.copy() for s in self.base_s]
			for side, zs in (("leftUpperArm", 1.0), ("rightUpperArm", -1.0)):
				ai = self.bone_map.get(side)
				if ai is not None:
					cr[ai] = Quat.norm(Quat.mul(self.base_r[ai], Quat.euler(0.0, 0.0, zs * 1.15)))

		# Subtle procedural chest/spine breathing
		if self.auto_breath and self.breath_intensity > 0.0:
			breath_wave = math.sin(elapsed * 1.65) * 0.012 * self.breath_intensity
			self._apply_world_delta(cr, "chest", Quat.euler(0.0, breath_wave, 0.0))

		# Apply procedural bone overrides (additive or absolute)
		for bone_name, (rot_q, additive) in self._bone_rot_overrides.items():
			ni = self.bone_map.get(bone_name)
			if ni is not None:
				if additive:
					cr[ni] = Quat.norm(Quat.mul(cr[ni], rot_q))
				else:
					cr[ni] = rot_q.copy()

		for bone_name, (trans_v, additive) in self._bone_trans_overrides.items():
			ni = self.bone_map.get(bone_name)
			if ni is not None:
				if additive:
					ct[ni] = ct[ni] + trans_v
				else:
					ct[ni] = trans_v.copy()

		# Smooth head/neck/eye tracking
		sm = 1.0 - math.exp(-10.0 * max(0.0, min(dt, 0.1)))
		self.cur_yaw += (tyaw - self.cur_yaw) * sm
		self.cur_pitch += (tpitch - self.cur_pitch) * sm
		self._apply_world_delta(cr, "neck", Quat.euler(self.cur_yaw * 0.35, self.cur_pitch * 0.35))
		self._apply_world_delta(cr, "head", Quat.euler(self.cur_yaw * 0.55, self.cur_pitch * 0.55))
		eq = Quat.euler(self.cur_yaw * 0.25, self.cur_pitch * 0.25)
		self._apply_world_delta(cr, "leftEye", eq)
		self._apply_world_delta(cr, "rightEye", eq)

		gm = [None] * self.num_nodes

		def get_g(i):
			if gm[i] is None:
				p = self.parent[i]
				lm = VrmParser.trs_to_mat4(ct[i], cr[i], cs[i])
				gm[i] = get_g(p) @ lm if p >= 0 else lm
			return gm[i]

		for i in range(self.num_nodes):
			get_g(i)

		skin_mats = [
			np.empty((0, 4, 4), dtype=np.float32) if not joints else (
				np.stack([gm[ni] for ni in joints], axis=0) @ ibm
			).astype(np.float32, copy=False)
			for joints, ibm in self.skins
		]
		return skin_mats, gm

	@staticmethod
	def _perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
		f = 1.0 / np.tan(np.radians(fov_deg) / 2.0)
		return np.array([
			[f / aspect, 0, 0, 0],
			[0, f, 0, 0],
			[0, 0, (far + near) / (near - far), (2 * far * near) / (near - far)],
			[0, 0, -1, 0]
		], dtype=np.float32)

	@staticmethod
	def _look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
		diff = target - eye
		norm = np.linalg.norm(diff)
		if norm < 1e-6:
			diff = np.array([0.0, 0.0, -1.0], dtype=np.float32)
			norm = 1.0
		f = diff / norm
		up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
		s = np.cross(f, up)
		sn = np.linalg.norm(s)
		if sn < 1e-6:
			s = np.array([1.0, 0.0, 0.0], dtype=np.float32)
		else:
			s /= sn
		u = np.cross(s, f)
		return np.array([
			[s[0], s[1], s[2], -np.dot(s, eye)],
			[u[0], u[1], u[2], -np.dot(u, eye)],
			[-f[0], -f[1], -f[2], np.dot(f, eye)],
			[0, 0, 0, 1]
		], dtype=np.float32)


Model = VRMModel


# =============================================================================
# 6. LIVE2D-STYLE MODULE-LEVEL FUNCTIONS & DROP-IN HELPERS
# =============================================================================

def init() -> bool:
	return True


def glInit() -> bool:
	if GL is not None:
		GL.glEnable(GL.GL_DEPTH_TEST)
		GL.glEnable(GL.GL_BLEND)
		GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)
	return True


def dispose():
	global _ACTIVE_VRM_MODEL
	if _ACTIVE_VRM_MODEL:
		_ACTIVE_VRM_MODEL.Release()
		_ACTIVE_VRM_MODEL = None
	VRM_CACHE.clear()
	VRMA_CACHE.clear()


def loadVRM(path: str) -> Optional[Dict[str, Any]]:
	if not os.path.exists(path):
		return None
	try:
		gltf, blob = VrmParser.read_glb(path)
		VRM_CACHE[path] = {"path": path, "gltf": gltf, "blob": blob}
		return VRM_CACHE[path]
	except Exception:
		return None


def loadVRMA(path: str) -> Optional[Dict[str, Any]]:
	if not os.path.exists(path):
		return None
	try:
		gltf, blob = VrmParser.read_glb(path)
		VRMA_CACHE[path] = {"path": path, "gltf": gltf, "blob": blob}
		return VRMA_CACHE[path]
	except Exception:
		return None


def playVRM(path: str) -> bool:
	m = get_active_vrm_model()
	return m.LoadModel(path) if m else False


def playVRMA(anim_name: str, loop: Optional[bool] = None) -> bool:
	m = get_active_vrm_model()
	return m.PlayClip(anim_name, loop=loop) if m else False


def mouthMovement(state: int):
	m = get_active_vrm_model()
	if m:
		m.SetSpeakingMouth(state == 1)


def headMovement(state: int):
	global _GLOBAL_HEAD_FOLLOWING
	_GLOBAL_HEAD_FOLLOWING = (state == 1)
	m = get_active_vrm_model()
	if m:
		m.SetHeadFollowing(state == 1)


def setExpression(name: str, weight: float, duration: float = 0.0) -> bool:
	m = get_active_vrm_model()
	return m.SetExpression(name, weight, duration=duration) if m else False


def setLighting(**kwargs):
	m = get_active_vrm_model()
	if m:
		m.SetLighting(**kwargs)


def setOutline(enabled: bool = True, **kwargs):
	m = get_active_vrm_model()
	if m:
		m.SetOutline(enabled=enabled, **kwargs)


def setCamera(**kwargs):
	m = get_active_vrm_model()
	if m:
		m.SetCamera(**kwargs)