#!/usr/bin/env python3
"""
=============================================================================
Simplified VRM 3D Avatar Rendering Engine (vrm_viewer.py)
=============================================================================
Streamlined build for VRoid Studio VRM 0.x & 1.0 models:
1. Simple, clean mouth open/close loop (SetSpeakingMouth / SetMouthOpen)
   - Uses ONLY the single primary mouth-open target ('aa' / 'Fcl_MTH_A')
	 with no multi-vowel mixing or expression stacking.
   - Smoothly loops open -> close with natural cadence while speaking.
2. Simple, clean auto-blink (SetAutoBlink)
   - Uses ONLY the primary blink target ('blink' / 'Fcl_EYE_Close').
   - Smooth eyelid close -> brief hold -> open every ~3–5 seconds.
3. Fixed per-primitive morph texture binding (prevents face mesh distortion).
=============================================================================
"""

from __future__ import annotations

import os
import math
import time
import json
import io
import base64
import random
import struct
import ctypes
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
# 1. GLOBALS & CONSTANTS
# =============================================================================

VRM_CACHE: Dict[str, Dict[str, Any]] = {}
VRMA_CACHE: Dict[str, Dict[str, Any]] = {}
_ACTIVE_VRM_MODEL: Optional["VRMModel"] = None
_GLOBAL_HEAD_FOLLOWING: bool = True
_GLOBAL_IDLE_CLIP: Optional[Union[str, int]] = None

MAX_MORPH_TARGETS: int = 16
MORPH_TEX_WIDTH: int = 1024

_EXPRESSION_ALIASES: Dict[str, Tuple[str, ...]] = {
	"aa": ("aa", "a", "fcl_mth_a", "mth_a", "mouth_a", "mouthopen", "parammouthopeny"),
	"blink": ("blink", "fcl_eye_close", "eye_close", "eyeclosed", "eyesclosed", "parameyelopen"),
	"happy": ("happy", "joy", "fcl_all_joy"),
	"angry": ("angry", "fcl_all_angry"),
	"sad": ("sad", "sorrow", "fcl_all_sorrow"),
	"relaxed": ("relaxed", "fun", "fcl_all_fun"),
	"surprised": ("surprised", "surprise", "fcl_all_surprised"),
	"neutral": ("neutral", "fcl_all_neutral"),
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
		x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
		n = math.sqrt(x * x + y * y + z * z + w * w)
		if n < 1e-6:
			return _QID.copy()
		inv = 1.0 / n
		out = np.empty(4, dtype=np.float32)
		out[0], out[1], out[2], out[3] = x * inv, y * inv, z * inv, w * inv
		return out

	@staticmethod
	def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
		x1, y1, z1, w1 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
		x2, y2, z2, w2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
		out = np.empty(4, dtype=np.float32)
		out[0] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
		out[1] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
		out[2] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
		out[3] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
		return out

	@staticmethod
	def conj(q: np.ndarray) -> np.ndarray:
		out = np.empty(4, dtype=np.float32)
		out[0], out[1], out[2], out[3] = -float(q[0]), -float(q[1]), -float(q[2]), float(q[3])
		return out

	@staticmethod
	def rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
		# Direct Rodrigues quaternion-vector formula: zero intermediate Quat.mul/conj calls!
		qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
		vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
		tx = 2.0 * (qy * vz - qz * vy)
		ty = 2.0 * (qz * vx - qx * vz)
		tz = 2.0 * (qx * vy - qy * vx)
		out = np.empty(3, dtype=np.float32)
		out[0] = vx + qw * tx + (qy * tz - qz * ty)
		out[1] = vy + qw * ty + (qz * tx - qx * tz)
		out[2] = vz + qw * tz + (qx * ty - qy * tx)
		return out

	@staticmethod
	def euler(yaw: float, pitch: float, roll: float = 0.0) -> np.ndarray:
		cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
		cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
		cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
		out = np.empty(4, dtype=np.float32)
		out[0] = cy * sp * cr + sy * cp * sr
		out[1] = sy * cp * cr - cy * sp * sr
		out[2] = cy * cp * sr - sy * sp * cr
		out[3] = cy * cp * cr + sy * sp * sr
		return out

	@staticmethod
	def from_to(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
		fx, fy, fz = float(v_from[0]), float(v_from[1]), float(v_from[2])
		tx, ty, tz = float(v_to[0]), float(v_to[1]), float(v_to[2])
		n1 = math.sqrt(fx * fx + fy * fy + fz * fz)
		n2 = math.sqrt(tx * tx + ty * ty + tz * tz)
		if n1 < 1e-6 or n2 < 1e-6:
			return _QID.copy()
		ux, uy, uz = fx / n1, fy / n1, fz / n1
		vx, vy, vz = tx / n2, ty / n2, tz / n2
		dot = ux * vx + uy * vy + uz * vz
		if dot >= 0.99999:
			return _QID.copy()
		out = np.empty(4, dtype=np.float32)
		if dot <= -0.99999:
			if abs(ux) <= 0.9:
				ax, ay, az = 0.0, uz, -uy
			else:
				ax, ay, az = -uz, 0.0, ux
			inv = 1.0 / max(1e-6, math.sqrt(ax * ax + ay * ay + az * az))
			out[0], out[1], out[2], out[3] = ax * inv, ay * inv, az * inv, 0.0
			return out
		cx = uy * vz - uz * vy
		cy = uz * vx - ux * vz
		cz = ux * vy - uy * vx
		cw = 1.0 + dot
		inv = 1.0 / max(1e-6, math.sqrt(cx * cx + cy * cy + cz * cz + cw * cw))
		out[0], out[1], out[2], out[3] = cx * inv, cy * inv, cz * inv, cw * inv
		return out

	@staticmethod
	def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
		x0, y0, z0, w0 = float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3])
		x1, y1, z1, w1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
		n0 = math.sqrt(x0 * x0 + y0 * y0 + z0 * z0 + w0 * w0)
		n1 = math.sqrt(x1 * x1 + y1 * y1 + z1 * z1 + w1 * w1)
		if n0 >= 1e-6:
			inv0 = 1.0 / n0
			x0, y0, z0, w0 = x0 * inv0, y0 * inv0, z0 * inv0, w0 * inv0
		if n1 >= 1e-6:
			inv1 = 1.0 / n1
			x1, y1, z1, w1 = x1 * inv1, y1 * inv1, z1 * inv1, w1 * inv1
		dot = x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1
		if dot < 0.0:
			x1, y1, z1, w1, dot = -x1, -y1, -z1, -w1, -dot
		if dot > 0.9995:
			rx = x0 + t * (x1 - x0)
			ry = y0 + t * (y1 - y0)
			rz = z0 + t * (z1 - z0)
			rw = w0 + t * (w1 - w0)
		else:
			th0 = math.acos(max(-1.0, min(1.0, dot)))
			s0 = math.sin(th0)
			th = th0 * t
			k0 = math.cos(th) - dot * math.sin(th) / s0
			k1 = math.sin(th) / s0
			rx = k0 * x0 + k1 * x1
			ry = k0 * y0 + k1 * y1
			rz = k0 * z0 + k1 * z1
			rw = k0 * w0 + k1 * w1
		inv = 1.0 / max(1e-6, math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw))
		out = np.empty(4, dtype=np.float32)
		out[0], out[1], out[2], out[3] = rx * inv, ry * inv, rz * inv, rw * inv
		return out

	@staticmethod
	def from_mat3(R: np.ndarray) -> np.ndarray:
		r00, r01, r02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
		r10, r11, r12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
		r20, r21, r22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
		tr = r00 + r11 + r22
		if tr > 0.0:
			s = math.sqrt(tr + 1.0) * 2.0
			qx, qy, qz, qw = (r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s, 0.25 * s
		elif r00 > r11 and r00 > r22:
			s = math.sqrt(max(1e-12, 1.0 + r00 - r11 - r22)) * 2.0
			qx, qy, qz, qw = 0.25 * s, (r01 + r10) / s, (r02 + r20) / s, (r21 - r12) / s
		elif r11 > r22:
			s = math.sqrt(max(1e-12, 1.0 + r11 - r00 - r22)) * 2.0
			qx, qy, qz, qw = (r01 + r10) / s, 0.25 * s, (r12 + r21) / s, (r02 - r20) / s
		else:
			s = math.sqrt(max(1e-12, 1.0 + r22 - r00 - r11)) * 2.0
			qx, qy, qz, qw = (r02 + r20) / s, (r12 + r21) / s, 0.25 * s, (r10 - r01) / s
		inv = 1.0 / max(1e-6, math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw))
		out = np.empty(4, dtype=np.float32)
		out[0], out[1], out[2], out[3] = qx * inv, qy * inv, qz * inv, qw * inv
		return out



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
		x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
		sx, sy, sz = float(s[0]), float(s[1]), float(s[2])
		x2, y2, z2 = x + x, y + y, z + z
		xx, xy, xz = x * x2, x * y2, x * z2
		yy, yz, zz = y * y2, y * z2, z * z2
		wx, wy, wz = w * x2, w * y2, w * z2
		out = np.empty((4, 4), dtype=np.float32)
		out[0, 0] = (1.0 - (yy + zz)) * sx; out[0, 1] = (xy - wz) * sy; out[0, 2] = (xz + wy) * sz; out[0, 3] = t[0]
		out[1, 0] = (xy + wz) * sx; out[1, 1] = (1.0 - (xx + zz)) * sy; out[1, 2] = (yz - wx) * sz; out[1, 3] = t[1]
		out[2, 0] = (xz - wy) * sx; out[2, 1] = (yz + wx) * sy; out[2, 2] = (1.0 - (xx + yy)) * sz; out[2, 3] = t[2]
		out[3, 0] = 0.0; out[3, 1] = 0.0; out[3, 2] = 0.0; out[3, 3] = 1.0
		return out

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
uniform float u_morph_weights[16];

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

VERTEX_SHADER = DEFAULT_VERTEX_SHADER
FRAGMENT_SHADER = DEFAULT_FRAGMENT_SHADER


class VrmShaderManager:
	BUILTIN_UNIFORM_NAMES = (
		"u_mvp", "u_model", "u_node_mat", "u_bone_tex", "u_bone_tex_2d", "u_num_bones",
		"u_has_skin", "u_use_bone_tex_2d",
		"u_tex", "u_has_tex", "u_base_color", "u_alpha_mode", "u_alpha_cutoff",
		"u_is_outline", "u_outline_width", "u_outline_color", "u_outline_tint_albedo",
		"u_morph_tex", "u_num_morphs", "u_morph_tex_width", "u_morph_weights", "u_morph_weights[0]",
		"u_light_dir", "u_light_color", "u_ambient_color", "u_shadow_tint",
		"u_shadow_threshold", "u_shadow_softness", "u_rim_color", "u_rim_strength", "u_rim_power",
	)
	UNIFORM_NAMES = BUILTIN_UNIFORM_NAMES

	def __init__(self, vertex_src: Optional[str] = None, fragment_src: Optional[str] = None):
		self.program: Optional[int] = None
		self.vertex_src: str = vertex_src if vertex_src is not None else VERTEX_SHADER
		self.fragment_src: str = fragment_src if fragment_src is not None else FRAGMENT_SHADER
		self.uniforms: Dict[str, int] = {}

	def compile(self, vertex_src: Optional[str] = None, fragment_src: Optional[str] = None) -> int:
		if compileProgram is None or GL is None:
			raise RuntimeError("PyOpenGL is not available")
		v_src = vertex_src if vertex_src is not None else self.vertex_src
		f_src = fragment_src if fragment_src is not None else self.fragment_src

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
		if self.uniforms.get("u_morph_weights", -1) < 0 and self.uniforms.get("u_morph_weights[0]", -1) >= 0:
			self.uniforms["u_morph_weights"] = self.uniforms["u_morph_weights[0]"]
		return self.program

	def release(self):
		if self.program and GL is not None:
			_try(GL.glDeleteProgram, self.program)
		self.program = None
		self.uniforms.clear()


# =============================================================================
# 5. SIMPLE MOUTH OPEN/CLOSE LOOP & BLINK CONTROLLER
# =============================================================================

class _SimpleMouthAndBlink:
	"""
	Minimalist, rock-solid controller for just two things:
	  1. Simple natural blinking (auto_blink -> single 'blink' morph weight 0..1)
	  2. Simple open/close mouth loop (SetSpeakingMouth -> single 'aa' morph weight 0..1)
	"""

	def __init__(self):
		# Blink state
		self.auto_blink: bool = True
		self._blink_timer: float = 2.5
		self._blink_t: float = 0.0
		self._blink_phase: str = "idle"	 # "idle" | "closing" | "hold" | "opening"
		self.blink_weight: float = 0.0

		# Mouth open/close loop state
		self.speaking: bool = False
		self._cycle_t: float = 0.0
		self._cycle_dur: float = 0.24
		self._cycle_peak: float = 0.65
		self._manual_mouth: float = 0.0
		self.mouth_weight: float = 0.0

	def reset(self):
		self._blink_timer = 2.2
		self._blink_t = 0.0
		self._blink_phase = "idle"
		self.blink_weight = 0.0
		self.speaking = False
		self._cycle_t = 0.0
		self._cycle_dur = 0.24
		self._cycle_peak = 0.65
		self._manual_mouth = 0.0
		self.mouth_weight = 0.0

	def set_speaking(self, active: bool):
		active = bool(active)
		if active and not self.speaking:
			self._cycle_t = 0.0
			self._next_mouth_cycle()
		elif not active:
			self._manual_mouth = 0.0
		self.speaking = active

	def set_mouth_open(self, amount: float):
		self.speaking = False
		self._manual_mouth = max(0.0, min(1.0, float(amount)))

	def _next_mouth_cycle(self):
		# Occasional natural pause between words, otherwise smooth open -> close cycle
		if random.random() < 0.20:
			self._cycle_dur = random.uniform(0.11, 0.18)
			self._cycle_peak = 0.0
		else:
			self._cycle_dur = random.uniform(0.18, 0.30)
			self._cycle_peak = random.uniform(0.45, 0.80)

	def step(self, dt: float) -> Tuple[float, float]:
		# --- 1. Simple Blink ---
		if self.auto_blink:
			if self._blink_phase == "idle":
				self._blink_timer -= dt
				if self._blink_timer <= 0.0:
					self._blink_phase = "closing"
					self._blink_t = 0.0
			elif self._blink_phase == "closing":
				self._blink_t += dt
				u = min(1.0, self._blink_t / 0.065)
				self.blink_weight = u * u * (3.0 - 2.0 * u)
				if u >= 1.0:
					self._blink_phase = "hold"
					self._blink_t = 0.0
			elif self._blink_phase == "hold":
				self._blink_t += dt
				self.blink_weight = 1.0
				if self._blink_t >= 0.035:
					self._blink_phase = "opening"
					self._blink_t = 0.0
			elif self._blink_phase == "opening":
				self._blink_t += dt
				u = min(1.0, self._blink_t / 0.095)
				self.blink_weight = 1.0 - (u * u * (3.0 - 2.0 * u))
				if u >= 1.0:
					self.blink_weight = 0.0
					self._blink_phase = "idle"
					self._blink_timer = random.uniform(2.6, 5.2)
		else:
			self._blink_phase = "idle"
			self.blink_weight = 0.0

		# --- 2. Simple Open -> Close Mouth Loop ---
		if self.speaking:
			self._cycle_t += dt
			if self._cycle_t >= self._cycle_dur:
				self._cycle_t = 0.0
				self._next_mouth_cycle()
			p = min(1.0, self._cycle_t / max(1e-4, self._cycle_dur))
			# Raised cosine curve: 0 -> peak -> 0 smoothly
			target_mouth = self._cycle_peak * (0.5 - 0.5 * math.cos(2.0 * math.pi * p))
		else:
			target_mouth = self._manual_mouth

		smooth = 1.0 - math.exp(-dt * 26.0)
		self.mouth_weight += (target_mouth - self.mouth_weight) * smooth
		if abs(target_mouth - self.mouth_weight) < 0.002:
			self.mouth_weight = target_mouth

		return self.blink_weight, self.mouth_weight


# =============================================================================
# 6. CORE VRM MODEL ENGINE
# =============================================================================

class VRMModel:
	_LEFT_ARM_BONES = (
		"leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand",
		"leftThumbMetacarpal", "leftThumbProximal", "leftThumbIntermediate", "leftThumbDistal",
		"leftIndexProximal", "leftIndexIntermediate", "leftIndexDistal",
		"leftMiddleProximal", "leftMiddleIntermediate", "leftMiddleDistal",
		"leftRingProximal", "leftRingIntermediate", "leftRingDistal",
		"leftLittleProximal", "leftLittleIntermediate", "leftLittleDistal",
	)
	_RIGHT_ARM_BONES = (
		"rightShoulder", "rightUpperArm", "rightLowerArm", "rightHand",
		"rightThumbMetacarpal", "rightThumbProximal", "rightThumbIntermediate", "rightThumbDistal",
		"rightIndexProximal", "rightIndexIntermediate", "rightIndexDistal",
		"rightMiddleProximal", "rightMiddleIntermediate", "rightMiddleDistal",
		"rightRingProximal", "rightRingIntermediate", "rightRingDistal",
		"rightLittleProximal", "rightLittleIntermediate", "rightLittleDistal",
	)
	_LOWER_BONES = (
		"hips",
		"leftUpperLeg", "leftLowerLeg", "leftFoot", "leftToes",
		"rightUpperLeg", "rightLowerLeg", "rightFoot", "rightToes",
	)
	_TORSO_BONES = ("spine", "chest", "upperChest")
	_HEAD_BONES = ("neck", "head", "jaw", "leftEye", "rightEye")
	BONE_MASK_PRESETS: Dict[str, Tuple[str, ...]] = {
		"lower": _LOWER_BONES,
		"lower_body": _LOWER_BONES,
		"torso": _TORSO_BONES,
		"head": _HEAD_BONES,
		"left_arm": _LEFT_ARM_BONES,
		"right_arm": _RIGHT_ARM_BONES,
		"arms": _LEFT_ARM_BONES + _RIGHT_ARM_BONES,
		"upper": _TORSO_BONES + _HEAD_BONES + _LEFT_ARM_BONES + _RIGHT_ARM_BONES,
		"upper_body": _TORSO_BONES + _HEAD_BONES + _LEFT_ARM_BONES + _RIGHT_ARM_BONES,
	}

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
		self.spring_chains: List[Dict[str, Any]] = []
		self.spring_colliders: List[Dict[str, Any]] = []
		self.spring_sensitivity: float = 5.0

		self.draw_calls: List[Any] = []
		self._vaos: List[int] = []
		self._vbos: List[int] = []
		self._textures: List[int] = []
		self.bone_buf: int = 0
		self.bone_tex: int = 0
		self._use_bone_tex_2d: bool = False

		self.shader_mgr: VrmShaderManager = VrmShaderManager(vertex_src=vertex_src, fragment_src=fragment_src)
		self.on_before_draw: Optional[Callable[["VRMModel"], None]] = None
		self.on_after_draw: Optional[Callable[["VRMModel"], None]] = None

		self.light_dir: Tuple[float, float, float] = (0.4, 0.8, 1.0)
		self.light_color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
		self.ambient_color: Tuple[float, float, float] = (0.0, 0.0, 0.0)
		self.shadow_tint: Tuple[float, float, float] = (0.58, 0.42, 0.78)
		self.shadow_threshold: float = 0.05
		self.shadow_softness: float = 0.15
		self.rim_color: Tuple[float, float, float] = (0.32, 0.14, 0.52)
		self.rim_strength: float = 0.25
		self.rim_power: float = 4.0

		self.outline_enabled: bool = False
		self.outline_width: float = 0.0025
		self.outline_color: Tuple[float, float, float] = (0.22, 0.14, 0.32)
		self.outline_tint_albedo: bool = True

		# Simple mouth & blink controller + optional expressions
		self._face: _SimpleMouthAndBlink = _SimpleMouthAndBlink()
		self._expressions: Dict[str, Dict[str, Any]] = {}
		self._expr_canonical: Dict[str, str] = {}
		self._expr_weights: Dict[str, float] = {}
		self._expr_targets: Dict[str, float] = {}
		self._expr_fade_speed: Dict[str, float] = {}
		self._mesh_morph_weights: Dict[int, np.ndarray] = {}

		self.clips: List[Dict[str, Any]] = []
		self.clip_idx: int = 0
		self.clip_elapsed: float = 0.0
		self._idle_clip_spec: Optional[Union[str, int]] = _GLOBAL_IDLE_CLIP
		self._idle_clip_idx: int = 0
		self.blend_duration: float = 0.35
		self.blend_time: float = 0.0
		self._active_blend_duration: float = 0.35
		self.prev_pose: Optional[Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]] = None
		self.layers: List[Dict[str, Any]] = []
		self.anim_enabled: bool = True
		self.anim_paused: bool = False
		self.anim_speed: float = 1.0
		self.auto_cycle: bool = False
		self._current_clip_loop: bool = True
		self._return_to_idle_on_end: bool = True
		self._clip_ended_fired: bool = False
		self.on_clip_end: Optional[Callable[["VRMModel", str], None]] = None

		self.head_following: bool = _GLOBAL_HEAD_FOLLOWING
		self.auto_breath: bool = True
		self.breath_intensity: float = 1.0
		self.spring_enabled: bool = True

		self.cur_yaw: float = 0.0
		self.cur_pitch: float = 0.0
		self.target_yaw: float = 0.0
		self.target_pitch: float = 0.0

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

	@property
	def auto_blink(self) -> bool:
		return self._face.auto_blink

	@auto_blink.setter
	def auto_blink(self, value: bool):
		self._face.auto_blink = bool(value)

	@property
	def mouth_weight(self) -> float:
		return self._face.mouth_weight

	@mouth_weight.setter
	def mouth_weight(self, value: float):
		self._face.set_mouth_open(value)

	@property
	def blink_weight(self) -> float:
		return self._face.blink_weight

	@property
	def base_loop(self) -> bool:
		return self._current_clip_loop

	@base_loop.setter
	def base_loop(self, value: bool):
		self.SetBaseLoop(bool(value))

	def __enter__(self) -> "VRMModel":
		return self

	def __exit__(self, exc_type, exc_val, exc_tb):
		self.Release()
		return False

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

	def _finalize_model_load(
		self,
		gltf: Dict[str, Any],
		blob: bytes,
		source_label: str,
		discover_dir: Optional[str] = None,
		anim_paths: Optional[Sequence[str]] = None,
		idle_clip: Optional[Union[str, int]] = None,
	):
		if self.shader_mgr.program is None:
			if GL is None:
				raise RuntimeError("PyOpenGL/OpenGL context unavailable")
			self.shader_mgr.compile()
		self._init_bone_buffers()
		self._load_vrm_geometry_from_gltf(gltf, blob)
		self._parse_vrm_spring_bones(gltf)
		self.current_model_path = source_label
		self.yaw = (math.pi if self.is_vrm0 else 0.0) + math.radians(-10)
		self.pitch_sign = 1.0 if self.is_vrm0 else -1.0

		if anim_paths is not None:
			for ap in anim_paths:
				try:
					self._load_vrma(ap)
				except Exception as exc:
					print(f"Skipping {os.path.basename(ap)}: {exc}")
		elif discover_dir and os.path.isdir(discover_dir):
			self._discover_vrma_clips_in_dir(discover_dir)

		if idle_clip is not None:
			self._idle_clip_spec = idle_clip
		elif self._idle_clip_spec is None and _GLOBAL_IDLE_CLIP is not None:
			self._idle_clip_spec = _GLOBAL_IDLE_CLIP

		if self.clips:
			self._idle_clip_idx = 0
			self.clip_idx = 0
			self.clip_elapsed = 0.0
			self._current_clip_loop = True
			if self._idle_clip_spec is not None:
				self.SetIdle(self._idle_clip_spec, play_now=True, blend_duration=0.0)

		self.skin_mats, self.global_mats = self._compute_pose(0.0, 0.0, 0.0)
		self.skin_tbos = [np.ascontiguousarray(m.transpose(0, 2, 1), dtype=np.float32) for m in self.skin_mats]
		set_active_vrm_model(self)

	def LoadModel(
		self,
		filepath: str,
		anim_paths: Optional[Sequence[str]] = None,
		idle_clip: Optional[Union[str, int]] = None,
	) -> bool:
		if not os.path.exists(filepath):
			return False
		self.Release(release_shader=False)
		gltf, blob = VrmParser.read_glb(filepath)
		vd = os.path.dirname(os.path.abspath(filepath))
		self._finalize_model_load(
			gltf,
			blob,
			filepath,
			discover_dir=vd,
			anim_paths=anim_paths,
			idle_clip=idle_clip,
		)
		return True

	def LoadModelJson(
		self,
		filepath: str,
		anim_paths: Optional[Sequence[str]] = None,
		idle_clip: Optional[Union[str, int]] = None,
	) -> bool:
		return self.LoadModel(filepath, anim_paths=anim_paths, idle_clip=idle_clip)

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

	def _resolve_expression_name(self, name: str) -> Optional[str]:
		key = str(name).strip().lower()
		if key in self._expr_canonical:
			return self._expr_canonical[key]
		for alias in _EXPRESSION_ALIASES.get(key, ()):
			if alias in self._expr_canonical:
				return self._expr_canonical[alias]
		for canon_key, orig_name in self._expr_canonical.items():
			if canon_key.endswith("_" + key) or canon_key.endswith("." + key):
				return orig_name
		return None

	def SetExpression(self, name: str, weight: float, duration: float = 0.0) -> bool:
		canon = self._resolve_expression_name(name)
		if canon is None:
			return False
		w = max(0.0, min(1.0, float(weight)))
		self._expr_targets[canon] = w
		if duration <= 1e-4:
			self._expr_weights[canon] = w
			self._expr_fade_speed[canon] = 0.0
		else:
			self._expr_fade_speed[canon] = 1.0 / float(duration)
		return True

	# Simple Mouth & Blink Controls
	def SetMouthOpen(self, value: float):
		"""Manually open mouth to `value` in [0.0, 1.0]."""
		self._face.set_mouth_open(value)

	def OpenMouth(self, amount: float = 0.7):
		"""Convenience helper to open the mouth."""
		self._face.set_mouth_open(amount)

	def CloseMouth(self):
		"""Convenience helper to close the mouth."""
		self._face.set_mouth_open(0.0)

	def SetSpeakingMouth(self, active: bool):
		"""Start or stop a natural open -> close mouth loop."""
		self._face.set_speaking(active)

	def SetAutoBlink(self, enable: bool):
		"""Enable or disable simple periodic blinking."""
		self.auto_blink = bool(enable)

	def SetAutoBreath(self, enable: bool):
		self.auto_breath = bool(enable)

	def SetBreathIntensity(self, intensity: float):
		self.breath_intensity = max(0.0, min(3.0, float(intensity)))

	def SetHeadFollowing(self, enable: bool):
		self.head_following = bool(enable)

	def SetOutline(self, enabled: bool = True, **kwargs):
		self.outline_enabled = bool(enabled)
		if "width" in kwargs:
			self.outline_width = max(0.0, float(kwargs["width"]))
		if "color" in kwargs:
			c = kwargs["color"]
			self.outline_color = (float(c[0]), float(c[1]), float(c[2]))

	def Drag(self, x: float, y: float):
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

	def SetParamById(self, param_id: str, value: float, weight: float = 1.0):
		pid = str(param_id).lower()
		val = float(value) * float(weight)
		if "mouth" in pid or pid in ("parammouthopeny", "parammouthform", "aa"):
			self._face.set_mouth_open(val)

	def SetParameterValue(self, param_id: str, value: float, weight: float = 1.0):
		self.SetParamById(param_id, value, weight)

	def SetSaveParamById(self, param_id: str, value: float, weight: float = 1.0):
		self.SetParamById(param_id, value, weight)

	def _load_vrma(self, anim_path: str):
		gltf, blob = VrmParser.read_glb(anim_path)
		self._load_vrma_from_gltf(gltf, blob, os.path.basename(anim_path))

	def LoadAnimation(self, anim_path: str) -> bool:
		return self.LoadVRMA(anim_path)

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

	def _find_clip_index(self, clip_name: Union[str, int]) -> Optional[int]:
		if not self.clips:
			return None
		if isinstance(clip_name, int):
			return clip_name if 0 <= clip_name < len(self.clips) else None
		raw_target = str(clip_name).lower().strip()
		for i, c in enumerate(self.clips):
			if c["name"].lower().strip() == raw_target:
				return i
		target = raw_target.split("#")[0].strip()
		for i, c in enumerate(self.clips):
			cn = c["name"].lower().split("#")[0].strip()
			if cn == target or cn == target + ".vrma" or cn.startswith(target):
				return i
		return None

	def SetIdle(
		self,
		clip: Union[str, int],
		play_now: bool = True,
		blend_duration: Optional[float] = None,
	) -> bool:
		self._idle_clip_spec = clip
		if self.num_nodes <= 0:
			return True

		idx = self._find_clip_index(clip)
		if idx is None and isinstance(clip, str) and os.path.isfile(clip):
			if self.LoadVRMA(clip):
				idx = self._find_clip_index(os.path.basename(clip))
				if idx is None and self.clips:
					idx = len(self.clips) - 1
		if idx is None:
			return False

		self._idle_clip_idx = idx
		if play_now:
			if idx != self.clip_idx:
				self._switch_clip(idx, blend_duration=blend_duration, loop=True)
			else:
				self._current_clip_loop = True
				self._clip_ended_fired = False
		return True

	def GetIdle(self) -> Optional[str]:
		if 0 <= self._idle_clip_idx < len(self.clips):
			return self.clips[self._idle_clip_idx]["name"]
		return None

	def StartMotion(self, group: str, index: Optional[int] = None, priority: int = 3) -> bool:
		return self.PlayClip(group)

	def StartRandomMotion(self, group: str, priority: int = 3) -> bool:
		return self.PlayClip(group)

	def PlayClip(self, clip_name: str, loop: Optional[bool] = None, blend_duration: Optional[float] = None) -> bool:
		idx = self._find_clip_index(clip_name)
		if idx is None:
			return False
		target_loop = ((idx == self._idle_clip_idx) or self.auto_cycle) if loop is None else bool(loop)
		self._switch_clip(idx, blend_duration=blend_duration, loop=target_loop)
		return True

	def SetBaseLoop(self, loop: bool):
		self._current_clip_loop = bool(loop)
		if self._current_clip_loop:
			self._clip_ended_fired = False

	def GetClipNames(self) -> List[str]:
		return [c["name"] for c in self.clips]

	def GetBoneMask(self, mask: Union[str, Sequence[Any], set, Dict[Any, float], None] = "full") -> Dict[int, float]:
		if self.num_nodes <= 0:
			return {}
		if mask is None or (isinstance(mask, str) and mask.lower().strip() in ("", "full", "all")):
			return {i: 1.0 for i in range(self.num_nodes)}
		ci_map = {k.lower(): v for k, v in self.bone_map.items()}
		if isinstance(mask, str):
			key = mask.lower().strip()
			names = self.BONE_MASK_PRESETS.get(key)
			if names is not None:
				return {self.bone_map[b]: 1.0 for b in names if b in self.bone_map}
			if key in ci_map:
				return {ci_map[key]: 1.0}
			return {}
		if isinstance(mask, dict):
			out: Dict[int, float] = {}
			for k, w in mask.items():
				fw = max(0.0, min(1.0, float(w)))
				if isinstance(k, int):
					if 0 <= k < self.num_nodes:
						out[k] = fw
				elif isinstance(k, str):
					kl = k.lower().strip()
					if kl in self.BONE_MASK_PRESETS:
						for b in self.BONE_MASK_PRESETS[kl]:
							if b in self.bone_map:
								out[self.bone_map[b]] = fw
					elif kl in ci_map:
						out[ci_map[kl]] = fw
			return out
		if isinstance(mask, (list, tuple, set)):
			out = {}
			for item in mask:
				if isinstance(item, int):
					if 0 <= item < self.num_nodes:
						out[item] = 1.0
				elif isinstance(item, str):
					il = item.lower().strip()
					if il in self.BONE_MASK_PRESETS:
						for b in self.BONE_MASK_PRESETS[il]:
							if b in self.bone_map:
								out[self.bone_map[b]] = 1.0
					elif il in ci_map:
						out[ci_map[il]] = 1.0
			return out
		return {}

	def _eval_layer_pose(self, layer: Dict[str, Any]):
		c = self.clips[layer["clip_idx"]]
		dur = c["dur"]
		if dur > 0.0:
			t_rel = (layer["elapsed"] % dur) if layer["loop"] else min(layer["elapsed"], dur)
			t_eval = c["min_t"] + t_rel
		else:
			t_eval = c["min_t"]
		lt, lr, ls = self._eval_clip(c, t_eval)
		if layer.get("blend_time", 0.0) > 0.0 and layer.get("prev_pose") is not None:
			bd = max(layer.get("blend_duration", 0.0), 1e-5)
			ba = max(0.0, min(1.0, 1.0 - (layer["blend_time"] / bd)))
			ba = ba * ba * (3.0 - 2.0 * ba)
			pt, pr, ps = layer["prev_pose"]
			for i in range(self.num_nodes):
				lt[i] = (1.0 - ba) * pt[i] + ba * lt[i]
				lr[i] = Quat.slerp(pr[i], lr[i], ba)
				ls[i] = (1.0 - ba) * ps[i] + ba * ls[i]
		return lt, lr, ls

	def PlayOverlay(
		self,
		clip_name: Union[str, int],
		mask: Union[str, Sequence[Any], set, Dict[Any, float], None] = "upper",
		weight: float = 1.0,
		loop: bool = False,
		fade_in: float = 0.25,
		fade_out: float = 0.25,
		speed: float = 1.0,
		layer_name: str = "overlay",
		additive: bool = False,
	) -> bool:
		idx = self._find_clip_index(clip_name)
		if idx is None:
			return False
		bone_weights = self.GetBoneMask(mask)
		if not bone_weights and self.num_nodes > 0:
			return False

		target_w = max(0.0, min(1.0, float(weight)))
		fin = max(0.0, float(fade_in))
		fout = max(0.0, float(fade_out))
		spd = float(speed)
		lname = str(layer_name or "overlay")

		prev_pose = None
		start_w = target_w if fin <= 1e-5 else 0.0
		blend_t = 0.0
		kept_layers: List[Dict[str, Any]] = []
		for existing in self.layers:
			if existing["layer_name"] == lname and not existing["stopping"]:
				prev_pose = self._eval_layer_pose(existing)
				start_w = max(start_w, existing["cur_weight"])
				blend_t = fin
			else:
				kept_layers.append(existing)
		self.layers = kept_layers

		self.layers.append({
			"layer_name": lname,
			"clip_idx": idx,
			"clip_name": self.clips[idx]["name"],
			"elapsed": 0.0,
			"loop": bool(loop),
			"speed": spd,
			"weight": target_w,
			"cur_weight": start_w,
			"fade_in": fin,
			"fade_out": fout,
			"stopping": False,
			"additive": bool(additive),
			"mask": mask,
			"bone_weights": bone_weights,
			"prev_pose": prev_pose,
			"blend_duration": fin,
			"blend_time": blend_t,
		})
		return True

	def StopOverlay(self, layer_name: str = "overlay", fade_out: Optional[float] = None) -> bool:
		lname = str(layer_name or "overlay")
		found = False
		kept: List[Dict[str, Any]] = []
		for layer in self.layers:
			if layer["layer_name"] == lname:
				found = True
				fo = layer["fade_out"] if fade_out is None else max(0.0, float(fade_out))
				if fo <= 1e-5:
					continue
				layer["fade_out"] = fo
				layer["stopping"] = True
			kept.append(layer)
		self.layers = kept
		return found

	def StopAllOverlays(self, fade_out: Optional[float] = None):
		if fade_out is not None and float(fade_out) <= 1e-5:
			self.layers.clear()
			return
		for layer in self.layers:
			if fade_out is not None:
				layer["fade_out"] = max(0.0, float(fade_out))
			layer["stopping"] = True

	def SetOverlayWeight(self, weight: float, layer_name: str = "overlay") -> bool:
		lname = str(layer_name or "overlay")
		target_w = max(0.0, min(1.0, float(weight)))
		matched = False
		for layer in self.layers:
			if layer["layer_name"] == lname and not layer["stopping"]:
				layer["weight"] = target_w
				matched = True
		return matched

	def SetOverlaySpeed(self, speed: float, layer_name: str = "overlay") -> bool:
		lname = str(layer_name or "overlay")
		spd = float(speed)
		matched = False
		for layer in self.layers:
			if layer["layer_name"] == lname:
				layer["speed"] = spd
				matched = True
		return matched

	def GetActiveLayers(self) -> List[Dict[str, Any]]:
		return [
			{
				"layer_name": l["layer_name"],
				"clip_name": l["clip_name"],
				"weight": l["weight"],
				"cur_weight": l["cur_weight"],
				"elapsed": l["elapsed"],
				"loop": l["loop"],
				"stopping": l["stopping"],
				"additive": l["additive"],
				"mask": l["mask"],
			}
			for l in self.layers
		]

	def BlendClips(
		self,
		clip_a: Union[str, int],
		clip_b: Union[str, int],
		weight: float = 0.5,
		mask: Union[str, Sequence[Any], set, Dict[Any, float], None] = "full",
		loop: bool = True,
		fade_in: float = 0.25,
		fade_out: float = 0.25,
		layer_name: str = "blend",
	) -> bool:
		idx_a = self._find_clip_index(clip_a)
		idx_b = self._find_clip_index(clip_b)
		if idx_a is None or idx_b is None:
			return False
		if idx_a != self.clip_idx:
			self._switch_clip(idx_a, blend_duration=fade_in, loop=loop)
		else:
			self.SetBaseLoop(loop)
		return self.PlayOverlay(
			idx_b,
			mask=mask,
			weight=weight,
			loop=loop,
			fade_in=fade_in,
			fade_out=fade_out,
			layer_name=layer_name,
		)

	def StopAllMotions(self):
		self._face.set_speaking(False)
		self.StopAllOverlays(fade_out=self.blend_duration)
		if self.clips:
			idle_i = self._idle_clip_idx if (0 <= self._idle_clip_idx < len(self.clips)) else 0
			if idle_i != self.clip_idx:
				self._switch_clip(idle_i, loop=True)
			else:
				self._current_clip_loop = True
				self._clip_ended_fired = False

	def HitPart(self, x: float, y: float, return_all: bool = False) -> Any:
		if GL is None:
			return [] if return_all else False
		px = max(0, min(self.viewport_w - 1, int(x)))
		py = max(0, min(self.viewport_h - 1, self.viewport_h - 1 - int(y)))
		try:
			rgba = GL.glReadPixels(px, py, 1, 1, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
			arr = rgba if isinstance(rgba, (bytes, bytearray)) else np.asarray(rgba).ravel()
			r, g, b, a = arr[0], arr[1], arr[2], arr[3]
		except Exception:
			return [] if return_all else False
		is_background = (abs(int(r) - 35) < 5 and abs(int(g) - 35) < 5 and abs(int(b) - 46) < 5) or (a < 10)
		hit = not is_background
		if return_all:
			return ["HitPartBody"] if hit else []
		return hit

	# =========================================================================
	# SIMPLE FACE EVALUATION (BLINK + OPEN/CLOSE MOUTH ONLY)
	# =========================================================================
	def _evaluate_face(self, dt: float):
		for canon, tgt in self._expr_targets.items():
			cur = self._expr_weights.get(canon, 0.0)
			speed = self._expr_fade_speed.get(canon, 0.0)
			if speed <= 0.0 or abs(tgt - cur) < 1e-4:
				self._expr_weights[canon] = tgt
			else:
				step = speed * dt
				self._expr_weights[canon] = min(tgt, cur + step) if tgt > cur else max(tgt, cur - step)

		blink_w, mouth_w = self._face.step(dt)

		effective: Dict[str, float] = dict(self._expr_weights)

		# Simple blink channel
		if blink_w > 1e-4:
			b_canon = self._resolve_expression_name("blink")
			if b_canon:
				effective[b_canon] = max(effective.get(b_canon, 0.0), blink_w)

		# Simple open/close mouth channel
		if mouth_w > 1e-4:
			m_canon = self._resolve_expression_name("aa")
			if m_canon:
				effective[m_canon] = max(effective.get(m_canon, 0.0), mouth_w)

		for arr in self._mesh_morph_weights.values():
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
					arr[slot_idx] = max(arr[slot_idx], w * bind_w)

	def Update(self, dt: Optional[float] = None):
		now = time.monotonic()
		if dt is None:
			dt = max(0.001, min(0.05, now - self._last_update_t))
		self._last_update_t = now
		elapsed = time.time() - self._start_time

		self._evaluate_face(dt)

		tyaw = self.target_yaw if self.head_following else 0.0
		tpitch = self.target_pitch if self.head_following else 0.0
		head_damp = 1.0 - math.exp(-dt * 12.0)
		self.cur_yaw += (tyaw - self.cur_yaw) * head_damp
		self.cur_pitch += (tpitch - self.cur_pitch) * head_damp

		self.skin_mats, self.global_mats = self._compute_pose(dt, self.cur_yaw, self.cur_pitch, elapsed=elapsed)
		self.skin_tbos = [np.ascontiguousarray(m.transpose(0, 2, 1), dtype=np.float32) for m in self.skin_mats]

	def _render_primitives(self, u: Dict[str, int], is_outline_pass: bool):
		GL.glUniform1i(u["u_is_outline"], 1 if is_outline_pass else 0)
		GL.glCullFace(GL.GL_FRONT if is_outline_pass else GL.GL_BACK)

		last_skin = -2
		last_mesh = -2
		for (
			vao, count, mode, has_idx, tex_id, color, a_mode, a_cut, dbl,
			morph_tex_id, num_morphs, m_idx, s_idx, n_idx
		) in self.draw_calls:
			if is_outline_pass and a_mode == 2:
				continue

			if is_outline_pass or not dbl:
				GL.glEnable(GL.GL_CULL_FACE)
			else:
				GL.glDisable(GL.GL_CULL_FACE)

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

			# Bind morph texture per primitive (each primitive has its own vertex count & morph texture!)
			if morph_tex_id and num_morphs > 0 and u.get("u_num_morphs", -1) >= 0:
				GL.glUniform1i(u["u_num_morphs"], num_morphs)
				GL.glActiveTexture(GL.GL_TEXTURE3)
				GL.glBindTexture(GL.GL_TEXTURE_2D, morph_tex_id)
				if m_idx != last_mesh:
					w_arr = self._mesh_morph_weights.get(m_idx)
					w_loc = u.get("u_morph_weights", -1)
					if w_loc < 0:
						w_loc = u.get("u_morph_weights[0]", -1)
					if w_arr is not None and w_loc >= 0:
						GL.glUniform1fv(w_loc, len(w_arr), w_arr)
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
		GL.glUniform1i(u["u_use_bone_tex_2d"], 1 if self._use_bone_tex_2d else 0)
		GL.glUniform1i(u["u_bone_tex"], 1)
		GL.glUniform1i(u["u_bone_tex_2d"], 2)
		GL.glUniform1i(u["u_morph_tex"], 3)
		GL.glUniform1i(u["u_morph_tex_width"], MORPH_TEX_WIDTH)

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

		if self.outline_enabled and self.outline_width > 0.0:
			self._render_primitives(u, is_outline_pass=True)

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
		self._mesh_morph_weights.clear()
		self.clips.clear()
		self.layers.clear()
		self.prev_pose = None
		self.blend_time = 0.0
		self.spring_chains.clear()
		self.spring_colliders.clear()
		self._face.reset()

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

		# Only load essential targets (blink, aa, happy, sad, angry, neutral) to keep GPU morph slots clean
		wanted = {"blink", "fcl_eye_close", "aa", "a", "fcl_mth_a", "happy", "joy", "fcl_all_joy", "sad", "sorrow", "fcl_all_sorrow", "angry", "fcl_all_angry", "neutral", "fcl_all_neutral"}

		if "VRMC_vrm" in exts:
			expr_root = exts["VRMC_vrm"].get("expressions", {})
			for group_key in ("preset", "custom"):
				for ename, edef in expr_root.get(group_key, {}).items():
					if ename.lower() not in wanted:
						continue
					binds = []
					for b in edef.get("morphTargetBinds", []):
						ni = b.get("node")
						if ni is not None and 0 <= ni < self.num_nodes and "mesh" in self.nodes[ni]:
							binds.append((self.nodes[ni]["mesh"], int(b["index"]), float(b.get("weight", 1.0))))
					raw_exprs[ename] = {"binds": binds}
		elif "VRM" in exts:
			for grp in exts["VRM"].get("blendShapeMaster", {}).get("blendShapeGroups", []):
				pr = str(grp.get("presetName", "")).strip()
				nm = str(grp.get("name", "")).strip()
				ename = pr if (pr and pr.lower() != "unknown") else nm
				if not ename or (ename.lower() not in wanted and nm.lower() not in wanted):
					continue
				binds = []
				for b in grp.get("binds", []):
					if b.get("mesh") is not None:
						raw_w = float(b.get("weight", 100.0))
						norm_w = raw_w / 100.0 if raw_w > 1.0 else raw_w
						binds.append((int(b["mesh"]), int(b["index"]), norm_w))
				raw_exprs[ename] = {"binds": binds}
				if pr and nm and pr.lower() != "unknown" and nm.lower() != ename.lower():
					self._expr_canonical[nm.lower()] = ename

		mesh_targets: Dict[int, List[int]] = {}
		for _, edef in raw_exprs.items():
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
			self._expressions[ename] = {"slots": slots}
			self._expr_canonical[canon] = ename
			for alias in _EXPRESSION_ALIASES.get(canon, ()):
				self._expr_canonical.setdefault(alias.lower(), ename)
			self._expr_weights[ename] = 0.0
			self._expr_targets[ename] = 0.0
			self._expr_fade_speed[ename] = 0.0

		return mesh_target_to_slot


	def _parse_vrm_spring_bones(self, gltf: Dict[str, Any]):
		self.spring_chains.clear()
		self.spring_colliders.clear()
		exts = gltf.get("extensions", {})

		if "VRM" in exts:
			sec = exts["VRM"].get("secondaryAnimation", {})
			for cg in sec.get("colliderGroups", []):
				ni = cg.get("node", -1)
				if 0 <= ni < self.num_nodes:
					for col in cg.get("colliders", []):
						off = np.array(col.get("offset", {"x": 0.0, "y": 0.0, "z": 0.0}) if isinstance(col.get("offset"), list) else [
							col.get("offset", {}).get("x", 0.0),
							col.get("offset", {}).get("y", 0.0),
							col.get("offset", {}).get("z", 0.0),
						], dtype=np.float32)
						self.spring_colliders.append({"node": ni, "offset": off, "radius": float(col.get("radius", 0.05))})

			for bg in sec.get("boneGroups", []):
				stiff = float(bg.get("stiffiness", bg.get("stiffness", 1.0)))
				drag = float(bg.get("dragForce", 0.4))
				grav_power = float(bg.get("gravityPower", 0.1))
				gdir = bg.get("gravityDir", {"x": 0.0, "y": -1.0, "z": 0.0})
				grav_dir = np.array(gdir if isinstance(gdir, list) else [gdir.get("x", 0.0), gdir.get("y", -1.0), gdir.get("z", 0.0)], dtype=np.float32)
				hit_r = float(bg.get("hitRadius", 0.02))

				for root_ni in bg.get("bones", []):
					if not (0 <= root_ni < self.num_nodes):
						continue
					chain_nodes = []
					curr = root_ni
					while 0 <= curr < self.num_nodes:
						chain_nodes.append(curr)
						children = self.nodes[curr].get("children", [])
						curr = children[0] if children else -1
					if chain_nodes:
						joints = []
						for idx_in_chain, ni in enumerate(chain_nodes):
							pos = self.rest_gp[ni].copy()
							child_ni = chain_nodes[idx_in_chain + 1] if (idx_in_chain + 1 < len(chain_nodes)) else -1
							local_axis = self.base_t[child_ni].copy() if child_ni >= 0 else np.array([0.0, -0.07, 0.0], dtype=np.float32)
							blen = max(0.02, float(np.linalg.norm(local_axis)))
							tail = pos + Quat.rot(self.rest_gr[ni], local_axis)
							joints.append({
								"node": ni, "curr_tail": tail.copy(), "prev_tail": tail.copy(),
								"local_axis": local_axis / blen, "length": blen,
								"stiffness": stiff, "drag": drag, "gravity_power": grav_power,
								"gravity_dir": grav_dir, "radius": hit_r,
							})
						self.spring_chains.append({"joints": joints})

		elif "VRMC_springBone" in exts:
			sb = exts["VRMC_springBone"]
			for col in sb.get("colliders", []):
				ni = col.get("node", -1)
				shape = col.get("shape", {}).get("sphere", {})
				if 0 <= ni < self.num_nodes and shape:
					self.spring_colliders.append({
						"node": ni,
						"offset": np.array(shape.get("offset", [0.0, 0.0, 0.0]), dtype=np.float32),
						"radius": float(shape.get("radius", 0.05)),
					})
			for sp in sb.get("springs", []):
				j_defs = sp.get("joints", [])
				joints = []
				for idx_j, jd in enumerate(j_defs):
					ni = jd.get("node", -1)
					if not (0 <= ni < self.num_nodes):
						continue
					pos = self.rest_gp[ni].copy()
					if idx_j + 1 < len(j_defs) and 0 <= j_defs[idx_j + 1].get("node", -1) < self.num_nodes:
						local_axis = self.base_t[j_defs[idx_j + 1]["node"]].copy()
					else:
						local_axis = np.array([0.0, -0.07, 0.0], dtype=np.float32)
					blen = max(0.02, float(np.linalg.norm(local_axis)))
					tail = pos + Quat.rot(self.rest_gr[ni], local_axis)
					joints.append({
						"node": ni, "curr_tail": tail.copy(), "prev_tail": tail.copy(),
						"local_axis": local_axis / blen, "length": blen,
						"stiffness": float(jd.get("stiffness", 1.0)),
						"drag": float(jd.get("dragForce", 0.4)),
						"gravity_power": float(jd.get("gravityPower", 0.0)),
						"gravity_dir": np.array(jd.get("gravityDir", [0.0, -1.0, 0.0]), dtype=np.float32),
						"radius": float(jd.get("hitRadius", 0.02)),
					})
				if joints:
					self.spring_chains.append({"joints": joints})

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

				morph_tex_id = 0
				targets = prim.get("targets", [])
				if num_morphs > 0 and targets:
					morph_tensor = np.zeros((nv, num_morphs, 4), dtype=np.float32)
					for t_idx, slot in slot_map.items():
						if 0 <= t_idx < len(targets) and "POSITION" in targets[t_idx]:
							delta = VrmParser.accessor_data(
								gltf, blob, targets[t_idx]["POSITION"]
							).astype(np.float32)
							if len(delta) == nv:
								morph_tensor[:, slot, :3] = delta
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
		self.draw_calls = [dc for dc in self.draw_calls if dc[6] != 2] + [dc for dc in self.draw_calls if dc[6] == 2]

	def _discover_vrma_clips_in_dir(self, vd: str):
		for fn in sorted(os.listdir(vd)):
			if fn.lower().endswith(".vrma"):
				try:
					self.LoadVRMA(os.path.join(vd, fn))
				except Exception:
					pass

		if self.clips:
			self._idle_clip_idx = 0
			self.clip_idx = 0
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

	def _clip_needs_loop_blend(self, clip: Dict[str, Any]) -> bool:
		cached = clip.get("_loop_blend")
		if cached is not None:
			return bool(cached)
		dur = clip.get("dur", 0.0)
		if dur <= 0.2:
			clip["_loop_blend"] = False
			return False
		t0, r0, _ = self._eval_clip(clip, clip["min_t"])
		t1, r1, _ = self._eval_clip(clip, clip["min_t"] + dur)
		needs = False
		for i in range(self.num_nodes):
			if abs(float(np.dot(r0[i], r1[i]))) < 0.996 or float(np.linalg.norm(t1[i] - t0[i])) > 0.02:
				needs = True
				break
		clip["_loop_blend"] = needs
		return needs

	def _eval_current_base_pose(self, t_rel_override: Optional[float] = None):
		c = self.clips[self.clip_idx]
		dur = c["dur"]
		if dur > 0.0:
			if t_rel_override is not None:
				t_rel = t_rel_override
			else:
				t_rel = (self.clip_elapsed % dur) if self._current_clip_loop else min(self.clip_elapsed, dur)
			t_eval = c["min_t"] + t_rel
		else:
			t_eval = c["min_t"]
		ct, cr, cs = self._eval_clip(c, t_eval)
		if self.prev_pose is not None and self.blend_time > 0.0:
			bd = max(1e-4, self._active_blend_duration if self._active_blend_duration > 0.0 else self.blend_duration)
			alpha = max(0.0, min(1.0, 1.0 - (self.blend_time / bd)))
			alpha = alpha * alpha * (3.0 - 2.0 * alpha)
			pt, pr, ps = self.prev_pose
			for i in range(self.num_nodes):
				ct[i] = (1.0 - alpha) * pt[i] + alpha * ct[i]
				cr[i] = Quat.slerp(pr[i], cr[i], alpha)
				cs[i] = (1.0 - alpha) * ps[i] + alpha * cs[i]
		return ct, cr, cs

	def _switch_clip(self, new_idx: int, blend_duration: Optional[float] = None, loop: Optional[bool] = None):
		if self.clips:
			bd = self.blend_duration if blend_duration is None else max(0.0, float(blend_duration))
			if bd > 0.0:
				self.prev_pose = self._eval_current_base_pose()
				self.blend_time = bd
				self._active_blend_duration = bd
			else:
				self.prev_pose = None
				self.blend_time = 0.0
				self._active_blend_duration = 0.0
			self.clip_idx = new_idx % len(self.clips)
			if loop is not None:
				self._current_clip_loop = bool(loop)
			self.clip_elapsed = 0.0
			self._clip_ended_fired = False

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

	def reset_spring_defaults(self):
		self.spring_sensitivity = 8.0
		self.gravity_power = 0.1
		self.SetSpringSensitivity(self.spring_sensitivity)
		self.SetSpringParameters(stiffness_scale=1.0, gravity_power=self.gravity_power)
	def SetSpringSensitivity(self, value: float):
		self.spring_sensitivity = max(0.1, float(value))
	def SetSpringParameters(
		self,
		stiffness_scale: float = 1.0,
		gravity_power: Optional[float] = None,
		gravity_dir: Optional[Sequence[float]] = None,
		drag: Optional[float] = None,
	):
		"""
		Dynamically tune spring bone parameters across all spring chains.
		- stiffness_scale: Multiplier for joint stiffness (e.g. 0.5 to make bones softer and more sensitive).
		- gravity_power: Overrides or sets absolute gravity power for all spring joints.
		- gravity_dir: Overrides gravity direction vector (e.g. [0.0, -1.0, 0.0]).
		- drag: Overrides drag force (air resistance) in range [0.0, 1.0].
		"""
		if not self.spring_chains:
			return

		g_dir_arr = (
			np.array(gravity_dir, dtype=np.float32)
			if gravity_dir is not None
			else None
		)

		for chain in self.spring_chains:
			for j in chain["joints"]:
				if stiffness_scale != 1.0:
					j["stiffness"] = max(0.0, float(j["stiffness"]) * float(stiffness_scale))
				if gravity_power is not None:
					j["gravity_power"] = max(0.0, float(gravity_power))
				if g_dir_arr is not None:
					j["gravity_dir"] = g_dir_arr.copy()
				if drag is not None:
					j["drag"] = max(0.0, min(1.0, float(drag)))

	def BoostSpringSensitivity(self, sensitivity: float = 1.5):
		"""
		Quick helper to make spring bones more sensitive by reducing stiffness 
		and moderately boosting gravity pull.
		"""
		scale = max(0.1, 1.0 / float(sensitivity))
		for chain in self.spring_chains:
			for j in chain["joints"]:
				j["stiffness"] = max(0.0, j["stiffness"] * scale)
				j["gravity_power"] = max(0.05, j["gravity_power"] * (1.0 + (sensitivity - 1.0) * 0.5))

	def _step_spring_bones(self, dt: float, gm: List[np.ndarray], cr: List[np.ndarray]):
		if not self.spring_enabled or not self.spring_chains or dt <= 0.0:
			return
		self._spring_accum = getattr(self, "_spring_accum", 0.0) + dt
		if self._spring_accum < 0.014:
			return
		sub_dt = min(dt, 0.033)
		sens = self.spring_sensitivity
		inv_sens_dt12 = (1.0 / sens) * sub_dt * 12.0
		grav_scale = sens * sub_dt * 2.0

		# 1. Batch-compute all collider world positions ONCE per frame (instead of 100x per frame)
		has_cols = bool(self.spring_colliders)
		if has_cols:
			col_mats = np.stack([gm[c["node"]] for c in self.spring_colliders], axis=0)
			col_offs = np.stack([c["offset"] for c in self.spring_colliders], axis=0)
			col_rads = np.array([c["radius"] for c in self.spring_colliders], dtype=np.float32)
			col_world_pos = col_mats[:, :3, 3] + np.einsum("cij,cj->ci", col_mats[:, :3, :3], col_offs)

		# 2. Step each spring joint using fast Python floats (zero per-joint np.array allocations)
		for chain in self.spring_chains:
			for j in chain["joints"]:
				ni = j["node"]
				pi = self.parent[ni]
				parent_mat = gm[pi] if pi >= 0 else np.eye(4, dtype=np.float32)
				parent_rot = Quat.from_mat3(parent_mat[:3, :3])
				
				hx, hy, hz = float(gm[ni][0, 3]), float(gm[ni][1, 3]), float(gm[ni][2, 3])
				cx, cy, cz = float(j["curr_tail"][0]), float(j["curr_tail"][1]), float(j["curr_tail"][2])
				px, py, pz = float(j["prev_tail"][0]), float(j["prev_tail"][1]), float(j["prev_tail"][2])

				drag_keep = 1.0 - min(0.95, j["drag"])
				ix = (cx - px) * drag_keep
				iy = (cy - py) * drag_keep
				iz = (cz - pz) * drag_keep

				world_base_r = Quat.norm(Quat.mul(parent_rot, self.base_r[ni]))
				rest_dir = Quat.rot(world_base_r, j["local_axis"])
				rx, ry, rz = float(rest_dir[0]), float(rest_dir[1]), float(rest_dir[2])

				stiff_s = j["stiffness"] * inv_sens_dt12
				grav_s = max(0.01, j["gravity_power"] * grav_scale)
				gd = j["gravity_dir"]

				nx = cx + ix + rx * stiff_s + float(gd[0]) * grav_s
				ny = cy + iy + ry * stiff_s + float(gd[1]) * grav_s
				nz = cz + iz + rz * stiff_s + float(gd[2]) * grav_s

				blen = j["length"]
				dx, dy, dz = nx - hx, ny - hy, nz - hz
				dlen = math.sqrt(dx * dx + dy * dy + dz * dz)
				if dlen > 1e-6:
					inv_d = blen / dlen
					nx, ny, nz = hx + dx * inv_d, hy + dy * inv_d, hz + dz * inv_d
				else:
					nx, ny, nz = hx + rx * blen, hy + ry * blen, hz + rz * blen

				# 3. Vectorized collision check against all colliders at once
				if has_cols:
					next_tail = np.array([nx, ny, nz], dtype=np.float32)
					diffs = next_tail - col_world_pos
					dists = np.linalg.norm(diffs, axis=1)
					min_ds = col_rads + j["radius"]
					hits = (dists > 1e-6) & (dists < min_ds)
					if np.any(hits):
						for idx in np.flatnonzero(hits):
							push = col_world_pos[idx] + (diffs[idx] / dists[idx]) * min_ds[idx]
							vx, vy, vz = float(push[0]) - hx, float(push[1]) - hy, float(push[2]) - hz
							vlen = max(1e-6, math.sqrt(vx * vx + vy * vy + vz * vz))
							inv_v = blen / vlen
							nx, ny, nz = hx + vx * inv_v, hy + vy * inv_v, hz + vz * inv_v
							next_tail[0], next_tail[1], next_tail[2] = nx, ny, nz

				j["prev_tail"][0], j["prev_tail"][1], j["prev_tail"][2] = cx, cy, cz
				j["curr_tail"][0], j["curr_tail"][1], j["curr_tail"][2] = nx, ny, nz

				aim_dir = np.array([nx - hx, ny - hy, nz - hz], dtype=np.float32)
				rot_delta = Quat.from_to(rest_dir, aim_dir)
				world_rot = Quat.norm(Quat.mul(rot_delta, world_base_r))
				cr[ni] = Quat.norm(Quat.mul(Quat.conj(parent_rot), world_rot))
				gm[ni] = parent_mat @ VrmParser.trs_to_mat4(self.base_t[ni], cr[ni], self.base_s[ni])


	def _apply_layers(self, dt: float, anim_dt: float, ct: List[np.ndarray], cr: List[np.ndarray], cs: List[np.ndarray]):
		if not self.layers or not self.clips:
			return
		surviving: List[Dict[str, Any]] = []
		for layer in self.layers:
			if not (0 <= layer["clip_idx"] < len(self.clips)):
				continue
			c = self.clips[layer["clip_idx"]]
			dur = c["dur"]
			layer["elapsed"] += anim_dt * layer["speed"]

			if dur > 0.0:
				if layer["loop"]:
					layer["elapsed"] %= dur
				elif not layer["stopping"]:
					fo = layer["fade_out"]
					if (dur > fo and layer["elapsed"] >= dur - fo) or (dur <= fo and layer["elapsed"] >= dur):
						layer["stopping"] = True
			elif not layer["loop"] and not layer["stopping"]:
				if layer["elapsed"] >= c.get("play_dur", 3.0):
					layer["stopping"] = True

			if layer["stopping"]:
				fo = layer["fade_out"]
				if fo <= 1e-5:
					continue
				step = (max(layer["weight"], 1.0) / fo) * dt
				layer["cur_weight"] = max(0.0, layer["cur_weight"] - step)
				if layer["cur_weight"] <= 1e-4:
					continue
			else:
				fin = layer["fade_in"]
				target_w = layer["weight"]
				if fin <= 1e-5:
					layer["cur_weight"] = target_w
				else:
					step = dt / fin
					if layer["cur_weight"] < target_w:
						layer["cur_weight"] = min(target_w, layer["cur_weight"] + step)
					elif layer["cur_weight"] > target_w:
						layer["cur_weight"] = max(target_w, layer["cur_weight"] - step)

			if layer["blend_time"] > 0.0 and layer["prev_pose"] is not None:
				layer["blend_time"] = max(0.0, layer["blend_time"] - dt)
			lt, lr, ls = self._eval_layer_pose(layer)
			if layer["blend_time"] <= 0.0 and layer["prev_pose"] is not None:
				layer["prev_pose"] = None

			cw = layer["cur_weight"]
			if cw > 1e-5:
				is_add = layer["additive"]
				for ni, mw in layer["bone_weights"].items():
					if not (0 <= ni < self.num_nodes):
						continue
					alpha = max(0.0, min(1.0, cw * mw))
					if alpha <= 1e-5:
						continue
					if is_add:
						dq = Quat.mul(lr[ni], Quat.conj(self.base_r[ni]))
						cr[ni] = Quat.norm(Quat.mul(Quat.slerp(_QID, dq, alpha), cr[ni]))
						ct[ni] = ct[ni] + (lt[ni] - self.base_t[ni]) * alpha
						cs[ni] = cs[ni] + (ls[ni] - self.base_s[ni]) * alpha
					else:
						ct[ni] = (1.0 - alpha) * ct[ni] + alpha * lt[ni]
						cr[ni] = Quat.slerp(cr[ni], lr[ni], alpha)
						cs[ni] = (1.0 - alpha) * cs[ni] + alpha * ls[ni]

			surviving.append(layer)
		self.layers = surviving

	def _compute_pose(self, dt: float, tyaw: float, tpitch: float, elapsed: float = 0.0):
		anim_dt = 0.0 if self.anim_paused else (dt * self.anim_speed)

		if self.anim_enabled and self.clips:
			self.clip_elapsed += anim_dt
			c = self.clips[self.clip_idx]
			dur = c["dur"]
			if dur > 0.0:
				if self._current_clip_loop:
					if self.clip_elapsed >= dur:
						if self.blend_duration > 0.0 and self._clip_needs_loop_blend(c):
							bd = min(self.blend_duration, dur * 0.25)
							self.prev_pose = self._eval_current_base_pose(t_rel_override=dur)
							self.blend_time = bd
							self._active_blend_duration = bd
						self.clip_elapsed %= dur
				elif self.clip_elapsed >= dur:
					self.clip_elapsed = dur
					if not self._clip_ended_fired:
						self._clip_ended_fired = True
						if self.on_clip_end is not None:
							_try(self.on_clip_end, self, c["name"])
						if self._return_to_idle_on_end:
							idle_i = self._idle_clip_idx if (0 <= self._idle_clip_idx < len(self.clips)) else (0 if self.clips else None)
							if idle_i is not None and idle_i != self.clip_idx:
								self._switch_clip(idle_i, loop=True)
								c = self.clips[self.clip_idx]
								dur = c["dur"]

			t_eval = c["min_t"] + (self.clip_elapsed if dur > 0.0 else 0.0)
			ct, cr, cs = self._eval_clip(c, t_eval)

			if self.prev_pose is not None and self.blend_time > 0.0:
				self.blend_time = max(0.0, self.blend_time - dt)
				bd = max(1e-4, self._active_blend_duration if self._active_blend_duration > 0.0 else self.blend_duration)
				alpha = 1.0 - (self.blend_time / bd)
				alpha = alpha * alpha * (3.0 - 2.0 * alpha)
				pt, pr, ps = self.prev_pose
				for i in range(self.num_nodes):
					ct[i] = (1.0 - alpha) * pt[i] + alpha * ct[i]
					cr[i] = Quat.slerp(pr[i], cr[i], alpha)
					cs[i] = (1.0 - alpha) * ps[i] + alpha * cs[i]
				if self.blend_time <= 0.0:
					self.prev_pose = None

			self._apply_layers(dt, anim_dt, ct, cr, cs)
		else:
			ct = [t.copy() for t in self.base_t]
			cr = [r.copy() for r in self.base_r]
			cs = [s.copy() for s in self.base_s]

		if self.auto_breath and self.breath_intensity > 0.0:
			breath_phase = math.sin(elapsed * 1.55)
			self._apply_world_delta(cr, "spine", Quat.euler(0.0, breath_phase * 0.012 * self.breath_intensity, 0.0))
			self._apply_world_delta(cr, "chest", Quat.euler(0.0, breath_phase * 0.026 * self.breath_intensity, 0.0))
			self._apply_world_delta(cr, "neck", Quat.euler(0.0, -breath_phase * 0.014 * self.breath_intensity, 0.0))

		if abs(tyaw) > 1e-5 or abs(tpitch) > 1e-5:
			if "neck" in self.bone_map:
				self._apply_world_delta(cr, "neck", Quat.euler(tyaw * 0.35, tpitch * 0.35, 0.0))
			if "head" in self.bone_map:
				self._apply_world_delta(cr, "head", Quat.euler(tyaw * 0.65, tpitch * 0.65, 0.0))

		gm = [None] * self.num_nodes

		def get_g(i):
			if gm[i] is None:
				p = self.parent[i]
				lm = VrmParser.trs_to_mat4(ct[i], cr[i], cs[i])
				gm[i] = get_g(p) @ lm if p >= 0 else lm
			return gm[i]

		for i in range(self.num_nodes):
			get_g(i)

		self._step_spring_bones(dt, gm, cr)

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
# 7. MODULE-LEVEL FUNCTIONS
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
	if _ACTIVE_VRM_MODEL is not None:
		m = _ACTIVE_VRM_MODEL
		_ACTIVE_VRM_MODEL = None
		m.Release()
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


def setIdle(
	clip: Union[str, int],
	play_now: bool = True,
	blend_duration: Optional[float] = None,
) -> bool:
	global _GLOBAL_IDLE_CLIP
	_GLOBAL_IDLE_CLIP = clip
	m = get_active_vrm_model()
	return m.SetIdle(clip, play_now=play_now, blend_duration=blend_duration) if m else True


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


def playVRMAOverlay(
	anim_name: str,
	mask: Union[str, Sequence[Any], set, Dict[Any, float], None] = "upper",
	weight: float = 1.0,
	loop: bool = False,
	fade_in: float = 0.25,
	fade_out: float = 0.25,
	speed: float = 1.0,
	layer_name: str = "overlay",
	additive: bool = False,
) -> bool:
	m = get_active_vrm_model()
	return m.PlayOverlay(
		anim_name,
		mask=mask,
		weight=weight,
		loop=loop,
		fade_in=fade_in,
		fade_out=fade_out,
		speed=speed,
		layer_name=layer_name,
		additive=additive,
	) if m else False


def stopVRMAOverlay(layer_name: str = "overlay", fade_out: Optional[float] = None) -> bool:
	m = get_active_vrm_model()
	return m.StopOverlay(layer_name=layer_name, fade_out=fade_out) if m else False


def blendVRMAs(
	clip_a: str,
	clip_b: str,
	weight: float = 0.5,
	mask: Union[str, Sequence[Any], set, Dict[Any, float], None] = "full",
	loop: bool = True,
	fade_in: float = 0.25,
	fade_out: float = 0.25,
	layer_name: str = "blend",
) -> bool:
	m = get_active_vrm_model()
	return m.BlendClips(
		clip_a,
		clip_b,
		weight=weight,
		mask=mask,
		loop=loop,
		fade_in=fade_in,
		fade_out=fade_out,
		layer_name=layer_name,
	) if m else False
