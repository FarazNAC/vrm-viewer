#!/usr/bin/env python3
"""
=============================================================================
VRM 3D Avatar Rendering Engine & Modular Framework (vrm_viewer.py)
=============================================================================
A clean, lightweight, decoupled Python module for loading and rendering VRM 3.0/0.x
avatars and VRMA animations using OpenGL and GLFW, designed to integrate directly
into your main application's render loop (live2d-py style).

Usage (Live2D-py style):
  >>> import vrm_viewer as vrm
  >>> vrm.glInit()
  >>> model = vrm.Model()
  >>> model.LoadModel("Somalyvia.vrm")
  >>> model.Resize(width, height)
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
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

try:
	from OpenGL import GL
	from OpenGL.GL.shaders import compileProgram, compileShader
except ImportError:
	GL = None
	compileProgram = compileShader = None


# =============================================================================
# 1. REGISTRY & GLOBALS
# =============================================================================

VRM_CACHE: Dict[str, Dict[str, Any]] = {}
VRMA_CACHE: Dict[str, Dict[str, Any]] = {}
_ACTIVE_VRM_MODEL: Optional["VRMModel"] = None
_GLOBAL_HEAD_FOLLOWING: bool = True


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
		return Quat.mul(Quat.mul(q, np.array([v[0], v[1], v[2], 0.0], dtype=np.float32)), Quat.conj(q))[:3]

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
	def read_glb(filepath: str) -> Tuple[Dict[str, Any], bytes]:
		with open(filepath, "rb") as f:
			hdr = f.read(12)
			if len(hdr) < 12 or struct.unpack("<III", hdr)[0] != 0x46546C67:
				raise ValueError(f"Invalid GLB/VRM magic header in: {filepath}")
			data, blob = None, b""
			while True:
				ch = f.read(8)
				if len(ch) < 8:
					break
				clen, ctype = struct.unpack("<II", ch)
				cbytes = f.read(clen)
				if ctype == 0x4E4F534A:
					data = json.loads(cbytes.decode("utf-8"))
				elif ctype == 0x004E4942:
					blob = cbytes
		if data is None:
			raise ValueError(f"Missing JSON chunk in GLB/VRM: {filepath}")
		return data, blob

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

		out = read_bv(acc["bufferView"], acc.get("byteOffset", 0), count, dtype, comps) if "bufferView" in acc else np.zeros((count, comps), dtype=dtype)
		if "sparse" in acc and acc["sparse"]["count"] > 0:
			sp = acc["sparse"]
			idx = read_bv(sp["indices"]["bufferView"], sp["indices"].get("byteOffset", 0), sp["count"], cmap[sp["indices"]["componentType"]], 1).ravel()
			out[idx] = read_bv(sp["values"]["bufferView"], sp["values"].get("byteOffset", 0), sp["count"], dtype, comps)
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
				return {k: v["node"] for k, v in exts[key].get("humanoid", {}).get("humanBones", {}).items() if "node" in v}
		if "VRM" in exts:
			return {e["bone"]: e["node"] for e in exts["VRM"].get("humanoid", {}).get("humanBones", []) if "bone" in e and "node" in e}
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
			R = np.column_stack([M[:, i] / s[i] if abs(s[i]) > 1e-6 else np.eye(3, dtype=np.float32)[:, i] for i in range(3)])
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

VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in uvec4 in_joints;
layout(location = 4) in vec4 in_weights;
layout(location = 5) in vec3 in_morph_mouth;
layout(location = 6) in vec3 in_morph_blink;

uniform mat4 u_mvp;
uniform mat4 u_model;
uniform mat4 u_node_mat;
uniform samplerBuffer u_bone_tex;
uniform sampler2D u_bone_tex_2d;
uniform int u_num_bones;
uniform int u_has_skin;
uniform int u_use_bone_tex_2d;
uniform int u_is_outline;
uniform float u_mouth_weight;
uniform float u_blink_weight;
uniform float u_outline_width;

out vec3 v_normal;
out vec2 v_uv;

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

void main() {
	vec3 extrude = (u_is_outline == 1) ? normalize(in_normal) * u_outline_width : vec3(0.0);
	vec4 pos = vec4(in_position + in_morph_mouth * u_mouth_weight + in_morph_blink * u_blink_weight + extrude, 1.0);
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
	v_normal = mat3(u_model) * norm;
	v_uv = in_uv;
}
"""

FRAGMENT_SHADER = """
#version 330 core
in vec3 v_normal;
in vec2 v_uv;

uniform sampler2D u_tex;
uniform int u_has_tex;
uniform int u_alpha_mode;
uniform int u_is_outline;
uniform vec4 u_base_color;
uniform float u_alpha_cutoff;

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
		f_color = vec4(albedo.rgb * vec3(0.22, 0.14, 0.32), albedo.a);
		return;
	}

	float ln = length(v_normal);
	vec3 n = (ln > 1e-5) ? (v_normal / ln) : vec3(0.0, 0.0, 1.0);
	float ndl = dot(n, normalize(vec3(0.4, 0.8, 1.0)));
	float toon = smoothstep(-0.1, 0.2, ndl);
	vec3 shadow_tint = vec3(0.58, 0.42, 0.78);
	vec3 lit_color = albedo.rgb * mix(shadow_tint, vec3(1.0), toon);
	float rim = pow(1.0 - max(dot(n, vec3(0.0, 0.0, 1.0)), 0.0), 4.0) * smoothstep(-0.2, 0.4, ndl);
	vec3 final_rgb = lit_color + vec3(0.32, 0.14, 0.52) * rim * 0.25;

	f_color = vec4(final_rgb, albedo.a);
}
"""


class VrmShaderManager:
	UNIFORM_NAMES = (
		"u_mvp", "u_model", "u_node_mat", "u_bone_tex", "u_bone_tex_2d", "u_num_bones",
		"u_has_skin", "u_use_bone_tex_2d", "u_mouth_weight", "u_blink_weight",
		"u_tex", "u_has_tex", "u_base_color", "u_alpha_mode", "u_alpha_cutoff",
		"u_is_outline", "u_outline_width"
	)

	def __init__(self):
		self.program = None
		self.uniforms: Dict[str, int] = {}

	def compile(self) -> int:
		if compileProgram is None or GL is None:
			raise RuntimeError("PyOpenGL is not available")
		self.program = compileProgram(
			compileShader(VERTEX_SHADER, GL.GL_VERTEX_SHADER),
			compileShader(FRAGMENT_SHADER, GL.GL_FRAGMENT_SHADER)
		)
		self.uniforms = {n: GL.glGetUniformLocation(self.program, n) for n in self.UNIFORM_NAMES}
		return self.program

	def release(self):
		if self.program and GL is not None:
			GL.glDeleteProgram(self.program)
			self.program = None
			self.uniforms.clear()


# =============================================================================
# 5. CORE VRM MODEL ENGINE
# =============================================================================

class VRMModel:
	"""
	Core 3D Avatar Model Engine (matches live2d.Model API + multi-VRMA layering).
	"""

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

	def __init__(self, vrm_path: Optional[str] = None):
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

		self.shader_mgr: VrmShaderManager = VrmShaderManager()
		self.clips: List[Dict[str, Any]] = []
		self.clip_idx: int = 0
		self.clip_elapsed: float = 0.0
		self.blend_duration: float = 0.35
		self.blend_time: float = 0.0
		self.prev_pose: Optional[Any] = None
		self.layers: List[Dict[str, Any]] = []
		self.base_loop: bool = False
		self.anim_enabled: bool = True
		self.auto_cycle: bool = False

		self.head_following: bool = _GLOBAL_HEAD_FOLLOWING
		self.auto_blink: bool = True
		self.auto_breath: bool = True
		self.mouth_weight: float = 0.0
		self._mouth_target: float = 0.0
		self._speaking_mouth_active: bool = False
		self._speaking_phase: float = 0.0
		self._speaking_blend: float = 0.0
		self._speaking_cycle_sec: float = 0.22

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

		self._last_update_t: float = time.monotonic()
		self._start_time: float = time.time()

		if vrm_path:
			self.LoadModel(vrm_path)

	def LoadModel(self, filepath: str, anim_paths: Optional[List[str]] = None) -> bool:
		if not os.path.exists(filepath):
			return False
		self.Release()
		try:
			while GL.glGetError() != GL.GL_NO_ERROR:
				pass
		except Exception:
			pass
		self.clips = []
		self.clip_idx = 0
		self.clip_elapsed = 0.0
		self.blend_time = 0.0
		self.prev_pose = None
		self.layers = []
		self.base_loop = False
		self._speaking_mouth_active = False
		self._speaking_phase = 0.0
		self._speaking_blend = 0.0
		self._mouth_target = 0.0
		self.mouth_weight = 0.0
		self.cur_yaw = 0.0
		self.cur_pitch = 0.0
		self.target_yaw = 0.0
		self.target_pitch = 0.0
		if self.shader_mgr.program is None:
			self.shader_mgr.compile()
		self._init_bone_buffers()
		self._load_vrm_geometry(filepath)
		self.current_model_path = filepath
		self.yaw = (math.pi if self.is_vrm0 else 0.0) + math.radians(-10)
		self.pitch_sign = 1.0 if self.is_vrm0 else -1.0
		if anim_paths is not None:
			for ap in anim_paths:
				try:
					self._load_vrma(ap)
				except Exception as exc:
					print(f"Skipping {os.path.basename(ap)}: {exc}")
			if self.clips:
				self.clip_idx = next((i for t in ("sitgreet.vrma", "idle.vrma") for i, c in enumerate(self.clips) if c["name"].lower().split("#")[0] == t), 0)
				self.clip_elapsed = 0.0
		else:
			self._discover_vrma_clips(filepath)
		set_active_vrm_model(self)
		return True

	def LoadAnimation(self, anim_path: str) -> bool:
		if not os.path.exists(anim_path):
			return False
		try:
			self._load_vrma(anim_path)
			return True
		except Exception:
			return False

	def LoadModelJson(self, filepath: str, anim_paths: Optional[List[str]] = None) -> bool:
		return self.LoadModel(filepath, anim_paths=anim_paths)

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

	def SetAutoBlink(self, enable: bool):
		self.auto_blink = bool(enable)

	def SetAutoBreath(self, enable: bool):
		self.auto_breath = bool(enable)

	def SetHeadFollowing(self, enable: bool):
		self.head_following = bool(enable)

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

	def StartMotion(self, group: str, index: Optional[int] = None, priority: int = 3) -> bool:
		return self.PlayClip(group)

	def StartRandomMotion(self, group: str, priority: int = 3) -> bool:
		return self.PlayClip(group)

	def StopAllMotions(self):
		self._speaking_mouth_active = False
		self._mouth_target = 0.0
		self.base_loop = False
		self.StopAllOverlays(fade_out=self.blend_duration)
		self.PlayClip("Idle.vrma")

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

	def PlayClip(self, clip_name: str, loop: bool = True) -> bool:
		idx = self._find_clip_index(clip_name)
		if idx is None:
			return False
		self.base_loop = False
		raw_target = str(clip_name).lower().strip().split("#")[0].strip()
		if idx == self.clip_idx and raw_target.startswith("idle"):
			return True
		self._switch_clip(idx)
		return True

	def SetBaseLoop(self, loop: bool):
		self.base_loop = bool(loop)

	def GetClipNames(self) -> List[str]:
		return [c["name"] for c in self.clips]

	def GetBoneMask(self, mask: Union[str, List[Any], Tuple[Any, ...], set, Dict[Any, float], None] = "full") -> Dict[int, float]:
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
			pt, pr, ps = layer["prev_pose"]
			for i in range(self.num_nodes):
				lt[i] = (1.0 - ba) * pt[i] + ba * lt[i]
				lr[i] = Quat.slerp(pr[i], lr[i], ba)
				ls[i] = (1.0 - ba) * ps[i] + ba * ls[i]
		return lt, lr, ls

	def PlayOverlay(
		self,
		clip_name: Union[str, int],
		mask: Union[str, List[Any], Tuple[Any, ...], set, Dict[Any, float], None] = "upper",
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
		mask: Union[str, List[Any], Tuple[Any, ...], set, Dict[Any, float], None] = "full",
		loop: bool = True,
		fade_in: float = 0.25,
		fade_out: float = 0.25,
		layer_name: str = "blend",
	) -> bool:
		idx_a = self._find_clip_index(clip_a)
		idx_b = self._find_clip_index(clip_b)
		if idx_a is None or idx_b is None:
			return False
		self.base_loop = bool(loop)
		if idx_a != self.clip_idx:
			self._switch_clip(idx_a)
		return self.PlayOverlay(
			idx_b,
			mask=mask,
			weight=weight,
			loop=loop,
			fade_in=fade_in,
			fade_out=fade_out,
			layer_name=layer_name,
		)

	def SetParamById(self, param_id: str, value: float, weight: float = 1.0):
		pid = str(param_id).lower()
		val = float(value) * float(weight)
		if "mouth" in pid or pid in ("parammouthopeny", "parammouthform"):
			self._mouth_target = max(0.0, min(1.0, val))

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

		tyaw = self.target_yaw if self.head_following else 0.0
		tpitch = self.target_pitch if self.head_following else 0.0
		self.skin_mats, self.global_mats = self._compute_pose(dt, tyaw, tpitch)
		self.skin_tbos = [np.ascontiguousarray(m.transpose(0, 2, 1), dtype=np.float32) for m in self.skin_mats]

	def Draw(self):
		if GL is None or not self.draw_calls or self.shader_mgr.program is None:
			return

		GL.glViewport(0, 0, self.viewport_w, self.viewport_h)
		GL.glUseProgram(self.shader_mgr.program)

		c, s = math.cos(self.yaw), math.sin(self.yaw)
		px, py = self.pan_x, self.pan_y
		model_mat = np.array([
			[c, 0, s, px],
			[0, 1, 0, py],
			[-s, 0, c, 0],
			[0, 0, 0, 1]
		], dtype=np.float32)

		view = self._look_at(np.array([0.0, 1.25, self.scale], dtype=np.float32), np.array([0.0, 1.15, 0.0], dtype=np.float32))
		proj = self._perspective(35.0, self.viewport_w / float(self.viewport_h), 0.05, 50.0)

		u = self.shader_mgr.uniforms
		GL.glUniformMatrix4fv(u["u_mvp"], 1, GL.GL_TRUE, proj @ view @ model_mat)
		GL.glUniformMatrix4fv(u["u_model"], 1, GL.GL_TRUE, model_mat)
		GL.glUniform1f(u["u_mouth_weight"], self.mouth_weight)
		GL.glUniform1f(u["u_blink_weight"], self.blink_weight)
		GL.glUniform1i(u["u_use_bone_tex_2d"], 1 if self._use_bone_tex_2d else 0)
		GL.glUniform1i(u["u_bone_tex"], 1)
		GL.glUniform1i(u["u_bone_tex_2d"], 2)

		last_skin = -2
		for vao, count, mode, has_idx, tex_id, color, a_mode, a_cut, dbl, s_idx, n_idx in self.draw_calls:
			if dbl:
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

		GL.glDepthMask(GL.GL_TRUE)
		GL.glActiveTexture(GL.GL_TEXTURE0)

	def Release(self):
		if GL is None:
			return
		for arr, fn in ((self._vaos, GL.glDeleteVertexArrays), (self._vbos, GL.glDeleteBuffers), (self._textures, GL.glDeleteTextures)):
			if arr:
				_try(fn, len(arr), np.array(arr, dtype=np.uint32))
				arr.clear()
		if self.bone_buf:
			_try(GL.glDeleteBuffers, 1, np.array([self.bone_buf], dtype=np.uint32))
			self.bone_buf = 0
		if self.bone_tex:
			_try(GL.glDeleteTextures, 1, np.array([self.bone_tex], dtype=np.uint32))
			self.bone_tex = 0
		self.draw_calls.clear()

	def Dispose(self):
		self.Release()
		self.shader_mgr.release()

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
			try:
				while GL.glGetError() != GL.GL_NO_ERROR:
					pass
			except Exception:
				pass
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
				(GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
			):
				GL.glTexParameteri(GL.GL_TEXTURE_2D, p, v)
			GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
			GL.glActiveTexture(GL.GL_TEXTURE0)

	def _load_vrm_geometry(self, filepath: str):
		gltf, blob = VrmParser.read_glb(filepath)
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
		self.rest_gr, self.rest_gp = VrmParser.compute_rest_transforms(self.nodes, self.parent, self.base_t, self.base_r, self.base_s)

		self.skins = [
			(sk["joints"], VrmParser.accessor_data(gltf, blob, sk["inverseBindMatrices"]).astype(np.float32)
			 if "inverseBindMatrices" in sk
			 else np.broadcast_to(np.eye(4, dtype=np.float32), (len(sk["joints"]), 4, 4)).copy())
			for sk in gltf.get("skins", [])
		]

		mouth_binds, blink_binds = {}, {}
		if "VRMC_vrm" in exts:
			presets = exts["VRMC_vrm"].get("expressions", {}).get("preset", {})
			for k in ("aa", "oh"):
				for b in presets.get(k, {}).get("morphTargetBinds", []):
					ni = b.get("node")
					if ni is not None and 0 <= ni < self.num_nodes and "mesh" in self.nodes[ni]:
						mouth_binds.setdefault(self.nodes[ni]["mesh"], []).append((b["index"], float(b.get("weight", 1.0))))
				if mouth_binds:
					break
			for k in (("blink",) if "blink" in presets else ("blinkLeft", "blinkRight")):
				for b in presets.get(k, {}).get("morphTargetBinds", []):
					ni = b.get("node")
					if ni is not None and 0 <= ni < self.num_nodes and "mesh" in self.nodes[ni]:
						blink_binds.setdefault(self.nodes[ni]["mesh"], []).append((b["index"], float(b.get("weight", 1.0))))
		elif "VRM" in exts:
			for grp in exts["VRM"].get("blendShapeMaster", {}).get("blendShapeGroups", []):
				pr, nm = grp.get("presetName", "").lower(), grp.get("name", "").lower()
				tgt = mouth_binds if (pr in ("a", "aa") or nm in ("a", "aa", "mouth_a", "fcl_mth_a")) else (
					blink_binds if (pr in ("blink", "blink_l", "blink_r") or nm in ("blink", "blink_l", "blink_r")) else None
				)
				if tgt is not None:
					for b in grp.get("binds", []):
						if b.get("mesh") is not None:
							tgt.setdefault(b["mesh"], []).append((b["index"], float(b.get("weight", 100.0)) / 100.0))

		samplers, images = gltf.get("samplers", []), gltf.get("images", [])
		GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
		textures = []

		for tex in gltf.get("textures", []):
			src, img = tex.get("source"), None
			if src is not None and 0 <= src < len(images):
				info = images[src]
				if "bufferView" in info:
					bv = gltf["bufferViews"][info["bufferView"]]
					img = Image.open(io.BytesIO(blob[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]])).convert("RGBA")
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
				(GL.GL_TEXTURE_MAG_FILTER, "magFilter", GL.GL_LINEAR)
			):
				GL.glTexParameteri(GL.GL_TEXTURE_2D, pn, sp.get(pk, pd))
			textures.append(tid)

		vrm0_mats = exts.get("VRM", {}).get("materialProperties", [])
		materials = gltf.get("materials", [])
		mesh_prims = {}

		for m_idx, mesh in enumerate(gltf.get("meshes", [])):
			prims_out = []
			for prim in mesh.get("primitives", []):
				attrs = prim["attributes"]
				if "POSITION" not in attrs:
					continue
				pos = VrmParser.accessor_data(gltf, blob, attrs["POSITION"]).astype(np.float32)
				nv = len(pos)
				if nv == 0:
					continue

				norm = VrmParser.accessor_data(gltf, blob, attrs["NORMAL"]).astype(np.float32) if "NORMAL" in attrs else np.tile([0.0, 0.0, 1.0], (nv, 1)).astype(np.float32)
				uv = VrmParser.accessor_data(gltf, blob, attrs["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in attrs else np.zeros((nv, 2), dtype=np.float32)
				joints = VrmParser.accessor_data(gltf, blob, attrs["JOINTS_0"]).astype(np.uint32) if "JOINTS_0" in attrs else np.zeros((nv, 4), dtype=np.uint32)
				weights = VrmParser.accessor_data(gltf, blob, attrs["WEIGHTS_0"]).astype(np.float32) if "WEIGHTS_0" in attrs else np.zeros((nv, 4), dtype=np.float32)

				targets = prim.get("targets", [])
				mm = sum((
					VrmParser.accessor_data(gltf, blob, targets[i]["POSITION"]).astype(np.float32) * w
					for i, w in mouth_binds.get(m_idx, [])
					if 0 <= i < len(targets) and "POSITION" in targets[i]
				), np.zeros((nv, 3), dtype=np.float32))

				mb = sum((
					VrmParser.accessor_data(gltf, blob, targets[i]["POSITION"]).astype(np.float32) * w
					for i, w in blink_binds.get(m_idx, [])
					if 0 <= i < len(targets) and "POSITION" in targets[i]
				), np.zeros((nv, 3), dtype=np.float32))

				vao = int(GL.glGenVertexArrays(1))
				self._vaos.append(vao)
				GL.glBindVertexArray(vao)

				fdata = np.ascontiguousarray(np.hstack([pos, norm, uv, weights, mm, mb]), dtype=np.float32)
				vbo_f = int(GL.glGenBuffers(1))
				self._vbos.append(vbo_f)
				GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo_f)
				GL.glBufferData(GL.GL_ARRAY_BUFFER, fdata.nbytes, fdata, GL.GL_STATIC_DRAW)

				for loc, cnt, off in ((0, 3, 0), (1, 3, 12), (2, 2, 24), (4, 4, 32), (5, 3, 48), (6, 3, 60)):
					GL.glEnableVertexAttribArray(loc)
					GL.glVertexAttribPointer(loc, cnt, GL.GL_FLOAT, GL.GL_FALSE, 72, ctypes.c_void_p(off))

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

				prims_out.append((vao, cnt, prim.get("mode", GL.GL_TRIANGLES), has_idx, tid, color, a_mode, a_cut, dbl))
			mesh_prims[m_idx] = prims_out

		self.draw_calls = [
			(*e, nd.get("skin", -1), ni)
			for ni, nd in enumerate(self.nodes)
			if "mesh" in nd
			for e in mesh_prims.get(nd["mesh"], [])
		]
		self.draw_calls = [dc for dc in self.draw_calls if dc[6] != 2] + [dc for dc in self.draw_calls if dc[6] == 2]

	def _discover_vrma_clips(self, vrm_path: str):
		vd = os.path.dirname(os.path.abspath(vrm_path))
		for fn in os.listdir(vd):
			if fn.lower().endswith(".vrma"):
				try:
					self._load_vrma(os.path.join(vd, fn))
				except Exception:
					pass

		if self.clips:
			self.clip_idx = next((i for t in ("sitgreet.vrma", "idle.vrma") for i, c in enumerate(self.clips) if c["name"].lower().split("#")[0] == t), 0)
			self.clip_elapsed = 0.0

	def _load_vrma(self, anim_path: str):
		gltf, blob = VrmParser.read_glb(anim_path)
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
		bname = os.path.basename(anim_path)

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
						Quat.norm(Quat.mul(Quat.mul(Quat.mul(dpgi, Quat.mul(Quat.mul(cq, Quat.mul(Quat.mul(g, Quat.mul(r0i, Quat.norm(v))), gi)), cqi)), dpg), self.base_r[dn]))
						for v in vals
					], dtype=np.float32)
				elif path == "translation":
					if bn != "hips":
						continue
					sp_i, dp_i = sparent[sn], self.parent[dn]
					spg = sgr[sp_i] if sp_i >= 0 else _QID.copy()
					dpgi = Quat.conj(self.rest_gr[dp_i]) if dp_i >= 0 else _QID.copy()
					vals = np.array([self.base_t[dn] + Quat.rot(dpgi, Quat.rot(cq, Quat.rot(spg, v - sbt[sn])) * hscale) for v in vals], dtype=np.float32)

				tracks.append((dn, path, interp, times, vals))

			if tracks:
				dur = max(0.0, max_t - (min_t or 0.0))
				self.clips.append({
					"name": bname if len(anims) == 1 else f"{bname}#{ai + 1}",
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

	def _switch_clip(self, new_idx: int):
		if self.clips:
			c = self.clips[self.clip_idx]
			self.prev_pose = self._eval_clip(c, c["min_t"] + ((self.clip_elapsed % c["dur"]) if c["dur"] > 0.0 else 0.0))
			self.blend_time = self.blend_duration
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

	def _apply_layers(self, dt: float, ct: List[np.ndarray], cr: List[np.ndarray], cs: List[np.ndarray]):
		if not self.layers or not self.clips:
			return
		surviving: List[Dict[str, Any]] = []
		for layer in self.layers:
			if not (0 <= layer["clip_idx"] < len(self.clips)):
				continue
			c = self.clips[layer["clip_idx"]]
			dur = c["dur"]
			layer["elapsed"] += dt * layer["speed"]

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

	def _compute_pose(self, dt: float, tyaw: float, tpitch: float):
		if self.anim_enabled and self.clips:
			self.clip_elapsed += dt
			c = self.clips[self.clip_idx]
			if self.auto_cycle and len(self.clips) > 1 and self.clip_elapsed >= c["play_dur"]:
				self.prev_pose = self._eval_clip(c, c["min_t"] + c["dur"])
				self.blend_time = self.blend_duration
				self.clip_idx = (self.clip_idx + 1) % len(self.clips)
				self.clip_elapsed = 0.0
				c = self.clips[self.clip_idx]
			elif c["dur"] > 0.0 and self.clip_elapsed >= c["dur"]:
				if not self.base_loop and not c["name"].lower().startswith("idle.vrma"):
					self.PlayClip("Idle.vrma")
					c = self.clips[self.clip_idx]
				else:
					ct0, cr0, _ = self._eval_clip(c, c["min_t"])
					ct1, cr1, _ = self._eval_clip(c, c["min_t"] + c["dur"])
					is_seamless = all(float(np.dot(r0, r1)) > 0.999 for r0, r1 in zip(cr0, cr1))
					if not is_seamless:
						self.prev_pose = self._eval_clip(c, c["min_t"] + c["dur"])
						self.blend_time = self.blend_duration
					self.clip_elapsed %= c["dur"]

			ct, cr, cs = self._eval_clip(c, c["min_t"] + ((self.clip_elapsed % c["dur"]) if c["dur"] > 0.0 else 0.0))

			if self.blend_time > 0.0 and self.prev_pose is not None:
				self.blend_time = max(0.0, self.blend_time - dt)
				a = 1.0 - (self.blend_time / self.blend_duration)
				pt, pr, ps = self.prev_pose
				for i in range(self.num_nodes):
					ct[i] = (1.0 - a) * pt[i] + a * ct[i]
					cr[i] = Quat.slerp(pr[i], cr[i], a)
					cs[i] = (1.0 - a) * ps[i] + a * cs[i]
				if self.blend_time <= 0.0:
					self.prev_pose = None

			self._apply_layers(dt, ct, cr, cs)
		else:
			ct = [t.copy() for t in self.base_t]
			cr = [r.copy() for r in self.base_r]
			cs = [s.copy() for s in self.base_s]
			for side, zs in (("leftUpperArm", 1.0), ("rightUpperArm", -1.0)):
				ai = self.bone_map.get(side)
				if ai is not None:
					cr[ai] = Quat.norm(Quat.mul(self.base_r[ai], Quat.euler(0.0, 0.0, zs * 1.15)))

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
		f = (target - eye) / np.linalg.norm(target - eye)
		s = np.cross(f, np.array([0.0, 1.0, 0.0], dtype=np.float32))
		s /= np.linalg.norm(s)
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

def init():
	return True


def glInit():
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


def playVRMA(anim_name: str) -> bool:
	m = get_active_vrm_model()
	return m.PlayClip(anim_name) if m else False


def playVRMAOverlay(
	anim_name: str,
	mask: Union[str, List[Any], Tuple[Any, ...], set, Dict[Any, float], None] = "upper",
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
	mask: Union[str, List[Any], Tuple[Any, ...], set, Dict[Any, float], None] = "full",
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
