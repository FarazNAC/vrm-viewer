# vrm-viewer

A lightweight, decoupled 3D VRM avatar rendering engine and modular framework for Python, designed as a drop-in **`live2d-py` style** alternative for 3D VRM models.

Built on pure Python, NumPy, Pillow, and PyOpenGL—no heavy game engines (Unity, Godot, Blender) or browser stacks required.

## Features

- **VRM 1.0 & VRM 0.x Support:** Parses `.vrm` (GLB) files natively or from raw memory `bytes`, automatically normalizing coordinate systems and bone orientations across versions.
- **SpringBone Hair & Clothing Physics:** Integrated Verlet-based simulation parser (`VRMC_springBone` and VRM 0.x secondary animation) for real-time hair and clothing sway reacting dynamically to avatar movement.
- **VRMA Animation Playback & Blending:** Automatically discovers and loads `.vrma` animation clips from disk or memory with smooth quaternion SLERP cross-fading, loop/one-shot controls, speed adjustment, and completion callbacks.
- **Runtime Shader Injection & Custom Uniforms:** Swap vertex or fragment GLSL shaders at runtime without monkey-patching, pass custom uniforms (`float`, `vec2/3/4`, `mat3/4`), and attach `on_before_draw` / `on_after_draw` render hooks.
- **Configurable Toon Shading & Outlines:** Customize light direction, shadow tint, shadow softness, rim lighting, and two-pass inverted-hull outlines via clean Python methods.
- **Full Blendshape & Lip-Sync Pipeline:** GPU-accelerated morph target blending (`RGBA32F` morph textures) supporting all VRM 1.0 presets, custom blendshapes, VRM 0.x aliases, real-time audio RMS mouth openness, and multi-phoneme vowel lip-sync.
- **Procedural Rigging & Camera Controls:** Apply additive or absolute bone rotations/translations, 3D world-space `LookAt` tracking, procedural chest breathing, and camera presets (`face`, `bust`, `half`, `full`).
- **AI-Companion Ready:** Built-in procedural lip-sync (`SetSpeakingMouth`), automatic eye blinking, cursor head/eye tracking (`Drag`), and alpha-channel hit detection (`HitPart`) for transparent desktop overlays.
- **`live2d-py` Compatible API:** Uses familiar methods (`glInit`, `LoadModel`, `Resize`, `Drag`, `Update`, `Draw`, `SetParamById`) so existing 2D VTuber/AI projects can swap in 3D avatars with minimal changes.

---

## Installation

### From PyPI
```bash
pip install vrm-viewer
```

### Directly from GitHub
```bash
pip install git+https://github.com/FarazNAC/vrm-viewer
```

---

## Quickstart (GLFW Window Example)

Because `vrm-viewer` is decoupled from window management, you initialize your own OpenGL 3.3+ context (e.g., via `glfw`, `pygame`, or `PyQt`) and call `model.Update()` and `model.Draw()` inside your render loop:

```python
import glfw
from OpenGL import GL
import vrm_viewer as vrm

def main():
    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW")

    # Request OpenGL 3.3 Core Profile
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)

    width, height = 600, 800
    window = glfw.create_window(width, height, "VRM Viewer", None, None)
    glfw.make_context_current(window)

    # 1. Initialize VRM OpenGL state and load model
    vrm.glInit()
    model = vrm.Model()
    model.LoadModel("avatar.vrm")  # Also auto-loads any .vrma files in the same folder
    model.Resize(width, height)

    # Optional visual & expression customization
    model.SetOutline(enabled=True, width=0.0025, color=(0.20, 0.14, 0.30))
    model.SetLighting(direction=(0.4, 0.8, 1.0), rim_strength=0.3)
    model.SetCameraPreset("bust")
    model.SetExpression("happy", 0.75)

    # Track cursor for head/eye following
    glfw.set_cursor_pos_callback(window, lambda win, x, y: model.Drag(x, y))
    glfw.set_framebuffer_size_callback(window, lambda win, w, h: model.Resize(w, h))

    last_time = glfw.get_time()

    # 2. Main render loop
    while not glfw.window_should_close(window):
        now = glfw.get_time()
        dt = now - last_time
        last_time = now

        GL.glClearColor(0.12, 0.12, 0.16, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        model.Update(dt)
        model.Draw()

        glfw.swap_buffers(window)
        glfw.poll_events()

    model.Release()
    glfw.terminate()

if __name__ == "__main__":
    main()
```

---

## API Reference

### Core Lifecycle

| Method | Description |
| :--- | :--- |
| `vrm.glInit()` | Enables depth testing and alpha blending for VRM rendering. |
| `model = vrm.Model(vrm_path=None, vertex_src=None, fragment_src=None)` | Creates a model instance (optionally loading a `.vrm` or compiling custom shaders immediately). |
| `model.LoadModel(filepath)` | Loads a `.vrm` model and auto-discovers `.vrma` clips in the same directory. |
| `model.LoadModelFromBytes(data, source_name="memory.vrm", discover_dir=None)` | Loads a `.vrm` model directly from in-memory bytes. |
| `model.Resize(width, height)` | Updates the OpenGL viewport and camera aspect ratio. |
| `model.Update(dt=None)` | Advances animations, SpringBone physics, expressions, lip-sync, blinking, breathing, and bone skinning matrices. |
| `model.Draw()` | Renders the model (including the outline pass if enabled) to the active OpenGL framebuffer. |
| `model.Release()` | Frees OpenGL VAOs, VBOs, textures, bone buffers, and shader programs. Supports `with vrm.Model(...) as model:`. |

### Camera & Positioning
- `model.SetScale(scale)` — Adjusts camera distance (`0.4` to `6.0`, default `3.5`).
- `model.SetOffset(x, y)` — Pans the avatar horizontally/vertically.
- `model.SetYaw(radians)` / `model.SetPitch(radians)` — Rotates the avatar root orientation.
- `model.SetCamera(eye, target, fov, near, far)` — Customizes camera view and projection matrices.
- `model.SetCameraPreset(preset)` — Quick framing presets (`"face"`, `"bust"`, `"half"`, `"full"`).
- `model.ResetCamera()` — Reverts camera to default values.

### Shaders, Lighting & Outlines
- `model.SetLighting(...)` — Configures light direction, color, ambient light, shadow tint/threshold/softness, rim color/strength/power.
- `model.SetOutline(enabled=True, width=0.0025, color=..., tint_with_albedo=True)` — Toggles and styles the two-pass inverted-hull outline.
- `model.SetShaders(vertex_src=..., fragment_src=..., vertex_path=..., fragment_path=...)` — Atomically compiles and injects custom GLSL shaders at runtime.
- `model.ResetShaders()` — Reverts to built-in toon shaders.
- `model.SetCustomUniform(name, value)` — Passes custom uniforms (`int`, `float`, `vec2/3/4`, `mat3/4`) to active shaders.
- `model.SetRenderHooks(on_before_draw=..., on_after_draw=...)` — Attaches custom callback hooks around the render pass.

### Animation, Expressions & Lip-Sync
- `model.PlayClip(clip_name, loop=True, blend_duration=0.35, return_to_idle=True)` — Cross-fades to a loaded `.vrma` clip by filename (e.g., `"Idle.vrma"`).
- `model.LoadVRMA(filepath)` / `model.LoadVRMAFromBytes(data, clip_name)` — Loads external animation files or memory buffers.
- `model.SetAnimationSpeed(speed)` — Scales animation playback speed.
- `model.PauseAnimation(paused=True)` — Pauses or resumes animation playback.
- `model.SetClipEndCallback(callback)` — Triggers when a non-looping clip finishes.
- `model.GetExpressions()` / `model.GetExpression(name)` — Inspects available model blendshapes.
- `model.SetExpression(name, weight, duration=0.0)` — Sets an expression weight (`0.0` to `1.0`) with optional smooth fade duration.
- `model.ResetExpressions(duration=0.15)` — Clears all active expressions.
- `model.SetSpeakingMouth(active: bool)` — Toggles smooth procedural talking mouth movement (ideal for TTS output).
- `model.SetMouthOpen(value)` — Sets real-time mouth openness (`0.0` to `1.0`) from audio RMS or mic input.
- `model.SetLipSync(vowels_dict)` — Sets multi-phoneme vowel weights (e.g., `{"aa": 0.7, "oh": 0.3}`).
- `model.SetAutoBlink(enable: bool)` — Enables or disables automatic periodic blinking.
- `model.SetAutoBreath(enable: bool)` — Enables or disables procedural chest/spine breathing.

### Bone Overrides, Tracking & Hit Testing
- `model.GetBoneNames()` — Returns a list of all available humanoid bone names.
- `model.SetBoneRotation(bone_name, rotation, additive=True, is_degrees=False)` — Applies additive or absolute bone rotations (Euler angles or quaternions).
- `model.SetBoneTranslation(bone_name, offset, additive=True)` — Overrides bone translations.
- `model.ClearBoneOverrides()` — Resets all procedural bone overrides.
- `model.LookAt(world_pos)` — Directs head and eyes smoothly toward a 3D world coordinate.
- `model.ClearLookAt()` — Clears 3D world LookAt tracking.
- `model.Drag(x, y)` — Smoothly rotates neck, head, and eyes toward cursor coordinates (accepts pixel coordinates or normalized `[-1, 1]` coordinates).
- `model.SetHeadFollowing(enable: bool)` — Enables or disables cursor head/eye tracking.
- `model.HitPart(x, y)` — Checks pixel alpha under `(x, y)` to detect clicks on the avatar mesh (useful for click-through transparent desktop windows).

---

## License

Released into the public domain under **CC0 1.0 Universal**.