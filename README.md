# vrm-viewer

A lightweight, decoupled 3D VRM avatar rendering engine and modular framework for Python, designed as a drop-in **`live2d-py` style** alternative for 3D VRM models.

Built on pure Python, NumPy, Pillow, and PyOpenGL—no heavy game engines (Unity, Godot, Blender) or browser stacks required.

## Features

* **VRM 1.0 & VRM 0.x Support:** Parses `.vrm` (GLB) files natively, automatically normalizing coordinate systems and bone orientations across versions.
* **VRMA Animation Playback & Blending:** Automatically discovers and loads `.vrma` animation clips from the model's directory with smooth quaternion SLERP cross-fading and humanoid retargeting.
* **GPU Skinning & Toon Shading:** Hardware-accelerated skeletal skinning via GLSL (with automatic 2D texture fallback for older OpenGL drivers), toon shading, rim lighting, and outline support.
* **AI-Companion Ready:** Built-in procedural lip-sync (`SetSpeakingMouth`), automatic eye blinking, cursor head/eye tracking (`Drag`), and alpha-channel hit detection (`HitPart`) for transparent desktop overlays.
* **`live2d-py` Compatible API:** Uses familiar methods (`glInit`, `LoadModel`, `Resize`, `Drag`, `Update`, `Draw`, `SetParamById`) so existing 2D VTuber/AI projects can swap in 3D avatars with minimal changes.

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
| `model = vrm.Model(vrm_path=None)` | Creates a model instance (optionally loading a `.vrm` immediately). |
| `model.LoadModel(filepath)` | Loads a `.vrm` model and auto-discovers `.vrma` clips in the same directory. |
| `model.Resize(width, height)` | Updates the OpenGL viewport and camera aspect ratio. |
| `model.Update(dt=None)` | Advances animations, lip-sync, blinking, and bone skinning matrices. |
| `model.Draw()` | Renders the model to the active OpenGL framebuffer. |
| `model.Release()` | Frees OpenGL VAOs, VBOs, and textures. |

### Camera & Positioning
* `model.SetScale(scale)` — Adjusts camera distance (`0.4` to `6.0`, default `3.5`).
* `model.SetOffset(x, y)` — Pans the avatar horizontally/vertically.
* `model.SetYaw(radians)` / `model.SetPitch(radians)` — Rotates the avatar root orientation.

### Animation, Lip-Sync & Tracking
* `model.PlayClip(clip_name, loop=True)` — Cross-fades to a loaded `.vrma` clip by filename (e.g., `"Idle.vrma"`).
* `model.SetSpeakingMouth(active: bool)` — Toggles smooth procedural talking mouth movement (ideal for TTS output).
* `model.SetParamById("ParamMouthOpenY", value)` — Directly sets mouth openness (`0.0` to `1.0`) for audio-driven lip-sync.
* `model.Drag(x, y)` — Smoothly rotates neck, head, and eyes toward cursor coordinates (accepts pixel coordinates or normalized `[-1, 1]` coordinates).
* `model.SetAutoBlink(enable: bool)` — Enables or disables automatic periodic blinking.
* `model.SetHeadFollowing(enable: bool)` — Enables or disables cursor head/eye tracking.
* `model.HitPart(x, y)` — Checks pixel alpha under `(x, y)` to detect clicks on the avatar mesh (useful for click-through transparent desktop windows).

---

## License

Released into the public domain under **CC0 1.0 Universal**.
