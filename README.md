# vrm-viewer

A lightweight, decoupled 3D VRM avatar rendering engine and modular framework for Python, designed as a drop-in **`live2d-py` style** alternative for 3D VRM models (including **VRoid Studio** exports).

Built on pure Python, NumPy, Pillow, and PyOpenGL—no heavy game engines (Unity, Godot, Blender) or browser stacks required.

## Features

- **VRM 1.0 & VRM 0.x Support:** Parses `.vrm` (GLB) files natively, automatically normalizing coordinate systems, yaw/pitch orientation, and blendshape weights across VRM 0.x and VRM 1.0 schemas.
- **VRoid SpringBone Hair & Clothing Physics:** Integrated Verlet-based simulation parser (`VRMC_springBone` and VRM 0.x `secondaryAnimation` with sphere colliders) for real-time hair and outfit sway.
- **VRMA Animation Playback & Cross-Fading:** Automatically discovers and loads `.vrma` animation clips in the model's directory with smooth quaternion SLERP cross-fading, loop/one-shot controls, speed scaling, and clip-end callbacks.
- **Multi-VRMA Layering, Bone Masking & Pose Blending:** Play multiple `.vrma` clips at the same time—layer upper-body or single-arm gestures over an idle/sitting stance (`PlayOverlay`), mix two clips by weight (`BlendClips`), apply additive motion layers, and cross-fade individual layers smoothly.
- **Simple Open/Close Mouth Loop & Auto-Blink:** Streamlined facial rig controller featuring a smooth open-to-close talking loop (`SetSpeakingMouth`), direct mouth openness helpers (`SetMouthOpen`, `OpenMouth`, `CloseMouth`), and natural periodic auto-blinking (`SetAutoBlink`).
- **Configurable Toon Shading & Outlines:** Customize light direction, shadow tint, shadow softness, rim lighting, two-pass inverted-hull outlines, or supply custom GLSL vertex/fragment shaders at initialization.
- **Procedural Idle Life & Camera Controls:** Built-in chest/spine/neck breathing (`SetAutoBreath`), damped cursor head tracking (`Drag`), camera presets (`face`, `bust`, `half`, `full`), and pixel-alpha hit detection (`HitPart`) for transparent desktop overlays.
- **Additional** Partial animation application options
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

    # Optional visual & facial controls
    model.SetOutline(enabled=True, width=0.0025, color=(0.20, 0.14, 0.30))
    model.SetCameraPreset("bust")
    model.SetAutoBlink(True)
    model.SetSpeakingMouth(True)

    # Optional: layer an upper-body gesture over the base animation
    model.PlayOverlay("Wave.vrma", mask="right_arm", weight=1.0, loop=False, fade_in=0.25, fade_out=0.25)

    # Track cursor for head following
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

### Multi-VRMA Layering & Pose Blending Examples

```python
# 1. Keep Idle/SitGreet on the lower body while waving with the upper body or one arm
model.PlayClip("SitGreet.vrma")
model.SetBaseLoop(True)
model.PlayOverlay("Wave.vrma", mask="right_arm", weight=1.0, loop=True, fade_in=0.25, layer_name="arm")

# Switch or fade out the overlay smoothly
model.PlayOverlay("Peace.vrma", mask="right_arm", layer_name="arm")  # Cross-fades Wave -> Peace
model.StopOverlay(layer_name="arm", fade_out=0.3)

# 2. Blend two full-body clips by weight (e.g., 60% Idle + 40% Sleepy)
model.BlendClips("Idle.vrma", "Sleepy.vrma", weight=0.4, mask="full", loop=True)
model.SetOverlayWeight(0.65, layer_name="blend")

# 3. Custom per-bone weights or additive layering
model.PlayOverlay(
    "Nod.vrma",
    mask={"spine": 0.5, "neck": 0.8, "head": 1.0},
    additive=True,
    loop=True,
    layer_name="head_nod",
)
```

---

## API Reference

### Module-Level Callables

| Callable | Description |
| :--- | :--- |
| `vrm.init()` | Initializes module state and returns `True`. |
| `vrm.glInit()` | Enables OpenGL depth testing and standard alpha blending for VRM rendering. |
| `vrm.dispose()` | Releases the currently active `VRMModel` and clears `VRM_CACHE` and `VRMA_CACHE`. |
| `vrm.loadVRM(path)` | Parses and caches a `.vrm` file in `VRM_CACHE`. |
| `vrm.loadVRMA(path)` | Parses and caches a `.vrma` file in `VRMA_CACHE`. |
| `vrm.playVRM(path)` | Loads a `.vrm` file into the currently active `VRMModel` instance. |
| `vrm.playVRMA(anim_name, loop=None)` | Plays a loaded `.vrma` animation clip on the active `VRMModel`. |
| `vrm.setIdle(clip, play_now=True, blend_duration=None)` | Sets the default/fallback idle `.vrma` clip by name, index, or file path (can be called before or after `LoadModel`). |
| `vrm.playVRMAOverlay(anim_name, mask="upper", weight=1.0, loop=False, fade_in=0.25, fade_out=0.25, speed=1.0, layer_name="overlay", additive=False)` | Plays an overlay `.vrma` clip concurrently on top of the active base animation. |
| `vrm.stopVRMAOverlay(layer_name="overlay", fade_out=None)` | Smoothly fades out and stops a named overlay layer on the active `VRMModel`. |
| `vrm.blendVRMAs(clip_a, clip_b, weight=0.5, mask="full", loop=True, fade_in=0.25, fade_out=0.25, layer_name="blend")` | Blends two loaded `.vrma` clips together on the active `VRMModel`. |
| `vrm.get_active_vrm_model()` | Returns the currently active `VRMModel` instance (or `None`). |
| `vrm.set_active_vrm_model(model)` | Sets the global active `VRMModel` reference. |

---

### Core Model Lifecycle (`vrm.VRMModel` / `vrm.Model`)

| Callable | Description |
| :--- | :--- |
| `vrm.Model(vrm_path=None, vertex_src=None, fragment_src=None)` | Creates a model instance (optionally loading a `.vrm` or compiling custom GLSL shaders immediately). Supports context managers (`with vrm.Model(...) as model:`). |
| `model.LoadModel(filepath, anim_paths=None, idle_clip=None)` | Loads a `.vrm` model, loads `.vrma` clips from `anim_paths` (or discovers the model folder), and starts on the first clip unless `idle_clip` or `SetIdle` is specified. |
| `model.Resize(width, height)` | Updates the OpenGL viewport dimensions and camera aspect ratio. |
| `model.Update(dt=None)` | Advances animations, overlay layers, SpringBone physics, mouth loop, auto-blink, breathing, head tracking, and bone skinning matrices. |
| `model.Draw()` | Renders the model (including the outline pass if enabled) to the active OpenGL framebuffer. |
| `model.Release(release_shader=True)` | Frees OpenGL VAOs, VBOs, textures, bone buffers, and optionally the compiled shader program. |

---

### Mouth, Blinking & Expressions

| Callable / Property | Description |
| :--- | :--- |
| `model.SetSpeakingMouth(active: bool)` | Starts or stops a smooth, natural open-to-close mouth loop (`0 -> peak -> 0`) with varied cadence and pauses. |
| `model.SetMouthOpen(value: float)` | Manually sets mouth openness (`0.0` to `1.0`) and stops the speaking loop. |
| `model.OpenMouth(amount: float = 0.7)` | Convenience helper to open the mouth to `amount`. |
| `model.CloseMouth()` | Convenience helper to close the mouth (`0.0`). |
| `model.SetAutoBlink(enable: bool)` | Enables or disables periodic auto-blinking (`~2.6s–5.2s` interval). |
| `model.SetExpression(name, weight, duration=0.0)` | Sets a supported expression (`"aa"`, `"blink"`, `"happy"`, `"sad"`, `"angry"`, `"neutral"`) with optional fade duration in seconds. |
| `model.mouth_weight` | Property (get/set `float`): current smoothed mouth openness weight (`0.0` to `1.0`). |
| `model.blink_weight` | Read-only property (`float`): current blink closure weight (`0.0` to `1.0`). |
| `model.auto_blink` | Property (get/set `bool`): toggles periodic auto-blinking. |

---

### Animation Playback (`VRMA`)

| Callable / Attribute | Description |
| :--- | :--- |
| `model.LoadVRMA(filepath, clip_name=None)` | Loads an external `.vrma` animation file and retargets it to the model's skeleton. |
| `model.SetIdle(clip, play_now=True, blend_duration=None)` | Picks the default fallback idle animation by clip name, index, or `.vrma` path (defaults to the first loaded clip if never called). |
| `model.GetIdle()` | Returns the filename of the active fallback idle clip (or `None`). |
| `model.PlayClip(clip_name, loop=None, blend_duration=None)` | Cross-fades the base track to a loaded `.vrma` clip by filename or index. |
| `model.StopAllMotions()` | Fades out active overlay layers, stops speaking mouth animation, and returns to the active idle clip. |
| `model.SetBaseLoop(loop: bool)` | Forces the current base clip to loop instead of auto-returning to the idle clip. |
| `model.GetClipNames()` | Returns a list of all loaded `.vrma` clip names. |
| `model.anim_enabled` | `bool` (default `True`): enables or disables skeletal clip playback. |
| `model.anim_paused` | `bool` (default `False`): pauses or resumes the active animation clip. |
| `model.anim_speed` | `float` (default `1.0`): playback speed multiplier. |
| `model.blend_duration` | `float` (default `0.35`): default cross-fade duration in seconds when switching clips. |
| `model.base_loop` | `bool` (default `False`): whether non-idle base clips loop continuously. |
| `model.on_clip_end` | Optional callable `fn(model, clip_name)`: invoked when a non-looping clip finishes. |

---

### Multi-VRMA Layering & Pose Blending

| Callable / Attribute | Description |
| :--- | :--- |
| `model.PlayOverlay(clip_name, mask="upper", weight=1.0, loop=False, fade_in=0.25, fade_out=0.25, speed=1.0, layer_name="overlay", additive=False)` | Plays a `.vrma` clip concurrently on a named overlay channel using bone masking, smooth fade-in/out, optional looping, speed scaling, and additive mode. Replacing an active `layer_name` smoothly cross-fades from the previous overlay pose. |
| `model.BlendClips(clip_a, clip_b, weight=0.5, mask="full", loop=True, fade_in=0.25, fade_out=0.25, layer_name="blend")` | Sets `clip_a` as the base clip and layers `clip_b` on top at `weight` using `mask`. |
| `model.StopOverlay(layer_name="overlay", fade_out=None)` | Smoothly fades out a named overlay layer (or removes immediately if `fade_out=0`). |
| `model.StopAllOverlays(fade_out=None)` | Smoothly fades out (or immediately clears if `fade_out=0`) all active overlay layers. |
| `model.SetOverlayWeight(weight, layer_name="overlay")` | Smoothly adjusts the target blend weight (`0.0` to `1.0`) of an active layer at runtime. |
| `model.SetOverlaySpeed(speed, layer_name="overlay")` | Updates playback speed for a named overlay layer. |
| `model.GetBoneMask(mask="full")` | Resolves a mask preset, humanoid bone name, list/set of bones/node indices, or `{bone: weight}` dict into `{node_idx: weight}`. |
| `model.GetActiveLayers()` | Returns metadata dictionaries for all currently running overlay layers (`layer_name`, `clip_name`, `weight`, `cur_weight`, `elapsed`, `loop`, `stopping`, `additive`, `mask`). |
| `model.BONE_MASK_PRESETS` | Built-in mask presets: `"upper"` (`"upper_body"`), `"lower"` (`"lower_body"`), `"torso"`, `"head"`, `"arms"`, `"left_arm"`, `"right_arm"`, and `"full"` (`"all"`). |
| `model.layers` | List of active internal overlay layer state dictionaries. |

---

### Camera, Pose, Physics & Hit Testing

| Callable / Attribute | Description |
| :--- | :--- |
| `model.SetCamera(eye=None, target=None, fov=None, near=None, far=None)` | Customizes camera position, look-at target, field of view, and clipping planes. |
| `model.SetCameraPreset(preset)` | Applies quick framing presets: `"face"`, `"bust"`, `"half"`, or `"full"`. |
| `model.ResetCamera()` | Resets camera parameters to defaults. |
| `model.SetOutline(enabled=True, width=..., color=...)` | Toggles and configures the two-pass inverted-hull toon outline. |
| `model.SetAutoBreath(enable: bool)` | Enables or disables procedural chest, spine, and neck breathing motion. |
| `model.SetBreathIntensity(intensity: float)` | Scales breathing motion amplitude (`0.0` to `3.0`, default `1.0`). |
| `model.SetHeadFollowing(enable: bool)` | Enables or disables cursor head tracking. |
| `model.SetSpringSensitivity(value)` | Sets the global spring bone sensitivity multiplier (defaults to 5.0). |
| `model.SetSpringParameters(stiffness_scale=1.0, gravity_power=0.1)` | Adjusts bone group stiffness scaling and gravity pull force on spring bones (default gravity 0.1). |
| `model.reset_spring_defaults()` | Resets spring sensitivity to 5.0 and gravity to 0.1 |
| `model.Drag(x, y)` | Smoothly rotates neck and head toward cursor coordinates (accepts pixel coordinates or normalized `[-1, 1]` values). |
| `model.HitPart(x, y, return_all=False)` | Samples framebuffer pixel alpha at `(x, y)` to detect clicks on the avatar mesh (`bool` or `["HitPartBody"]`). |
| `model.on_before_draw` / `model.on_after_draw` | Optional render hooks `fn(model)` called immediately before and after `Draw()`. |
| `model.spring_enabled` | `bool` (default `True`): toggles Verlet SpringBone physics for hair and clothing. |
| `model.light_dir`, `model.light_color`, `model.shadow_tint`, `model.rim_color`, `model.rim_strength` | Direct attributes for customizing toon lighting and rim highlights. |

---

## License

Released into the public domain under **CC0 1.0 Universal**.
