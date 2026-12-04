# vrm-viewer

A lightweight, decoupled 3D VRM avatar rendering engine and modular framework for Python, designed to work analogously to `live2d-py` (`live2d.Model`).

## Installation

```bash
pip install vrm-viewer
```

## Usage

```python
import vrm_viewer as vrm

# Initialize OpenGL context
vrm.glInit()

# Create model instance
model = vrm.Model()
model.LoadModel("avatar.vrm")
model.Resize(800, 600)

# In your render loop:
model.Drag(cursor_x, cursor_y)
model.Update(dt)
model.Draw()
```
