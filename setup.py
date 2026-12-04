import os
from setuptools import setup

setup(
    name="vrm-viewer",
    version="1.0.0",
    description="A lightweight decoupled 3D VRM avatar rendering engine and modular framework for Python (live2d-py style)",
    long_description=open("README.md", encoding="utf-8").read() if os.path.exists("README.md") else "",
    long_description_content_type="text/markdown",
    author="FarazNAC",
    license="CC0",
    py_modules=["vrm_viewer"],
    install_requires=[
        "numpy>=1.20.0",
        "Pillow>=8.0.0",
        "PyOpenGL>=3.1.5",
        "glfw>=2.0.0",
    ],
    python_requires=">=3.8",
)
