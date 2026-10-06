# --- 1a. Dependencies ---------------------------------------------------------
# diffusers is PINNED to the version everything here was tested against (0.40.0: run 2 on Kaggle
# and the local unit tests). The interventions use pipe.prepare_latents / callback hooks, and an
# unpinned `-U` could silently change those. torch/torchvision are left alone on Kaggle so the
# CUDA build stays intact.
import subprocess, sys

PKGS = [
    "diffusers==0.40.0",
    "transformers>=4.44.0",
    "accelerate>=0.33.0",
    "huggingface_hub>=0.24.0",
    "sentencepiece",          # T5 tokenizer (LTX-Video)
    "imageio>=2.34.0",
    "imageio-ffmpeg",         # MP4 writer backend
    "opencv-python-headless", # optical-flow metric
    "pandas",
    "matplotlib",
]
try:
    import torch  # noqa: F401
except ImportError:
    PKGS.insert(0, "torch")
try:
    import torchvision  # noqa: F401
except ImportError:
    PKGS.insert(0, "torchvision")

if globals().get("SKIP_INSTALL"):
    print("SKIP_INSTALL set -> not installing (dry-run harness)")
else:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PKGS], check=True)
    print("dependencies installed")
