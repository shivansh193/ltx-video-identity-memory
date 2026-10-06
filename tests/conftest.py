import numpy as np
import pytest
from PIL import Image


@pytest.fixture(scope="session")
def tiny_pipe():
    """A real LTXImageToVideoPipeline with ~10k random parameters (builds once per test run)."""
    from ltx_baseline.tiny import build_tiny_ltx_i2v_pipeline
    return build_tiny_ltx_i2v_pipeline(seed=0)


@pytest.fixture(scope="session")
def textured_image():
    """Non-constant image -- a flat colour is unchanged by blur and would hide bugs."""
    rng = np.random.default_rng(0)
    arr = (rng.random((64, 64, 3)) * 255).astype("uint8")
    return Image.fromarray(arr)
