import inspect

import numpy as np
import pytest
import torch

from ltx_baseline.generate import (
    LTX2_CALL_KWARGS,
    generate_frames,
    pipeline_family,
    video_array_to_frames,
)


def test_ltx2_adapter_only_uses_kwargs_the_real_pipeline_accepts():
    """Static guard for the un-run LTX-2 path: every kwarg we pass must exist in the installed
    diffusers' LTX2ImageToVideoPipeline.__call__ (catches renames across diffusers versions)."""
    diffusers = pytest.importorskip("diffusers")
    if not hasattr(diffusers, "LTX2ImageToVideoPipeline"):
        pytest.skip("diffusers too old for LTX-2")
    params = set(inspect.signature(diffusers.LTX2ImageToVideoPipeline.__call__).parameters)
    assert set(LTX2_CALL_KWARGS) <= params, set(LTX2_CALL_KWARGS) - params


@pytest.mark.parametrize("shape,dtype", [((5, 16, 24, 3), "float32"), ((3, 5, 16, 24), "float32"),
                                          ((5, 16, 24, 3), "uint8")])
def test_video_array_to_frames_handles_layouts_and_dtypes(shape, dtype):
    arr = (np.random.default_rng(0).random(shape) * (255 if dtype == "uint8" else 1)).astype(dtype)
    frames = video_array_to_frames(arr)
    assert len(frames) == 5 and frames[0].size == (24, 16) and frames[0].mode == "RGB"
    frames_t = video_array_to_frames(torch.from_numpy(arr))
    assert len(frames_t) == 5


def test_ltx2_branch_calls_pipeline_with_expected_kwargs_and_converts_output():
    class LTX2ImageToVideoPipeline:                      # name-based family detection
        seen = None

        def __call__(self, **kw):
            type(self).seen = kw
            return np.random.default_rng(0).random((1, 5, 16, 24, 3)), np.zeros((1, 100))

    pipe = LTX2ImageToVideoPipeline()
    assert pipeline_family(pipe) == "ltx2"
    frames = generate_frames(pipe, image="IMG", prompt="p", width=24, height=16, num_frames=5,
                             steps=8, guidance=1.0, seed=3, fps=24, ltx2_sigmas=[1.0, 0.5, 0.0])
    kw = LTX2ImageToVideoPipeline.seen
    assert set(kw) <= set(LTX2_CALL_KWARGS)
    assert kw["return_dict"] is False and kw["output_type"] == "np" and kw["sigmas"] == [1.0, 0.5, 0.0]
    assert len(frames) == 5


def test_ltx2_rejects_ltx1_only_hooks():
    class LTX2ImageToVideoPipeline:
        pass
    with pytest.raises(NotImplementedError):
        generate_frames(LTX2ImageToVideoPipeline(), image=None, prompt="p", width=8, height=8,
                        num_frames=5, steps=1, guidance=1.0, seed=0, callback=lambda *a: None)


def test_ltx1_branch_runs_the_real_tiny_pipeline(tiny_pipe, textured_image):
    assert pipeline_family(tiny_pipe) == "ltx1"
    a = generate_frames(tiny_pipe, image=textured_image, prompt="x", width=64, height=64, num_frames=9,
                        steps=2, guidance=1.0, seed=11, max_sequence_length=16)
    b = generate_frames(tiny_pipe, image=textured_image, prompt="x", width=64, height=64, num_frames=9,
                        steps=2, guidance=1.0, seed=11, max_sequence_length=16)
    assert len(a) == 9 and a[0].size == (64, 64)
    assert list(a[3].getdata()) == list(b[3].getdata())                   # seeded -> reproducible
