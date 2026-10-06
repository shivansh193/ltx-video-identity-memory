"""The Kaggle-relevant combination, at tiny scale: fp16 weights + enable_model_cpu_offload() on
a real CUDA device. LowPassConditioning encodes the image with the VAE *outside* the pipeline
call (where accelerate's offload hooks may not have moved the VAE to the GPU) and
TemporalVarianceGuidance runs a backward pass through the hooked transformer in fp16 -- both
are device/dtype traps the CPU tests cannot see. Skipped without CUDA."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

W = H = 64
FRAMES = 25
STEPS = 4


@pytest.fixture(scope="module")
def gpu_pipe():
    from ltx_baseline.tiny import build_tiny_ltx_i2v_pipeline
    pipe = build_tiny_ltx_i2v_pipeline(seed=0)
    pipe.to(torch.float16)
    pipe.enable_model_cpu_offload()
    return pipe


def test_baseline_generation_works_under_offload_fp16(gpu_pipe, textured_image):
    from ltx_baseline.generate import generate_frames
    frames = generate_frames(gpu_pipe, image=textured_image, prompt="x", width=W, height=H, num_frames=FRAMES,
                             steps=STEPS, guidance=1.0, seed=1, device="cuda", max_sequence_length=16)
    assert len(frames) == FRAMES


def test_low_pass_conditioning_under_offload_fp16(gpu_pipe, textured_image):
    from ltx_baseline.generate import generate_frames, make_generator
    from ltx_baseline.interventions import LowPassConditioning, LowPassSchedule
    gen = make_generator(1, "cuda")
    lpc = LowPassConditioning.prepare(gpu_pipe, textured_image, height=H, width=W, num_frames=FRAMES,
                                      num_steps=STEPS, generator=gen, device=str(gpu_pipe._execution_device),
                                      schedule=LowPassSchedule(sigma0=6.0))
    frames = generate_frames(gpu_pipe, image=textured_image, prompt="x", width=W, height=H, num_frames=FRAMES,
                             steps=STEPS, guidance=1.0, seed=1, device="cuda", generator=gen,
                             latents=lpc.latents, callback=lpc.callback, max_sequence_length=16)
    assert len(frames) == FRAMES


def test_variance_guidance_backward_pass_under_offload_fp16(gpu_pipe, textured_image):
    from ltx_baseline.generate import generate_frames
    from ltx_baseline.interventions import TemporalVarianceGuidance
    with TemporalVarianceGuidance(gpu_pipe, lam=0.03, n_steps=2, patch=2) as tvg:
        frames = generate_frames(gpu_pipe, image=textured_image, prompt="x", width=W, height=H,
                                 num_frames=FRAMES, steps=STEPS, guidance=1.0, seed=1, device="cuda",
                                 max_sequence_length=16)
    assert len(frames) == FRAMES
    assert tvg.stats["errors"] == [], tvg.stats["errors"]
    assert tvg.stats["guided_steps"] == 2
