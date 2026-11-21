"""Memory tokens + memory guidance under fp16 + enable_model_cpu_offload() on a real CUDA device.
The condition pipeline is built from the offloaded I2V pipeline's components (as the notebook does), so this checks
that it shares the offload hooks and that images/extra tokens land on the right device. Skipped without CUDA."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

W = H = 64
FRAMES = 25
STEPS = 4


@pytest.fixture(scope="module")
def gpu_cpipe():
    from ltx_baseline.memory import make_condition_pipeline
    from ltx_baseline.tiny import build_tiny_ltx_i2v_pipeline
    pipe = build_tiny_ltx_i2v_pipeline(seed=0)
    pipe.to(torch.float16)
    pipe.enable_model_cpu_offload()
    return pipe, make_condition_pipeline(pipe)


def _gen(pipe, cpipe, image, items, seed=1):
    from ltx_baseline.memory import generate_with_memory
    return generate_with_memory(cpipe, image, items, "x", width=W, height=H, num_frames=FRAMES, steps=STEPS, guidance=1.0,
                                seed=seed, device="cuda", fps=8, negative_prompt=None, max_sequence_length=16, base_pipe=pipe)


def test_memory_tokens_under_offload_fp16(gpu_cpipe, textured_image):
    from ltx_baseline.memory import MemoryItem
    pipe, cpipe = gpu_cpipe
    frames = _gen(pipe, cpipe, textured_image, [MemoryItem(textured_image, -12, 0.6), MemoryItem(textured_image, FRAMES + 12, 1.0)])
    assert len(frames) == FRAMES


def test_memory_guidance_under_offload_fp16(gpu_cpipe, textured_image):
    from ltx_baseline.memory import MemoryGuidance, MemoryItem, extra_token_count
    pipe, cpipe = gpu_cpipe
    items = [MemoryItem(textured_image, -12, 1.0)]
    with MemoryGuidance(cpipe, n_extra=extra_token_count(pipe, 1, H, W), weight=2.0) as mg:
        frames = _gen(pipe, cpipe, textured_image, items)
    assert len(frames) == FRAMES
    assert mg.stats["errors"] == [], mg.stats["errors"]
    assert mg.stats["guided_steps"] == STEPS


def test_release_and_split_guidance_under_offload_fp16(gpu_cpipe, textured_image):
    from ltx_baseline.memory import MemoryItem, extra_token_count
    from ltx_baseline.memory_modulation import MemoryModulator, latent_token_shape
    pipe, cpipe = gpu_cpipe
    e = extra_token_count(pipe, 1, H, W)
    shape = latent_token_shape(pipe, FRAMES, H, W)
    items = [MemoryItem(textured_image, -12, 1.0)]
    with MemoryModulator(cpipe, e, STEPS, window=(0.0, 0.5)) as rel:
        assert len(_gen(pipe, cpipe, textured_image, items)) == FRAMES
    assert rel.stats["errors"] == [] and rel.stats["trace"] == ["plain", "plain", "released", "released"]
    with MemoryModulator(cpipe, e, STEPS, w_dc=2.0, w_ac=0.5, shape=shape) as split:
        assert len(_gen(pipe, cpipe, textured_image, items)) == FRAMES
    assert split.stats["errors"] == [] and set(split.stats["trace"]) == {"guided"}
