# --- Helpers: condition pipeline, images, one-clip generation ------------------------------
import gc, json, time
import numpy as np
from PIL import Image, ImageDraw
from diffusers.utils import export_to_video, load_image

from ltx_baseline.memory import (MemoryGuidance, MemoryItem, center_crop_resize, extra_token_count,
                                 generate_with_memory, make_condition_pipeline, placements, strength_policy)
from ltx_baseline.memory_eval import (choose_best, motion_retention, paired_summary, pareto_front,
                                      probe_summary, recovery, simulate_drift)
from ltx_baseline.generate import make_generator
from ltx_baseline.longvideo import boundary_jump_ratio

# The condition pipeline SHARES every module (and offload hook) with the loaded I2V pipeline.
cpipe = make_condition_pipeline(pipe)
IMG_H, IMG_W = snap_dim(BASE_H), snap_dim(BASE_W)
NEG = None   # distilled model: guidance 1.0 -> no CFG -> negative prompt unused


def cleanup():
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()


def gen(handoff, items, prompt, seed, num_frames, *, noise=DEFAULT_COND_NOISE, scale=1.0, callback=None):
    """-> (frames, seconds). `handoff` is pinned at frame 0; `items` are memory tokens; `scale` is the D6 lever."""
    cleanup()
    if CUDA and not SMOKE_TEST:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    frames = generate_with_memory(
        cpipe, handoff, items, prompt, width=IMG_W, height=IMG_H, num_frames=num_frames, steps=NUM_STEPS,
        guidance=GUIDANCE, seed=seed, device=GEN_DEVICE, fps=FPS, negative_prompt=NEG, image_cond_noise_scale=noise,
        frame_rate_scale=scale, max_sequence_length=(16 if SMOKE_TEST else None), base_pipe=pipe,
        callback_on_step_end=callback)
    if CUDA and not SMOKE_TEST:
        torch.cuda.synchronize()
    return frames, time.perf_counter() - t0


def save_clip(frames, name):
    path = OUT_DIR / f"{name}.mp4"
    export_to_video(frames, str(path), fps=FPS)
    return str(path)


def n_extra(items):
    return extra_token_count(pipe, len(items), IMG_H, IMG_W)


# --- images: verified-reachable public images + a prompt that matches each (and offline synthetic fallbacks) ---
_BASE = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/"
IMAGE_SPECS = {
    "astronaut": (_BASE + "astronaut.jpg",
                  "A small astronaut in a white and orange suit walks slowly across the grey lunar surface, kicking up fine "
                  "dust, the camera tracks smoothly alongside, soft rim lighting, cinematic, photorealistic"),
    "highway": (_BASE + "cosmos/cosmos-video2world-input.jpg",
                "The camera moves steadily forward along an empty highway, clouds drifting across a blue sky, grass "
                "swaying beside the road, smooth continuous forward motion, photorealistic"),
    "penguin": (_BASE + "penguin.png",
                "A fluffy baby penguin waddles forward across the snow, flapping its small wings, soft golden light, "
                "the camera slowly pulls back, cinematic, photorealistic"),
}


def synth_scene(h, w, hue):
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    t = np.linspace(0, 1, h)[:, None]
    arr[..., 0] = (hue[0] + 100 * t).clip(0, 255); arr[..., 1] = (hue[1] + 40 * t).clip(0, 255)
    arr[..., 2] = (hue[2] - 100 * t).clip(0, 255)
    img = Image.fromarray(arr); d = ImageDraw.Draw(img)
    d.ellipse([w * .62, h * .12, w * .62 + w * .12, h * .12 + w * .12], fill=(255, 240, 200))
    d.polygon([(0, h), (w * .35, h * .55), (w * .7, h)], fill=(70, 120, 70))
    d.rectangle([w * .1, h * .6, w * .25, h * .9], fill=(200, 60, 50))
    return img


SYNTH = {"astronaut": (135, 180, 235), "highway": (200, 150, 120), "penguin": (110, 160, 200)}
anchors, prompts = {}, {}
for name in IMAGE_NAMES:
    url, prompt = IMAGE_SPECS[name]
    img = None
    if not SMOKE_TEST:
        try:
            img = center_crop_resize(load_image(url), IMG_W, IMG_H)
        except Exception as e:  # noqa: BLE001
            print(f"  {name}: download failed ({type(e).__name__}) -> synthetic scene")
    anchors[name] = img if img is not None else synth_scene(IMG_H, IMG_W, SYNTH[name])
    prompts[name] = prompt
print("anchors:", {k: v.size for k, v in anchors.items()}, "| cpipe:", type(cpipe).__name__)
