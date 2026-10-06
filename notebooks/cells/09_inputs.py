# --- 3a. Conditioning image + prompts --------------------------------------------
from PIL import Image, ImageDraw
from diffusers.utils import load_image

REMOTE_IMAGE_CANDIDATES = [
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/cat.png",
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/kandinsky/cat.png",
]


def synth_image(h, w):
    """Deterministic fallback scene (offline runs): gradient sky, sun, two hills."""
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    t = np.linspace(0, 1, h)[:, None]
    arr[..., 0] = (135 + 100 * t).clip(0, 255); arr[..., 1] = (180 + 40 * t).clip(0, 255)
    arr[..., 2] = (235 - 120 * t).clip(0, 255)
    img = Image.fromarray(arr); d = ImageDraw.Draw(img)
    d.ellipse([w * .62, h * .12, w * .62 + w * .1, h * .12 + w * .1], fill=(255, 240, 200))
    d.polygon([(0, h), (w * .35, h * .55), (w * .7, h)], fill=(70, 120, 70))
    d.polygon([(w * .45, h), (w * .8, h * .62), (w, h)], fill=(55, 100, 60))
    return img


cond_image = None
if not SMOKE_TEST:
    for url in REMOTE_IMAGE_CANDIDATES:
        try:
            cond_image = load_image(url).convert("RGB").resize((IMG_W, IMG_H))
            print("conditioning image: downloaded", url)
            break
        except Exception as e:  # noqa: BLE001
            print(f"  could not fetch {url}: {type(e).__name__}")
if cond_image is None:
    cond_image = synth_image(IMG_H, IMG_W)
    print("conditioning image: synthesized scene")

PROMPTS = {
    "long": ("A calm golden-hour landscape: gentle green rolling hills recede toward a soft hazy horizon, "
             "a low warm sun casts long amber light across the grass, thin wisps of cloud drift slowly from "
             "left to right, a light breeze moves through the foreground grass in slow rippling waves, distant "
             "birds glide across the sky, the camera performs a slow smooth dolly-in with a subtle handheld "
             "float, cinematic colour grade, shallow depth of field, photorealistic, 35mm film look, natural "
             "motion, no text, no watermark"),
    "medium": ("Golden-hour rolling green hills, slow breeze moving the grass, thin clouds drifting, "
               "gentle slow cinematic dolly-in, photorealistic"),     # the prompt that FROZE in run 2
    "short": "sunny green hills, gentle wind",
}
# High-motion prompt for the consistency experiments (the calm one froze in run 2, leaving nothing to measure).
EXP2_PROMPT = ("A red sports car speeds along a winding coastal cliff road, tracking shot following the car "
               "from the side, cliffs and pine trees rushing past in the foreground, ocean waves crashing below, "
               "fast continuous motion, dust kicking up behind the wheels, bright midday sun, dynamic handheld "
               "camera, photorealistic")
for k, v in PROMPTS.items():
    print(f"[{k:6}] {len(v.split()):3d} words | {v[:72]}{'...' if len(v) > 72 else ''}")
