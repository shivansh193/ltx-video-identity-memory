"""Deep structural check: does from_single_file's key-renaming produce EXACTLY the
parameters the target diffusers model expects, with matching shapes -- for the VAE,
the transformer, AND the pipeline-level assembly (scheduler + component list), for a
given checkpoint?

Heavier than verify_hf_repo.py (needs diffusers + accelerate + torch locally) but still
downloads no multi-GB weights: only the checkpoint's safetensors HEADER (a small HTTP
range request -- shapes/dtypes, no data) and the reference repo's small config.json
files. Every tensor is built on the `meta` device via accelerate.init_empty_weights(),
so this is safe to run on a laptop with no meaningful VRAM/RAM budget.

Why this exists: `from_single_file(url, torch_dtype=DTYPE)` (no `config=` kwarg, our
loader's pattern) resolves its component configs via diffusers' own checkpoint-shape
heuristics (`infer_diffusers_model_type` -> a hardcoded reference-repo lookup), NOT
from the checkpoint's own embedded metadata. Picking the wrong reference silently gives
a plausible-looking but WRONG config -- this script catches that before it costs GPU
time, by simulating the exact rename step diffusers runs and diffing the result against
the real target model's real state_dict (built on meta, not materialized).

Usage:
    python scripts/verify_checkpoint_mapping.py                       # both known checkpoints
    python scripts/verify_checkpoint_mapping.py --checkpoint ltxv-13b-0.9.8-dev.safetensors --ref-repo Lightricks/LTX-Video-0.9.7-dev
"""
from __future__ import annotations

import argparse
import json
import struct

import requests
import torch
from accelerate import init_empty_weights
from huggingface_hub import hf_hub_download, hf_hub_url

REPO_ID = "Lightricks/LTX-Video"

# checkpoint -> the reference repo diffusers' own model_type heuristic resolves to when
# NO `config=` is passed (our loader's exact call pattern). Traced by hand from
# diffusers.loaders.single_file_utils.infer_diffusers_model_type's LTX branch:
#   - a `transformer_blocks.47.scale_shift_table` key (48-layer transformer) -> "...-0.9.7"
#   - elif vae.encoder.conv_out.conv.weight.shape[1] == 2048                -> "...-0.9.5"
#   - elif a `vae.decoder.last_time_embedder...` key exists                 -> "...-0.9.1"
#   - else                                                                   -> "ltx-video" (0.9.0)
# Recompute this if diffusers changes the heuristic or a new checkpoint variant is added.
KNOWN_CHECKPOINTS = {
    "ltxv-2b-0.9.8-distilled.safetensors": "Lightricks/LTX-Video-0.9.5",
    "ltxv-13b-0.9.8-dev.safetensors": "Lightricks/LTX-Video-0.9.7-dev",
    "ltxv-13b-0.9.8-dev-fp8.safetensors": "Lightricks/LTX-Video-0.9.7-dev",
}

DTYPE_MAP = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8,
    "U8": torch.uint8, "BOOL": torch.bool,
}


def fetch_header(repo_id: str, filename: str) -> dict:
    url = hf_hub_url(repo_id, filename)
    r = requests.get(url, headers={"Range": "bytes=0-7"}, timeout=30)
    r.raise_for_status()
    header_len = struct.unpack("<Q", r.content)[0]
    r2 = requests.get(url, headers={"Range": f"bytes=8-{7 + header_len}"}, timeout=30)
    r2.raise_for_status()
    return json.loads(r2.content)


def simulate_checkpoint(header: dict) -> dict[str, torch.Tensor]:
    """Builds a fake state dict with REAL shapes/dtypes but zero real data (meta device)."""
    return {
        k: torch.empty(m["shape"], dtype=DTYPE_MAP[m["dtype"]], device="meta")
        for k, m in header.items() if k != "__metadata__"
    }


def check_component(checkpoint_filename: str, ref_repo: str, component: str) -> bool:
    from diffusers import AutoencoderKLLTXVideo, LTXVideoTransformer3DModel
    from diffusers.loaders.single_file_utils import (
        convert_ltx_transformer_checkpoint_to_diffusers,
        convert_ltx_vae_checkpoint_to_diffusers,
    )

    converter_fn, model_cls = {
        "vae": (convert_ltx_vae_checkpoint_to_diffusers, AutoencoderKLLTXVideo),
        "transformer": (convert_ltx_transformer_checkpoint_to_diffusers, LTXVideoTransformer3DModel),
    }[component]

    header = fetch_header(REPO_ID, checkpoint_filename)
    fake_checkpoint = simulate_checkpoint(header)
    converted = converter_fn(fake_checkpoint)
    produced = set(converted.keys())

    cfg_path = hf_hub_download(ref_repo, "config.json", subfolder=component)
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.pop("_class_name", None)
    cfg.pop("_diffusers_version", None)

    with init_empty_weights():
        model = model_cls(**cfg)
    expected_sd = model.state_dict()
    expected = set(expected_sd.keys())

    missing = expected - produced          # would stay randomly-initialized -- silently wrong outputs
    extra = produced - expected            # silently dropped by load_model_dict_into_meta -- usually fine
    shape_mismatches = [
        (k, tuple(expected_sd[k].shape), tuple(converted[k].shape))
        for k in (expected & produced) if tuple(expected_sd[k].shape) != tuple(converted[k].shape)
    ]

    ok = not missing and not shape_mismatches
    status = "OK" if ok else "MISMATCH"
    print(f"  [{component:11}] expected={len(expected):4d} produced={len(produced):4d} "
          f"missing={len(missing):3d} extra={len(extra):3d} shape_mismatches={len(shape_mismatches):3d}  -> {status}")
    if missing:
        print(f"      MISSING sample: {sorted(missing)[:5]}")
    if shape_mismatches:
        print(f"      SHAPE MISMATCH sample: {shape_mismatches[:5]}")
    return ok


def check_pipeline_assembly(ref_repo: str) -> bool:
    """Confirms the reference repo's model_index.json supplies EXACTLY the components
    LTXImageToVideoPipeline.__init__ actually requires (no missing, no class mismatch),
    and sanity-checks the scheduler config it resolves to. The reference repo's own
    declared `_class_name` (e.g. "LTXPipeline" or "LTXConditionPipeline") is expected to
    differ from ours -- diffusers' ConfigMixin.extract_init_dict handles that by design
    (filters config keys against OUR class's signature, not the declared one) -- so that
    mismatch alone is not a problem; this checks the actual component set instead.
    """
    from diffusers import LTXImageToVideoPipeline

    expected_modules, _ = LTXImageToVideoPipeline._get_signature_keys(LTXImageToVideoPipeline)
    expected_modules = set(expected_modules)

    idx_path = hf_hub_download(ref_repo, "model_index.json")
    with open(idx_path, encoding="utf-8") as f:
        model_index = json.load(f)
    declared_class = model_index.pop("_class_name", None)
    model_index.pop("_diffusers_version", None)
    provided_modules = set(model_index.keys())

    missing = expected_modules - provided_modules
    ok = not missing
    print(f"  [pipeline  ] {ref_repo}/model_index.json declares _class_name={declared_class!r} "
          f"(ours: LTXImageToVideoPipeline -- mismatch here is fine, see docstring)")
    print(f"  [pipeline  ] required={sorted(expected_modules)}")
    print(f"  [pipeline  ] provided={sorted(provided_modules)}  missing={sorted(missing) or 'none'}"
          f"  -> {'OK' if ok else 'MISMATCH'}")

    class_mismatches = [
        (name, model_index[name][1]) for name in (expected_modules & provided_modules)
        if name == "scheduler" and model_index[name][1] != "FlowMatchEulerDiscreteScheduler"
    ]
    if class_mismatches:
        print(f"      SCHEDULER CLASS MISMATCH: {class_mismatches}")
        ok = False

    try:
        sched_cfg_path = hf_hub_download(ref_repo, "scheduler_config.json", subfolder="scheduler")
        with open(sched_cfg_path, encoding="utf-8") as f:
            sched_cfg = json.load(f)
        print(f"  [scheduler ] {ref_repo}/scheduler: shift={sched_cfg.get('shift')} "
              f"base_shift={sched_cfg.get('base_shift')} max_shift={sched_cfg.get('max_shift')} "
              f"use_dynamic_shifting={sched_cfg.get('use_dynamic_shifting')}")
    except Exception as e:  # noqa: BLE001
        print(f"      could not fetch scheduler_config.json: {e}")
        ok = False

    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--ref-repo", default=None,
                     help="override the auto-resolved reference repo (for testing the heuristic itself)")
    args = ap.parse_args()

    targets = (
        [(args.checkpoint, args.ref_repo or KNOWN_CHECKPOINTS.get(args.checkpoint))]
        if args.checkpoint else list(KNOWN_CHECKPOINTS.items())
    )

    all_ok = True
    checked_ref_repos = set()
    for checkpoint, ref_repo in targets:
        if ref_repo is None:
            print(f"{checkpoint}: no known reference repo -- pass --ref-repo explicitly")
            all_ok = False
            continue
        print(f"=== {checkpoint}  (resolves to {ref_repo}) ===")
        for component in ("vae", "transformer"):
            all_ok &= check_component(checkpoint, ref_repo, component)
        if ref_repo not in checked_ref_repos:
            all_ok &= check_pipeline_assembly(ref_repo)
            checked_ref_repos.add(ref_repo)
        print()

    if not all_ok:
        raise SystemExit(1)
    print("All checked checkpoints: every expected parameter/component is produced with a matching shape/class.")


if __name__ == "__main__":
    main()
