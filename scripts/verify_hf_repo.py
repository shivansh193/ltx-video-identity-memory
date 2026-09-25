"""No-GPU pre-flight check for an LTX checkpoint before spending GPU hours on it.

Run 1 (2026-09-06) burned part of a GPU session discovering, at load time, that the
distilled single-file checkpoint has no bundled text encoder. This script does that
discovery ahead of time -- it only reads repo metadata over the Hub API plus the first
few KB of the checkpoint's safetensors header (an HTTP range request), it never
downloads the multi-GB weight body -- so a bad assumption about a checkpoint's layout
or dtype composition gets caught before the GPU box is even started.

Usage:
    python scripts/verify_hf_repo.py                                  # default: the 2B distilled
    python scripts/verify_hf_repo.py --checkpoint ltxv-13b-0.9.8-dev.safetensors
    python scripts/verify_hf_repo.py --checkpoint ltxv-13b-0.9.8-dev-fp8.safetensors
    python scripts/verify_hf_repo.py --list-checkpoints                # just list what's in the repo
"""
from __future__ import annotations

import argparse
import json
import struct
from collections import Counter

import requests
from huggingface_hub import HfApi, hf_hub_url

REPO_ID = "Lightricks/LTX-Video"
REQUIRED_TEXT_ENCODER_SUBFOLDERS = ("text_encoder", "tokenizer")

# bytes per element for dtypes safetensors headers commonly report
_DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "F8_E4M3": 1, "F8_E5M2": 1, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
}


def list_checkpoints(api: HfApi) -> list[str]:
    files = api.list_repo_files(REPO_ID)
    return sorted(f for f in files if f.endswith(".safetensors") and "/" not in f)


def checkpoint_size_gb(api: HfApi, filename: str) -> float | None:
    info = api.model_info(REPO_ID, files_metadata=True)
    for s in info.siblings:
        if s.rfilename == filename:
            return (s.size or 0) / 1024**3
    return None


def has_text_encoder_subfolders(api: HfApi) -> bool:
    files = api.list_repo_files(REPO_ID)
    return all(any(f.startswith(f"{sub}/") for f in files) for sub in REQUIRED_TEXT_ENCODER_SUBFOLDERS)


def fetch_safetensors_header(repo_id: str, filename: str) -> dict:
    """Reads ONLY the safetensors header (typically a few hundred KB) via two small
    HTTP range requests -- the multi-GB tensor body is never fetched."""
    url = hf_hub_url(repo_id, filename)
    r = requests.get(url, headers={"Range": "bytes=0-7"}, timeout=30)
    r.raise_for_status()
    header_len = struct.unpack("<Q", r.content)[0]
    r2 = requests.get(url, headers={"Range": f"bytes=8-{7 + header_len}"}, timeout=30)
    r2.raise_for_status()
    return json.loads(r2.content)


def dtype_composition(header: dict) -> tuple[Counter, int]:
    """Returns (per-dtype tensor counts, total element count across all tensors)."""
    counts = Counter()
    total_elements = 0
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        counts[meta["dtype"]] += 1
        n = 1
        for d in meta["shape"]:
            n *= d
        total_elements += n
    return counts, total_elements


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="ltxv-2b-0.9.8-distilled.safetensors")
    ap.add_argument("--list-checkpoints", action="store_true")
    ap.add_argument("--load-dtype", default="float16", choices=["float16", "bfloat16"],
                     help="the torch_dtype you plan to pass to from_single_file")
    args = ap.parse_args()

    api = HfApi()

    if args.list_checkpoints:
        print(f"single-file checkpoints in {REPO_ID}:\n")
        for f in list_checkpoints(api):
            print(f"  {f}")
        return

    print(f"repo            : {REPO_ID}")
    files = api.list_repo_files(REPO_ID)

    exists = args.checkpoint in files
    print(f"checkpoint      : {args.checkpoint}  {'FOUND' if exists else 'MISSING'}")
    if not exists:
        print("\n  Not in the repo. Closest matches:")
        for f in files:
            if f.endswith(".safetensors") and args.checkpoint.split("-")[1] in f:
                print(f"    {f}")
        raise SystemExit(1)

    size_gb = checkpoint_size_gb(api, args.checkpoint)
    print(f"file size       : {size_gb:.2f} GB (on disk, as stored)" if size_gb else "file size       : unknown")

    te_ok = has_text_encoder_subfolders(api)
    print(f"text_encoder/, tokenizer/ subfolders present in repo : {te_ok}")
    if not te_ok:
        print("  WARNING: from_single_file(..., text_encoder=..., tokenizer=...) needs these;")
        print("  the loader will raise SingleFileComponentError without them (see run 1).")

    # --- dtype composition straight from the safetensors header (no download) ---
    print("\nreading safetensors header (small HTTP range request, no weight download)...")
    header = fetch_safetensors_header(REPO_ID, args.checkpoint)
    dtypes, total_elements = dtype_composition(header)
    print(f"tensors         : {sum(dtypes.values())} total, dtype breakdown: {dict(dtypes)}")

    mixed_precision = len(dtypes) > 1
    has_fp8 = any(d.startswith("F8_") for d in dtypes)
    if has_fp8:
        n_fp8 = sum(v for k, v in dtypes.items() if k.startswith("F8_"))
        print(f"  -> {n_fp8}/{sum(dtypes.values())} tensors are natively FP8-quantized "
              f"(mixed-precision checkpoint, not uniform)" if mixed_precision else
              f"  -> uniformly FP8 ({n_fp8} tensors)")

    # --- resident-VRAM estimate: based on the LOAD dtype, not the storage dtype ---
    # diffusers' load_model_dict_into_meta (models/model_loading_utils.py) casts every
    # floating-point tensor to the requested torch_dtype during loading UNLESS an
    # hf_quantizer is configured -- we don't configure one, so an FP8-stored tensor and
    # a BF16-stored tensor end up costing the SAME resident memory once loaded. Storage
    # dtype only affects download size, not the number that matters for "will this fit".
    bytes_per_elem = 2 if args.load_dtype in ("float16", "bfloat16") else 4
    resident_gb = total_elements * bytes_per_elem / 1024**3
    print(f"\nresident VRAM estimate for weights AFTER loading as {args.load_dtype} "
          f"(what actually matters for GPU fit): {resident_gb:.2f} GB")
    if has_fp8:
        print(f"  NOTE: the on-disk FP8 tensors get upcast to {args.load_dtype} during loading "
              "(see load_model_dict_into_meta -- no hf_quantizer is configured in our loader), "
              "so this checkpoint's FP8 storage saves DOWNLOAD SIZE/TIME, not VRAM, on the load "
              "path this repo uses. Genuine FP8 VRAM savings would need torch_dtype=torch.float8_e4m3fn "
              "end-to-end plus a GPU with native FP8 tensor cores (Ada/Hopper, compute capability "
              ">= 8.9) -- an A100 (Ampere, 8.0) does not qualify, and this path is untested here.")

    est_vram_gb = resident_gb * 1.2   # + ~20% activation/VAE-decode headroom
    print(f"rough total VRAM estimate (weights * 1.2 for activation/VAE headroom): {est_vram_gb:.1f} GB")
    for gpu_name, gpu_gb in [("T4", 16), ("L4", 24), ("A100 40GB", 40), ("A100 80GB", 80)]:
        fits = "OK" if est_vram_gb < gpu_gb * 0.85 else "TIGHT/NO (rely on cpu offload)"
        print(f"  vs {gpu_name:10s} ({gpu_gb:3d} GB): {fits}")

    print("\nload path to use (same pattern as the working 2B loader):")
    print(f"""
    text_encoder = T5EncoderModel.from_pretrained("{REPO_ID}", subfolder="text_encoder", torch_dtype=DTYPE)
    tokenizer    = AutoTokenizer.from_pretrained("{REPO_ID}", subfolder="tokenizer")
    pipe = LTXImageToVideoPipeline.from_single_file(
        "https://huggingface.co/{REPO_ID}/blob/main/{args.checkpoint}",
        text_encoder=text_encoder, tokenizer=tokenizer, torch_dtype=DTYPE,
    )""")


if __name__ == "__main__":
    main()
