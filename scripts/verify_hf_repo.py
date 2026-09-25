"""No-GPU pre-flight check for an LTX checkpoint before spending GPU hours on it.

Run 1 (2026-09-06) burned part of a GPU session discovering, at load time, that the
distilled single-file checkpoint has no bundled text encoder. This script does that
discovery ahead of time -- it only lists repo metadata over the Hub API, it never
downloads the multi-GB weight files -- so a bad assumption about a checkpoint's layout
gets caught before the GPU box is even started.

Usage:
    python scripts/verify_hf_repo.py                          # default: the 2B distilled
    python scripts/verify_hf_repo.py --checkpoint ltxv-13b-0.9.8-dev.safetensors
    python scripts/verify_hf_repo.py --list-checkpoints        # just list what's in the repo
"""
from __future__ import annotations

import argparse

from huggingface_hub import HfApi

REPO_ID = "Lightricks/LTX-Video"
REQUIRED_TEXT_ENCODER_SUBFOLDERS = ("text_encoder", "tokenizer")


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="ltxv-2b-0.9.8-distilled.safetensors")
    ap.add_argument("--list-checkpoints", action="store_true")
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
    print(f"file size       : {size_gb:.2f} GB (fp16/native on-disk)" if size_gb else "file size       : unknown")

    te_ok = has_text_encoder_subfolders(api)
    print(f"text_encoder/, tokenizer/ subfolders present in repo : {te_ok}")
    if not te_ok:
        print("  WARNING: from_single_file(..., text_encoder=..., tokenizer=...) needs these;")
        print("  the loader will raise SingleFileComponentError without them (see run 1).")

    if size_gb:
        # very rough VRAM headroom check assuming fp16 weights + ~20% activation/VAE overhead
        est_vram_gb = size_gb * 1.2
        print(f"\nrough VRAM estimate (weights * 1.2, fp16, offload not counted): {est_vram_gb:.1f} GB")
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
