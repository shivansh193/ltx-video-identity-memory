"""Offline check of the LTX-2 *diffusers-format* repo: does every parameter the installed diffusers
expects exist in the checkpoint shards with the same shape?  (No weights downloaded: only config
JSONs, shard index JSONs and safetensors HEADERS via HTTP range requests; models are built on the
`meta` device.)

This is the LTX-2 counterpart of verify_checkpoint_mapping.py (which covered LTX-Video 0.9.x
single-file checkpoints -- a different loading mechanism, so that result does not transfer).

    python scripts/verify_ltx2_repo.py                         # Lightricks/LTX-2
    python scripts/verify_ltx2_repo.py --repo rootonchair/LTX-2-19b-distilled
"""
from __future__ import annotations

import argparse
import importlib
import json
import struct

import requests
from accelerate import init_empty_weights
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

# component folder -> (module, class). model_index.json lists the same classes; "ltx2" = diffusers.pipelines.ltx2
COMPONENTS = {
    "transformer": ("diffusers", "LTX2VideoTransformer3DModel"),
    "vae": ("diffusers", "AutoencoderKLLTX2Video"),
    "audio_vae": ("diffusers", "AutoencoderKLLTX2Audio"),
    "connectors": ("diffusers.pipelines.ltx2", "LTX2TextConnectors"),
    "vocoder": ("diffusers.pipelines.ltx2", "LTX2Vocoder"),
}


def header(repo: str, filename: str) -> dict:
    url = hf_hub_url(repo, filename)
    r = requests.get(url, headers={"Range": "bytes=0-7"}, timeout=60)
    r.raise_for_status()
    n = struct.unpack("<Q", r.content)[0]
    r2 = requests.get(url, headers={"Range": f"bytes=8-{7 + n}"}, timeout=60)
    r2.raise_for_status()
    return json.loads(r2.content)


def checkpoint_shapes(repo: str, files: list[str], folder: str, prefer: str) -> dict[str, tuple]:
    """tensor name -> shape, from every shard of one component (index-aware, header-only)."""
    shards = sorted(f for f in files if f.startswith(folder + "/") and f.endswith(".safetensors")
                    and f.split("/")[-1].startswith(prefer))
    out = {}
    for s in shards:
        for k, v in header(repo, s).items():
            if k != "__metadata__":
                out[k] = tuple(v["shape"])
    return out


def check(repo: str, folder: str, files: list[str]) -> bool:
    mod, cls = COMPONENTS[folder]
    model_cls = getattr(importlib.import_module(mod), cls)
    cfg = json.load(open(hf_hub_download(repo, "config.json", subfolder=folder), encoding="utf-8"))
    with init_empty_weights():
        model = model_cls.from_config(cfg)
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    have = checkpoint_shapes(repo, files, folder, prefer="diffusion_pytorch_model")
    missing = sorted(set(expected) - set(have))
    extra = sorted(set(have) - set(expected))
    bad = sorted(k for k in set(expected) & set(have) if expected[k] != have[k])
    n_params = sum(int(__import__("math").prod(s)) for s in expected.values())
    ok = not missing and not bad
    print(f"  [{folder:11}] params={n_params / 1e9:6.3f}B expected={len(expected):5d} in_ckpt={len(have):5d} "
          f"missing={len(missing):3d} extra={len(extra):3d} shape_mismatch={len(bad):3d} -> {'OK' if ok else 'MISMATCH'}")
    if missing:
        print("      missing e.g.", missing[:4])
    if bad:
        print("      shape e.g.", [(k, expected[k], have[k]) for k in bad[:3]])
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Lightricks/LTX-2")
    args = ap.parse_args()
    files = HfApi().list_repo_files(args.repo)
    mi = json.load(open(hf_hub_download(args.repo, "model_index.json"), encoding="utf-8"))
    print(f"{args.repo}: pipeline {mi.get('_class_name')}  components {sorted(k for k in mi if not k.startswith('_'))}")
    ok = True
    for folder in COMPONENTS:
        if any(f.startswith(folder + "/") for f in files):
            ok &= check(args.repo, folder, files)
        else:
            print(f"  [{folder:11}] not in repo")
    print("\nALL DIFFUSERS COMPONENTS MATCH" if ok else "\nMISMATCH -- do not run on this repo/diffusers combination")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
