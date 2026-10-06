# --- 2b. Load the pipeline -----------------------------------------------------
# LTX-Video: the single-file checkpoint has no text encoder, so T5 + tokenizer are loaded
# separately (fix from run 1) and the transformer param count is checked against expectation.
# LTX-2: diffusers-format repo via from_pretrained (bf16 + sequential offload, per the diffusers
# docs). SMOKE_TEST: a tiny random pipeline instead of any download.
import time

RESOLVED_SOURCE, N_TX_PARAMS, IDENTITY_OK = None, None, None


def load_ltx1(cfg):
    from diffusers import LTXImageToVideoPipeline
    from transformers import AutoTokenizer, T5EncoderModel
    dt = getattr(torch, cfg["dtype"])
    url = f"https://huggingface.co/{cfg['repo']}/blob/main/{cfg['checkpoint']}"
    try:
        print("loading T5 text encoder + tokenizer ...")
        te = T5EncoderModel.from_pretrained(cfg["repo"], subfolder="text_encoder", torch_dtype=dt)
        tok = AutoTokenizer.from_pretrained(cfg["repo"], subfolder="tokenizer")
        print("loading checkpoint:", url)
        p = LTXImageToVideoPipeline.from_single_file(url, text_encoder=te, tokenizer=tok, torch_dtype=dt)
        src = f"single_file:{cfg['checkpoint']} + text_encoder:{cfg['repo']}"
    except Exception as e:  # noqa: BLE001
        print(f"  single_file path failed: {type(e).__name__}: {e}\n  FALLBACK from_pretrained (identity unverified)")
        p = LTXImageToVideoPipeline.from_pretrained(cfg["repo"], torch_dtype=dt)
        src = f"from_pretrained:{cfg['repo']} (identity unverified)"
    return p, src


def load_ltx2(cfg):
    from diffusers import LTX2ImageToVideoPipeline
    p = LTX2ImageToVideoPipeline.from_pretrained(cfg["repo"], dtype=getattr(torch, cfg["dtype"]))
    return p, f"from_pretrained:{cfg['repo']}"


def configure_for_inference(p, cfg):
    if cfg.get("family") == "ltx2":
        p.vae.enable_tiling()
        (p.enable_sequential_cpu_offload if cfg.get("offload") == "sequential" else p.enable_model_cpu_offload)(device="cuda:0")
        return p
    p.enable_attention_slicing()
    try:
        p.vae.enable_tiling(); p.vae.enable_slicing()
    except Exception as e:  # noqa: BLE001
        print(f"vae tiling/slicing not available: {e}")
    if CUDA:
        p.enable_model_cpu_offload()
    else:
        p.to("cpu")
    return p


def load_model(cfg):
    """-> (pipe, resolved_source, n_transformer_params, identity_ok). Reusable by Experiment 3."""
    p, src = (load_ltx2 if cfg["family"] == "ltx2" else load_ltx1)(cfg)
    n = sum(x.numel() for x in p.transformer.parameters())
    exp = cfg["expected_params_b"]
    ok = abs(n / 1e9 - exp) < max(1.0, exp * 0.15)
    return configure_for_inference(p, cfg), src, n, ok


t0 = time.perf_counter()
if SMOKE_TEST:
    from ltx_baseline.tiny import build_tiny_ltx_i2v_pipeline
    pipe, RESOLVED_SOURCE = build_tiny_ltx_i2v_pipeline(), "tiny-random (SMOKE_TEST)"
    N_TX_PARAMS, IDENTITY_OK = sum(x.numel() for x in pipe.transformer.parameters()), True
else:
    pipe, RESOLVED_SOURCE, N_TX_PARAMS, IDENTITY_OK = load_model(MODEL_CFG)
pipe.set_progress_bar_config(disable=True)
print(f"loaded in {time.perf_counter() - t0:.1f}s | {RESOLVED_SOURCE}")
print(f"transformer: {N_TX_PARAMS / 1e9:.3f} B params -> "
      f"{'OK' if IDENTITY_OK else 'MISMATCH vs expected ' + str(MODEL_CFG.get('expected_params_b')) + 'B -- do not trust downstream results'}")

GEN_DEVICE = "cuda" if (CUDA and not SMOKE_TEST) else "cpu"
EXEC_DEVICE = "cpu" if SMOKE_TEST else str(getattr(pipe, "_execution_device", GEN_DEVICE))
print("generator device:", GEN_DEVICE, "| execution device:", EXEC_DEVICE)
