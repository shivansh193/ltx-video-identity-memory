"""Tiny, randomly-initialised LTX-Video pipeline for CPU smoke tests.

Every component is a few thousand parameters, so a full pipe(...) call (text encode ->
denoise -> VAE decode) takes seconds on a laptop CPU. Output is noise -- this exists to
exercise *our* code paths (callbacks, guidance hooks, metrics, notebook cells) end to end
before spending GPU time, not to produce meaningful video.

Only the tokenizer/text-encoder weights come from the Hub (a ~few-MB random T5).
"""
from __future__ import annotations

import torch

TINY_T5 = "hf-internal-testing/tiny-random-t5"


def build_tiny_ltx_i2v_pipeline(seed: int = 0):
    from diffusers import (
        AutoencoderKLLTXVideo,
        FlowMatchEulerDiscreteScheduler,
        LTXImageToVideoPipeline,
        LTXVideoTransformer3DModel,
    )
    from transformers import AutoTokenizer, T5EncoderModel

    torch.manual_seed(seed)
    latent_channels = 8
    vae = AutoencoderKLLTXVideo(
        in_channels=3, out_channels=3, latent_channels=latent_channels,
        block_out_channels=(8, 8, 8, 8), decoder_block_out_channels=(8, 8, 8, 8),
        layers_per_block=(1, 1, 1, 1, 1), decoder_layers_per_block=(1, 1, 1, 1, 1),
        spatio_temporal_scaling=(True, True, False, False),
        decoder_spatio_temporal_scaling=(True, True, False, False),
        decoder_inject_noise=(False, False, False, False, False),
        upsample_residual=(False, False, False, False), upsample_factor=(1, 1, 1, 1),
        timestep_conditioning=False, patch_size=1, patch_size_t=1,
        encoder_causal=True, decoder_causal=False,
    )
    vae.use_framewise_encoding = False
    vae.use_framewise_decoding = False
    transformer = LTXVideoTransformer3DModel(
        in_channels=latent_channels, out_channels=latent_channels, patch_size=1, patch_size_t=1,
        num_attention_heads=4, attention_head_dim=8, cross_attention_dim=32, num_layers=2,
        caption_channels=32,
    )
    text_encoder = T5EncoderModel.from_pretrained(TINY_T5)
    tokenizer = AutoTokenizer.from_pretrained(TINY_T5)
    scheduler = FlowMatchEulerDiscreteScheduler()
    pipe = LTXImageToVideoPipeline(
        scheduler=scheduler, vae=vae, text_encoder=text_encoder,
        tokenizer=tokenizer, transformer=transformer,
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe
