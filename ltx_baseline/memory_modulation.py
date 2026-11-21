"""Two training-free ways to modulate memory tokens *inside* the denoising loop.

Both wrap `transformer.forward` (like `MemoryGuidance`) and act on the first `n_extra` tokens of the
sequence -- the memory tokens `LTXConditionPipeline` prepends -- so they need no model change.

R1  RELEASE SCHEDULE  (`window=(start, end)`, fractions of the denoising steps)
    Memory is visible to the model only while start <= step/total < end; outside the window the
    forward pass runs on the clip tokens alone (and is CHEAPER). Hypothesis: in a flow-matching
    sampler the first (high-noise) steps lay out global structure/identity and the last ones refine
    detail and motion, so memory shown only early should anchor identity without freezing the clip,
    while memory shown for the whole trajectory (what the first real run did) pins motion too.

R2  TWO-KNOB MEMORY GUIDANCE  (`w_dc`, `w_ac`)
    Memory's influence on the prediction is delta = v_with - v_without, defined on the clip tokens.
    Split it per spatial position into its temporal MEAN (the static / appearance part, "dc") and the
    remainder (what varies over time -- the motion part, "ac"):

        v = v_without + w_dc * DC(delta) + w_ac * AC(delta)

    w_dc = w_ac = w is ordinary memory guidance (the first run: it hurt identity at w = 2, 4).
    w_dc > 1, w_ac <= 1 amplifies what memory says about *how the subject looks* while leaving, or
    damping, what it says about *how things move*. The motivating observation is that the memory
    placements with the best identity recovery froze the video (14-15 % of baseline motion): the
    useful signal and the damage may live in different temporal components.

Honest status: unit-tested for wiring and algebra against the real diffusers pipeline on tiny random
weights; whether either helps real video is exactly what the research notebook measures.
"""
from __future__ import annotations

import torch


def latent_token_shape(pipe, num_frames: int, height: int, width: int) -> tuple[int, int, int]:
    """(frames, h, w) of the clip's latent token grid (LTX-Video: patch sizes are 1)."""
    f = (num_frames - 1) // pipe.vae_temporal_compression_ratio + 1
    return f, height // pipe.vae_spatial_compression_ratio, width // pipe.vae_spatial_compression_ratio


def split_dc_ac(delta: torch.Tensor, shape: tuple[int, int, int], skip_first: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """delta: (B, F*H*W, C) clip-token tensor -> (dc, ac), both (B, F*H*W, C), with dc + ac == delta.

    dc = temporal mean broadcast back over frames, ac = the remainder. The first `skip_first` latent
    frames hold the pinned hand-off frame, whose velocity the scheduler never uses; they are left out
    of the mean (so they do not bias the static part) and put entirely in dc (weights do not matter
    there)."""
    f, h, w = shape
    b, s, c = delta.shape
    if s != f * h * w:
        raise ValueError(f"token count {s} != {f}*{h}*{w}")
    d = delta.reshape(b, f, h * w, c)
    k = skip_first if f > skip_first else 0
    mean = d[:, k:].mean(dim=1, keepdim=True)
    dc = torch.cat([d[:, :k], mean.expand(b, f - k, h * w, c)], dim=1)
    ac = torch.cat([torch.zeros_like(d[:, :k]), d[:, k:] - mean], dim=1)
    return dc.reshape(b, s, c), ac.reshape(b, s, c)


class MemoryModulator:
    """Context manager: `with MemoryModulator(cpipe, n_extra, total_steps, window=(0, .5)): cpipe(...)`.

    Defaults (window (0, 1), w_dc = w_ac = 1) make it a no-op. `shape` = latent_token_shape(...) is
    only needed when w_dc != w_ac. `stats['trace']` records what each denoising call did
    ('plain' | 'released' | 'guided'), which the tests (and the notebook) read back.
    """

    def __init__(self, pipe, n_extra: int, total_steps: int, *, window: tuple[float, float] = (0.0, 1.0),
                 w_dc: float = 1.0, w_ac: float = 1.0, shape: tuple[int, int, int] | None = None):
        if not 0.0 <= window[0] <= window[1] <= 1.0:
            raise ValueError(f"window must satisfy 0 <= start <= end <= 1, got {window}")
        self.pipe, self.n_extra, self.total_steps = pipe, int(n_extra), max(1, int(total_steps))
        self.window, self.w_dc, self.w_ac, self.shape = window, float(w_dc), float(w_ac), shape
        self._orig, self._calls = None, 0
        self.stats = {"plain": 0, "released": 0, "guided": 0, "errors": [], "trace": []}

    # -- context manager -------------------------------------------------------------------
    def __enter__(self):
        self._orig = self.pipe.transformer.forward
        self.pipe.transformer.forward = self._wrapped
        return self

    def __exit__(self, *exc):
        self.pipe.transformer.forward = self._orig
        return False

    # -- helpers ---------------------------------------------------------------------------
    @staticmethod
    def _sample(out):
        if isinstance(out, (tuple, list)):
            return out[0]
        return out.sample if hasattr(out, "sample") else out

    @staticmethod
    def _like(template, tensor):
        if isinstance(template, (tuple, list)):
            return (tensor, *template[1:])
        return type(template)(sample=tensor)

    def memory_visible(self, call: int) -> bool:
        frac = call / self.total_steps
        return self.window[0] <= frac < self.window[1]

    @property
    def modulated(self) -> bool:
        return self.w_dc != 1.0 or self.w_ac != 1.0

    def _run(self, hidden_states, encoder_hidden_states, timestep, *args, **kwargs):
        return self._orig(hidden_states, encoder_hidden_states, timestep, *args, **kwargs)

    def _without_memory(self, hidden_states, encoder_hidden_states, timestep, *args, **kwargs):
        e = self.n_extra
        kw = dict(kwargs)
        if kw.get("video_coords") is not None:
            kw["video_coords"] = kw["video_coords"][..., e:]
        return self._run(hidden_states[:, e:], encoder_hidden_states, timestep[:, e:], *args, **kw)

    # -- the wrapped forward ---------------------------------------------------------------
    def _wrapped(self, hidden_states, encoder_hidden_states, timestep, *args, **kwargs):
        call = self._calls
        self._calls += 1
        e = self.n_extra
        if e <= 0 or hidden_states.shape[1] <= e or (self.window == (0.0, 1.0) and not self.modulated):
            self.stats["plain"] += 1
            self.stats["trace"].append("plain")
            return self._run(hidden_states, encoder_hidden_states, timestep, *args, **kwargs)
        try:
            if not self.memory_visible(call):
                out_no = self._without_memory(hidden_states, encoder_hidden_states, timestep, *args, **kwargs)
                v_no = self._sample(out_no)
                # zero velocity for the memory tokens: the scheduler step leaves them where they are
                full = torch.cat([torch.zeros_like(v_no[:, :e]), v_no], dim=1)
                self.stats["released"] += 1
                self.stats["trace"].append("released")
                return self._like(out_no, full)
            if not self.modulated:
                self.stats["plain"] += 1
                self.stats["trace"].append("plain")
                return self._run(hidden_states, encoder_hidden_states, timestep, *args, **kwargs)

            out_mem = self._run(hidden_states, encoder_hidden_states, timestep, *args, **kwargs)
            out_no = self._without_memory(hidden_states, encoder_hidden_states, timestep, *args, **kwargs)
            v_mem, v_no = self._sample(out_mem), self._sample(out_no)
            delta = v_mem[:, e:] - v_no
            if self.w_dc == self.w_ac:
                clip = v_no + self.w_dc * delta
            else:
                if self.shape is None:
                    raise ValueError("w_dc != w_ac needs shape=latent_token_shape(...)")
                dc, ac = split_dc_ac(delta, self.shape)
                clip = v_no + self.w_dc * dc + self.w_ac * ac
            self.stats["guided"] += 1
            self.stats["trace"].append("guided")
            return self._like(out_mem, torch.cat([v_mem[:, :e], clip], dim=1))
        except Exception as ex:  # noqa: BLE001 - modulation must never lose a run
            self.stats["errors"].append(f"{type(ex).__name__}: {ex}")
            self.stats["trace"].append("fallback")
            return self._run(hidden_states, encoder_hidden_states, timestep, *args, **kwargs)
