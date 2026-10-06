import numpy as np
from PIL import Image, ImageFilter

from ltx_baseline.longvideo import boundary_jump_ratio, chain_segments, pick_handoff_index, sharpness


def _img(seed, blur=0.0):
    rng = np.random.default_rng(seed)
    im = Image.fromarray((rng.random((48, 48, 3)) * 255).astype("uint8"))
    return im.filter(ImageFilter.GaussianBlur(blur)) if blur else im


def test_sharpness_orders_blur_levels():
    assert sharpness(_img(0)) > sharpness(_img(0, 1.0)) > sharpness(_img(0, 3.0))


def test_handoff_picks_the_sharpest_of_the_tail_not_just_the_last_frame():
    frames = [_img(i) for i in range(6)]
    frames[-1] = _img(9, blur=3.0)                         # motion-blurred final frame
    assert pick_handoff_index(frames, window=4) != len(frames) - 1
    assert pick_handoff_index(frames[:3], window=10) in (0, 1, 2)


def test_chain_concatenates_without_duplicating_handoff_frames_and_follows_the_verifier():
    anchor = _img(100)
    calls = []

    def gen(image, prompt, seed):
        calls.append((prompt, seed))
        return [image] + [_img(seed + i) for i in range(1, 5)]       # 5 frames, frame 0 == condition

    def metrics(frames, anchor_img):
        seed_marker = int(np.asarray(frames[1])[0, 0, 0])            # deterministic per clip
        good = (len(calls) % 2 == 0)                                  # 2nd candidate of each pair
        return {"flow_mag_mean": 2.0, "flow_cv": 0.2 if good else 0.8,
                "feat_sim_min": 0.9 if good else 0.7, "anchor_sim_min": 0.9 if good else 0.5}

    res = chain_segments(gen, metrics, anchor, ["p0", "p1", "p2"], candidates_per_segment=2, base_seed=7)
    assert len(calls) == 6
    assert len(res.frames) == 5 + 4 + 4                                # later segments drop frame 0
    assert res.boundaries == [0, 5, 9]
    assert [s["chosen"] for s in res.segments] == [1, 1, 1]            # verifier prefers the "good" one
    assert [c[0] for c in calls] == ["p0", "p0", "p1", "p1", "p2", "p2"]
    assert len({c[1] for c in calls}) == 6                              # every candidate has its own seed


def test_each_segment_is_conditioned_on_the_previous_handoff_frame():
    anchor, seen = _img(1), []

    def gen(image, prompt, seed):
        seen.append(image)
        return [image, _img(seed), _img(seed + 1)]

    chain_segments(gen, lambda f, a: {"flow_mag_mean": 1, "flow_cv": 0, "feat_sim_min": 1, "anchor_sim_min": 1},
                   anchor, ["a", "b"], candidates_per_segment=1)
    assert seen[0] is anchor and seen[1] is not anchor


def test_boundary_jump_ratio():
    flow = [1.0] * 10
    assert boundary_jump_ratio(flow, [0, 5]) == 1.0
    flow[4] = 6.0                                                        # pop at the seam (frames 4->5)
    assert boundary_jump_ratio(flow, [0, 5]) == 6.0
    assert boundary_jump_ratio(flow, [0]) is None
