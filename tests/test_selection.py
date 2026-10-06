import csv

from ltx_baseline.selection import (
    Candidate,
    motion_gate,
    score_candidates,
    select_best,
    write_blind_rating_sheet,
)


def C(i, motion, cv, fmin, **extra):
    return Candidate(index=i, seed=i, metrics={"flow_mag_mean": motion, "flow_cv": cv,
                                               "feat_sim_min": fmin, **extra})


def test_frozen_clip_with_perfect_scores_does_not_win():
    cands = [C(0, 0.01, 0.0, 1.0),          # frozen: "perfectly consistent"
             C(1, 2.0, 0.4, 0.90),
             C(2, 2.2, 0.2, 0.95)]
    best, scores = select_best(cands)
    assert best == 2
    assert scores[0] == float("-inf")


def test_gate_is_relative_to_the_best_mover():
    keep = motion_gate([C(0, 4.0, 0, 1), C(1, 1.9, 0, 1), C(2, 2.1, 0, 1)], frac=0.5)
    assert keep == [True, False, True]


def test_all_frozen_falls_back_to_most_moving():
    keep = motion_gate([C(0, 0.001, 0, 1), C(1, 0.004, 0, 1)])
    assert keep == [False, True]
    assert select_best([C(0, 0.001, 0, 1), C(1, 0.004, 0, 1)])[0] == 1


def test_rank_scoring_is_scale_free_and_prefers_low_cv_high_floor():
    cands = [C(0, 2, 0.9, 0.80), C(1, 2, 0.3, 0.90), C(2, 2, 0.5, 0.85)]
    best, scores = select_best(cands)
    assert best == 1 and scores[1] > scores[2] > scores[0]
    cands2 = [C(0, 2, 90.0, 0.80), C(1, 2, 30.0, 0.90), C(2, 2, 50.0, 0.85)]   # cv x100
    assert select_best(cands2)[0] == 1


def test_extra_metrics_can_drive_selection():
    cands = [C(0, 2, 0.3, 0.9, anchor_sim_min=0.60), C(1, 2, 0.3, 0.9, anchor_sim_min=0.85)]
    best, _ = select_best(cands, higher_better=("feat_sim_min", "anchor_sim_min"))
    assert best == 1


def test_single_survivor_and_ties_do_not_crash():
    assert select_best([C(0, 2, 0.3, 0.9)])[0] == 0
    best, scores = select_best([C(0, 2, 0.3, 0.9), C(1, 2, 0.3, 0.9)])
    assert best == 0 and scores[0] == scores[1]          # ties -> earliest index


def test_blind_rating_sheet_hides_assignment_but_key_recovers_it(tmp_path):
    pairs = [(f"sel{i}.mp4", f"base{i}.mp4") for i in range(20)]
    p = tmp_path / "ratings.csv"
    key = write_blind_rating_sheet(p, pairs, seed=1)
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    keyrows = list(csv.DictReader(open(str(p).replace(".csv", "_KEY.csv"), encoding="utf-8")))
    assert len(rows) == 20 and all(r["preferred"] == "" for r in rows)
    assert {r["A_is"] for r in keyrows} == {"selected", "baseline"}          # both orders occur
    for r, k in zip(rows, keyrows):
        sel = r["clip_A"] if k["A_is"] == "selected" else r["clip_B"]
        assert sel.startswith("sel")
    assert key == keyrows or len(key) == 20
