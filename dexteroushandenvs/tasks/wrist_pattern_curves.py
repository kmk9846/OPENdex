"""Wrist-vs-articulation pattern curves shared by the figure scripts.

The binned-mean pipeline used to live inside
``results/wrist_angle_analysis/plot_wrist_3d_combined.py``; it is factored out
here so the Isaac viewer (``visualize_wrist_retarget.py --wrist-curves``) draws
exactly the same curves in the scene (object frame, metres) that the
matplotlib figure draws on its axes (cm).

Curves are (B, 3) arrays indexed by articulation-angle bin; NaN rows are bins
with no data. Everything is in the object's canonical (base) frame.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO / "results/wrist_angle_analysis"
BIN_W = 2.0  # degrees


def smooth(curve: np.ndarray, window: int = 5) -> np.ndarray:
    half = window // 2
    out = np.full_like(curve, np.nan)
    for b in range(len(curve)):
        seg = curve[max(0, b - half): b + half + 1]
        if (~np.isnan(seg)).sum() >= 2:
            out[b] = np.nanmean(seg)
    return out


def preprocess(sequences: list) -> list:
    """Articulation episode, moving-joint frames, teleport-glitch removal.

    Each sequence is a dict with ``angle`` (T,) degrees and ``wrists``
    {side: (T, 3) metres}; entries are modified in place.
    """
    use = [s for s in sequences if s["angle"].max() > 10.0]
    for s in use:
        open_idx = np.where(s["angle"] > 0.5)[0]
        lo, hi = open_idx[0], open_idx[-1] + 1
        s["angle"] = s["angle"][lo:hi]
        s["wrists"] = {k: v[lo:hi] for k, v in s["wrists"].items()}
        speed = np.abs(np.gradient(s["angle"]))
        speed = np.convolve(speed, np.ones(15) / 15.0, mode="same")
        s["moving"] = speed > 0.05
        for side_name, w in s["wrists"].items():
            step = np.linalg.norm(np.diff(w, axis=0), axis=1)
            bad = np.zeros(len(w), dtype=bool)
            bad[1:] |= step > 0.10
            bad[:-1] |= step > 0.10
            s.setdefault("keep", {})[side_name] = ~bad
    return use


def binned_mean_curves(use_seqs: list, unit_scale: float = 1.0) -> dict:
    """side -> (per-seq display curves (N, B, 3), smoothed mean curve (B, 3)).

    ``unit_scale`` converts metres to the plot unit (1 = m, 100 = cm). Far-off
    sequences/excursions are hidden as in plot_wrist_3d.py.
    """
    max_angle = max(s["angle"].max() for s in use_seqs)
    edges = np.arange(0.0, max_angle + BIN_W, BIN_W)
    centers = 0.5 * (edges[:-1] + edges[1:])
    out = {}
    for side in ("left", "right"):
        per_seq = np.full((len(use_seqs), len(centers), 3), np.nan)
        for i, s in enumerate(use_seqs):
            keep = s["moving"] & s["keep"][side]
            a, w = s["angle"][keep], s["wrists"][side][keep] * unit_scale
            idx = np.digitize(a, edges) - 1
            for b in range(len(centers)):
                m = idx == b
                if m.sum() >= 3:
                    per_seq[i, b] = w[m].mean(axis=0)
        min_seq = 5 if len(use_seqs) >= 5 else 1
        n_seq = (~np.isnan(per_seq[:, :, 0])).sum(axis=0)
        mean = np.where(n_seq[:, None] >= min_seq,
                        np.nanmean(per_seq, axis=0), np.nan)
        per_seq_disp = np.stack([
            np.stack([smooth(per_seq[i, :, k]) for k in range(3)], axis=1)
            for i in range(len(use_seqs))
        ])
        mean_disp = np.stack([smooth(mean[:, k], 3) for k in range(3)], axis=1)
        if len(use_seqs) == 1:
            out[side] = (per_seq_disp[:0], mean_disp)
            continue
        dist = np.linalg.norm(per_seq_disp - mean_disp[None], axis=2)
        per_seq_disp[dist > 0.10 * unit_scale] = np.nan   # 10 cm in plot units
        kept = np.nanmedian(dist, axis=1) < 0.08 * unit_scale
        out[side] = (per_seq_disp[kept], mean_disp)
    return out


def load_human_curves(object_name: str, unit_scale: float = 1.0,
                      cache_dir: Path | str = CACHE_DIR) -> dict:
    """Mean human wrist pattern over the ARCTIC demonstrations of an object."""
    cache = os.path.join(str(cache_dir), f"wrist_vs_angle_cache_{object_name}.npy")
    return binned_mean_curves(preprocess(list(np.load(cache, allow_pickle=True))),
                              unit_scale)


def load_robot_curves(pred_path, gt_path, unit_scale: float = 1.0,
                      name: str = "robot") -> dict:
    """The prior's predicted wrist for one trajectory, binned like the human."""
    with np.load(pred_path) as pred, np.load(gt_path) as gt:
        wrist = np.asarray(pred["pred_wrist"], dtype=np.float64)
        angle = np.degrees(np.asarray(gt["obj_state"], dtype=np.float64)[:, 0])
        valid = np.asarray(gt["valid"], dtype=bool)
    seq = [{
        "name": name,
        "angle": angle[valid],
        "wrists": {"left": wrist[valid, 0:3], "right": wrist[valid, 9:12]},
    }]
    return binned_mean_curves(preprocess(seq), unit_scale)
