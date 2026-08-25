"""Train wrist+contact prediction on pure retarget GT across microwave trajectories.

Same model, diffusion schedule, and input format as the stage curriculum
(``WristContactNet`` on 64-frame windows conditioned on BPS-3072 + object
state-7), but supervision is the retargeted Allegro data for all 500 frames of
every trajectory — no robot-rollout splicing, no MANO calibration, no stages.

Data comes from ``export_retarget_wristcontact_gt.py`` outputs
(``results/retarget_gt/microwave_*_retarget_wristcontact_gt.npz``), which embed
their own conditioning (``obj_cano_bps``/``obj_state``), so the trainer has no
rollout dependency. Evaluation compares predictions against the retarget GT of
each trajectory (the training target itself).

Trajectories are keyed ``<object>_<traj>`` (e.g. ``microwave_04_01``), so
several objects can be trained together.

Generalisation fixes (2026-07-28, motivated by ``diagnose_wrist_modes.py``):

* ``--randomize-base on`` (default): every training window gets a random world
  yaw + translation applied to the object base-placement channels
  (``obj_state[1:7]``). The targets are invariant to these channels, so the
  augmentation is exact; without it the model keys each trajectory off its
  accidental object placement (measured: 0.5cm train error becomes 8-16cm when
  the placement channels are swapped or zeroed).
* ``--cond-wrist on`` (default): the conditioning of every window additionally
  carries the (noised) canonical wrist pose at the window's first frame.
  Demonstrations of the same object motion disagree by 6-13cm (subject style),
  so the object trajectory alone under-determines the wrist; seeding each chunk
  with the current wrist selects one coherent mode. Evaluation runs closed-loop:
  window k is conditioned on the blended prediction of windows < k (GT frame 0
  seeds the first window, standing in for the deployed robot's start pose).
* Evaluation adds ``mode_cm``/``gt_mode_cm``: distance of the prediction (and
  of the GT itself) to the nearest TRAIN demonstration. For held-out
  trajectories ``gt_mode_cm`` is the demonstration-diversity floor on
  ``pos_cm``; a prediction is a coherent known style iff ``mode_cm`` is small,
  even when ``pos_cm`` is floor-bound.
* ``--cond-human on`` (default): the conditioning additionally carries the
  demonstration's own MANO keypoints (21 joints x both hands, canonicalised;
  ``export_human_kp.py`` sidecars). These are always available at deployment —
  the object trajectory is extracted from the same demonstration — and they
  nearly determine the retargeted wrist (robot wrist in the human palm frame
  varies only 1-2cm across demonstrations), removing the subject-style
  ambiguity that floors object-only prediction. This turns the model into a
  learned retargeter and is the main lever for unseen-trajectory accuracy.

* ``--robot <name>`` (off by default): append the robot's per-finger kinematic
  structure tokens (``export_robot_structure_tokens.py``) to the decoder's
  cross-attention memory. With a single embodiment in the data this input is
  constant, so it exists for the multi-hand setting (Allegro + Shadow) where
  the targets differ per hand and the tokens let one model serve them all.

Run (objdex env, single GPU):
    python tasks/train_wrist_retarget.py --run retarget_all
Hold out trajectories from training (still evaluated, marked heldout):
    python tasks/train_wrist_retarget.py --run retarget_holdout \
        --holdout microwave_04_01,laptop_01_01
"""

from __future__ import annotations

import argparse
import copy
import csv
import glob
import json
import math
import re
import signal
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation as ScipyRotation
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from train_wrist_stage_curriculum import (
    CONTACT_W,
    DIFFUSION_STEPS,
    T,
    WIN,
    WRIST_W,
    Diffusion,
    NormStats,
    WristContactNet,
    geodesic_deg,
    mats_to_rot6d,
    rot6d_to_mats,
    sinusoidal_table,
    split_hand,
)


class WristContactACT(nn.Module):
    """ACT-style deterministic chunk regression (same encoder/inputs).

    The conditioning window is encoded exactly as in the diffusion model; the
    decoder then cross-attends WIN learned chunk queries and regresses the
    wrist and contact chunks directly — no diffusion timestep, no sampling
    noise. Combined with overlap-averaged inference (temporal ensembling) this
    removes the per-frame sampling jitter of the DDIM path.
    """

    def __init__(self, d: int = 512, nhead: int = 4, ff: int = 1024,
                 cond_width: int = 3072 + 7, robot_width: int = 0):
        super().__init__()
        self.cond_in = nn.Sequential(nn.Linear(cond_width, d), nn.GELU(), nn.Linear(d, d))
        encoder_layer = nn.TransformerEncoderLayer(
            d, nhead, ff, dropout=0.1, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, 4)
        self.query = nn.Parameter(torch.randn(WIN, d) * 0.02)
        decoder_layer = nn.TransformerDecoderLayer(
            d, nhead, ff, dropout=0.1, activation="gelu", batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, 6)
        self.contact_out = nn.Linear(d, CONTACT_W)
        self.wrist_out = nn.Linear(d, WRIST_W)
        self.register_buffer("pe", sinusoidal_table(WIN, d), persistent=False)
        # Embodiment conditioning: per-finger kinematic structure tokens
        # (export_robot_structure_tokens.py) appended to the cross-attention
        # memory. Created last so a robot_width=0 model matches the historical
        # parameter set (and its RNG init draws) exactly.
        if robot_width:
            self.robot_in = nn.Sequential(
                nn.Linear(robot_width, d), nn.GELU(), nn.Linear(d, d)
            )
            self.robot_type = nn.Parameter(torch.randn(d) * 0.02)

    def encode(self, cond: torch.Tensor, robot: torch.Tensor | None = None) -> torch.Tensor:
        memory = self.encoder(self.cond_in(cond) + self.pe[None])
        if robot is not None:
            # (K, robot_width) structure tokens, shared across the batch; no
            # positional encoding — the token set is order-free.
            tokens = self.robot_in(robot) + self.robot_type
            memory = torch.cat(
                [memory, tokens[None].expand(memory.shape[0], -1, -1)], dim=1
            )
        return memory

    def predict(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = (self.query + self.pe)[None].expand(memory.shape[0], -1, -1)
        hidden = self.decoder(tokens, memory)
        return self.contact_out(hidden), self.wrist_out(hidden)

REPO = Path(__file__).resolve().parents[1]
GT_GLOB = str(REPO / "results/retarget_gt/*/*_retarget_wristcontact_gt.npz")
OUT_ROOT = REPO / "results/wrist_retarget"
COND_W = 3072 + 7
HUMAN_W = 2 * 21 * 3  # canonicalised MANO joints, left hand first


def load_trajectories(pattern: str) -> dict[str, dict[str, np.ndarray]]:
    paths = sorted(
        path
        for sub_pattern in pattern.split(",")
        for path in glob.glob(sub_pattern.strip())
    )
    result = {}
    for path in paths:
        # Key on "<object>_<traj>" so ids repeated across objects stay distinct.
        name = re.search(r"([^/]+)_retarget_wristcontact_gt\.npz$", path)
        if name is None:
            raise ValueError(f"Cannot parse trajectory id from {path}")
        data = np.load(path)
        if "synthesized" in data.files and bool(data["synthesized"]):
            # VIS-ONLY files (make_scaled_gt_npz.py): conditioning copied from
            # another robot, wrist/contact not real retarget GT. Keep them out
            # of both the train split and the holdout eval.
            print(f"[train] skipping synthesized GT {Path(path).name} (vis-only)")
            continue
        if not bool(data["valid"].all()):
            raise ValueError(f"{path} contains invalid frames")
        for key, shape in (
            ("wrist_cano", (T, WRIST_W)),
            ("contact", (T, CONTACT_W)),
            ("obj_state", (T, 7)),
        ):
            if data[key].shape != shape:
                raise ValueError(f"{path} {key} has shape {data[key].shape}, expected {shape}")
        entry = {
            "wrist": data["wrist_cano"].astype(np.float32),
            "contact": data["contact"].astype(np.float32),
            "state": data["obj_state"].astype(np.float64),
            "cond": np.concatenate(
                [
                    data["obj_cano_bps"].reshape(T, -1).astype(np.float32),
                    data["obj_state"].astype(np.float32),
                ],
                axis=1,
            ),
        }
        sidecar = Path(path).with_name(
            Path(path).name.replace("_retarget_wristcontact_gt.npz", "_human_kp.npz")
        )
        if sidecar.is_file():
            human = np.load(sidecar)["human_kp_cano"].astype(np.float32)
            if human.shape != (T, HUMAN_W):
                raise ValueError(f"{sidecar} has shape {human.shape}")
            entry["human"] = human
        result[name.group(1)] = entry
    if not result:
        raise FileNotFoundError(f"No GT files match {pattern}")
    return result


def build_norm_stats(
    trajectories: dict[str, dict[str, np.ndarray]],
    train_names: list[str],
    path: Path,
    randomize_base: bool = False,
) -> None:
    def stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = x.mean(axis=0).astype(np.float32)
        std = np.clip(x.std(axis=0), 1e-4, None).astype(np.float32)
        return mean, std

    wrist_all = np.concatenate([trajectories[n]["wrist"] for n in train_names])
    contact_all = np.concatenate([trajectories[n]["contact"] for n in train_names])
    cond_all = np.concatenate([trajectories[n]["cond"] for n in train_names])
    wrist_mean, wrist_std = stats(wrist_all)
    for offset in (0, 9):  # z-score translation only, keep rot6d raw
        wrist_mean[offset + 3 : offset + 9] = 0.0
        wrist_std[offset + 3 : offset + 9] = 1.0
    contact_mean, contact_std = stats(contact_all)
    feat_mean, feat_std = stats(cond_all[:, :3072])
    state_mean, state_std = stats(cond_all[:, 3072:COND_W])
    extra = {}
    if cond_all.shape[1] > COND_W:
        extra["human_mean"], extra["human_std"] = stats(cond_all[:, COND_W:])
    if "wrist_res" in trajectories[train_names[0]]:
        residual_all = np.concatenate(
            [trajectories[n]["wrist_res"] for n in train_names]
        )
        res_mean, res_std = stats(residual_all)
        for offset in (0, 9):  # same convention: z-score translation, rot6d raw
            res_mean[offset + 3 : offset + 9] = 0.0
            res_std[offset + 3 : offset + 9] = 1.0
        extra["wrist_res_mean"], extra["wrist_res_std"] = res_mean, res_std
    if randomize_base:
        # Base-placement channels are randomised during training (the targets
        # are invariant to them), so their statistics must reflect the
        # augmentation range, not the dataset's accidental placements.
        state_mean[1:4] = 0.0
        state_std[1:4] = 1.0
        state_std[4:6] = np.maximum(state_std[4:6], 0.25)
        state_std[6:7] = np.maximum(state_std[6:7], 0.1)
    np.savez(
        path,
        contact_mean=contact_mean, contact_std=contact_std,
        wrist_mean=wrist_mean, wrist_std=wrist_std,
        obj_feat_mean=feat_mean, obj_feat_std=feat_std,
        obj_state_mean=state_mean, obj_state_std=state_std,
        **extra,
    )


# ARCTIC ``mano_joint_coords`` use the MANO joint order, NOT the OpenPose one:
# 0 wrist, 1-3 index (MCP,PIP,DIP), 4-6 middle, 7-9 pinky, 10-12 ring,
# 13-15 thumb, 16-20 tips (thumb, index, middle, ring, pinky). Verified on the
# retargets: joint 13 sits 3.7cm from the wrist (thumb root) while 16-20 are the
# farthest points. The four MCPs are welded to the palm by the fixed MANO shape
# (pairwise distances vary by 0.01-0.07mm over a trajectory), so this set is an
# exact rigid body and carries no finger-flexion information.
RIGID_JOINTS = [0, 1, 4, 7, 10]  # wrist + index/middle/pinky/ring MCP knuckles


def plane_anchor(joints: np.ndarray) -> np.ndarray:
    """(T,21,3) MANO joints -> (T,3,3) palm-plane frame (columns)."""
    wrist = joints[:, 0]
    x_axis = joints[:, 4] - wrist  # middle MCP: palm forward
    x_axis /= np.linalg.norm(x_axis, axis=1, keepdims=True)
    span = joints[:, 1] - joints[:, 10]  # index MCP -> ring MCP: palm lateral
    z_axis = np.cross(x_axis, span)
    z_axis /= np.linalg.norm(z_axis, axis=1, keepdims=True)
    return np.stack([x_axis, np.cross(z_axis, x_axis), z_axis], axis=2)


def carpus_template(entries: list, hand: int) -> np.ndarray:
    """Scale-normalised mean carpus shape (5,3) over the given trajectories."""
    shapes = []
    for entry in entries:
        points = entry["human"].reshape(T, 2, 21, 3)[:, hand][:, RIGID_JOINTS, :]
        centred = points - points.mean(axis=1, keepdims=True)
        shapes.append(
            centred / np.linalg.norm(centred, axis=(1, 2), keepdims=True)
        )
    return np.concatenate(shapes).mean(axis=0)


def procrustes_anchor(joints: np.ndarray, template: np.ndarray) -> np.ndarray:
    """(T,21,3) joints + (5,3) centred template -> (T,3,3) rigid frame.

    Kabsch fit of the rigid carpus to a shared template. Up to a constant
    offset (which the residual target absorbs) this tracks the 3-point palm
    plane to within 0.3 deg on the MANO data, but it least-squares over five
    points, so it degrades gracefully if the keypoints ever carry per-joint
    noise. Both frames are rigid: they carry hand pose only, no finger flexion.
    """
    points = joints[:, RIGID_JOINTS, :].astype(np.float64)
    centred = points - points.mean(axis=1, keepdims=True)
    correlation = np.einsum("ki,fkj->fij", template, centred)
    u, _, vt = np.linalg.svd(correlation)
    flip = np.sign(np.linalg.det(u) * np.linalg.det(vt))
    u[:, :, -1] *= flip[:, None]
    return np.einsum("fij,fjk->fki", u, vt)  # (u @ vt)^T: columns = axes


def normalize_cond(stats: NormStats, cond: torch.Tensor) -> torch.Tensor:
    parts = [
        stats.normalize("obj_feat", cond[..., :3072]),
        stats.normalize("obj_state", cond[..., 3072:COND_W]),
    ]
    if cond.shape[-1] > COND_W:
        parts.append(stats.normalize("human", cond[..., COND_W:]))
    return torch.cat(parts, dim=-1)


@torch.no_grad()
def evaluate(
    ema,
    diffusion,
    stats: NormStats,
    trajectories: dict[str, dict[str, np.ndarray]],
    cond_n: torch.Tensor,
    names: list[str],
    holdout: set[str],
    run_dir: Path,
    step: int,
    eval_stride: int = 16,
    cond_wrist: bool = False,
    wrist_residual: bool = False,
    robot_tokens: torch.Tensor | None = None,
    file_prefix: str = "",
) -> list[dict]:
    device = cond_n.device
    ema.eval()
    # Overlapping windows with edge overhang (clamped indices) and Hann-weighted
    # averaging: every frame is covered at several in-window positions, which
    # removes the 4-6cm seams of non-overlapping windows and matches the
    # edge-padded training distribution at the sequence head/tail.
    stride = max(1, min(eval_stride, WIN))
    starts = list(range(-(WIN - stride), T - stride + 1, stride))
    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(WIN) + 0.5) / WIN)
    hann = hann[:, None].astype(np.float64) + 1e-4
    positions = lambda wrist: np.stack([wrist[:, 0:3], wrist[:, 9:12]], axis=1)
    train_pos = {m: positions(trajectories[m]["wrist"]) for m in names if m not in holdout}
    rows = []
    for traj_index, name in enumerate(names):
        generator = torch.Generator(device=device)
        generator.manual_seed(1234 + traj_index)
        contact_sum = np.zeros((T, CONTACT_W), dtype=np.float64)
        wrist_sum = np.zeros((T, WRIST_W), dtype=np.float64)
        weight_sum = np.zeros((T, 1), dtype=np.float64)
        for start in starts:
            index = np.clip(np.arange(start, start + WIN), 0, T - 1)
            index_t = torch.as_tensor(index, device=device)
            window = cond_n[traj_index, None, index_t]
            if cond_wrist:
                # Closed loop: seed each window with the blended prediction at
                # its first frame (GT frame 0 seeds the very first window — the
                # offline stand-in for the deployed robot's start pose).
                first = int(index[0])
                if weight_sum[first, 0] > 1e-8:
                    context = (wrist_sum[first] / weight_sum[first, 0]).astype(np.float32)
                else:
                    context = trajectories[name]["wrist"][first]
                context_n = stats.normalize("wrist", torch.tensor(context, device=device))
                window = torch.cat(
                    [window, context_n.view(1, 1, -1).expand(1, WIN, -1)], dim=-1
                )
            memory = (
                ema.encode(window, robot_tokens)
                if robot_tokens is not None
                else ema.encode(window)
            )
            if isinstance(ema, WristContactACT):
                contact_hat, wrist_hat = ema.predict(memory)
            else:
                contact_hat, wrist_hat = diffusion.ddim_sample(ema, memory, generator)
            np.add.at(
                contact_sum, index,
                hann * stats.denormalize("contact", contact_hat[0]).cpu().numpy(),
            )
            wrist_value = stats.denormalize(
                "wrist_res" if wrist_residual else "wrist", wrist_hat[0]
            ).cpu().numpy()
            if wrist_residual:
                # Residual head: reconstruct the absolute wrist (translation
                # from the human wrist, rotation from the palm plane) so that
                # blending, context seeding and every metric stay absolute.
                human_wrist = trajectories[name]["human_wrist"][index]
                palm = trajectories[name]["palm_rot"][index]
                wrist_value = wrist_value.copy()
                wrist_value[:, 0:3] += human_wrist[:, 0]
                wrist_value[:, 9:12] += human_wrist[:, 1]
                for hand, offset in ((0, 0), (1, 9)):
                    delta = rot6d_to_mats(
                        wrist_value[:, offset + 3 : offset + 9].astype(np.float64)
                    )
                    wrist_value[:, offset + 3 : offset + 9] = mats_to_rot6d(
                        palm[:, hand] @ delta
                    )
            np.add.at(wrist_sum, index, hann * wrist_value)
            np.add.at(weight_sum, index, hann)
        pred_contact = (contact_sum / weight_sum).astype(np.float32)
        pred_wrist = (wrist_sum / weight_sum).astype(np.float32)
        gt = trajectories[name]
        row = {"step": step, "traj": name, "split": "heldout" if name in holdout else "train"}
        for side in ("left", "right"):
            p_gt, r_gt = split_hand(gt["wrist"], side)
            p_hat, r_hat = split_hand(pred_wrist, side)
            row[f"pos_cm_{side}"] = round(
                float(np.mean(np.linalg.norm(p_gt - p_hat, axis=-1)) * 100.0), 3
            )
            row[f"rot_deg_{side}"] = round(float(np.mean(geodesic_deg(r_gt, r_hat))), 2)
            # Frame-to-frame velocity error: the jitter signal the tracking arm
            # actually feels (mm per frame).
            velocity_error = np.linalg.norm(
                np.diff(p_hat, axis=0) - np.diff(p_gt, axis=0), axis=-1
            )
            row[f"jitter_mm_{side}"] = round(float(velocity_error.mean() * 1000.0), 3)
        mask = gt["contact"] < 0.02
        row["contact_mae_mm"] = (
            round(float(np.abs(pred_contact - gt["contact"])[mask].mean() * 1000.0), 3)
            if mask.any()
            else ""
        )
        # Mode coherence: distance to the nearest TRAIN demonstration, for the
        # prediction and for the GT itself. Demonstrations of one object motion
        # disagree by 6-13cm (subject style), so for held-out trajectories
        # gt_mode_cm is the diversity floor on pos_cm; small mode_cm means the
        # prediction is a coherent known style even when pos_cm sits at that
        # floor.
        others = [m for m in train_pos if m != name]
        if others:
            reference = np.stack([train_pos[m] for m in others])       # (M,T,2,3)
            def nearest_train_cm(query: np.ndarray) -> float:
                distance = np.linalg.norm(reference - query[None], axis=-1).mean(-1)
                return round(float(distance.min(axis=0).mean() * 100.0), 3)
            row["mode_cm"] = nearest_train_cm(positions(pred_wrist))
            row["gt_mode_cm"] = nearest_train_cm(positions(gt["wrist"]))
        else:
            row["mode_cm"] = row["gt_mode_cm"] = ""
        rows.append(row)
        np.savez_compressed(
            run_dir / f"pred_{file_prefix}{name}.npz",
            pred_wrist=pred_wrist,
            pred_contact=pred_contact,
            gt_wrist=gt["wrist"],
            split=row["split"],
        )
    return rows


def prepare_bank(
    bank_name: str,
    pattern: str,
    tokens: "torch.Tensor | None",
    tokens_np: "np.ndarray | None",
    args: argparse.Namespace,
    device: torch.device,
    holdout_all: set,
    run_dir: Path,
    cond_wrist: bool,
    randomize_base: bool,
    cond_human: bool,
    wrist_residual: bool,
) -> SimpleNamespace:
    """Load one robot's GT into normalised GPU tensors with per-robot stats.

    ``bank_name`` is empty for single-robot runs (historical artifact names);
    multi-robot runs suffix per-bank artifacts (norm stats, anchor template)
    and keep separate wrist/contact statistics because hand sizes differ.
    """
    trajectories = load_trajectories(pattern)
    holdout = holdout_all & set(trajectories)
    human_width = 0
    anchor_templates = None
    if cond_human:
        missing = [n for n, entry in trajectories.items() if "human" not in entry]
        if missing:
            raise SystemExit(
                f"--cond-human on but {len(missing)} trajectories lack human_kp "
                f"sidecars (run export_human_kp.py): {missing[:5]}..."
            )
        joint_subset = {
            "wrist": [0],           # wrist position only — no orientation, no fingers
            "palm": [0, 1, 7],      # + index/pinky MCP (defines the palm plane)
            "rigid": RIGID_JOINTS,  # the rigid carpus (anchor points)
            "all": list(range(21)),
        }[args.human_joints]
        human_width = 2 * 3 * len(joint_subset)
        if wrist_residual and args.rot_anchor == "procrustes":
            # Template from TRAIN trajectories only (holdout stays unseen).
            train_entries = [
                entry for name, entry in trajectories.items() if name not in holdout
            ]
            anchor_templates = [
                carpus_template(train_entries, hand) for hand in range(2)
            ]
        for entry in trajectories.values():
            keypoints = entry["human"].reshape(T, 2, 21, 3)
            selected = keypoints[:, :, joint_subset, :]
            entry["cond"] = np.concatenate(
                [entry["cond"], selected.reshape(T, human_width)], axis=1
            )
            entry["human_wrist"] = keypoints[:, :, 0, :].copy()   # (T,2,3)
            if wrist_residual:
                anchor = np.empty((T, 2, 3, 3), dtype=np.float64)
                for hand in range(2):
                    joints = keypoints[:, hand].astype(np.float64)
                    anchor[:, hand] = (
                        procrustes_anchor(joints, anchor_templates[hand])
                        if anchor_templates is not None
                        else plane_anchor(joints)
                    )
                entry["palm_rot"] = anchor
                # Residual targets: translation relative to the human wrist,
                # rotation relative to the hand anchor frame. Both offsets are
                # small and demonstration-consistent, so predictions follow
                # out-of-distribution human hands instead of snapping back to
                # training styles.
                residual = entry["wrist"].copy()
                residual[:, 0:3] -= entry["human_wrist"][:, 0]
                residual[:, 9:12] -= entry["human_wrist"][:, 1]
                for hand, offset in ((0, 0), (1, 9)):
                    mats = rot6d_to_mats(
                        entry["wrist"][:, offset + 3 : offset + 9].astype(np.float64)
                    )
                    delta = np.einsum("fji,fjk->fik", anchor[:, hand], mats)
                    residual[:, offset + 3 : offset + 9] = mats_to_rot6d(delta)
                entry["wrist_res"] = residual.astype(np.float32)
    names = list(trajectories)
    train_names = [n for n in names if n not in holdout]
    if not train_names:
        raise SystemExit(
            f"No training trajectories left after holdout ({bank_name or 'default'})"
        )

    suffix = f"_{bank_name}" if bank_name else ""
    if anchor_templates is not None:
        # Needed to rebuild the rotation anchor at deployment time.
        np.savez(
            run_dir / f"rot_anchor_template{suffix}.npz",
            left=anchor_templates[0], right=anchor_templates[1],
        )
    stats_path = run_dir / f"norm_stats{suffix}.npz"
    build_norm_stats(trajectories, train_names, stats_path, randomize_base)
    stats = NormStats(stats_path, device)

    def to_normed(key: str, name: str) -> torch.Tensor:
        tensor = torch.tensor(trajectories[name][key], device=device)
        if key == "cond":
            return normalize_cond(stats, tensor)
        return stats.normalize(key, tensor)

    cond_n = torch.stack([to_normed("cond", n) for n in names])          # (N,T,cond_width-18)
    wrist_n = torch.stack([to_normed("wrist", n) for n in names])        # (N,T,18) absolute, ctx
    target_key = "wrist_res" if wrist_residual else "wrist"
    target_n = torch.stack([to_normed(target_key, n) for n in names])    # (N,T,18) regression target
    contact_n = torch.stack([to_normed("contact", n) for n in names])    # (N,T,2048)
    train_ids = torch.tensor(
        [names.index(n) for n in train_names], device=device
    )
    # Raw obj_state (numpy) + its normalisation, for the base augmentation.
    state_raw = np.stack([trajectories[n]["state"] for n in names])      # (N,T,7)
    stats_arrays = np.load(stats_path)
    state_mean_np = stats_arrays["obj_state_mean"].astype(np.float64)
    state_std_np = stats_arrays["obj_state_std"].astype(np.float64)
    # Context noise, in normalised units (translations are z-scored, rot6d raw).
    ctx_noise = torch.full((WRIST_W,), args.ctx_noise_rot, device=device)
    for offset in (0, 9):
        ctx_noise[offset:offset + 3] = (
            args.ctx_noise_pos / stats.tensors["wrist_std"][offset:offset + 3]
        )
    return SimpleNamespace(
        name=bank_name, trajectories=trajectories, names=names,
        train_names=train_names, holdout=holdout, stats=stats,
        cond_n=cond_n, wrist_n=wrist_n, target_n=target_n, contact_n=contact_n,
        train_ids=train_ids, state_raw=state_raw,
        state_mean_np=state_mean_np, state_std_np=state_std_np,
        ctx_noise=ctx_noise, tokens=tokens, tokens_np=tokens_np,
        cond_width=COND_W + human_width + (WRIST_W if cond_wrist else 0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="mw_retarget_all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gt-glob", default=GT_GLOB)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=10000)
    parser.add_argument(
        "--eval-stride", type=int, default=16,
        help="window stride for overlap-blended eval (16 = 4x coverage)",
    )
    parser.add_argument(
        "--holdout", default="",
        help="comma list of <object>_<traj> keys, e.g. microwave_04_01,laptop_01_01",
    )
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument(
        "--robot", default="",
        help="condition on these robots' kinematic structure tokens "
             "(results/robot_tokens/<robot>.npz from "
             "export_robot_structure_tokens.py). Comma list = joint "
             "multi-embodiment training with per-step robot round-robin; "
             "non-allegro robots default their GT to "
             "results/retarget_gt_<robot>/ (override via --gt-glob "
             "'name=glob,...'). Empty = no embodiment input (historical model)",
    )
    parser.add_argument(
        "--robot-tokens", type=Path, default=None,
        help="explicit token npz path (overrides the --robot lookup)",
    )
    parser.add_argument(
        "--model", choices=("act", "diffusion"), default="act",
        help="'act' = deterministic chunk regression (smooth), 'diffusion' = DDIM",
    )
    parser.add_argument(
        "--cond-wrist", choices=("on", "off"), default="on",
        help="condition every window on its first-frame wrist (closed-loop eval)",
    )
    parser.add_argument(
        "--randomize-base", choices=("on", "off"), default="on",
        help="random world yaw+translation on obj_state[1:7] per training window",
    )
    parser.add_argument(
        "--cond-human", choices=("on", "off"), default="on",
        help="condition on the demonstration's canonicalised MANO keypoints "
             "(needs export_human_kp.py sidecars)",
    )
    parser.add_argument(
        "--human-joints", choices=("wrist", "palm", "rigid", "all"), default="rigid",
        help="how much of the human hand is observed: wrist position only "
             "(6ch, minimal, no orientation), wrist+index/pinky MCP (18ch), "
             "the rigid carpus wrist+4 MCPs (30ch, default), or all 21 joints "
             "(126ch, the only setting that leaks finger flexion)",
    )
    parser.add_argument(
        "--rot-anchor", choices=("procrustes", "plane"), default="procrustes",
        help="residual rotation anchor: Kabsch fit of the 5-point carpus to a "
             "shared template or the 3-point palm plane (both rigid; they agree "
             "to 0.3 deg up to a constant offset)",
    )
    parser.add_argument(
        "--rot-loss-weight", type=float, default=2.0,
        help="loss weight on the rot6d channels relative to translation",
    )
    parser.add_argument(
        "--wrist-residual", choices=("on", "off"), default="on",
        help="regress the robot wrist relative to the human hand instead of "
             "absolutely: translation as an offset from the human wrist, "
             "rotation relative to the palm plane. Both offsets are small and "
             "demonstration-consistent, so predictions follow "
             "out-of-distribution human hands instead of snapping back to "
             "training styles (requires --cond-human)",
    )
    parser.add_argument("--ctx-noise-pos", type=float, default=0.02,
                        help="std (m) of the training noise on the wrist context translation")
    parser.add_argument("--ctx-noise-rot", type=float, default=0.05,
                        help="std of the training noise on the wrist context rot6d")
    args = parser.parse_args()
    cond_wrist = args.cond_wrist == "on"
    randomize_base = args.randomize_base == "on"
    cond_human = args.cond_human == "on"
    wrist_residual = args.wrist_residual == "on"
    if args.model == "diffusion" and (cond_wrist or randomize_base or cond_human):
        raise SystemExit(
            "--cond-wrist/--randomize-base/--cond-human are implemented for "
            "--model act only; pass them 'off' to train the diffusion model"
        )
    if wrist_residual and not cond_human:
        raise SystemExit("--wrist-residual requires --cond-human on")
    if args.model == "diffusion" and (args.robot or args.robot_tokens):
        raise SystemExit("--robot is implemented for --model act only")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    robot_names = [r.strip() for r in args.robot.split(",") if r.strip()]
    multi = len(robot_names) > 1
    if args.robot_tokens is not None and len(robot_names) != 1:
        raise SystemExit("--robot-tokens overrides the npz for exactly one --robot name")

    token_arrays: dict = {}
    for name in robot_names:
        tokens_path = args.robot_tokens or (REPO / "results/robot_tokens" / f"{name}.npz")
        if not tokens_path.is_file():
            raise SystemExit(
                f"No robot tokens at {tokens_path} — run "
                f"export_robot_structure_tokens.py --robot {name}"
            )
        token_arrays[name] = np.load(tokens_path)["tokens"].astype(np.float32)
        print(
            f"[train] robot tokens: {name} {token_arrays[name].shape} from {tokens_path}"
        )
    widths = {arr.shape[1] for arr in token_arrays.values()}
    if len(widths) > 1:
        raise SystemExit(f"robot token widths differ across robots: {sorted(widths)}")
    robot_width = widths.pop() if widths else 0

    holdout = {t.strip() for t in args.holdout.split(",") if t.strip()}
    run_dir = OUT_ROOT / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)

    def bank_patterns() -> list:
        """(robot name, GT glob) per bank; token count may differ per robot,
        token width may not (checked above)."""
        if not multi:
            return [(robot_names[0] if robot_names else "", args.gt_glob)]
        overrides = dict(
            part.split("=", 1) for part in args.gt_glob.split(",") if "=" in part
        )
        if args.gt_glob != GT_GLOB and not overrides:
            raise SystemExit("multi-robot runs take --gt-glob as 'name=glob,...' pairs")
        patterns = []
        for name in robot_names:
            default = (
                GT_GLOB if name == "allegro"
                else str(REPO / f"results/retarget_gt_{name}/*/*_retarget_wristcontact_gt.npz")
            )
            patterns.append((name, overrides.get(name, default)))
        return patterns

    banks = []
    for name, pattern in bank_patterns():
        tokens_np = token_arrays.get(name)
        bank = prepare_bank(
            name if multi else "", pattern,
            None if tokens_np is None else torch.tensor(tokens_np, device=device),
            tokens_np, args, device, holdout, run_dir,
            cond_wrist, randomize_base, cond_human, wrist_residual,
        )
        bank.name = name
        banks.append(bank)
        print(
            f"[train] bank {name or 'default'}: {len(bank.train_names)} train / "
            f"{len(bank.holdout)} holdout trajs"
        )
    unknown = holdout - set().union(*(set(bank.trajectories) for bank in banks))
    if unknown:
        raise SystemExit(f"--holdout entries not found: {sorted(unknown)}")
    cond_widths = {bank.cond_width for bank in banks}
    if len(cond_widths) != 1:
        raise SystemExit(f"conditioning widths differ across banks: {cond_widths}")

    augment_rng = np.random.default_rng(args.seed + 1)
    # Per-channel wrist loss weight: emphasise the rot6d channels.
    wrist_weight = torch.ones(WRIST_W, device=device)
    for offset in (0, 9):
        wrist_weight[offset + 3 : offset + 9] = args.rot_loss_weight

    cond_width = cond_widths.pop()
    net = (
        WristContactACT(cond_width=cond_width, robot_width=robot_width)
        if args.model == "act"
        else WristContactNet()
    ).to(device)
    ema = copy.deepcopy(net)
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    diffusion = Diffusion(device)
    if args.init_ckpt is not None:
        payload = torch.load(args.init_ckpt, map_location=device)
        net.load_state_dict(payload["model"])
        ema.load_state_dict(payload["ema"])
        print(f"[train] initialized from {args.init_ckpt}")

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-3)

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    parameter_count = sum(p.numel() for p in net.parameters()) / 1e6
    print(
        f"[train] model {parameter_count:.1f}M params, "
        f"{sum(len(b.train_names) for b in banks)} train trajs across "
        f"{len(banks)} bank(s), holdout {sorted(holdout) or 'none'}"
    )
    train_trajs = (
        {bank.name: bank.train_names for bank in banks}
        if multi else banks[0].train_names
    )
    (run_dir / "config.json").write_text(
        json.dumps(
            {**{k: str(v) for k, v in vars(args).items()},
             "train_trajs": train_trajs, "holdout": sorted(holdout)},
            indent=2,
        )
    )

    log_stream = open(run_dir / "log.csv", "a", newline="")
    log_writer = csv.writer(log_stream)
    log_writer.writerow(["step", "loss", "loss_contact", "loss_wrist", "loss_temporal", "lr"])
    curve_fields = [
        "step", "traj", "split",
        "pos_cm_left", "rot_deg_left", "jitter_mm_left",
        "pos_cm_right", "rot_deg_right", "jitter_mm_right",
        "contact_mae_mm", "mode_cm", "gt_mode_cm",
    ]
    curve_stream = open(run_dir / "curve.csv", "a", newline="")
    curve_writer = csv.DictWriter(curve_stream, fieldnames=curve_fields)
    curve_writer.writeheader()
    tb = SummaryWriter(str(run_dir / "tb"))

    def save_checkpoint(tag: str, step: int) -> Path:
        path = run_dir / f"{tag}.pth"
        torch.save(
            {
                "model": net.state_dict(),
                "ema": ema.state_dict(),
                "step": step,
                "train_trajs": train_trajs,
                "holdout": sorted(holdout),
                "model_type": args.model,
                # Embedded so deployment needs no robot_tokens npz lookup.
                "robot": args.robot or None,
                "robot_tokens": (
                    {bank.name: bank.tokens_np for bank in banks}
                    if multi else banks[0].tokens_np
                ),
                "arch": {
                    "d": 512, "nhead": 4, "ff": 1024, "win": WIN,
                    "robot_width": robot_width,
                    "cond_width": cond_width, "cond_wrist": cond_wrist,
                    "randomize_base": randomize_base, "cond_human": cond_human,
                    "human_joints": args.human_joints if cond_human else None,
                    "wrist_residual": wrist_residual,
                    "rot_anchor": args.rot_anchor if wrist_residual else None,
                    "rot_loss_weight": args.rot_loss_weight,
                },
            },
            path,
        )
        return path

    def run_eval(step: int) -> None:
        rows = []
        for bank in banks:
            bank_rows = evaluate(
                ema, diffusion, bank.stats, bank.trajectories, bank.cond_n,
                bank.names, bank.holdout, run_dir, step, args.eval_stride,
                cond_wrist, wrist_residual, bank.tokens,
                file_prefix=f"{bank.name}_" if multi else "",
            )
            if multi:
                for row in bank_rows:
                    row["traj"] = f"{bank.name}:{row['traj']}"
            rows.extend(bank_rows)
        for row in rows:
            curve_writer.writerow(row)
            for key in curve_fields[3:]:
                if row[key] != "":  # e.g. contact_mae_mm with no GT contact <2cm
                    tb.add_scalar(f"traj_{key}/{row['traj']}", row[key], step)
        curve_stream.flush()
        for split in ("train", "heldout"):
            subset = [r for r in rows if r["split"] == split]
            if subset:
                def mean(key):
                    values = [r[key] for r in subset if r[key] != ""]
                    return sum(values) / len(values) if values else float("nan")
                for key in curve_fields[3:]:
                    tb.add_scalar(f"eval_{split}/{key}", mean(key), step)
                print(
                    f"[eval ] step {step} {split}: pos L/R = "
                    f"{mean('pos_cm_left'):.2f}/{mean('pos_cm_right'):.2f} cm, rot L/R = "
                    f"{mean('rot_deg_left'):.1f}/{mean('rot_deg_right'):.1f} deg "
                    f"({len(subset)} trajs)"
                )
        tb.flush()
        net.train()

    # First Ctrl+C finishes the current step, saves final.pth, and runs the
    # closing eval; a second Ctrl+C aborts immediately (nothing extra saved).
    stop = {"requested": False}

    def on_sigint(signum, frame):
        if stop["requested"]:
            raise KeyboardInterrupt
        stop["requested"] = True
        print("[train] SIGINT: stopping after this step (Ctrl+C again to abort)")

    signal.signal(signal.SIGINT, on_sigint)

    net.train()
    started = time.monotonic()
    for step in range(args.steps):
        # Round-robin over robot banks: every batch is single-robot (one token
        # set broadcast to the batch), every robot gets equal exposure.
        bank = banks[step % len(banks)]
        chosen = bank.train_ids[
            torch.randint(0, len(bank.train_ids), (args.batch_size,), device=device)
        ]
        # Edge-padded window sampling: virtual starts overhang both sequence
        # ends (indices clamp to the valid range), so head/tail frames appear
        # at every in-window position. Without this, frame 0 is seen only at
        # window position 0 (~64x less often) and the predicted head drifts
        # ahead of the trajectory by ~25 frames.
        starts = torch.randint(-(WIN - 1), T, (args.batch_size,), device=device)
        index = torch.clamp(
            starts[:, None] + torch.arange(WIN, device=device)[None], 0, T - 1
        )
        gather = lambda tensor: tensor[chosen[:, None], index]
        cond = gather(bank.cond_n)
        gt_c = gather(bank.contact_n)
        gt_w = gather(bank.target_n)
        if randomize_base:
            # Random world yaw + translation on the base-placement channels
            # (rotation about the window's first-frame position keeps values in
            # range). The targets are placement-invariant, so this is an exact
            # augmentation; it removes the placement fingerprint the model
            # otherwise uses to identify trajectories.
            chosen_np = chosen.cpu().numpy()
            index_np = index.cpu().numpy()
            window_state = bank.state_raw[chosen_np[:, None], index_np]  # (B,W,7)
            batch = len(chosen_np)
            yaw = augment_rng.uniform(-np.pi, np.pi, batch)
            shift = augment_rng.uniform((-0.4, -0.4, -0.1), (0.4, 0.4, 0.1), (batch, 3))
            spin = ScipyRotation.from_euler("z", yaw).as_matrix()
            base_mats = ScipyRotation.from_rotvec(
                window_state[:, :, 1:4].reshape(-1, 3)
            ).as_matrix().reshape(batch, WIN, 3, 3)
            rotvec = ScipyRotation.from_matrix(
                np.einsum("bij,bfjk->bfik", spin, base_mats).reshape(-1, 3, 3)
            ).as_rotvec().reshape(batch, WIN, 3)
            translation = window_state[:, :, 4:7]
            anchor = translation[:, :1]
            translation = (
                np.einsum("bij,bfj->bfi", spin, translation - anchor)
                + anchor + shift[:, None]
            )
            augmented = np.concatenate(
                [window_state[:, :, :1], rotvec, translation], axis=2
            )
            cond[..., 3072:COND_W] = torch.tensor(
                (augmented - bank.state_mean_np) / bank.state_std_np,
                dtype=torch.float32, device=device,
            )
        if cond_wrist:
            context = bank.wrist_n[chosen, index[:, 0]]
            context = context + torch.randn_like(context) * bank.ctx_noise
            cond = torch.cat([cond, context.unsqueeze(1).expand(-1, WIN, -1)], dim=-1)
        if args.model == "act":
            pred_c, pred_w = net.predict(net.encode(cond, bank.tokens))
        else:
            t = torch.randint(0, DIFFUSION_STEPS, (args.batch_size,), device=device)
            x_c = diffusion.add_noise(gt_c, torch.randn_like(gt_c), t)
            x_w = diffusion.add_noise(gt_w, torch.randn_like(gt_w), t)
            pred_c, pred_w = net.denoise(x_c, x_w, t, net.encode(cond))
        loss_c = torch.mean((pred_c - gt_c) ** 2)
        loss_w = torch.mean(wrist_weight * (pred_w - gt_w) ** 2)
        loss_temporal = torch.mean(
            wrist_weight * (pred_w.diff(dim=1) - gt_w.diff(dim=1)) ** 2
        ) + torch.mean((pred_c.diff(dim=1) - gt_c.diff(dim=1)) ** 2)
        loss = loss_c + loss_w + 0.2 * loss_temporal
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            for p_ema, p in zip(ema.parameters(), net.parameters()):
                p_ema.lerp_(p, 1.0 - args.ema_decay)
            for b_ema, b in zip(ema.buffers(), net.buffers()):
                b_ema.copy_(b)
        if step % 100 == 0 or step == args.steps - 1:
            log_writer.writerow(
                [step, f"{loss.item():.5f}", f"{loss_c.item():.5f}",
                 f"{loss_w.item():.5f}", f"{loss_temporal.item():.5f}",
                 f"{scheduler.get_last_lr()[0]:.2e}"]
            )
            log_stream.flush()
            tb.add_scalar("train/loss", loss.item(), step)
            tb.add_scalar("train/loss_contact", loss_c.item(), step)
            tb.add_scalar("train/loss_wrist", loss_w.item(), step)
            tb.add_scalar("train/loss_temporal", loss_temporal.item(), step)
            tb.add_scalar("train/lr", scheduler.get_last_lr()[0], step)
        if step % 500 == 0:
            print(
                f"  step {step:6d}/{args.steps} loss {loss.item():.4f} "
                f"(c {loss_c.item():.4f} w {loss_w.item():.4f}) "
                f"{time.monotonic() - started:.0f}s"
            )
        if args.eval_every and step and step % args.eval_every == 0:
            save_checkpoint(f"step{step:06d}", step)
            run_eval(step)
        if stop["requested"]:
            break

    completed = step + 1 if args.steps else 0
    save_checkpoint("final", completed)
    run_eval(completed)
    log_stream.close()
    curve_stream.close()
    tb.close()
    print(
        f"[done ] {completed} steps in {(time.monotonic() - started) / 60:.1f} min. "
        f"Results in {run_dir}"
    )


if __name__ == "__main__":
    main()
