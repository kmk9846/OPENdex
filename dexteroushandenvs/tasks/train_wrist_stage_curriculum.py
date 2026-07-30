"""Stage-curriculum wrist + contact prediction training (self-contained).

Simulates the policy-bootstrap loop on microwave 04_01: stage k trains on a
spliced sequence whose frames [0, k) come from the successful robot rollout and
frames [k, 500) come from axis/offset-calibrated MANO (human) data. The ten
stages (k = 50, 100, ..., 500) are fine-tuned sequentially from one another so
each checkpoint continues the previous one, producing mix050.pth ... mix500.pth.

Deliberately independent of ICRA_2026/wrist_contact_model: the MANO GT npz is
read as plain data, and the model/diffusion/training code lives entirely here.

Run (objdex env, single GPU):
    python tasks/train_wrist_stage_curriculum.py --run mw_curriculum_04_01
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn

REPO = Path(__file__).resolve().parents[1]
ROBOT_NPZ = REPO / "results/rollout_data/model_ready/data_cache/microwave/objdex/04_01_000_wristcontact_gt.npz"
META_JSON = REPO / "results/rollout_data/meta_common.json"
# Data-only dependency (no code import from wrist_contact_model).
MANO_NPZ = Path(
    "/home/david/ICRA_2026/wrist_contact_model/data_cache/microwave/s04/microwave_use_01_wristcontact_gt.npz"
)
OUT_ROOT = REPO / "results/wrist_curriculum"

T = 500
WIN = 64
N_PTS = 1024
CONTACT_W = 2048
WRIST_W = 18
MANO_FRAME_OFFSET = 30  # env slices ARCTIC with begin_frame=30 (data_utils.py:305)
SEAM_WINDOW = 16
SEAM_ANCHOR = 5
STAGES = list(range(50, 501, 50))
DIFFUSION_STEPS = 50

# MANO-wrist -> robot-wrist axis convention (user-specified):
#   right: thumb mano +x / robot +z, palm mano -y / robot -x
#   left : thumb mano +x / robot -z, palm mano +y / robot -x
# R_robot = R_mano @ C where C maps robot-local axes into mano-local axes.
C_RIGHT = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
C_LEFT = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
HAND_SLICES = {"left": slice(0, 9), "right": slice(9, 18)}  # contract: left first
AXIS_MAPS = {"left": C_LEFT, "right": C_RIGHT}


# ---------------------------------------------------------------------------
# rotation helpers (numpy, build/eval time only)
# ---------------------------------------------------------------------------

def rot6d_to_mats(r6: np.ndarray) -> np.ndarray:
    """(..., 6) -> (..., 3, 3) via Gram-Schmidt on the two stored columns."""
    a1, a2 = r6[..., :3], r6[..., 3:6]
    b1 = a1 / np.clip(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-8, None)
    a2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 / np.clip(np.linalg.norm(a2, axis=-1, keepdims=True), 1e-8, None)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def mats_to_rot6d(mats: np.ndarray) -> np.ndarray:
    return np.concatenate([mats[..., :, 0], mats[..., :, 1]], axis=-1)


def project_so3(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(matrix)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot


def geodesic_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    trace = np.einsum("...ij,...ij->...", a, b)
    return np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))


def split_hand(wrist: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
    block = wrist[:, HAND_SLICES[side]]
    return block[:, :3].astype(np.float64), rot6d_to_mats(block[:, 3:9].astype(np.float64))


def merge_hand(pos: np.ndarray, mats: np.ndarray) -> np.ndarray:
    return np.concatenate([pos, mats_to_rot6d(mats)], axis=-1)


# ---------------------------------------------------------------------------
# dataset build
# ---------------------------------------------------------------------------

def calibrate_mano(
    robot_wrist: np.ndarray,
    mano_wrist: np.ndarray,
    use_rot_residual: bool,
    use_pos_offset: bool,
    axis_maps: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Convert MANO wrist into the robot wrist convention.

    Applies the fixed axis map C, then (optionally) a constant residual
    rotation B and a constant wrist-local translation d, both least-squares
    fitted on the full 500-frame overlap.  Pass identity ``axis_maps`` for GT
    that is already in the robot wrist convention (e.g. a retarget export).
    """
    if axis_maps is None:
        axis_maps = AXIS_MAPS
    out = np.zeros_like(mano_wrist)
    report = {}
    for side in ("left", "right"):
        p_r, r_r = split_hand(robot_wrist, side)
        p_m, r_m = split_hand(mano_wrist, side)
        r_conv = r_m @ axis_maps[side]
        residual_b = np.eye(3)
        if use_rot_residual:
            residual_b = project_so3(np.einsum("tij,tik->jk", r_conv, r_r))
        r_final = r_conv @ residual_b
        offset_d = np.zeros(3)
        if use_pos_offset:
            offset_d = np.einsum("tji,tj->i", r_final, p_r - p_m) / len(p_r)
        p_final = p_m + np.einsum("tij,j->ti", r_final, offset_d)
        out[:, HAND_SLICES[side]] = merge_hand(p_final, r_final).astype(np.float32)
        report[side] = {
            "geodesic_deg_raw": float(np.mean(geodesic_deg(r_m, r_r))),
            "geodesic_deg_after_axis_map": float(np.mean(geodesic_deg(r_conv, r_r))),
            "geodesic_deg_after_residual": float(np.mean(geodesic_deg(r_final, r_r))),
            "residual_rotation_deg": float(geodesic_deg(residual_b, np.eye(3))),
            "local_offset_d_m": offset_d.round(4).tolist(),
            "pos_err_m_before": float(np.mean(np.linalg.norm(p_r - p_m, axis=-1))),
            "pos_err_m_after": float(np.mean(np.linalg.norm(p_r - p_final, axis=-1))),
        }
    return out, report


def alignment_scan(
    robot_wrist: np.ndarray,
    mano_full: np.ndarray,
    max_offset: int,
    axis_maps: dict | None = None,
) -> dict:
    """Scan MANO frame offsets; the calibrated residual should dip at the true one."""
    errors = []
    for offset in range(0, max_offset + 1):
        if offset + T > mano_full.shape[0]:
            break  # GT exported directly on the rollout timeline has exactly T frames
        window = mano_full[offset : offset + T]
        calibrated, _ = calibrate_mano(robot_wrist, window, True, True, axis_maps)
        total = 0.0
        for side in ("left", "right"):
            p_r, _ = split_hand(robot_wrist, side)
            p_c, _ = split_hand(calibrated, side)
            total += float(np.mean(np.linalg.norm(p_r - p_c, axis=-1)))
        errors.append(total / 2.0)
    best = int(np.argmin(errors))
    return {
        "best_offset": best,
        "best_error_m": float(errors[best]),
        "used_offset": MANO_FRAME_OFFSET,
        "used_error_m": float(errors[MANO_FRAME_OFFSET]) if MANO_FRAME_OFFSET < len(errors) else None,
    }


def build_stage(
    k: int,
    robot_wrist: np.ndarray,
    mano_wrist: np.ndarray,
    robot_contact: np.ndarray,
    mano_contact: np.ndarray,
    robot_pts: np.ndarray,
    mano_pts: np.ndarray,
) -> tuple[dict, dict]:
    """Splice robot [0,k) + calibrated MANO [k,T) with a decaying seam offset."""
    wrist = np.concatenate([robot_wrist[:k], mano_wrist[k:]], axis=0).copy()
    contact = np.concatenate([robot_contact[:k], mano_contact[k:]], axis=0)
    contact_pts = np.concatenate([robot_pts[:k], mano_pts[k:]], axis=0)
    source_mask = np.zeros(T, dtype=np.int8)
    source_mask[:k] = 1
    seam_report = {}
    if k < T:
        anchor = slice(max(0, k - SEAM_ANCHOR), k)
        for side in ("left", "right"):
            p_r, r_r = split_hand(robot_wrist[anchor], side)
            p_m, r_m = split_hand(mano_wrist[anchor], side)
            delta_p = np.mean(p_r - p_m, axis=0)
            delta_r = project_so3(np.einsum("tij,tkj->ik", r_r, r_m))
            rotvec = Rotation.from_matrix(delta_r).as_rotvec()
            p_seg, r_seg = split_hand(wrist, side)
            for j in range(SEAM_WINDOW):
                t = k + j
                if t >= T:
                    break
                weight = 0.5 * (1.0 + math.cos(math.pi * (j + 1) / (SEAM_WINDOW + 1)))
                r_seg[t] = Rotation.from_rotvec(weight * rotvec).as_matrix() @ r_seg[t]
                p_seg[t] = p_seg[t] + weight * delta_p
                source_mask[t] = 2
            wrist[:, HAND_SLICES[side]] = merge_hand(p_seg, r_seg).astype(np.float32)
            seam_report[side] = {
                "seam_pos_gap_cm": float(np.linalg.norm(delta_p) * 100.0),
                "seam_rot_gap_deg": float(np.degrees(np.linalg.norm(rotvec))),
            }
    arrays = {
        "wrist": wrist.astype(np.float32),
        "contact": contact.astype(np.float32),
        "contact_pts": contact_pts.astype(np.float32),
        "source_mask": source_mask,
        "k": np.int64(k),
    }
    return arrays, seam_report


def build_all(args: argparse.Namespace) -> Path:
    data_dir = OUT_ROOT / "data"
    marker = data_dir / "build_report.json"
    if marker.is_file() and not args.rebuild:
        print(f"[build] reusing existing dataset at {data_dir}")
        return data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    robot = np.load(ROBOT_NPZ)
    mano_raw = np.load(args.mano_npz)
    for name, shape in (("wrist_cano", (T, WRIST_W)), ("contact", (T, CONTACT_W))):
        if robot[name].shape != shape:
            raise ValueError(f"robot {name} has shape {robot[name].shape}, expected {shape}")
    if not bool(robot["valid"].all()):
        raise ValueError("robot rollout must be valid on all 500 frames")
    offset = args.mano_offset
    if mano_raw["wrist_cano"].shape[0] < offset + T:
        raise ValueError("MANO sequence too short for the requested offset")
    if not bool(mano_raw["valid"][offset : offset + T].all()):
        raise ValueError("MANO slice contains invalid frames")
    mano_wrist_raw = mano_raw["wrist_cano"][offset : offset + T].astype(np.float32)
    mano_contact = mano_raw["contact"][offset : offset + T].astype(np.float32)
    mano_pts = mano_raw["contact_pts"][offset : offset + T].astype(np.float32)

    robot_wrist = robot["wrist_cano"].astype(np.float32)
    axis_maps = (
        {"left": np.eye(3), "right": np.eye(3)}
        if args.axis_map == "identity"
        else AXIS_MAPS
    )
    scan = alignment_scan(
        robot_wrist, mano_raw["wrist_cano"].astype(np.float32), args.scan_max_offset,
        axis_maps,
    )
    mano_wrist, calib_report = calibrate_mano(
        robot_wrist, mano_wrist_raw, not args.no_rot_residual, not args.no_pos_calib,
        axis_maps,
    )

    seam_reports = {}
    for k in STAGES:
        arrays, seam = build_stage(
            k, robot_wrist, mano_wrist, robot["contact"], mano_contact,
            robot["contact_pts"], mano_pts,
        )
        np.savez_compressed(data_dir / f"stage_mix{k:03d}.npz", **arrays)
        if seam:
            seam_reports[str(k)] = seam

    # Conditioning is shared across stages: the robot rollout's object trajectory.
    obj_feat = robot["obj_cano_bps"].reshape(T, -1).astype(np.float32)
    obj_state = robot["obj_world_state"].astype(np.float32)  # [arti, rotvec3, trans3]
    np.savez_compressed(data_dir / "condition.npz", obj_feat=obj_feat, obj_state=obj_state)

    def stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = x.mean(axis=0).astype(np.float32)
        std = np.clip(x.std(axis=0), 1e-4, None).astype(np.float32)
        return mean, std

    contact_all = np.concatenate([robot["contact"], mano_contact], axis=0)
    wrist_all = np.concatenate([robot_wrist, mano_wrist], axis=0)
    contact_mean, contact_std = stats(contact_all)
    wrist_mean, wrist_std = stats(wrist_all)
    for side in ("left", "right"):  # z-score translation only, keep rot6d raw
        rot = slice(HAND_SLICES[side].start + 3, HAND_SLICES[side].stop)
        wrist_mean[rot] = 0.0
        wrist_std[rot] = 1.0
    feat_mean, feat_std = stats(obj_feat)
    state_mean, state_std = stats(obj_state)
    np.savez(
        data_dir / "norm_stats.npz",
        contact_mean=contact_mean, contact_std=contact_std,
        wrist_mean=wrist_mean, wrist_std=wrist_std,
        obj_feat_mean=feat_mean, obj_feat_std=feat_std,
        obj_state_mean=state_mean, obj_state_std=state_std,
    )

    # Assets needed only by the visualizer.
    meta = json.loads(META_JSON.read_text())
    quat = Rotation.from_rotvec(obj_state[:, 1:4].astype(np.float64)).as_quat()
    np.savez_compressed(
        data_dir / "viz_assets.npz",
        obj_pose7=np.concatenate([obj_state[:, 4:7], quat.astype(np.float32)], axis=1),
        door=obj_state[:, 0],
        gt_wrist=robot_wrist,
        mano_wrist=mano_wrist,
        contact_pts=robot["contact_pts"].astype(np.float32),
        finger_qpos=robot["finger_qpos"].astype(np.float32),
        finger_dof_names=robot["finger_dof_names"],
        base_to_wrist_right=np.asarray(meta["wrist"]["right_base_to_wrist"], dtype=np.float64),
        base_to_wrist_left=np.asarray(meta["wrist"]["left_base_to_wrist"], dtype=np.float64),
        object_urdf=np.str_(meta["paths"]["object_urdf"]),
        control_dt=np.float64(meta["timing"]["control_dt"]),
    )

    report = {
        "mano_npz": str(args.mano_npz),
        "mano_frame_offset": offset,
        "alignment_scan": scan,
        "calibration": calib_report,
        "seam": seam_reports,
        "flags": {
            "pos_calib": not args.no_pos_calib,
            "rot_residual": not args.no_rot_residual,
            "axis_map": args.axis_map,
        },
        "stages": STAGES,
    }
    marker.write_text(json.dumps(report, indent=2))
    print("[build] calibration summary:")
    for side, entry in calib_report.items():
        print(
            f"  {side:>5}: rot {entry['geodesic_deg_raw']:.1f}deg -> axis-map "
            f"{entry['geodesic_deg_after_axis_map']:.1f} -> +residual "
            f"{entry['geodesic_deg_after_residual']:.1f} | pos "
            f"{entry['pos_err_m_before'] * 100:.1f}cm -> {entry['pos_err_m_after'] * 100:.1f}cm "
            f"(d={entry['local_offset_d_m']})"
        )
    print(f"[build] frame-offset scan: best={scan['best_offset']} (used {offset})")
    if (
        scan["used_error_m"] is not None
        and scan["used_error_m"] - scan["best_error_m"] > 0.005
    ):
        print("[build] WARNING: scan minimum beats the assumed offset by >5mm — check alignment")
    print(f"[build] wrote 10 stage datasets to {data_dir}")
    return data_dir


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def sinusoidal_table(length: int, dim: int) -> torch.Tensor:
    position = torch.arange(length, dtype=torch.float32)[:, None]
    frequency = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )
    table = torch.zeros(length, dim)
    table[:, 0::2] = torch.sin(position * frequency)
    table[:, 1::2] = torch.cos(position * frequency)
    return table


class WristContactNet(nn.Module):
    def __init__(self, d: int = 512, nhead: int = 4, ff: int = 1024):
        super().__init__()
        self.cond_in = nn.Sequential(nn.Linear(3072 + 7, d), nn.GELU(), nn.Linear(d, d))
        encoder_layer = nn.TransformerEncoderLayer(
            d, nhead, ff, dropout=0.1, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, 4)
        self.contact_in = nn.Linear(CONTACT_W, d)
        self.wrist_in = nn.Linear(WRIST_W, d)
        self.modality = nn.Parameter(torch.randn(2, d) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        decoder_layer = nn.TransformerDecoderLayer(
            d, nhead, ff, dropout=0.1, activation="gelu", batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, 6)
        self.contact_out = nn.Linear(d, CONTACT_W)
        self.wrist_out = nn.Linear(d, WRIST_W)
        self.register_buffer("pe", sinusoidal_table(WIN, d), persistent=False)
        self.d = d

    def encode(self, cond: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.cond_in(cond) + self.pe[None])

    def denoise(
        self, contact_t: torch.Tensor, wrist_t: torch.Tensor, t: torch.Tensor, memory: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb = sinusoidal_table(DIFFUSION_STEPS, self.d).to(contact_t.device)[t]
        emb = self.time_mlp(emb)[:, None, :]
        tokens = torch.cat(
            [
                self.contact_in(contact_t) + self.pe[None] + self.modality[0] + emb,
                self.wrist_in(wrist_t) + self.pe[None] + self.modality[1] + emb,
            ],
            dim=1,
        )
        hidden = self.decoder(tokens, memory)
        return self.contact_out(hidden[:, :WIN]), self.wrist_out(hidden[:, WIN:])


class Diffusion:
    """Cosine-schedule DDPM with x0-prediction; deterministic DDIM sampling."""

    def __init__(self, device: torch.device, steps: int = DIFFUSION_STEPS):
        self.steps = steps
        grid = np.arange(steps + 1, dtype=np.float64) / steps
        f = np.cos((grid + 0.008) / 1.008 * math.pi / 2.0) ** 2
        betas = np.clip(1.0 - f[1:] / f[:-1], 0.0, 0.999)
        self.alphas_cumprod = torch.tensor(
            np.cumprod(1.0 - betas), dtype=torch.float32, device=device
        )

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        abar = self.alphas_cumprod[t][:, None, None]
        return abar.sqrt() * x0 + (1.0 - abar).sqrt() * noise

    @torch.no_grad()
    def ddim_sample(
        self, net: WristContactNet, memory: torch.Tensor, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = memory.shape[0]
        device = memory.device
        contact = torch.randn(batch, WIN, CONTACT_W, device=device, generator=generator)
        wrist = torch.randn(batch, WIN, WRIST_W, device=device, generator=generator)
        for step in range(self.steps - 1, -1, -1):
            t = torch.full((batch,), step, dtype=torch.long, device=device)
            x0_c, x0_w = net.denoise(contact, wrist, t, memory)
            abar = self.alphas_cumprod[step]
            if step == 0:
                contact, wrist = x0_c, x0_w
                break
            abar_prev = self.alphas_cumprod[step - 1]
            eps_c = (contact - abar.sqrt() * x0_c) / (1.0 - abar).sqrt()
            eps_w = (wrist - abar.sqrt() * x0_w) / (1.0 - abar).sqrt()
            contact = abar_prev.sqrt() * x0_c + (1.0 - abar_prev).sqrt() * eps_c
            wrist = abar_prev.sqrt() * x0_w + (1.0 - abar_prev).sqrt() * eps_w
        return contact, wrist


# ---------------------------------------------------------------------------
# training / evaluation
# ---------------------------------------------------------------------------

class NormStats:
    def __init__(self, path: Path, device: torch.device):
        raw = np.load(path)
        self.tensors = {
            name: torch.tensor(raw[name], device=device) for name in raw.files
        }

    def normalize(self, name: str, value: torch.Tensor) -> torch.Tensor:
        return (value - self.tensors[f"{name}_mean"]) / self.tensors[f"{name}_std"]

    def denormalize(self, name: str, value: torch.Tensor) -> torch.Tensor:
        return value * self.tensors[f"{name}_std"] + self.tensors[f"{name}_mean"]


def train_stage(
    net: WristContactNet,
    ema: WristContactNet,
    diffusion: Diffusion,
    cond_n: torch.Tensor,
    contact_n: torch.Tensor,
    wrist_n: torch.Tensor,
    args: argparse.Namespace,
    stage_k: int,
    log_writer: csv.writer,
    log_stream,
) -> None:
    device = cond_n.device
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-3)

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, args.steps_per_stage - args.warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    net.train()
    started = time.monotonic()
    for step in range(args.steps_per_stage):
        starts = torch.randint(0, T - WIN + 1, (args.batch_size,), device=device)
        index = starts[:, None] + torch.arange(WIN, device=device)[None]
        cond = cond_n[index]
        gt_c = contact_n[index]
        gt_w = wrist_n[index]
        t = torch.randint(0, DIFFUSION_STEPS, (args.batch_size,), device=device)
        x_c = diffusion.add_noise(gt_c, torch.randn_like(gt_c), t)
        x_w = diffusion.add_noise(gt_w, torch.randn_like(gt_w), t)
        pred_c, pred_w = net.denoise(x_c, x_w, t, net.encode(cond))
        loss_c = torch.mean((pred_c - gt_c) ** 2)
        loss_w = torch.mean((pred_w - gt_w) ** 2)
        loss_temporal = torch.mean(
            (pred_w.diff(dim=1) - gt_w.diff(dim=1)) ** 2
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
        if step % 100 == 0 or step == args.steps_per_stage - 1:
            log_writer.writerow(
                [stage_k, step, f"{loss.item():.5f}", f"{loss_c.item():.5f}",
                 f"{loss_w.item():.5f}", f"{loss_temporal.item():.5f}",
                 f"{scheduler.get_last_lr()[0]:.2e}"]
            )
            log_stream.flush()
        if step % 300 == 0:
            print(
                f"  [stage {stage_k:3d}] step {step:5d}/{args.steps_per_stage} "
                f"loss {loss.item():.4f} (c {loss_c.item():.4f} w {loss_w.item():.4f}) "
                f"{time.monotonic() - started:.0f}s"
            )


@torch.no_grad()
def evaluate_stage(
    ema: WristContactNet,
    diffusion: Diffusion,
    cond_n: torch.Tensor,
    stats: NormStats,
    robot_wrist: np.ndarray,
    robot_contact: np.ndarray,
    stage_k: int,
    run_dir: Path,
    data_dir: Path,
    args: argparse.Namespace,
) -> dict:
    device = cond_n.device
    ema.eval()
    starts = list(range(0, T - WIN + 1, WIN))
    if starts[-1] != T - WIN:
        starts.append(T - WIN)
    generator = torch.Generator(device=device)
    generator.manual_seed(1234 + stage_k)
    pred_contact = np.zeros((T, CONTACT_W), dtype=np.float32)
    pred_wrist = np.zeros((T, WRIST_W), dtype=np.float32)
    for start in starts:
        memory = ema.encode(cond_n[None, start : start + WIN])
        contact_n_hat, wrist_n_hat = diffusion.ddim_sample(ema, memory, generator)
        pred_contact[start : start + WIN] = (
            stats.denormalize("contact", contact_n_hat[0]).cpu().numpy()
        )
        pred_wrist[start : start + WIN] = (
            stats.denormalize("wrist", wrist_n_hat[0]).cpu().numpy()
        )

    metrics = {"stage_k": stage_k}
    for region, frames in (("seen", np.arange(0, stage_k)), ("unseen", np.arange(stage_k, T))):
        if len(frames) == 0:
            for side in ("left", "right"):
                metrics[f"pos_cm_{region}_{side}"] = ""
                metrics[f"rot_deg_{region}_{side}"] = ""
            metrics[f"contact_mae_mm_{region}"] = ""
            continue
        for side in ("left", "right"):
            p_gt, r_gt = split_hand(robot_wrist[frames], side)
            p_hat, r_hat = split_hand(pred_wrist[frames], side)
            metrics[f"pos_cm_{region}_{side}"] = round(
                float(np.mean(np.linalg.norm(p_gt - p_hat, axis=-1)) * 100.0), 3
            )
            metrics[f"rot_deg_{region}_{side}"] = round(
                float(np.mean(geodesic_deg(r_gt, r_hat))), 2
            )
        mask = robot_contact[frames] < 0.02
        if mask.any():
            error = np.abs(pred_contact[frames] - robot_contact[frames])[mask]
            metrics[f"contact_mae_mm_{region}"] = round(float(error.mean() * 1000.0), 3)
        else:
            metrics[f"contact_mae_mm_{region}"] = ""

    stage_data = np.load(data_dir / f"stage_mix{stage_k:03d}.npz")
    np.savez_compressed(
        run_dir / f"pred_mix{stage_k:03d}.npz",
        pred_wrist=pred_wrist,
        pred_contact=pred_contact,
        train_wrist=stage_data["wrist"],
        source_mask=stage_data["source_mask"],
        stage_k=np.int64(stage_k),
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="mw_curriculum_04_01")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps-per-stage", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stages", default=",".join(str(k) for k in STAGES))
    parser.add_argument("--mano-npz", type=Path, default=MANO_NPZ)
    parser.add_argument("--mano-offset", type=int, default=MANO_FRAME_OFFSET)
    parser.add_argument("--scan-max-offset", type=int, default=80)
    parser.add_argument("--no-pos-calib", action="store_true")
    parser.add_argument("--no-rot-residual", action="store_true")
    parser.add_argument(
        "--axis-map", choices=("mano", "identity"), default="mano",
        help="'identity' for GT already in the robot wrist convention (retarget export)",
    )
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--init-ckpt", type=Path, default=None)
    args = parser.parse_args()

    stages = [int(v) for v in args.stages.split(",") if v.strip()]
    if any(k not in STAGES for k in stages):
        raise SystemExit(f"--stages entries must be among {STAGES}")

    data_dir = build_all(args)
    if args.build_only:
        return

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    stats = NormStats(data_dir / "norm_stats.npz", device)
    condition = np.load(data_dir / "condition.npz")
    cond_raw = torch.tensor(
        np.concatenate([condition["obj_feat"], condition["obj_state"]], axis=1),
        device=device,
    )
    cond_n = torch.cat(
        [
            stats.normalize("obj_feat", cond_raw[:, :3072]),
            stats.normalize("obj_state", cond_raw[:, 3072:]),
        ],
        dim=1,
    )
    robot = np.load(ROBOT_NPZ)
    robot_wrist = robot["wrist_cano"].astype(np.float32)
    robot_contact = robot["contact"].astype(np.float32)

    net = WristContactNet().to(device)
    ema = copy.deepcopy(net)
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    diffusion = Diffusion(device)

    run_dir = OUT_ROOT / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)

    # Chain: resume from the checkpoint preceding the first requested stage.
    first_index = STAGES.index(stages[0])
    if args.init_ckpt is not None:
        payload = torch.load(args.init_ckpt, map_location=device)
        net.load_state_dict(payload["model"])
        ema.load_state_dict(payload["ema"])
        print(f"[train] initialized from {args.init_ckpt}")
    elif first_index > 0:
        previous = run_dir / f"mix{STAGES[first_index - 1]:03d}.pth"
        if previous.is_file():
            payload = torch.load(previous, map_location=device)
            net.load_state_dict(payload["model"])
            ema.load_state_dict(payload["ema"])
            print(f"[train] chained from {previous.name}")
        else:
            print(f"[train] WARNING: {previous.name} missing, starting from scratch")

    parameter_count = sum(p.numel() for p in net.parameters()) / 1e6
    print(f"[train] model {parameter_count:.1f}M params, device {device}, stages {stages}")

    log_path = run_dir / "log.csv"
    new_log = not log_path.exists()
    log_stream = open(log_path, "a", newline="")
    log_writer = csv.writer(log_stream)
    if new_log:
        log_writer.writerow(["stage_k", "step", "loss", "loss_contact", "loss_wrist", "loss_temporal", "lr"])

    curve_path = run_dir / "curve.csv"
    curve_fields = ["stage_k"]
    for region in ("seen", "unseen"):
        for side in ("left", "right"):
            curve_fields += [f"pos_cm_{region}_{side}", f"rot_deg_{region}_{side}"]
        curve_fields.append(f"contact_mae_mm_{region}")
    new_curve = not curve_path.exists()
    curve_stream = open(curve_path, "a", newline="")
    curve_writer = csv.DictWriter(curve_stream, fieldnames=curve_fields)
    if new_curve:
        curve_writer.writeheader()

    stage_data_cache = {
        k: np.load(data_dir / f"stage_mix{k:03d}.npz") for k in stages
    }
    overall_start = time.monotonic()
    for k in stages:
        torch.manual_seed(args.seed * 1000 + k)
        stage = stage_data_cache[k]
        contact_n = stats.normalize(
            "contact", torch.tensor(stage["contact"], device=device)
        )
        wrist_n = stats.normalize("wrist", torch.tensor(stage["wrist"], device=device))
        print(f"[train] stage k={k} (robot {k} / mano {T - k} frames)")
        train_stage(
            net, ema, diffusion, cond_n, contact_n, wrist_n, args, k, log_writer, log_stream
        )
        checkpoint = run_dir / f"mix{k:03d}.pth"
        torch.save(
            {
                "model": net.state_dict(),
                "ema": ema.state_dict(),
                "stage_k": k,
                "args": {key: str(value) for key, value in vars(args).items()},
                "arch": {"d": 512, "nhead": 4, "ff": 1024, "win": WIN},
            },
            checkpoint,
        )
        metrics = evaluate_stage(
            ema, diffusion, cond_n, stats, robot_wrist, robot_contact,
            k, run_dir, data_dir, args,
        )
        curve_writer.writerow(metrics)
        curve_stream.flush()
        unseen = metrics.get("pos_cm_unseen_left", "")
        print(
            f"[eval ] stage {k}: seen pos L/R = {metrics['pos_cm_seen_left']}/"
            f"{metrics['pos_cm_seen_right']} cm, unseen pos L/R = "
            f"{unseen}/{metrics.get('pos_cm_unseen_right', '')} cm -> {checkpoint.name}"
        )
    log_stream.close()
    curve_stream.close()
    print(
        f"[done ] {len(stages)} stages in {(time.monotonic() - overall_start) / 60:.1f} min. "
        f"Checkpoints/predictions/curve in {run_dir}"
    )


if __name__ == "__main__":
    main()
