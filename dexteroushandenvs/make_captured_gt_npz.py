"""Build the wrist-prior conditioning GT pair for a captured raw_seqs trajectory.

For a sequence that exists only as raw_seqs files (our capture rig's object track
plus the synthesised MANO from make_captured_mano.py -- e.g. own_microwave 99_02)
there are no regrind retargets, so export_retarget_wristcontact_gt.py cannot run.
This builds the same ``<obj>_<traj>_retarget_wristcontact_gt.npz`` +
``_human_kp.npz`` pair straight from the raw files -- everything the prior reads
at inference (predict_wrist_traj.py: ``obj_cano_bps``, ``obj_state``,
``human_kp_cano``), on the exact GT timeline (frame t <-> raw frame 30 + t/2,
verified to reproduce 99_01's exported ``obj_state`` to 6e-8):

  * ``obj_state``     (500, 7) [hinge angle, base rotvec3, base trans3 METRES],
                      linearly interpolated from the raw object track
  * ``contact_pts``   (500, 1024, 3) sampled from the object URDF (canonical seed
                      271828), articulated with the hinge angle, identity base
  * ``obj_cano_bps``  ``(contact_pts - centroid) * scale`` from
                      object_cano_stats.json[--object]
  * ``human_kp_cano`` (500, 126) MANO joints (smplx FK of the raw parameters,
                      21 joints x 3, left first), canonicalised with the
                      per-frame object base pose
  * ``wrist_cano``,   ZEROS. There is no retargeted robot hand for this capture;
    ``contact``       prediction never reads them (it seeds from the human wrist)
                      and any metric computed against them is meaningless.

Run (objdex env, from dexteroushandenvs/):
    python make_captured_gt_npz.py --object own_microwave --traj 99_02
then:
    python tasks/predict_wrist_traj.py --run prior_joint_ft_own --robot allegro \
        --object own_microwave --traj 99_02
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from rollout_data_utils import (
    CONTACT_WIDTH,
    N_OBJECT_POINTS,
    T,
    hinge_child_pose,
    load_collision_meshes,
    object_points_world,
    parse_revolute_joint,
    sample_collision_meshes,
)

REPO = Path(__file__).resolve().parents[1]
GT_ROOT = REPO / "dexteroushandenvs/results/retarget_gt"
OBJECT_URDF_DIR = REPO / "assets/arctic_assets/object_urdf"
CANO_STATS_JSON = REPO / "assets/arctic_assets/object_cano_stats.json"
DEFAULT_RAW = "/home/david/ICRA_2026/arctic/data/arctic_data/data/raw_seqs"
DEFAULT_MANO = "/home/david/ICRA_2026/arctic/data/body_models/mano"
OBJECT_SAMPLE_SEED = 271828  # must match export_retarget_wristcontact_gt.py
RAW_OFFSET = 30              # frame t <-> raw frame RAW_OFFSET + t/2
IDENTITY_POSE = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--object", type=str, required=True, help="e.g. own_microwave")
    p.add_argument("--traj", type=str, required=True, help="e.g. 99_02")
    p.add_argument("--functional", type=str, default="use", choices=["use", "grab"])
    p.add_argument("--urdf", type=str, default=None,
                   help="default: assets/arctic_assets/object_urdf/<object>.urdf")
    p.add_argument("--raw_root", type=str, default=DEFAULT_RAW)
    p.add_argument("--mano_dir", type=str, default=DEFAULT_MANO)
    p.add_argument("--out_dir", type=str, default=None,
                   help="default: results/retarget_gt/<object>/")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def mano_joints_world(mano_dir: str, side: str, params: dict) -> np.ndarray:
    """(T_raw, 21, 3) world-frame MANO joints -- same FK as visualize_human.py."""
    from smplx import MANO

    n = len(params["rot"])
    model = MANO(mano_dir, is_rhand=(side == "right"), use_pca=False,
                 flat_hand_mean=False)
    with torch.no_grad():
        posed = model(
            global_orient=torch.FloatTensor(params["rot"]),
            hand_pose=torch.FloatTensor(params["pose"]),
            betas=torch.FloatTensor(np.asarray(params["shape"])).repeat(n, 1),
            transl=torch.FloatTensor(params["trans"]),
        )
    return posed.joints.numpy().astype(np.float64)


def interp_time(values: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Linear interpolation of a (T_raw, ...) array at fractional frame indices."""
    lo = np.floor(index).astype(np.int64)
    hi = np.minimum(lo + 1, len(values) - 1)
    w = (index - lo).reshape((-1,) + (1,) * (values.ndim - 1))
    return (1.0 - w) * values[lo] + w * values[hi]


def main():
    args = parse_args()
    parts = args.traj.split("_")
    if len(parts) != 2:
        raise SystemExit(f"--traj {args.traj!r} must look like 99_02")
    stem = f"{args.object}_{args.functional}_{parts[1]}"
    raw_dir = Path(args.raw_root) / f"s{parts[0]}"
    object_path = raw_dir / f"{stem}.object.npy"
    mano_path = raw_dir / f"{stem}.mano.npy"
    urdf = Path(args.urdf) if args.urdf else OBJECT_URDF_DIR / f"{args.object}.urdf"
    for path in (object_path, mano_path, urdf):
        if not path.is_file():
            raise SystemExit(f"Not found: {path}")

    out_dir = Path(args.out_dir) if args.out_dir else GT_ROOT / args.object
    out_dir.mkdir(parents=True, exist_ok=True)
    out_gt = out_dir / f"{args.object}_{args.traj}_retarget_wristcontact_gt.npz"
    out_kp = out_dir / f"{args.object}_{args.traj}_human_kp.npz"
    existing = [str(p) for p in (out_gt, out_kp) if p.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite (pass --overwrite): {existing}")

    raw_obj = np.load(object_path, allow_pickle=True).astype(np.float64)
    raw_mano = np.load(mano_path, allow_pickle=True).item()
    raw_frames = min([len(raw_obj)] + [len(raw_mano[s]["rot"]) for s in raw_mano])
    index = RAW_OFFSET + 0.5 * np.arange(T)
    if index[-1] > raw_frames - 1:
        raise SystemExit(
            f"{stem} has {raw_frames} raw frames; the T={T} GT window needs "
            f"{int(np.ceil(index[-1])) + 1} (raw {RAW_OFFSET} + t/2)"
        )
    print(f"[gt] source     : {raw_dir}/{stem} ({raw_frames} raw frames; GT window "
          f"covers raw {index[0]:g}..{index[-1]:g})")

    # ---- obj_state on the GT timeline ----
    obj_state = np.empty((T, 7), dtype=np.float32)
    obj_state[:, 0] = interp_time(raw_obj[:raw_frames, 0], index)
    obj_state[:, 1:4] = interp_time(raw_obj[:raw_frames, 1:4], index)
    obj_state[:, 4:7] = interp_time(raw_obj[:raw_frames, 4:7], index) / 1000.0  # mm -> m
    print(f"[gt] hinge angle: {np.rad2deg(obj_state[:, 0].min()):.1f} .. "
          f"{np.rad2deg(obj_state[:, 0].max()):.1f} deg over the T={T} window")

    # ---- object points, canonical frame (identity base), articulated hinge ----
    samples = sample_collision_meshes(
        load_collision_meshes(urdf, lambda name: name in {"bottom", "top"}),
        N_OBJECT_POINTS,
        minimum=128,
        seed=OBJECT_SAMPLE_SEED,
    )
    hinge = parse_revolute_joint(urdf)
    contact_pts = np.empty((T, N_OBJECT_POINTS, 3), dtype=np.float32)
    for frame in range(T):
        door_pose = hinge_child_pose(IDENTITY_POSE, float(obj_state[frame, 0]), hinge)
        contact_pts[frame] = object_points_world(
            samples.points, samples.labels, IDENTITY_POSE, door_pose
        )

    mesh = json.loads(CANO_STATS_JSON.read_text())[args.object]
    centroid = np.asarray(mesh["centroid"], dtype=np.float32)
    scale = float(mesh["scale"])
    obj_cano_bps = ((contact_pts - centroid) * scale).astype(np.float32)
    print(f"[gt] object pts : {N_OBJECT_POINTS} from {urdf.name}, normalisation "
          f"centroid {centroid.tolist()}, scale {scale:.4f}")

    # ---- human keypoints: MANO FK -> GT timeline -> base-canonical ----
    base_rot = Rotation.from_rotvec(obj_state[:, 1:4].astype(np.float64)).as_matrix()
    base_trans = obj_state[:, 4:7].astype(np.float64)
    human = np.empty((T, 2, 21, 3), dtype=np.float32)
    for column, side in enumerate(("left", "right")):        # contract: left first
        joints = mano_joints_world(args.mano_dir, side, raw_mano[side])[:raw_frames]
        world = interp_time(joints, index)                   # (T,21,3)
        human[:, column] = np.einsum(
            "fji,fkj->fki", base_rot, world - base_trans[:, None]
        )
    print(f"[gt] human kp   : smplx FK, canonicalised with the per-frame base pose")

    valid = (
        np.isfinite(obj_state).all(axis=1)
        & np.isfinite(contact_pts.reshape(T, -1)).all(axis=1)
        & np.isfinite(human.reshape(T, -1)).all(axis=1)
    )
    np.savez_compressed(
        out_gt,
        wrist_cano=np.zeros((T, 18), dtype=np.float32),      # no retarget: placeholder
        contact=np.zeros((T, CONTACT_WIDTH), dtype=np.float32),
        contact_pts=contact_pts,
        obj_cano_bps=obj_cano_bps,
        obj_state=obj_state,
        valid=valid,
    )
    np.savez_compressed(out_kp, human_kp_cano=human.reshape(T, 126))
    print(f"[gt] wrote      : {out_gt}")
    print(f"[gt] wrote      : {out_kp}")
    print("[gt] NOTE       : wrist_cano/contact are ZEROS (no retarget exists); "
          "prediction ignores them, metric rows against them are meaningless")
    print(f"Trajectory key: {args.object}_{args.traj}")


if __name__ == "__main__":
    main()
