"""Write a wrist/contact GT pair for a custom-object clone of an ARCTIC trajectory.

Use case: ``own_microwave`` replays microwave demonstrations (its raw_seqs are
copies of the microwave ones), so the wrist prior can be evaluated zero-shot on
the custom geometry. Following make_scaled_gt_npz.py, nothing is retargeted --
every conditioning channel the model reads at inference is rebuilt from the
source object's GT pair plus the custom URDF:

  * ``obj_state``     copied verbatim (same demonstration)
  * ``contact_pts``   re-sampled from the CUSTOM urdf (canonical seed), articulated
                      with the copied hinge angle; honours link <origin> offsets and
                      a non-zero joint origin via hinge_child_pose
  * ``obj_cano_bps``  ``(contact_pts - centroid) * scale`` with the SOURCE object's
                      per-category constants (object_cano_stats.json) -- per-category constants, so the geometry
                      difference reaches the model instead of being normalised away
  * ``human_kp_cano`` copied verbatim (the demonstrator's motion is unchanged)
  * ``wrist_cano``,   copied verbatim from the source pair. They describe the
    ``contact``       SOURCE object's retarget; for a zero-shot trajectory they
                      are metrics-only (predict_wrist_traj.py never reads them).

Run (objdex env, from dexteroushandenvs/):
    python make_own_gt_npz.py --src_object microwave --src_traj 04_01 \
        --object own_microwave --traj 99_01
then:
    python tasks/predict_wrist_traj.py --run prior_joint --robot allegro \
        --object own_microwave --traj 99_01
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rollout_data_utils import (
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
OBJECT_SAMPLE_SEED = 271828  # must match export_retarget_wristcontact_gt.py
IDENTITY_POSE = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--src_object", type=str, required=True, help="e.g. microwave")
    p.add_argument("--src_traj", type=str, required=True, help="e.g. 04_01")
    p.add_argument("--object", type=str, required=True, help="e.g. own_microwave")
    p.add_argument("--traj", type=str, required=True, help="e.g. 99_01")
    p.add_argument("--urdf", type=str, default=None,
                   help="default: assets/arctic_assets/object_urdf/<object>.urdf")
    p.add_argument("--gt_root", type=str, default=None,
                   help="GT tree to read the source pair from and write the "
                        "clone into (default: results/retarget_gt = allegro; "
                        "pass results/retarget_gt_paxini etc. for other "
                        "robots' banks - wrist_cano is copied verbatim, so "
                        "source and output must be the same robot)")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    urdf = Path(args.urdf) if args.urdf else OBJECT_URDF_DIR / f"{args.object}.urdf"
    if not urdf.is_file():
        raise SystemExit(f"URDF not found: {urdf}")

    gt_root = (
        (REPO / "dexteroushandenvs" / args.gt_root) if args.gt_root else GT_ROOT
    )
    src_dir = gt_root / args.src_object
    source_gt = src_dir / f"{args.src_object}_{args.src_traj}_retarget_wristcontact_gt.npz"
    source_kp = src_dir / f"{args.src_object}_{args.src_traj}_human_kp.npz"
    for path in (source_gt, source_kp):
        if not path.is_file():
            raise SystemExit(f"Not found: {path}")

    out_dir = gt_root / args.object
    out_dir.mkdir(exist_ok=True)
    out_gt = out_dir / f"{args.object}_{args.traj}_retarget_wristcontact_gt.npz"
    out_kp = out_dir / f"{args.object}_{args.traj}_human_kp.npz"
    existing = [str(p) for p in (out_gt, out_kp) if p.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite (pass --overwrite): {existing}")

    gt = dict(np.load(source_gt))
    obj_state = gt["obj_state"].astype(np.float64)
    print(f"[gt] source     : {source_gt.name}")
    print(f"[gt] hinge angle: {np.rad2deg(obj_state[:, 0].min()):.1f} .. "
          f"{np.rad2deg(obj_state[:, 0].max()):.1f} deg over the T={T} window")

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

    import json
    mesh = json.loads(CANO_STATS_JSON.read_text())[args.src_object]
    centroid = np.asarray(mesh["centroid"], dtype=np.float32)
    mesh_scale = float(mesh["scale"])
    obj_cano_bps = ((contact_pts - centroid) * mesh_scale).astype(np.float32)
    span = lambda points: float(np.linalg.norm(points[0], axis=-1).max())
    print(f"[gt] object pts : canonical radius {span(gt['contact_pts']):.3f} -> "
          f"{span(contact_pts):.3f} m  (centroid/scale kept from "
          f"'{args.src_object}': {centroid.tolist()}, {mesh_scale:.4f})")

    np.savez_compressed(
        out_gt,
        wrist_cano=gt["wrist_cano"],    # source-object retarget; metrics-only here
        contact=gt["contact"],          # source-object retarget; metrics-only here
        contact_pts=contact_pts,
        obj_cano_bps=obj_cano_bps,
        obj_state=gt["obj_state"],
        valid=gt["valid"],
    )
    kp = np.load(source_kp)["human_kp_cano"]
    np.savez_compressed(out_kp, human_kp_cano=kp)
    print(f"[gt] wrote      : {out_gt}")
    print(f"[gt] wrote      : {out_kp}")
    print(f"Trajectory key: {args.object}_{args.traj}")


if __name__ == "__main__":
    main()
