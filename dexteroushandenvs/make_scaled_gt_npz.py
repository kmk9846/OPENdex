"""Write a size-scaled copy of one trajectory's wrist/contact GT pair, for inference.

Produces the two files the wrist prior actually consumes -- ``<obj>_<traj>_retarget_
wristcontact_gt.npz`` and its ``_human_kp.npz`` sidecar -- for a microwave (or any
ARCTIC object) whose mesh has been scaled by ``--scale``. Nothing is retargeted:
retargeting is a training-data step, and every conditioning channel the model reads
at inference is reconstructible from the existing GT pair plus the scaled URDF.

  * ``obj_state``   copied verbatim -- object pose and hinge angle are size-independent
  * ``contact_pts`` re-sampled from the SCALED urdf, articulated with the copied hinge
                    angle (verified to reproduce the original to 6e-8 at scale 1.0)
  * ``obj_cano_bps`` ``(contact_pts - centroid) * scale`` with the ORIGINAL BimArt
                    constants of the unscaled object. They are per-category constants,
                    not per-instance, so keeping them is what lets the size change
                    actually reach the model instead of being normalised away.
  * ``human_kp_cano`` each hand rigidly moved so its root scales about the object
                    origin; the hand's own shape is untouched (the demonstrator's hand
                    does not grow with the microwave)
  * ``wrist_cano``  the same rigid move applied to the retargeted robot wrist. This is
                    the geometric "the wrist just scales with the object" reference,
                    and its frame 0 seeds the model's wrist context (``cond_wrist``).
  * ``contact``     copied from the unscaled GT. It is a metrics-only field here --
                    recomputing it needs the retargeted hand surface, which inference
                    never reads. Treat ``contact_mae_mm`` in the eval output as
                    meaningless for the scaled trajectory.

Run (objdex env, from dexteroushandenvs/):
    python make_scaled_gt_npz.py --object microwave --traj 04_01 --scale 1.3

then run the prior in inference-only mode (``--steps 0`` skips the training loop and
leaves just the eval + prediction export), with the new trajectory held out so the
normalisation statistics stay bit-identical to the original run:

    python tasks/train_wrist_retarget.py --run prior_predictor_allegro_x130 --steps 0 \
        --init-ckpt results/wrist_retarget/runs/prior_predictor_allegro/final.pth \
        --holdout <the original run's holdout>,microwave_04_01x130
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from make_scaled_arctic_seq import surface_anchor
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
BIMART_MESH_DICT = Path(
    "/home/david/ICRA_2026/BimArt/assets/mesh_dict_unit_sphere_085_no_recenter.npy"
)
OBJECT_SAMPLE_SEED = 271828  # must match export_retarget_wristcontact_gt.py
IDENTITY_POSE = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
# human_kp_cano packs (T, 2, 21, 3) as (T, 126), left hand first; wrist_cano packs
# each hand as [translation(3), rot6d(6)], left at 0, right at 9.
HAND_SLICES = {"left": 0, "right": 9}


def scale_tag(scale: float) -> str:
    """1.3 -> 'x130' (percent), matching make_scaled_arctic_seq.py."""
    return f"x{round(scale * 100):03d}"


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--object", type=str, required=True)
    p.add_argument("--traj", type=str, required=True, help="e.g. 04_01")
    p.add_argument("--scale", type=float, required=True, help="object size multiplier")
    p.add_argument("--wrist_mode", choices=("origin", "surface"), default="origin",
                   help="what the hand root is scaled about, matching "
                        "make_scaled_arctic_seq.py: the object origin (scales the "
                        "hand's clearance too, so it drifts off the handle) or the "
                        "nearest surface point (preserves clearance). Use the same "
                        "mode here as for the demo you visualised")
    p.add_argument("--anchor_tau", type=float, default=0.02,
                   help="softmin temperature in METRES for the surface anchor")
    p.add_argument("--wrist_scale", type=float, default=None,
                   help="hand displacement multiplier; default = --scale. 1.0 grows the "
                        "object but leaves the hands where they were")
    p.add_argument("--wrist_offset", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                   metavar=("X", "Y", "Z"),
                   help="extra hand translation in METRES, object canonical frame")
    p.add_argument("--urdf", type=str, default=None,
                   help="scaled object URDF; default: "
                        "assets/arctic_assets/object_urdf/<object>_<tag>.urdf")
    p.add_argument("--out_traj", type=str, default=None,
                   help="trajectory id to write under; default: <traj><tag>")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    tag = scale_tag(args.scale)
    wrist_scale = args.scale if args.wrist_scale is None else args.wrist_scale
    suffix = "" if args.wrist_mode == "origin" else f"_{args.wrist_mode}"
    out_traj = args.out_traj or f"{args.traj}{tag}{suffix}"
    urdf = Path(args.urdf) if args.urdf else OBJECT_URDF_DIR / f"{args.object}_{tag}.urdf"
    if not urdf.is_file():
        raise SystemExit(f"Scaled URDF not found: {urdf} (run make_scaled_arctic_seq.py)")

    gt_dir = GT_ROOT / args.object
    source_gt = gt_dir / f"{args.object}_{args.traj}_retarget_wristcontact_gt.npz"
    source_kp = gt_dir / f"{args.object}_{args.traj}_human_kp.npz"
    for path in (source_gt, source_kp):
        if not path.is_file():
            raise SystemExit(f"Not found: {path}")
    out_gt = gt_dir / f"{args.object}_{out_traj}_retarget_wristcontact_gt.npz"
    out_kp = gt_dir / f"{args.object}_{out_traj}_human_kp.npz"
    existing = [str(p) for p in (out_gt, out_kp) if p.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite (pass --overwrite): {existing}")

    gt = dict(np.load(source_gt))
    human = np.load(source_kp)["human_kp_cano"].astype(np.float64).reshape(T, 2, 21, 3)
    obj_state = gt["obj_state"].astype(np.float64)
    print(f"[gt] source     : {source_gt.name}")
    print(f"[gt] object x{args.scale:g}, hands x{wrist_scale:g}, "
          f"offset {tuple(args.wrist_offset)} m -> traj {out_traj}")
    print(f"[gt] hinge angle: {np.rad2deg(obj_state[:, 0].min()):.1f} .. "
          f"{np.rad2deg(obj_state[:, 0].max()):.1f} deg over the T={T} window")

    # --- object: re-sample the scaled mesh, articulate with the copied hinge angle ---
    # The canonical frame IS the object base frame, so articulating about an identity
    # base pose gives contact_pts directly.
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

    mesh = np.load(BIMART_MESH_DICT, allow_pickle=True).item()[args.object]
    centroid = np.asarray(mesh["centroid"], dtype=np.float32)
    mesh_scale = float(mesh["scale"])
    obj_cano_bps = ((contact_pts - centroid) * mesh_scale).astype(np.float32)
    span = lambda points: float(np.linalg.norm(points[0], axis=-1).max())
    print(f"[gt] object pts : canonical radius {span(gt['contact_pts']):.3f} -> "
          f"{span(contact_pts):.3f} m  (normalisation centroid {centroid.tolist()}, "
          f"scale {mesh_scale:.4f} kept from the unscaled object)")

    # --- hands: scale each root about the object origin, keep the hand rigid ---
    offset = np.asarray(args.wrist_offset, dtype=np.float64)
    human_new = human.copy()
    wrist_new = gt["wrist_cano"].astype(np.float64).copy()
    # The source GT's contact_pts ARE the unscaled object's articulated surface in
    # this same canonical frame, so they double as the surface anchor's point set.
    source_pts = gt["contact_pts"].astype(np.float64)
    nearest = lambda pts, query: np.linalg.norm(
        pts - query[:, None, :], axis=2
    ).min(axis=1)
    for index, side in enumerate(("left", "right")):  # contract: left first
        root = human[:, index, 0:1, :]                       # (T,1,3) MANO wrist
        if args.wrist_mode == "origin":
            root_new = wrist_scale * root + offset
        else:
            anchor = surface_anchor(root[:, 0], source_pts, args.anchor_tau)
            root_new = (
                wrist_scale * anchor + (root[:, 0] - anchor) + offset
            )[:, None, :]
        delta = (root_new - root)[:, 0, :]                   # (T,3) rigid hand shift
        human_new[:, index] = human[:, index] + delta[:, None, :]
        # The robot wrist follows the SAME shift, not its own scaling: its offset from
        # the human wrist is a hand-size quantity that the retargeting fixes, and it is
        # exactly what the model's residual head predicts. Scaling it independently
        # would stretch that offset by the object's size factor.
        column = HAND_SLICES[side]
        wrist_new[:, column : column + 3] += delta
        # rot6d channels are untouched: uniform scaling does not rotate anything.
        shift = np.linalg.norm(delta, axis=1)
        before = nearest(source_pts, root[:, 0])
        after = nearest(contact_pts.astype(np.float64), root_new[:, 0])
        print(f"[gt] {side:5} hand : shift mean {shift.mean() * 100:.1f} cm / "
              f"max {shift.max() * 100:.1f} cm, surface clearance mean "
              f"{before.mean() * 100:.1f} -> {after.mean() * 100:.1f} cm")

    np.savez_compressed(
        out_gt,
        wrist_cano=wrist_new.astype(np.float32),
        contact=gt["contact"],          # metrics-only passthrough; see the module docstring
        contact_pts=contact_pts,
        obj_cano_bps=obj_cano_bps,
        obj_state=gt["obj_state"],
        valid=gt["valid"],
    )
    np.savez_compressed(out_kp, human_kp_cano=human_new.reshape(T, 126).astype(np.float32))
    print(f"[gt] wrote      : {out_gt.name}")
    print(f"[gt] wrote      : {out_kp.name}")
    print()
    print(f"Trajectory key for --holdout: {args.object}_{out_traj}")


if __name__ == "__main__":
    main()
