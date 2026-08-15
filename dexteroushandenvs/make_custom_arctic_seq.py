"""Splice an open / take-the-cup-out / close sequence out of one ARCTIC demonstration.

The base motion is not synthesised -- every output frame is an EXISTING frame of the
source sequence, re-indexed. Segment boundaries reuse the frame they meet at, so the
result is continuous by construction. The whole thing pivots on the source's PEAK
frame (the widest the door ever gets):

    lead-in   idle frames before the door starts moving (start pose = the source's)
    open      the demonstrated opening motion, source [open_start, peak)
    hold      the peak frame FROZEN for --hold_sec. Nothing in the object moves --
              same root pose, same hinge angle, every frame. The two hands act on
              top of that frozen frame (below).
    close     the demonstrated closing motion, source (peak, close_end), so the
              door resumes from exactly where it was frozen
    tail      --tail_sec of idle after the door has shut (0 = stop on the close)

What happens during the hold
----------------------------
Two synthesised actions, layered on the frozen frame:

  * the OPENING hand lets go, backs off the door by --retreat_dist and comes back
    for the close;
  * the OTHER hand reaches into the cavity, takes the cup and pulls it back out.
    It is timed to sit inside the opening hand's away-window, so the door is never
    being held while the other arm is inside.

Both are the same edit: a translation of the hand ROOT with a smoothstep in/out
profile that is zero in both value AND slope at the hold's two ends, so neither can
introduce a seam with the open/close segments, and finger pose and wrist orientation
stay exactly as demonstrated. Retreat direction is outward from the door surface
(softmin-nearest anchor as in ``make_scaled_arctic_seq.py``); the reach target is
derived from the cavity (below).

Finger flexion is deliberately NOT animated: measured on microwave 04_01, the
demonstrator's hand is barely more closed on the handle than at rest (mean
fingertip-to-wrist 10.1 cm gripping vs 10.5 cm idle -- it is a big bar handle, not a
fist), so a release/re-grip blend would cost complexity and show nothing. The cup is
therefore carried, not gripped: it is parented to the wrist at the grasp instant.

The cup
-------
ARCTIC has no cup, so both the object and its trajectory are generated here. Until a
real cup mesh is dropped in via --cup_urdf, the script writes a placeholder cylinder
URDF sized by --cup_radius / --cup_height; swapping in the real model is one flag and
does not change any of the motion.

Where it starts is found from the object's own geometry rather than hard-coded: the
closed door's samples are plane-fitted for an inward normal, the cavity depth that
maximises clearance from the body shell is searched along that normal, and the cup is
then dropped onto the cavity floor. On microwave 04_01 that lands 7 cm in, with 5 cm
of clearance in a cavity about 14 cm deep. --cup_pos overrides the whole thing.

The trajectory is exact, not animated: while the cup sits in the cavity it is rigidly
attached to the object frame, and from the grasp instant on it is rigidly attached to
the wrist (its offset in the wrist frame frozen at that instant). So it cannot drift
relative to whatever is carrying it, and it is continuous at the hand-off because the
offset is measured there.

It is written next to the sequence as ``<stem>.cup.npy`` -- raw_seqs has no slot for a
second object -- holding a dict with per-frame world poses; ``visualize_human.py --cup``
renders it.

Object tremble
--------------
ARCTIC's per-frame object pose estimate jitters, which reads as the microwave
shaking on the spot. ``--freeze_root all`` (the default) pins the object ROOT pose
to the reference frame for the whole sequence and lets only the hinge animate, which
is what a microwave standing on a table actually does. Measured cost on 04_01: the
object sits within 1.5 deg / 7 mm of its tracked pose through the open and close
phases, while the tail's 12 deg tracking blow-up disappears entirely.

Output is a drop-in ``raw_seqs`` tree (``<out_root>/sXX/<object>_<functional>_<sub>
.{mano,object}.npy``), the same format ``make_scaled_arctic_seq.py`` writes, so
``visualize_human.py`` replays it with two extra flags.

IMPORTANT -- the output must get a NEW sub-sequence id (``--out_traj_id 04_91``).
``visualize_human.py`` reads the object's world rotation from the PROCESSED
sequence, which is indexed by the SOURCE frame numbering; reusing the source stem
would match that file and pair our re-indexed frames with the original rotations
(and would override the frozen root written here). With a new stem the processed
file is simply absent and the loader falls back to the raw object column, which
differs from the processed rotation by a constant 0.44 deg on this sequence
(measured) -- i.e. not at all in any way that matters.

Run (objdex env, from dexteroushandenvs/):
    python make_custom_arctic_seq.py --object microwave \
        --src_traj_id 04_01 --out_traj_id 04_91 --hold_sec 5

Then visualize (``--mano_dir`` is required because the default is derived from
``--raw_root``, which no longer points into the ARCTIC tree):
    python visualize_human.py --object microwave --traj_id 04_91 \
        --raw_root results/custom_arctic/raw_seqs \
        --mano_dir /home/david/ICRA_2026/arctic/data/body_models/mano \
        --cup --show both --loop
"""

from __future__ import annotations

import argparse
import copy
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCTIC_ASSETS = REPO_ROOT / "assets" / "arctic_assets"
DEFAULT_RAW = "/home/david/ICRA_2026/arctic/data/arctic_data/data/raw_seqs"
DEFAULT_MANO = "/home/david/ICRA_2026/arctic/data/body_models/mano"


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--object", type=str, required=True, help="microwave|laptop|box|...")
    p.add_argument("--src_traj_id", type=str, required=True,
                   help="source sequence, e.g. 04_01 (-> s04/<obj>_use_01)")
    p.add_argument("--out_traj_id", type=str, required=True,
                   help="new sequence id, e.g. 04_91. MUST differ from --src_traj_id "
                        "(see the module docstring: a reused stem picks up the source's "
                        "processed object rotations, which are indexed by source frame)")
    p.add_argument("--functional", type=str, default=None, choices=["use", "grab"],
                   help="override the use/grab guess taken from --src_traj_id/--object")
    p.add_argument("--fps", type=float, default=30.0, help="ARCTIC capture rate")
    p.add_argument("--tail_sec", type=float, default=0.0,
                   help="idle time kept after the door has shut. 0 = the sequence ends "
                        "on the close")
    p.add_argument("--hold_sec", type=float, default=5.0,
                   help="how long the door stays frozen open at the peak")
    p.add_argument("--lead_sec", type=float, default=1.5,
                   help="idle time before the door starts opening. Keep this above "
                        "1 s: visualize_human.py and the training env both drop the "
                        "first 30 frames of a sequence")
    p.add_argument("--cycle", type=int, default=0,
                   help="which open/close cycle of the source to use (0 = first)")
    p.add_argument("--open_thresh", type=float, default=1.0,
                   help="hinge angle in DEGREES above which the door counts as moving; "
                        "used to segment the source into cycles")
    p.add_argument("--open_start", type=int, default=None, help="override: source frame")
    p.add_argument("--peak", type=int, default=None,
                   help="override: source frame the hold freezes on (default: the "
                        "cycle's widest-angle frame)")
    p.add_argument("--close_end", type=int, default=None, help="override: source frame")

    # ---- who does what ----
    p.add_argument("--retreat_hand", type=str, default="auto",
                   choices=["auto", "left", "right", "none"],
                   help="the WORKING hand: the one that opens the door, runs the errand "
                        "during the hold and closes the door again. 'auto' = whichever "
                        "hand actually moves while the door opens")
    p.add_argument("--still_hand", type=str, default="auto",
                   choices=["auto", "left", "right", "none"],
                   help="a hand to pin to --ref_frame for the whole sequence, so it just "
                        "braces the object and never twitches. 'auto' = the hand that is "
                        "not working. 'none' = leave it on its demonstrated motion")
    p.add_argument("--retreat_dist", type=float, default=0.15,
                   help="with --no_cup: how far the working hand backs off the door, in "
                        "METRES. Ignored when there is a cup to fetch -- the errand "
                        "below already takes the hand off the door")
    p.add_argument("--retreat_sec", type=float, default=1.2,
                   help="with --no_cup: time to pull away (and, symmetrically, to come "
                        "back). The rest of --hold_sec is spent parked")
    p.add_argument("--retreat_dir", type=float, nargs=3, default=None,
                   metavar=("X", "Y", "Z"),
                   help="override the retreat direction (WORLD frame, normalised here). "
                        "Default: outward from the nearest door surface point")
    p.add_argument("--anchor_tau", type=float, default=0.02,
                   help="softmin temperature in METRES for the surface anchor that "
                        "defines the outward direction")

    # ---- taking the cup out ----
    p.add_argument("--no_cup", dest="cup", action="store_false",
                   help="skip the cup entirely: just open, wait and close")
    p.add_argument("--cup_hand", type=str, default="auto",
                   choices=["auto", "left", "right"],
                   help="which hand fetches the cup. Must be the working hand (see "
                        "--retreat_hand); 'auto' picks it for you")
    p.add_argument("--cup_urdf", type=str, default=None,
                   help="the cup model. Default: a placeholder cylinder URDF, written "
                        "to assets/arctic_assets/object_urdf/cup_placeholder.urdf if it "
                        "is not there yet. Point this at the real mesh when you have it "
                        "-- nothing else changes")
    p.add_argument("--cup_radius", type=float, default=0.035,
                   help="placeholder cup radius in METRES (ignored with a real --cup_urdf)")
    p.add_argument("--cup_height", type=float, default=0.08,
                   help="cup height in METRES. Also sets how far above the cavity floor "
                        "the cup's ORIGIN sits, so keep it right for a real model too")
    p.add_argument("--cup_pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                   help="where the cup starts, in the object's canonical frame. Default: "
                        "auto -- deepest-clearance point inside the cavity, dropped to "
                        "the floor")
    p.add_argument("--cup_depth", type=float, default=None,
                   help="override just the depth in METRES along the door's inward "
                        "normal; the auto search picks the clearest depth")
    p.add_argument("--grasp_sec", type=float, default=0.5,
                   help="time the hand dwells on the cup before pulling it out")
    p.add_argument("--place_sec", type=float, default=0.4,
                   help="time the hand dwells on the cup after setting it down. Whatever "
                        "--hold_sec is left after these two pauses is split between the "
                        "legs of the errand by length, so the hand keeps one speed")
    p.add_argument("--grasp_back", type=float, default=0.09,
                   help="how far the WRIST stays back from the cup centre along the "
                        "door's normal at the grasp -- the fingers span the rest")
    p.add_argument("--stage_back", type=float, default=0.12,
                   help="length in METRES of the straight in/out run along the door's "
                        "normal, and how far out the cup is set down. Raised "
                        "automatically if that would leave the cup inside the arc the "
                        "door sweeps while closing")

    # ---- object ----
    p.add_argument("--freeze_root", type=str, default="all", choices=["all", "hold", "none"],
                   help="'all' = pin the object root pose to --ref_frame for the whole "
                        "sequence, killing the tracker's tremble (only the hinge moves); "
                        "'hold' = the hold is a single frozen frame anyway, leave the "
                        "rest tracked; 'none' = copy the tracked pose verbatim")
    p.add_argument("--ref_frame", type=int, default=None,
                   help="source frame the frozen root pose is taken from (default: --peak)")

    p.add_argument("--raw_root", type=str, default=DEFAULT_RAW)
    p.add_argument("--mano_dir", type=str, default=DEFAULT_MANO)
    p.add_argument("--object_urdf", type=str, default=None,
                   help="default: assets/arctic_assets/object_urdf/<object>.urdf")
    p.add_argument("--out_root", type=str, default=None,
                   help="default: results/custom_arctic/raw_seqs")
    p.add_argument("--copy_extras", action="store_true",
                   help="also copy the source's .egocam.dist.npy / .smplx.npy. These are "
                        "NOT re-indexed, so they no longer line up -- only useful if a "
                        "downstream loader merely requires the files to exist")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def resolve_sequence(traj_id: str, object_name: str, functional_override: str | None):
    """04_01 -> ('s04', 'use', '01'). Same mapping as visualize_human.py."""
    parts = traj_id.split("_")
    if len(parts) < 2:
        raise SystemExit(f"traj id {traj_id!r} must look like 04_01 (or 04_01_grab)")
    subject, sub_seq = parts[0], parts[1]
    if functional_override is not None:
        functional = functional_override
    elif parts[-1] == "grab":
        functional = "grab"
    elif object_name == "capsulemachine":
        functional = "grab"
    else:
        functional = "use"
    return f"s{subject}", functional, sub_seq


def find_cycles(angle_deg: np.ndarray, thresh: float):
    """Contiguous runs of ``angle > thresh`` -> [(start, stop), ...] (stop exclusive)."""
    moving = angle_deg > thresh
    edges = np.diff(moving.astype(np.int8))
    starts = list(np.flatnonzero(edges == 1) + 1)
    stops = list(np.flatnonzero(edges == -1) + 1)
    if moving[0]:
        starts.insert(0, 0)
    if moving[-1]:
        stops.append(len(moving))
    return list(zip(starts, stops))


def mano_wrist_world(mano_dir: str, side: str, params: dict) -> np.ndarray:
    """World-frame MANO wrist (root joint) position per frame, (T, 3).

    Same helper as make_scaled_arctic_seq.py: raw ARCTIC MANO parameters are already
    world-frame, so the posed joints come straight out in world coordinates.
    """
    from smplx import MANO

    n = len(params["rot"])
    model = MANO(mano_dir, is_rhand=(side == "right"), use_pca=False, flat_hand_mean=False)
    with torch.no_grad():
        posed = model(
            global_orient=torch.FloatTensor(params["rot"]),
            hand_pose=torch.FloatTensor(params["pose"]),
            betas=torch.FloatTensor(params["shape"]).repeat(n, 1),
            transl=torch.FloatTensor(params["trans"]),
        )
    return posed.joints.numpy()[:, 0, :].astype(np.float64)


def outward_direction(urdf: Path, object_pose: np.ndarray, angle: float,
                      wrist: np.ndarray, tau: float):
    """Unit vector pointing from the door surface to the wrist, in the WORLD frame.

    The anchor is a softmin-weighted mean over the object's collision samples rather
    than a hard nearest neighbour (same construction as make_scaled_arctic_seq.py), so
    a wrist sitting near the seam between the door and the body gets a blended
    direction instead of one that snaps to whichever part wins by a millimetre.
    """
    from rollout_data_utils import (
        N_OBJECT_POINTS,
        hinge_child_pose,
        load_collision_meshes,
        object_points_world,
        parse_revolute_joint,
        sample_collision_meshes,
    )

    samples = sample_collision_meshes(
        load_collision_meshes(urdf, lambda name: name in {"bottom", "top"}),
        N_OBJECT_POINTS,
        minimum=128,
        seed=271828,  # matches export_retarget_wristcontact_gt.py
    )
    door = hinge_child_pose(object_pose, float(angle), parse_revolute_joint(urdf))
    points = object_points_world(samples.points, samples.labels, object_pose, door)

    distance = np.linalg.norm(points - wrist, axis=1)
    weight = np.exp(-(distance - distance.min()) / tau)
    anchor = (weight[:, None] * points).sum(0) / weight.sum()
    offset = wrist - anchor
    norm = np.linalg.norm(offset)
    if norm < 1e-6:
        raise SystemExit(
            "the wrist coincides with the object surface anchor; pass --retreat_dir"
        )
    return offset / norm, anchor, float(distance.min())


def part_meshes(urdf: Path):
    """The object's two collision meshes, in the canonical (base link) frame."""
    from rollout_data_utils import load_collision_meshes

    meshes = {}
    for name in ("bottom", "top"):
        loaded = load_collision_meshes(urdf, lambda link, want=name: link == want)
        if not loaded:
            raise SystemExit(f"{urdf.name} has no '{name}' link; pass --cup_pos")
        meshes[name] = loaded
    return meshes


def cavity_point(urdf: Path, depth: float | None, floor_offset: float):
    """Where a cup would sit inside the object, in the CANONICAL frame.

    The cavity is not something the URDF names, so it is measured. The closed door's
    samples are plane-fitted -- a door is by far the flattest thing in the model, so
    the smallest-variance axis is its normal -- and that normal, flipped to point at
    the body, is the way in. Walking along it from the door, clearance to the body
    shell rises across the cavity and collapses at the back wall, so the clearest
    depth is the middle of the cavity. The cup is then dropped from there onto the
    floor directly beneath it.

    Returns (position, inward_normal, clearance, floor_z).
    """
    from scipy.spatial import cKDTree

    from rollout_data_utils import sample_collision_meshes

    meshes = part_meshes(urdf)
    body = sample_collision_meshes(meshes["bottom"], 60000, minimum=4096, seed=271828).points
    door = sample_collision_meshes(meshes["top"], 20000, minimum=2048, seed=271828).points
    tree = cKDTree(body)

    centre = door.mean(axis=0)
    normal = np.linalg.svd(door - centre)[2][2]
    if np.dot(body.mean(axis=0) - centre, normal) < 0:
        normal = -normal

    if depth is None:
        # 5 mm steps out to 25 cm, which for these objects walks clean through the far
        # wall. Clearance is NOT usable past that point: once outside the object it
        # starts growing again, without bound, so the global maximum sits somewhere out
        # in free space. The cavity is only the run before the first wall, so the probe
        # is cut at the first depth that lands within a wall thickness of the shell.
        probe = np.arange(0.0, 0.25, 0.005)
        clearance, _ = tree.query(centre + probe[:, None] * normal)
        wall = np.flatnonzero(clearance < 0.01)
        inside = clearance[: wall[0]] if len(wall) else clearance
        if len(inside) == 0:
            raise SystemExit(
                "the door's inward normal hits the shell immediately; pass --cup_pos"
            )
        # Midpoint of the near-best plateau, not the argmax: clearance is flat across
        # the middle of a box cavity, so the argmax lands on whichever end noise favours.
        plateau = np.flatnonzero(inside >= 0.95 * inside.max())
        depth = float(probe[plateau].mean())
    position = centre + depth * normal
    clearance = float(tree.query(position)[0])

    beneath = body[
        (np.linalg.norm(body[:, :2] - position[:2], axis=1) < 0.04) & (body[:, 2] < position[2])
    ]
    if len(beneath) == 0:
        raise SystemExit("found no cavity floor beneath the cup position; pass --cup_pos")
    floor_z = float(beneath[:, 2].max())
    position = np.array([position[0], position[1], floor_z + floor_offset])
    return position, normal, clearance, floor_z


def clear_of_door_sweep(urdf: Path, cup: np.ndarray, inward: np.ndarray,
                        cup_radius: float, margin: float, minimum: float):
    """How far out along the door's normal the cup has to be parked to survive the close.

    The hand stops in front of the opening holding the cup, and the door then swings
    shut THROUGH that space -- on microwave 04_01 a cup parked 18 cm out is still 14 cm
    from the hinge, well inside the door's 15 cm reach, and the door closes straight
    through it. So the swept radius is measured (the farthest door point from the hinge
    axis) and the park distance pushed out until the cup is outside that disc.

    Returns (distance, swept_radius, radius_reached).
    """
    from rollout_data_utils import parse_revolute_joint, sample_collision_meshes

    hinge = parse_revolute_joint(urdf)
    axis = np.asarray(hinge["axis"], dtype=np.float64)
    origin = np.asarray(hinge["origin_xyz"], dtype=np.float64)
    door = sample_collision_meshes(part_meshes(urdf)["top"], 20000, minimum=2048,
                                   seed=271828).points

    def radius(points):
        offset = np.atleast_2d(points) - origin
        return np.linalg.norm(offset - np.outer(offset @ axis, axis), axis=1)

    swept = float(radius(door).max())
    needed = swept + cup_radius + margin
    # 5 mm steps: the push-out direction is not radial, so this is not invertible in
    # closed form, and a scan is exact enough for a placement anyway.
    for distance in np.arange(minimum, minimum + 0.60, 0.005):
        reached = float(radius(cup - distance * inward)[0])
        if reached >= needed:
            return float(distance), swept, reached
    raise SystemExit(
        f"cannot park the cup clear of the door's {swept * 100:.0f} cm sweep within "
        f"60 cm of --stage_back; pass --return_hand or a larger --stage_back"
    )


def write_placeholder_cup(path: Path, radius: float, height: float) -> None:
    """A cylinder stand-in for the real cup mesh, as a primitive-only URDF.

    Primitives mean no mesh files to resolve, so the asset root does not matter and
    this drops in anywhere. The origin is the cylinder's centre, which is what the
    trajectory below assumes of a real model too (hence --cup_height).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<?xml version="1.0"?>\n'
        '<!-- Placeholder for a real cup mesh; generated by make_custom_arctic_seq.py. -->\n'
        '<robot name="cup">\n'
        '  <link name="cup">\n'
        "    <visual>\n"
        '      <origin xyz="0 0 0"/>\n'
        f'      <geometry><cylinder radius="{radius:.5g}" length="{height:.5g}"/></geometry>\n'
        '      <material name="cup"><color rgba="0.85 0.86 0.92 1"/></material>\n'
        "    </visual>\n"
        "    <collision>\n"
        '      <origin xyz="0 0 0"/>\n'
        f'      <geometry><cylinder radius="{radius:.5g}" length="{height:.5g}"/></geometry>\n'
        "    </collision>\n"
        "    <inertial>\n"
        '      <mass value="0.25"/>\n'
        '      <inertia ixx="2e-4" ixy="0" ixz="0" iyy="2e-4" iyz="0" izz="1e-4"/>\n'
        "    </inertial>\n"
        "  </link>\n"
        "</robot>\n"
    )


def waypoint_path(points: np.ndarray, dwells: dict, total: int):
    """Walk a polyline in `total` frames, pausing at the waypoints named in `dwells`.

    Returns (positions, pauses): positions is (total, 3) starting AND ending on the
    polyline's own endpoints, pauses maps each dwelt waypoint to the middle frame of
    its pause. Time left after the pauses is split between the legs in proportion to
    their length, so the hand keeps one speed across the whole errand however the
    waypoints are spaced -- pinning a duration per leg instead makes the short legs
    crawl and the long ones sprint whenever --hold_sec changes.

    Each leg is eased with the same smoothstep used everywhere else here, so the hand
    is motionless at every waypoint. That matters at the ends: this path starts and
    finishes on the demonstrated pose, and zero velocity there is what keeps the splice
    into the open and close segments seamless.
    """
    points = np.asarray(points, dtype=np.float64)
    legs = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if legs.sum() <= 0:
        raise SystemExit("the hand path has zero length; nothing to choreograph")
    budget = total - 1 - sum(dwells.values())
    if budget < len(legs):
        raise SystemExit(
            f"the hold is too short for this errand: {total} frames, "
            f"{sum(dwells.values())} of them spent standing still"
        )
    share = np.maximum(1, np.round(budget * legs / legs.sum()).astype(np.int64))
    share[-1] += budget - int(share.sum())      # rounding lands on the last leg

    positions = [points[0][None, :]]
    pauses, frame = {}, 1
    for leg, count in enumerate(share):
        if leg in dwells and dwells[leg]:
            positions.append(np.repeat(points[leg][None, :], dwells[leg], axis=0))
            pauses[leg] = frame + dwells[leg] // 2
            frame += dwells[leg]
        u = np.linspace(0.0, 1.0, count + 1)[1:]        # ends exactly on the waypoint
        smooth = (u * u * (3.0 - 2.0 * u))[:, None]
        positions.append(points[leg] + smooth * (points[leg + 1] - points[leg]))
        frame += count
    last = len(points) - 1
    if last in dwells and dwells[last]:
        positions.append(np.repeat(points[last][None, :], dwells[last], axis=0))
        pauses[last] = frame + dwells[last] // 2
    return np.concatenate(positions, axis=0)[:total], pauses


def compose(rotation, translation, other_rotation, other_translation):
    """Rigid-transform composition: (R, t) o (R2, t2) -> (R*R2, R*t2 + t)."""
    return rotation * other_rotation, rotation.apply(other_translation) + translation


def retreat_profile(n: int, ramp: int) -> np.ndarray:
    """(n,) ramp 0 -> 1 -> 0 over the hold, via smoothstep.

    Smoothstep, not a linear ramp, because it is flat in SLOPE as well as value at
    both ends: the hold's first and last frames are the same source frame the open and
    close segments meet at, so a linear ramp would give the hand a velocity step there.
    """
    if n <= 0:
        return np.empty(0)
    ramp = int(np.clip(ramp, 1, max(1, (n - 1) // 2)))
    u = np.clip(np.minimum(np.arange(n), n - 1 - np.arange(n)) / ramp, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def take(value, index: np.ndarray, frames: int):
    """Re-index arrays whose leading axis is time; pass anything else through."""
    array = np.asarray(value)
    if array.ndim >= 1 and array.shape[0] == frames:
        return array[index]
    return value


def main():
    args = parse_args()
    if args.out_traj_id == args.src_traj_id:
        raise SystemExit(
            "--out_traj_id must differ from --src_traj_id, or visualize_human.py will "
            "pair the new frames with the source's processed object rotations "
            "(see the module docstring)"
        )

    src_subject, functional, src_sub = resolve_sequence(
        args.src_traj_id, args.object, args.functional
    )
    out_subject, out_functional, out_sub = resolve_sequence(
        args.out_traj_id, args.object, args.functional
    )
    src_stem = f"{args.object}_{functional}_{src_sub}"
    out_stem = f"{args.object}_{out_functional}_{out_sub}"

    src_dir = Path(args.raw_root) / src_subject
    mano_path = src_dir / f"{src_stem}.mano.npy"
    object_path = src_dir / f"{src_stem}.object.npy"
    urdf = Path(args.object_urdf or ARCTIC_ASSETS / "object_urdf" / f"{args.object}.urdf")
    for path in (mano_path, object_path, urdf):
        if not path.is_file():
            raise SystemExit(f"Not found: {path}")

    out_root = Path(
        args.out_root
        or REPO_ROOT / "dexteroushandenvs" / "results" / "custom_arctic" / "raw_seqs"
    )
    out_dir = out_root / out_subject
    targets = [out_dir / f"{out_stem}.mano.npy", out_dir / f"{out_stem}.object.npy"]
    existing = [str(t) for t in targets if t.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite (pass --overwrite): {existing}")

    mano_data = np.load(mano_path, allow_pickle=True).item()
    obj_params = np.load(object_path, allow_pickle=True).astype(np.float32)
    frames = min([len(obj_params)] + [len(mano_data[s]["rot"]) for s in mano_data])
    angle = np.rad2deg(obj_params[:frames, 0].astype(np.float64))
    print(f"[custom] source    : {src_subject}/{src_stem} ({frames} frames)")

    # ---- pick the cycle and its three landmarks in SOURCE frame numbers ----
    cycles = find_cycles(angle, args.open_thresh)
    if not cycles:
        raise SystemExit(
            f"no frame exceeds --open_thresh {args.open_thresh} deg "
            f"(source peak {angle.max():.1f} deg)"
        )
    if not 0 <= args.cycle < len(cycles):
        raise SystemExit(f"--cycle {args.cycle} out of range; {len(cycles)} cycles found")
    start, stop = cycles[args.cycle]
    open_start = start if args.open_start is None else args.open_start
    peak = (start + int(np.argmax(angle[start:stop]))) if args.peak is None else args.peak
    close_end = stop if args.close_end is None else args.close_end
    ref_frame = peak if args.ref_frame is None else args.ref_frame
    if not open_start < peak < close_end:
        raise SystemExit(
            f"landmarks out of order: open_start {open_start} < peak {peak} < "
            f"close_end {close_end}"
        )
    print(f"[custom] cycles    : {len(cycles)} found -> using #{args.cycle} {start}..{stop}")
    print(f"[custom] landmarks : open {open_start} -> peak {peak} ({angle[peak]:.1f} deg) "
          f"-> close_end {close_end}")

    # ---- assemble the index list; segments meet on consecutive source frames ----
    hold_n = int(round(args.hold_sec * args.fps))
    lead_n = min(int(round(args.lead_sec * args.fps)), open_start)
    if lead_n < 30:
        print(f"[custom] WARNING  : only {lead_n} lead-in frames available; playback "
              f"drops the first 30 frames by default (pass --begin_frame 0)")

    lead = np.arange(open_start - lead_n, open_start)
    opening = np.arange(open_start, peak)
    hold = np.full(hold_n, peak, dtype=np.int64)          # one frame, held: zero tremble
    closing = np.arange(peak + 1, close_end)
    tail_n = int(round(args.tail_sec * args.fps))
    # Never run into the next cycle: the door would start opening again in the "idle" tail.
    next_start = cycles[args.cycle + 1][0] if args.cycle + 1 < len(cycles) else frames
    tail_avail = max(0, next_start - close_end)
    if tail_n > tail_avail:
        print(f"[custom] WARNING  : tail clipped {tail_n} -> {tail_avail} frames; the "
              f"next cycle starts at source frame {next_start}")
        tail_n = tail_avail
    tail = np.arange(close_end, close_end + tail_n)

    index = np.concatenate([lead, opening, hold, closing, tail]).astype(np.int64)
    hold_slice = slice(len(lead) + len(opening), len(lead) + len(opening) + len(hold))

    # ---- which hand opens the door (the one that has to let go) ----
    wrists = {side: mano_wrist_world(args.mano_dir, side, mano_data[side])[:frames]
              for side in mano_data}
    travel = {
        side: float(np.linalg.norm(np.diff(w[open_start:peak + 1], axis=0), axis=1).sum())
        for side, w in wrists.items()
    }
    print("[custom] opener    : " + ", ".join(
        f"{s} moves {t * 100:.1f} cm while opening" for s, t in travel.items()))
    if args.retreat_hand == "auto":
        retreat_sides = (max(travel, key=travel.get),)
    elif args.retreat_hand == "none":
        retreat_sides = ()
    elif args.retreat_hand == "both":
        retreat_sides = tuple(mano_data)
    else:
        retreat_sides = (args.retreat_hand,)

    # ---- object rows, with the root frozen so the tracker's jitter stops showing ----
    out_object = obj_params[index].copy()
    if args.freeze_root != "none":
        rows = slice(None) if args.freeze_root == "all" else hold_slice
        source_rot = Rotation.from_rotvec(obj_params[index[rows], 1:4].astype(np.float64))
        frozen_rot = Rotation.from_rotvec(obj_params[ref_frame, 1:4].astype(np.float64))
        drift_deg = np.rad2deg((frozen_rot.inv() * source_rot).magnitude())
        drift_mm = np.linalg.norm(
            obj_params[index[rows], 4:7] - obj_params[ref_frame, 4:7], axis=1
        )
        out_object[rows, 1:4] = obj_params[ref_frame, 1:4]
        out_object[rows, 4:7] = obj_params[ref_frame, 4:7]
        print(f"[custom] root      : frozen ({args.freeze_root}) at source frame "
              f"{ref_frame}; departs from the tracked pose by at most "
              f"{drift_deg.max():.1f} deg / {drift_mm.max():.1f} mm "
              f"(mean {drift_deg.mean():.1f} deg / {drift_mm.mean():.1f} mm)")

    out_mano = copy.deepcopy(mano_data)
    for side in out_mano:
        out_mano[side] = {k: take(v, index, frames) for k, v in mano_data[side].items()}

    # ---- the hand that is not working: pinned, so it just braces the object ----
    still_side = args.still_hand
    if still_side == "auto":
        still_side = min(travel, key=travel.get)
    if still_side != "none":
        for key in ("rot", "pose", "trans"):
            out_mano[still_side][key] = np.repeat(
                mano_data[still_side][key][ref_frame][None, ...], len(index), axis=0
            )
        print(f"[custom] still hand: {still_side} pinned to source frame {ref_frame} for the "
              f"whole sequence; the object root is frozen too, so its contact with the "
              f"object never moves")

    # ---- the working hand's errand during the hold ----
    # One path, not two overlaid offsets: the same hand lets go of the door, fetches the
    # cup, puts it down and comes back for the close, so it needs a single itinerary.
    cup = None
    work_side = args.retreat_hand
    if work_side == "auto":
        work_side = max(travel, key=travel.get)      # whoever actually worked the door
    if work_side == still_side:
        raise SystemExit(
            f"--retreat_hand and --still_hand are both {work_side}; the working hand "
            f"cannot also be the pinned one"
        )

    if args.cup and hold_n > 0 and work_side != "none":
        cup_side = work_side if args.cup_hand == "auto" else args.cup_hand
        if cup_side != work_side:
            raise SystemExit(
                f"--cup_hand {cup_side} is not the hand working the door ({work_side}); "
                f"only the working hand has an itinerary to hang the fetch off"
            )

        cup_urdf = Path(args.cup_urdf) if args.cup_urdf else (
            ARCTIC_ASSETS / "object_urdf" / "cup_placeholder.urdf"
        )
        if args.cup_urdf is None and not cup_urdf.is_file():
            write_placeholder_cup(cup_urdf, args.cup_radius, args.cup_height)
            print(f"[custom] cup model : wrote placeholder {cup_urdf} "
                  f"(r {args.cup_radius * 100:.1f} cm, h {args.cup_height * 100:.1f} cm)")
        elif not cup_urdf.is_file():
            raise SystemExit(f"--cup_urdf not found: {cup_urdf}")
        else:
            print(f"[custom] cup model : {cup_urdf}")

        # Probed even when --cup_pos pins the position: the door's inward normal is also
        # the direction the hand comes in from, so --grasp_back needs it either way.
        cup_canonical, inward, clearance, floor_z = cavity_point(
            urdf, args.cup_depth, 0.5 * args.cup_height
        )
        print(f"[custom] cavity    : inward normal {np.round(inward, 3)}, clearance "
              f"{clearance * 100:.1f} cm, floor z {floor_z:.4f} (canonical)")
        if args.cup_pos is not None:
            cup_canonical = np.asarray(args.cup_pos, dtype=np.float64)
            print(f"[custom] cup start : {np.round(cup_canonical, 4)} (canonical, --cup_pos)")
        else:
            print(f"[custom] cup start : {np.round(cup_canonical, 4)} (canonical), "
                  f"sitting {args.cup_height * 50:.1f} cm above the cavity floor")

        # The wrist stops short of the cup by --grasp_back along the door normal: it
        # approaches from outside, and the fingers -- which are NOT animated -- cover
        # the rest. The cup is carried from the grasp instant, so this offset is also
        # exactly how far the cup hangs off the wrist for the rest of the sequence.
        grasp_canonical = cup_canonical - args.grasp_back * inward

        # Object frame per OUTPUT frame, from the rows actually written out (so the
        # frozen root is what everything below is measured against).
        object_rot = Rotation.from_rotvec(out_object[:, 1:4].astype(np.float64))
        object_trans = out_object[:, 4:7].astype(np.float64) / 1000.0   # raw file is mm

        # The hand has to come back to the handle to close the door, so the cup cannot
        # be carried the whole way -- it gets set down. The set-down spot has to clear
        # the door's swing, which is measured rather than guessed.
        stage_back, swept, reached = clear_of_door_sweep(
            urdf, cup_canonical, inward, args.cup_radius, 0.03, args.stage_back
        )
        print(f"[custom] door sweep: reaches {swept * 100:.1f} cm from the hinge; setting "
              f"the cup down {stage_back * 100:.0f} cm out puts it {reached * 100:.1f} cm "
              f"out"
              + ("" if stage_back <= args.stage_back
                 else f" (--stage_back raised from {args.stage_back * 100:.0f} cm)"))

        # Down onto the same surface the object stands on: the object's own lowest point
        # IS the table, since it is resting on it.
        table_z = float(part_meshes(urdf)["bottom"]["bottom"].bounds[0][2])
        place_canonical = cup_canonical - stage_back * inward
        place_canonical[2] = table_z + 0.5 * args.cup_height
        print(f"[custom] cup ends  : {np.round(place_canonical, 4)} (canonical), on the "
              f"table at z {table_z:.4f}")

        object_frame = (object_rot[hold_slice.start], object_trans[hold_slice.start])
        to_world = lambda p: object_frame[0].apply(p) + object_frame[1]
        inward_world = object_frame[0].apply(inward)
        # The cup rides --grasp_back ahead of the wrist along the door normal, and the
        # wrist orientation is frozen through the hold, so putting the cup somewhere is
        # just putting the wrist that same offset short of it.
        handle = wrists[work_side][peak]                       # demonstrated: on the door
        grasp = to_world(grasp_canonical)
        staging = grasp - stage_back * inward_world            # in front of the opening
        release = to_world(place_canonical) - args.grasp_back * inward_world

        # handle -> in front of the opening -> in -> back out -> down on the table ->
        # back to the handle. Straight in and straight back out along the door's normal,
        # so the cup travels down the axis of the opening rather than across its rim
        # (aiming at the cup directly measured 0.0 cm of clearance on 04_01).
        route = np.stack([handle, staging, grasp, staging, release, handle])
        dwells = {2: int(round(args.grasp_sec * args.fps)),
                  4: int(round(args.place_sec * args.fps))}
        path, pauses = waypoint_path(route, dwells, hold_n)
        grasp_frame = hold_slice.start + pauses[2]
        place_frame = hold_slice.start + pauses[4]

        trans = out_mano[work_side]["trans"].astype(np.float64)
        trans[hold_slice] += path - handle
        out_mano[work_side]["trans"] = trans.astype(mano_data[work_side]["trans"].dtype)

        # Cup pose per frame, in three rigid phases: bolted to the object in the cavity,
        # bolted to the wrist while carried, then bolted to the world once set down.
        # Each hand-off freezes the relative transform AT the hand-off frame, so the cup
        # is continuous across both without any blending.
        wrist_rot = Rotation.from_rotvec(out_mano[work_side]["rot"].astype(np.float64))
        wrist_pos = wrists[work_side][index] + (
            out_mano[work_side]["trans"].astype(np.float64)
            - mano_data[work_side]["trans"][index].astype(np.float64)
        )
        cup_rot, cup_pos = compose(object_rot, object_trans,
                                   Rotation.identity(len(index)), cup_canonical)
        cup_quat = cup_rot.as_quat()

        carried = slice(grasp_frame, place_frame)
        held_rot, held_pos = compose(
            wrist_rot[grasp_frame].inv(),
            -wrist_rot[grasp_frame].inv().apply(wrist_pos[grasp_frame]),
            cup_rot[grasp_frame], cup_pos[grasp_frame],
        )
        moved_rot, moved_pos = compose(
            wrist_rot[carried], wrist_pos[carried], held_rot, held_pos
        )
        cup_pos[carried], cup_quat[carried] = moved_pos, moved_rot.as_quat()
        cup_pos[place_frame:] = moved_pos[-1]
        cup_quat[place_frame:] = moved_rot[-1].as_quat()

        cup = {
            "pose": np.concatenate([cup_pos, cup_quat], axis=1).astype(np.float32),
            "urdf": str(cup_urdf),
            "hand": work_side,
            "grasp_frame": int(grasp_frame),
            "place_frame": int(place_frame),
            "canonical_pos": cup_canonical.astype(np.float32),
        }
        legs = np.linalg.norm(np.diff(route, axis=0), axis=1)
        print(f"[custom] errand    : {work_side} hand, {legs.sum() * 100:.0f} cm round trip "
              f"(handle ->{legs[0] * 100:5.0f} -> in front ->{legs[1] * 100:5.0f} -> cup "
              f"->{legs[2] * 100:5.0f} -> out ->{legs[3] * 100:5.0f} -> table "
              f"->{legs[4] * 100:5.0f} -> handle), all inside the "
              f"{hold_n / args.fps:.1f} s hold")
        print(f"[custom]             grabs at frame {grasp_frame} "
              f"({grasp_frame / args.fps:.2f} s), lets go at frame {place_frame} "
              f"({place_frame / args.fps:.2f} s), cup travels "
              f"{np.linalg.norm(cup_pos[-1] - cup_pos[0]) * 100:.0f} cm and is back "
              f"on the table before the door starts closing")

    elif hold_n > 0 and work_side != "none" and args.retreat_dist != 0.0:
        # No cup to fetch: the working hand just lets go and comes back, straight out
        # from the door surface.
        object_pose = np.concatenate([
            out_object[hold_slice.start, 4:7].astype(np.float64) / 1000.0,  # raw file is mm
            Rotation.from_rotvec(
                out_object[hold_slice.start, 1:4].astype(np.float64)
            ).as_quat(),  # scipy returns XYZW, as rollout_data_utils expects
        ])
        if args.retreat_dir is not None:
            direction = np.asarray(args.retreat_dir, dtype=np.float64)
            direction /= np.linalg.norm(direction)
            clearance = float("nan")
        else:
            direction, _, clearance = outward_direction(
                urdf, object_pose, float(obj_params[peak, 0]), wrists[work_side][peak],
                args.anchor_tau,
            )
        profile = retreat_profile(hold_n, int(round(args.retreat_sec * args.fps)))
        trans = out_mano[work_side]["trans"].astype(np.float64)
        trans[hold_slice] += args.retreat_dist * profile[:, None] * direction
        out_mano[work_side]["trans"] = trans.astype(mano_data[work_side]["trans"].dtype)
        print(f"[custom] retreat   : {work_side} hand {args.retreat_dist * 100:.0f} cm along "
              f"{np.round(direction, 3)} (surface clearance at the peak "
              f"{clearance * 100:.1f} cm -> {(clearance + args.retreat_dist) * 100:.1f} cm), "
              f"{args.retreat_sec:.1f} s out / "
              f"{(hold_n - 2 * round(args.retreat_sec * args.fps)) / args.fps:.1f} s away / "
              f"{args.retreat_sec:.1f} s back")

    # ---- report ----
    out_angle = angle[index]
    for name, seg in (("lead-in", lead), ("open", opening), ("hold", hold),
                      ("close", closing), ("tail", tail)):
        print(f"[custom]   {name:8}: {len(seg):4d} frames ({len(seg) / args.fps:5.2f} s)"
              + (f"  src {seg[0]}..{seg[-1]}" if len(seg) else ""))
    print(f"[custom] output    : {len(index)} frames ({len(index) / args.fps:.2f} s), "
          f"hinge {out_angle.min():.1f}..{out_angle.max():.1f} deg")
    # Consecutive frames that are neither the same nor adjacent in the source would be
    # a real jump; by construction there are none, so this is a cheap self-check.
    jumps = np.flatnonzero(np.abs(np.diff(index)) > 1)
    if len(jumps):
        print(f"[custom] WARNING  : {len(jumps)} non-adjacent frame joins at output "
              f"positions {jumps[:10].tolist()}")
    else:
        print("[custom] continuity: OK (every join is a consecutive source frame pair)")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{out_stem}.mano.npy", out_mano, allow_pickle=True)
    np.save(out_dir / f"{out_stem}.object.npy", out_object, allow_pickle=True)
    cup_file = out_dir / f"{out_stem}.cup.npy"
    if cup is not None:
        np.save(cup_file, cup, allow_pickle=True)
        print(f"[custom] wrote     : {cup_file} ({len(cup['pose'])} world poses)")
    elif cup_file.exists():
        # A stale cup from an earlier run would still be picked up by --cup and would
        # be indexed against a timeline that no longer exists.
        cup_file.unlink()
        print(f"[custom] removed   : stale {cup_file.name} (this run has no cup)")
    if args.copy_extras:
        for suffix in (".egocam.dist.npy", ".smplx.npy"):
            source = src_dir / f"{src_stem}{suffix}"
            if source.is_file():
                shutil.copy2(source, out_dir / f"{out_stem}{suffix}")
                print(f"[custom] copied    : {out_stem}{suffix} (NOT re-indexed)")
    print(f"[custom] wrote     : {out_dir}/{out_stem}.{{mano,object}}.npy")
    print()
    print("Visualize with:")
    print(
        f"    python visualize_human.py --object {args.object} "
        f"--traj_id {args.out_traj_id} \\\n"
        f"        --raw_root {out_root} \\\n"
        f"        --mano_dir {args.mano_dir} \\\n"
        + ("        --cup --show both --loop" if cup is not None
           else "        --show both --loop")
    )


if __name__ == "__main__":
    main()
