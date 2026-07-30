"""Kinematic Isaac Gym replay of a regrind retargeted hand-object trajectory.

Handles both single-hand and bimanual retargets:
  * single-hand npz keys: robot_pos / robot_quat / robot_joints / robot_keypoints
  * bimanual npz keys:     robot_{pos,quat,joints,keypoints}_{left,right}  (shared object_*)

Resolve a trajectory by ``--robot`` / ``--object`` / ``--traj_id`` (or point at a file
with ``--npz``) and play it back in an Isaac Gym viewer.

Trajectories are organized by object under the ObjDex repo::

    <data_root>/<object>/<object>_<traj_id>.npz            (single hand)
    <data_root>/<object>/<object>_<traj_id>_left.npz       (bimanual, per-hand files)
    <data_root>/<object>/<object>_<traj_id>_right.npz

e.g. ``ObjDexEnvs/assets/microwave/microwave_04_01_{left,right}.npz`` selected by
``--object microwave --traj_id 04_01`` (default ``--data_root`` = ``ObjDexEnvs/assets``).
Each bimanual file contains BOTH hands; when both per-hand files exist the left hand is
taken from the ``_left`` file and the right hand from the ``_right`` file. ``--traj_id``
matches the exact stem ``<object>_<traj_id>`` first, else any stem containing the id;
if omitted the newest file is used. Not found there -> old regrind layout is tried.
``.h5``-only trajectories are auto-converted to ``.npz`` (via the regrind conda env).

Conventions handled: npz quaternions are WXYZ (-> Isaac XYZW via q[[1,2,3,0]]); hand
DOF columns are remapped from URDF/Drake declaration order to Isaac DOF order by name.

Pure kinematic playback: gravity disabled, collisions filtered off, DOF drive NONE,
all actor root + DOF states overwritten every frame.

Examples:
    python visualize_retarget_npz.py --robot allegro --object scissors --traj_id 02_01 --loop
    python visualize_retarget_npz.py --robot allegro --object microwave --traj_id 04_01 --loop
    python visualize_retarget_npz.py --npz ../assets/microwave/microwave_04_01_right.npz
"""

import os
import re
import glob
import argparse
import subprocess

from isaacgym import gymapi, gymutil, gymtorch
import numpy as np
import torch


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REGRIND_ROOT = os.path.expanduser("~/ICRA_2026/regrind")
REGRIND_ASSETS = os.path.join(REGRIND_ROOT, "source", "regrind", "regrind", "assets")
DEFAULT_DATA_ROOT = os.path.join(REPO_ROOT, "assets")
REGRIND_DATA_ROOT = os.path.join(REGRIND_ROOT, "data", "retargeted_traj")
REGRIND_PYTHON = os.path.expanduser("~/miniforge3/envs/regrind/bin/python")
H5_TO_NPZ = os.path.join(REGRIND_ROOT, "scripts", "h5_to_npz.py")
SCRATCH = "/tmp/claude-1000/-home-david-ICRA-2026-ObjDexEnvs/31210cf3-a9ad-4b99-9a44-f2f5560f5ae2/scratchpad"

# robot alias -> (canonical folder, {"right": urdf_rel, "left": urdf_rel or None})
ROBOTS = {
    "allegro":     ("allegrohand", {"right": "allegro_hand/allegro_hand_right.urdf",
                                    "left":  "allegro_hand/allegro_hand_left.urdf"}),
    "allegrohand": ("allegrohand", {"right": "allegro_hand/allegro_hand_right.urdf",
                                    "left":  "allegro_hand/allegro_hand_left.urdf"}),
    "leap":        ("leaphand",    {"right": "leaphand_urdf/leap_hand_right.urdf",
                                    "left":  "leaphand_urdf/leap_hand_left.urdf"}),
    "leaphand":    ("leaphand",    {"right": "leaphand_urdf/leap_hand_right.urdf",
                                    "left":  "leaphand_urdf/leap_hand_left.urdf"}),
    "wuji":        ("wujihand",    {"right": "mjcf/free_wuji_right_hand_full_simplified_v1.urdf",
                                    "left":  None}),
    "wujihand":    ("wujihand",    {"right": "mjcf/free_wuji_right_hand_full_simplified_v1.urdf",
                                    "left":  None}),
}

# (robot_folder, object) -> object urdf (relative to REGRIND_ASSETS), scale-matched to
# the retarget so the visualized object size matches the npz. From regrind constants.
OBJECT_URDFS = {
    ("allegrohand", "scissors"): "scissors/scissors_2x.urdf",
    ("allegrohand", "screwdriver"): "screwdriver/screwdriver_1.5x.urdf",
    ("allegrohand", "box"): "box/box.urdf",
    ("allegrohand", "capsulemachine"): "capsulemachine/capsulemachine.urdf",
    ("allegrohand", "espressomachine"): "espressomachine/espressomachine.urdf",
    ("allegrohand", "ketchup"): "ketchup/ketchup.urdf",
    ("allegrohand", "laptop"): "laptop/laptop.urdf",
    ("allegrohand", "microwave"): "microwave/microwave.urdf",
    ("allegrohand", "mixer"): "mixer/mixer.urdf",
    ("allegrohand", "notebook"): "notebook/notebook.urdf",
    ("allegrohand", "waffleiron"): "waffleiron/waffleiron.urdf",
    ("leaphand", "scissors"): "scissors/scissors_2x.urdf",
    ("leaphand", "screwdriver"): "screwdriver/screwdriver_1.5x.urdf",
    ("leaphand", "microwave"): "microwave/microwave.urdf",
    ("wujihand", "scissors"): "scissors/scissors.urdf",
    ("wujihand", "screwdriver"): "screwdriver/screwdriver.urdf",
    ("wujihand", "microwave"): "microwave/microwave.urdf",
}

HAND_COLORS = {"right": (0.25, 0.55, 1.0), "left": (1.0, 0.55, 0.25), None: (0.6, 0.6, 0.65)}


def wxyz_to_xyzw(q):
    q = np.asarray(q)
    return q[..., [1, 2, 3, 0]]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot", type=str, default=None, help="allegro|leap|wuji")
    p.add_argument("--object", type=str, default=None, help="scissors|screwdriver|microwave|...")
    p.add_argument("--traj_id", type=str, default=None,
                   help="e.g. 04_01; matches <object>_<traj_id>[ _left|_right ]")
    p.add_argument("--data_root", type=str, default=DEFAULT_DATA_ROOT)
    p.add_argument("--assets_root", type=str, default=REGRIND_ASSETS)
    p.add_argument("--npz", type=str, default=None, help="explicit .npz/.h5 path (skips resolution)")
    p.add_argument("--object_urdf", type=str, default=None)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--loop", action="store_true")
    p.add_argument("--no_keypoints", action="store_true")
    p.add_argument("--draw_mano", action="store_true")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--max_frames", type=int, default=None)
    return p.parse_args()


def ensure_npz(path):
    """Return a .npz path; convert a .h5 via the regrind env if needed."""
    if path.endswith(".npz"):
        return path
    if not path.endswith(".h5"):
        raise ValueError(f"Unsupported trajectory file: {path}")
    sibling = os.path.splitext(path)[0] + ".npz"
    if os.path.isfile(sibling):
        return sibling
    out = sibling if os.access(os.path.dirname(path), os.W_OK) else \
        os.path.join(SCRATCH, os.path.basename(sibling))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print(f"[viz] converting {path} -> {out} (regrind env)")
    subprocess.run([REGRIND_PYTHON, H5_TO_NPZ, path, "--out", out], check=True)
    return out


def _pick_traj(files, object_name, traj_id):
    """From a file list choose the best match for traj_id (exact stem, else substring, else newest)."""
    if traj_id:
        exact_stem = f"{object_name}_{traj_id}"
        exact = [f for f in files if os.path.splitext(os.path.basename(f))[0] == exact_stem]
        cand = exact or [f for f in files if traj_id in os.path.splitext(os.path.basename(f))[0]]
    else:
        cand = list(files)
    if not cand:
        return None
    # prefer .npz over its .h5 twin, then newest mtime
    stems = {}
    for f in cand:
        stem = os.path.splitext(f)[0]
        if stem not in stems or f.endswith(".npz"):
            stems[stem] = f
    return max(stems.values(), key=os.path.getmtime)


def resolve_hand_urdfs(robot_key, assets_root):
    key = robot_key.lower()
    if key not in ROBOTS:
        raise SystemExit(f"Unknown --robot {robot_key!r}; choose from {sorted(ROBOTS)}")
    robot_folder, urdf_rel = ROBOTS[key]
    urdfs = {side: (os.path.join(assets_root, rel) if rel else None)
             for side, rel in urdf_rel.items()}
    return robot_folder, urdfs


def resolve_plan(args):
    """Return dict: object_urdf, object_npz, hands=[{side, urdf, npz, suffix}]."""
    # ---- explicit file ----
    if args.npz:
        if not args.robot:
            raise SystemExit("--npz also needs --robot (to pick hand URDFs).")
        robot_folder, urdfs = resolve_hand_urdfs(args.robot, args.assets_root)
        object_urdf = args.object_urdf
        if object_urdf is None:
            if not args.object:
                raise SystemExit("--npz needs --object (or --object_urdf) to pick the object URDF.")
            object_urdf = _object_urdf(robot_folder, args.object, args.assets_root)
        primary = ensure_npz(args.npz)
        return _plan_from_primary(primary, urdfs, object_urdf, args.object)

    if not (args.robot and args.object):
        raise SystemExit("Provide --npz (+ --robot/--object), or both --robot and --object.")
    robot_folder, urdfs = resolve_hand_urdfs(args.robot, args.assets_root)
    object_urdf = args.object_urdf or _object_urdf(robot_folder, args.object, args.assets_root)

    # ---- assets/<object>/<traj_id folder>/{*_left,*_right}.npz ----
    obj_dir = os.path.join(args.data_root, args.object)
    if os.path.isdir(obj_dir):
        traj_dir = _find_traj_dir(obj_dir, args.traj_id)
        print(f"[viz] object dir : {obj_dir}")
        print(f"[viz] traj dir   : {traj_dir}")
        plan = _plan_from_traj_dir(traj_dir, urdfs, object_urdf)
        if plan is not None:
            return plan
        raise SystemExit(f"No .npz/.h5 trajectory files in {traj_dir}")

    # ---- fallback: old regrind layout (objects not yet under assets/, e.g. scissors) ----
    print(f"[viz] {obj_dir} not found; falling back to regrind layout")
    for d in sorted(glob.glob(os.path.join(REGRIND_DATA_ROOT, robot_folder, args.object + "*"))):
        if not os.path.isdir(d):
            continue
        files = glob.glob(os.path.join(d, "**", "*.npz"), recursive=True) + \
            glob.glob(os.path.join(d, "**", "*.h5"), recursive=True)
        primary = _pick_traj(files, args.object, args.traj_id)
        if primary:
            print(f"[viz] resolved trajectory: {primary}")
            return _plan_from_primary(ensure_npz(primary), urdfs, object_urdf, args.object)
    raise SystemExit(f"No trajectory found for object={args.object!r} traj_id={args.traj_id!r} "
                     f"under {args.data_root} or {REGRIND_DATA_ROOT}")


def _find_traj_dir(obj_dir, traj_id):
    """Pick the per-trajectory subfolder of obj_dir for traj_id (e.g. 04_01 -> s04_01)."""
    subdirs = sorted(d for d in glob.glob(os.path.join(obj_dir, "*")) if os.path.isdir(d))
    if not traj_id:
        if not subdirs:
            return obj_dir  # npz sitting directly in the object folder
        newest = max(subdirs, key=os.path.getmtime)
        print(f"[viz] no --traj_id; using newest traj folder {os.path.basename(newest)}")
        return newest
    names = {os.path.basename(d): d for d in subdirs}
    for cand in (traj_id, f"s{traj_id}"):          # exact, then s-prefixed
        if cand in names:
            return names[cand]
    loose = [d for n, d in names.items() if traj_id in n]   # then any folder containing the id
    if len(loose) == 1:
        return loose[0]
    if len(loose) > 1:
        pick = max(loose, key=os.path.getmtime)
        print(f"[viz] multiple traj folders match {traj_id!r} "
              f"({[os.path.basename(d) for d in loose]}); using {os.path.basename(pick)}")
        return pick
    # nothing matched: if npz live directly in obj_dir, allow that; else error with options
    if glob.glob(os.path.join(obj_dir, "*.npz")) or glob.glob(os.path.join(obj_dir, "*.h5")):
        return obj_dir
    raise SystemExit(f"No trajectory folder for --traj_id {traj_id!r} in {obj_dir}. "
                     f"Available: {sorted(names)}")


def _plan_from_traj_dir(traj_dir, urdfs, object_urdf):
    """Build the hand list from *_left / *_right files inside a trajectory folder."""
    def _side_file(side):
        hits = sorted(glob.glob(os.path.join(traj_dir, f"*_{side}.npz")) +
                      glob.glob(os.path.join(traj_dir, f"*_{side}.h5")))
        return ensure_npz(max(hits, key=os.path.getmtime)) if hits else None

    hands, object_npz = [], None
    for side in ("left", "right"):
        f = _side_file(side)
        if f is None:
            continue
        keys = set(np.load(f, allow_pickle=True).files)
        # a per-hand file may use the bimanual suffix or the plain single-hand schema
        if f"robot_joints_{side}" in keys:
            suffix = f"_{side}"
        elif "robot_joints" in keys:
            suffix = ""
        else:
            print(f"[viz] WARN: {os.path.basename(f)} has no {side}-hand joints; skipping")
            continue
        if urdfs.get(side) is None:
            raise SystemExit(f"Found {side}-hand data but no {side} hand URDF for this robot.")
        hands.append({"side": side, "urdf": urdfs[side], "npz": f, "suffix": suffix})
        if object_npz is None and "object_pos" in keys:
            object_npz = f

    if hands:
        for h in hands:
            print(f"[viz] {h['side']:5} <- {os.path.basename(h['npz'])}")
        return {"object_urdf": object_urdf, "object_npz": object_npz or hands[0]["npz"],
                "hands": hands}

    # no *_left/*_right files -> fall back to any single trajectory file in the folder
    files = glob.glob(os.path.join(traj_dir, "*.npz")) + glob.glob(os.path.join(traj_dir, "*.h5"))
    if not files:
        return None
    primary = max(files, key=os.path.getmtime)
    print(f"[viz] resolved trajectory: {primary}")
    return _plan_from_primary(ensure_npz(primary), urdfs, object_urdf, None)


def _object_urdf(robot_folder, object_name, assets_root):
    rel = OBJECT_URDFS.get((robot_folder, object_name))
    if rel is None:
        raise SystemExit(f"No object URDF mapping for ({robot_folder}, {object_name}); "
                         f"pass --object_urdf explicitly.")
    return os.path.join(assets_root, rel)


def _plan_from_primary(primary_npz, urdfs, object_urdf, object_name):
    """Detect single vs bimanual from the primary npz and assemble the hand list."""
    keys = set(np.load(primary_npz, allow_pickle=True).files)
    folder = os.path.dirname(primary_npz)
    stem = os.path.splitext(os.path.basename(primary_npz))[0]

    if "robot_joints" in keys:  # single-hand schema -> assume right hand
        urdf = urdfs.get("right") or next(u for u in urdfs.values() if u)
        return {"object_urdf": object_urdf, "object_npz": primary_npz,
                "hands": [{"side": "right", "urdf": urdf, "npz": primary_npz, "suffix": ""}]}

    # bimanual schema: robot_joints_{left,right}. Each per-hand file may carry ONLY its
    # own hand (e.g. microwave_04_01_left.npz has just robot_*_left) or both hands. So for
    # each side, pick the source that actually contains that hand: prefer the sibling
    # <base>_<side> file, else fall back to the primary file if it has that hand.
    base = re.sub(r"_(left|right)$", "", stem)  # strip per-hand suffix to find siblings

    def _side_source(side):
        for cand in (os.path.join(folder, f"{base}_{side}.npz"),
                     os.path.join(folder, f"{base}_{side}.h5")):
            if os.path.isfile(cand):
                c = ensure_npz(cand)
                if f"robot_joints_{side}" in set(np.load(c, allow_pickle=True).files):
                    return c
        if f"robot_joints_{side}" in keys:
            return primary_npz
        return None

    hands = []
    for side in ("left", "right"):
        src = _side_source(side)
        if src is None:
            continue
        if urdfs.get(side) is None:
            raise SystemExit(f"Found {side}-hand data but no {side} hand URDF for this robot.")
        hands.append({"side": side, "urdf": urdfs[side], "npz": src, "suffix": f"_{side}"})
    if not hands:
        raise SystemExit(f"npz {primary_npz} has neither robot_joints nor robot_joints_left/right; "
                         f"keys={sorted(keys)}")
    # object comes from any file that has object_pos (primary always does)
    return {"object_urdf": object_urdf, "object_npz": primary_npz, "hands": hands}


def urdf_actuated_joint_order(urdf_path):
    """Non-fixed joint names in URDF declaration order (== Drake position order)."""
    txt = open(urdf_path).read()
    names = []
    for m in re.finditer(r'<joint\b[^>]*\bname="([^"]+)"[^>]*\btype="([^"]+)"', txt):
        if m.group(2).strip() != "fixed":
            names.append(m.group(1))
    return names


def build_dof_perm(hand_dof_names, hand_urdf, n_cols):
    drake_names = urdf_actuated_joint_order(hand_urdf)
    if len(drake_names) == n_cols and set(drake_names) == set(hand_dof_names):
        return [drake_names.index(nm) for nm in hand_dof_names]
    print(f"[viz] WARN: DOF name-match failed for {os.path.basename(hand_urdf)} "
          f"(urdf {len(drake_names)} vs npz {n_cols}); using identity order.")
    return list(range(n_cols))


def load_asset(gym, sim, urdf_path, fix_base):
    opts = gymapi.AssetOptions()
    opts.fix_base_link = fix_base
    opts.disable_gravity = True
    opts.collapse_fixed_joints = False
    opts.use_mesh_materials = True
    opts.default_dof_drive_mode = int(gymapi.DOF_MODE_NONE)
    opts.override_com = True
    opts.override_inertia = True
    asset = gym.load_asset(sim, os.path.dirname(urdf_path), os.path.basename(urdf_path), opts)
    if asset is None:
        raise RuntimeError(f"Failed to load asset: {urdf_path}")
    return asset


def load_hand_arrays(hand):
    """Load per-hand pos/quat(xyzw)/joints/keypoints/mano from its npz + suffix."""
    d = np.load(ensure_npz(hand["npz"]), allow_pickle=True)
    s = hand["suffix"]
    out = {
        "pos": d[f"robot_pos{s}"].astype(np.float32),
        "quat": wxyz_to_xyzw(d[f"robot_quat{s}"]).astype(np.float32),
        "joints": d[f"robot_joints{s}"].astype(np.float32),
        "keypoints": d[f"robot_keypoints{s}"].astype(np.float32) if f"robot_keypoints{s}" in d.files else None,
        "mano": d[f"mano_joint_coords{s}"].astype(np.float32) if f"mano_joint_coords{s}" in d.files else None,
    }
    return out


def main():
    args = parse_args()
    plan = resolve_plan(args)
    print(f"[viz] object_urdf : {plan['object_urdf']}")
    for h in plan["hands"]:
        print(f"[viz] hand[{h['side']}] urdf={os.path.basename(h['urdf'])} npz={os.path.basename(h['npz'])}")

    # ---- load object arrays ----
    od = np.load(ensure_npz(plan["object_npz"]), allow_pickle=True)
    object_pos = od["object_pos"].astype(np.float32)
    object_quat = wxyz_to_xyzw(od["object_quat"]).astype(np.float32)
    has_obj_joint = "object_joint" in od.files and np.asarray(od["object_joint"]).ndim >= 1
    object_joint = np.asarray(od["object_joint"]).astype(np.float32) if has_obj_joint else None

    # ---- load hand arrays ----
    for h in plan["hands"]:
        h["arr"] = load_hand_arrays(h)

    T = min([object_pos.shape[0]] + [h["arr"]["pos"].shape[0] for h in plan["hands"]])
    if args.max_frames is not None:
        T = min(T, args.max_frames)
    print(f"[viz] {T} frames | hands={[h['side'] for h in plan['hands']]} | object articulated: {has_obj_joint}")

    # ---- sim ----
    gym = gymapi.acquire_gym()
    sp = gymapi.SimParams()
    sp.dt = 1.0 / 60.0
    sp.substeps = 1
    sp.up_axis = gymapi.UP_AXIS_Z
    sp.gravity = gymapi.Vec3(0.0, 0.0, 0.0)
    sp.use_gpu_pipeline = False
    sp.physx.solver_type = 1
    sp.physx.num_position_iterations = 4
    sp.physx.num_velocity_iterations = 0
    sp.physx.use_gpu = True
    sim = gym.create_sim(0, 0, gymapi.SIM_PHYSX, sp)
    if sim is None:
        raise RuntimeError("Failed to create sim")
    plane = gymapi.PlaneParams()
    plane.normal = gymapi.Vec3(0.0, 0.0, 1.0)
    gym.add_ground(sim, plane)

    # ---- assets ----
    asset_cache = {}
    for h in plan["hands"]:
        if h["urdf"] not in asset_cache:
            asset_cache[h["urdf"]] = load_asset(gym, sim, h["urdf"], fix_base=False)
        h["asset"] = asset_cache[h["urdf"]]
        h["n_dof"] = gym.get_asset_dof_count(h["asset"])
        dof_names = gym.get_asset_dof_names(h["asset"])
        if h["n_dof"] != h["arr"]["joints"].shape[1]:
            raise RuntimeError(f"{h['side']} hand DOF mismatch: asset {h['n_dof']} vs "
                               f"npz {h['arr']['joints'].shape[1]}")
        perm = build_dof_perm(dof_names, h["urdf"], h["n_dof"])
        h["arr"]["joints"] = h["arr"]["joints"][:, perm]
    obj_asset = load_asset(gym, sim, plan["object_urdf"], fix_base=False)
    n_obj_dof = gym.get_asset_dof_count(obj_asset)

    # ---- env + actors (hands first, then object) ----
    spacing = 1.0
    env = gym.create_env(sim, gymapi.Vec3(-spacing, -spacing, 0.0),
                         gymapi.Vec3(spacing, spacing, spacing), 1)
    start = gymapi.Transform()
    start.p = gymapi.Vec3(0, 0, 0)
    start.r = gymapi.Quat(0, 0, 0, 1)

    dof_cursor = 0
    for i, h in enumerate(plan["hands"]):
        h["actor"] = gym.create_actor(env, h["asset"], start, f"hand_{h['side']}", 0, 1, i)
        h["root_idx"] = i
        h["dof_slice"] = slice(dof_cursor, dof_cursor + h["n_dof"])
        dof_cursor += h["n_dof"]
        props = gym.get_actor_dof_properties(env, h["actor"])
        if len(props) > 0:
            props["driveMode"][:] = gymapi.DOF_MODE_NONE
            props["stiffness"][:] = 0.0
            props["damping"][:] = 0.0
            gym.set_actor_dof_properties(env, h["actor"], props)

    obj_actor = gym.create_actor(env, obj_asset, start, "object", 0, 1, len(plan["hands"]))
    obj_root_idx = len(plan["hands"])
    obj_dof_slice = slice(dof_cursor, dof_cursor + n_obj_dof)
    if n_obj_dof > 0:
        props = gym.get_actor_dof_properties(env, obj_actor)
        props["driveMode"][:] = gymapi.DOF_MODE_NONE
        props["stiffness"][:] = 0.0
        props["damping"][:] = 0.0
        gym.set_actor_dof_properties(env, obj_actor, props)
    obj_rb = gym.get_actor_rigid_body_count(env, obj_actor)
    if obj_rb > 0:
        gym.set_rigid_body_color(env, obj_actor, 0, gymapi.MESH_VISUAL, gymapi.Vec3(0.4, 0.8, 1.0))
    if obj_rb > 1:
        gym.set_rigid_body_color(env, obj_actor, 1, gymapi.MESH_VISUAL, gymapi.Vec3(1.0, 0.6, 1.0))

    gym.prepare_sim(sim)
    root_state = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
    dof_state = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim))
    gym.refresh_actor_root_state_tensor(sim)
    gym.refresh_dof_state_tensor(sim)

    # ---- viewer ----
    viewer = None
    if not args.headless:
        viewer = gym.create_viewer(sim, gymapi.CameraProperties())
        if viewer is None:
            raise RuntimeError("Failed to create viewer")
        # Frame the whole scene (object + every hand at frame 0) so all hands are visible,
        # not just the object. Hands can start ~1.5 m apart while approaching the object.
        pts = np.stack([object_pos[0]] + [h["arr"]["pos"][0] for h in plan["hands"]], axis=0)
        center = pts.mean(axis=0)
        extent = float(np.linalg.norm(pts - center, axis=1).max())
        dist = max(extent * 2.2, 0.6) + 0.6
        for h in plan["hands"]:
            print(f"[viz] {h['side']} hand frame0 base pos: {np.round(h['arr']['pos'][0], 3)}")
        # Same default viewpoint as visualize_wrist_retarget.py (captured on
        # microwave 04_01), both relative to the scene center. Override with
        # VIS_CAM_OFFSET="dx,dy,dz" / VIS_CAM_TARGET="dx,dy,dz".
        cam_offset = np.array([-0.272, 0.705, 0.597])
        override = os.environ.get("VIS_CAM_OFFSET")
        if override:
            cam_offset = np.array([float(v) for v in override.split(",")])
        tgt_offset = np.array([-0.266, -0.072, 0.028])
        t_override = os.environ.get("VIS_CAM_TARGET")
        if t_override:
            tgt_offset = np.array([float(v) for v in t_override.split(",")])
        cam = center + cam_offset
        tgt = center + tgt_offset
        gym.viewer_camera_look_at(viewer, None,
                                  gymapi.Vec3(*[float(v) for v in cam]),
                                  gymapi.Vec3(*[float(v) for v in tgt]))

    def set_frame(t):
        for h in plan["hands"]:
            a = h["arr"]
            root_state[h["root_idx"], 0:3] = torch.from_numpy(a["pos"][t])
            root_state[h["root_idx"], 3:7] = torch.from_numpy(a["quat"][t])
            root_state[h["root_idx"], 7:13] = 0.0
            dof_state[h["dof_slice"], 0] = torch.from_numpy(a["joints"][t])
            dof_state[h["dof_slice"], 1] = 0.0
        root_state[obj_root_idx, 0:3] = torch.from_numpy(object_pos[t])
        root_state[obj_root_idx, 3:7] = torch.from_numpy(object_quat[t])
        root_state[obj_root_idx, 7:13] = 0.0
        if n_obj_dof > 0 and object_joint is not None:
            dof_state[obj_dof_slice, 0] = float(object_joint[t])
            dof_state[obj_dof_slice, 1] = 0.0
        gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(root_state))
        gym.set_dof_state_tensor(sim, gymtorch.unwrap_tensor(dof_state))

    def draw_spheres(t):
        if viewer is None:
            return
        gym.clear_lines(viewer)
        for h in plan["hands"]:
            if (not args.no_keypoints) and h["arr"]["keypoints"] is not None:
                _draw_points(gym, viewer, env, h["arr"]["keypoints"][t], (0.1, 1.0, 0.1), 0.006)
            if args.draw_mano and h["arr"]["mano"] is not None:
                _draw_points(gym, viewer, env, h["arr"]["mano"][t], (1.0, 0.3, 0.3), 0.006)

    frame = 0
    print("[viz] playing. Close the viewer window (or Ctrl-C) to stop.")
    while True:
        if viewer is not None and gym.query_viewer_has_closed(viewer):
            break
        set_frame(frame)
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        gym.refresh_actor_root_state_tensor(sim)
        gym.refresh_dof_state_tensor(sim)
        if viewer is not None:
            gym.step_graphics(sim)
            draw_spheres(frame)
            gym.draw_viewer(viewer, sim, True)
            gym.sync_frame_time(sim)
        frame += 1
        if frame >= T:
            if args.loop:
                frame = 0
            else:
                break
        if args.headless and frame >= min(T, 5):
            print("[viz] headless sanity run OK (5 frames stepped).")
            break

    if viewer is not None:
        gym.destroy_viewer(viewer)
    gym.destroy_sim(sim)
    print("[viz] done.")


def _draw_points(gym, viewer, env, pts, color, r):
    geom = gymutil.WireframeSphereGeometry(r, 6, 6, gymapi.Transform(), color=color)
    for p in pts:
        tf = gymapi.Transform()
        tf.p = gymapi.Vec3(float(p[0]), float(p[1]), float(p[2]))
        gymutil.draw_lines(geom, gym, viewer, env, tf)


if __name__ == "__main__":
    main()
