"""Export per-finger kinematic structure tokens for robot-conditioned training.

The wrist+contact prior (``tasks/train_wrist_retarget.py``) predicts targets
that are supervised by a specific robot hand, but the network never sees the
hand itself. These tokens make the embodiment an explicit input: one token per
finger (plus one palm token) per hand, built purely from the URDF, so the same
extractor covers every hand we retarget to (Allegro now, Shadow next).

What a finger token encodes — chosen because it is what the retargeted wrist
pose and the object-point contact map causally depend on (kinematic reach and
coarse thickness, not detailed surface):

* the finger's revolute-joint pivots and fingertip, in the wrist frame, at
  three URDF-defined keyposes (fractions 0 / 0.5 / 1 of every joint's limit
  range) — link lengths, joint placement and the reachable workspace;
* joint count, straight-chain length;
* thickness radius (median distance of the finger's collision surface to the
  joint-pivot polyline) and tip radius — the only surface information that
  survives into the contact-distance targets.

Token layout (width 60, all length-like features pre-scaled network-ready):

  [ 0:54]  6 keypoint slots x 3 keyposes x xyz (wrist frame, m x POS_SCALE);
           slots are the revolute pivots root->tip then the fingertip, padded
           by repeating the fingertip
  [54]     joint count x CNT_SCALE
  [55]     straight chain length (m) x LEN_SCALE
  [56]     thickness radius (m) x RAD_SCALE
  [57]     tip radius (m) x RAD_SCALE
  [58]     side flag: left = -1, right = +1
  [59]     palm flag: finger = 0, palm = 1

The palm token reuses the keypoint slots for the root-link collision AABB in
the wrist frame (centroid, per-axis face centers, min/max corners), identical
across keyposes.

Output: ``results/robot_tokens/<robot>.npz`` with ``tokens`` (K, 60) float32
(K = 2 hands x (n_fingers + 1), left hand first, fingers ordered by chain-root
joint name, palm token last per hand) plus raw keypoints and a ``meta`` JSON
string (scales, keypose fractions, per-token names, URDF paths).

Run (objdex env):
    python export_robot_structure_tokens.py --robot allegro
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from rollout_data_utils import load_collision_meshes, origin_matrix

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "dexteroushandenvs/results/robot_tokens"

ROBOTS = {
    "allegro": {
        # Same URDFs the retarget GT export FKs (identical hand subtrees).
        "right": REPO / "assets/urdf/xarm6_allegro/xarm6/xarm6_allegro_right.urdf",
        "left": REPO / "assets/urdf/xarm6_allegro/xarm6/xarm6_allegro_left.urdf",
        "root_link": "base_link",
        "wrist_link": "wrist",
    },
    "shadow": {
        # Rooted at the palm: WRJ1/WRJ2 (forearm->wrist->palm) are excluded so
        # finger chains stay <= MAX_SLOTS and wrist articulation is absorbed
        # into the predicted base pose, mirroring the Allegro convention.
        # NOTE: the wrist frame here (= palm frame) must match whatever frame
        # the Shadow GT export uses for wrist_cano — re-extract (seconds) if
        # that export settles on a different link/offset.
        "right": REPO / "assets/urdf/shadow_hand/shadow_hand_right.urdf",
        "left": REPO / "assets/urdf/shadow_hand/shadow_hand_left.urdf",
        "root_link": "palm",
        "wrist_link": "palm",
    },
    "paxini": {
        # PaXini DexH13 (4 fingers x 4 DOF, no pinky). Link names carry the
        # side prefix, hence the ``{side}`` placeholders. Rooted at the palm
        # (base_link/hand_link are fixed frames above it) so the token frame is
        # the palm link; the GT export must place wrist_cano in the same link.
        # Each finger carries fixed tactile-pad leaves besides ``*_tip``; the
        # chain dedupe below keeps one chain per finger (the ``_tip`` leaf).
        "right": REPO / "assets/urdf/xarm6_paxini/paxini/dexh13_hand_right_description.urdf",
        "left": REPO / "assets/urdf/xarm6_paxini/paxini/dexh13_hand_left_description.urdf",
        "root_link": "{side}_palm_link",
        "wrist_link": "{side}_palm_link",
        "tip_suffix": "_tip",
    },
    "xhand": {
        # XHand: 5 fingers, 12 DOF (thumb/index 3, mid/ring/pinky 2). Root =
        # palm = ``{side}_hand_link`` (also the URDF root / retarget base).
        # Fixed ``*back_link`` cosmetic leaves are collapsed by dedupe_chains.
        "right": REPO / "assets/urdf/xhand/xhand_right_hand.urdf",
        "left": REPO / "assets/urdf/xhand/xhand_left_hand.urdf",
        "root_link": "{side}_hand_link",
        "wrist_link": "{side}_hand_link",
        "tip_suffix": "_tip",
    },
}

KEYPOSE_FRACTIONS = (0.0, 0.5, 1.0)
MAX_SLOTS = 6            # keypoints per finger (pivots + tip, tip-padded)
TOKEN_WIDTH = MAX_SLOTS * 3 * len(KEYPOSE_FRACTIONS) + 4 + 2
POS_SCALE = 5.0          # m -> ~unit for 20cm-scale hands
LEN_SCALE = 5.0
RAD_SCALE = 20.0
CNT_SCALE = 0.25
SURFACE_SAMPLES_PER_LINK = 256
SAMPLE_SEED = 314159


class HandTree:
    """Kinematic subtree of a URDF below ``root_link`` (numpy FK)."""

    def __init__(self, urdf_path: Path, root_link: str):
        root = ET.parse(urdf_path).getroot()
        children: dict[str, list] = {}
        for joint in root.findall("joint"):
            joint_type = joint.get("type")
            if joint_type not in ("fixed", "revolute", "continuous"):
                continue
            if joint.find("mimic") is not None:
                raise NotImplementedError(
                    f"{urdf_path.name}: mimic joint {joint.get('name')!r} — "
                    "extend HandTree before using this hand"
                )
            axis = None
            limits = (0.0, 0.0)
            if joint_type != "fixed":
                axis_node = joint.find("axis")
                axis = (
                    np.fromstring(axis_node.get("xyz"), sep=" ", dtype=np.float64)
                    if axis_node is not None
                    else np.array([1.0, 0.0, 0.0])
                )
                limit = joint.find("limit")
                if limit is None or limit.get("lower") is None:
                    raise ValueError(
                        f"{urdf_path.name}: joint {joint.get('name')!r} has no limits"
                    )
                limits = (float(limit.get("lower")), float(limit.get("upper")))
            children.setdefault(joint.find("parent").get("link"), []).append(
                {
                    "name": joint.get("name"),
                    "child": joint.find("child").get("link"),
                    "origin": origin_matrix(joint.find("origin")),
                    "axis": axis,
                    "limits": limits,
                }
            )
        # Breadth-first edge order: parents always precede children.
        self.edges = []
        self.children = children
        queue = [root_link]
        while queue:
            parent = queue.pop(0)
            for edge in children.get(parent, []):
                self.edges.append((parent, edge))
                queue.append(edge["child"])
        if not self.edges:
            raise RuntimeError(f"No subtree below {root_link!r} in {urdf_path}")
        self.root_link = root_link

    def link_poses(self, fractions: dict[str, float]) -> dict[str, np.ndarray]:
        """Joint-name -> limit fraction (default 0) => link -> (4,4) pose."""
        poses = {self.root_link: np.eye(4)}
        for parent, edge in self.edges:
            local = poses[parent] @ edge["origin"]
            if edge["axis"] is not None:
                lower, upper = edge["limits"]
                angle = lower + fractions.get(edge["name"], 0.0) * (upper - lower)
                spin = np.eye(4)
                spin[:3, :3] = Rotation.from_rotvec(angle * edge["axis"]).as_matrix()
                local = local @ spin
            poses[edge["child"]] = local
        return poses

    def finger_chains(self, tip_suffix: str | None = None) -> list[dict]:
        """Leaf paths that articulate: revolute edges root->leaf + leaf link."""
        parents = {}
        for parent, edge in self.edges:
            parents[edge["child"]] = (parent, edge)
        leaves = [
            link
            for link in parents
            if link not in {p for p, _ in self.edges}
        ]
        chains = []
        for leaf in sorted(leaves):
            path = []
            link = leaf
            while link != self.root_link:
                parent, edge = parents[link]
                path.append(edge)
                link = parent
            path.reverse()
            revolute = [edge for edge in path if edge["axis"] is not None]
            if revolute:
                chains.append({"leaf": leaf, "edges": path, "revolute": revolute})
        chains = dedupe_chains(chains, tip_suffix)
        chains.sort(key=lambda chain: chain["revolute"][0]["name"])
        return chains


def dedupe_chains(chains: list[dict], tip_suffix: str | None) -> list[dict]:
    """One chain per articulated finger.

    Hands with fixed sensor/pad links hanging off intermediate phalanges
    (PaXini tactile pads) yield several leaves per finger. A chain whose
    revolute-joint sequence is a strict prefix of another's is a side branch
    and is dropped; among chains sharing the full joint sequence the leaf
    ending in ``tip_suffix`` wins (else the first in sorted-leaf order).
    Hands whose only leaves are fingertips (Allegro, Shadow) pass through
    unchanged.
    """
    def joints(chain: dict) -> tuple:
        return tuple(edge["name"] for edge in chain["revolute"])

    kept: dict[tuple, dict] = {}
    for chain in chains:
        key = joints(chain)
        current = kept.get(key)
        prefer = current is None or (
            tip_suffix is not None
            and chain["leaf"].endswith(tip_suffix)
            and not current["leaf"].endswith(tip_suffix)
        )
        if prefer:
            kept[key] = chain
    result = []
    for key, chain in kept.items():
        is_prefix = any(
            other != key and other[: len(key)] == key for other in kept
        )
        if not is_prefix:
            result.append(chain)
    return result


def chain_keypoints(
    tree: HandTree, chain: dict, wrist_inv: np.ndarray, fraction: float
) -> np.ndarray:
    """Revolute pivots + fingertip in the wrist frame, (n_joints+1, 3)."""
    poses = tree.link_poses(
        {edge["name"]: fraction for edge in chain["revolute"]}
    )
    points = []
    for edge in chain["revolute"]:
        parent = next(p for p, e in tree.edges if e is edge)
        pivot = poses[parent] @ edge["origin"]
        points.append(pivot[:3, 3])
    points.append(poses[chain["leaf"]][:3, 3])
    points = np.stack(points)
    return (wrist_inv[:3, :3] @ points.T + wrist_inv[:3, 3:4]).T


def pad_slots(points: np.ndarray) -> np.ndarray:
    """(n,3) -> (MAX_SLOTS,3), tip-padded so padding stays smooth."""
    if len(points) > MAX_SLOTS:
        raise ValueError(f"Finger has {len(points)} keypoints > {MAX_SLOTS} slots")
    return np.concatenate(
        [points, np.repeat(points[-1:], MAX_SLOTS - len(points), axis=0)]
    )


def polyline_distance(samples: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Distance of each sample point to the joint-pivot polyline."""
    best = np.full(len(samples), np.inf)
    for start, end in zip(vertices[:-1], vertices[1:]):
        segment = end - start
        length_sq = float(segment @ segment)
        if length_sq < 1e-12:
            distance = np.linalg.norm(samples - start, axis=1)
        else:
            t = np.clip((samples - start) @ segment / length_sq, 0.0, 1.0)
            distance = np.linalg.norm(samples - (start + t[:, None] * segment), axis=1)
        best = np.minimum(best, distance)
    return best


def sample_link_surface(
    meshes: dict[str, trimesh.Trimesh],
    links: list[str],
    poses: dict[str, np.ndarray],
    wrist_inv: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Surface samples of the given links, transformed to the wrist frame."""
    points = []
    for link in links:
        mesh = meshes.get(link)
        if mesh is None:
            continue
        sampled, _ = trimesh.sample.sample_surface(
            mesh, SURFACE_SAMPLES_PER_LINK, seed=rng
        )
        transform = wrist_inv @ poses[link]
        points.append(
            (transform[:3, :3] @ np.asarray(sampled, dtype=np.float64).T).T
            + transform[:3, 3]
        )
    if not points:
        return np.zeros((0, 3))
    return np.concatenate(points)


def hand_tokens(urdf_path: Path, config: dict, side: str) -> tuple[np.ndarray, list[str], dict]:
    # Link names may carry the hand side (PaXini: right_palm_link/left_palm_link).
    config = dict(
        config,
        root_link=config["root_link"].format(side=side),
        wrist_link=config["wrist_link"].format(side=side),
    )
    tree = HandTree(urdf_path, config["root_link"])
    zero_poses = tree.link_poses({})
    if config["wrist_link"] not in zero_poses:
        raise KeyError(f"{urdf_path.name}: no link {config['wrist_link']!r}")
    wrist_inv = np.linalg.inv(zero_poses[config["wrist_link"]])
    chains = tree.finger_chains(config.get("tip_suffix"))
    if not chains:
        raise RuntimeError(f"{urdf_path.name}: no articulated finger chains")
    chain_links = {
        link
        for chain in chains
        for link in [edge["child"] for edge in chain["edges"]]
    }
    meshes = load_collision_meshes(
        urdf_path, lambda name: name in chain_links or name == config["root_link"]
    )
    rng = np.random.default_rng(SAMPLE_SEED)
    side_flag = -1.0 if side == "left" else 1.0

    tokens, names, raw = [], [], {}
    for chain in chains:
        keypoints = np.stack(
            [chain_keypoints(tree, chain, wrist_inv, f) for f in KEYPOSE_FRACTIONS]
        )  # (n_keyposes, n_joints+1, 3)
        straight = keypoints[0]
        chain_length = float(
            np.linalg.norm(np.diff(straight, axis=0), axis=1).sum()
        )
        # Thickness: collision surface of the moving links vs the straight
        # pivot polyline; tip radius from the leaf link alone.
        link_names = [edge["child"] for edge in chain["edges"]]
        samples = sample_link_surface(
            meshes, link_names, tree.link_poses({}), wrist_inv, rng
        )
        thickness = (
            float(np.median(polyline_distance(samples, straight)))
            if len(samples)
            else 0.0
        )
        tip_samples = sample_link_surface(
            meshes, [chain["leaf"]], tree.link_poses({}), wrist_inv, rng
        )
        tip_radius = (
            float(
                np.mean(
                    np.linalg.norm(tip_samples - tip_samples.mean(axis=0), axis=1)
                )
            )
            if len(tip_samples)
            else thickness
        )
        padded = np.stack([pad_slots(k) for k in keypoints])  # (3, MAX_SLOTS, 3)
        tokens.append(
            np.concatenate(
                [
                    padded.reshape(-1) * POS_SCALE,
                    [
                        len(chain["revolute"]) * CNT_SCALE,
                        chain_length * LEN_SCALE,
                        thickness * RAD_SCALE,
                        tip_radius * RAD_SCALE,
                        side_flag,
                        0.0,
                    ],
                ]
            )
        )
        names.append(f"{side}:{chain['leaf']}")
        raw[f"{side}:{chain['leaf']}"] = keypoints

    # Palm token: root-link collision AABB in the wrist frame.
    palm_samples = sample_link_surface(
        meshes, [config["root_link"]], zero_poses, wrist_inv, rng
    )
    if not len(palm_samples):
        raise RuntimeError(f"{urdf_path.name}: root link has no collision geometry")
    low, high = palm_samples.min(axis=0), palm_samples.max(axis=0)
    center = 0.5 * (low + high)
    half = 0.5 * (high - low)
    box_points = np.stack(
        [
            center,
            center + [half[0], 0.0, 0.0],
            center + [0.0, half[1], 0.0],
            center + [0.0, 0.0, half[2]],
            low,
            high,
        ]
    )
    palm_radius = float(
        np.mean(np.linalg.norm(palm_samples - palm_samples.mean(axis=0), axis=1))
    )
    tokens.append(
        np.concatenate(
            [
                np.tile(box_points, (len(KEYPOSE_FRACTIONS), 1)).reshape(-1) * POS_SCALE,
                [
                    0.0,
                    float(np.linalg.norm(high - low)) * LEN_SCALE,
                    palm_radius * RAD_SCALE,
                    palm_radius * RAD_SCALE,
                    side_flag,
                    1.0,
                ],
            ]
        )
    )
    names.append(f"{side}:palm")
    raw[f"{side}:palm"] = box_points[None].repeat(len(KEYPOSE_FRACTIONS), axis=0)

    stacked = np.stack(tokens).astype(np.float32)
    if stacked.shape[1] != TOKEN_WIDTH:
        raise AssertionError(f"token width {stacked.shape[1]} != {TOKEN_WIDTH}")
    return stacked, names, raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot", default="allegro", choices=sorted(ROBOTS))
    args = parser.parse_args()
    config = ROBOTS[args.robot]

    all_tokens, all_names, raw_arrays = [], [], {}
    for side in ("left", "right"):
        tokens, names, raw = hand_tokens(config[side], config, side)
        all_tokens.append(tokens)
        all_names.extend(names)
        for key, value in raw.items():
            raw_arrays[f"raw_{key.replace(':', '_')}"] = value
        print(f"[tokens] {args.robot} {side}: {len(names)} tokens "
              f"({', '.join(n.split(':')[1] for n in names)})")

    tokens = np.concatenate(all_tokens)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{args.robot}.npz"
    meta = {
        "robot": args.robot,
        "token_names": all_names,
        "token_width": TOKEN_WIDTH,
        "keypose_fractions": list(KEYPOSE_FRACTIONS),
        "max_slots": MAX_SLOTS,
        "scales": {
            "pos": POS_SCALE, "len": LEN_SCALE, "rad": RAD_SCALE, "cnt": CNT_SCALE,
        },
        "urdf": {side: str(config[side]) for side in ("left", "right")},
    }
    np.savez(out_path, tokens=tokens, meta=json.dumps(meta), **raw_arrays)
    print(f"[tokens] wrote {tokens.shape} to {out_path}")
    with np.printoptions(precision=3, suppress=True):
        for name, token in zip(all_names, tokens):
            print(f"  {name:24s} scalars {token[54:]}, "
                  f"tip@open {token[15:18] / POS_SCALE}")


if __name__ == "__main__":
    main()
