"""Shared, simulator-independent helpers for rollout telemetry extraction."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


SCHEMA_NAME = "objdex_rollout_telemetry"
SCHEMA_VERSION = 1
T = 500
N_OBJECT_POINTS = 1024
CONTACT_WIDTH = 2048
WRIST_ORDER = ["right", "left"]
CONTACT_ORDER = ["left", "right"]
OBJECT_PART_NAMES = ["base", "door"]


@dataclass(frozen=True)
class CollisionSamples:
    points: np.ndarray
    labels: np.ndarray
    names: list[str]
    allocations: dict[str, int]
    areas: dict[str, float]


def sha256_file(path: os.PathLike[str] | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_metadata(repo: Path) -> dict:
    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True
        ).strip()

    return {
        "branch": run("branch", "--show-current"),
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(run("status", "--porcelain")),
    }


def assert_expected_branch(repo: Path, expected: str = "feature/rollout-dataset") -> None:
    branch = git_metadata(repo)["branch"]
    if branch != expected:
        raise RuntimeError(f"Expected git branch {expected!r}, found {branch!r}")


_REWARD_PATTERN = re.compile(
    r"(?:^|[_-])rew[_=-]?([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)


def select_checkpoint(checkpoint_dir: Path) -> tuple[Path, float | None]:
    candidates = sorted(checkpoint_dir.glob("*.pth"))
    if not candidates:
        raise FileNotFoundError(f"No .pth checkpoint in {checkpoint_dir}")
    scored: list[tuple[float, str, Path]] = []
    for path in candidates:
        match = _REWARD_PATTERN.search(path.stem)
        if match:
            scored.append((float(match.group(1)), path.name, path))
    if scored:
        reward, _, path = max(scored, key=lambda item: (item[0], item[1]))
        return path.resolve(), reward
    fallback = checkpoint_dir / "DexterousHandArctic.pth"
    if not fallback.is_file():
        raise FileNotFoundError(
            "No reward-tagged checkpoint and fallback DexterousHandArctic.pth is absent"
        )
    return fallback.resolve(), None


def atomic_write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def parse_vector(text: str | None, length: int, default: float = 0.0) -> np.ndarray:
    if text is None:
        return np.full(length, default, dtype=np.float64)
    values = np.fromstring(text, sep=" ", dtype=np.float64)
    if values.shape != (length,):
        raise ValueError(f"Expected {length} values, got {text!r}")
    return values


def origin_matrix(origin: ET.Element | None) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    if origin is None:
        return matrix
    matrix[:3, :3] = Rotation.from_euler(
        "xyz", parse_vector(origin.get("rpy"), 3)
    ).as_matrix()
    matrix[:3, 3] = parse_vector(origin.get("xyz"), 3)
    return matrix


def _as_mesh(loaded: trimesh.Trimesh | trimesh.Scene) -> trimesh.Trimesh:
    if isinstance(loaded, trimesh.Scene):
        geometries = list(loaded.geometry.values())
        if not geometries:
            raise ValueError("Mesh scene contains no geometry")
        return trimesh.util.concatenate(geometries)
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"Unsupported trimesh result: {type(loaded)!r}")
    return loaded


def geometry_mesh(geometry: ET.Element, urdf_dir: Path) -> trimesh.Trimesh:
    mesh_node = geometry.find("mesh")
    box_node = geometry.find("box")
    cylinder_node = geometry.find("cylinder")
    sphere_node = geometry.find("sphere")
    if mesh_node is not None:
        filename = mesh_node.get("filename")
        if not filename:
            raise ValueError("URDF mesh has no filename")
        if filename.startswith("package://"):
            raise ValueError(f"package:// mesh URI is unsupported: {filename}")
        candidates = [(urdf_dir / filename).resolve()]
        # Some repository URDFs use paths relative to the asset package root
        # rather than to the URDF file itself (e.g. arctic_assets/object_urdf).
        candidates.extend((parent / filename).resolve() for parent in urdf_dir.parents)
        mesh_path = next((path for path in candidates if path.is_file()), None)
        if mesh_path is None:
            raise FileNotFoundError(
                f"Could not resolve URDF mesh {filename!r}; tried "
                + ", ".join(str(path) for path in candidates)
            )
        mesh = _as_mesh(trimesh.load(mesh_path, force="mesh", process=False)).copy()
        scale = parse_vector(mesh_node.get("scale"), 3, default=1.0)
        mesh.apply_scale(scale)
        return mesh
    if box_node is not None:
        return trimesh.creation.box(extents=parse_vector(box_node.get("size"), 3))
    if cylinder_node is not None:
        return trimesh.creation.cylinder(
            radius=float(cylinder_node.get("radius", "0")),
            height=float(cylinder_node.get("length", "0")),
            sections=48,
        )
    if sphere_node is not None:
        return trimesh.creation.icosphere(
            subdivisions=3, radius=float(sphere_node.get("radius", "0"))
        )
    raise ValueError("Unsupported or empty URDF collision geometry")


def load_collision_meshes(
    urdf_path: Path,
    include_link: Callable[[str], bool],
) -> dict[str, trimesh.Trimesh]:
    root = ET.parse(urdf_path).getroot()
    result: dict[str, trimesh.Trimesh] = {}
    for link in root.findall("link"):
        name = link.get("name")
        if not name or not include_link(name):
            continue
        pieces: list[trimesh.Trimesh] = []
        for collision in link.findall("collision"):
            geometry = collision.find("geometry")
            if geometry is None:
                continue
            piece = geometry_mesh(geometry, urdf_path.parent)
            piece.apply_transform(origin_matrix(collision.find("origin")))
            pieces.append(piece)
        if pieces:
            result[name] = trimesh.util.concatenate(pieces)
    if not result:
        raise RuntimeError(f"No selected collision geometry in {urdf_path}")
    return result


def largest_remainder_allocations(
    areas: dict[str, float], total: int, minimum: int
) -> dict[str, int]:
    names = list(areas)
    if total < minimum * len(names):
        raise ValueError(
            f"total={total} cannot satisfy minimum={minimum} for {len(names)} parts"
        )
    values = np.asarray([areas[name] for name in names], dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError(f"Invalid surface areas: {areas}")
    remaining = total - minimum * len(names)
    quotas = remaining * values / values.sum()
    floors = np.floor(quotas).astype(np.int64)
    counts = floors + minimum
    leftovers = total - int(counts.sum())
    order = sorted(
        range(len(names)), key=lambda i: (quotas[i] - floors[i], names[i]), reverse=True
    )
    for index in order[:leftovers]:
        counts[index] += 1
    allocations = {name: int(count) for name, count in zip(names, counts)}
    if sum(allocations.values()) != total:
        raise AssertionError("Largest-remainder allocation did not preserve total")
    return allocations


def sample_collision_meshes(
    meshes: dict[str, trimesh.Trimesh],
    total: int,
    minimum: int,
    seed: int,
) -> CollisionSamples:
    areas = {name: float(mesh.area) for name, mesh in meshes.items()}
    allocations = largest_remainder_allocations(areas, total, minimum)
    rng = np.random.default_rng(seed)
    points: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    names = list(meshes)
    for label, name in enumerate(names):
        sampled, _ = trimesh.sample.sample_surface(
            meshes[name], allocations[name], seed=rng
        )
        points.append(sampled.astype(np.float32))
        labels.append(np.full(allocations[name], label, dtype=np.int64))
    return CollisionSamples(
        points=np.concatenate(points),
        labels=np.concatenate(labels),
        names=names,
        allocations=allocations,
        areas=areas,
    )


def parse_revolute_joint(urdf_path: Path) -> dict:
    root = ET.parse(urdf_path).getroot()
    joints = [
        joint
        for joint in root.findall("joint")
        if joint.get("type") in {"revolute", "continuous"}
    ]
    if len(joints) != 1:
        raise RuntimeError(f"Expected one articulated joint in {urdf_path}, got {len(joints)}")
    joint = joints[0]
    limit = joint.find("limit")
    origin = joint.find("origin")
    axis = parse_vector(joint.find("axis").get("xyz"), 3) if joint.find("axis") is not None else np.array([1.0, 0.0, 0.0])
    axis_norm = np.linalg.norm(axis)
    if axis_norm == 0:
        raise ValueError("Joint axis is zero")
    axis /= axis_norm
    return {
        "name": joint.get("name"),
        "type": joint.get("type"),
        "parent": joint.find("parent").get("link"),
        "child": joint.find("child").get("link"),
        "origin_xyz": parse_vector(origin.get("xyz"), 3).tolist() if origin is not None else [0.0] * 3,
        "origin_rpy": parse_vector(origin.get("rpy"), 3).tolist() if origin is not None else [0.0] * 3,
        "axis": axis.tolist(),
        "lower": float(limit.get("lower")) if limit is not None and limit.get("lower") is not None else -math.inf,
        "upper": float(limit.get("upper")) if limit is not None and limit.get("upper") is not None else math.inf,
        "zero_angle_rad": 0.0,
        "direction": 1.0,
    }


def fixed_link_transform(urdf_path: Path, parent: str, child: str) -> np.ndarray:
    """Return parent_T_child through a directed chain of fixed URDF joints."""
    root = ET.parse(urdf_path).getroot()
    edges: dict[str, list[tuple[str, np.ndarray]]] = {}
    for joint in root.findall("joint"):
        if joint.get("type") != "fixed":
            continue
        parent_node = joint.find("parent")
        child_node = joint.find("child")
        if parent_node is None or child_node is None:
            continue
        parent_name = parent_node.get("link")
        child_name = child_node.get("link")
        edges.setdefault(parent_name, []).append(
            (child_name, origin_matrix(joint.find("origin")))
        )
    queue: list[tuple[str, np.ndarray]] = [(parent, np.eye(4, dtype=np.float64))]
    visited = set()
    while queue:
        name, transform = queue.pop(0)
        if name == child:
            return transform
        if name in visited:
            continue
        visited.add(name)
        for next_name, edge_transform in edges.get(name, []):
            queue.append((next_name, transform @ edge_transform))
    raise RuntimeError(f"No directed fixed-joint chain from {parent!r} to {child!r}")


def quat_to_matrix_xyzw(quaternion: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(np.asarray(quaternion, dtype=np.float64)).as_matrix()


def pose_matrix(pose_xyzw: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose_xyzw, dtype=np.float64)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = quat_to_matrix_xyzw(pose[3:7])
    matrix[:3, 3] = pose[:3]
    return matrix


def matrix_pose_xyzw(matrix: np.ndarray) -> np.ndarray:
    pose = np.empty(7, dtype=np.float64)
    pose[:3] = matrix[:3, 3]
    pose[3:7] = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return pose


def transform_points(points: np.ndarray, pose_xyzw: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose_xyzw)
    return points @ quat_to_matrix_xyzw(pose[3:7]).T + pose[:3]


def hinge_child_pose(base_pose: np.ndarray, angle: float, hinge: dict) -> np.ndarray:
    joint_origin = np.eye(4, dtype=np.float64)
    joint_origin[:3, :3] = Rotation.from_euler("xyz", hinge["origin_rpy"]).as_matrix()
    joint_origin[:3, 3] = hinge["origin_xyz"]
    joint_rotation = np.eye(4, dtype=np.float64)
    joint_rotation[:3, :3] = Rotation.from_rotvec(
        np.asarray(hinge["axis"], dtype=np.float64)
        * (float(angle) * float(hinge.get("direction", 1.0)))
    ).as_matrix()
    return matrix_pose_xyzw(pose_matrix(base_pose) @ joint_origin @ joint_rotation)


def object_points_world(
    points_local: np.ndarray,
    part_labels: np.ndarray,
    base_pose: np.ndarray,
    door_pose: np.ndarray,
) -> np.ndarray:
    result = np.empty_like(points_local, dtype=np.float64)
    result[part_labels == 0] = transform_points(points_local[part_labels == 0], base_pose)
    result[part_labels == 1] = transform_points(points_local[part_labels == 1], door_pose)
    return result.astype(np.float32)


def canonical_wrist(world_wrist: np.ndarray, object_pose: np.ndarray) -> np.ndarray:
    object_inverse = np.linalg.inv(pose_matrix(object_pose))
    output = np.empty((world_wrist.shape[0], 9), dtype=np.float32)
    for index, wrist in enumerate(world_wrist):
        relative = object_inverse @ pose_matrix(wrist)
        output[index, :3] = relative[:3, 3]
        # Explicit Zhou-style convention used by this project: first two rows.
        output[index, 3:] = relative[:2, :3].reshape(6)
    return output


def rotation_6d_to_matrix(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64).reshape(2, 3)
    first = value[0] / np.linalg.norm(value[0])
    second_raw = value[1] - np.dot(first, value[1]) * first
    second = second_raw / np.linalg.norm(second_raw)
    third = np.cross(first, second)
    return np.stack([first, second, third], axis=0)


def canonical_to_world(canonical: np.ndarray, object_pose: np.ndarray) -> np.ndarray:
    result = np.empty((canonical.shape[0], 7), dtype=np.float64)
    object_matrix = pose_matrix(object_pose)
    for index, wrist in enumerate(canonical):
        relative = np.eye(4, dtype=np.float64)
        relative[:3, 3] = wrist[:3]
        relative[:3, :3] = rotation_6d_to_matrix(wrist[3:])
        result[index] = matrix_pose_xyzw(object_matrix @ relative)
    return result.astype(np.float32)


def quaternion_angle_error(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first /= np.linalg.norm(first, axis=-1, keepdims=True)
    second /= np.linalg.norm(second, axis=-1, keepdims=True)
    dots = np.clip(np.abs(np.sum(first * second, axis=-1)), 0.0, 1.0)
    return 2.0 * np.arccos(dots)


def validate_array(name: str, value: np.ndarray, shape: tuple[int, ...], dtype: np.dtype) -> dict:
    if value.shape != shape:
        raise AssertionError(f"{name}: expected shape {shape}, got {value.shape}")
    if value.dtype != dtype:
        raise AssertionError(f"{name}: expected dtype {dtype}, got {value.dtype}")
    if not np.all(np.isfinite(value)):
        raise AssertionError(f"{name}: NaN or Inf detected")
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "min": float(value.min()),
        "max": float(value.max()),
    }


def require_output_targets(paths: Iterable[Path], overwrite: bool) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Output targets already exist; pass --overwrite to replace them:\n"
            + "\n".join(existing)
        )
