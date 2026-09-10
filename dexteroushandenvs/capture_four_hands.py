"""Headless Isaac Gym capture: 4 right hands (allegro, shadow, paxini, xhand),
fingers open (all DOFs zero), palms facing the camera, white background.

Run (objdex env):
  python capture_four_hands.py --out four_hands.png \
      --rot allegro=0,0,0 --rot shadow=0,0,0 ...
Euler angles are extrinsic XYZ degrees applied to the actor root.
"""
import argparse
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from isaacgym import gymapi
import numpy as np

ASSETS = Path("/home/david/ICRA_2026/OPENdex/assets")

HANDS = [
    ("allegro", ASSETS / "urdf/xarm6_allegro/allegro", "allegro_hand_right.urdf"),
    ("shadow", ASSETS / "urdf/shadow_hand", "shadow_hand_right.urdf"),
    ("paxini", ASSETS / "urdf/xarm6_paxini/paxini", "dexh13_hand_right_description.urdf"),
    ("xhand", ASSETS / "urdf/xhand", "xhand_right_hand.urdf"),
]


def strip_link_visuals(hand_root: Path, urdf_name: str, links: tuple) -> str:
    root = ET.parse(hand_root / urdf_name).getroot()
    for link in root.findall("link"):
        if link.get("name") in links:
            for visual in link.findall("visual"):
                link.remove(visual)
    out_name = Path(urdf_name).stem + "__no_" + "_".join(links) + ".urdf"
    ET.ElementTree(root).write(hand_root / out_name)
    return out_name


def quat_from_euler_deg(rx, ry, rz):
    q = gymapi.Quat.from_euler_zyx(math.radians(rx), math.radians(ry), math.radians(rz))
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="four_hands.png")
    ap.add_argument("--rot", action="append", default=[],
                    help="name=rx,ry,rz extrinsic xyz degrees")
    ap.add_argument("--pos", action="append", default=[],
                    help="name=dx,dy,dz extra offset")
    ap.add_argument("--dof", action="append", default=[],
                    help="name=i:val,i:val DOF overrides (radians)")
    ap.add_argument("--solo", default=None,
                    help="render this hand 4x at yaw 0/90/180/270 to find the palm axis")
    ap.add_argument("--spacing", type=float, default=0.32)
    ap.add_argument("--cam_y", type=float, default=-0.85)
    ap.add_argument("--cam_z", type=float, default=0.0)
    ap.add_argument("--z", type=float, default=0.5, help="hand height")
    ap.add_argument("--fov", type=float, default=32.0)
    ap.add_argument("--width", type=int, default=2400)
    ap.add_argument("--height", type=int, default=900)
    args = ap.parse_args()

    rots = {}
    for spec in args.rot:
        name, vals = spec.split("=")
        rots[name] = tuple(float(v) for v in vals.split(","))
    poss = {}
    for spec in args.pos:
        name, vals = spec.split("=")
        poss[name] = tuple(float(v) for v in vals.split(","))
    dof_over = {}
    for spec in args.dof:
        name, vals = spec.split("=")
        dof_over[name] = {int(p.split(":")[0]): float(p.split(":")[1])
                          for p in vals.split(",")}

    gym = gymapi.acquire_gym()
    sim_params = gymapi.SimParams()
    sim_params.up_axis = gymapi.UP_AXIS_Z
    sim_params.gravity = gymapi.Vec3(0, 0, 0)
    sim_params.dt = 1.0 / 60.0
    sim = gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)

    # White flood lighting so the backdrop reads as pure white.
    gym.set_light_parameters(sim, 0, gymapi.Vec3(0.8, 0.8, 0.8),
                             gymapi.Vec3(0.45, 0.45, 0.45), gymapi.Vec3(0.25, -0.7, -0.4))
    gym.set_light_parameters(sim, 1, gymapi.Vec3(0.3, 0.3, 0.3),
                             gymapi.Vec3(0.0, 0.0, 0.0), gymapi.Vec3(-0.5, -0.5, 0.2))

    env = gym.create_env(sim, gymapi.Vec3(-2, -2, 0), gymapi.Vec3(2, 2, 4), 1)

    opts = gymapi.AssetOptions()
    opts.fix_base_link = True
    opts.disable_gravity = True
    opts.flip_visual_attachments = False

    hands = HANDS
    if args.solo:
        entry = next(h for h in HANDS if h[0] == args.solo)
        hands = [(f"{entry[0]}{i}", entry[1], entry[2]) for i in range(4)]
    n = len(hands)
    xs = [(i - (n - 1) / 2.0) * args.spacing for i in range(n)]
    for k, ((name, root, urdf), x) in enumerate(zip(hands, xs)):
        if args.solo:
            rots[name] = (0.0, 0.0, 90.0 * k)
            name_key = args.solo
        else:
            name_key = name
        if name_key == "shadow":
            urdf = strip_link_visuals(root, urdf, ("forearm",))
        asset = gym.load_asset(sim, str(root), urdf, opts)
        pose = gymapi.Transform()
        dx, dy, dz = poss.get(name_key, (0.0, 0.0, 0.0))
        pose.p = gymapi.Vec3(x + dx, dy, args.z + dz)
        rx, ry, rz = rots.get(name, (0.0, 0.0, 0.0))
        pose.r = quat_from_euler_deg(rx, ry, rz)
        actor = gym.create_actor(env, asset, pose, name, 0, 1)
        nd = gym.get_actor_dof_count(env, actor)
        dof_states = np.zeros(nd, dtype=gymapi.DofState.dtype)
        for i, v in dof_over.get(name_key, {}).items():
            dof_states["pos"][i] = v
        gym.set_actor_dof_states(env, actor, dof_states, gymapi.STATE_ALL)

    # White backdrop board behind the hands.
    board_opts = gymapi.AssetOptions()
    board_opts.fix_base_link = True
    board = gym.create_box(sim, 8.0, 0.02, 8.0, board_opts)
    bp = gymapi.Transform()
    bp.p = gymapi.Vec3(0.0, 1.5, args.z)
    b = gym.create_actor(env, board, bp, "board", 1, 1)
    gym.set_rigid_body_color(env, b, 0, gymapi.MESH_VISUAL,
                             gymapi.Vec3(1.0, 1.0, 1.0))

    cam_props = gymapi.CameraProperties()
    cam_props.width = args.width
    cam_props.height = args.height
    cam_props.horizontal_fov = args.fov
    cam = gym.create_camera_sensor(env, cam_props)
    gym.set_camera_location(cam, env,
                            gymapi.Vec3(0.0, args.cam_y, args.z + args.cam_z),
                            gymapi.Vec3(0.0, 0.0, args.z))

    # No gym.simulate(): the paxini hand-only URDF has joints without
    # effort/velocity limits and its finger bodies go NaN after one physics
    # step. Rendering the spawn pose (all DOFs zero = open hand) is enough.
    gym.step_graphics(sim)
    gym.render_all_camera_sensors(sim)
    gym.write_camera_image_to_file(sim, env, cam, gymapi.IMAGE_COLOR, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
