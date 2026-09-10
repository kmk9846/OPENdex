"""Graft the XHand onto the bare xArm6 URDF (Isaac Gym assets).

Writes ``assets/urdf/xarm6_xhand/xarm6/xarm6_xhand_{left,right}.urdf`` from
``xarm6_nogripper.urdf`` + ``../xhand/xhand_<side>_hand.urdf``:

* the xArm ``camera_link`` is dropped (as in the Allegro/Shadow combos);
* the hand's root ``hand_link`` (= the palm and the prior's wrist frame) is
  welded to ``link6`` with ``MOUNT_RPY`` below. XHand fingers extend along the
  palm's -z, so the initial mount flips the hand (Rx(pi)) to send them along
  the flange +z; tune MOUNT_RPY/MOUNT_XYZ and re-run this script to adjust;
* revolute ``<limit>`` tags keep their effort/velocity (nonzero in this URDF;
  zeros would NaN Isaac Gym) and tiny inertials are floored — the source has
  links down to 1e-8 kg;
* the ``left_``/``right_`` prefixes are stripped from hand link/joint names so
  both arms expose an identical body/DOF layout (the env asserts this) and
  the env can address ``palm_link`` / ``index_tip`` ... side-independently;
* hand mesh paths are rewritten relative to the xarm6 folder.

Run (objdex env):  python make_xarm6_xhand_urdf.py
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
XARM_DIR = REPO / "assets/urdf/xarm6_xhand/xarm6"
HAND_DIR = REPO / "assets/urdf/xarm6_xhand/xhand"
MOUNT_RPY = "3.1416 0 0"  # flip: XHand fingers point -z in the palm frame
MOUNT_XYZ_NOTE = "tune MOUNT_RPY/MOUNT_XYZ from the replay viewer, then re-run"
MOUNT_XYZ = "0 0 0"
# PhysX articulation floors. The SolidWorks export gives the knuckle links
# 1.8e-4 kg / 1e-9 kg m^2 and leaves the *_tip / base_link / hand_link bodies
# massless; Isaac Gym produced a NaN Jacobian (singular IK) on the first step
# with those values. Allegro's lightest hand link is 5e-3 kg.
MIN_MASS = 5e-3
MIN_INERTIA = 1e-7
# The DexH13 <limit> tags ship effort="0" velocity="0". Isaac Gym keeps those
# zero limits and the position drive NaNs on the first step
# (bisected 2026-08-23: adding these two attributes alone fixes it). The env
# overrides both per DOF anyway; these are Allegro-like defaults.
JOINT_EFFORT = "2.0"
JOINT_VELOCITY = "3.14"


def indent(node: ET.Element, level: int = 0) -> None:
    """Pretty-print helper (ET.indent needs Python 3.9; objdex is 3.8)."""
    pad = "\n" + "  " * level
    if len(node):
        if not (node.text or "").strip():
            node.text = pad + "  "
        for child in node:
            indent(child, level + 1)
            if not (child.tail or "").strip():
                child.tail = pad + "  "
        if not (node[-1].tail or "").strip():
            node[-1].tail = pad
    if level and not (node.tail or "").strip():
        node.tail = pad


def floor_inertial(link: ET.Element) -> None:
    """Clamp mass/inertia to the PhysX-safe floors; add one where missing."""
    inertial = link.find("inertial")
    if inertial is None:
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=str(MIN_MASS))
        ET.SubElement(
            inertial, "inertia", ixx=str(MIN_INERTIA), ixy="0", ixz="0",
            iyy=str(MIN_INERTIA), iyz="0", izz=str(MIN_INERTIA),
        )
        return
    mass = inertial.find("mass")
    mass.set("value", str(max(float(mass.get("value")), MIN_MASS)))
    inertia = inertial.find("inertia")
    for axis in ("ixx", "iyy", "izz"):
        inertia.set(axis, str(max(float(inertia.get(axis)), MIN_INERTIA)))


def build(side: str) -> Path:
    arm = ET.parse(XARM_DIR / "xarm6_nogripper.urdf").getroot()
    hand = ET.parse(HAND_DIR / f"xhand_{side}_hand.urdf").getroot()

    # Drop the camera stub so the body count mirrors the other combos.
    for node in list(arm):
        if node.get("name") in ("camera_link", "camera_link_joint"):
            arm.remove(node)
    arm.set("name", f"xarm6_xhand_{side}")

    prefix = f"{side}_"
    rename = lambda name: name[len(prefix):] if name.startswith(prefix) else name
    for node in hand:
        if node.tag not in ("link", "joint"):
            continue
        node.set("name", rename(node.get("name")))
        for child in node:
            if child.tag in ("parent", "child"):
                child.set("link", rename(child.get("link")))
        for mesh in node.iter("mesh"):
            mesh.set("filename", "../xhand/" + mesh.get("filename"))
        if node.tag == "link":
            floor_inertial(node)
            if node.get("name").endswith("_tip"):
                # The 3-5 mm sliver tip hulls (64 near-coplanar vertices on a
                # 5x3x3 mm body) degenerate PhysX GPU GJK/EPA against thin
                # objects: notebook+xhand at any env count eventually corrupts
                # the narrowphase (kernel-launch failure cascade, 2026-08-30).
                # The tips are pose probes; the distal-link hull already covers
                # the fingertip, so their collision geometry is dropped.
                for coll in node.findall("collision"):
                    node.remove(coll)
        if node.tag == "joint" and node.get("type") == "revolute":
            limit = node.find("limit")
            for key, default in (("effort", JOINT_EFFORT), ("velocity", JOINT_VELOCITY)):
                if float(limit.get(key, "0")) <= 0.0:
                    limit.set(key, default)
        arm.append(node)

    mount = ET.SubElement(arm, "joint", name="xhand_mount_joint", type="fixed")
    ET.SubElement(mount, "parent", link="link6")
    ET.SubElement(mount, "child", link="hand_link")
    ET.SubElement(mount, "origin", xyz=MOUNT_XYZ, rpy=MOUNT_RPY)

    out = XARM_DIR / f"xarm6_xhand_{side}.urdf"
    indent(arm)
    out.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        "<!-- generated by dexteroushandenvs/make_xarm6_paxini_urdf.py -->\n"
        + ET.tostring(arm, encoding="unicode")
    )
    return out


def main() -> None:
    for side in ("left", "right"):
        out = build(side)
        root = ET.parse(out).getroot()
        links = [l.get("name") for l in root.findall("link")]
        dofs = [j.get("name") for j in root.findall("joint") if j.get("type") == "revolute"]
        missing = [
            m.get("filename") for m in root.iter("mesh")
            if not (out.parent / m.get("filename")).is_file()
        ]
        assert not missing, f"missing meshes: {missing}"
        assert not any(re.match(r"(left|right)_", n) for n in links), links
        print(f"[urdf] {out.name}: {len(links)} links, {len(dofs)} DOFs; "
              f"first hand dof {dofs[6]}, tracked body hand_link in links: {'hand_link' in links}")
    # Both sides must expose the same layout (the env asserts this).
    layouts = []
    for side in ("left", "right"):
        root = ET.parse(XARM_DIR / f"xarm6_xhand_{side}.urdf").getroot()
        layouts.append(([l.get("name") for l in root.findall("link")],
                        [j.get("name") for j in root.findall("joint")]))
    assert layouts[0] == layouts[1], "left/right layouts differ"
    print("[urdf] left/right link+joint layouts identical")


if __name__ == "__main__":
    main()
