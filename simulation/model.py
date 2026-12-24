"""SIM-01 scene description without PyBullet: config, APPROXIMATE_MODEL URDF + meshes, map layout,
objects, textures.

The generated robot uses the Hiwonder link names (base_link, link1..link5, gripper_servo_link,
r_joint) and imitates the vendor product photos, but every dimension, limit and mass is SIM_ONLY,
not a Hiwonder specification. Set robot.urdf in the config to an official URDF to replace it.
"""
import json
import os

from simulation import meshes as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(ROOT, "config", "simulation_3d.json")
ZONE_CLASSES = ("color_red", "color_green", "color_blue", "food_waste", "residual_waste",
                "hazardous_waste", "recyclable_waste")  # same contract as vision.calibration


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_config(path=DEFAULT_CONFIG):
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    zones = cfg["map"]["zones"]
    if sorted(z["class_id"] for z in zones) != sorted(ZONE_CLASSES) or len(set(z["zone_id"] for z in zones)) != 7:
        raise ValueError("simulation config needs exactly 7 zones, one per class")
    if len(cfg["robot"]["arm_joints"]) != 5:
        raise ValueError("robot.arm_joints must list 5 pose joints")
    return cfg


# ------------------------------------------------------------------ map layout (px on the official image)
def scale(cfg):
    return cfg["map"]["width_m"] / float(cfg["map"]["image_size_px"][0])


def px_to_xy(cfg, u, v):
    """Map image pixel -> robot-frame xy (m). Image up = +X (front), image left = +Y."""
    s, (u0, v0) = scale(cfg), cfg["map"]["robot_px"]
    return [round((v0 - v) * s, 4), round((u0 - u) * s, 4)]


def _rect_px(cfg, r):
    (x0, y0), (x1, y1) = px_to_xy(cfg, r[0], r[1]), px_to_xy(cfg, r[2], r[3])
    return {"center": [(x0 + x1) / 2, (y0 + y1) / 2], "size": [abs(x0 - x1), abs(y0 - y1)]}


def map_rect(cfg):
    w, h = cfg["map"]["image_size_px"]
    return _rect_px(cfg, [0, 0, w, h])


def areas(cfg):
    return {a["id"]: _rect_px(cfg, a["rect"]) for a in cfg["map"]["areas_px"]}


def zones(cfg):
    size = cfg["map"]["zone_size_px"] * scale(cfg)
    return [dict(z, center=px_to_xy(cfg, *z["center_px"]), size=[size, size]) for z in cfg["map"]["zones"]]


# ------------------------------------------------------------------ robot (APPROXIMATE_MODEL)
def _f(v):
    return " ".join("%g" % x for x in v)


def _inertial(mass=0.05):
    i = 1e-4  # SIM_ONLY inertia
    return ('<inertial><mass value="%g"/><inertia ixx="%g" ixy="0" ixz="0" iyy="%g" iyz="0" izz="%g"/></inertial>'
            % (mass, i, i, i))


def _visual(geom, rgba, xyz=(0, 0, 0)):
    return ('<visual><origin xyz="%s"/><geometry>%s</geometry><material name="m%s"><color rgba="%s"/></material>'
            '</visual>' % (_f(xyz), geom, _f(rgba).replace(" ", "_"), _f(rgba)))


def _collision(size, xyz):
    return '<collision><origin xyz="%s"/><geometry><box size="%s"/></geometry></collision>' % (_f(xyz), _f(size))


def _joint(name, kind, parent, child, xyz, axis, lim=None):
    limit = '<limit lower="%g" upper="%g" effort="5" velocity="2"/>' % tuple(lim) if lim else ""
    return ('<joint name="%s" type="%s"><parent link="%s"/><child link="%s"/><origin xyz="%s"/>'
            '<axis xyz="%s"/>%s</joint>' % (name, kind, parent, child, _f(xyz), axis, limit))


def build_urdf(robot, mesh_dir):
    """Write OBJ meshes into mesh_dir and return the URDF text. 5 pose joints (yaw, 3 pitch, wrist
    roll) + gripper with two prismatic fingers driven as one mechanism (r_joint, l_joint mirrored)."""
    a, C = robot["approx"], robot["approx"]["colors"]
    lim, lw, ld = a["joint_limits_rad"], a["link_width"], a["link_depth"]
    bw, bh = a["base_box"]
    bp = a["base_plate"]
    t = bp["thickness"]
    (br, bhh), (tr, th) = a["bearing"], a["turntable"]
    sx, sy, sz = a["servo"]
    gl = a["gripper_len"]
    j1, j2, j3, j4, j5 = robot["arm_joints"]
    jr, jl = robot["gripper_joints"]

    def mesh(name, m):  # path relative to the URDF folder (mesh_dir = <urdf dir>/meshes)
        M.write(m, os.path.join(mesh_dir, name + ".obj"))
        return '<mesh filename="meshes/%s.obj"/>' % name

    cyl = lambda r, h: '<cylinder radius="%g" length="%g"/>' % (r, h)
    box = lambda s: '<box size="%s"/>' % _f(s)

    def link(name, visuals, col_size, col_xyz, mass=0.05):
        return '<link name="%s">%s%s%s</link>' % (name, _inertial(mass), "".join(visuals), _collision(col_size, col_xyz))

    def segment(name, length):
        dark, silver = M.arm_decals(length, lw, ld)
        return [_visual(mesh(name + "_green", M.arm_segment(length, lw, ld)), C["green"]),
                _visual(mesh(name + "_slots", dark), C["dark"]), _visual(mesh(name + "_screws", silver), C["silver"]),
                _visual(mesh(name + "_servo", M.servo((sx, ld - 0.006, sz))), C["black"], (0, 0, length - sz * 0.45))]

    cage_x, cage_len = bp["front_x"] - bp["length"] + 0.072, 0.115
    base_vis = [
        _visual(mesh("base_plate", M.base_plate(bp["length"], bp["width"], t, bp["front_x"])), C["black"]),
        _visual(mesh("base_box", M.base_box(bw, bh)), C["green"], (0, 0, t)),
        _visual(mesh("base_holes", M.base_holes(bw, bh)), C["dark"], (0, 0, t)),
        _visual(mesh("base_screws", M.screw_ring(br + 0.006, bh + 0.0006, 8)), C["silver"], (0, 0, t)),
        _visual(mesh("jetson_cage", M.jetson_cage(cage_len, bp["width"] * 0.85, 0.065, cage_x)), C["black"], (0, 0, t)),
        _visual(mesh("jetson_board", M.board(cage_len, bp["width"] * 0.8, cage_x, 0.022)), C["board"], (0, 0, t)),
        _visual(mesh("jetson_heatsink", M.heatsink(cage_len, bp["width"] * 0.8, cage_x, 0.0228)), C["black"], (0, 0, t)),
        _visual(cyl(br, bhh), C["silver"], (0, 0, t + bh + bhh / 2)),
    ]
    for x in (bp["front_x"] - 0.012, bp["front_x"] - bp["length"] + 0.012):
        for y in (bp["width"] / 2, -bp["width"] / 2):
            base_vis.append(_visual(cyl(0.012, 0.004), [0.85, 0.88, 0.9, 1], (x, y, 0.002)))  # suction cups
    z1 = t + bh + bhh

    shoulder = [_visual(cyl(tr, th), C["green"], (0, 0, th / 2)),
                _visual(mesh("shoulder_servo", M.servo((sx, sy, sz))), C["black"], (0, 0, th + sz / 2 - 0.004)),
                _visual(box((lw * 0.9, ld + 0.006, 0.003)), C["green"], (0, 0, th + 0.0015)),
                _visual(mesh("turntable_screws", M.screw_ring(tr - 0.006, th + 0.0006, 8)), C["silver"])]
    for x in (sx / 2 + 0.0015, -sx / 2 - 0.0015):  # green servo holder plates (photo)
        shoulder.append(_visual(box((0.003, sy * 0.92, sz * 0.45)), C["green"], (x, 0, th + sz * 0.225)))

    cam = []
    cx = -(lw / 2 + 0.004)
    if robot.get("camera_variant") == "depth":
        cam.append(_visual(box((0.022, 0.085, 0.024)), C["black"], (cx - 0.012, 0, a["wrist"] * 0.75)))
        stripes = M.Mesh()
        for k in range(10):
            stripes.box((0.0012, 0.003, 0.016), (cx - 0.0235, -0.03 + k * 0.0066, a["wrist"] * 0.75))
        cam.append(_visual(mesh("depth_grille", stripes), C["dark"]))
    else:
        cam.append(_visual(box((0.003, 0.032, 0.036)), C["black"], (cx, 0, a["wrist"] * 0.55)))
        cam.append(_visual(box((0.016, 0.026, 0.022)), C["black"], (cx - 0.01, 0, a["wrist"] * 0.75)))
        cam.append(_visual(cyl(0.0065, 0.012), C["dark"], (cx - 0.01, 0, a["wrist"] * 0.75 + 0.016)))
        cam.append(_visual(cyl(0.0085, 0.002), C["silver"], (cx - 0.01, 0, a["wrist"] * 0.75 + 0.0115)))

    palm_z, gear_x = 0.028, lw / 2 + 0.002
    gears = M.Mesh()
    for y in (0.0075, -0.0075):
        gears.extrude(M.gear(0.0065, 0.0082, 12), 0.003, "yz", (gear_x, y, palm_z - 0.008))
    grip_vis = [_visual(mesh("gripper_servo", M.servo((0.024, 0.036, 0.028))), C["black"], (-0.004, 0, 0.016)),
                _visual(box((0.004, 0.056, 0.03)), C["black"], (gear_x - 0.003, 0, palm_z - 0.006)),
                _visual(box((0.004, 0.056, 0.03)), C["black"], (-gear_x + 0.005, 0, palm_z - 0.006)),
                _visual(mesh("gripper_gears", gears), C["black"]),
                _visual(cyl(0.012, 0.008), C["silver"], (0, 0, 0.004))]
    screws = M.Mesh()
    for x in (gear_x - 0.001 + 0.0025, -gear_x + 0.005 - 0.0025):  # bracket screws (outer faces)
        for y in (0.02, 0.0075, -0.0075, -0.02):
            screws.cyl(0.0018, 0.001, (x + (0.0005 if x > 0 else -0.0005), y, palm_z - 0.008), "x", 10)
    grip_vis.append(_visual(mesh("gripper_screws", screws), C["silver"]))

    def finger(side):
        m = M.Mesh()
        claw = M.claw(gl * 0.8, 0.011)
        for x in (gear_x - 0.001, -gear_x + 0.006):  # two parallel link plates per finger
            for tri, _ in claw.tris:  # outline (a=x, b=z) -> (y = side*a, z); hook points inward
                q = tuple((x + p[1], side * p[0], p[2]) for p in tri)
                m.add(q[::-1] if side > 0 else q)  # mapping det = -side: keep outward winding
        return m

    parts = [
        link("base_link", base_vis, (bw, bw, bh + t), (0, 0, (bh + t) / 2), 0.8),
        link("link1", shoulder, (sx, sy, sz), (0, 0, th + sz / 2)),
        _joint(j1, "revolute", "base_link", "link1", (0, 0, z1), "0 0 1", lim[0]),
        link("link2", segment("upper_arm", a["upper_arm"]), (lw, ld, a["upper_arm"]), (0, 0, a["upper_arm"] / 2)),
        _joint(j2, "revolute", "link1", "link2", (0, 0, a["shoulder_height"]), "0 1 0", lim[1]),
        link("link3", segment("forearm", a["forearm"]), (lw, ld, a["forearm"]), (0, 0, a["forearm"] / 2)),
        _joint(j3, "revolute", "link2", "link3", (0, 0, a["upper_arm"]), "0 1 0", lim[2]),
        link("link4", segment("wrist", a["wrist"]) + cam, (lw, ld, a["wrist"]), (0, 0, a["wrist"] / 2)),
        _joint(j4, "revolute", "link3", "link4", (0, 0, a["forearm"]), "0 1 0", lim[3]),
        link("link5", [], (0.02, 0.02, 0.008), (0, 0, 0.004), 0.02),
        _joint(j5, "revolute", "link4", "link5", (0, 0, a["wrist"]), "0 0 1", lim[4]),
        link("gripper_servo_link", grip_vis, (0.03, 0.04, 0.03), (0, 0, 0.016)),
        _joint("gripper_mount", "fixed", "link5", "gripper_servo_link", (0, 0, 0.008), "0 0 1"),
        link("r_finger", [_visual(mesh("r_finger", finger(-1)), C["black"])], (0.012, 0.006, gl * 0.8),
             (0, 0, gl * 0.4), 0.02),
        _joint(jr, "prismatic", "gripper_servo_link", "r_finger", (0, -0.006, palm_z), "0 -1 0", (0, a["finger_travel_m"])),
        link("l_finger", [_visual(mesh("l_finger", finger(1)), C["black"])], (0.012, 0.006, gl * 0.8),
             (0, 0, gl * 0.4), 0.02),
        _joint(jl, "prismatic", "gripper_servo_link", "l_finger", (0, 0.006, palm_z), "0 1 0", (0, a["finger_travel_m"])),
    ]
    return ('<?xml version="1.0"?>\n<!-- APPROXIMATE_MODEL generated by simulation/model.py from vendor photos: '
            'SIM_ONLY geometry, not a Hiwonder specification -->\n<robot name="jetarm_approx">%s</robot>\n'
            % "".join(parts)).replace("><", ">\n<")  # one element per line: PyBullet fails on very long lines


def robot_urdf_path(cfg, out_dir):
    """Official URDF if configured, else write the generated APPROXIMATE_MODEL (+ meshes) into out_dir."""
    if cfg["robot"].get("urdf"):
        return _abs(cfg["robot"]["urdf"]), "OFFICIAL_OR_USER_URDF"
    text = build_urdf(cfg["robot"], os.path.join(out_dir, "meshes"))
    path = os.path.join(out_dir, "jetarm_approx.urdf")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path, cfg["robot"]["status"]


# ------------------------------------------------------------------ objects
def _layout(specs, rec, keepout, gap):
    """Greedy rows inside the recognition area, avoiding the marker; the rest on a staging strip."""
    (cx, cy), (sx, sy) = rec["center"], rec["size"]
    m = gap / 2  # margin to the area edge
    x, y, row_h = cx + sx / 2 - m, cy + sy / 2 - m, 0.0
    (kx, ky), (ksx, ksy) = keepout["center"], keepout["size"]
    staging = 0
    for s in specs:
        h = s["size"] / 2
        placed = False
        while not placed and x - 2 * h >= cx - sx / 2 + m:
            if y - 2 * h < cy - sy / 2 + m:  # next row
                x, y, row_h = x - row_h - gap, cy + sy / 2 - m, 0.0
                continue
            px, py = x - h, y - h
            if abs(px - kx) < h + ksx / 2 + gap and abs(py - ky) < h + ksy / 2 + gap:
                y -= 2 * h + gap  # skip over the marker
                continue
            s["xy"], s["placement"] = [round(px, 4), round(py, 4)], "recognition_area"
            y -= 2 * h + gap
            row_h = max(row_h, 2 * h)
            placed = True
        if not placed:
            s["xy"] = [round(cx + sx / 2 + 0.11, 4), round(cy + 0.2 - staging * 0.05, 4)]
            s["placement"] = "staging_off_map"
            staging += 1
    return specs


def object_specs(cfg):
    """3 colour blocks + one block per Waste Card class (names/categories from waste config)."""
    o = cfg["objects"]
    with open(_abs(cfg["waste_config"]), "r", encoding="utf-8") as f:
        wcfg = json.load(f)
    specs = [{"name": c["class_id"], "class_id": c["class_id"], "item_id": None, "size": o["color_block_size"],
              "rgba": c["rgba"]} for c in o["colors"]]
    specs += [{"name": w["item_id"], "class_id": w["category"], "item_id": w["item_id"], "size": o["card_block_size"],
               "rgba": [c / 255.0 for c in o["wood_rgb"]] + [1], "crop": w["crop"]} for w in wcfg["classes"]]
    ar = areas(cfg)
    return _layout(specs, ar["RECOGNITION"], ar["CALIBRATION_MARKER"], o["gap"]), wcfg


def textures(cfg, specs, wcfg, out_dir):
    """Card textures (official sheet crops on a wood border) and the map image as PNG in out_dir.
    Missing vendor assets -> 'pending' and plain colours."""
    import cv2  # laptop runtime; only needed for textures
    status = {}
    tdir = os.path.join(out_dir, "textures")
    if not os.path.isdir(tdir):
        os.makedirs(tdir)
    from waste_dataset import flatten_alpha
    sheet = cv2.imread(_abs(wcfg["source"]["default_path"]), cv2.IMREAD_UNCHANGED)
    if sheet is not None:
        sheet = flatten_alpha(sheet)  # card text lives in the alpha channel (black bars otherwise)
    if sheet is None:
        status["cards"] = "pending: %s not found (vendor asset, kept local)" % wcfg["source"]["default_path"]
    else:
        wood = list(reversed(cfg["objects"]["wood_rgb"]))  # BGR
        for s in specs:
            if s.get("crop"):
                x, y, w, h = s["crop"]
                side = cfg["objects"].get("card_texture_px", 150)  # card face; border keeps the 150:20 ratio
                card = cv2.resize(sheet[y:y + h, x:x + w], (side, side), interpolation=cv2.INTER_AREA)
                pad = int(round(side * 20 / 150.0))
                img = cv2.copyMakeBorder(card, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=wood)
                s["texture"] = os.path.join(tdir, "%s.png" % s["item_id"])
                cv2.imwrite(s["texture"], img)
        status["cards"] = "official sheet crops (local only, not redistributed)"
    mp = cv2.imread(_abs(cfg["map"]["image"]), cv2.IMREAD_COLOR)
    if mp is None:
        status["map"] = "pending: %s not found (vendor asset, kept local)" % cfg["map"]["image"]
    else:
        status["map_texture"] = os.path.join(tdir, "map.png")
        cv2.imwrite(status["map_texture"], mp)
        status["map"] = "official map image (local only, not redistributed)"
    return status
