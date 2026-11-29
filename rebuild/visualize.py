# visualize.py
import os, math, hashlib, shutil, xml.etree.ElementTree as ET
import numpy as np
import open3d as o3d
import mujoco
from mujoco import viewer

_mj_renderer = None  # 单例渲染器

def euler_xyz_deg_to_quat_wxyz(exyz_deg):
    # exyz in degrees, MuJoCo expects [w x y z]
    rx, ry, rz = [math.radians(v) for v in exyz_deg]
    cx, sx = math.cos(rx / 2), math.sin(rx / 2)
    cy, sy = math.cos(ry / 2), math.sin(ry / 2)
    cz, sz = math.cos(rz / 2), math.sin(rz / 2)
    # intrinsic XYZ
    qw = cx * cy * cz - sx * sy * sz
    qx = sx * cy * cz + cx * sy * sz
    qy = cx * sy * cz - sx * cy * sz
    qz = cx * cy * sz + sx * sy * cz
    n = (qw * qw + qx * qx + qy * qy + qz * qz) ** 0.5
    return [qw / n, qx / n, qy / n, qz / n]

class _MJRenderer:
    """一次初始化，多次上色更新"""
    def __init__(self, parts, assembled_alpha=0.3, scale=0.001, anonymize_assets=True):
        self.parts = parts
        self.assembled_alpha = float(assembled_alpha)
        self.scale = float(scale)
        self._model = None
        self._data = None
        self._viewer = None
        self._geom_ids = None

        if anonymize_assets:
            cache_dir = ".mj_assets"
            os.makedirs(cache_dir, exist_ok=True)
            for p in self.parts:
                src = os.path.abspath(p["file"])
                h = hashlib.sha1(src.encode("utf-8")).hexdigest()[:16]
                dst = os.path.join(cache_dir, f"{h}{os.path.splitext(src)[1]}")
                if not os.path.exists(dst):
                    try:
                        os.symlink(src, dst)
                    except Exception:
                        shutil.copy(src, dst)
                p["file"] = dst

        xml = self._build_mjcf()
        self._model = mujoco.MjModel.from_xml_string(xml)
        self._data = mujoco.MjData(self._model)
        self._viewer = viewer.launch_passive(self._model, self._data)

        C = np.array([p["center_mm"] for p in self.parts], dtype=float) / 1000.0
        scene_center = C.mean(axis=0)
        self._viewer.cam.lookat[:] = scene_center
        self._viewer.cam.azimuth = -90
        self._viewer.cam.elevation = 90

        self._geom_ids = [
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, f"g_{i}")
            for i in range(len(self.parts))
        ]

    def _build_mjcf(self):
        mj = ET.Element("mujoco", {"model": "assembly_view"})
        ET.SubElement(mj, "compiler", {"angle": "radian", "autolimits": "true"})
        ET.SubElement(mj, "option", {"integrator": "implicitfast", "timestep": "0.002", "gravity": "0 0 -9.81"})

        asset = ET.SubElement(mj, "asset")
        ET.SubElement(asset, "texture", {
            "type": "skybox", "builtin": "gradient",
            "rgb1": "0.8 0.8 0.8", "rgb2": "0.5 0.5 0.5",
            "width": "512", "height": "512"
        })
        for i, p in enumerate(self.parts):
            ET.SubElement(asset, "mesh", {
                "name": f"mesh_{i}",
                "file": p["file"],
                "scale": f"{self.scale} {self.scale} {self.scale}"
            })

        visual = ET.SubElement(mj, "visual")
        ET.SubElement(visual, "headlight", {
            "ambient": "0.3 0.3 0.3", "diffuse": "0.7 0.7 0.7", "specular": "0.2 0.2 0.2"
        })
        ET.SubElement(visual, "map", {"znear": "0.005", "zfar": "50"})

        worldbody = ET.SubElement(mj, "worldbody")
        for i, p in enumerate(self.parts):
            px, py, pz = [float(v)/1000.0 for v in p["center_mm"]]
            qw, qx, qy, qz = euler_xyz_deg_to_quat_wxyz(p["euler_deg"])
            body = ET.SubElement(worldbody, "body", {
                "name": p.get("name", f"part_{i}"),
                "pos": f"{px} {py} {pz}",
                "quat": f"{qw} {qx} {qy} {qz}"
            })
            ET.SubElement(body, "geom", {
                "name": f"g_{i}",
                "type": "mesh",
                "mesh": f"mesh_{i}",
                "rgba": "0.7 0.7 0.7 1",
                "contype": "0",
                "conaffinity": "0"
            })
        return ET.tostring(mj, encoding="unicode")

    def update_colors(self, meshes, assembled_indices, pred_index):
        base_rgb = []
        for m in meshes[:-1]:
            if hasattr(m, "vertex_colors") and len(m.vertex_colors) > 0:
                c = np.asarray(m.vertex_colors, dtype=float)
                base_rgb.append(np.clip(c.mean(axis=0), 0, 1).tolist())
            else:
                base_rgb.append([0.7, 0.7, 0.7])

        for i, gid in enumerate(self._geom_ids):
            if i in assembled_indices:
                r, g, b = base_rgb[i]
                self._model.geom_rgba[gid] = [r, g, b, 0.3]
            elif pred_index is not None and i == pred_index:
                self._model.geom_rgba[gid] = [0.0, 0.0, 1.0, 1.0]
            else:
                self._model.geom_rgba[gid] = [0.7, 0.7, 0.7, 1.0]
        self._viewer.sync()

def visualize_result_o3d(meshes, assembled_indices, pred_index):
    out_meshes = []
    for i, mesh in enumerate(meshes[:-1]):
        m = o3d.geometry.TriangleMesh(mesh) if hasattr(o3d.geometry, "TriangleMesh") else mesh
        if i in assembled_indices:
            pass
        elif i == pred_index:
            m.paint_uniform_color([0.0, 0.0, 1.0])
        else:
            m.paint_uniform_color([0.7, 0.7, 0.7])
        out_meshes.append(m)
    out_meshes.append(meshes[-1])
    o3d.visualization.draw_geometries(out_meshes)

def visualize_result_mj(
    meshes,
    mesh_paths,
    mesh_orientations,
    centers,
    assembled_indices,
    pred_index,
    assembled_alpha=0.3
):
    global _mj_renderer
    if _mj_renderer is None:
        parts = []
        for i, (path, ori_deg, c_mm) in enumerate(zip(mesh_paths, mesh_orientations, centers)):
            parts.append({
                "name": f"part_{i}",
                "file": os.path.abspath(path),
                "center_mm": [float(c_mm[0]), float(c_mm[1]), float(c_mm[2])],
                "euler_deg": list(map(float, ori_deg))
            })
        _mj_renderer = _MJRenderer(parts, assembled_alpha=assembled_alpha, anonymize_assets=True)

    _mj_renderer.update_colors(meshes, assembled_indices, pred_index)
