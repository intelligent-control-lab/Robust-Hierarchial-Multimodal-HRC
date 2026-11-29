import sys
from ultralytics import YOLO
import matplotlib.pyplot as plt
import cv2
import numpy as np
import pyrealsense2 as rs
import open3d as o3d
import copy
from scipy.spatial import cKDTree
from yolo_6d_pose import Yolo6DPose
from hard_mesh import generate_hard_mesh_data
import math
from GCN import build_node_features, build_edge_index, GCN,train_model, predict_next
from visualize import visualize_result_o3d, visualize_result_mj
import time
import rospy
from std_msgs.msg import String, Bool
from geometry_msgs.msg import PoseArray, Pose
from scipy.spatial.transform import Rotation as R
from math import atan2, asin, copysign, pi
from hard_mesh import meshes, mesh_paths, mesh_orientations
from gestrue import wait_for_ok_window

def cam_frame_to_base_frame(object_pose_in_camera, mode="parallel"):
    """
    将相机坐标系下的物体位姿转换到基坐标系下
    参数:
        object_pose_in_camera: (4x4 matrix 或 1x3 vector pos)
        mode: 选择使用哪一个 T
            "hard1"    -> 第一个硬编码 T
            "parallel" -> 平行用的 T
            "parallel_inv" -> 平行的反向 T
            "handeye"  -> 手眼标定的 T (默认)
    """
    pos_only = False
    if object_pose_in_camera.shape == (3,):
        pos_only = True
        translation = object_pose_in_camera
        object_pose_in_camera = np.eye(4)
        object_pose_in_camera[:3, 3] = translation

    if mode == "hard1":
        T = np.array([[0, -0.743, 0.669, 0.047],
                      [-1, 0, 0, 0.055],
                      [0, -0.669, -0.743, 0.46],
                      [0, 0, 0, 1]])
    elif mode == "parallel":
        T = np.array([[0,  0.9046,  -0.4262,  0.5540],
                      [-0.9962,   0.0372,  0.0789, -0.4015],
                      [-0.0872,  -0.4246,  -0.9012, 1.0322],
                      [0, 0, 0, 1]])
    elif mode == "parallel_inv":
        T = np.array([[0,  -0.9046,  0.4262,  -0.5540],
                      [-0.9962,   0.0372,  0.0789, -0.4015],
                      [-0.0872,  -0.4246,  -0.9012, 1.0322],
                      [0, 0, 0, 1]])
    elif mode == "handeye":
        T = np.array([[0.33975,  0.547715,  0.764577,  -0.360641],
                      [-0.035253,  0.819779,  -0.571594, 0.192887],
                      [-0.939855,  0.167245,  0.297828, -0.0],
                      [0, 0, 0, 1]])
    else:
        raise ValueError(f"Unknown mode: {mode}")

    object_pos_in_base_hom = T @ object_pose_in_camera
    if pos_only:
        object_pos_in_base_hom[:3, :3] = np.eye(3)
    return object_pos_in_base_hom

class Realsense():
    def __init__(self, depth_scale = 0.001):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        # Configure streams: RGB and depth
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        self.profile = self.pipeline.start(self.config)
        self.device = self.profile.get_device()
        self.depth_sensor = self.device.first_depth_sensor()
        self.depth_scale = self.depth_sensor.get_depth_scale()
        self.depth_stream = self.profile.get_stream(rs.stream.depth).as_video_stream_profile()
        self.color_stream = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        depth_intrinsics = self.depth_stream.get_intrinsics()
        color_intrinsics = self.color_stream.get_intrinsics()
        downscale = 1
        self.align_to = rs.stream.color
        self.align = rs.align(self.align_to)
        self.K = np.array([[color_intrinsics.fx * downscale, 0, color_intrinsics.ppx * downscale],
                           [0, color_intrinsics.fy * downscale, color_intrinsics.ppy * downscale],
                           [0, 0, 1]])

    def get_frames(self):
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        aligned_depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        depth_image = np.asanyarray(aligned_depth_frame.get_data())
        depth_image = (depth_image.astype(np.float32) * self.depth_scale / 0.001).astype(int) #convert to mm if it is in cm
        color_image = np.asanyarray(color_frame.get_data())
        return color_image, depth_image

    def stop(self):
        self.pipeline.stop()

def draw_all_objects(mesh_transform_list, refresh_rate=0.5):
    geometries = []
    colors = plt.colormaps.get_cmap("tab10").resampled(len(mesh_transform_list))

    centers = []      # 保存每个 mesh 的中心点
    labels = []       # 保存每个 mesh 的类别（如 long/short/wheel）

    for i, (transformation, mesh, label) in enumerate(mesh_transform_list):
        if mesh is None:
            mesh_copy = o3d.geometry.TriangleMesh.create_box(width=100, height=100, depth=10)
        else:
            mesh_copy = copy.deepcopy(mesh)

        bbox = mesh_copy.get_axis_aligned_bounding_box()
        x_extent = bbox.get_extent()[0]
        if x_extent < 1.0:
            mesh_copy.scale(1000, center=[0, 0, 0])
            print("[INFO] Mesh scaled from m to mm.")

        transformation_mm = transformation.copy()
        transformation_mm[:3, 3] = transformation[:3, 3] * 1000  # Convert from m to mm
        mesh_copy.transform(transformation_mm)

        rgb = colors(i)[:3]
        mesh_copy.paint_uniform_color(rgb)
        mesh_copy.compute_vertex_normals()
        geometries.append(mesh_copy)

        center_world = mesh_copy.get_center()
        center_world_m = center_world / 1000.0  # mm → m

        centers.append(center_world_m)
        labels.append(label)

        print(f"[INFO] Object {i} ({label}) center: "
              f"(x={center_world_m[0]:.3f}, y={center_world_m[1]:.3f}, z={center_world_m[2]:.3f}) m")

        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=150)
        frame.transform(transformation_mm)
        geometries.append(frame)

    # ✅ 计算距离（以 Object 0 为原点）
    origin = centers[0]
    relative_positions_mm = {}

    for i, center in enumerate(centers):
        rel = center - origin  # 差值（单位：米）
        x_mm = -rel[1] * 1000   # 原 y → 新 x，反向并换单位
        y_mm = rel[0] * 1000    # 原 x → 新 y，换单位
        z_mm = rel[2] * 1000    # z 不变，仅单位转换
        key = f"Object {i} ({labels[i]})"
        relative_positions_mm[key] = [round(x_mm, 2), round(y_mm, 2), round(z_mm, 2)]

    return relative_positions_mm, centers, labels

def match_objects(relative_positions_mm, index_to_label, long_relative_positions, short_relative_positions, z_thresh=85.0, xy_thresh=80.0, x_thresh = 100):
    """
    匹配感知到的物体和硬编码位置，返回匹配的结果
    :param relative_positions_mm: 感知到的物体相对坐标（单位 mm）
    :param index_to_label: 所有模型的 index → label 映射（如 2 → "short"）
    :param long_relative_positions: 所有模型的标准位置
    :param z_thresh: z 轴误差允许范围
    :param xy_thresh: x 和 y 轴误差允许范围
    :return: dict[str, int or None]，如 "Object 2 (short)" → 2
    """
    matched = {}
    def key_label(k: str) -> str:
        return k.split("(")[-1].strip(")").lower()

    keys_all = list(relative_positions_mm.keys())

    # ---------- 规则：当检测数为 1 或 2 时，必须是 long/short；wheel 必须剔除 ----------
    if len(keys_all) in (1, 2):
        labels_all = [key_label(k) for k in keys_all]

        # 1) 单目标但仅 wheel：直接置 None 并返回
        if len(keys_all) == 1 and labels_all[0] == "wheel":
            matched[keys_all[0]] = None
            print("[RULE] Single detection is wheel -> skip matching, set None.")
            return matched

        # 2) 两目标里含 wheel：剔除 wheel，仅对 non-wheel 做匹配；wheel 置 None
        wheel_keys = [k for k in keys_all if key_label(k) == "wheel"]
        for wk in wheel_keys:
            matched[wk] = None
        work_keys = [k for k in keys_all if k not in wheel_keys]

        if len(work_keys) == 0:
            # 两个都是 wheel 的极端情况：都置 None 返回
            print("[RULE] Two detections both wheel -> skip matching, set None for both.")
            return matched

        # 用剔除 wheel 后的子集进行后续逻辑
        rel_mm = {k: relative_positions_mm[k] for k in work_keys}
    else:
        # >2 的情况，不强制剔除 wheel，走通用逻辑
        rel_mm = dict(relative_positions_mm)

    # ---------- 选择参考库（锚点 = 第一只 non-wheel） ----------
    keys = list(rel_mm.keys())
    if not keys:
        return matched

    anchor_key = keys[0]
    anchor_label = key_label(anchor_key)
    ref_positions = short_relative_positions if anchor_label == "short" else long_relative_positions
    print(f"[ANCHOR] first detected = {anchor_key} -> ref = "
          f"{'short_relative_positions' if anchor_label=='short' else 'long_relative_positions'}")

    # ===== 两个目标特例（long + short），且不含 wheel（前面已经剔除了 wheel）=====
    FIXED_LONG_INDEX  = 1 # TODO: 根据你的工程真实索引调整
    FIXED_SHORT_INDEX = 3  # TODO: 根据你的工程真实索引调整

    if len(keys) == 2:
        key_long  = next((k for k in keys if "(long)"  in k), None)
        key_short = next((k for k in keys if "(short)" in k), None)

        if key_long and key_short:
            rel_short = rel_mm[key_short]  # [x,y,z]
            rel_long  = rel_mm[key_long]
            sx, sy, sz = map(float, rel_short)
            lx, ly, lz = map(float, rel_long)

            if ref_positions is long_relative_positions:
                # long 作锚：在 ref（long 相对库）里只找 short 的 idx
                for idx, mesh_pose in ref_positions.items():
                    if index_to_label.get(idx) != "short":
                        continue
                    mx, mz, my = mesh_pose
                    mx, my, mz = float(mx), float(my), float(mz)
                    dx, dy, dz = abs(mx - sx), abs(my - sy), abs(mz - sz)
                    if abs(dx - 220.0) < 25 and dy < xy_thresh and dz < z_thresh:
                        matched[key_short] = idx
                        matched[key_long]  = FIXED_LONG_INDEX
                        print(f"🔁 结构成立（long锚）：{key_short}→{idx}（short），{key_long}→{FIXED_LONG_INDEX}（long固定）")
                        return matched

            else:
                # short 作锚：在 ref（short 相对库）里只找 long 的 idx
                for idx, mesh_pose in ref_positions.items():
                    if index_to_label.get(idx) != "long":
                        continue
                    mx, mz, my = mesh_pose
                    mx, my, mz = float(mx), float(my), float(mz)
                    dx, dy, dz = abs(mx - lx), abs(my - ly), abs(mz - lz)
                    if abs(dx - 220.0) < 25 and dy < xy_thresh and dz < z_thresh:
                        matched[key_long]  = idx
                        matched[key_short] = FIXED_SHORT_INDEX
                        print(f"🔁 结构成立（short锚）：{key_long}→{idx}（long），{key_short}→{FIXED_SHORT_INDEX}（short固定）")
                        return matched

    # 1️⃣ 第一次匹配（所有物体跑一遍）
    for key, rel_pose in relative_positions_mm.items():
        if key in matched:
            continue
        matched[key] = try_match(key, rel_pose, index_to_label, ref_positions, xy_thresh, z_thresh)

    special_match(matched, relative_positions_mm, index_to_label, ref_positions, x_thresh, z_thresh)

    return matched
def try_match(key, rel_pose, index_to_label, ref_positions, xy_thresh, z_thresh):
    label = key.split("(")[-1].strip(")")
    candidates = [idx for idx, lbl in index_to_label.items() if lbl == label]

    for idx in candidates:
        if idx not in ref_positions:
            continue

        mesh_pose = ref_positions[idx]
        mesh_x, mesh_y, mesh_z = mesh_pose[0], mesh_pose[2], mesh_pose[1]

        x_diff = abs(mesh_x - rel_pose[0])
        y_diff = abs(mesh_y - rel_pose[1])
        z_diff = abs(mesh_z - rel_pose[2])

        if label == "wheel":
            if x_diff <= xy_thresh and y_diff <= xy_thresh:
                return idx
        else:
            if z_diff <= z_thresh and x_diff <= xy_thresh and y_diff <= xy_thresh:
                return idx

    return None
def special_match(matched, relative_positions_mm, index_to_label, ref_positions, xy_thresh=100.0, z_thresh=85.0):
    """
    针对未匹配的物体进行兜底匹配（动态更新 used_indices，避免重复）
    """
    for key in [k for k, v in matched.items() if v is None]:
        rel_pose = relative_positions_mm[key]
        label = key.split("(")[-1].strip(")")

        # 🔁 实时更新 matched 中已用 index，防止复用
        used_indices = set(filter(lambda x: x is not None, matched.values()))
        candidates = [
            idx for idx, lbl in index_to_label.items()
            if lbl == label and idx not in used_indices and idx in ref_positions
        ]

        best_match = None
        best_score = -1.0

        print(f"\n🔁 Fallback match for {key}...")

        for idx in candidates:
            mesh_pose = ref_positions[idx]
            mesh_x, mesh_y, mesh_z = mesh_pose[0], mesh_pose[2], mesh_pose[1]

            z_diff = abs(mesh_z - rel_pose[2])
            x_diff = abs(mesh_x - rel_pose[0])
            y_diff = abs(mesh_y - rel_pose[1])

            print(f"↪️ index {idx} | mesh: {[mesh_x, mesh_y, mesh_z]} | "
                  f"x_diff={x_diff:.2f}, y_diff={y_diff:.2f}, z_diff={z_diff:.2f}")

            if label == "long":
                if y_diff <= xy_thresh and x_diff > best_score:
                    best_score = x_diff
                    best_match = idx
            else:
                in_range = z_diff <= z_thresh and x_diff <= xy_thresh and y_diff <= xy_thresh
                if in_range:
                    best_match = idx
                    break
                elif best_match is None and y_diff <= xy_thresh:
                    best_match = idx  # fallback

        matched[key] = best_match
        if best_match is not None:
            print(f"✅ Fallback match success: {key} ➜ index {best_match}")
        else:
            print(f"❌ Still no match: {key}")

def visualize_hard_mesh_matching(assembled_indices, meshes, mesh_paths, index_to_label): #阻塞式
    """
    根据匹配结果将 hard_mesh 上色并显示：
        - 匹配成功：保持原色；
        - 未匹配：置灰。
    """
    colored_meshes = []
    assembled_indices = set(filter(lambda x: x is not None, assembled_indices.values()))

    for i, mesh in enumerate(meshes[:-1]):  # 跳过坐标轴
        mesh_copy = copy.deepcopy(mesh)
        if i in assembled_indices:
            # print(f"[MATCHED] Index {i} ({index_to_label[i]}) 保持原色")
            pass  # 不变色
        else:
            mesh_copy.paint_uniform_color([0.7, 0.7, 0.7])
            # print(f"[UNMATCHED] Index {i} ({index_to_label[i]}) 置灰")

        colored_meshes.append(mesh_copy)

    colored_meshes.append(meshes[-1])  # 加入坐标轴
    o3d.visualization.draw_geometries(colored_meshes)

rospy.init_node('perception_node', anonymous=True)

build_pub = rospy.Publisher('build', String, queue_size=10, latch=True)
pose_array_pub = rospy.Publisher('pose', PoseArray, queue_size=30, latch=True)
wheel_pub = rospy.Publisher('wheel_flag', Bool, queue_size=2, latch=True)


def send_build_to_ros(build: str):
    print(f"**************************BUILD: {build} *******************")
    rospy.loginfo(f"[BUILD] {build}")
    build_pub.publish(build)

def send_wheel_flag_to_ros(wheel_detected: Bool):
    print(f"**************************WHEELFLAG: {wheel_detected} *******************")
    rospy.loginfo(f"[WHEEL_FALG] {wheel_detected}")
    wheel_pub.publish(wheel_detected)

def send_pose_array_to_ros(T_list, frame_id='base'):
    """一次性发布多个 4x4 位姿为 PoseArray"""
    poses = [T_to_Pose(T) for T in T_list]

    print("**************************Pose:*******************")
    print(poses)
    print(f"[DEBUG] Got {len(poses)} poses (frame_id={frame_id}).")
    print(f"[FLAGS] wheel_detected={wheel_detected}")
    arr = PoseArray()
    arr.poses = []
    for i, pose in enumerate(poses):
        print(f"Pose {i}: {pose}")
        p = Pose()
        p.position.x = pose['position']['x']
        p.position.y = pose['position']['y']
        p.position.z = pose['position']['z']
        p.orientation.x = pose['orientation']['x']
        p.orientation.y = pose['orientation']['y']
        p.orientation.z = pose['orientation']['z']
        p.orientation.w = pose['orientation']['w']
        arr.poses.append(p)

    arr.header.stamp = rospy.Time.now()
    arr.header.frame_id = frame_id
    rospy.loginfo(f"[POSE] {arr}")
    pose_array_pub.publish(arr)

    print(f"[ROS] Published {len(arr.poses)} poses to /pose ")


def quaternion_from_matrix(matrix):
    r = R.from_matrix(matrix[:3, :3])
    return r.as_quat()  # 返回 [x, y, z, w]
def T_to_Pose(T):
    """4x4 齐次矩阵 -> geometry_msgs/Pose"""
    p = T[:3, 3]
    qx, qy, qz, qw = quaternion_from_matrix(T)
    return {
        "position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
        "orientation": {"x": float(qx), "y": float(qy), "z": float(qz), "w": float(qw)}
    }

def make_Tobj_tcp(offset_z=0.05):
    T = np.eye(4, dtype=float)
    T[2, 3] = offset_z
    return T
def normalize_angle(a):
    # wrap to (-pi, pi]
    return (a + pi) % (2*pi) - pi

def quat_to_euler_xyz(qx, qy, qz, qw):
    """
    四元数 -> RPY(roll, pitch, yaw)，绕X->Y->Z 的 Tait-Bryan 角
    公式与常用的 ZYX 提取一致：返回 roll(X), pitch(Y), yaw(Z)
    """
    # roll (x-axis rotation)
    sinr_cosp = 2.0 * (qw*qx + qy*qz)
    cosr_cosp = 1.0 - 2.0 * (qx*qx + qy*qy)
    roll = atan2(sinr_cosp, cosr_cosp)

    # pitch (y-axis rotation)
    sinp = 2.0 * (qw*qy - qz*qx)
    if abs(sinp) >= 1:
        pitch = copysign(pi/2, sinp)  # clamp
    else:
        pitch = asin(sinp)

    # yaw (z-axis rotation)
    siny_cosp = 2.0 * (qw*qz + qx*qy)
    cosy_cosp = 1.0 - 2.0 * (qy*qy + qz*qz)
    yaw = atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw

def euler_xyz_to_quat(roll, pitch, yaw):
    """
    RPY(XYZ) -> 四元数 (x,y,z,w)
    """
    cr = np.cos(roll/2.0); sr = np.sin(roll/2.0)
    cp = np.cos(pitch/2.0); sp = np.sin(pitch/2.0)
    cy = np.cos(yaw/2.0);   sy = np.sin(yaw/2.0)

    qw = cr*cp*cy + sr*sp*sy
    qx = sr*cp*cy - cr*sp*sy
    qy = cr*sp*cy + sr*cp*sy
    qz = cr*cp*sy - sr*sp*cy
    return qx, qy, qz, qw

def quaternion_from_matrix(T):
    """和你现在用的一样的接口：4x4 -> (qx,qy,qz,qw)。若你已有该函数，可直接删掉这个。"""
    M = np.array(T, dtype=np.float64, copy=False)[:3,:3]
    t = np.trace(M)
    if t > 0.0:
        t = np.sqrt(1.0 + t)
        qw = 0.5 * t
        t = 0.5 / t
        qx = (M[2,1] - M[1,2]) * t
        qy = (M[0,2] - M[2,0]) * t
        qz = (M[1,0] - M[0,1]) * t
    else:
        i = np.argmax([M[0,0], M[1,1], M[2,2]])
        if i == 0:
            t = np.sqrt(1.0 + M[0,0] - M[1,1] - M[2,2])
            qx = 0.5 * t
            t = 0.5 / t
            qy = (M[0,1] + M[1,0]) * t
            qz = (M[0,2] + M[2,0]) * t
            qw = (M[2,1] - M[1,2]) * t
        elif i == 1:
            t = np.sqrt(1.0 + M[1,1] - M[0,0] - M[2,2])
            qy = 0.5 * t
            t = 0.5 / t
            qx = (M[0,1] + M[1,0]) * t
            qz = (M[1,2] + M[2,1]) * t
            qw = (M[0,2] - M[2,0]) * t
        else:
            t = np.sqrt(1.0 + M[2,2] - M[0,0] - M[1,1])
            qz = 0.5 * t
            t = 0.5 / t
            qx = (M[0,2] + M[2,0]) * t
            qy = (M[1,2] + M[2,1]) * t
            qw = (M[1,0] - M[0,1]) * t
    return qx, qy, qz, qw
def _edge_angle_signed_deg_vertical(p1, p2):
    """
    线段(p1->p2)相对【垂直方向】的有符号夹角，单位度。
    约定：
      - 以图片底边向右为 +x；把图像y轴翻成数学坐标 (y向上)
      - 垂直为 0°
      - 向左倾为正，向右倾为负
      - 返回范围 [-90, 90]
    """
    dx = float(p2[0] - p1[0])
    dy_img = float(p2[1] - p1[1])
    dy = -dy_img  # 图像y向下，取反变成数学坐标y向上

    alpha = math.degrees(math.atan2(dy, dx))  # 与+X的夹角 (-180, 180]
    # 去除线段方向（把 180° 等价起来），得到 [0, 180)
    alpha180 = (alpha % 180.0 + 180.0) % 180.0
    # 相对垂直(90°)的偏离：左倾为正、右倾为负，范围(-90, 90)
    theta = alpha180 - 90.0
    # 数值稳健收敛到 [-90, 90]
    if theta > 90.0:
        theta -= 180.0
    if theta < -90.0:
        theta += 180.0
    return float(theta)

def _poly_long_side_angle_signed_deg(poly8):
    """
    poly8: [x1,y1,x2,y2,x3,y3,x4,y4]
    取四边中“最长边”，计算其相对垂直方向的有符号夹角（左正右负，-90..90）
    """
    pts = np.asarray(poly8, dtype=float).reshape(-1, 2)  # (4,2)
    edges = [(pts[i], pts[(i+1) % 4]) for i in range(4)]
    lens2 = [np.sum((b - a) ** 2) for a, b in edges]
    i_long = int(np.argmax(lens2))
    return _edge_angle_signed_deg_vertical(*edges[i_long])
def _poly_center(poly8):
    pts = np.asarray(poly8, dtype=float).reshape(-1, 2)
    return pts.mean(axis=0)

def _dedup_by_center(polys, confs, min_dist=25.0):
    """
    按置信度从高到低，基于中心点距离去重，返回筛后的索引列表
    """
    order = np.argsort(-confs)  # 高->低
    keep = []
    centers = []
    for i in order:
        ci = _poly_center(polys[i])
        if all(np.linalg.norm(ci - cj) >= min_dist for cj in centers):
            keep.append(i)
            centers.append(ci)
    return keep

def get_long_yaws_from_obb(color_image, obb_model, conf=0.25, imgsz=640, topk=2, dedup_dist=25.0):
    res = obb_model.predict(source=color_image, imgsz=imgsz, conf=conf, verbose=False)
    yaws = []
    for r in res:
        if not hasattr(r, "obb") or r.obb is None:
            continue
        names  = r.names
        polys  = r.obb.xyxyxyxy.cpu().numpy()          # (N, 8)
        cls    = r.obb.cls.int().cpu().numpy()         # (N,)
        confs  = r.obb.conf.float().cpu().numpy()      # (N,)
        # 只保留 long
        idxs = [i for i, c in enumerate(cls) if names[int(c)] == "long"]
        if not idxs:
            continue
        polys_l  = polys[idxs]
        confs_l  = confs[idxs]

        # 去重
        kept = _dedup_by_center(polys_l, confs_l, min_dist=dedup_dist)
        polys_l = polys_l[kept]
        confs_l = confs_l[kept]

        # 只取前 topk（置信度高）
        order = np.argsort(-confs_l)[:topk]
        polys_l = polys_l[order]

        # 固定排序：按中心 x 从左到右（方便后续一一对应）
        centers = np.array([_poly_center(p) for p in polys_l])
        left2right = np.argsort(centers[:, 0])
        polys_l = polys_l[left2right]

        # 计算角度（你现在的函数：相对垂直方向，左正右负，范围 [-90, 90]）
        for poly8 in polys_l:
            yaws.append(_poly_long_side_angle_signed_deg(poly8))

    return yaws

if __name__ == "__main__":
    K = np.load("rebuild/camera_intrinsics.npy")
    depth_scale = 0.001  # 0.01 for realsense d405, 0.001 for d435
    realsense = Realsense(depth_scale= depth_scale)

    model = None
    DRAW_REPEAT = 2
    edge_index = None
    x_base = None

    assembled_indices_running = set()

    pose_perception = Yolo6DPose(K, YOLO("rebuild/runs/seg.pt"))
    angle_perception = Yolo6DPose(K, YOLO("rebuild/runs/obb.pt"))

    mesh_long  = o3d.io.read_triangle_mesh("rebuild/stls/long.STL")
    mesh_short = o3d.io.read_triangle_mesh("rebuild/stls/short.STL")
    mesh_wheel = o3d.io.read_triangle_mesh("rebuild/stls/wheel.STL")

    assembled_indices = []
    Tb_list = []

    T_COMP = np.array([
        [0.29709985, -0.31801896, -0.90033084, 0.75327992],
        [0.87344779, -0.29043284, 0.39081673, -0.39448322],
        [-0.38577277, -0.90250358, 0.19148541, -0.55785875],
        [0., 0., 0., 1.]
    ], dtype=float)

    for i in range(50):
        color_image,depth_image = realsense.get_frames()
    while True:
        print("Raise an OK gesture to start perception. Press 'q' to cancel.")
        ok = wait_for_ok_window(external=(realsense.pipeline, realsense.align))
        if not ok:
            print("[CANCEL] Gesture gate canceled. Exit.")
            sys.exit(0)
        color_image,depth_image = realsense.get_frames()

        object_classes = [
            ("long",  mesh_long),
            ("short", mesh_short),
            ("wheel",   mesh_wheel),
        ]
        # —— 先从 angle_perception 里拿 YOLO OBB 模型
        if hasattr(angle_perception, "model"):
            obb_model = angle_perception.model
        elif hasattr(angle_perception, "detector"):
            obb_model = angle_perception.detector
        elif hasattr(angle_perception, "yolo"):
            obb_model = angle_perception.yolo
        else:
            obb_model = YOLO("rebuild/runs/obb.pt")  # 兜底

        # —— 提取每个 long 的 yaw（单位：度，0..90）
        long_yaws_deg = get_long_yaws_from_obb(color_image, obb_model, conf=0.25, imgsz=640)
        print("[ANGLE] long yaw (deg, vertical=0°, left + / right -, range -90..90):",
              long_yaws_deg)
        if long_yaws_deg:
            last_yaw = float(long_yaws_deg[-1])
            print("last long yaw (deg):", last_yaw)
        else:
            last_yaw = None
            print("no long detected this frame")

        pose_mesh_pairs = []
        for cls_name, mesh in object_classes:
            poses, _ = pose_perception.get_6d_pose(
                color_image,
                depth_image,
                mesh,
                cls_name,
                visualize=True
            )

            long_pose_list = []
            wheel_detected = False
            wheel_count = 0

            if poses:
                pose_mesh_pairs.extend(
                    [[cam_frame_to_base_frame(p), mesh, cls_name] for p in poses]
                )

            for p in poses:
                Tb_obj = cam_frame_to_base_frame(p, mode="handeye")  # 相机→基座
                Tb_objf = Tb_obj

                Tb_obj_real = T_COMP @ Tb_objf

                # --- 1) 平移部分 ---
                pos = Tb_obj_real[:3, 3]

                # --- 2) 旋转矩阵 -> 四元数 (x,y,z,w) ---
                quat = R.from_matrix(Tb_obj_real[:3, :3]).as_quat()
                qx, qy, qz, qw = quat
                print("[REAL POSE]", qx, ",", qy, ",", qz, ",", qw)

                # --- 3) 四元数 -> RPY (deg) ---
                roll, pitch, yaw = R.from_quat(quat).as_euler('xyz', degrees=True)
                roll_new = 180.0
                pitch_new = 0.0
                # yaw_new = yaw + 3
                yaw_new = last_yaw
                r_new = R.from_euler('xyz', [roll_new, pitch_new, yaw_new], degrees=True)
                q_new_xyzw = r_new.as_quat()  # [x, y, z, w]

                # --- 5) 更新 Tb_obj_real 的旋转部分 ---
                Tb_obj_real[:3, :3] = r_new.as_matrix()
                print("[REAL POSE]", T_to_Pose(Tb_obj_real), yaw_new)

            # ⭐ 如果是 long，就加入列表
                if cls_name == "long":
                    long_pose_list.append(Tb_obj_real.copy())
                    # send_wheel_flag_to_ros(Bool(wheel_detected))

                if cls_name == "wheel":
                    wheel_count += 1
                    if wheel_count == 2:
                        wheel_detected = True
                        send_wheel_flag_to_ros(Bool(wheel_detected))
                    else:
                        wheel_detected = False
                        send_wheel_flag_to_ros(Bool(wheel_detected))


            # ⭐ 一次性发布所有 long 的位姿
            if cls_name == "long" and long_pose_list:
                send_pose_array_to_ros(long_pose_list, frame_id="base")

        if pose_mesh_pairs:
            for _ in range(DRAW_REPEAT - 1):
                draw_all_objects(pose_mesh_pairs)  # 多次热身
                time.sleep(0.1)
            relative_positions_mm, centers, labels = draw_all_objects(pose_mesh_pairs)

        long_relative_positions, short_relative_positions, index_to_label = generate_hard_mesh_data(meshes, mesh_paths)

        matched = match_objects(
            relative_positions_mm,
            index_to_label,
            long_relative_positions,
            short_relative_positions
        )

        print("\n🧩 Matching results:")
        for obj, idx in matched.items():
            if idx is not None:
                print(f"{obj} ➜ ✅ index {idx} ({index_to_label[idx]})")
                if idx not in assembled_indices:
                    assembled_indices.append(idx)  # ✅ 记录成功匹配的组件
            else:
                print(f"{obj} ➜ ❌ No match found")

        # visualize_hard_mesh_matching(matched, meshes, mesh_paths, index_to_label) # 阻塞，实时
        # visualize_hard_mesh_matching(assembled_indices, meshes, mesh_paths, index_to_label)  # 阻塞,补偿

        # 仅统计 non-wheel 的索引
        nonwheel_indices = [
            idx for (k, idx) in matched.items()
            if idx is not None and index_to_label.get(idx) in ("long", "short")
        ]
        nonwheel_count = len(nonwheel_indices)
        # 新增：收集 wheel 的索引（用于展示）
        wheel_indices = [
            idx for (k, idx) in matched.items()
            if idx is not None and index_to_label.get(idx) == "wheel"
        ]
        # 含不含 wheel 不重要；只看非 wheel 数量
        if nonwheel_count <= 2:
            # —— 无记忆：只用本帧匹到的 non-wheel 索引；不动历史
            working_set = set(nonwheel_indices)
            print(
                f"[GCN] Stateless 模式：非 wheel 数={nonwheel_count}（≤2），使用本帧 {sorted(working_set)} 进行预测；历史不更新（保留 {len(assembled_indices_running)}）")
        else:
            # —— 记忆模式：把本帧的 non-wheel 和 wheel 一起并入历史
            newly_added = [i for i in (nonwheel_indices + wheel_indices) if i not in assembled_indices_running]

            # 记住 long/short + wheel
            assembled_indices_running.update(nonwheel_indices)
            assembled_indices_running.update(wheel_indices)

            # working_set 用“历史全集”（含 wheel）
            working_set = set(assembled_indices_running)
            if newly_added:
                print(f"[GCN] Memory 模式：新并入 {newly_added} → 历史累计 {len(assembled_indices_running)} 件")
            else:
                print(f"[GCN] Memory 模式：本帧无新增 → 历史累计 {len(assembled_indices_running)} 件")



        if model is None:
            TOTAL_PARTS = len(meshes) - 1

            centers_hard_mm = [
                np.array(meshes[i].get_axis_aligned_bounding_box().get_center(), dtype=float)
                for i in range(TOTAL_PARTS)  # 跳过坐标轴
            ]
            labels_hard = [
                ("long" if "long" in p else ("short" if "short" in p else "wheel"))
                for p in mesh_paths[:TOTAL_PARTS]
            ]
            x_base = build_node_features(centers_hard_mm, labels_hard, assembled_indices=[])
            edge_index = build_edge_index(centers_hard_mm)
            model = GCN(in_channels=x_base.shape[1], hidden_channels=32)
            train_model(model, x_base, edge_index, centers_hard_mm, labels_hard)
            print(f"[INFO] GCN 初始化完毕（模板节点 {TOTAL_PARTS} 个）")

        if len(working_set) < TOTAL_PARTS:
            x_current = build_node_features(centers_hard_mm, labels_hard, list(working_set))
            pred_index = predict_next(
                model,
                x_current,
                edge_index,
                centers_hard_mm,
                list(working_set),
                labels_hard,
                rng_seed=None
            )
            if pred_index is not None:
                print(f"[RESULT] Next predicted part label: {labels_hard[pred_index]} (index={pred_index})")
                send_build_to_ros(labels_hard[pred_index])
        else:
            pred_index = None
            print(f"✅ 已拼装 {len(working_set)}/{TOTAL_PARTS}（全部完成）")

        # visualize_result_o3d(meshes, assembled_indices, pred_index)
        visualize_result_mj(meshes, mesh_paths, mesh_orientations, centers_hard_mm, list(working_set), pred_index)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
