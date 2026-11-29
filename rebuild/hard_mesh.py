import os
import open3d as o3d
import numpy as np

# ---------- 1) 真实尺寸（单位：mm；改这里就够了） ----------
L_LONG  = 350          # long 的轴向长度
L_SHORT = 150          # short 的轴向长度
DIAM    = 80           # 两种圆柱统一直径
GAP_X   = 0            # 水平方向留缝，可设 0
GAP_Z   = 0            # 竖直方向留缝，可设 0

R = DIAM / 2                               # 半径
X_RIGHT = L_SHORT + DIAM + GAP_X           # 右侧 long 轴线 x 坐标
X_MID   = X_RIGHT / 2                      # short 轴线 x 坐标（两 long 中点）
Z_TOP   =  L_LONG/2 + R + GAP_Z            # 上 short 轴线 z 坐标
Z_BOT   = -Z_TOP                           # 下 short 轴线 z 坐标

mesh_paths = []
mesh_orientations = []

def load_mesh(path, color, rot_deg_xyz, trans_xyz):
    mesh = o3d.io.read_triangle_mesh(path)

    mesh.translate(-mesh.get_center(), relative=True)

    Rm = o3d.geometry.get_rotation_matrix_from_xyz(np.radians(rot_deg_xyz))
    T  = np.eye(4)
    T[:3, :3] = Rm
    T[:3, 3]  = trans_xyz
    mesh.transform(T)

    mesh.paint_uniform_color(color)
    mesh_paths.append(path)
    mesh_orientations.append(rot_deg_xyz)
    return mesh

meshes = [
    load_mesh("rebuild/stls/long.STL",  [1,1,0],     [0,0,0],       [0,0,0]),             # long [0.0,-0.5,0.0] 下左长
    load_mesh("rebuild/stls/long.STL",  [1,1,0],     [0,0,0],       [X_RIGHT,0,0]),       # long [230.0,-0.5,0.0]
    load_mesh("rebuild/stls/short.STL", [1,0.5,0.8], [0,90,0],      [X_MID,0,Z_TOP]),     # short [115.0,-0.5,215.4]
    load_mesh("rebuild/stls/short.STL", [1,0.5,0.8], [0,90,0],      [X_MID,0,Z_BOT]),     # short [115.0,-0.5,-214.6]

    load_mesh("rebuild/stls/short.STL", [1, 0.5, 0.8], [90, 0, 0], [0, 115, Z_BOT]),            # short [-0.4,115.0,-215.5]
    load_mesh("rebuild/stls/short.STL", [1, 0.5, 0.8], [90, 0, 0], [0, 115, -Z_BOT]),           # short [-0.4,115.0,214.5]
    load_mesh("rebuild/stls/short.STL", [1, 0.5, 0.8], [90, 0, 0], [X_RIGHT, 115, Z_BOT]),      # short [229.6,115.0,-215.5]
    load_mesh("rebuild/stls/short.STL", [1, 0.5, 0.8], [90, 0, 0], [X_RIGHT, 115, -Z_BOT]),     # short [229.6,115.0,214.5]

    load_mesh("rebuild/stls/long.STL", [1, 1, 0], [0, 0, 0], [0, 230, 0]),                # long [0.0,229.5,0.0]
    load_mesh("rebuild/stls/long.STL", [1, 1, 0], [0, 0, 0], [X_RIGHT, 230, 0]),          # long [230.0,229.5,0.0]
    load_mesh("rebuild/stls/short.STL", [1, 0.5, 0.8], [0, 90, 0], [X_MID, 230, Z_TOP]),  # short [115.0,229.5,215.4]
    load_mesh("rebuild/stls/short.STL", [1, 0.5, 0.8], [0, 90, 0], [X_MID, 230, Z_BOT]),  # short [115.0,229.5,-214.6]

    load_mesh("rebuild/stls/wheel.STL", [0.2, 1, 0.2], [0, 90, 0], [-70, 0, Z_BOT]),      # wheel [-70.0,0.0,-212.6]
    load_mesh("rebuild/stls/wheel.STL", [0.2, 1, 0.2], [0, 90, 0], [-70, 0, -Z_BOT]),     # wheel [-70.0,0.0,217.4]
    load_mesh("rebuild/stls/wheel.STL", [0.2, 1, 0.2], [0, 90, 0], [X_RIGHT+70, 0, Z_BOT]), # wheel [300.0,0.0,-212.6]
    load_mesh("rebuild/stls/wheel.STL", [0.2, 1, 0.2], [0, 90, 0], [X_RIGHT+70, 0, -Z_BOT]),# wheel [300.0,0.0,217.4]

    o3d.geometry.TriangleMesh.create_coordinate_frame(size=50)
]
def generate_hard_mesh_data(meshes, mesh_paths):
    long_relative_positions = {}
    short_relative_positions = {}
    index_to_label = {}
    mesh_centers = []

    for i, mesh in enumerate(meshes[:-1]):  # 排除坐标轴
        bbox = mesh.get_axis_aligned_bounding_box()
        center = bbox.get_center()
        mesh_centers.append(center)
        # print(f"Mesh {i} center: {center}")

    for i, path in enumerate(mesh_paths):
        label = os.path.splitext(os.path.basename(path))[0]  # 提取 "long" / "short" / "wheel"
        index_to_label[i] = label

    # === long_relative_positions ===
    origin_long = mesh_centers[0]  # Mesh 0 为 long 原点
    for i, center in enumerate(mesh_centers):
        rel = center - origin_long
        long_relative_positions[i] = [round(rel[0], 4), round(rel[1], 4), round(rel[2], 4)]

    # === short_relative_positions ===
    origin_short = mesh_centers[2]  # Mesh 2 为 short 原点
    for i, center in enumerate(mesh_centers):
        rel = center - origin_short
        short_relative_positions[i] = [round(rel[0], 4), round(rel[1], 4), round(rel[2], 4)]

    return long_relative_positions, short_relative_positions, index_to_label

if __name__ == "__main__":
    # o3d.visualization.draw_geometries(meshes)

    long_relative_positions, short_relative_positions, index_to_label = generate_hard_mesh_data(meshes, mesh_paths)

    print("\nmesh_orientations = [")
    for i, ori in enumerate(mesh_orientations):
        print(f"    {i}: {ori},")
    print("]")

    print("\nindex_to_label = {")
    for i in sorted(index_to_label):
        print(f"    {i}: \"{index_to_label[i]}\",")
    print("}")

    print("\nlong_relative_positions = {")
    for i in sorted(long_relative_positions):
        x, z, y = long_relative_positions[i]
        print(f"    {i}: [{x}, {y}, {z}],")
    print("}")

    print("\nshort_relative_positions = {")
    for i in sorted(short_relative_positions):
        x, z, y = short_relative_positions[i]
        print(f"    {i}: [{x}, {y}, {z}],")
    print("}")

