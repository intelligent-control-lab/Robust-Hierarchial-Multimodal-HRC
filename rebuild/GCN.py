import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from collections import defaultdict
from hard_mesh import meshes, mesh_paths, mesh_orientations
from typing import Optional
from visualize import visualize_result_mj, visualize_result_o3d

# ------------------ 编号位置映射 ------------------
# centers[i] 格式固定为 [x, z, y]
# assembled_index_to_position = {
#     1:  [0.0, -0.5, 0.0],              # 底左long
#     2:  [230.0, -0.5, 0.0],            # 底右long
#     3:  [115.0, -0.5, 215.4],          # 底上short
#     4:  [115.0, -0.5, -214.6],         # 底下short
#     5:  [-0.4, 115.0, -215.5],         # 中左下short
#     6:  [-0.4, 115.0, 214.5],          # 中左上short
#     7:  [229.6, 115.0, -215.5],        # 中右下short
#     8:  [229.6, 115.0, 214.5],         # 中右上short
#     9:  [0.0, 229.5, 0.0],             # 顶左long
#     10: [230.0, 229.5, 0.0],           # 顶右long
#     11: [115.0, 229.5, 215.4],         # 顶上short
#     12: [115.0, 229.5, -214.6],        # 顶下short
#     13: [-70.0, 0.0, -212.6],          # 左下wheel
#     14: [-70.0, 0.0, 217.4],           # 左上wheel
#     15: [300.0, 0.0, -212.6],          # 右下wheel
#     16: [300.0, 0.0, 217.4],           # 右上wheel
# }

EXPECTED_TOTAL = 16
import math

def _yaw_rad(i):
    """从 mesh_orientations[i] 取 yaw（度）并转弧度；若给的是标量则直接当作 yaw 度。"""
    ori = mesh_orientations[i]
    if isinstance(ori, (list, tuple, np.ndarray)) and len(ori) >= 3:
        deg = float(ori[2])
    else:
        deg = float(ori)
    return math.radians(deg)

def _dir_xz_unit(i):
    """在水平面（x-?）上用 yaw 表示的朝向向量；这里以 x-最后一维为平面。
       说明：你的层分组把 centers[i][1] 当“竖直”用，所以水平面取 (x, centers[][2])。"""
    yaw = _yaw_rad(i)
    return np.array([math.cos(yaw), math.sin(yaw)], dtype=float)

def _ori_similar(i, j, cos_thr=math.cos(math.radians(30))):
    """方向相似性：|cos(theta)| >= cos(30°)；允许平行或反平行（圆环上常见对向）"""
    ui, uj = _dir_xz_unit(i), _dir_xz_unit(j)
    cosv = float(abs(np.dot(ui, uj)))
    return cosv >= cos_thr

def _angle_on_plane(i, center, centers):
    """用于环内极角：以水平面 (x, centers[][2]) 计算 atan2。"""
    vx = float(centers[i][0] - center[0])
    vz = float(centers[i][2] - center[2])
    return float(np.arctan2(vz, vx))

def build_assembled_index_to_position_from_hard_mesh():
    # 注意：hard_mesh.meshes 的最后一个是坐标轴，需要排除
    mapping = {}
    for i, m in enumerate(meshes[:-1]):
        c = m.get_axis_aligned_bounding_box().get_center()
        mapping[i + 1] = [float(c[0]), float(c[1]), float(c[2])]
    return mapping

# ------------------ 编号输入 ------------------
def get_assembled_indices(type_of_index, centers, tol_mm: float = 2.0):
    """
    用户输入 1,3,5 这样的人类编号；本函数：
      1) 用 hard_mesh 实际计算的中心点构造 '编号->位置'（1-based）
      2) 把每个编号映射到最近的 graph 节点中心，近似阈值 = tol_mm
    """
    user_input = input("请输入已拼装编号（如 1,3,5）: ")
    try:
        indices = [int(s.strip()) for s in user_input.split(",") if s.strip()]
    except:
        indices = []

    id2pos = build_assembled_index_to_position_from_hard_mesh()  # <— 新增

    assembled_indices = []
    for idx in indices:
        if idx not in id2pos:
            continue
        pos = np.array(id2pos[idx], dtype=float)
        # 在现有 centers 里找最近的点（Open3D 返回的是 [x,y,z]）
        dists = [np.linalg.norm(np.array(c, dtype=float) - pos) for c in centers]
        j = int(np.argmin(dists))
        if dists[j] <= tol_mm:
            assembled_indices.append(j)
        else:
            print(f"⚠️ 编号 {idx} 未匹配到任何中心（最近距离 {dists[j]:.2f} mm > tol={tol_mm} mm）")
    return assembled_indices

# ------------------ 节点特征 ------------------
def build_node_features(centers, type_of_index, assembled_indices):
    type_map = {"long": [1, 0, 0], "short": [0, 1, 0], "wheel": [0, 0, 1]}
    node_features = []
    for i in range(len(centers)):
        ori = np.radians(mesh_orientations[i]) / np.pi
        feature = np.concatenate([
            np.array(centers[i]) / 500.0,
            type_map[type_of_index[i]],
            ori,
            [1.0 if i in assembled_indices else 0.0]
        ])
        node_features.append(feature)
    return torch.tensor(np.asarray(node_features), dtype=torch.float)

# ------------------ 边构建 ------------------
def build_edge_index(centers):
    edges = []
    for i in range(len(centers)):
        for j in range(len(centers)):
            if i != j and np.linalg.norm(np.array(centers[i]) - np.array(centers[j])) < 150:
                edges.append([i, j])
    return torch.tensor(edges, dtype=torch.long).t().contiguous()
# ------- 新增小工具：层分组 -------
def _infer_layer_step(y_vals):
    if len(y_vals) <= 1:
        return 100.0
    diffs = sorted(set([y_vals[i+1] - y_vals[i] for i in range(len(y_vals)-1)]))
    if not diffs:
        return 100.0
    # 用中位数更稳健
    from statistics import median
    return float(median(diffs))

def _group_by_layers(centers, tol=10.0):
    """返回 [(layer_y, indices_in_layer), ...]，按 y 从低到高排序。"""
    ys = sorted(set([float(c[1]) for c in centers]))
    if not ys:
        return []
    step = _infer_layer_step(ys)
    layers = []
    used = set()
    for y in ys:
        if any(abs(y - ly) < tol for ly, _ in layers):
            continue
        layer_idx = [i for i, c in enumerate(centers) if abs(float(c[1]) - y) < tol]
        layers.append((y, layer_idx))
    layers.sort(key=lambda x: x[0])
    return layers


def _choice_uniform(pool, rng_seed=None, ctx=None, **kwargs):
    # 兼容 context= 参数
    if ctx is None and 'context' in kwargs:
        ctx = kwargs['context']
    import random
    if not pool:
        return None
    if rng_seed is None:
        return random.choice(pool)
    rnd = random.Random((rng_seed, "uniform", ctx, tuple(sorted(pool))))
    return rnd.choice(pool)


# ------------------ GCN 模型 ------------------
class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, 1)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index).squeeze()

# ------------------ 闭环检测 ------------------
def find_all_ring_candidates(centers,
                             assembled_indices,
                             type_of_index,
                             dist_target=150.0,
                             dist_tol=15.0,
                             ang_tol_deg=30.0,
                             min_cycle=3):
    """
    返回若干“环”候选，每个是 index 列表。
    改动点：
      - 边连接要求：中心距≈dist_target 且 方向相似(|cosΔθ|>=cos(ang_tol))
      - 仅考虑 sl（short/long），忽略 wheel
    """
    cos_thr = math.cos(math.radians(ang_tol_deg))
    sl_unassembled = [i for i in range(len(centers))
                      if (i not in assembled_indices) and (type_of_index[i] != "wheel")]

    # 构图：距离 + 方向双重约束
    graph = defaultdict(set)
    for i in sl_unassembled:
        for j in sl_unassembled:
            if i >= j:
                continue
            d_ok = abs(np.linalg.norm(centers[i] - centers[j]) - dist_target) < dist_tol
            a_ok = _ori_similar(i, j, cos_thr=cos_thr)
            if d_ok and a_ok:
                graph[i].add(j)
                graph[j].add(i)

    # 简单找短环（深搜），避免爆炸做轻量裁剪
    visited, found = set(), []
    def dfs(start, cur, path):
        if len(path) >= min_cycle and cur == start:
            cyc = path[:-1]
            cyc = sorted(set(cyc), key=lambda k: cyc.index(k))  # 去重保持顺序
            if len(cyc) >= min_cycle:
                found.append(cyc)
            return
        if cur in visited or len(path) > min_cycle + 3:
            return
        visited.add(cur)
        for nb in graph[cur]:
            if len(path) > 1 and nb == path[-2]:
                continue
            dfs(start, nb, path + [nb])
        visited.remove(cur)

    for node in list(graph.keys()):
        dfs(node, node, [node])

    # 去重：按集合内容去重（忽略起点旋转差异）
    uniq, res = set(), []
    for cyc in found:
        key = tuple(sorted(cyc))
        if key not in uniq:
            uniq.add(key)
            res.append(cyc)
    return res

# ------------------ 标签构建 ------------------
def build_labels(centers, assembled_indices, edge_index, type_of_index):
    """
    构造监督训练标签
    """
    N = len(centers)
    labels = torch.zeros(N, dtype=torch.float32)

    # 未拼装的 indices
    unassembled = [i for i in range(N) if i not in assembled_indices]
    if not unassembled:
        return labels

    # ---------------- 层逻辑 ----------------
    def _group_by_layers(centers, tol=10.0):
        """按 y 分层"""
        layers = defaultdict(list)
        ys = np.array([c[1] for c in centers])
        uniq = sorted(set([round(v, 1) for v in ys]))
        mapping = {}
        for i, val in enumerate(uniq):
            mapping[val] = i
        for i, c in enumerate(centers):
            layers[mapping[round(c[1], 1)]].append(i)
        return sorted(layers.items(), key=lambda x: x[0])

    layers = _group_by_layers(centers, tol=10.0)

    layer_sl_all = []
    layer_sl_un = []
    for _, idxs in layers:
        sl_all = [i for i in idxs if type_of_index[i] in ("short", "long")]
        sl_un = [i for i in sl_all if i not in assembled_indices]
        layer_sl_all.append(sl_all)
        layer_sl_un.append(sl_un)

    first_layer_with_sl = next((k for k, sl in enumerate(layer_sl_all) if len(sl) > 0), None)
    first_unfinished_layer = next((k for k, sl in enumerate(layer_sl_un) if len(sl) > 0), None)

    curr_layer_sl = layer_sl_un[first_unfinished_layer] if first_unfinished_layer is not None else []

    next_layer_sl = []
    if first_unfinished_layer is not None:
        nxt = first_unfinished_layer + 1
        if nxt < len(layer_sl_un):
            next_layer_sl = layer_sl_un[nxt]

    at_layer_boundary = False
    if (first_layer_with_sl is not None) and (first_unfinished_layer is not None):
        lowest_done = (len(layer_sl_un[first_layer_with_sl]) == 0)
        has_higher = (first_unfinished_layer > first_layer_with_sl)
        if lowest_done and has_higher:
            next_layer_started = any(i in assembled_indices for i in layer_sl_all[first_unfinished_layer])
            at_layer_boundary = (not next_layer_started)

    # ---------------- 标签生成 ----------------
    if curr_layer_sl:
        # 当前层 sl 有 → 标签只对当前层 sl
        for i in curr_layer_sl:
            labels[i] = 1.0
    elif at_layer_boundary:
        # 层间边界 → 下一层 sl + 所有 wheel
        for i in next_layer_sl:
            labels[i] = 1.0
        for i in unassembled:
            if type_of_index[i] == "wheel":
                labels[i] = 1.0
    else:
        # 全部 sl 拼完 → 剩余的 wheel
        for i in unassembled:
            if type_of_index[i] == "wheel":
                labels[i] = 1.0

    return labels

# ------------------ 模型训练 ------------------
def train_model(model, x, edge_index, centers, type_of_index):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(50):
        model.train()
        num = np.random.randint(1, 5)
        rand_idx = np.random.choice(len(x), num, replace=False).tolist()
        x_aug = x.clone()
        for i in range(len(x_aug)):
            x_aug[i, -1] = 1.0 if i in rand_idx else 0.0
        labels = build_labels(centers, rand_idx, edge_index, type_of_index)
        if labels.sum() == 0: continue
        optimizer.zero_grad()
        out = model(x_aug, edge_index)
        loss = F.binary_cross_entropy_with_logits(out, labels)
        loss.backward()
        optimizer.step()
        # print(f"Epoch {epoch+1} | Loss: {loss.item():.4f}")

# ------------------ 推理推荐 ------------------
def predict_next(
    model,
    x,
    edge_index,
    centers,
    assembled_indices,
    type_of_index,
    rng_seed: Optional[int] = None
):
    """
    规则保持你之前的要求：
      1) 只要 wheel 一旦开始（已经装了至少 1 个 wheel），就连续把剩余 wheel 拼完（均匀随机）。
      2) 层内优先：若当前最低未完成层还有 short/long：
           —— 闭环优先：若该层存在环，优先选择与已装配件 *相邻* 的未装配件（frontier）；
           —— 若没有可用 frontier，则在该层 sl 中均匀随机。
      3) 层间边界：当最底 sl 层 *全部完成*，且“下一未完成 sl 层” *尚未开始* 时，
           —— 在 “下一层 sl” 与 “全局 wheel” 间 50/50 随机；各自池内均匀随机。
      4) 若所有 sl 都完成而仍有 wheel → 在剩余 wheel 中均匀随机直到完成。
    打印沿用你之前的 📌/📊 样式。
    """
    model.eval()
    with torch.no_grad():
        # ---- 准备分数（仅打印参考，不参与选择）----
        x_new = x.clone()
        for i in range(len(x_new)):
            x_new[i, -1] = 1.0 if i in assembled_indices else 0.0
        out = model(x_new, edge_index)
        scores = torch.sigmoid(out).view(-1)

        N = len(centers)
        unassembled = [i for i in range(N) if i not in assembled_indices]
        if not unassembled:
            print("⚠️ 所有组件都已拼装。")
            return None

        # ---- wheel 状态 ----
        wheel_unassembled = [i for i in unassembled if type_of_index[i] == "wheel"]
        wheel_assembled   = [i for i in range(N) if (i in assembled_indices) and (type_of_index[i] == "wheel")]

        # 1) wheel 连贯期：一旦开始就先把 wheel 拼完
        if wheel_assembled and wheel_unassembled:
            pool = wheel_unassembled
            cand = _choice_uniform(pool, rng_seed=rng_seed, ctx=("wheel_commit", tuple(sorted(assembled_indices))))
            print("\n📌 推荐（wheel 连贯提交，均匀随机）:")
            print(f"Index: {cand}, Label: {type_of_index[cand]}, Pos: {centers[cand].tolist()}")
            print(f"🎲 均匀随机池（剩余 wheel）：{sorted(pool)}，每个概率 = 1/{len(pool):d} = {1.0/len(pool):.4f}")
            print("\n📊 模型分数参考（未拼装项，未参与选择，仅供观察）：")
            tot = max(scores[unassembled].sum().item(), 1e-8)
            for j in unassembled:
                print(f"Index: {j}, Label: {type_of_index[j]}, ProbRef: {scores[j].item()/tot:.4f}")
            return cand

        # ---- 分层收集：当前层/下一层 ----
        layers = _group_by_layers(centers, tol=10.0)

        # 统计每层 sl（all/un）
        layer_sl_all, layer_sl_un = [], []
        for _, idxs in layers:
            sl_all = [i for i in idxs if type_of_index[i] in ("short", "long")]
            sl_un = [i for i in sl_all if i not in assembled_indices]
            layer_sl_all.append(sl_all)
            layer_sl_un.append(sl_un)

        # 当前最低未完成 sl 层
        first_unfinished_layer = next((k for k, sl in enumerate(layer_sl_un) if len(sl) > 0), None)
        curr_layer_sl = layer_sl_un[first_unfinished_layer] if first_unfinished_layer is not None else []

        # ✅ 正确的“下一层 sl”：应该是未完成层的“上一层号 + 1”
        next_layer_sl = []
        if first_unfinished_layer is not None:
            nxt = first_unfinished_layer
            if nxt < len(layer_sl_un):
                next_layer_sl = layer_sl_un[nxt]

        # —— 层间边界判定（最低含 sl 的层已经完成，且“下一未完成层”尚未开始）
        first_layer_with_sl = next((k for k, sl in enumerate(layer_sl_all) if len(sl) > 0), None)
        at_layer_boundary = False
        if (first_layer_with_sl is not None) and (first_unfinished_layer is not None):
            lowest_done = (len(layer_sl_un[first_layer_with_sl]) == 0)
            has_higher = (first_unfinished_layer > first_layer_with_sl)
            if lowest_done and has_higher:
                next_layer_started = any(i in assembled_indices for i in layer_sl_all[first_unfinished_layer])
                at_layer_boundary = (not next_layer_started)

        # 3) 【提前】层间边界：在 “下一层 sl” 与 “全局 wheel” **纯随机二选一**
        if at_layer_boundary:
            has_wheel = len(wheel_unassembled) > 0
            print("\n🧭 进入层间边界：")
            nl_preview = next_layer_sl[:10]
            print(f"  下一层 short/long 数量: {len(next_layer_sl)} -> {nl_preview}{'...' if len(next_layer_sl) > 10 else ''}")
            print(f"  剩余 wheel 数量      : {len(wheel_unassembled)} -> {sorted(wheel_unassembled)}")

            if has_wheel:
                big_choice = _choice_uniform(["next", "wheel"], rng_seed=rng_seed,
                                             ctx=("big_choice", tuple(sorted(assembled_indices))))
                print(f"🎲 大类均匀随机（50/50）：选中了『{big_choice}』")
                pool = next_layer_sl if big_choice == "next" else wheel_unassembled
                cand = _choice_uniform(pool, rng_seed=rng_seed,
                                       ctx=("boundary_pick", (big_choice, tuple(sorted(assembled_indices)))))
                print("\n📌 推荐（候选池大小 {}，均匀随机）:".format(len(pool)))
                print(f"Index: {cand}, Label: {type_of_index[cand]}, Pos: {centers[cand].tolist()}")
                print("\n📊 模型分数参考（未拼装项，未参与选择，仅供观察）：")
                tot = max(scores[unassembled].sum().item(), 1e-8)
                for j in unassembled:
                    print(f"Index: {j}, Label: {type_of_index[j]}, ProbRef: {scores[j].item()/tot:.4f}")
                return cand
            else:
                # 没有 wheel 可选，只能去下一层；池内均匀随机
                cand = _choice_uniform(next_layer_sl, rng_seed=rng_seed,
                                       ctx=("next_only_pick", tuple(sorted(assembled_indices))))
                print("\n➡️ 仅下一层可选（wheel 空），池内均匀随机：")
                print(f"🎯 Index {cand}（Label={type_of_index[cand]}）")
                return cand

        # 2) 层内策略：严格 long/short 交替；在目标类型里选“同层分数最高”
        if curr_layer_sl:
            total_score = max(scores[unassembled].sum().item(), 1e-8)

            # 按装配顺序保留在“当前层”的已拼 sl（short/long）
            assembled_in_layer_in_order = [
                i for i in assembled_indices
                if (first_unfinished_layer is not None
                    and i in layer_sl_all[first_unfinished_layer]
                    and type_of_index[i] in ("short", "long"))
            ]

            if assembled_in_layer_in_order:
                last_anchor = assembled_in_layer_in_order[-1]
                last_type = type_of_index[last_anchor]
                target_type = "short" if last_type == "long" else "long"

                # 只从“当前层 + 目标类型”中挑分数最高
                pool = [i for i in curr_layer_sl if type_of_index[i] == target_type]
                if pool:
                    cand = max(pool, key=lambda i: scores[i].item())
                    reason = f"层内交替：上一个是 {last_type} → 选 {target_type}（同层分数最高）"
                else:
                    # 兜底：当前层没有目标类型时，从当前层所有 sl 里选分数最高（仍不看就近）
                    cand = max(curr_layer_sl, key=lambda i: scores[i].item())
                    reason = f"层内交替候选为空 → 回退为同层分数最高（忽略就近）"
            else:
                # 当前层还没装任何 sl：从当前层所有 sl 里选分数最高
                cand = max(curr_layer_sl, key=lambda i: scores[i].item())
                reason = "层内首件：同层分数最高（忽略就近）"

            prob = scores[cand].item() / total_score
            print(f"\n📌 推荐下一个拼装件（{reason}）:")
            print(f"Index: {cand}, Label: {type_of_index[cand]}, Pos: {centers[cand].tolist()}, Prob: {prob:.4f}")

            print("\n📊 所有未拼装组件的概率分布：")
            for j in unassembled:
                prob_j = scores[j].item() / total_score
                print(f"Index: {j}, Label: {type_of_index[j]}, Prob: {prob_j:.4f}")
            return cand

        # 4) 所有 sl 都完成：若还有 wheel → 均匀随机完成剩余 wheel
        if (not any(layer_sl_un)) and wheel_unassembled:
            pool = wheel_unassembled
            cand = _choice_uniform(pool, rng_seed=rng_seed, ctx=("finish_wheel", tuple(sorted(assembled_indices))))
            print("\n📌 全部层 sl 完成 → 完成剩余 wheel（均匀随机）：")
            print(f"Index: {cand}, Label: {type_of_index[cand]}, Pos: {centers[cand].tolist()}")
            print(f"🎲 均匀随机池（剩余 wheel）：{sorted(pool)}，每个概率 = 1/{len(pool):d} = {1.0/len(pool):.4f}")
            print("\n📊 模型分数参考（未拼装项，未参与选择，仅供观察）：")
            tot = max(scores[unassembled].sum().item(), 1e-8)
            for j in unassembled:
                print(f"Index: {j}, Label: {type_of_index[j]}, ProbRef: {scores[j].item()/tot:.4f}")
            return cand

        print("⚠️ 没有可推荐的拼装件。")
        return None
# ------------------ 主程序 ------------------
if __name__ == "__main__":
    centers, type_of_index = [], []
    for i, mesh in enumerate(meshes[:-1]):
        c = mesh.get_axis_aligned_bounding_box().get_center()
        centers.append(c)
        mesh_path = mesh_paths[i]
        t = "long" if "long" in mesh_path else "short" if "short" in mesh_path else "wheel"
        type_of_index.append(t)

    x_base = build_node_features(centers, type_of_index, assembled_indices=[])  # 提前准备静态部分
    edge_index = build_edge_index(centers)

    model = GCN(in_channels=x_base.shape[1], hidden_channels=32)
    train_model(model, x_base, edge_index, centers, type_of_index)

    while True:
        assembled_indices = get_assembled_indices(type_of_index, centers)
        x = build_node_features(centers, type_of_index, assembled_indices)
        pred_index = predict_next(model, x, edge_index, centers, assembled_indices, type_of_index)
        # visualize_result_o3d(meshes, assembled_indices, pred_index)
        visualize_result_mj(meshes, mesh_paths, mesh_orientations, centers, assembled_indices, pred_index)



