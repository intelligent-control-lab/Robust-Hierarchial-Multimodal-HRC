from typing import List, Iterable, Dict, Any

def extract_pose_params(poses: List[Iterable[float]], wheel_flag: bool) -> Dict[str, Any]:
    # 过滤掉 y > 0.4 的 pose
    poses = [p for p in poses if p[1] <= 0.4]

    n = len(poses)
    if n == 0:
        raise ValueError("有效的 poses 为空 (可能都被过滤掉了)")
    if any(len(p) < 7 for p in poses):
        raise ValueError("每个 pose 至少要有 7 个元素")

    # n==1 or n==2
    if n in (1, 2):
        order = sorted(range(n), key=lambda i: poses[i][0])  # 按 x 升序

        if n == 1:
            idx_xy = idx_q = order[0]
        else:  # n == 2
            if wheel_flag:
                # 默认: 取最小的做 x,y；大的做 qx,qy
                idx_xy, idx_q = order[0], order[0]
            else:
                # wheel_flag=True: 取较大的做 x,y；较大的做 qx,qy
                idx_xy, idx_q = order[1], order[0]

        x = poses[idx_xy][0] - 0.04
        y = poses[idx_xy][1]
        qx, qy = poses[idx_q][3], poses[idx_q][4]
        return {
            "x": x, "y": y, "qx": qx, "qy": qy,
            "wheel_flag": wheel_flag, "stage": "bottom"
        }

    # n==3 或 n==4
    if n in (3, 4):
        # 最大 x
        order = sorted(range(n), key=lambda i: poses[i][0])  # 升序
        if n == 4 and wheel_flag:
            idx_xy, idx_q = order[0], order[1]  # 最小 / 第二小
        else:
            idx_xy, idx_q = order[-1], order[-2]  # 最大 / 第二大

        x = poses[idx_xy][0]
        y = poses[idx_xy][1] + 0.1
        qx, qy = poses[idx_q][3], poses[idx_q][4]
        return {
            "x": x, "y": y, "qx": qx, "qy": qy,
            "wheel_flag": wheel_flag, "stage": "top"
        }

    raise ValueError("只支持 1~4 个 pose")

def main():

    # 1. 单个 pose (n=1)
    poses1 = [
        [0.2, 0.3, 0.0, 0.1, 0.2, 0, 1]  # x=0.2, y=0.3
    ]

    # 2. 两个 pose (n=2, wheel_flag=False -> 取最小x做x,y；最大x做qx,qy)
    poses2 = [
        [0.1, 0.2, 0.0, 0.4, 0.5, 0, 1],  # x最小
        [0.6, 0.3, 0.0, 0.9, 1.0, 0, 1]  # x最大
    ]

    # 3. 两个 pose (n=2, wheel_flag=True -> 取最大x做x,y,qx,qy)
    poses2_flag = [
        [0.2, 0.1, 0.0, 0.11, 0.22, 0, 1],
        [0.5, 0.2, 0.0, 0.33, 0.44, 0, 1]
    ]

    # 4. 三个 pose (n=3 -> 取最大x的x,y；次大x的qx,qy)
    poses3 = [
        [0.2, 0.3, 0.0, 0.1, 0.2, 0, 1],
        [0.6, 0.2, 0.0, 0.3, 0.4, 0, 1],  # 次大
        [1.0, 0.1, 0.0, 0.5, 0.6, 0, 1]  # 最大
    ]

    # 5. 四个 pose (n=4, wheel_flag=False -> 取最大/次大)
    poses4 = [
        [0.1, 0.3, 0.0, 0.1, 0.2, 0, 1],
        [0.4, 0.2, 0.0, 0.3, 0.4, 0, 1],
        [0.7, 0.2, 0.0, 0.5, 0.6, 0, 1],  # 次大
        [1.2, 0.2, 0.0, 0.7, 0.8, 0, 1]  # 最大
    ]

    # 6. 四个 pose (n=4, wheel_flag=True -> 取最小/第二小)
    poses4_flag = [
        [0.2, 0.3, 0.0, 0.1, 0.2, 0, 1],  # 最小
        [0.5, 0.2, 0.0, 0.3, 0.4, 0, 1],  # 第二小
        [0.9, 0.2, 0.0, 0.5, 0.6, 0, 1],
        [1.3, 0.1, 0.0, 0.7, 0.8, 0, 1]
    ]

    # 7. 含有 y>0.4 的 pose（应该会被过滤掉）
    poses_filter = [
        [0.3, 0.5, 0.0, 0.1, 0.2, 0, 1],  # y=0.5 -> 应该被去掉
        [0.6, 0.3, 0.0, 0.3, 0.4, 0, 1]  # y=0.3 -> 保留
    ]

    print("case1:", extract_pose_params(poses1, wheel_flag=False))
    print("case2:", extract_pose_params(poses2, wheel_flag=False))
    print("case2_flag:", extract_pose_params(poses2_flag, wheel_flag=True))
    print("case3:", extract_pose_params(poses3, wheel_flag=False))
    print("case4:", extract_pose_params(poses4, wheel_flag=False))
    print("case4_flag:", extract_pose_params(poses4_flag, wheel_flag=True))
    print("case_filter:", extract_pose_params(poses_filter, wheel_flag=False))


if __name__ == "__main__":
    main()
