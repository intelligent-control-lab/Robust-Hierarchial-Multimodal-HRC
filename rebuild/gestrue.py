import os, sys
import cv2
import numpy as np
import mediapipe as mp
import pyrealsense2 as rs
import time

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)

# ================== 可调参数 ==================
MIN_DET_CONF = 0.5
MIN_TRK_CONF = 0.5
PALM_RATIO_TH = 0.30
SUSTAIN_OK_FRAMES = 5
PINCH_BOX = 5

def norm2px(lm, w, h):
    return int(lm.x * w), int(lm.y * h)

def compute_ok(landmarks_px):
    TH_TIP, ID_TIP, MID_MCP, PINKY_MCP = 4, 8, 9, 17
    p_th = np.array(landmarks_px[TH_TIP], dtype=np.float32)
    p_id = np.array(landmarks_px[ID_TIP], dtype=np.float32)
    d = np.linalg.norm(p_th - p_id)
    palm_w = np.linalg.norm(
        np.array(landmarks_px[MID_MCP], dtype=np.float32) - np.array(landmarks_px[PINKY_MCP], dtype=np.float32)
    )
    palm_w = max(palm_w, 1.0)
    return d < PALM_RATIO_TH * palm_w, (p_th + p_id) * 0.5

def deproject(px, depth_m, intr):
    X, Y, Z = rs.rs2_deproject_pixel_to_point(intr, [float(px[0]), float(px[1])], float(depth_m))
    return np.array([X, Y, Z], dtype=np.float32)

def run_gesture_loop():
    """主循环：检测OK手势并触发GCN"""
    # RealSense
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipe.start(cfg)
    align = rs.align(rs.stream.color)
    color_intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()

    # MediaPipe
    mp_hands = mp.solutions.hands
    mp_draw  = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=MIN_DET_CONF,
        min_tracking_confidence=MIN_TRK_CONF
    )

    ok_streak = 0

    print("Press 'q' to quit.")

    try:
        while True:
            frames = pipe.wait_for_frames()
            aligned = align.process(frames)
            depth = aligned.get_depth_frame()
            color = aligned.get_color_frame()
            if not depth or not color:
                continue

            color_np = np.asanyarray(color.get_data())
            depth_np = np.asanyarray(depth.get_data())

            rgb = cv2.cvtColor(color_np, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            H, W = color_np.shape[:2]
            any_ok = False
            pinch_depth_m = None
            pinch_xyz = None

            if res.multi_hand_landmarks:
                for lms in res.multi_hand_landmarks:
                    lmk_px = [norm2px(lm, W, H) for lm in lms.landmark]
                    is_ok, pinch_pt = compute_ok(lmk_px)
                    mp_draw.draw_landmarks(color_np, lms, mp_hands.HAND_CONNECTIONS)

                    if is_ok:
                        any_ok = True
                        cx, cy = int(round(pinch_pt[0])), int(round(pinch_pt[1]))
                        x0, x1 = np.clip([cx - PINCH_BOX, cx + PINCH_BOX], 0, W - 1)
                        y0, y1 = np.clip([cy - PINCH_BOX, cy + PINCH_BOX], 0, H - 1)
                        patch = depth_np[y0:y1+1, x0:x1+1]
                        valid = patch[patch > 0]
                        if valid.size > 0:
                            depth_m = float(np.median(valid)) * 0.001
                            pinch_depth_m = depth_m
                            pinch_xyz = deproject((cx, cy), depth_m, color_intr)
                        cv2.circle(color_np, (cx, cy), 8, (0, 255, 0), 2)

            ok_streak = ok_streak + 1 if any_ok else max(0, ok_streak - 1)
            stable_ok = ok_streak >= SUSTAIN_OK_FRAMES

            if stable_ok:
                msg = "OK"
                if pinch_depth_m is not None:
                    msg += f" | z={pinch_depth_m:.2f}m"
                if pinch_xyz is not None:
                    msg += f" | XYZ=({pinch_xyz[0]:.2f},{pinch_xyz[1]:.2f},{pinch_xyz[2]:.2f})m"
                cv2.putText(color_np, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 0), 2)
            else:
                cv2.putText(color_np, "No OK", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

            cv2.imshow("OK gesture (RealSense + MediaPipe)", color_np)
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                break
    finally:
        hands.close()
        pipe.stop()
        cv2.destroyAllWindows()


def wait_for_ok_window(window_name="OK gesture (gate)",
                       sustain_frames=SUSTAIN_OK_FRAMES,
                       external=None):
    """
    在窗口里等待 OK 手势：
    - external = (pipeline, align) 时复用外部 RealSense 管道
    - 返回 True 表示检测到稳定 OK；按 q 返回 False
    """
    own_pipe = False
    if external is None:
        # 启动自己的管道
        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        profile = pipe.start(cfg)
        align = rs.align(rs.stream.color)
        own_pipe = True
        # 预热几帧，避免黑屏/迟滞
        for _ in range(10):
            pipe.wait_for_frames()
    else:
        pipe, align = external

    mp_hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=MIN_DET_CONF,
        min_tracking_confidence=MIN_TRK_CONF
    )
    mp_draw  = mp.solutions.drawing_utils

    ok_streak = 0
    try:
        while True:
            frames = pipe.wait_for_frames()
            aligned = align.process(frames)
            depth = aligned.get_depth_frame()
            color = aligned.get_color_frame()
            if not depth or not color:
                continue

            color_np = np.asanyarray(color.get_data())
            H, W = color_np.shape[:2]
            rgb = cv2.cvtColor(color_np, cv2.COLOR_BGR2RGB)
            res = mp_hands.process(rgb)

            any_ok = False
            if res.multi_hand_landmarks:
                for lms in res.multi_hand_landmarks:
                    lmk_px = [norm2px(lm, W, H) for lm in lms.landmark]
                    is_ok, pinch_pt = compute_ok(lmk_px)
                    mp_draw.draw_landmarks(color_np, lms, mp.solutions.hands.HAND_CONNECTIONS)
                    if is_ok:
                        any_ok = True
                        cx, cy = int(pinch_pt[0]), int(pinch_pt[1])
                        cv2.circle(color_np, (cx, cy), 8, (0, 255, 0), 2)

            ok_streak = ok_streak + 1 if any_ok else max(0, ok_streak - 1)
            stable_ok = ok_streak >= sustain_frames

            msg = "OK" if stable_ok else "No OK"
            color_txt = (0, 220, 0) if stable_ok else (0, 0, 255)
            cv2.putText(color_np, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color_txt, 2)
            cv2.imshow(window_name, color_np)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                return False
            if stable_ok:
                return True
    finally:
        mp_hands.close()
        if own_pipe:
            pipe.stop()
            time.sleep(0.5)
        cv2.destroyWindow(window_name)

if __name__ == "__main__":
    run_gesture_loop()
