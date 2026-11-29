import cv2
import numpy as np
import pyrealsense2 as rs

def main():
    # 1) 创建管线并配置数据流
    pipeline = rs.pipeline()
    config = rs.config()
    # 根据你的设备能力可调整分辨率/帧率
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    # 2) 启动
    profile = pipeline.start(config)

    # 让深度对齐到彩色（这样同一像素坐标能对应深度）
    align_to = rs.stream.color
    align = rs.align(align_to)

    # 获取深度彩条可视化工具
    colorizer = rs.colorizer()   # 也可自定义颜色映射

    print("按 'q' 退出窗口。")

    try:
        while True:
            # 3) 取帧并对齐
            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)
            depth_frame = aligned.get_depth_frame()
            color_frame = aligned.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            # 4) 转成 numpy
            color = np.asanyarray(color_frame.get_data())

            # 方式 A：把深度转成伪彩色（更直观）
            depth_color_frame = colorizer.colorize(depth_frame)
            depth_color = np.asanyarray(depth_color_frame.get_data())

            # 5) 组合显示
            both = np.hstack((color, depth_color))
            cv2.imshow("RealSense Color | Depth", both)

            # 可选：读取某点深度（单位：米）
            # px, py = 320, 240
            # print("Depth at (320,240):", depth_frame.get_distance(px, py), "m")

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
