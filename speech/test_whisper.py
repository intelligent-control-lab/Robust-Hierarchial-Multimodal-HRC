#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import argparse
import numpy as np

import rospy
from std_msgs.msg import String

# Audio
import pyaudio
from scipy.signal import resample_poly

# ASR
from faster_whisper import WhisperModel


# ---------------------- 配置（可被命令行参数覆盖） ----------------------
CMD_SET = ["stop", "short", "long", "get up", "spin", "rotate"]


def map_to_command(text: str):
    """
    复用你原来的粗规则，把识别文本归并到 6 个命令之一；
    返回 (mapped_text, send_flag)
    """
    t = text.lower().strip()
    send_flag = True

    if t not in CMD_SET:
        if "sh" in t or t == "sure" or "so" in t:
            t = "short"
        elif "l" in t or "on" in t or "no" in t:
            t = "long"
        elif "to" in t or t == "but":
            t = "stop"
        elif "get" in t or "up" in t:
            t = "get up"
        elif "sp" in t or "in" in t or "be" in t:
            t = "spin"
        elif "ro" in t or "at" in t:
            t = "rotate"
        else:
            send_flag = False

    return t, send_flag


# ---------------------- 设备枚举与选择 ----------------------
def list_input_devices(pa: pyaudio.PyAudio):
    print("=== Input Devices ===")
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if int(info.get("maxInputChannels", 0)) > 0:
            name = info.get("name", "")
            host_api = info.get("hostApi", "")
            sr = int(info.get("defaultSampleRate", 0))
            print(f"[{i}] {name} | default SR: {sr} | hostApi: {host_api}")


def pick_input_device(pa: pyaudio.PyAudio, prefer_index=None):
    """
    返回 (device_index, device_rate)
    1) 如果指定了 prefer_index 并且可用，则使用它
    2) 否则优先选名称包含 'pulse' / 'usb' / 'mic' 的输入设备
    3) 否则选列表里第一个有输入通道的设备
    """
    chosen_idx, chosen_sr = None, None

    # 若用户显式指定 index
    if prefer_index is not None and prefer_index >= 0:
        try:
            info = pa.get_device_info_by_index(prefer_index)
            if int(info.get("maxInputChannels", 0)) > 0:
                chosen_idx = prefer_index
                chosen_sr = int(info.get("defaultSampleRate"))
                return chosen_idx, chosen_sr
        except Exception:
            pass  # 回退到自动挑选

    # 自动挑选
    fallback_idx, fallback_sr = None, None
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if int(info.get("maxInputChannels", 0)) > 0:
            name = info.get("name", "").lower()
            sr = int(info.get("defaultSampleRate"))
            if ("pulse" in name) or ("usb" in name) or ("mic" in name):
                return i, sr
            if fallback_idx is None:
                fallback_idx, fallback_sr = i, sr

    if fallback_idx is None:
        raise RuntimeError("No input audio device found.")
    return fallback_idx, fallback_sr


# ---------------------- 主逻辑 ----------------------
def main():
    parser = argparse.ArgumentParser(description="Stream mic -> Faster-Whisper -> ROS (DeepSpeech-like timing)")
    # 音频相关
    parser.add_argument("-d", "--device-index", type=int, default=None, help="PyAudio input_device_index (default: auto pick)")
    parser.add_argument("-c", "--chunk-ms", type=int, default=250, help="Mic read chunk size in ms (default: 250)")
    parser.add_argument("-b", "--block-sec", type=float, default=1.0, help="Accumulate seconds before one decode (default: 1.0)")
    # ASR相关
    parser.add_argument("-m", "--model", default="small", help="Faster-Whisper model name or local path (default: small)")
    parser.add_argument("--lang", default="en", help="Language hint, e.g., en/zh (default: en)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU (int8) even if CUDA is available")
    parser.add_argument("--compute-type", default="int8", help="Override compute_type, e.g., float16/int8")
    # ROS相关
    parser.add_argument("--topic", default="chatter", help="ROS topic to publish commands (default: chatter)")
    parser.add_argument("--node-name", default="asr_command", help="ROS node name (default: asr_command)")
    # 调试
    parser.add_argument("--list-devices", action="store_true", help="List input devices and exit")
    parser.add_argument("--print-raw", action="store_true", help="Print raw ASR text if not mapped to a command")
    parser.add_argument("--debounce", type=float, default=0.8, help="Debounce seconds for repeated same command (default: 0.8)")

    args = parser.parse_args()

    # -------- ROS: 一次性初始化节点与 publisher --------
    rospy.init_node(args.node_name, anonymous=True)
    pub = rospy.Publisher(args.topic, String, queue_size=10)

    # -------- ASR模型初始化：GPU->CPU 回退 --------
    device = "cpu"
    compute_type = "int8"
    if not args.cpu:
        # 首选 GPU（允许用户通过环境变量关闭 cuDNN：CT2_CUDA_USE_CUDNN=0）
        try:
            device = "cuda"
            compute_type = "float16"
        except Exception:
            device = "cpu"
            compute_type = "int8"
    if args.compute_type:
        compute_type = args.compute_type

    print(f"[ASR] Loading model: {args.model} (device={device}, compute_type={compute_type})")
    model = WhisperModel(args.model, device=device, compute_type=compute_type)

    # -------- 音频设备与采集 --------
    pa = pyaudio.PyAudio()

    if args.list_devices:
        list_input_devices(pa)
        return

    dev_index, dev_rate = pick_input_device(pa, args.device_index)
    frames_per_chunk = int(dev_rate * args.chunk_ms / 1000)

    print(f"[AUDIO] Use device index={dev_index}, default SR={dev_rate}, chunk={args.chunk_ms} ms")
    stream = pa.open(format=pyaudio.paInt16,
                     channels=1,
                     rate=dev_rate,
                     input=True,
                     input_device_index=dev_index,
                     frames_per_buffer=frames_per_chunk)

    # -------- 运行参数 --------
    BYTES_PER_SEC = 2 * 16000  # 16kHz * int16(2 bytes) * mono
    need_bytes = int(args.block_sec * (2 * dev_rate))  # 以“设备采样率”为单位的触发长度
    print("🎤 Listening... (Ctrl+C to stop)")

    buf = bytearray()
    last_cmd = None
    last_emit_t = 0.0

    try:
        while not rospy.is_shutdown():
            data = stream.read(frames_per_chunk, exception_on_overflow=False)
            buf.extend(data)

            # 达到一段长度 -> 解码一次（DeepSpeech 的 partial→finish 效果）
            if len(buf) >= need_bytes:
                # bytes -> int16 -> float32 [-1, 1]
                x = np.frombuffer(buf, dtype=np.int16).astype(np.float32) / 32768.0
                # 重采样到 16k（Whisper最舒适）
                if dev_rate != 16000:
                    x = resample_poly(x, 16000, dev_rate)

                segments, info = model.transcribe(x, language=args.lang, vad_filter=False)
                text = "".join(seg.text for seg in segments).strip()

                # 清缓冲，相当于“finish + reset”
                buf.clear()

                if text:
                    mapped, ok = map_to_command(text)
                    if ok:
                        now = time.time()
                        if mapped == last_cmd and (now - last_emit_t) < args.debounce:
                            # 去抖：同命令短时间内不重复发
                            continue
                        last_cmd, last_emit_t = mapped, now
                        print(f"Recognized: {mapped}")
                        pub.publish(String(data=mapped))
                    else:
                        if args.print_raw:
                            print(f"Heard: {text}")

    except KeyboardInterrupt:
        pass
    finally:
        try:
            stream.stop_stream()
            stream.close()
        finally:
            pa.terminate()


if __name__ == "__main__":
    main()
