import os, sys
import cv2
import numpy as np
import depthai as dai
from pathlib import Path
import marshal
import time
import argparse
import pickle
import torch
import shutil

FILE_DIR = Path(__file__).parent
sys.path.append(f'{FILE_DIR}/depthai_blazepose')
from BlazeposeRenderer import BlazeposeRenderer
from BlazeposeDepthaiEdge_module_outside import BlazeposeDepthaiModule
sys.path.append(f'{FILE_DIR}/traj_intention')
from predict import IntentionPredictor
from Dataset import INTENTION_LIST

def get_distance(detection):
    return (detection.spatialCoordinates.x**2 + detection.spatialCoordinates.y**2 + detection.spatialCoordinates.z**2)**0.5

def camera_to_world(X, R=np.array([0.14070565, -0.15007018, -0.7552408, 0.62232804], dtype=np.float32), t=0):
    return qrot(np.tile(R, (*X.shape[:-1], 1)), X) + t

def qrot(q, v):
    assert q.shape[-1] == 4
    assert v.shape[-1] == 3
    assert q.shape[:-1] == v.shape[:-1]
    qvec = q[..., 1:]
    uv = np.cross(qvec, v, len(q.shape) - 1)
    uuv = np.cross(qvec, uv, len(q.shape) - 1)
    return v + 2 * (q[..., :1] * uv + uuv)

def get_intention(index):
    for key, value in INTENTION_LIST.items():
        if value == index:
            return key
    return "no_action"

def intention_sender(args):
    show = True
    task = args.task
    syncNN = args.syncNN
    frame_size = args.seq_len
    send_window = args.send_window
    video = args.video

    pipeline = dai.Pipeline()

    camRGB = pipeline.createColorCamera()
    monoLeft = pipeline.create(dai.node.MonoCamera)
    monoRight = pipeline.create(dai.node.MonoCamera)
    stereo = pipeline.create(dai.node.StereoDepth)
    spatialDetectionNetwork = pipeline.create(dai.node.MobileNetSpatialDetectionNetwork)
    pose_manip = pipeline.createImageManip()

    xoutDetection = pipeline.create(dai.node.XLinkOut)
    xoutDetection.setStreamName("Detection")
    xoutRGB = pipeline.create(dai.node.XLinkOut)
    xoutRGB.setStreamName("RGB")
    xoutBlazepose = pipeline.create(dai.node.XLinkOut)
    xoutBlazepose.setStreamName("Blazepose")
    xinFrame = pipeline.create(dai.node.XLinkIn)
    xinFrame.setStreamName("MaskedFrame")

    internal_fps = 30
    DET_INPUT_SIZE = (300,300)
    det_manip = pipeline.createImageManip()
    det_manip.initialConfig.setResize(DET_INPUT_SIZE[0], DET_INPUT_SIZE[1])
    det_manip.initialConfig.setKeepAspectRatio(False)
    camRGB.setBoardSocket(dai.CameraBoardSocket.CAM_A)
    camRGB.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    camRGB.setInterleaved(False)
    camRGB.setFps(internal_fps)
    monoLeft.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
    monoLeft.setCamera("left")
    monoRight.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
    monoRight.setCamera("right")
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
    stereo.setSubpixel(False)
    stereo.setLeftRightCheck(True)
    stereo.setConfidenceThreshold(230)
    stereo.setOutputSize(monoLeft.getResolutionWidth(), monoLeft.getResolutionHeight())
    spatialDetectionNetwork.setBlobPath(detection_nnPath)
    spatialDetectionNetwork.setConfidenceThreshold(0.5)
    spatialDetectionNetwork.input.setBlocking(False)
    spatialDetectionNetwork.setBoundingBoxScaleFactor(0.5)
    spatialDetectionNetwork.setDepthLowerThreshold(100)
    spatialDetectionNetwork.setDepthUpperThreshold(5000)

    monoLeft.out.link(stereo.left)
    monoRight.out.link(stereo.right)
    camRGB.preview.link(det_manip.inputImage)
    det_manip.out.link(spatialDetectionNetwork.input)
    spatialDetectionNetwork.out.link(xoutDetection.input)
    stereo.depth.link(spatialDetectionNetwork.inputDepth)

    if syncNN:
        spatialDetectionNetwork.passthrough.link(xoutRGB.input)
    else:
        camRGB.preview.link(xoutRGB.input)

    # Blazepose model
    xyz = True
    internal_frame_height = 450
    no_pos_estimate = False
    blazepose_model = BlazeposeDepthaiModule(
        input_src="rgb",
        pd_model=None,
        lm_model=None,
        smoothing=True,
        xyz=xyz,
        crop=False,
        internal_fps=internal_fps,
        internal_frame_height=internal_frame_height,
        force_detection=False,
        stats=True,
        trace=False,
        no_pos_estimate=no_pos_estimate)

    img_w, img_h = blazepose_model.set_pipeline(pipeline, camRGB, stereo, xinFrame, xoutBlazepose)
    renderer = BlazeposeRenderer(blazepose_model, show_3d=False, output=None)

    device = dai.Device()
    device.startPipeline(pipeline)
    calib_data = device.readCalibration()
    calib_lens_pos = calib_data.getLensPosition(dai.CameraBoardSocket.CAM_A)
    print(f"RGB calibration lens position: {calib_lens_pos}")
    camRGB.initialControl.setManualFocus(calib_lens_pos)

    qDetection = device.getOutputQueue("Detection")
    qRgb = device.getOutputQueue("RGB")
    qBlazepose = device.getOutputQueue("Blazepose")
    inQ = device.getInputQueue("MaskedFrame")

    counter = 0
    fps = 0
    startTime = time.monotonic()
    frame_count = 0
    traj_queue = []
    intention_queue = []
    righthand_queue = []
    lefthand_queue = []
    Predictor = IntentionPredictor(model_type=args.model_type)
    old_intention = None

    while True:
        frame = qRgb.get().getCvFrame()

        if qDetection.has():
            detections = qDetection.get().detections
            height, width = frame.shape[:2]
            nearest_dist = np.inf
            nearest_person = None
            send_flag = 0
            for detection in detections:
                if detection.label == 15 and detection.confidence > 0.6 and get_distance(detection) < 2500:
                    send_flag = 1
                    if detection.spatialCoordinates.z < nearest_dist:
                        nearest_dist = detection.spatialCoordinates.z
                        nearest_person = detection

            if send_flag == 0:
                for detection in detections:
                    if detection.label == 15 and detection.confidence > 0.6:
                        x1 = int(detection.xmin * width)
                        x2 = int(detection.xmax * width)
                        y1 = int(detection.ymin * height)
                        y2 = int(detection.ymax * height)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 1)
                        cv2.putText(frame, f"{detection.confidence:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255))

                cv2.putText(frame, f"NN fps: {fps:.2f}", (2, height - 4), cv2.FONT_HERSHEY_TRIPLEX, 0.4, (255,255,255))
                if show:
                    cv2.imshow("preview", frame)
                if cv2.waitKey(1) == ord('q'):
                    break

            elif send_flag == 1 and nearest_person:
                mask = np.zeros(frame.shape[:2], dtype="uint8")
                x1 = int(max((nearest_person.xmin-0.05),0) * width)
                x2 = int(min((nearest_person.xmax+0.05),1) * width)
                y1 = int(max((nearest_person.ymin-0.05),0) * height)
                y2 = int(min((nearest_person.ymax+0.05),1) * height)
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
                masked_frame = cv2.bitwise_and(frame, frame, mask=mask)

                img = dai.ImgFrame()
                img.setData(masked_frame.transpose(2,0,1).flatten())
                img.setTimestamp(time.monotonic())
                img.setWidth(img_w)
                img.setHeight(img_h)
                img.setType(dai.RawImgFrame.Type.BGR888p)
                inQ.send(img)

                if qBlazepose.has():
                    res = marshal.loads(qBlazepose.get().getData())
                    body = blazepose_model.inference(res)
                    if body:
                        upperbody = np.concatenate((body.landmarks[11:25,:], body.landmarks[0:1,:]), axis=0)
                        body.landmarks = upperbody
                        masked_frame = renderer.draw(masked_frame, body)

                        frame_count += 1
                        cv2.putText(masked_frame, f"frame: {frame_count}", (2, frame.shape[0] - 20), cv2.FONT_HERSHEY_TRIPLEX, 0.4, (255,255,255))

                        landmarks = body.landmarks_world
                        righthand = landmarks[16]
                        lefthand = landmarks[15]
                        upperbody = body.landmarks

                        traj_queue.append(upperbody)
                        if len(traj_queue) > frame_size:
                            traj_queue.pop(0)

                        if len(traj_queue) == frame_size:
                            poses = np.array(traj_queue)
                            poses_norm = 2*(poses - poses.min()) / (poses.max() - poses.min())
                            poses_world = camera_to_world(poses_norm)
                            poses_world[:, :, 2] -= np.min(poses_world[:, :, 2])
                            inputs = torch.tensor(poses_world.reshape(1, frame_size, -1)).float()
                            _, pred_intention = Predictor.predict(inputs, args.restrict)
                            intention = get_intention(pred_intention)

                            righthand_pose = body.xyz / 10 + righthand * 100
                            lefthand_pose = body.xyz / 10 + lefthand * 100
                            righthand_xpose = righthand_pose[0]
                            lefthand_xpose = lefthand_pose[0]

                            if intention:
                                print(f"[Detected Intention] {intention}")
                                cv2.putText(masked_frame, f"intention: {intention}", (2, frame.shape[0] - 68), cv2.FONT_HERSHEY_TRIPLEX, 0.4, (255,255,255))

                            cv2.putText(masked_frame, "right hand x: {:.2f}, y: {:.2f}, z: {:.2f}".format(*righthand_pose), (2, frame.shape[0] - 52), cv2.FONT_HERSHEY_TRIPLEX, 0.4, (255,255,255))
                            cv2.putText(masked_frame, "left hand x: {:.2f}, y: {:.2f}, z: {:.2f}".format(*lefthand_pose), (2, frame.shape[0] - 36), cv2.FONT_HERSHEY_TRIPLEX, 0.4, (255,255,255))

                    if show:
                        cv2.imshow("preview", masked_frame)
                    if cv2.waitKey(1) == ord('q'):
                        break

        counter += 1
        current_time = time.monotonic()
        if (current_time - startTime) > 1:
            fps = counter / (current_time - startTime)
            counter = 0
            startTime = current_time

    device.close()

if __name__ == '__main__':
    parentDir = Path(__file__).parent
    detection_nnPath = str((parentDir / Path('./models/mobilenet-ssd_openvino_2021.4_6shave.blob')).resolve().absolute())

    parser = argparse.ArgumentParser()
    parser.add_argument('--syncNN', action="store_true", help="sync the output of detection network with the input of pose estimation network")
    parser.add_argument('--show', action="store_true", help="show real time camera video")
    parser.add_argument('--task', default="test", help="name for traj.pkl and camera video")
    parser.add_argument('--seq_len', default=5, type=int, help="input frame window")
    parser.add_argument('--send_window', default=3, type=int, help="send if intention is consecutively recognized in send_window")
    parser.add_argument('--video', action="store_true", help="save video, else save images")
    parser.add_argument('--restrict', type=str, default="ood", help='four options:[no,working_area,ood,all]')
    parser.add_argument('--outer_restrict', type=str, default="working_area", help='outer restriction')
    parser.add_argument('--model_type', type=str, default="final_intention", help='two options:[final_intention,final_traj]')
    args = parser.parse_args()

    intention_sender(args)
