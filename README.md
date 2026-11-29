# Robustifying Long-term Human-Robot Collaboration through an Intent- and Progress-Aware Framework

**Peiqi Yu†, Yuner Zhang†, Abulikemu Abuduweili, Jianlin Dou, Ruixuan Liu, and Changliu Liu**

† Peiqi Yu and Yuner Zhang contributed equally to this work.

[Project website](https://patricia1019.github.io/HRC2026/) · [Toy car assembly demo](https://www.youtube.com/watch?v=uQEDsGZp1uM) · [Earlier preprint on arXiv (v2)](https://arxiv.org/abs/2411.15711v2)

## Overview

This repository implements an intent- and progress-aware framework for human-led assembly with a KINOVA GEN3 robot. The robot estimates which parts are already assembled, predicts the next feasible step, and uses human motion and speech to decide when and how to assist. Explicit speech can override an inferred action or the suggested next step. For example, reaching for a connector can trigger delivery of the tube suggested by assembly progress, while saying “long” selects the long tube directly.

The expanded manuscript evaluates the framework in a toy car assembly study with 10 participants across 720 trials. With assistance-plan prediction and multimodal perception enabled, it reports a 91.8% average task success rate, 93.3% assistance-plan prediction accuracy, and an 84% overall user satisfaction score. Average completion time decreased by 15.9% relative to the study baseline without plan prediction or multimodal perception.

## Video demonstrations

### Intent- and progress-aware toy car assembly

[![Watch the toy car assembly demo](https://i.ytimg.com/vi/uQEDsGZp1uM/hqdefault.jpg)](https://www.youtube.com/watch?v=uQEDsGZp1uM)

### Original HRC demonstration

[![Watch the original HRC demo](https://i.ytimg.com/vi/2kkANN9ueVY/maxresdefault.jpg)](https://www.youtube.com/watch?v=2kkANN9ueVY)

## Pipeline

![Architecture of the original multimodal and hierarchical HRC framework](assets/images/architecture.png)

| Module | Entry point | Role |
| --- | --- | --- |
| Assembly progress | [`rebuild/perception.py`](rebuild/perception.py), [`rebuild/GCN.py`](rebuild/GCN.py) | Uses RGB-D observations, YOLO detections, and ICP registration to match parts to the target assembly. A graph convolutional network ranks candidate parts within the assembly rules. The node publishes the recommended tube type, assembly poses, and wheel status on `/build`, `/pose`, and `/wheel_flag`. |
| Visual intent | [`run.py`](run.py), [`traj_intention/`](traj_intention/) | Uses depth to select the collaborator, BlazePose to estimate upper-body landmarks, and DLinear to forecast five pose frames from the previous five. The classifier predicts reaching for connectors, screws, or wheels, or no action. |
| Speech recognition | [`speech/speech_recognize.py`](speech/speech_recognize.py) | Uses voice activity detection and DeepSpeech. The ROS receiver accepts `short`, `long`, `spin`, `rotate`, `get up`, and `stop` from this node. Visual intent and speech both publish on `/chatter`. |
| Robot assistance | [`controller/receiver.py`](controller/receiver.py), [`controller/vision_module.py`](controller/vision_module.py) | Combines the intent and progress messages to select part delivery, rotation, lifting, or stopping. Uses robot pose feedback to execute waypoints and a robot-side RGB-D stream to localize tubes for grasping. |

The manuscript also evaluates online adaptation that updates the trajectory predictor while keeping the action classifier fixed.

## Setup

The reference setup uses Ubuntu 20.04, Python 3.9, ROS 1, a KINOVA GEN3 arm with gripper, an OAK-D Lite for human pose estimation, a microphone, and an Intel RealSense RGB-D camera for assembly tracking. The receiver also expects registered RGB-D images and camera calibration on the robot-side `/camera/...` ROS topics.

Create the Conda environment from the repository root.

```bash
conda env create -f env_ubuntu2004.yml
conda activate hrc_1
```

The nodes also require ROS Python bindings, including `rospy` and `cv_bridge`, and the perception dependencies used by the updated code, including DepthAI, PyTorch, PyTorch Geometric, Ultralytics, `pyrealsense2`, MediaPipe, and MuJoCo. Use ROS bindings compatible with the Python interpreter in the environment. For ROS bringup and the robot workspace, follow the [robot controller setup instructions](https://github.com/intelligent-control-lab/robot_controller_ros).

### Model files

The visual intent checkpoint is included at `traj_intention/checkpoints_new/final.pth`. Supply the following files before starting the corresponding nodes.

| Node | Required files |
| --- | --- |
| Assembly perception | `rebuild/runs/seg.pt` and `rebuild/runs/obb.pt` |
| Robot-side tube detection | `models/best_yolov8_standing_tubes.pt` and `models/best_yolov8_lying_tubes.pt` |
| Speech recognition | `speech/deepspeech-0.9.3-models.pbmm` and `speech/deepspeech-0.9.3-models.scorer` from the [DeepSpeech 0.9.3 release](https://github.com/mozilla/DeepSpeech/releases/tag/v0.9.3) |

The four YOLO weight files are external prerequisites. The assembly script loads camera intrinsics from `rebuild/camera_intrinsics.npy` and uses a camera-to-robot transform defined in `rebuild/perception.py`. Use calibration that matches your camera placement and depth scale.

## Run the pipeline

Start the robot and camera drivers and ensure the ROS master is running. In each terminal, activate `hrc_1`, source the ROS workspace, and run from the repository root. Start each node in a separate terminal.

```bash
python controller/receiver.py
python rebuild/perception.py
mkdir -p human_traj
python run.py --show --task task_id001
python speech/speech_recognize.py --device "$MICROPHONE_INDEX"
```

The assembly node waits for an OK hand gesture before processing the scene. Use a fresh task name ending in three digits for each recording. Run `python speech/speech_recognize.py --list-devices` to find the microphone index, then set `MICROPHONE_INDEX` in the speech terminal.

## Citation

```bibtex
@unpublished{yu2026robustifying,
  title = {Robustifying Long-term Human-Robot Collaboration through an Intent- and Progress-Aware Framework},
  author = {Yu, Peiqi and Zhang, Yuner and Abuduweili, Abulikemu and Dou, Jianlin and Liu, Ruixuan and Liu, Changliu},
  year = {2026},
  note = {Expanded manuscript},
  url = {https://patricia1019.github.io/HRC2026/}
}
```
