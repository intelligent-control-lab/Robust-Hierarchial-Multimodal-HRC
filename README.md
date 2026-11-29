# Robustifying Long-term Human-Robot Collaboration through a Multimodal and Hierarchical Framework

[Project website](https://patricia1019.github.io/HRC2026/) · [Paper on arXiv (v2)](https://arxiv.org/abs/2411.15711v2) · [Original demo](https://www.youtube.com/watch?v=2kkANN9ueVY)

This repository contains the original hierarchical and multimodal HRC implementation. The project website also presents the newer intent- and progress-aware manuscript and its demonstration.

![Architecture](assets/images/architecture.png)

## Abstract
Long-term Human-Robot Collaboration (HRC) is crucial for developing flexible manufacturing systems and for integrating companion robots into daily human environments over extended periods. However, sustaining such collaborations requires overcoming challenges such as accurately understanding human intentions, maintaining robustness in noisy and dynamic environments, and adapting to diverse user behaviors.
This paper presents a novel **multimodal** and **hierarchical** framework to address these challenges, facilitating efficient and robust long-term HRC. In particular, the proposed multimodal framework integrates visual observations with speech commands, which enables intuitive, natural, and flexible interactions between humans and robots. Additionally, our hierarchical approach for human detection and intention prediction significantly enhances the system's robustness, allowing robots to better understand human behaviors. The proactive understanding enables robots to take timely and appropriate actions based on predicted human intentions. 
We deploy the proposed multimodal hierarchical framework to the KINOVA GEN3 robot and conduct extensive user studies on real-world long-term HRC experiments. 
## Video demonstration

[![Watch the original HRC demo](https://i.ytimg.com/vi/2kkANN9ueVY/maxresdefault.jpg)](https://www.youtube.com/watch?v=2kkANN9ueVY)

## Environment
### Hardware
- KINOVA GEN3 robot arm
- OAK-D Lite RGB-D camera
- Microphone

### Software
- Ubuntu 20.04
- Python 3.9
- ROS

To set up the environment, run:
```
conda env create -f env_ubuntu2004.yml

conda activate hrc
```

## Prerequisites

Download `deepspeech-0.9.3-models.pbmm` and `deepspeech-0.9.3-models.scorer` from the [DeepSpeech 0.9.3 release](https://github.com/mozilla/DeepSpeech/releases/tag/v0.9.3) and save both files in `speech/`.

Follow the [robot controller setup instructions](https://github.com/intelligent-control-lab/robot_controller_ros).

To activate the robot controller, run:
```
source devel/setup.bash

roslaunch kinova kinova_bringup.launch

rosrun rqt_gui rqt_gui

roscore
```
Once the robot is activated, you can see the robot arm moving.

## Usage

Run these commands from the repository root in separate terminals with the `hrc` environment active. Use a task name ending in three digits, such as `task_id001`.

```bash
python controller/receiver.py
python run.py --show --task task_id001
python speech/speech_recognize.py
```

## Citation

```bibtex
@article{yu2024robustifying,
  title = {Robustifying Long-term Human-Robot Collaboration through a Multimodal and Hierarchical Framework},
  author = {Yu, Peiqi and Abuduweili, Abulikemu and Liu, Ruixuan and Liu, Changliu},
  journal = {arXiv preprint arXiv:2411.15711},
  year = {2024}
}
```
