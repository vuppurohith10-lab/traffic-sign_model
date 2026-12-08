# AI Traffic Sign Detection for QNX-Based SDV

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO26s-Computer%20Vision-blue)
![QNX](https://img.shields.io/badge/QNX-8.0-black)
![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-4B-red)
![AI](https://img.shields.io/badge/AI-Edge%20Computing-green)

## Overview

An AI-powered traffic sign detection system developed for a QNX-based Software-Defined Vehicle (SDV) with Vehicle-to-Vehicle (V2V) communication.

The system uses a custom-trained YOLO model to detect traffic signs through a camera and provide detection information to the vehicle controller. Both AI inference and vehicle control applications run on a Raspberry Pi 4B powered by QNX 8.0.

The project combines computer vision, edge AI, embedded systems and real-time vehicle control.

## Key Features

- Real-time traffic sign detection using YOLO26s.
- Custom-trained traffic sign detection model.
- On-device AI inference on Raspberry Pi.
- QNX 8.0 operating system integration.
- Parallel execution of AI inference and vehicle control.
- Traffic sign-based vehicle speed control.
- Detection confidence monitoring.
- JSON and text-based detection output.
- Detection logging for debugging and analysis.
- Integration with an SDV and V2V communication system.

## System Architecture

```text
             Camera
                |
                v
       Image Acquisition
                |
                v
      YOLO26s AI Inference
                |
                v
      Traffic Sign Detection
                |
                v
       Detection Interface
                |
                v
     QNX Vehicle Controller
                |
       +--------+--------+
       |        |        |
       v        v        v
     Motor   Dashboard   V2V
     Control   Display   Communication
```

## Traffic Sign Classes

The custom dataset contains five traffic sign classes.

| Class ID | Traffic Sign | Intended Vehicle Response |
|---|---|---|
| 0 | SPEED_LIMIT | Reduce vehicle speed |
| 1 | NO_ENTRY | Stop the vehicle |
| 2 | PEDESTRIAN_CROSSING | Slow down |
| 3 | SLIPPERY_ROAD | Reduce speed for safety |
| 4 | SCHOOL_ZONE | Maintain reduced speed |

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Object Detection | YOLO26s |
| Deep Learning | PyTorch |
| Computer Vision | OpenCV |
| Operating System | QNX 8.0 |
| Edge Computing Platform | Raspberry Pi 4B |
| Vehicle Controller | C |
| Data Exchange | Text and JSON |
| Communication | V2V |

## Project Structure

```text
traffic-sign_model/
├── README.md
├── main.py
├── qnx_camera_helper.py
├── YOLO26s_Traffic_Signs/
├── runs/
├── latest.txt
├── latest_detection.json
└── detection_log.txt
```

### File Description

| File | Description |
|---|---|
| main.py | Main AI traffic sign detection application |
| qnx_camera_helper.py | QNX camera integration helper |
| YOLO26s_Traffic_Signs/ | Traffic sign model-related resources |
| runs/ | Model training results and weights |
| latest.txt | Latest detection information |
| latest_detection.json | Structured detection information |
| detection_log.txt | Traffic sign detection history |

Runtime output files are generated locally and may be excluded from Git.

## Model Training

The YOLO26s model is trained using a custom traffic sign dataset.

The training process includes:

1. Traffic sign image collection.
2. Image annotation and class labeling.
3. Dataset preparation.
4. YOLO model training.
5. Model validation and evaluation.
6. Deployment on the QNX-based edge computing platform.

### Model Weights

- `best.pt` — Best-performing checkpoint based on validation metrics.
- `last.pt` — Checkpoint from the final training epoch.

## Installation

Clone the repository:

```bash
git clone https://github.com/vuppurohith10-lab/traffic-sign_model.git

cd traffic-sign_model
```

For a supported Linux development environment, create a Python virtual environment:

```bash
python3 -m venv traffic-env
source traffic-env/bin/activate
```

Install the required Python packages:

```bash
pip install ultralytics opencv-python numpy
```

QNX deployment requires compatible Python packages, inference dependencies and camera support for the target platform.

## Running the Application

```bash
python3 main.py
```

Configure the model weight path and camera settings according to the deployment environment.

## QNX Integration

The AI detection application and QNX vehicle controller execute concurrently on the Raspberry Pi.

The AI application handles:

- Camera image acquisition.
- Neural network inference.
- Traffic sign classification.
- Detection confidence estimation.
- Detection data generation.

The QNX vehicle controller handles:

- Vehicle decision-making.
- Motor control.
- Sensor monitoring.
- Safety-related vehicle responses.
- Dashboard updates.
- V2V communication.

This separation provides a modular architecture in which AI perception and vehicle control can be developed independently.

## Software-Defined Vehicle Concept

The project demonstrates how vehicle behavior can be controlled through software rather than relying entirely on fixed hardware logic.

By updating the AI model or vehicle control software, additional traffic sign classes and vehicle behaviors can be introduced without redesigning the entire hardware system.

## Applications

- Intelligent transportation systems.
- Advanced Driver Assistance Systems (ADAS) prototypes.
- Autonomous vehicle research.
- Automotive embedded systems.
- Edge AI applications.
- Software-Defined Vehicles.
- Cooperative vehicle communication.

## Future Enhancements

- Traffic sign priority-based decision-making.
- Multi-object detection and tracking.
- Lane detection.
- Traffic light recognition.
- AI inference optimization.
- Improved V2V hazard sharing.
- End-to-end latency measurement.
- Automotive Ethernet and CAN integration.

## Project Objective

To develop an intelligent QNX-based Software-Defined Vehicle prototype that integrates AI traffic sign detection, real-time vehicle control and V2V communication on a unified embedded computing platform.

## Author

**V. Rohith**

GitHub: [vuppurohith10-lab](https://github.com/vuppurohith10-lab)

---

**QNX | Edge AI | Computer Vision | Embedded Systems | Software-Defined Vehicles**

*Developed for academic research and prototype demonstration. Not intended for safety-certified production vehicle deployment.*
