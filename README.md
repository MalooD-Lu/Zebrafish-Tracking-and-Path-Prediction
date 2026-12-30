# Zebrafish Tracking and Path Prediction

> ML research internship project · **National Health Research Institutes (NHRI), Taiwan** · May – August 2024

## Overview

This project focuses on the tracking and path prediction of **zebrafish** for understanding their behavior and movement patterns. The goal is to analyze the zebrafish's movements, which can offer valuable insights into neurological and developmental processes.

### Key Objectives

- **Tracking** the zebrafish's movement in 3D space using videos captured from dual cameras.
- **Path prediction** based on the tracked data to estimate future movement trajectories.
- **Behavioral analysis** for understanding neurological functions in zebrafish.

## Results

- **Detection:** YOLOv7 detects zebrafish with **88% precision and 92% recall**, outperforming traditional Kalman-filter approaches by ~10% accuracy.
- **3D tracking:** an OpenCV + PyTorch stereovision pipeline extracts 3D coordinates with **RMSE < 0.05 m**, enabling analysis of spatial movement patterns.
- **Visualisation:** an interactive **PyQt5 dashboard** displays live trajectories and reduces manual tracking time by **~30%**.

## Technologies Used

- **Python** — core language
- **YOLOv7** — fish detection
- **OpenCV** — computer vision and video processing
- **PyTorch** — model inference and stereo pipeline
- **PyQt5** — interactive GUI
- **Jupyter Notebook** — analysis and data visualisation
- **Dual-lens camera setup** — capturing stereo video for 3D tracking

## Features

- **3D Coordinates Extraction** — extracts 3D coordinates of the zebrafish from the captured video.
- **Trajectory Mapping** — static and dynamic visualizations of zebrafish trajectories.
- **Real-time Tracking** — real-time tracking and prediction of movement patterns.
- **GUI Interface** — interactive interface to control and monitor tracking, display results and analyse movement.

## Repository Contents

| File | Purpose |
|---|---|
| `clean_code.py` | Core tracking pipeline |
| `detection with 3d coordinates.py` | YOLOv7 detection → 3D coordinate extraction |
| `camcalWithOpevncvDataCollection.py` | Camera calibration data collection |
| `checkerCaliWithPython.py` | Calibration checkerboard processing |
| `fish_cod_saved_excel.py` | Save tracked fish coordinates to Excel |
| `save_excel_plot_3d.py` | Plot 3D trajectories from saved data |
| `static_with_gui.py` | PyQt5 dashboard for visualisation |

## Getting Started

### Prerequisites

- Python 3.x
- A CUDA-capable GPU is recommended for YOLOv7 inference
- The [YOLOv7](https://github.com/WongKinYiu/yolov7) repository (`models/`, `utils/`) and weights alongside these scripts

### Install

```bash
pip install -r requirements.txt
```

### Run

Start with the PyQt5 dashboard (`static_with_gui.py`) or the command-line pipeline (`detection with 3d coordinates.py`). Update the video / calibration paths at the top of each script to point to your own recordings.
