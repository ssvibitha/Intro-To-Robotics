# Intro to Robotics

A collection of robotics and computer vision modules covering coordinate transformations, camera calibration and 3D-to-2D projection, grid-based path planning, and OpenCV-based object recognition.

---

## Table of Contents

- [Modules Overview](#modules-overview)
  - [1. Transformation Matrices Learning Module](#1-transformation-matrices-learning-module)
  - [2. Camera Calibration Matrix](#2-camera-calibration-matrix)
  - [3. Path Planning (D* Lite & Firefly Algorithm)](#3-path-planning-d-lite--firefly-algorithm)
  - [4. Object Recognition System](#4-object-recognition-system)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Outputs](#outputs)
- [Notes & Troubleshooting](#notes--troubleshooting)

---

## Modules Overview

### 1. Transformation Matrices Learning Module
Introduces rigid-body spatial transformations fundamental to robotics:
- **Rotation and Translation**: Representing orientation and position of robot frames relative to the world frame.
- **Homogeneous Transformation Matrices ($4 \times 4$)**: Combining rotation and translation into a single matrix to chain coordinate frame transformations (e.g., world frame $\rightarrow$ robot/camera frame).
- **Point Projection Foundations**: Transforming 3D homogeneous coordinates $(X, Y, Z, 1)^T$ across coordinate frames.

---

### 2. Camera Calibration Matrix
Implemented in [`Camera_Calibration.ipynb`](Camera_Calibration.ipynb).

This notebook demonstrates how a robot pose transformation matrix and camera intrinsic calibration matrix project 3D world coordinates onto a 2D image plane:
- **Robot Pose Transformation (`T_W_R`)**: $4 \times 4$ matrix mapping 3D world coordinates to the robot/camera frame.
- **Camera Calibration Matrix (`C`)**: $4 \times 4$ intrinsic matrix with focal lengths ($f_x = 1421.28$, $f_y = 1420.64$) and principal point ($c_x = 865.24$, $c_y = 528.13$).
- **Projection & Normalization**: Computes $P_{\text{unnormalized}} = C \cdot (T_{W\_R} \cdot P_{\text{world}})$ and normalizes by depth $w$ to obtain predicted image coordinates $(u_{\text{pred}}, v_{\text{pred}})$.
- **Error Evaluation**: Compares predicted coordinates against observed pixel coordinates across 4 objects (**A**, **B**, **D**, **E** — 16 corners total), computing squared error, per-object RMSE, and overall RMSE (`23.53 pixels`).

---

### 3. Path Planning (D* Lite & Firefly Algorithm)
Implemented in [`Path_Planning.ipynb`](Path_Planning.ipynb).

Compares deterministic incremental graph search against a nature-inspired metaheuristic on a `20 x 20` 4-connected grid with static wall obstacles (`START = (1, 1)`, `GOAL = (18, 18)`):
- **D* Lite (`DStarLite`)**: Computes an optimal shortest path using $g$-values, $rhs$-values, a versioned priority queue, and Manhattan distance heuristic.
- **Firefly Algorithm (`firefly_algorithm`)**: Evolves a population of valid paths (`population=40`, `iterations=150`) minimizing a fitness function combining path length and turn penalty:
  $$\text{fitness} = \text{path\_length} + 0.3 \times \text{count\_turns}$$
  Includes multiple candidate-generation strategies explored in the notebook (randomized A*, randomized DFS, and goal-biased random walk) alongside waypoint crossover and segment mutation.
- **Evaluation Metrics**: Benchmarks both algorithms over 10 trials on success rate, average execution time, average path length, average number of turns, and collision-free path count.

---

### 4. Object Recognition System
Implemented in [`object_recognition/object_recognition.py`](object_recognition/object_recognition.py).

A Python and OpenCV pipeline that performs camera calibration, lens distortion correction, landmark/keypoint detection, and feature-based object recognition:
1. **Camera Calibration (`calibrate_camera`)**:
   - Detects internal chessboard corners (`CHESSBOARD_SIZE = (9, 6)`) from images in `calibration_images/` and refines them with `cv2.cornerSubPix`.
   - Estimates the camera matrix $K$, distortion coefficients, and RMS reprojection error via `cv2.calibrateCamera`, saving them to `output/camera_calibration.npz`.
2. **Resolution Scaling & Undistortion (`scale_camera_matrix`, `process_query`)**:
   - Scales intrinsic parameters ($f_x, f_y, c_x, c_y$) if a query image resolution differs from calibration images.
   - Removes lens distortion with `cv2.undistort`.
3. **Landmark Detection & Feature Matching (`match_features`)**:
   - Extracts **SIFT** keypoints and descriptors (`cv2.SIFT_create()`).
   - Matches descriptors between `reference.jpg` and each query image using **BFMatcher** (`cv2.NORM_L2`, $k=2$) and **Lowe's ratio test** (`RATIO_THRESHOLD = 0.75`).
   - Estimates planar homography with **RANSAC** (`cv2.findHomography`, `RANSAC_THRESHOLD = 5.0`).
4. **Object Localization & Reporting (`save_results`)**:
   - Marks an object as `OBJECT RECOGNIZED` when `good_matches >= 15` and `inlier_count >= 8`, projecting the reference bounding box onto the query image.
   - Compares detection metrics **before and after undistortion** and writes a summary table to `output/observation_table.csv`.

---

## Project Structure

```text
Intro-To-Robotics/
├── Camera_Calibration.ipynb          # 3D-to-2D projection & RMSE localization notebook
├── Path_Planning.ipynb               # D* Lite vs. Firefly Algorithm path planning notebook
├── object_recognition/
│   ├── object_recognition.py         # OpenCV camera calibration & SIFT object recognition
│   ├── reference.jpg                 # Reference object image
│   ├── calibration_images/           # Chessboard images for camera calibration
│   ├── query_images/                 # Query images (query_image1.jpg .. query_image4.jpg)
│   └── output/                       # Generated calibration data, result images, and CSV
│       └── observation_table.csv     # Before/after undistortion matching metrics
├── .gitignore                        # Ignores generated *.npz calibration files
└── README.md                         # Project documentation
```

---

## Prerequisites

- **Python**: 3.8 or higher
- **Packages**:
  - `numpy`
  - `pandas` (for `Camera_Calibration.ipynb`)
  - `opencv-python` (4.4+ recommended, includes `cv2.SIFT_create()`)
  - `jupyter` / `notebook` or **Google Colab** (to run `.ipynb` notebooks)

---

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/ssvibitha/Intro-To-Robotics.git
   cd Intro-To-Robotics
   ```

2. **(Recommended) Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install numpy pandas opencv-python jupyter
   ```

---

## How to Run

### Running the Notebooks (Modules 2 & 3)
Open the notebooks locally with Jupyter:
```bash
jupyter notebook
```
Then open and run all cells in:
- `Camera_Calibration.ipynb`
- `Path_Planning.ipynb`

*(Alternatively, upload and run either `.ipynb` file directly in Google Colab.)*

### Running the Object Recognition System (Module 4)
1. Ensure chessboard calibration images are placed in `object_recognition/calibration_images/`, the target image is at `object_recognition/reference.jpg`, and query images (`query_image1.jpg`–`query_image4.jpg`) are in `object_recognition/query_images/`.
2. Run the script:
   ```bash
   python object_recognition/object_recognition.py
   ```
3. Inspect the displayed OpenCV windows (`Undistorted`, `Recognition result`, and `Landmark matches`), then press any key while an image window is focused to close all windows.

---

## Outputs

- **Camera Calibration Notebook**:
  - Prints per-corner predicted vs. observed coordinates, per-object RMSE, and overall RMSE.
  - Saves `camera_localization_results.csv` in the working directory.
- **Path Planning Notebook**:
  - Prints benchmark statistics (success rate, average runtime, average path length, average turns, collision-free count) and resulting coordinate paths for D* Lite and Firefly Algorithm.
- **Object Recognition Script** (written to `object_recognition/output/`):
  - `camera_calibration.npz` — Saved camera matrix $K$, distortion coefficients, and image size.
  - `undistorted_<query>.jpg` — Lens-corrected query images.
  - `landmark_matches_<query>.jpg` — RANSAC inlier feature matches between reference and undistorted query images.
  - `recognition_<query>.jpg` — Query images annotated with the projected bounding box and recognition status.
  - `observation_table.csv` — Keypoint, good match, RANSAC inlier, and recognition comparison before vs. after undistortion.

---

## Notes & Troubleshooting

- **SIFT Availability**: OpenCV 4.4+ includes `cv2.SIFT_create()` in standard `opencv-python`. If you use an older OpenCV version, install `opencv-contrib-python` instead.
- **Chessboard Pattern**: `object_recognition.py` expects a chessboard with `9 x 6` **internal** corners (`CHESSBOARD_SIZE = (9, 6)`), and at least 3 valid calibration images of uniform resolution (10–20 images recommended).
- **Headless Environments**: `object_recognition.py` opens GUI windows via `cv2.imshow`. Run it in a local desktop environment with display support.
- **`.gitignore`**: Calibration binaries (`*.npz`) are excluded from version control via `.gitignore`.