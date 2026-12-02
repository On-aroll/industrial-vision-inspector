# Industrial Vision Inspector

A PyQt5-based industrial machine vision platform for real-time fastener segmentation, multi-frame tracking, SQLite inventory synchronization, unknown-part auto-archiving, and visual OpenCV pipeline prototyping.

## Overview

The repository contains two PyQt5 desktop applications and trained YOLOv8-CBAM-Seg weights/experiments for 10 industrial fastener categories:

1. **Smart Vision Inspection & Inventory Hub (`app.py`)**
   - **Launcher & Environment Config (`LauncherUI`)**:
     - Video input selection: GigE industrial camera (`MVGigE.dll` ctypes wrapper with async Bayer-to-BGR decoding) or standard USB/integrated webcam (`cv2.VideoCapture`).
     - Dual-model cascade pipeline: optional **Model A** (region/boundary segmentation) + **Model B** (part classification/detection), supporting `.pt`, `.onnx`, and OpenVINO IR (`best.xml` / `best.bin`).
     - Automatic `imgsz` (`320` / `416` / `640`) detection from `.pt` / `.onnx` metadata, CUDA GPU / multi-thread CPU toggle, and an OpenCV DNN ONNX fallback (`safe_opencv_dnn_predict`) for legacy CPU environments.
     - Tunable thresholds and virtual conveyor lines (**Registration Line**, **Log & DB Line**, **Kill Line**).
   - **Tracking, Unknown-Part Discovery & SQLite Persistence (`IoUTracker` + `ai_thread`)**:
     - Multi-frame score voting (`TRACKER_VOTE_FRAMES`), velocity-extrapolated mask/bbox rendering, and dynamic reclassification (`RECLASSIFY_FRAMES`).
     - Virtual-line workflow: registers entering objects, deducts stock & archives original/crop images asynchronously upon crossing the log line, and clears tracks past the kill line.
     - Automatic unknown-part capture (`NEW_part_XX`): crops original image, polygon mask, and segmented foreground into `未识别零件抓取/` and registers new entries in SQLite (`parts_info`, `untrained_parts_log`, `recognition_history`).
   - **Monitoring Dashboard (`IndustrialUI`)**:
     - Live video overlay with segmentation contours, track IDs, confidence badges, and smoothed FPS.
     - Interactive SQLite inventory tree (`Double-click` to rename newly discovered parts, update material, or adjust stock via `EditPartDialog`).
     - Real-time industrial camera exposure/gain sliders, live algorithm parameter injection, and scrolling thumbnail log cards.

2. **Visual CV Node-Flow Editor (`cv_node_editor/`)**
   - Drag-and-drop PyQt5 `QGraphicsScene` / `QGraphicsView` visual programming canvas for OpenCV workflows.
   - Supports local image files, webcam capture, and optional GigE industrial cameras.
   - Built-in nodes:
     - **I/O & Mixing**: Image Source, Resizable Output Preview, Dual-Input Blend
     - **Color & Filtering**: Grayscale, Invert, HSV conversion, Gaussian Blur, Median Filter
     - **Edges & Morphology**: Canny, Sobel X/Y, Fixed Threshold, Otsu Threshold, Dilate, Erode
     - **Computational Geometry**: Delaunay/Voronoi Tessellation, Convex Hull
     - **Macro Pipelines**: QR/Barcode Decoder, Haar Face Detection, Sketch Filter, Red Color Splash, Emboss, Motion Blur, Polygon Approximation
     - **4 Canvas Themes**: Dark, Warm, Mint, Light

## Project Structure

```text
industrial-vision-inspector/
├── app.py                        # Main PyQt5 inspection, tracking & SQLite inventory application
├── db_init.py                    # SQLite schema & 10-class default fastener catalog seeder
├── launcher_config.json          # Default relative model/camera configuration
├── requirements.txt              # Python package dependencies
├── cv_node_editor/               # Modular PyQt5 visual OpenCV node-flow editor
│   ├── main.py
│   ├── graphics/
│   ├── nodes/
│   └── widgets/
├── models/                       # Lightweight trained weights & sanitized training curves
│   ├── README.md
│   ├── fastener_seg_416/         # Primary 416x416 YOLOv8n-CBAM-Seg (.pt, .onnx, OpenVINO IR)
│   ├── fastener_boundary_416/    # Secondary 416x416 region/boundary segmentation model (.pt)
│   └── experiments/              # 640x640 baseline vs CBAM+WIoU training curves & CSVs
├── samples/                      # 8 sample fastener images for testing
└── scripts/
    ├── verify_onnx.py            # ONNX Runtime execution provider diagnostic script
    └── world_mog2_prototype.py   # Experimental YOLO-World + MOG2 + HSV/LBP prototype
```

## Supported Fastener Classes

| Class ID | Identifier | Description (CN) | Default Material |
| :--- | :--- | :--- | :--- |
| `0` | `alloy_socket_cap_bolt` | 合金内六角圆柱头螺栓 | 合金钢 |
| `1` | `carbon_socket_cap_bolt` | 碳钢内六角圆柱头螺栓 | 304不锈钢 |
| `2` | `cross_countersunk_tapping_screw` | 十字槽沉头自攻螺钉 | 45号钢 |
| `3` | `cross_pan_head_machine_screw` | 十字槽盘头机螺钉 | 低碳钢 |
| `4` | `hex_bolt` | 外六角螺栓 | 中碳钢 |
| `5` | `nut` | 螺母 | 镀锌碳钢 |
| `6` | `socket_pan_head_bolt` | 盘头内六角螺栓 | 碳钢 |
| `7` | `spring washer` | 弹簧垫圈 | 弹簧钢65Mn |
| `8` | `step_bolt` | 台阶螺栓 | 不锈钢 |
| `9` | `washer` | 垫圈 | 低碳钢 |

## Quick Start

### 1. Install Dependencies

Python 3.8–3.11 is recommended (matching `PyQt5` and `ultralytics` / `openvino` wheel availability):

```bash
pip install -r requirements.txt
```

### 2. Initialize Database (Optional)

`app.py` automatically creates and seeds `factory_data.db` on first launch, or you can initialize it explicitly:

```bash
python db_init.py
```

### 3. Run the Inspection System

```bash
python app.py
```

- In the launcher window, `launcher_config.json` pre-selects `models/fastener_seg_416/weights/best.pt` and `models/fastener_boundary_416/weights/best.pt` with **Webcam 0** (`last_cam_idx: 1`) so it can run on a standard PC without industrial camera hardware.
- To use a GigE industrial camera (`MVGigE`), place your vendor `MVGigE.dll` in the repository root and select `工业相机 (MVGigE)` in the launcher.

### 4. Run the Visual CV Node Editor

```bash
python cv_node_editor/main.py
```

Drag nodes from the left palette onto the canvas, connect output sockets (green) to input sockets (red), and open `📸 图像源 (Input)` to test on images from `samples/` or a live camera.

## Model Performance Summary

See [`models/README.md`](models/README.md) for detailed hyperparameters, confusion matrices, PR curves, and epoch-by-epoch `results.csv` logs.

| Model | Input Size | Epochs | Box P | Box R | Box mAP50 | Mask mAP50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fastener_seg_416` (YOLOv8n-CBAM-Seg + WIoU) | `416x416` | 250 | 0.966 | 0.963 | 0.979 | 0.974 |
| `fastener_boundary_416` (YOLOv8n-CBAM-Seg + WIoU) | `416x416` | 100 | 0.968 | 0.933 | 0.969 | 0.953 |
| `experiments/yolov8n_seg_baseline` | `640x640` | 250 | 0.972 | 0.973 | 0.983 | 0.981 |
| `experiments/yolov8n_seg_cbam` (CBAM + WIoU) | `640x640` | 250 | 0.966 | 0.983 | 0.983 | 0.975 |

## Notes on Optional Assets

- Proprietary camera vendor SDK installers/DLLs (`MVGigE.dll`) and large open-vocabulary checkpoints (`world_industrial_cbam_baked.pt`, >300 MB) are intentionally excluded from version control.
- Runtime logs (`检测日志/`), auto-captured unknown parts (`未识别零件抓取/`), and local SQLite databases (`factory_data.db`) are gitignored.
