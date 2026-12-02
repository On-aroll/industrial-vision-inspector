# Models & Training Experiments

This directory contains lightweight trained weights, exported inference formats, and training evaluation artifacts for the 10-class fastener segmentation models.

## Directory Layout

- **`fastener_seg_416/`** — Primary 10-class segmentation/classification model (`416x416`, 250 epochs, AdamW, `box_loss=wiou`, `yolov8n-cbam-seg.yaml`):
  - `weights/best.pt`: PyTorch checkpoint
  - `weights/best.onnx`: ONNX export (compatible with ONNX Runtime & OpenCV DNN fallback)
  - `weights/best_openvino_model/`: OpenVINO IR (`best.xml`, `best.bin`, `metadata.yaml`)
  - `args.yaml`, `results.csv`, `results.png`, `confusion_matrix_normalized.png`, `BoxPR_curve.png`, `MaskPR_curve.png`
- **`fastener_boundary_416/`** — Companion 100-epoch `416x416` segmentation model used as the cascade region proposal stage (`weights/best.pt`).
- **`experiments/`** — 250-epoch `640x640` training comparison logs & curves:
  - `yolov8n_seg_baseline/`: Standard YOLOv8n-seg baseline
  - `yolov8n_seg_cbam/`: YOLOv8n-CBAM-seg with WIoU box loss

## Final-Epoch Validation Metrics (`results.csv`)

| Run | ImgSz | Epochs | Box P | Box R | Box mAP50 | Box mAP50-95 | Mask P | Mask R | Mask mAP50 | Mask mAP50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fastener_seg_416` | 416 | 250 | 0.966 | 0.963 | 0.979 | 0.658 | 0.962 | 0.958 | 0.974 | 0.572 |
| `fastener_boundary_416` | 416 | 100 | 0.968 | 0.933 | 0.969 | 0.601 | 0.962 | 0.927 | 0.953 | 0.518 |
| `yolov8n_seg_baseline` | 640 | 250 | 0.972 | 0.973 | 0.983 | 0.736 | 0.972 | 0.973 | 0.981 | 0.670 |
| `yolov8n_seg_cbam` | 640 | 250 | 0.966 | 0.983 | 0.983 | 0.701 | 0.962 | 0.969 | 0.975 | 0.620 |
