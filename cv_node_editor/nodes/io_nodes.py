import os
import ctypes
import traceback
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QSizePolicy, QDialog, QFileDialog, QMessageBox
)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QTimer

from nodes.base import BaseNode

# ==========================================
# 1. 工业相机底层驱动 (可选硬件 I/O 模块)
# ==========================================
editor_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
repo_root = os.path.dirname(editor_dir)


class SharedData:
    def __init__(self):
        self.frame = None
        self.frame_id = 0


data_bus = SharedData()
current_bayer_idx = 0
bayer_formats = [
    ("BayerBG", cv2.COLOR_BayerBG2BGR),
    ("BayerRG", cv2.COLOR_BayerRG2BGR),
    ("BayerGB", cv2.COLOR_BayerGB2BGR),
    ("BayerGR", cv2.COLOR_BayerGR2BGR),
]


class MV_IMAGE_INFO(ctypes.Structure):
    _fields_ = [
        ("nTimeStamp", ctypes.c_uint64),
        ("nBlockId", ctypes.c_uint16),
        ("pImageBuffer", ctypes.POINTER(ctypes.c_uint8)),
        ("nImageSizeAcq", ctypes.c_uint32),
        ("nMissingPackets", ctypes.c_uint8),
        ("nPixelType", ctypes.c_uint64),
        ("nSizeX", ctypes.c_uint32),
        ("nSizeY", ctypes.c_uint32),
        ("nOffsetX", ctypes.c_uint32),
        ("nOffsetY", ctypes.c_uint32),
    ]


MVStreamCB = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.POINTER(MV_IMAGE_INFO), ctypes.c_void_p)


def stream_callback_func(pInfo, nUserVal):
    global current_bayer_idx
    try:
        info = pInfo.contents
        if not info.pImageBuffer:
            return 0
        w, h = info.nSizeX, info.nSizeY
        buf = ctypes.cast(info.pImageBuffer, ctypes.POINTER(ctypes.c_uint8 * (w * h)))
        raw_img = np.ndarray((h, w), dtype=np.uint8, buffer=buf.contents)
        data_bus.frame = cv2.cvtColor(raw_img, bayer_formats[current_bayer_idx][1])
        data_bus.frame_id += 1
    except Exception:
        pass
    return 0


global_stream_callback = MVStreamCB(stream_callback_func)

mv = None
for _candidate_dir in (editor_dir, repo_root):
    _dll_candidate = os.path.join(_candidate_dir, "MVGigE.dll")
    if os.path.exists(_dll_candidate):
        try:
            mv = ctypes.windll.LoadLibrary(_dll_candidate)
            mv.MVInitLib.restype = ctypes.c_int
            mv.MVUpdateCameraList.restype = ctypes.c_int
            mv.MVOpenCamByIndex.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
            mv.MVStartGrab.argtypes = [ctypes.c_void_p, MVStreamCB, ctypes.c_void_p]
            mv.MVStartGrab.restype = ctypes.c_int
            mv.MVStopGrab.argtypes = [ctypes.c_void_p]
            mv.MVStopGrab.restype = ctypes.c_int
            mv.MVCloseCam.argtypes = [ctypes.c_void_p]
            mv.MVTerminateLib.restype = ctypes.c_int
            break
        except Exception as exc:
            mv = None
            print(f"警告: 加载 MVGigE.dll 失败，工业相机功能将受限: {exc}")


# ==========================================
# 2. 图像源配置弹窗 (本地文件 / 本地摄像头 / 工业相机)
# ==========================================
class ImageSourceConfigDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("⚙️ 配置图像源输入")
        self.resize(800, 600)
        self.setModal(True)
        self.setFocusPolicy(Qt.StrongFocus)

        self.final_cv_image = None
        self.camera_running = False
        self.camera_mode = None  # 'mv' | 'webcam'
        self.hCam = None
        self.cap = None

        self.layout = QVBoxLayout(self)
        self.preview_label = QLabel("请选择下方输入方式...")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet(
            "background-color: #2b2b2b; color: #aaaaaa; font-size: 16px; border: 2px dashed #555;"
        )
        self.preview_label.setMinimumSize(640, 480)
        self.preview_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.preview_label.setScaledContents(False)
        self.layout.addWidget(self.preview_label, stretch=1)

        btn_layout = QHBoxLayout()
        self.btn_folder = QPushButton("📂 从本地文件夹加载")
        self.btn_webcam = QPushButton("💻 启动本地摄像头")
        self.btn_camera = QPushButton("📸 启动工业相机")

        for btn in (self.btn_folder, self.btn_webcam, self.btn_camera):
            btn.setFixedHeight(45)

        self.btn_webcam.setStyleSheet("background-color: #28a745; color: white; font-weight: bold;")
        self.btn_camera.setStyleSheet("background-color: #0078D7; color: white; font-weight: bold;")

        self.btn_folder.clicked.connect(self.load_from_folder)
        self.btn_webcam.clicked.connect(self.start_webcam)
        self.btn_camera.clicked.connect(self.start_camera)

        btn_layout.addWidget(self.btn_folder)
        btn_layout.addWidget(self.btn_webcam)
        btn_layout.addWidget(self.btn_camera)
        self.layout.addLayout(btn_layout)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

    def load_from_folder(self):
        self.stop_camera()
        filepath, _ = QFileDialog.getOpenFileName(self, "选择零件图像", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if filepath:
            img_bgr = cv2.imdecode(np.fromfile(filepath, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img_bgr is not None:
                self.save_and_accept(img_bgr)

    def start_webcam(self):
        if self.camera_running:
            self.stop_camera()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "连接失败", "未检测到本地摄像头硬件。")
            return
        self.camera_running = True
        self.camera_mode = "webcam"
        self.btn_webcam.setText("🔴 摄像头运行中 (按空格抓拍)")
        self.btn_webcam.setStyleSheet("background-color: #d32f2f; color: white; font-weight: bold;")
        self.setFocus()
        self.timer.start(30)

    def start_camera(self):
        if self.camera_running:
            self.stop_camera()
        if mv is None or mv.MVInitLib() != 0:
            QMessageBox.warning(self, "硬件错误", "未检测到 MVGigE.dll 或工业相机驱动初始化失败。")
            return

        mv.MVUpdateCameraList()
        self.hCam = ctypes.c_void_p()
        if mv.MVOpenCamByIndex(0, ctypes.byref(self.hCam)) != 0:
            QMessageBox.warning(self, "连接失败", "未检测到工业相机硬件。")
            mv.MVTerminateLib()
            return

        mv.MVStartGrab(self.hCam, global_stream_callback, 0)
        self.camera_running = True
        self.camera_mode = "mv"
        self.btn_camera.setText("🔴 相机运行中 (按空格抓拍)")
        self.btn_camera.setStyleSheet("background-color: #d32f2f; color: white; font-weight: bold;")
        self.setFocus()
        self.timer.start(30)

    def stop_camera(self):
        if self.camera_running:
            self.timer.stop()
            if self.camera_mode == "mv" and self.hCam:
                mv.MVStopGrab(self.hCam)
                mv.MVCloseCam(self.hCam)
            elif self.camera_mode == "webcam" and self.cap:
                self.cap.release()
                self.cap = None
            self.camera_running = False
            self.camera_mode = None
            self.btn_webcam.setText("💻 启动本地摄像头")
            self.btn_webcam.setStyleSheet("background-color: #28a745; color: white; font-weight: bold;")
            self.btn_camera.setText("📸 启动工业相机")
            self.btn_camera.setStyleSheet("background-color: #0078D7; color: white; font-weight: bold;")
            self.clearFocus()

    def update_frame(self):
        if not self.camera_running:
            return
        frame_to_render = None
        try:
            if self.camera_mode == "webcam" and self.cap is not None:
                ret, frame = self.cap.read()
                if ret:
                    data_bus.frame = frame
                    frame_to_render = frame.copy()
            elif self.camera_mode == "mv" and data_bus.frame is not None:
                frame_to_render = data_bus.frame.copy()

            if frame_to_render is None:
                return
            rgb_frame = cv2.cvtColor(frame_to_render, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            qimg = QImage(rgb_frame.data, w, h, ch * w, QImage.Format_RGB888)
            lbl_w, lbl_h = self.preview_label.width(), self.preview_label.height()
            if lbl_w > 0 and lbl_h > 0:
                pixmap = QPixmap.fromImage(qimg).scaled(lbl_w, lbl_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.preview_label.setPixmap(pixmap)
        except Exception:
            self.timer.stop()
            QMessageBox.critical(self, "渲染报错", f"画面更新失败，错误详情:\n{traceback.format_exc()}")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space and self.camera_running and data_bus.frame is not None:
            captured_frame = data_bus.frame.copy()
            QMessageBox.information(self, "抓拍成功", "已成功截取特征图像！")
            self.save_and_accept(captured_frame)
        elif event.key() == Qt.Key_Escape:
            self.stop_camera()
            self.reject()
        else:
            super().keyPressEvent(event)

    def save_and_accept(self, cv_bgr_image):
        self.stop_camera()
        self.final_cv_image = cv_bgr_image.copy()
        self.accept()

    def closeEvent(self, event):
        self.stop_camera()
        super().closeEvent(event)


# ==========================================
# 3. 画布节点 (业务节点模块)
# ==========================================
class InputNode(BaseNode):
    def __init__(self, scene):
        super().__init__("📸 图像源 (Input)", scene, 0, 1)
        w = QWidget()
        l = QVBoxLayout(w)
        l.setContentsMargins(5, 5, 5, 5)

        btn_layout = QHBoxLayout()
        btn = QPushButton("⚙️ 配置图像源")
        btn.setStyleSheet("padding: 5px; background-color: #0078D7; color: white; font-weight: bold; border-radius: 3px;")
        btn.clicked.connect(self.config_source)

        btn_layout.addStretch()
        btn_layout.addWidget(btn)
        btn_layout.addStretch()
        l.addLayout(btn_layout)
        self.setup_ui(w)

    def config_source(self):
        try:
            dialog = ImageSourceConfigDialog()
            if dialog.exec_() == QDialog.Accepted and dialog.final_cv_image is not None:
                self.outputs[0].data = dialog.final_cv_image
                self.trigger_downstream()
        except Exception:
            QMessageBox.critical(None, "程序崩溃拦截", f"无法打开配置窗口，错误详情:\n{traceback.format_exc()}")


class OutputNode(BaseNode):
    def __init__(self, scene):
        super().__init__("🖼️ 缩放预览 (拖拽右下角)", scene, 1, 0)
        self.is_resizable = True
        self.width = 320
        self.height = 240

        w = QWidget()
        l = QVBoxLayout(w)
        l.setContentsMargins(2, 2, 2, 2)
        self.lbl = QLabel("等待连线...")
        self.lbl.setStyleSheet("background: #000; color: #888; border: 1px dashed #555;")
        self.lbl.setAlignment(Qt.AlignCenter)
        self.lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        l.addWidget(self.lbl)
        self.setup_ui(w)

    def process(self):
        img = self.inputs[0].data
        if img is not None:
            if len(img.shape) == 2:
                qimg = QImage(img.data, img.shape[1], img.shape[0], img.shape[1], QImage.Format_Grayscale8).copy()
            else:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format_RGB888).copy()
            if self.lbl.width() > 0 and self.lbl.height() > 0:
                self.lbl.setPixmap(
                    QPixmap.fromImage(qimg).scaled(
                        self.lbl.width(), self.lbl.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                    )
                )


class BlendNode(BaseNode):
    def __init__(self, scene):
        super().__init__("🤝 双路融合 (Blend)", scene, 2, 1)
        w = QWidget()
        l = QVBoxLayout(w)
        lbl = QLabel("红点1+红点2\n= 半透明混合")
        lbl.setStyleSheet("color: gray; font-size:11px;")
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        l.addWidget(lbl)
        self.setup_ui(w)

    def process(self):
        i1, i2 = self.inputs[0].data, self.inputs[1].data
        if i1 is not None and i2 is not None:
            i2 = cv2.resize(i2, (i1.shape[1], i1.shape[0]))
            if len(i1.shape) != len(i2.shape):
                if len(i1.shape) == 3:
                    i2 = cv2.cvtColor(i2, cv2.COLOR_GRAY2BGR)
                else:
                    i2 = cv2.cvtColor(i2, cv2.COLOR_BGR2GRAY)
            self.outputs[0].data = cv2.addWeighted(i1, 0.5, i2, 0.5, 0)
        elif i1 is not None:
            self.outputs[0].data = i1
        elif i2 is not None:
            self.outputs[0].data = i2
