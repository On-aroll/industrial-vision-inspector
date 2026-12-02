import cv2
import numpy as np
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QSizePolicy
from PyQt5.QtCore import Qt

# 引入基类
from nodes.base import BaseNode

class MacroAppNode(BaseNode):
    def __init__(self, title, scene):
        super().__init__(title, scene, 1, 1)
        w = QWidget()
        l = QVBoxLayout(w)
        lbl = QLabel("已封装的高阶处理管线\n(无需调参)")
        lbl.setStyleSheet("color: gray; font-size: 11px;")
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        l.addWidget(lbl)
        self.setup_ui(w)

    def process(self):
        img = self.inputs[0].data
        if img is None: return
        res = img.copy()

        if "人脸检测" in self.title:
            gray = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY) if len(res.shape)==3 else res
            cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            for (x, y, w, h) in cascade.detectMultiScale(gray, 1.1, 5):
                cv2.rectangle(res, (x, y), (x+w, y+h), (0, 255, 0), 3)
                
        elif "素描滤镜" in self.title:
            gray = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY) if len(res.shape)==3 else res
            res = cv2.divide(gray, 255 - cv2.GaussianBlur(cv2.bitwise_not(gray), (21, 21), 0), scale=256)
            
        elif "局部色彩保留" in self.title and len(res.shape)==3:
            hsv = cv2.cvtColor(res, cv2.COLOR_BGR2HSV)
            # 提取红色的 Mask
            mask = cv2.add(cv2.inRange(hsv, np.array([0,43,46]), np.array([10,255,255])),
                           cv2.inRange(hsv, np.array([156,43,46]), np.array([180,255,255])))
            gray = cv2.cvtColor(cv2.cvtColor(res, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            res = np.where(mask[:,:,np.newaxis] == 255, res, gray)
            
        elif "二维码" in self.title:
            detector = cv2.QRCodeDetector()
            data, bbox, _ = detector.detectAndDecode(res)
            if bbox is not None:
                for i in range(len(bbox[0])):
                    cv2.line(res, tuple(bbox[0][i].astype(int)), tuple(bbox[0][(i+1)%4].astype(int)), (0,255,0), 3)
                if data:
                    cv2.putText(res, data, tuple(bbox[0][0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
                    
        elif "浮雕艺术" in self.title:
            kernel = np.array([[0, -1, -1], [1, 0, -1], [1, 1, 0]])
            res = cv2.filter2D(res, -1, kernel)
            res = cv2.add(res, 128)
            
        elif "运动模糊" in self.title:
            size = 25
            kernel = np.zeros((size, size))
            kernel[int((size-1)/2), :] = np.ones(size)
            kernel = kernel / size
            res = cv2.filter2D(res, -1, kernel)
            
        elif "多边形逼近" in self.title:
            gray = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY) if len(res.shape)==3 else res
            _, thresh = cv2.threshold(cv2.GaussianBlur(gray, (5,5), 0), 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
            cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            res = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if len(res.shape)==2 else res
            for c in cnts:
                if cv2.contourArea(c) > 300:
                    epsilon = 0.02 * cv2.arcLength(c, True)
                    approx = cv2.approxPolyDP(c, epsilon, True)
                    cv2.drawContours(res, [approx], 0, (0, 255, 255), 2)
                    for pt in approx:
                        cv2.circle(res, tuple(pt[0]), 5, (0, 0, 255), -1)

        self.outputs[0].data = res