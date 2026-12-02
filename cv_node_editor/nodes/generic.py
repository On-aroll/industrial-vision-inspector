import cv2
import numpy as np
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QSizePolicy
from PyQt5.QtCore import Qt

# 引入基类
from nodes.base import BaseNode

class GenericCVNode(BaseNode):
    def __init__(self, title, scene):
        super().__init__(title, scene, 1, 1)
        self.params = {}
        
        w = QWidget()
        l = QVBoxLayout(w)
        l.setContentsMargins(5, 5, 5, 5)
        l.setSpacing(2)
        
        # 根据节点名称动态生成对应的调参滑块
        if "模糊" in title or "滤波" in title:
            self.add_slider(l, "ksize", "核大小", 1, 31, 5, step=2)
        if "阈值" in title and "自适应" not in title:
            self.add_slider(l, "value", "阈值", 0, 255, 127)
        if "Canny" in title:
            self.add_slider(l, "t1", "低阈值", 0, 255, 50)
            self.add_slider(l, "t2", "高阈值", 0, 255, 150)
        if "膨胀" in title or "腐蚀" in title or "形态学" in title:
            self.add_slider(l, "ksize", "核大小", 1, 15, 3, step=2)
            self.add_slider(l, "iter", "迭代", 1, 5, 1)
        
        if not self.params:
            lbl = QLabel("无需配置参数")
            lbl.setStyleSheet("color: gray; font-size: 11px;")
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            l.addWidget(lbl)
            
        self.setup_ui(w)

    def add_slider(self, layout, key, name, min_v, max_v, default_v, step=1):
        self.params[key] = default_v
        h = QHBoxLayout()
        h.setContentsMargins(0, 0, 0, 0)

        lbl = QLabel(name)
        lbl.setStyleSheet("color: white; font-size: 11px;")
        lbl.setFixedWidth(30)                     

        val_lbl = QLabel(str(default_v))
        val_lbl.setStyleSheet("color: #4CAF50; font-weight: bold; font-size: 11px;")
        val_lbl.setFixedWidth(20)                  
        val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        sl = QSlider(Qt.Horizontal)
        sl.setRange(min_v, max_v)
        sl.setSingleStep(step)
        sl.setValue(default_v)
        sl.setMinimumWidth(60)                     
        sl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        def on_change(v):
            if step == 2 and v % 2 == 0: v += 1
            sl.setValue(v)
            val_lbl.setText(str(v))
            self.params[key] = v
            self.trigger_downstream()

        sl.valueChanged.connect(on_change)
        h.addWidget(lbl)
        h.addWidget(sl)
        h.addWidget(val_lbl)
        layout.addLayout(h)

    def process(self):
        img = self.inputs[0].data
        if img is None: return
        p = self.params
        name = self.title
        res = img.copy()

        def to_gray(i):
            return cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) if len(i.shape) == 3 else i

        # 核心 OpenCV 算法路由
        if "灰度化" in name:
            res = to_gray(img)
        elif "反色" in name:
            res = cv2.bitwise_not(img)
        elif "转 HSV" in name and len(img.shape) == 3:
            res = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        elif "高斯模糊" in name:
            res = cv2.GaussianBlur(img, (p['ksize'], p['ksize']), 0)
        elif "中值滤波" in name:
            res = cv2.medianBlur(img, p['ksize'])
        elif "Canny" in name:
            res = cv2.Canny(to_gray(img), p['t1'], p['t2'])
        elif "Sobel" in name:
            dx, dy = (1, 0) if "X" in name else (0, 1)
            res = cv2.convertScaleAbs(cv2.Sobel(to_gray(img), cv2.CV_16S, dx, dy))
        elif "固定阈值" in name:
            _, res = cv2.threshold(to_gray(img), p['value'], 255, cv2.THRESH_BINARY)
        elif "大津法" in name:
            _, res = cv2.threshold(to_gray(img), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif any(x in name for x in ["膨胀", "腐蚀", "形态学"]):
            k = np.ones((p['ksize'], p['ksize']), np.uint8)
            op = cv2.MORPH_DILATE if "膨胀" in name else cv2.MORPH_ERODE if "腐蚀" in name else cv2.MORPH_OPEN
            res = cv2.morphologyEx(img, op, k, iterations=p.get('iter', 1))
        elif "沃罗诺伊" in name:
            corners = cv2.goodFeaturesToTrack(to_gray(img), 200, 0.01, 10)
            if corners is not None:
                subdiv = cv2.Subdiv2D((0, 0, img.shape[1], img.shape[0]))
                for pt in corners: subdiv.insert((int(pt[0][0]), int(pt[0][1])))
                facets, centers = subdiv.getVoronoiFacetList([])
                for i in range(len(facets)):
                    cv2.polylines(res, [np.array(facets[i], np.int32)], True, (255, 150, 0), 1, cv2.LINE_AA)
        elif "凸包" in name:
            _, t = cv2.threshold(cv2.GaussianBlur(to_gray(img), (5,5), 0), 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
            cnts, _ = cv2.findContours(t, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            res = cv2.cvtColor(res, cv2.COLOR_GRAY2BGR) if len(res.shape)==2 else res
            for c in cnts:
                if cv2.contourArea(c) > 200:
                    cv2.drawContours(res, [cv2.convexHull(c)], 0, (0,0,255), 2)

        self.outputs[0].data = res
