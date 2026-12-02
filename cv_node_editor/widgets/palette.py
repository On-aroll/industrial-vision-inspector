from PyQt5.QtWidgets import QTreeWidget, QTreeWidgetItem
from PyQt5.QtCore import Qt, QMimeData
from PyQt5.QtGui import QDrag


class PaletteTree(QTreeWidget):
    def __init__(self):
        super().__init__()
        self.setDragEnabled(True)
        self.setHeaderHidden(True)
        self.setStyleSheet("font-size: 13px;")

        tools = {
            "🔴 特殊输入输出": ["📸 图像源 (Input)", "🖼️ 缩放预览 (拖拽右下角)", "🤝 双路融合 (Blend)"],
            "⚪ 颜色与空间": ["⚪ 灰度化", "⚪ 反色", "⚪ 转 HSV"],
            "💧 滤波与平滑": ["💧 高斯模糊", "💧 中值滤波"],
            "📐 边缘与梯度": ["📐 Canny 边缘检测", "📐 Sobel X 梯度", "📐 Sobel Y 梯度"],
            "✂️ 分割与形态学": ["✂️ 固定阈值", "✂️ 大津法自动阈值", "✂️ 膨胀操作", "✂️ 腐蚀操作"],
            "📦 拓扑几何分析": ["🕸️ 沃罗诺伊镶嵌", "📦 凸包聚类"],
            "🚀 高级宏功能 (可扩展)": [
                "🚀 🔍 二维码/条码解析",
                "🚀 👤 人脸检测",
                "🚀 🎨 素描滤镜",
                "🚀 🖍️ 局部色彩保留(红)",
                "🚀 🔮 浮雕艺术特效",
                "🚀 🚘 运动模糊特效",
                "🚀 🧩 轮廓多边形逼近"
            ]
        }

        for cat, items in tools.items():
            cat_item = QTreeWidgetItem(self, [cat])
            cat_item.setFlags(cat_item.flags() & ~Qt.ItemIsDragEnabled)
            for item in items:
                QTreeWidgetItem(cat_item, [item])
        self.expandAll()

    def startDrag(self, supportedActions):
        item = self.currentItem()
        if item.childCount() > 0:
            return
        drag = QDrag(self)
        mime = QMimeData()
        mime.setText(item.text(0))
        drag.setMimeData(mime)
        drag.exec_(Qt.CopyAction)