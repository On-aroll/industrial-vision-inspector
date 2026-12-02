import os
import sys

_EDITOR_DIR = os.path.dirname(os.path.abspath(__file__))
if _EDITOR_DIR not in sys.path:
    sys.path.insert(0, _EDITOR_DIR)
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QHBoxLayout, QWidget, QSplitter, QComboBox
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QBrush, QColor

# 根据你的文件夹结构进行导入
from graphics.scene import NodeScene
from graphics.view import NodeView
from widgets.palette import PaletteTree

class VisualNodeEditor(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CV 节点式图流编辑器 (Visual CV Pipeline Editor)")
        self.resize(1350, 900)
        splitter = QSplitter(Qt.Horizontal)
        self.setCentralWidget(splitter)

        self.scene = NodeScene()
        self.view = NodeView(self.scene)

        left_panel = QWidget()
        v_layout = QVBoxLayout(left_panel)

        theme_layout = QHBoxLayout()
        theme_layout.addWidget(QLabel("背景主题:", styleSheet="font-weight: bold; font-size: 13px;"))
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["极客黑 (Dark)", "护眼黄 (Warm)", "清新绿 (Mint)", "纯洁白 (Light)"])
        self.theme_combo.currentTextChanged.connect(self.change_theme)
        theme_layout.addWidget(self.theme_combo)

        v_layout.addLayout(theme_layout)
        v_layout.addWidget(QLabel("将下方模块拖拽至右侧画布连线", styleSheet="color: #666; font-size: 11px; margin-top: 10px;"))

        self.palette = PaletteTree()
        v_layout.addWidget(self.palette)

        splitter.addWidget(left_panel)
        splitter.addWidget(self.view)
        splitter.setSizes([260, 1090])

    def change_theme(self, text):
        colors = {
            "极客黑 (Dark)": QColor(25, 25, 25), "护眼黄 (Warm)": QColor(250, 245, 230),
            "清新绿 (Mint)": QColor(235, 245, 235), "纯洁白 (Light)": QColor(255, 255, 255)
        }
        self.scene.setBackgroundBrush(QBrush(colors[text]))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = VisualNodeEditor()
    window.show()
    sys.exit(app.exec_())