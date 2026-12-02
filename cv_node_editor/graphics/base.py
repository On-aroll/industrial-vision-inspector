from PyQt5.QtWidgets import QGraphicsScene
from PyQt5.QtGui import QBrush, QColor
from PyQt5.QtCore import Qt

from nodes import InputNode, OutputNode, BlendNode, MacroAppNode, GenericCVNode

class NodeScene(QGraphicsScene):
    def __init__(self):
        super().__init__()
        self.setBackgroundBrush(QBrush(QColor(25, 25, 25)))

    def create_node(self, text, pos):
        node = None
        if "图像源" in text:
            node = InputNode(self)
        elif "缩放预览" in text:
            node = OutputNode(self)
        elif "融合" in text:
            node = BlendNode(self)
        elif "🚀" in text:
            node = MacroAppNode(text, self)
        elif "⚪" in text or "💧" in text or "🕸️" in text or "📐" in text or "✂️" in text or "📦" in text:
            node = GenericCVNode(text, self)

        if node:
            node.setPos(pos)
            self.addItem(node)