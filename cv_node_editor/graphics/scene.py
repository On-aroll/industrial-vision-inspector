# graphics/scene.py
from PyQt5.QtWidgets import QGraphicsScene
from PyQt5.QtGui import QBrush, QColor

# 1. 从 io_nodes 导入：输入节点、输出节点，以及【双路融合节点】
from nodes.io_nodes import InputNode, OutputNode, BlendNode

# 2. 从 generic 导入：所有的基础 CV 算子节点
from nodes.generic import GenericCVNode

# 3. 从 macro 导入：宏功能节点
from nodes.macro import MacroAppNode

class NodeScene(QGraphicsScene):
    def __init__(self):
        super().__init__()
        # 设置大家熟悉的极客黑背景
        self.setBackgroundBrush(QBrush(QColor(25, 25, 25)))

    def create_node(self, text, pos):
        """核心路由：根据拖拽过来的文字，决定创建哪个算法类的实例"""
        node = None
        
        # 1. 输入输出模块
        if "图像源" in text:
            node = InputNode(self)
        elif "缩放预览" in text:
            node = OutputNode(self)
        
        # 2. 双路融合特例
        elif "融合" in text:
            node = BlendNode(self)
            
        # 3. 宏功能模块 (通过标题里带不带小火箭🚀来区分)
        elif "🚀" in text:
            node = MacroAppNode(text, self)
            
        # 4. 基础 CV 算子 (剩下的这些图标统统归 GenericCVNode 管)
        elif any(k in text for k in ["⚪", "💧", "🕸️", "📐", "✂️", "📦"]):
            node = GenericCVNode(text, self)

        # 把生成的节点安放在鼠标松开的位置
        if node:
            node.setPos(pos)
            self.addItem(node)