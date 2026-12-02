# graphics/view.py
from PyQt5.QtWidgets import QGraphicsView
from PyQt5.QtGui import QPainter
from PyQt5.QtCore import Qt

# 从基类中导入负责连线和端口的核心组件
from nodes.base import Edge, Socket, BaseNode

class NodeView(QGraphicsView):
    def __init__(self, scene):
        super().__init__(scene)
        self.setRenderHint(QPainter.Antialiasing) # 开启抗锯齿，让连线更圆滑
        self.setAcceptDrops(True)                 # 允许接受左侧树拖拽过来的节点
        self.drawing_edge = None
        self.start_socket = None

    def mousePressEvent(self, event):
        item = self.itemAt(event.pos())
        # 如果点中了“输出端口 (out)”，就开始画一根新线
        if isinstance(item, Socket) and item.s_type == 'out':
            self.start_socket = item
            self.drawing_edge = Edge(item, None)
            self.scene().addItem(self.drawing_edge)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        # 让没连上的那头跟着鼠标走
        if self.drawing_edge:
            self.drawing_edge.temp_pos = self.mapToScene(event.pos())
            self.drawing_edge.update_path()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.drawing_edge:
            item = self.itemAt(event.pos())
            # 如果成功松手在另一个节点的“输入端口 (in)”上
            if isinstance(item, Socket) and item.s_type == 'in' and item.node != self.start_socket.node:
                # 暴力覆盖：如果这个输入口已经插了一根线，拔掉它！
                if item.edges:
                    old = item.edges[0]
                    if old in old.source.edges:
                        old.source.edges.remove(old)
                    self.scene().removeItem(old)
                    item.edges.clear()

                # 建立羁绊
                self.drawing_edge.target = item
                self.start_socket.edges.append(self.drawing_edge)
                item.edges.append(self.drawing_edge)
                self.drawing_edge.update_path()
                
                # 连好线的瞬间，触发上游节点把数据流淌过去
                self.start_socket.node.trigger_downstream()
            else:
                # 没连好，或者连到了自己身上，线断掉
                self.scene().removeItem(self.drawing_edge)
                
            self.drawing_edge = None
            self.start_socket = None
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        # 选中节点并按 Delete 或 Backspace 键删除
        if event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            for item in self.scene().selectedItems():
                if isinstance(item, BaseNode):
                    item.delete_node()
        super().keyPressEvent(event)

    def dragEnterEvent(self, event):
        if event.mimeData().hasText():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        event.acceptProposedAction()

    def dropEvent(self, event):
        # 当左侧拖拽的文字落到右侧画布时，调用 Scene 去真正创建一个节点
        self.scene().create_node(event.mimeData().text(), self.mapToScene(event.pos()))
        event.acceptProposedAction()