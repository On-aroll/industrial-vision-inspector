import sys
from PyQt5.QtWidgets import (QGraphicsItem, QGraphicsPathItem, QGraphicsEllipseItem,
                             QGraphicsProxyWidget, QSizePolicy, QWidget)
from PyQt5.QtGui import QPainter, QColor, QPen, QBrush, QPainterPath, QFont
from PyQt5.QtCore import Qt, QRectF


class Edge(QGraphicsPathItem):
    def __init__(self, source, target=None):
        super().__init__()
        self.source = source
        self.target = target
        self.temp_pos = None
        self.setPen(QPen(QColor(120, 130, 140), 3))
        self.setZValue(-1)

    def update_path(self):
        if not self.source:
            return
        p1 = self.source.scenePos()
        p2 = self.target.scenePos() if self.target else self.temp_pos
        if p2 is None:
            return

        path = QPainterPath(p1)
        dy = abs(p2.y() - p1.y()) * 0.5
        path.cubicTo(p1.x(), p1.y() + dy, p2.x(), p2.y() - dy, p2.x(), p2.y())
        self.setPath(path)


class Socket(QGraphicsEllipseItem):
    def __init__(self, node, s_type, index, total):
        super().__init__(-6, -6, 12, 12, node)
        self.node = node
        self.s_type = s_type
        self.index = index
        self.total = total
        self.edges = []
        self.data = None
        self.setBrush(QBrush(QColor(50, 255, 50) if s_type == 'out' else QColor(255, 80, 80)))
        self.update_pos()

    def update_pos(self):
        x = self.node.width * (self.index + 1) / (self.total + 1)
        y = self.node.height if self.s_type == 'out' else 0
        self.setPos(x, y)


class BaseNode(QGraphicsItem):
    def __init__(self, title, scene, num_in, num_out):
        super().__init__()
        self.title = title
        self.scene = scene
        self.num_in = num_in
        self.num_out = num_out
        self.inputs = []
        self.outputs = []
        self.width = 180
        self.height = 100

        self.is_resizable = False
        self.resizing = False

        self.setFlag(QGraphicsItem.ItemIsMovable)
        self.setFlag(QGraphicsItem.ItemIsSelectable)
        self.setFlag(QGraphicsItem.ItemSendsGeometryChanges)
        self.setAcceptHoverEvents(True)

    def setup_ui(self, widget):
        widget.setMaximumWidth(self.width - 20)
        self.proxy = QGraphicsProxyWidget(self)
        self.proxy.setWidget(widget)
        self.proxy.setPos(10, 35)

        self.height = widget.sizeHint().height() + 50
        if self.is_resizable:
            widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        for i in range(self.num_in):
            self.inputs.append(Socket(self, 'in', i, self.num_in))
        for i in range(self.num_out):
            self.outputs.append(Socket(self, 'out', i, self.num_out))

    def update_sockets(self):
        for sock in self.inputs + self.outputs:
            sock.update_pos()
            for edge in sock.edges:
                edge.update_path()

    def boundingRect(self):
        return QRectF(0, 0, self.width, self.height)

    def paint(self, painter, option, widget):
        painter.setBrush(QBrush(QColor(45, 45, 45)))
        painter.setPen(QPen(QColor(255, 165, 0) if self.isSelected() else QColor(30, 30, 30), 2))
        painter.drawRoundedRect(self.boundingRect(), 6, 6)

        header = QRectF(0, 0, self.width, 28)
        head_color = QColor(142, 68, 173) if "🚀" in self.title else QColor(41, 128, 185)
        painter.setBrush(QBrush(head_color))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(header, 6, 6)
        painter.drawRect(0, 14, self.width, 14)

        painter.setPen(Qt.white)
        painter.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
        painter.drawText(header, Qt.AlignCenter, self.title)

        if self.is_resizable:
            painter.setBrush(QBrush(QColor(150, 150, 150)))
            path = QPainterPath()
            path.moveTo(self.width - 15, self.height)
            path.lineTo(self.width, self.height - 15)
            path.lineTo(self.width, self.height)
            painter.drawPath(path)

    def mousePressEvent(self, event):
        if self.is_resizable:
            if event.pos().x() > self.width - 15 and event.pos().y() > self.height - 15:
                self.resizing = True
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.resizing:
            self.prepareGeometryChange()
            self.width = max(200, event.pos().x())
            self.height = max(150, event.pos().y())
            self.proxy.resize(self.width - 20, self.height - 45)
            if self.proxy.widget():
                self.proxy.widget().setMaximumWidth(self.width - 20)
            self.update_sockets()
            if hasattr(self, 'process'):
                self.process()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.resizing:
            self.resizing = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            self.update_sockets()
        return super().itemChange(change, value)

    def delete_node(self):
        for sock in self.inputs + self.outputs:
            for edge in list(sock.edges):
                self.scene.removeItem(edge)
                if edge.source and edge in edge.source.edges:
                    edge.source.edges.remove(edge)
                if edge.target and edge in edge.target.edges:
                    edge.target.edges.remove(edge)
        self.scene.removeItem(self)

    def process(self):
        pass

    def trigger_downstream(self):
        try:
            self.process()
        except Exception as e:
            print(f"[{self.title}] 处理失败: {e}")

        for out_sock in self.outputs:
            for edge in out_sock.edges:
                if edge.target:
                    edge.target.data = out_sock.data
                    edge.target.node.trigger_downstream()