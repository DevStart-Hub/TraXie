"""Simple, recognizable line icons drawn programmatically with QPainter.

Drawing the icons in code keeps them crisp and theme-consistent without
bundling image files or relying on inconsistent emoji rendering.
All icons are drawn on a 24x24 grid with a uniform rounded stroke.
"""

from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import (QIcon, QPixmap, QPainter, QColor, QPen, QPolygonF,
                           QPainterPath)

GRID = 24
STROKE = 2.0
FG = QColor(220, 222, 226)
FG_DIM = QColor(160, 162, 166)

# Shared stylesheet for small checkable icon toggles so the checked state is
# clearly highlighted (blue accent) regardless of the base theme.
TOGGLE_STYLE = (
    "QPushButton { background: transparent; border: 1px solid #555; "
    "border-radius: 6px; padding: 4px; }"
    "QPushButton:hover { background: rgba(255,255,255,22); border-color: #9aa; }"
    "QPushButton:pressed { background: rgba(255,255,255,36); }"
    "QPushButton:checked { background: rgba(88,160,255,55); "
    "border-color: #6aa0ff; }"
    "QPushButton:disabled { border-color: #444; color: #777; }"
)


def _new(color=FG, width=STROKE):
    pm = QPixmap(GRID, GRID)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(color, width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    return pm, p


def _icon(pm):
    # `pm` is already finished by callers via p.end()
    return QIcon(pm)


def sliders_icon() -> QIcon:
    """Settings/options: three horizontal tracks with offset knobs."""
    pm, p = _new()
    ys = [6, 12, 18]
    knobs = [18, 8, 14]
    for y, kx in zip(ys, knobs):
        p.drawLine(QPointF(3, y), QPointF(21, y))
    p.setBrush(FG)
    p.setPen(Qt.PenStyle.NoPen)
    for y, kx in zip(ys, knobs):
        p.drawEllipse(QPointF(kx, y), 2.6, 2.6)
    p.end()
    return _icon(pm)


def eye_icon() -> QIcon:
    """Visible: an open eye with a pupil."""
    pm, p = _new()
    path = QPainterPath()
    path.moveTo(2, 12)
    path.quadTo(12, 4, 22, 12)
    path.quadTo(12, 20, 2, 12)
    p.drawPath(path)
    p.setBrush(FG)
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(QPointF(12, 12), 2.6, 2.6)
    p.end()
    return _icon(pm)


def eye_off_icon() -> QIcon:
    """Hidden: the same eye crossed out, no pupil."""
    pm, p = _new(color=FG_DIM)
    path = QPainterPath()
    path.moveTo(2, 12)
    path.quadTo(12, 4, 22, 12)
    path.quadTo(12, 20, 2, 12)
    p.drawPath(path)
    p.drawLine(QPointF(4, 20), QPointF(20, 4))
    p.end()
    return _icon(pm)


def pencil_icon() -> QIcon:
    """Edit/rename: a tilted pencil with tip at the bottom-left."""
    pm, p = _new()
    # body (parallelogram): eraser end at top-right, shaft to bottom-left
    body = QPolygonF([QPointF(17, 3), QPointF(21, 7),
                      QPointF(9, 19), QPointF(5, 15)])
    p.drawPolygon(body)
    # writing tip triangle at the bottom-left
    tip = QPolygonF([QPointF(5, 15), QPointF(9, 19), QPointF(3, 21)])
    p.setBrush(FG)
    p.setPen(Qt.PenStyle.NoPen)
    p.drawPolygon(tip)
    p.end()
    return _icon(pm)


def rectangle_icon() -> QIcon:
    """Bounding boxes: a rounded rectangle outline with corner ticks."""
    pm, p = _new()
    p.drawRoundedRect(QRectF(3.5, 3.5, 17, 17), 2.5, 2.5)
    p.end()
    return _icon(pm)


def point_icon() -> QIcon:
    """Point/pen-dot tool: a filled center dot inside a target ring."""
    pm, p = _new()
    p.drawEllipse(QPointF(12, 12), 8, 8)
    p.setBrush(FG)
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(QPointF(12, 12), 2.6, 2.6)
    p.end()
    return _icon(pm)


def brush_icon() -> QIcon:
    """Brush tool: a handle with a downward brush tip."""
    pm, p = _new()
    # handle
    p.drawLine(QPointF(12, 4), QPointF(12, 13))
    # ferrule
    p.drawLine(QPointF(9, 13), QPointF(15, 13))
    # bristles (filled triangle pointing down)
    p.setBrush(FG)
    p.setPen(Qt.PenStyle.NoPen)
    p.drawPolygon(QPolygonF([QPointF(12, 13), QPointF(8, 20), QPointF(16, 20)]))
    p.end()
    return _icon(pm)