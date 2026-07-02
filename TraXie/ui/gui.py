import functools
import hashlib
from pathlib import Path

import numpy as np
import cv2
from omegaconf import DictConfig

from PySide6.QtWidgets import (QMainWindow, QWidget, QHBoxLayout, QLabel, QPushButton,
                               QTextEdit, QVBoxLayout, QSizePolicy,
                               QButtonGroup, QSlider, QRadioButton, QApplication, QFileDialog,
                               QGraphicsView, QGraphicsScene, QFrame, QToolButton, QMenu,
                               QTabWidget, QDialog, QMessageBox, QSplitter, QScrollArea,
                               QLineEdit, QSpinBox)

from PySide6.QtGui import (QKeySequence, QShortcut, QTextCursor, QImage, QPixmap, QIcon,
                           QPainter, QPen, QBrush, QColor, QAction, QActionGroup, QPolygonF)
from PySide6.QtCore import Qt, QTimer, QPointF, QRectF, QSize, Signal, QSettings

from cutie.utils.palette import davis_palette_np
from TraXie.ui.gui_utils import *
from TraXie.ui.object_manager import ObjectManagerWidget
from TraXie.ui.icons import (sliders_icon, rectangle_icon, TOGGLE_STYLE)


class TimelineSlider(QSlider):
    """A timeline scrubber (native QSlider) extended with two range handles.

    The frame cursor is the QSlider's own value (the prominent thumb) -- this is
    the propagation seed/starting point and it follows the current frame. The
    coloured band shows what will be propagated, depending on the selected mode:
      forward  -> [value, hi]
      backward -> [lo, value]
      both     -> [lo, hi]
    Drag the small grips at lo/hi to set the range; drag the thumb (or click the
    groove) to move the current frame. Emits propRangeChanged(lo, hi) for range
    edits and valueChanged(value) (inherited) for frame edits.
    """

    propRangeChanged = Signal(int, int)

    _MODE_COLORS = {
        'both': QColor(88, 160, 255, 210),
        'forward': QColor(96, 200, 120, 210),
        'backward': QColor(235, 150, 80, 210),
    }

    # geometry of the upper groove/handle area, and the coverage band below it
    GROOVE_TOP_H = 26
    LANE_H = 3
    LANE_GAP = 1
    BAND_PAD = 4
    MAX_LANES = 24

    def __init__(self, parent=None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._lo = 0
        self._hi = 0
        self._mode = 'both'
        self._dragging = None       # 'frame' | 'lo' | 'hi' | None
        self._coverage: dict[int, set[int]] = {}
        self._objects: dict = {}
        self.setMinimumHeight(self.GROOVE_TOP_H)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_coverage(self, coverage, objects):
        self._coverage = coverage or {}
        self._objects = objects or {}
        n_lanes = min(len(self._objects), self.MAX_LANES)
        if n_lanes:
            h = int(self.GROOVE_TOP_H + self.BAND_PAD
                    + n_lanes * (self.LANE_H + self.LANE_GAP) + self.BAND_PAD)
        else:
            h = self.GROOVE_TOP_H
        self.setMinimumHeight(h)
        self.update()

    # --- range API ---
    def setRangeBounds(self, lo: int, hi: int) -> None:
        self._lo = max(self.minimum(), min(lo, self.maximum()))
        self._hi = max(self.minimum(), min(hi, self.maximum()))
        self._clamp_range_to_value(emit=False)
        self.update()

    def rangeValues(self):
        return self._lo, self._hi

    def reset_range(self) -> None:
        self._lo = self.minimum()
        self._hi = self.maximum()
        if not self.signalsBlocked():
            self.propRangeChanged.emit(self._lo, self._hi)
        self.update()

    def setMode(self, mode: str) -> None:
        self._mode = mode
        self._clamp_range_to_value()
        self.update()

    def setValue(self, value: int) -> None:
        super().setValue(value)
        self._clamp_range_to_value()

    def _clamp_range_to_value(self, emit: bool = True) -> None:
        old = (self._lo, self._hi)
        v = max(self.minimum(), min(self.value(), self.maximum()))
        self._lo = max(self.minimum(), min(self._lo, v))
        self._hi = min(self.maximum(), max(self._hi, v))
        if old != (self._lo, self._hi):
            if emit and not self.signalsBlocked():
                self.propRangeChanged.emit(self._lo, self._hi)
            self.update()

    # --- geometry helpers ---
    def _groove_rect(self) -> QRectF:
        m = 12
        cy = self.GROOVE_TOP_H / 2
        return QRectF(m, cy - 3, self.width() - 2 * m, 6)

    def _span(self) -> int:
        return max(1, self.maximum() - self.minimum())

    def _frame_to_x(self, f: int) -> float:
        gr = self._groove_rect()
        return gr.left() + (f - self.minimum()) / self._span() * gr.width()

    def _x_to_frame(self, x: float) -> int:
        gr = self._groove_rect()
        if gr.width() <= 0:
            return self.minimum()
        f = self.minimum() + round((x - gr.left()) / gr.width() * self._span())
        return max(self.minimum(), min(self.maximum(), int(f)))

    def _active_region(self):
        v = self.value()
        if self._mode == 'forward':
            return (min(v, self._hi), max(v, self._hi))
        if self._mode == 'backward':
            return (min(self._lo, v), max(self._lo, v))
        return (self._lo, self._hi)

    # --- painting ---
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        gr = self._groove_rect()
        band_color = self._MODE_COLORS.get(self._mode, self._MODE_COLORS['both'])
        # dim groove
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(70, 70, 70))
        painter.drawRoundedRect(gr, 3, 3)
        # active coloured region (depends on selected mode)
        a_lo, a_hi = self._active_region()
        x1 = self._frame_to_x(a_lo)
        x2 = self._frame_to_x(a_hi)
        if x2 > x1:
            painter.setBrush(band_color)
            painter.drawRoundedRect(QRectF(x1, gr.top(), x2 - x1, gr.height()), 3, 3)
        # range handles (lo/hi): only draw the ones the current mode uses.
        # forward -> hi only, backward -> lo only, both -> lo + hi.
        if self._mode != 'forward':
            self._draw_range_handle(painter, self._frame_to_x(self._lo), 'lo', band_color)
        if self._mode != 'backward':
            self._draw_range_handle(painter, self._frame_to_x(self._hi), 'hi', band_color)
        # frame cursor / seed thumb: a distinct white circle
        self._draw_thumb(painter, self._frame_to_x(self.value()))

        # coverage band: one thin coloured lane per object; a tick wherever that
        # object is present. Shares the frame->x mapping so dots line up with the
        # cursor/handles above.
        if self._objects:
            lane_ids = sorted(self._objects)[:self.MAX_LANES]
            band_top = self.GROOVE_TOP_H + self.BAND_PAD
            painter.setPen(Qt.PenStyle.NoPen)
            for li, oid in enumerate(lane_ids):
                obj = self._objects[oid]
                r, g, b = getattr(obj, 'color', (180, 180, 180))
                painter.setBrush(QColor(int(r), int(g), int(b)))
                y = band_top + li * (self.LANE_H + self.LANE_GAP)
                for ti, ids in self._coverage.items():
                    if oid in ids:
                        painter.drawRect(QRectF(self._frame_to_x(ti) - 1, y, 2, self.LANE_H))

    def _draw_range_handle(self, painter: QPainter, x: float, which: str, color: QColor) -> None:
        gr = self._groove_rect()
        h = self.GROOVE_TOP_H
        cap = 6
        # clamp the bar centre to the groove and keep the cap inside it, so a
        # handle never renders past the frame range.
        x = max(gr.left(), min(gr.right(), x))
        # vertical bar (the range boundary)
        painter.setPen(QPen(QColor(0, 0, 0), 1))
        painter.setBrush(QColor(240, 240, 240))
        painter.drawRoundedRect(QRectF(x - 2.5, 2, 5, h - 4), 2, 2)
        # outward coloured arrow cap: lo -> left (◄), hi -> right (►), clamped to groove
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        cy = h / 2
        if which == 'lo':
            inner = x - 2.5
            outer = max(gr.left(), inner - cap)
            tri = QPolygonF([QPointF(inner, cy - cap), QPointF(inner, cy + cap),
                             QPointF(outer, cy)])
        else:
            inner = x + 2.5
            outer = min(gr.right(), inner + cap)
            tri = QPolygonF([QPointF(inner, cy - cap), QPointF(inner, cy + cap),
                             QPointF(outer, cy)])
        painter.drawPolygon(tri)

    def _draw_thumb(self, painter: QPainter, x: float) -> None:
        # Frame cursor: white circle with a dark centre dot so it reads as a
        # cursor/target, distinct from the coloured range bars.
        h = self.GROOVE_TOP_H
        cy = h / 2
        painter.setPen(QPen(QColor(0, 0, 0), 1.5))
        painter.setBrush(QColor(255, 255, 255))
        painter.drawEllipse(QPointF(x, cy), 7, 7)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(40, 40, 40))
        painter.drawEllipse(QPointF(x, cy), 2.2, 2.2)

    # --- mouse ---
    def _handle_at(self, x: float):
        xv = self._frame_to_x(self.value())
        if abs(x - xv) <= 7:        # frame thumb (circle)
            return 'frame'
        # only the handles used by the current mode are grabbable
        if self._mode != 'forward':
            xlo = self._frame_to_x(self._lo)
            if abs(x - xlo) <= 10:  # generous grab for the thin range bars
                return 'lo'
        if self._mode != 'backward':
            xhi = self._frame_to_x(self._hi)
            if abs(x - xhi) <= 10:
                return 'hi'
        return 'frame'

    def _apply_drag(self, x: float) -> None:
        f = self._x_to_frame(x)
        if self._dragging == 'frame':
            self.setValue(f)
        elif self._dragging == 'lo':
            self._lo = min(f, self.value())
            if not self.signalsBlocked():
                self.propRangeChanged.emit(self._lo, self._hi)
            self.update()
        elif self._dragging == 'hi':
            self._hi = max(f, self.value())
            if not self.signalsBlocked():
                self.propRangeChanged.emit(self._lo, self._hi)
            self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        self._dragging = self._handle_at(event.position().x())
        self._apply_drag(event.position().x())

    def mouseMoveEvent(self, event):
        if self._dragging is None:
            super().mouseMoveEvent(event)
            return
        self._apply_drag(event.position().x())

    def mouseReleaseEvent(self, event):
        if self._dragging is not None:
            self._dragging = None
            return
        super().mouseReleaseEvent(event)


class CanvasView(QGraphicsView):
    """A zoomable/pannable canvas backed by a QGraphicsScene.

    The image lives in the scene at native resolution; the view scales only
    what is visible, so high zoom levels stay cheap. Wheel zooms toward the
    cursor (AnchorUnderMouse); middle-drag pans.
    """

    def __init__(self, gui) -> None:
        super().__init__()
        self.gui = gui
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setBackgroundBrush(QColor(20, 20, 20))
        self.setMinimumSize(100, 100)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = None

    def set_pixmap(self, pixmap: QPixmap) -> None:
        if self._pixmap_item is None:
            self._pixmap_item = self._scene.addPixmap(pixmap)
        else:
            self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(QRectF(pixmap.rect()))

    def fit_in_view(self) -> None:
        rect = self._scene.sceneRect()
        if rect.isNull():
            return
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.2 if delta > 0 else 1.0 / 1.2
        current = self.transform().m11()
        new_scale = current * factor
        if new_scale < 0.05 or new_scale > 32:
            return
        self.gui._fit_view = False
        self.scale(factor, factor)

    def mousePressEvent(self, event):
        self.gui.on_mouse_press(event)

    def mouseMoveEvent(self, event):
        self.gui.on_mouse_motion(event)

    def mouseReleaseEvent(self, event):
        self.gui.on_mouse_release(event)

    def leaveEvent(self, event):
        self.gui.clear_mouse_position()
        super().leaveEvent(event)


class GUI(QMainWindow):
    # emitted from the background model-loading thread once weights are loaded
    models_ready = Signal()
    models_failed = Signal(str)
    download_progress = Signal(int, int, str)
# emitted by background coverage indexing so timeline updates happen on the UI thread
    coverage_ready = Signal(object, object, str)

    def __init__(self, controller, cfg: DictConfig) -> None:
        super().__init__()

        # callbacks to be set by the controller
        self.on_mouse_motion_xy = None
        self.click_fn = None

        # canvas interaction state
        self._fit_view = True
        self._panning = False
        self._pan_last = None

        self.controller = controller
        self.cfg = cfg
        self.h = controller.h
        self.w = controller.w
        self.T = controller.T
        self.coverage_ready.connect(self._apply_coverage_update)

        # set up the window
        self.setWindowTitle('TraXie')
        self.setGeometry(100, 100, self.w + 200, self.h + 200)
        self.setWindowIcon(QIcon(str(Path(__file__).resolve().parents[1] / 'docs' / 'icon.png')))

        # set up some buttons
        self.load_video_button = QPushButton('Load video')
        self.load_video_button.clicked.connect(controller.on_load_video)
        self.options_toggle_button = QPushButton()
        self.options_toggle_button.setIcon(QIcon(sliders_icon()))
        self.options_toggle_button.setIconSize(QSize(20, 20))
        self.options_toggle_button.setFixedSize(30, 30)
        self.options_toggle_button.setCheckable(True)
        self.options_toggle_button.setStyleSheet(TOGGLE_STYLE)
        self.options_toggle_button.setToolTip('Show options')
        self.options_toggle_button.clicked.connect(self.toggle_options_panel)
        self.play_button = QPushButton('Play')
        self.play_button.clicked.connect(self.on_play_video)
        self.commit_button = QPushButton('Commit')
        self.commit_button.setToolTip('Commit current frame to permanent memory (C)')
        self.commit_button.clicked.connect(controller.on_commit)
        self.propagate_button = QToolButton()
        self.propagate_button.setText('\u2190 Propagate \u2192')
        self.propagate_button.setMinimumWidth(150)
        self.propagate_button.setMinimumHeight(34)
        self.propagate_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.propagate_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.propagate_button.setToolTip('Propagate masks (default: both directions). '
                                         'Click the side arrow to choose direction. '
                                         'Shortcuts: Enter = selected mode, F = forward, B = backward.')
        self.propagate_button.setStyleSheet(
            'QToolButton { background: transparent; font-weight: 700; '
            'border: 1px solid #555; border-radius: 5px; padding: 6px 12px; }'
            'QToolButton:hover { background: rgba(255,255,255,22); border-color: #9aa; }'
            'QToolButton:pressed { background: rgba(255,255,255,36); }'
            'QToolButton:disabled { border-color: #444; color: #888; }'
            'QToolButton::menu-indicator { image: none; }')
        self.propagate_menu = QMenu(self)
        self.propagate_action_group = QActionGroup(self)
        self.propagate_action_group.setExclusive(True)
        self._propagate_mode_actions = {}
        for mode, label in (('both', '\u2190 \u2192  Both directions'),
                            ('forward', '\u2192  Forward only'),
                            ('backward', '\u2190  Backward only')):
            act = QAction(label, self, checkable=True)
            act.setChecked(mode == 'both')
            act.triggered.connect(lambda checked=False, m=mode: controller.on_set_propagate_mode(m))
            self.propagate_action_group.addAction(act)
            self.propagate_menu.addAction(act)
            self._propagate_mode_actions[mode] = act
        self.propagate_button.setMenu(self.propagate_menu)
        self.propagate_button.clicked.connect(controller.on_propagate_button)

        self.export_tracking_button = QPushButton('Export H5')
        self.export_tracking_button.setToolTip(
            'Save masks, object centers, boxes, and metadata to tracking_data.h5')
        self.export_tracking_button.clicked.connect(controller.on_export_tracking_data)
        self.export_tracking_button.setMinimumWidth(120)



        # universal progressbar
        self.progressbar = QProgressBar()
        self.progressbar.setMinimum(0)
        self.progressbar.setMaximum(100)
        self.progressbar.setValue(0)
        self.progressbar.setMinimumWidth(200)

        self.reset_frame_button = QPushButton('Reset frame')
        self.reset_frame_button.clicked.connect(controller.on_reset_mask)
        self.reset_object_button = QPushButton('Reset object')
        self.reset_object_button.clicked.connect(controller.on_reset_object)
        self.undo_button = QPushButton('Undo')
        self.undo_button.setToolTip('Remove last click/stroke (Ctrl+Z)')
        self.undo_button.setEnabled(False)
        self.undo_button.clicked.connect(controller.on_undo)

        # Current frame display (plain label, no scrollbars)
        self.lcd = QLabel()
        self.lcd.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lcd.setMinimumWidth(92)
        self.lcd.setMaximumHeight(24)
        self.lcd.setStyleSheet('QLabel { background: #222; color: #ddd; border: 1px solid #555; padding: 2px 6px; }')
        self.lcd.setText('{: 5d} / {: 5d}'.format(0, 0))

        self.object_color = QLabel()
        self.object_color.setFixedSize(18, 18)
        self.object_color.setToolTip('Selected object color')

        self.frame_name = QLabel()
        self.frame_name.setMinimumSize(100, 30)
        self.frame_name.setAlignment(Qt.AlignmentFlag.AlignLeft)

        self.mouse_position_label = QLabel('xy: —')
        self.mouse_position_label.setMinimumWidth(72)
        self.mouse_position_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.mouse_position_label.setStyleSheet('color: #999; font-size: 11px;')
        self.mouse_position_label.setToolTip('Mouse position over the video frame')

        # timeline slider (frame scrubber + propagation range handles)
        self.tl_slider = TimelineSlider()
        self.tl_slider.valueChanged.connect(controller.on_slider_update)
        self.tl_slider.propRangeChanged.connect(controller.on_range_changed)
        self.tl_slider.setMinimum(0)
        self.tl_slider.setMaximum(controller.T - 1)
        self.tl_slider.setValue(0)
        self.tl_slider.setToolTip('Drag the thumb to move the frame (propagation seed); '
                                  'drag the side grips to set the propagation range.')

        # Main canvas -> zoomable/pannable QGraphicsView
        self.main_canvas = CanvasView(self)
        self.main_canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        # clearing memory
        self.clear_all_mem_button = QPushButton('Reset all memory')
        self.clear_all_mem_button.clicked.connect(controller.on_clear_memory)
        self.clear_non_perm_mem_button = QPushButton('Reset non-permanent memory')
        self.clear_non_perm_mem_button.clicked.connect(controller.on_clear_non_permanent_memory)

        # displaying memory usage
        self.perm_mem_gauge, self.perm_mem_gauge_layout = create_gauge('Permanent memory size')
        self.work_mem_gauge, self.work_mem_gauge_layout = create_gauge('Working memory size')
        self.long_mem_gauge, self.long_mem_gauge_layout = create_gauge('Long-term memory size')
        self.gpu_mem_gauge, self.gpu_mem_gauge_layout = create_gauge(
            'GPU mem. (all proc, w/ caching)')
        self.torch_mem_gauge, self.torch_mem_gauge_layout = create_gauge(
            'GPU mem. (torch, w/o caching)')

        # Parameters setting
        self.work_mem_min, self.work_mem_min_layout = create_parameter_box(
            1, 100, 'Min. working memory frames', callback=controller.on_work_min_change)
        self.work_mem_max, self.work_mem_max_layout = create_parameter_box(
            2, 100, 'Max. working memory frames', callback=controller.on_work_max_change)
        self.long_mem_max, self.long_mem_max_layout = create_parameter_box(
            1000,
            100000,
            'Max. long-term memory size',
            step=1000,
            callback=controller.update_config)
        self.mem_every_box, self.mem_every_box_layout = create_parameter_box(
            1, 100, 'Memory frame every (r)', callback=controller.update_config)
        self.propagation_ui_every_box, self.propagation_ui_every_box_layout = create_parameter_box(
            1, 100, 'Preview update every', callback=controller.on_propagation_ui_every_change)
        self.propagation_ui_every_box.setValue(controller.propagation_ui_every)

        # video controls directly under the canvas
        player_bar = QHBoxLayout()
        player_bar.setAlignment(Qt.AlignmentFlag.AlignLeft)
        player_bar.addWidget(self.load_video_button)
        player_bar.addWidget(self.play_button)
        player_bar.addStretch(1)
        player_bar.addWidget(self.propagate_button)
        player_bar.addWidget(self.export_tracking_button)

        apply_fixed_size_policy = lambda x: x.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.
                                                            Policy.Fixed)
        apply_to_all_children_widget(player_bar, apply_fixed_size_policy)

        # Drawing area: assembled into a horizontal splitter below so each
        # region (sidebar / video / options) is user-resizable.
        self.object_manager = ObjectManagerWidget()
        self.object_manager.add_requested.connect(controller.on_add_object)
        self.object_manager.remove_requested.connect(controller.on_remove_object)
        self.object_manager.selected.connect(controller.on_select_object)
        self.object_manager.renamed.connect(controller.on_rename_object)
        self.object_manager.visibility_changed.connect(controller.on_toggle_visibility)
        self.object_manager.box_visibility_changed.connect(controller.on_toggle_box)

        self.boxes_button = QPushButton()
        self.boxes_button.setIcon(QIcon(rectangle_icon()))
        self.boxes_button.setIconSize(QSize(16, 16))
        self.boxes_button.setStyleSheet(TOGGLE_STYLE)
        self.boxes_button.setCheckable(True)
        self.boxes_button.setChecked(True)
        self.boxes_button.setToolTip("Show object boxes")
        self.boxes_button.toggled.connect(controller.show_current_frame)

        left_sidebar = QVBoxLayout()
        left_sidebar.setContentsMargins(8, 8, 8, 8)
        left_sidebar.setSpacing(8)

        active_row = QHBoxLayout()
        active_row.addWidget(QLabel('Active'))
        active_row.addWidget(self.object_color)
        active_row.addWidget(self.mouse_position_label)
        active_row.addStretch(1)
        active_row.addWidget(self.boxes_button)
        left_sidebar.addLayout(active_row)

        left_sidebar.addWidget(self._hseparator())
        left_sidebar.addWidget(self.object_manager, 1)

        # action buttons below the object list (a trailing stretch keeps them
        # off the very bottom of the window)
        left_sidebar.addWidget(self._hseparator())
        edit_row = QHBoxLayout()
        edit_row.addWidget(self.undo_button)
        edit_row.addWidget(self.commit_button)
        left_sidebar.addLayout(edit_row)

        reset_row = QHBoxLayout()
        reset_row.addWidget(self.reset_frame_button)
        reset_row.addWidget(self.reset_object_button)
        left_sidebar.addLayout(reset_row)

        left_sidebar.addStretch(1)
        left_sidebar.addWidget(self._build_metadata_panel())

        video_column = QVBoxLayout()
        video_column.setContentsMargins(0, 0, 0, 0)
        video_column.setSpacing(6)
        video_column.addWidget(self.main_canvas, 1)
        video_column.addWidget(self.tl_slider)
        video_column.addLayout(player_bar)

        # right area: a collapsible panel with memory controls
        self.options_container = QWidget()
        self.options_panel = QWidget()

        # --- Memory tab ---
        memory_tab = QWidget()
        memory_layout = QVBoxLayout(memory_tab)
        memory_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        memory_layout.addLayout(self.perm_mem_gauge_layout)
        memory_layout.addLayout(self.work_mem_gauge_layout)
        memory_layout.addLayout(self.long_mem_gauge_layout)
        memory_layout.addLayout(self.gpu_mem_gauge_layout)
        memory_layout.addLayout(self.torch_mem_gauge_layout)
        memory_layout.addWidget(self.clear_all_mem_button)
        memory_layout.addWidget(self.clear_non_perm_mem_button)
        memory_layout.addLayout(self.work_mem_min_layout)
        memory_layout.addLayout(self.work_mem_max_layout)
        memory_layout.addLayout(self.long_mem_max_layout)
        memory_layout.addLayout(self.mem_every_box_layout)
        memory_layout.addLayout(self.propagation_ui_every_box_layout)
        memory_layout.addStretch(1)

        memory_layout.addWidget(self._hseparator())
        memory_help = QLabel(
            '<b>Permanent memory</b>: committed frames the tracker always trusts. '
            'Built with C (commit). More = more stable but bad frames persist.<br><br>'
            '<b>Working memory</b>: recent frames from propagation. Helps local consistency. '
            'Increase for fast motion; decrease if GPU memory is tight.<br><br>'
            '<b>Long-term memory</b>: compressed memory for long videos. Helps with objects '
            'that disappear/reappear. Raise for long clips.<br><br>'
            '<b>Min/Max working memory frames</b>: how many recent frames to keep. '
            'Higher = more context but slower and more VRAM.<br><br>'
            '<b>Max long-term memory size</b>: cap on compressed long-range tokens. '
            'Higher = better recall on long videos.<br><br>'
            '<b>Memory frame every (r)</b>: how often propagated frames enter memory. '
            'Lower = more detailed but slower; higher = faster but less precise.<br><br>'
            '<b>Preview update every</b>: how often the canvas refreshes during propagation. '
            'Lower = smoother preview but slightly slower.<br><br>'
            '<b>Reset all memory</b>: clears everything including committed frames. '
            'Use after committing bad masks or when restarting from scratch.<br><br>'
            '<b>Reset non-permanent memory</b>: clears working + long-term but keeps committed '
            'frames. Use when propagation drifts but committed frames are good.'
        )
        memory_help.setStyleSheet('color: #999; font-size: 11px;')
        memory_help.setWordWrap(True)
        memory_help.setTextFormat(Qt.TextFormat.RichText)
        memory_layout.addWidget(memory_help)

        # --- Export tab ---
        export_tab = QWidget()
        export_layout = QVBoxLayout(export_tab)
        export_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        batch_row = QHBoxLayout()
        batch_label = QLabel('Export batch size')
        batch_label.setToolTip('Number of frames loaded per batch during H5 export.\n'
                               'Lower = less RAM, higher = faster.')
        self.export_batch_spinbox = QSpinBox()
        self.export_batch_spinbox.setRange(50, 2000)
        self.export_batch_spinbox.setSingleStep(50)
        self.export_batch_spinbox.setValue(300)
        self.export_batch_spinbox.setToolTip('Frames loaded per batch during H5 export.\n'
                                             'Lower = less RAM, higher = faster.')
        batch_row.addWidget(batch_label)
        batch_row.addWidget(self.export_batch_spinbox, 1)
        export_layout.addLayout(batch_row)

        batch_hint = QLabel('Higher values speed up export but use more RAM.\n'
                            'At 1080p: ~2 MB per frame, so 300 frames ~ 600 MB.')
        batch_hint.setStyleSheet('color: #999; font-size: 11px;')
        batch_hint.setWordWrap(True)
        export_layout.addWidget(batch_hint)

        export_layout.addStretch(1)

        export_layout.addWidget(self._hseparator())
        export_help = QLabel(
            '<b>Export batch size</b>: number of frames loaded into RAM at once during H5 export. '
            'Higher = faster export but more memory. At 1080p each frame is ~2 MB, '
            'so 300 frames uses ~600 MB. Lower this if you run out of RAM on long videos.'
        )
        export_help.setStyleSheet('color: #999; font-size: 11px;')
        export_help.setWordWrap(True)
        export_help.setTextFormat(Qt.TextFormat.RichText)
        export_layout.addWidget(export_help)

        self.options_tabs = QTabWidget()
        self.options_tabs.addTab(memory_tab, 'Memory')
        self.options_tabs.addTab(export_tab, 'Export')

        right_area = QVBoxLayout(self.options_panel)
        right_area.setContentsMargins(0, 0, 0, 0)
        right_area.addWidget(self.options_tabs)

        self.options_panel.setVisible(False)

        options_column = QVBoxLayout()
        options_column.setContentsMargins(0, 0, 0, 0)
        options_column.setSpacing(4)
        options_column.setAlignment(Qt.AlignmentFlag.AlignTop)
        options_column.addWidget(self.options_toggle_button)
        options_column.addWidget(self.options_panel)
        self.options_container.setLayout(options_column)
        self.options_container.setFixedWidth(34)

        # Assemble sidebar / video / options into a horizontal splitter so the
        # user can drag the dividers to resize each region.
        left_sidebar_widget = QWidget()
        left_sidebar_widget.setLayout(left_sidebar)
        left_sidebar_widget.setMinimumWidth(200)

        video_widget = QWidget()
        video_widget.setLayout(video_column)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.addWidget(left_sidebar_widget)
        self.main_splitter.addWidget(video_widget)
        self.main_splitter.addWidget(self.options_container)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setStretchFactor(2, 0)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setSizes([260, max(self.w, 480), 34])
        self.setCentralWidget(self.main_splitter)

        # native menu + status bars (require QMainWindow)
        self._build_menu_bar()
        self._build_status_bar()

        # timer to play video
        self.timer = QTimer()
        self.timer.setSingleShot(False)
        self.timer.timeout.connect(controller.on_play_video_timer)

        # timer to update GPU usage
        self.gpu_timer = QTimer()
        self.gpu_timer.setSingleShot(False)
        self.gpu_timer.timeout.connect(controller.on_gpu_timer)
        self.gpu_timer.setInterval(2000)
        self.gpu_timer.start()

        self.show_empty_canvas()

        # next/prev frame shortcuts
        QShortcut(QKeySequence(Qt.Key.Key_Left), self).activated.connect(controller.on_prev_frame)
        QShortcut(QKeySequence(Qt.Key.Key_Right), self).activated.connect(controller.on_next_frame)

        # +/- 10 frames shortcuts
        QShortcut(QKeySequence(Qt.Key.Key_Left | Qt.KeyboardModifier.ShiftModifier),
                    self).activated.connect(functools.partial(controller.on_prev_frame, 10))
        QShortcut(QKeySequence(Qt.Key.Key_Right | Qt.KeyboardModifier.ShiftModifier),
                    self).activated.connect(functools.partial(controller.on_next_frame, 10))

        # jump to next/previous annotated frame
        QShortcut(QKeySequence(Qt.Key.Key_Right | Qt.KeyboardModifier.ControlModifier),
                  self).activated.connect(controller.on_next_annotated)
        QShortcut(QKeySequence(Qt.Key.Key_Left | Qt.KeyboardModifier.ControlModifier),
                  self).activated.connect(controller.on_prev_annotated)
        
        # first/last frame shortcuts
        QShortcut(QKeySequence(Qt.Key.Key_Left | Qt.KeyboardModifier.AltModifier),
                    self).activated.connect(functools.partial(controller.on_prev_frame, 999999))
        QShortcut(QKeySequence(Qt.Key.Key_Right | Qt.KeyboardModifier.AltModifier),
                    self).activated.connect(functools.partial(controller.on_next_frame, 999999))
        
        # commit to permanent memory shortcut
        QShortcut(QKeySequence(Qt.Key.Key_C), self).activated.connect(controller.on_commit)

        # undo last stroke shortcut
        QShortcut(QKeySequence(Qt.Key.Key_Z | Qt.KeyboardModifier.ControlModifier),
                  self).activated.connect(controller.on_undo)

        # propagate forward/backward/pause shortcuts
        QShortcut(QKeySequence(Qt.Key.Key_F), self).activated.connect(controller.on_forward_propagation)
        QShortcut(QKeySequence(Qt.Key.Key_Enter), self).activated.connect(controller.on_propagate_button)
        QShortcut(QKeySequence(Qt.Key.Key_Return), self).activated.connect(controller.on_propagate_button)
        QShortcut(QKeySequence(Qt.Key.Key_B), self).activated.connect(controller.on_backward_propagation)

        # Space: hold to grab-and-pan the canvas; Shift+Space: reset zoom and recenter.
        QApplication.instance().installEventFilter(self)

        # quit shortcut (with confirmation when media is loaded)
        QShortcut(QKeySequence(Qt.Key.Key_Q), self).activated.connect(self._confirm_quit)

        # shortcuts cheat-sheet
        QShortcut(QKeySequence(Qt.Key.Key_Question), self).activated.connect(self._show_shortcuts)


    def resizeEvent(self, event):
        if self._fit_view:
            self.fit_canvas()

    def show_empty_canvas(self):
        image = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        self.set_canvas(image)
        self.fit_canvas()

    def fit_canvas(self):
        self.main_canvas.resetTransform()
        self.main_canvas.fit_in_view()
        self._fit_view = True

    def toggle_options_panel(self):
        show_panel = not self.options_panel.isVisible()
        self.options_panel.setVisible(show_panel)
        self.options_container.setFixedWidth(360 if show_panel else 34)
        self.options_toggle_button.setChecked(show_panel)
        self.options_toggle_button.setToolTip('Hide options' if show_panel else 'Show options')

    def _hseparator(self):
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        return line

    def _build_metadata_panel(self):
        # Bottom-of-sidebar panel: video metadata + current frame number/name.
        panel = QFrame()
        panel.setFrameShape(QFrame.Shape.StyledPanel)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(2)

        title = QLabel('Video')
        title.setStyleSheet('font-weight: bold; font-size: 12px;')
        lay.addWidget(title)

        meta_style = 'color: #bbb;'
        self.meta_source_label = QLabel('Source: —')
        self.meta_size_label = QLabel('Size: —')
        self.meta_frames_label = QLabel('Frames: —')
        self.meta_fps_label = QLabel('FPS: —')
        self.meta_time_label = QLabel('Time: —')
        self._metadata_fps = None
        for w in (self.meta_source_label, self.meta_size_label, self.meta_frames_label,
                  self.meta_fps_label, self.meta_time_label):
            w.setStyleSheet(meta_style)
            w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            w.setWordWrap(True)
            lay.addWidget(w)

        lay.addWidget(self._hseparator())

        frame_row = QHBoxLayout()
        frame_row.addWidget(QLabel('Frame'))
        frame_row.addWidget(self.lcd)
        frame_row.addStretch(1)
        lay.addLayout(frame_row)

        self.frame_name.setMinimumSize(0, 0)
        self.frame_name.setStyleSheet('color: #999;')
        lay.addWidget(self.frame_name)
        return panel

    def _update_time_label(self, frame_index: int):
        frame_times = getattr(getattr(self.controller, 'res_man', None), 'frame_times_sec', None)
        if frame_times is not None and len(frame_times) > frame_index:
            curr = float(frame_times[frame_index])
            total = float(frame_times[-1]) if len(frame_times) else 0.0
            self.meta_time_label.setText(f'Time: {curr:.2f}s / {total:.2f}s')
            return
        fps = self._metadata_fps
        if fps is None or fps <= 0:
            self.meta_time_label.setText('Time: —')
            return
        curr = frame_index / fps
        total = max(0, self.T - 1) / fps
        self.meta_time_label.setText(f'Time: {curr:.2f}s / {total:.2f}s')


    def update_media_info(self):
        self.h = self.controller.h
        self.w = self.controller.w
        self.T = self.controller.T
        self.setWindowTitle(f'TraXie: {Path(self.cfg.get("video", "")).name}' if self.cfg.get("video") else 'TraXie')
        self.setGeometry(100, 100, self.w + 200, self.h + 200)
        self.lcd.setText('{: 5d} / {: 5d}'.format(1, self.controller.T))
        src = self.cfg.get('video') or self.cfg.get('workspace') or ''
        self.meta_source_label.setText(f'Source: {Path(src).name if src else "—"}')
        self.meta_size_label.setText(f'Size: {self.w}\u00d7{self.h}')
        self.meta_frames_label.setText(f'Frames: {self.T}')
        fps = getattr(getattr(self.controller, 'res_man', None), 'fps', None)
        if fps is None or fps <= 0:
            fps = getattr(self.controller, 'output_fps', None)
        self._metadata_fps = float(fps) if fps else None
        self.meta_fps_label.setText(f'FPS: {self._metadata_fps:.2f}' if self._metadata_fps else 'FPS: —')
        self._update_time_label(0)
        self.tl_slider.blockSignals(True)
        self.tl_slider.setMinimum(0)
        self.tl_slider.setMaximum(self.controller.T - 1)
        self.tl_slider.setValue(0)
        self.tl_slider.blockSignals(False)
        self.tl_slider.reset_range()
        self.frame_name.setText('')

    def set_load_video_enabled(self, enabled: bool):
        # Shading for the Load-video button while the model is still being
        # downloaded/loaded on first launch. The menu action is kept in sync.
        self.load_video_button.setEnabled(enabled)
        if hasattr(self, 'load_video_action') and self.load_video_action is not None:
            self.load_video_action.setEnabled(enabled)

    def set_media_loaded(self, loaded: bool):
        self.play_button.setEnabled(loaded)
        self.commit_button.setEnabled(loaded)
        self.propagate_button.setEnabled(loaded)
        self.export_tracking_button.setEnabled(loaded)
        self.reset_frame_button.setEnabled(loaded)
        self.reset_object_button.setEnabled(loaded)
        self.object_manager.setEnabled(loaded)
        self.tl_slider.setEnabled(loaded)
        self.clear_all_mem_button.setEnabled(loaded)
        self.clear_non_perm_mem_button.setEnabled(loaded)
        if not loaded and self.timer.isActive():
            self.timer.stop()
            self.play_button.setText('Play')

    def text(self, text):
        self.status_message.setText(str(text))

    def set_canvas(self, image):
        height, width, channel = image.shape
        # if the image is RGBA, convert to RGB first by coloring the background green
        if channel == 4:
            image_rgb = image[:, :, :3].copy()
            alpha = image[:, :, 3].astype(np.float32) / 255
            green_bg = np.array([0, 255, 0])
            # soft blending
            image = (image_rgb * alpha[:, :, np.newaxis] + green_bg[np.newaxis, np.newaxis, :] *
                     (1 - alpha[:, :, np.newaxis])).astype(np.uint8)

        bytesPerLine = 3 * width
        qImg = QImage(image.data, width, height, bytesPerLine, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qImg)

# Draw +/- click markers directly in image coordinates; this overlay never reaches disk.
        self._draw_click_markers(pixmap)
        # Draw rotated min-area object rectangles when the toggle is on.
        self._draw_object_boxes(pixmap)
        self.main_canvas.set_pixmap(pixmap)

    def _draw_click_markers(self, pixmap: QPixmap):
        controller = self.controller
        if getattr(controller, 'propagating', False):
            return
        interaction = getattr(controller, 'interaction', None)
        if interaction is None:
            return
        radius = max(6, min(self.h, self.w) // 90)
        pos_color = QColor(80, 230, 80)
        neg_color = QColor(235, 70, 70)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        try:
            for (x, y) in interaction.pos_clicks:
                self._draw_marker(painter, x, y, is_positive=True, fill=pos_color, radius=radius)
            for (x, y) in interaction.neg_clicks:
                self._draw_marker(painter, x, y, is_positive=False, fill=neg_color, radius=radius)
        finally:
            painter.end()

    def _draw_marker(self, painter: QPainter, x: float, y: float, is_positive: bool,
                     fill: QColor, radius: float = 7.0):
        painter.setPen(QPen(QColor(0, 0, 0), 1.5))
        painter.setBrush(QBrush(fill))
        painter.drawEllipse(QPointF(x, y), radius, radius)
        # white inner symbol: horizontal bar for "-", plus vertical bar for "+"
        painter.setPen(QPen(QColor(255, 255, 255), 2))
        d = radius * 0.55
        painter.drawLine(QPointF(x - d, y), QPointF(x + d, y))
        if is_positive:
            painter.drawLine(QPointF(x, y - d), QPointF(x, y + d))

    def _draw_object_boxes(self, pixmap: QPixmap):
        if not self.boxes_button.isChecked():
            return
        controller = self.controller
        mask = getattr(controller, 'curr_mask', None)
        if mask is None:
            return
        hidden = getattr(controller, 'hidden_objects', set())
        box_ids = getattr(controller, 'box_objects', set())
        targets = [o for o in getattr(controller, 'vis_target_objects', [])
                   if o not in hidden and (not box_ids or o in box_ids)]
        if not targets:
            return
        sx = pixmap.width() / max(getattr(controller, 'w', 1), 1)
        sy = pixmap.height() / max(getattr(controller, 'h', 1), 1)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        try:
            for obj_id in targets:
                ys, xs = np.nonzero(mask == obj_id)
                # too few pixels to fit a stable rectangle
                if len(xs) < 8:
                    continue
                pts = np.stack([xs, ys], axis=1).astype(np.float32)
                rect = cv2.minAreaRect(pts)
                box = cv2.boxPoints(rect)
                obj = controller.objects.get(obj_id) if hasattr(controller, 'objects') else None
                if obj is not None and hasattr(obj, 'color'):
                    r, g, b = obj.color
                    color = QColor(int(r), int(g), int(b))
                else:
                    color = QColor(220, 220, 220)
                poly = QPolygonF([QPointF(p[0] * sx, p[1] * sy) for p in box])
                # dark backing stroke for contrast, then the object colour on top
                painter.setPen(QPen(QColor(0, 0, 0), 3))
                painter.drawPolygon(poly)
                painter.setPen(QPen(color, 2))
                painter.drawPolygon(poly)
        finally:
            painter.end()

    def update_slider(self, value):
        self.lcd.setText('{: 3d} / {: 3d}'.format(value + 1, self.controller.T))
        self._update_time_label(value)
        self.tl_slider.setValue(value)

    def set_timeline_coverage(self, coverage, objects):
        self.tl_slider.set_coverage(coverage, objects)

    def _apply_coverage_update(self, coverage, objects, message):
        self.set_timeline_coverage(coverage, objects)
        if message:
            self.text(message)

    def _event_to_image_pos(self, event):
        # Map a viewport mouse position into image/scene coordinates.
        pos = self.main_canvas.mapToScene(event.position().toPoint())
        return int(pos.x()), int(pos.y())

    def propagation_start(self, mode: str):
        self.refresh_propagate_label()
        self.set_busy('Propagating…')

    def pause_propagation(self):
        self.propagate_button.setEnabled(True)
        self.refresh_propagate_label()
        self.clear_all_mem_button.setEnabled(True)
        self.clear_non_perm_mem_button.setEnabled(True)
        self.tl_slider.setEnabled(True)
        self.set_annotation_enabled(True)
        self.set_busy('')
        self.progressbar_update(0)

    def set_busy(self, text):
        self.status_busy.setText(str(text))
        self.status_busy.setVisible(bool(text))

    def refresh_propagate_label(self):
        # Show the selected direction as arrows on the propagate/pause button
        # and recolour the timeline band accordingly.
        mode = getattr(self.controller, 'propagate_mode', 'both')
        running = bool(getattr(self.controller, 'propagating', False))
        arrows = {'both': ('\u2190 ', ' \u2192'), 'forward': ('', ' \u2192'),
                  'backward': ('\u2190 ', '')}
        left, right = arrows.get(mode, ('', ''))
        word = 'Pause' if running else 'Propagate'
        self.propagate_button.setText(f'{left}{word}{right}')
        self.tl_slider.setMode(mode)

    def set_annotation_enabled(self, enabled: bool):
        # Toggle annotation controls during propagation to avoid corrupting state.
        controls = (self.object_manager, self.commit_button, self.reset_frame_button,
                    self.reset_object_button, self.undo_button)
        for w in controls:
            w.setEnabled(enabled)

    def process_events(self):
        QApplication.processEvents()

    def on_mouse_press(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_last = event.position()
            self.clear_mouse_position()
            self.main_canvas.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        x, y = self._event_to_image_pos(event)
        if x < 0 or y < 0 or x > self.w - 1 or y > self.h - 1:
            return
        x = max(0, min(self.w - 1, x))
        y = max(0, min(self.h - 1, y))
        if event.button() == Qt.MouseButton.LeftButton:
            is_neg = False
        elif event.button() == Qt.MouseButton.RightButton:
            is_neg = True
        else:
            return
        self.click_fn('right' if is_neg else 'left', x, y)

    def on_mouse_motion(self, event):
        if self._panning:
            if self._pan_last is None:
                self._pan_last = event.position()
                return
            delta = event.position() - self._pan_last
            self._pan_last = event.position()
            h_bar = self.main_canvas.horizontalScrollBar()
            v_bar = self.main_canvas.verticalScrollBar()
            h_bar.setValue(int(h_bar.value() - delta.x()))
            v_bar.setValue(int(v_bar.value() - delta.y()))
            return
        x, y = self._event_to_image_pos(event)
        if x < 0 or y < 0 or x > self.w - 1 or y > self.h - 1:
            self.clear_mouse_position()
            return
        x = max(0, min(self.w - 1, x))
        y = max(0, min(self.h - 1, y))
        self.update_mouse_position(x, y)
        if self.on_mouse_motion_xy is not None:
            self.on_mouse_motion_xy(x, y)

    def on_mouse_release(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = False
            self._pan_last = None
            self.main_canvas.setCursor(Qt.CursorShape.CrossCursor)
            return

    def eventFilter(self, obj, event):
        """Capture Space globally: hold to grab-and-pan the canvas, Shift+Space
        to reset zoom and recenter. Plain Space is ignored when a text input
        has focus so users can still type spaces."""
        etype = event.type()
        if etype == event.Type.KeyPress:
            if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
                if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    self.fit_canvas()
                else:
                    focus = QApplication.focusWidget()
                    if isinstance(focus, (QLineEdit, QTextEdit)):
                        return False
                    self._panning = True
                    self._pan_last = None
                    self.clear_mouse_position()
                    self.main_canvas.setCursor(Qt.CursorShape.ClosedHandCursor)
                return True
        elif etype == event.Type.KeyRelease:
            if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat() and self._panning:
                self._panning = False
                self._pan_last = None
                self.main_canvas.setCursor(Qt.CursorShape.CrossCursor)
                return True
        return False

    def update_mouse_position(self, x: int, y: int):
        self.mouse_position_label.setText(f'xy: {x}, {y}')

    def clear_mouse_position(self):
        self.mouse_position_label.setText('xy: —')

    def on_play_video(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_button.setText('Play')
        else:
            self.timer.start(1000 // 30)
            self.play_button.setText('Stop')

    def open_file(self, prompt):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self,
                                                   prompt,
                                                   "",
                                                   "Image files (*)",
                                                   options=options)
        return file_name

    def open_video_file(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self,
                                                   'Open video',
                                                   '',
                                                   'Video files (*.mp4 *.mov *.avi *.mkv *.webm);;All files (*)',
                                                   options=options)
        return file_name

    def open_h5_file(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self,
                                                   'Open tracking data',
                                                   '',
                                                   'HDF5 files (*.h5 *.hdf5);;All files (*)',
                                                   options=options)
        return file_name

    def save_h5_file(self, default_path):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getSaveFileName(self,
                                                   'Export tracking data',
                                                   default_path,
                                                   'HDF5 files (*.h5 *.hdf5);;All files (*)',
                                                   options=options)
        if file_name and not file_name.lower().endswith(('.h5', '.hdf5')):
            file_name += '.h5'
        return file_name

    def set_object_color(self, object_id: int):
        obj = self.controller.objects.get(object_id)
        if obj is None:
            self.object_color.setStyleSheet('QLabel {background: transparent; border: 1px solid #666; border-radius: 9px;}')
            return
        r, g, b = obj.color
        rgb = f'rgb({r},{g},{b})'
        self.object_color.setStyleSheet('QLabel {background: ' + rgb + '; border-radius: 9px;}')

    def refresh_objects(self):
        self.object_manager.refresh(self.controller.objects, self.controller.curr_object,
                                    getattr(self.controller, 'hidden_objects', ()),
                                    tuple(getattr(self.controller, 'box_objects', ())))
        if self.controller.curr_object is None:
            self.set_object_color(-1)
        else:
            self.set_object_color(self.controller.curr_object)

    def progressbar_update(self, progress, maximum=None):
        if maximum is not None:
            self.progressbar.setMaximum(int(maximum))
            self.progressbar.setValue(int(progress))
        else:
            self.progressbar.setMaximum(100)
            self.progressbar.setValue(int(progress * 100))
        self.process_events()

    # --- menu / status bar construction ---
    def _build_menu_bar(self):
        controller = self.controller
        mb = self.menuBar()

        file_menu = mb.addMenu('&File')
        self.load_video_action = file_menu.addAction('Load video…', controller.on_load_video)
        file_menu.addAction('Import H5…', controller.on_import_tracking_data)
        file_menu.addAction('Export H5…', controller.on_export_tracking_data)
        file_menu.addSeparator()
        file_menu.addAction('Quit', self._confirm_quit)

        edit_menu = mb.addMenu('&Edit')
        edit_menu.addAction('Undo', controller.on_undo)
        edit_menu.addAction('Reset frame', controller.on_reset_mask)
        edit_menu.addAction('Reset object', controller.on_reset_object)
        edit_menu.addSeparator()
        edit_menu.addAction('Reset all memory', controller.on_clear_memory)
        edit_menu.addAction('Reset non-permanent memory', controller.on_clear_non_permanent_memory)

        view_menu = mb.addMenu('&View')
        view_menu.addAction('Toggle options panel', self.toggle_options_panel)
        view_menu.addAction('Toggle status bar', self._toggle_status_bar)

        nav_menu = mb.addMenu('&Navigate')
        nav_menu.addAction('Next frame', controller.on_next_frame)
        nav_menu.addAction('Previous frame', controller.on_prev_frame)
        nav_menu.addSeparator()
        nav_menu.addAction('Next annotated', controller.on_next_annotated)
        nav_menu.addAction('Previous annotated', controller.on_prev_annotated)
        nav_menu.addSeparator()
        nav_menu.addAction('First frame', lambda: controller.on_prev_frame(999999))
        nav_menu.addAction('Last frame', lambda: controller.on_next_frame(999999))

        help_menu = mb.addMenu('&Help')
        help_menu.addAction('Tips…', self._show_tips)
        help_menu.addAction('Shortcuts…', self._show_shortcuts)

    def _build_status_bar(self):
        self.status_message = QLabel('Ready')
        self.status_message.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.status_message.setStyleSheet('padding: 0 4px;')

        self.status_busy = QLabel('')
        self.status_busy.setStyleSheet('color: #5aa; font-weight: 600; padding: 0 6px;')
        self.status_busy.setVisible(False)

        self.progressbar.setMinimumWidth(200)

        sb = self.statusBar()
        sb.addWidget(self.status_message, 1)
        sb.addPermanentWidget(self.status_busy)
        sb.addPermanentWidget(self.progressbar)

    def _toggle_status_bar(self):
        sb = self.statusBar()
        sb.setVisible(not sb.isVisible())

    # --- persist window layout + last frame between sessions ---
    def _settings(self):
        return QSettings('TraXie', 'TraXie')

    def _ws_key(self):
        ws = self.cfg.get('workspace', '')
        if not ws:
            return ''
        try:
            resolved = str(Path(ws).resolve())
        except Exception:
            resolved = str(ws)
        return hashlib.md5(resolved.encode()).hexdigest()[:16]

    def save_session(self):
        s = self._settings()
        s.setValue('geometry', self.saveGeometry())
        if hasattr(self, 'main_splitter'):
            s.setValue('splitter', self.main_splitter.saveState())
        if hasattr(self, 'export_batch_spinbox'):
            s.setValue('export_batch_size', self.export_batch_spinbox.value())
        key = self._ws_key()
        if key:
            s.setValue(f'ws/{key}/last_ti', int(getattr(self.controller, 'curr_ti', 0)))

    def restore_session(self):
        s = self._settings()
        geom = s.value('geometry')
        if geom is not None:
            self.restoreGeometry(geom)
        if hasattr(self, 'main_splitter'):
            st = s.value('splitter')
            if st is not None:
                self.main_splitter.restoreState(st)
        if hasattr(self, 'export_batch_spinbox'):
            batch = s.value('export_batch_size')
            if batch is not None:
                self.export_batch_spinbox.setValue(int(batch))
        key = self._ws_key()
        if key and getattr(self.controller, 'media_loaded', False):
            raw = s.value(f'ws/{key}/last_ti')
            if raw is not None:
                last = max(0, min(int(raw), self.controller.T - 1))
                self.tl_slider.setValue(last)

    def closeEvent(self, event):
        if hasattr(self.controller, 'on_gui_close'):
            self.controller.on_gui_close()
        self.save_session()
        super().closeEvent(event)

    def _confirm_quit(self):
        if getattr(self.controller, 'propagating', False):
            QMessageBox.warning(self, 'Propagation running',
                                'Stop propagation before quitting.')
            return
        if getattr(self.controller, 'media_loaded', False):
            reply = QMessageBox.question(
                self, 'Quit', 'Quit TraXie? Unsaved changes will be lost.',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if reply != QMessageBox.StandardButton.Yes:
                return
        self.close()

    def _show_tips(self):
        dlg = QDialog(self)
        dlg.setWindowTitle('Tips')
        dlg.resize(560, 460)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(8, 8, 8, 8)
        body_layout.setSpacing(6)

        core_html = (
            '<p>TraXie tracks objects through video by guiding a model with simple clicks. '
            'On an easy frame, left-click inside the object and right-click the background; the model builds a mask from those hints. '
            'When it looks right, press Enter to propagate it forward, backward, or both - the tracker fills nearby frames automatically.</p>'
            '<p>The mask will drift at the hard moments (occlusions, fast turns, shape changes). Stop, correct that bad frame with a few '
            'fresh clicks, then propagate again. Commit clean masks to permanent memory with C so later passes have trusted references. '
            'Work in passes — forward, review, fix, optionally backward — and let the model do the heavy lifting between your corrections.</p>'
        )
        core = QLabel('<h3>Core workflow</h3>' + core_html)
        core.setTextFormat(Qt.TextFormat.RichText)
        core.setWordWrap(True)
        core.setStyleSheet('QLabel { color: #ddd; padding: 4px; }')
        body_layout.addWidget(core)

        sections = [
            ('Controls',
             '<p>The mouse is for segmentation corrections, while the keyboard is for fast review and propagation.</p>'
             '<ul><li><b>Left click marks foreground.</b> Use it on object regions that are missing from the mask.</li>'
             '<li><b>Right click marks background.</b> Use it where the mask spills onto something that is not the object.</li>'
             '<li><b>Number keys or the object spinbox change the active object.</b> Use this when tracking multiple objects. '
             'If the shortcut does not respond, check that the right number of objects was created when loading media.</li>'
             '<li><b>Left/Right arrows move one frame.</b> Use them for careful inspection around fast motion, contact, or occlusion.</li>'
             '<li><b>Shift+Left/Right moves 10 frames.</b> Use it to scan quickly without jumping too far.</li>'
             '<li><b>Alt/Option+Left/Right jumps to the start or end.</b> Use it to quickly check clip boundaries.</li>'
             '<li><b>Enter propagates in the selected mode.</b> Use it for normal forward, backward, or both-direction propagation.</li>'
             '<li><b>F and B force forward or backward propagation.</b> Use these when you know the exact direction you want.</li>'
             '<li><b>C commits the current frame to permanent memory.</b> Use it only when the mask is accurate.</li>'
             '<li><b>Ctrl+Z undoes the last click.</b> Use it immediately after a bad correction.</li>'
             '<li><b>Space (hold) grabs the canvas so you can drag to pan.</b> Use it to move the view without reaching for the mouse wheel.</li>'
             '<li><b>Shift+Space resets zoom and recenters the video.</b> Use it when you have zoomed in and want to see the whole frame again.</li></ul>'),
            ('Memory',
             '<p>Memory is how the tracker remembers the object. Good memory stabilizes propagation; bad memory can make '
             'the model repeat mistakes. Commit clean frames, avoid committing questionable masks, and reset temporary memory '
             'when propagation starts behaving strangely.</p>'
             '<ul><li><b>Permanent memory</b> is trusted memory. It contains frames you commit with C, plus the first frame used '
             'by the tracker. Use it for clean, representative masks.</li>'
             '<li><b>Working memory</b> is short-term memory from recent propagation. It helps nearby frames stay consistent. '
             'Increase it for fast motion or deformation; decrease it if GPU memory is tight.</li>'
             '<li><b>Long-term memory</b> is compressed memory for long videos. It helps with objects that disappear, reappear, '
             'or change appearance across a long clip.</li>'
             '<li><b>Permanent memory size</b> shows committed trusted memory. More keyframes can help, but only if they are correct.</li>'
             '<li><b>Working memory size</b> shows recent temporary memory. Higher usage can improve local consistency but costs memory.</li>'
             '<li><b>Long-term memory size</b> shows compressed long-range memory. Raise the limit for difficult long clips; lower it '
             'if GPU usage is too high.</li>'
             '<li><b>Memory frame every</b> controls how often propagated frames enter memory. Lower values are more detailed but slower '
             'and heavier; higher values are faster but can drift more.</li>'
             '<li><b>Min/Max working memory frames</b> control how many recent frames are kept. Increase for hard motion; decrease for speed '
             'or lower memory use.</li>'
             '<li><b>Reset non-permanent memory</b> clears working and long-term memory but keeps committed frames. Use it when propagation drifts '
             'but your committed keyframes are still good.</li>'
             '<li><b>Reset all memory</b> clears everything, including committed frames. Use it after committing bad masks or when restarting '
             'the tracking memory from scratch.</li></ul>'),
            ('Visualizations',
             '<p>Visualizations are saved outputs for checking masks, overlays, and layered previews outside the app.</p>'
             '<ul><li><b>Soft masks are saved for propagated frames.</b> To get soft masks across the clip, run propagation over the full range '
             'after keyframes are corrected.</li>'
             '<li><b>Layered and RGBA outputs look best during propagation.</b> During propagation the model has soft probabilities, which produce '
             'smoother edges than hard label masks.</li>'
             '<li><b>Export as video uses saved visualizations.</b> Enable Save Overlay first, or there may be no overlay frames to assemble.</li>'
             '<li><b>Import Layer</b> lets you preview or export the object composited over a custom RGBA layer.</li>'
             '<li><b>Object boxes</b> are an on-screen overlay. Toggle the box icon next to Active to turn them all off, '
             'or use the per-row box buttons in the object list to show or hide a single object\'s box.</li></ul>'),
            ('Export / import',
             '<p>Exporting turns the current workspace into files for other tools or for continuing work later.</p>'
             '<ul><li><b>Binary masks</b> are hard object regions. Use them for editing, measurement, or tools that do not need soft edges.</li>'
             '<li><b>Soft masks</b> preserve edge confidence. Use them when another tool can benefit from smoother boundaries.</li>'
             '<li><b>Inpainting usually prefers over-segmentation.</b> A slightly larger mask is often safer than leaving object fragments behind; '
             'increase dilation when needed.</li>'
             '<li><b>Export H5</b> saves label masks, object metadata, bounding boxes, square centers, and mask centroids into one archive.</li>'
             '<li><b>The H5 tracks table</b> can be loaded with <code>pd.DataFrame(h5py.File(path)[\'tracks\'][:])</code>.</li>'
             '<li><b>Import H5</b> restores a saved tracking archive into the current workspace. Use it after reopening the same source video.</li>'
             '<li><b>After export, workspace scratch can be cleaned.</b> To resume, reload the source video into a fresh workspace and Import H5.</li></ul>'),
            ('Troubleshooting',
             '<p>Most tracking problems come from weak seed masks, bad memory, or settings that are too light for the motion in the clip.</p>'
             '<ul><li><b>If the mask leaks into the background,</b> add background clicks where the leak begins, then propagate again.</li>'
             '<li><b>If the mask misses part of the object,</b> add foreground clicks on the missing area and verify the boundary before committing.</li>'
             '<li><b>If propagation gets worse over time,</b> reset non-permanent memory and restart from a good committed frame.</li>'
             '<li><b>If a bad frame was committed,</b> reset all memory and rebuild from clean keyframes.</li>'
             '<li><b>If the app is slow or GPU memory is high,</b> reduce working/long-term memory limits or increase Memory frame every.</li></ul>'),
        ]
        for title, html in sections:
            self._add_collapsible_tip(body_layout, title, html)
        body_layout.addStretch(1)
        scroll.setWidget(body)
        layout = QVBoxLayout(dlg)
        layout.addWidget(scroll)
        dlg.exec()

    def _add_collapsible_tip(self, layout, title: str, html: str):
        button = QToolButton()
        button.setText(title)
        button.setCheckable(True)
        button.setChecked(False)
        button.setArrowType(Qt.ArrowType.RightArrow)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setStyleSheet('QToolButton { font-weight: 700; border: 0; padding: 4px; }')

        content = QLabel(html)
        content.setTextFormat(Qt.TextFormat.RichText)
        content.setWordWrap(True)
        content.setVisible(False)
        content.setStyleSheet('QLabel { color: #ddd; padding: 0 0 8px 22px; }')

        def toggle(checked):
            button.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
            content.setVisible(checked)

        button.toggled.connect(toggle)
        layout.addWidget(button)
        layout.addWidget(content)

    def _show_shortcuts(self):
        rows = [
            ('Left / Right', 'Previous / next frame'),
            ('Shift + Left / Right', 'Move back / forward 10 frames'),
            ('Alt + Left / Right', 'Jump to first / last frame'),
            ('Enter', 'Propagate (selected mode)'),
            ('F / B', 'Propagate forward / backward'),
            ('C', 'Commit frame to permanent memory'),
            ('Ctrl + Z', 'Undo last click'),
            ('Space (hold)', 'Grab canvas and pan'),
            ('Shift + Space', 'Reset zoom and recenter'),
            ('Left click / Right click', 'Foreground / background annotation'),
            ('Mouse wheel', 'Zoom canvas'),
            ('Middle-drag', 'Pan canvas'),
            ('Q', 'Quit'),
            ('?', 'Show this dialog'),
        ]
        dlg = QDialog(self)
        dlg.setWindowTitle('Keyboard shortcuts')
        dlg.resize(440, 360)
        edit = QTextEdit()
        edit.setReadOnly(True)
        lines = ['<table cellpadding="4" style="font-size:13px;">']
        for key, desc in rows:
            lines.append(f'<tr><td><b>{key}</b></td><td>{desc}</td></tr>')
        lines.append('</table>')
        edit.setHtml(''.join(lines))
        layout = QVBoxLayout(dlg)
        layout.addWidget(edit)
        dlg.exec()
