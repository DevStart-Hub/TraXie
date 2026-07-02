from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from cutie.utils.palette import davis_palette_np
from TraXie.ui.icons import eye_icon, eye_off_icon, rectangle_icon, TOGGLE_STYLE


@dataclass
class ManagedObject:
    id: int
    name: str
    color: tuple[int, int, int]


class ObjectRow(QFrame):
    selected = Signal(int)
    renamed = Signal(int, str)
    visibility_changed = Signal(int, bool)
    box_visibility_changed = Signal(int, bool)

    def __init__(self, obj: ManagedObject) -> None:
        super().__init__()
        self.obj = obj
        self.setObjectName(f'object_row_{obj.id}')
        self.setFixedHeight(34)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 0, 6, 0)
        layout.setSpacing(6)

        self.swatch = QLabel()
        self.swatch.setFixedSize(14, 14)
        r, g, b = obj.color
        self.swatch.setStyleSheet(f'background: rgb({r},{g},{b}); border-radius: 2px;')
        layout.addWidget(self.swatch)

        self.vis_btn = QPushButton()
        self.vis_btn.setIcon(QIcon(eye_icon()))
        self.vis_btn.setFixedSize(22, 22)
        self.vis_btn.setIconSize(self.vis_btn.size() * 0.72)
        self.vis_btn.setCheckable(True)
        self.vis_btn.setChecked(True)
        self.vis_btn.setToolTip("Show/hide this object's mask")
        self.vis_btn.setStyleSheet(TOGGLE_STYLE)
        self.vis_btn.clicked.connect(self._on_vis_toggled)
        layout.addWidget(self.vis_btn)

        self.box_btn = QPushButton()
        self.box_btn.setIcon(QIcon(rectangle_icon()))
        self.box_btn.setFixedSize(22, 22)
        self.box_btn.setIconSize(self.box_btn.size() * 0.72)
        self.box_btn.setCheckable(True)
        self.box_btn.setChecked(False)
        self.box_btn.setToolTip("Show/hide this object's box")
        self.box_btn.setStyleSheet(TOGGLE_STYLE)
        self.box_btn.clicked.connect(self._on_box_toggled)
        layout.addWidget(self.box_btn)

        self.name_label = QLabel(obj.name)
        self.name_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.name_label.setMinimumWidth(0)
        layout.addWidget(self.name_label)

        self.name_edit = QLineEdit(obj.name)
        self.name_edit.setVisible(False)
        self.name_edit.editingFinished.connect(self.commit_rename)
        layout.addWidget(self.name_edit)

        # per-frame mask centroid (x, y) for this object, shown inline
        self.centroid_label = QLabel('')
        self.centroid_label.setMinimumWidth(0)
        self.centroid_label.setMaximumWidth(64)
        self.centroid_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.centroid_label.setStyleSheet('color: #999; font-size: 11px;')
        self.centroid_label.setToolTip('Mask centroid (x, y) for this object in the current frame')
        layout.addWidget(self.centroid_label)

        self.set_active(False)

    def set_centroid(self, xy):
        if xy is None:
            self.centroid_label.setText('\u2014')
        else:
            x, y = xy
            self.centroid_label.setText(f'({x:.0f}, {y:.0f})')

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.selected.emit(self.obj.id)
        super().mousePressEvent(event)

    def _start_rename(self):
        self.name_edit.setText(self.name_label.text())
        self.name_label.setVisible(False)
        self.name_edit.setVisible(True)
        self.name_edit.selectAll()
        self.name_edit.setFocus()

    def _on_box_toggled(self, checked: bool):
        self.box_visibility_changed.emit(self.obj.id, checked)

    def _on_vis_toggled(self, checked: bool):
        self.vis_btn.setIcon(QIcon(eye_icon() if checked else eye_off_icon()))
        self.visibility_changed.emit(self.obj.id, checked)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._start_rename()
        super().mouseDoubleClickEvent(event)

    def commit_rename(self):
        if not self.name_edit.isVisible():
            return
        name = self.name_edit.text().strip() or self.name_label.text()
        self.obj.name = name
        self.name_label.setText(name)
        self.name_edit.setVisible(False)
        self.name_label.setVisible(True)
        self.renamed.emit(self.obj.id, name)

    def set_active(self, active: bool):
        r, g, b = self.obj.color
        selector = f'#object_row_{self.obj.id}'
        if active:
            self.setStyleSheet(
                f'{selector} {{ background: rgba({r},{g},{b},55); '
                f'border-left: 3px solid rgb({r},{g},{b}); border-radius: 3px; }}'
            )
        else:
            self.setStyleSheet(
                f'{selector} {{ background: transparent; border-left: 3px solid transparent; '
                f'border-radius: 3px; }} {selector}:hover {{ background: rgba(255,255,255,18); }}'
            )


class ObjectManagerWidget(QWidget):
    add_requested = Signal()
    remove_requested = Signal(int)
    selected = Signal(int)
    renamed = Signal(int, str)
    visibility_changed = Signal(int, bool)
    box_visibility_changed = Signal(int, bool)

    def __init__(self) -> None:
        super().__init__()
        self.objects: dict[int, ManagedObject] = {}
        self.rows: dict[int, ObjectRow] = {}
        self.active_id: int | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        title = QLabel('Objects')
        title.setStyleSheet('font-weight: bold; font-size: 13px;')
        layout.addWidget(title)

        button_row = QHBoxLayout()
        self.add_button = QPushButton('Add Object')
        self.add_button.clicked.connect(self.add_requested.emit)
        self.remove_button = QPushButton('Remove')
        self.remove_button.clicked.connect(self.emit_remove)
        button_row.addWidget(self.add_button)
        button_row.addWidget(self.remove_button)
        layout.addLayout(button_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        self.list_widget = QWidget()
        self.list_layout = QVBoxLayout(self.list_widget)
        self.list_layout.setContentsMargins(0, 0, 0, 0)
        self.list_layout.setSpacing(2)
        self.list_layout.addStretch()
        scroll.setWidget(self.list_widget)
        layout.addWidget(scroll, 1)

        self.setMinimumWidth(200)
        self.refresh({}, None)

    def color_for_id(self, obj_id: int, used_colors=()) -> tuple[int, int, int]:
        palette = davis_palette_np
        if palette.shape[0] == 0:
            return (255, 255, 255)
        used = {tuple(int(c) for c in col[:3]) for col in used_colors}
        if not used:
            base = palette[obj_id % len(palette)]
            return int(base[0]), int(base[1]), int(base[2])
        # Greedy max-min distance: pick the palette entry whose nearest used
        # colour is farthest away, so each new object gets a distinct hue.
        best = None
        best_score = -1.0
        for col in palette:
            c = (int(col[0]), int(col[1]), int(col[2]))
            if c in used:
                continue
            min_dist = min((c[0] - u[0]) ** 2 + (c[1] - u[1]) ** 2 + (c[2] - u[2]) ** 2
                           for u in used)
            if min_dist > best_score:
                best_score = min_dist
                best = c
        if best is None:
            base = palette[obj_id % len(palette)]
            best = (int(base[0]), int(base[1]), int(base[2]))
        return best

    def refresh(self, objects: dict[int, ManagedObject], active_id: int | None,
                hidden_ids: tuple[int, ...] = (),
                box_ids: tuple[int, ...] = ()):
        self.objects = objects
        self.active_id = active_id

        for row in self.rows.values():
            self.list_layout.removeWidget(row)
            row.deleteLater()
        self.rows = {}

        for obj in objects.values():
            row = ObjectRow(obj)
            row.selected.connect(self.select_object)
            row.renamed.connect(self.renamed.emit)
            row.visibility_changed.connect(self.visibility_changed.emit)
            row.box_visibility_changed.connect(self.box_visibility_changed.emit)
            row.vis_btn.setChecked(obj.id not in hidden_ids)
            row.box_btn.setChecked(obj.id in box_ids)
            row.set_active(obj.id == active_id)
            self.rows[obj.id] = row
            self.list_layout.insertWidget(self.list_layout.count() - 1, row)

        self.remove_button.setEnabled(active_id is not None)

    def select_object(self, obj_id: int):
        self.active_id = obj_id
        for oid, row in self.rows.items():
            row.set_active(oid == obj_id)
        self.selected.emit(obj_id)

    def update_centroids(self, centroids: dict):
        # Update the per-frame centroid text without rebuilding the rows.
        for oid, row in self.rows.items():
            row.set_centroid(centroids.get(oid))

    def set_add_enabled(self, enabled: bool):
        # Shade/unshade just the add button (e.g. disabled after propagation).
        self.add_button.setEnabled(enabled)

    def emit_remove(self):
        if self.active_id is not None:
            self.remove_requested.emit(self.active_id)
