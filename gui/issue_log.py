"""Processing log and issue summary widgets for the OCTolyzer launcher.

OCTolyzer prints coded issues such as ``[SLO-W202] SLO: Fovea not found. ...``
(see :mod:`octolyzer.issues`). The log view colours those lines by severity and
can hide categories; the summary dialog lists every warning and error of a run
from the ``issues.json`` file written to the output folder.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRect, QSize, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFontMetrics, QPen, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from octolyzer import issues as issue_module

ISSUES_FILENAME = "issues.json"
CODE_REFERENCE = Path("instructions") / "error_codes.md"

# Categories a log line can belong to, in filter-button order.
CATEGORIES = ("error", "warning", "info", "progress")
COLOURS = {
    "error": "#ff7a7a",
    "warning": "#f3c766",
    "info": "#8cc7e8",
    "progress": "#d5eded",
}
CATEGORY_TOOLTIPS = {
    "error": "Show errors",
    "warning": "Show warnings",
    "info": "Show information messages",
    "progress": "Show progress messages",
}
STATUS_TEXT = {"ok": "OK", "warnings": "Warnings", "failed": "Failed"}


def line_category(line: str) -> str:
    """Return ``error``/``warning``/``info`` for coded lines, else ``progress``."""
    match = issue_module.LINE_PATTERN.match(line)
    if match is None:
        return "progress"
    return issue_module.SEVERITIES[match.group("severity")]


def _carriage_return(line: str) -> str:
    """Keep what a terminal would show for a line rewritten with ``\\r`` (progress bars)."""
    if "\r" not in line:
        return line
    parts = [part for part in line.split("\r") if part]
    return parts[-1] if parts else ""


class IssueLogView(QPlainTextEdit):
    """Read-only log that colours coded issue lines and filters them by severity."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setReadOnly(True)
        self._lines: list[tuple[str, str]] = []
        self._pending = ""
        self._visible = {category: True for category in CATEGORIES}
        self._formats = {}
        for category, colour in COLOURS.items():
            text_format = QTextCharFormat()
            text_format.setForeground(QColor(colour))
            if category == "error":
                text_format.setFontWeight(600)
            self._formats[category] = text_format

    # Text input -----------------------------------------------------------
    def append_output(self, text: str) -> None:
        """Add raw process output; complete lines are shown, partial ones buffered."""
        text = self._pending + text.replace("\r\n", "\n")
        *complete, self._pending = text.split("\n")
        for line in complete:
            self._add_line(_carriage_return(line))

    def flush(self) -> None:
        if self._pending:
            line, self._pending = _carriage_return(self._pending), ""
            self._add_line(line)

    def appendPlainText(self, text: str) -> None:  # noqa: N802 - Qt naming
        self.flush()
        for line in text.split("\n"):
            self._add_line(line)

    def clear(self) -> None:
        self._lines.clear()
        self._pending = ""
        super().clear()

    def _add_line(self, line: str) -> None:
        category = line_category(line)
        self._lines.append((category, line))
        if self._visible[category]:
            self._render(category, line)

    def _render(self, category: str, line: str) -> None:
        scrollbar = self.verticalScrollBar()
        at_bottom = scrollbar.value() >= scrollbar.maximum() - 2
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self.document().isEmpty():
            cursor.insertBlock()
        cursor.insertText(line, self._formats[category])
        if at_bottom:
            scrollbar.setValue(scrollbar.maximum())

    # Filtering ------------------------------------------------------------
    def set_category_visible(self, category: str, visible: bool) -> None:
        if self._visible.get(category) == visible:
            return
        self._visible[category] = visible
        super().clear()
        for line_category_, line in self._lines:
            if self._visible[line_category_]:
                self._render(line_category_, line)

    def is_category_visible(self, category: str) -> bool:
        return self._visible[category]

    def counts(self) -> dict[str, int]:
        result = {category: 0 for category in CATEGORIES}
        for category, _line in self._lines:
            result[category] += 1
        return result

    def full_text(self) -> str:
        """All log text, including lines hidden by the filters."""
        lines = [line for _category, line in self._lines]
        if self._pending:
            lines.append(_carriage_return(self._pending))
        return "\n".join(lines)


class SeverityFilterBar(QWidget):
    """Icon toggle buttons that show or hide log categories."""

    def __init__(self, log_view: IssueLogView, parent: QWidget | None = None):
        super().__init__(parent)
        self.log_view = log_view
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        icons = {
            "error": QStyle.StandardPixmap.SP_MessageBoxCritical,
            "warning": QStyle.StandardPixmap.SP_MessageBoxWarning,
            "info": QStyle.StandardPixmap.SP_MessageBoxInformation,
            "progress": QStyle.StandardPixmap.SP_FileDialogDetailedView,
        }
        self.buttons: dict[str, QToolButton] = {}
        for category in CATEGORIES:
            button = QToolButton()
            button.setObjectName("filterButton")
            button.setCheckable(True)
            button.setChecked(True)
            button.setIcon(self.style().standardIcon(icons[category]))
            button.setToolTip(CATEGORY_TOOLTIPS[category])
            button.setAccessibleName(CATEGORY_TOOLTIPS[category])
            button.toggled.connect(
                lambda checked, name=category: self.log_view.set_category_visible(name, checked)
            )
            layout.addWidget(button)
            self.buttons[category] = button


class FileSeparatorDelegate(QStyledItemDelegate):
    """Draws a thicker line above each file row and wraps long text onto several lines."""

    LINE_COLOUR = QColor("#4f747a")
    LINE_WIDTH = 2
    PADDING = 8

    def sizeHint(self, option, index):  # noqa: N802 - Qt naming
        size = super().sizeHint(option, index)
        view = self.parent()
        text = index.data(Qt.ItemDataRole.DisplayRole)
        if not text or view is None:
            return size
        width = view.columnWidth(index.column()) - self.PADDING
        if index.column() == 0:
            depth, parent = 1, index.parent()
            while parent.isValid():
                depth, parent = depth + 1, parent.parent()
            width -= view.indentation() * depth
        if width <= 0:
            return size
        rect = QFontMetrics(option.font).boundingRect(
            QRect(0, 0, width, 10_000), int(Qt.TextFlag.TextWordWrap), str(text))
        return QSize(size.width(), max(size.height(), rect.height() + 6))

    def paint(self, painter, option, index) -> None:
        super().paint(painter, option, index)
        if index.parent().isValid() or index.row() == 0:
            return
        painter.save()
        painter.setPen(QPen(self.LINE_COLOUR, self.LINE_WIDTH))
        y = option.rect.top() + self.LINE_WIDTH // 2
        painter.drawLine(option.rect.left(), y, option.rect.right(), y)
        painter.restore()


def sort_records(records) -> list[dict]:
    """Order issues by file name, then severity (errors first), then code."""
    return sorted(records, key=lambda r: (
        str(r.get("file", "")).lower(),
        issue_module.SEVERITY_ORDER.get(r.get("severity"), 3),
        str(r.get("code", "")),
    ))


class IssueSummaryDialog(QDialog):
    """Collapsible tree of a run's warnings and errors (``issues.json``), grouped by file."""

    COLUMNS = ("File / where", "Code", "Message", "What to do")
    SEVERITY_ICONS = {
        "error": QStyle.StandardPixmap.SP_MessageBoxCritical,
        "warning": QStyle.StandardPixmap.SP_MessageBoxWarning,
        "info": QStyle.StandardPixmap.SP_MessageBoxInformation,
    }

    def __init__(self, output_directory, runtime_root=None, parent: QWidget | None = None,
                 include_info: bool = False):
        super().__init__(parent)
        self.setWindowTitle("Analysis issues")
        self.setMinimumSize(900, 420)
        self.output_directory = Path(output_directory)
        self.runtime_root = Path(runtime_root) if runtime_root else None
        payload = issue_module.read_json(self.output_directory / ISSUES_FILENAME)
        records = payload.get("issues", [])
        if not include_info:
            records = [r for r in records if r.get("severity") != "info"]
        self.records = sort_records(records)
        summary = payload.get("summary", {}) or {}
        counts = summary.get("counts", {}) or {}
        statuses = summary.get("files", {}) or {}

        layout = QVBoxLayout(self)
        self.summary_label = QLabel(self._summary_text(counts))
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(len(self.COLUMNS))
        self.tree.setHeaderLabels(self.COLUMNS)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setWordWrap(True)
        self.tree.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.tree.setUniformRowHeights(False)
        self.tree.setItemDelegate(FileSeparatorDelegate(self.tree))
        self.file_items: dict[str, QTreeWidgetItem] = {}
        for record in self.records:
            name = str(record.get("file", "")) or "Run"
            parent_item = self.file_items.get(name)
            if parent_item is None:
                parent_item = QTreeWidgetItem(self.tree)
                parent_item.setFirstColumnSpanned(False)
                font = parent_item.font(0)
                font.setBold(True)
                for column in range(len(self.COLUMNS)):
                    parent_item.setFont(column, font)
                parent_item.setData(0, Qt.ItemDataRole.UserRole, None)
                self.file_items[name] = parent_item
            child = QTreeWidgetItem(parent_item, [
                str(record.get("location", "")) or "-",
                str(record.get("code", "")),
                str(record.get("message", "")),
                str(record.get("hint", "")),
            ])
            child.setData(0, Qt.ItemDataRole.UserRole, record)
            severity = record.get("severity", "")
            child.setForeground(1, QColor(COLOURS.get(severity, COLOURS["progress"])))
            if severity in self.SEVERITY_ICONS:
                child.setIcon(1, self.style().standardIcon(self.SEVERITY_ICONS[severity]))
            for column in range(len(self.COLUMNS)):
                child.setToolTip(column, child.text(column))
            # Combined issues list what they cover (e.g. one line per thickness map)
            for line in record.get("details") or []:
                detail = QTreeWidgetItem(child, ["", "", str(line), ""])
                detail.setToolTip(2, str(line))
                detail.setForeground(2, QColor(COLOURS["progress"]))
        for name, item in self.file_items.items():
            children = [item.child(i).data(0, Qt.ItemDataRole.UserRole) for i in range(item.childCount())]
            worst = min((issue_module.SEVERITY_ORDER.get(r.get("severity"), 3) for r in children), default=3)
            severity = {0: "error", 1: "warning", 2: "info"}.get(worst)
            status = STATUS_TEXT.get(statuses.get(name, ""), "")
            n_errors = sum(1 for r in children if r.get("severity") == "error")
            n_warnings = sum(1 for r in children if r.get("severity") == "warning")
            parts = [f"{n_errors} error(s)" if n_errors else "", f"{n_warnings} warning(s)" if n_warnings else ""]
            item.setText(0, name)
            item.setText(1, status)
            item.setText(2, ", ".join(p for p in parts if p))
            if severity in self.SEVERITY_ICONS:
                item.setIcon(0, self.style().standardIcon(self.SEVERITY_ICONS[severity]))
                item.setForeground(1, QColor(COLOURS[severity]))
        self.tree.expandToDepth(0)  # files open; per-map details stay folded
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        # Re-wrap long messages when columns change width
        header.sectionResized.connect(lambda *_: self.tree.doItemsLayout())
        layout.addWidget(self.tree, stretch=1)

        buttons = QHBoxLayout()
        self.expand_button = self._tool_button(QStyle.StandardPixmap.SP_ArrowDown,
                                               "Expand all files", self.tree.expandAll)
        self.collapse_button = self._tool_button(QStyle.StandardPixmap.SP_ArrowRight,
                                                 "Collapse all files", self.tree.collapseAll)
        self.debug_button = self._tool_button(QStyle.StandardPixmap.SP_FileIcon,
                                              "Open the technical details (debug log) for the selected issue",
                                              self.open_debug_log)
        self.debug_button.setEnabled(False)
        self.reference_button = self._tool_button(QStyle.StandardPixmap.SP_DialogHelpButton,
                                                  "Open the list of error codes and what they mean",
                                                  self.open_reference)
        self.reference_button.setEnabled(self._reference_path() is not None)
        self.folder_button = self._tool_button(
            QStyle.StandardPixmap.SP_DirOpenIcon, "Open the output folder",
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output_directory))))
        close_button = QPushButton("Close")
        close_button.setObjectName("secondaryButton")
        close_button.clicked.connect(self.accept)
        for widget in (self.expand_button, self.collapse_button, self.debug_button,
                       self.reference_button, self.folder_button):
            buttons.addWidget(widget)
        buttons.addStretch(1)
        buttons.addWidget(close_button)
        layout.addLayout(buttons)
        self.tree.itemSelectionChanged.connect(self._selection_changed)

    def _tool_button(self, icon, tooltip, slot) -> QToolButton:
        button = QToolButton()
        button.setIcon(self.style().standardIcon(icon))
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip)
        button.clicked.connect(slot)
        return button

    @staticmethod
    def _summary_text(counts: dict) -> str:
        if not counts:
            return "No issue summary is available for this output folder."
        return (
            f"{counts.get('files', 0)} file(s) analysed: {counts.get('ok', 0)} OK, "
            f"{counts.get('warnings', 0)} with warnings, {counts.get('failed', 0)} failed. "
            "Click a file to collapse or expand it; hover over a row to read it in full."
        )

    def _selected_record(self) -> dict | None:
        items = self.tree.selectedItems()
        if not items:
            return None
        return items[0].data(0, Qt.ItemDataRole.UserRole)

    def _debug_path(self, record: dict | None) -> Path | None:
        if not record or not record.get("debug_log"):
            return None
        path = Path(record["debug_log"])
        if not path.is_absolute():
            path = self.output_directory / path
        return path if path.is_file() else None

    def _selection_changed(self) -> None:
        self.debug_button.setEnabled(self._debug_path(self._selected_record()) is not None)

    def open_debug_log(self) -> None:
        path = self._debug_path(self._selected_record())
        if path is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _reference_path(self) -> Path | None:
        if self.runtime_root is None:
            return None
        path = self.runtime_root / CODE_REFERENCE
        return path if path.is_file() else None

    def open_reference(self) -> None:
        path = self._reference_path()
        if path is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def run_summary(output_directory) -> dict:
    """Counts from ``issues.json`` in ``output_directory`` (empty if missing)."""
    if not output_directory:
        return {}
    payload = issue_module.read_json(Path(str(output_directory)).expanduser() / ISSUES_FILENAME)
    return (payload.get("summary") or {}).get("counts", {}) or {}


def summary_message(counts: dict) -> str:
    if not counts:
        return ""
    parts = []
    if counts.get("failed"):
        parts.append(f"{counts['failed']} failed")
    if counts.get("warnings"):
        parts.append(f"{counts['warnings']} with warnings")
    if not parts:
        return f"All {counts.get('files', 0)} file(s) analysed without warnings."
    return f"{counts.get('files', 0)} file(s): " + ", ".join(parts) + "."
