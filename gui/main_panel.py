import os
import sys
from pathlib import Path
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QCheckBox, QProgressBar,
    QFileDialog, QScrollArea, QFrame,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QDragEnterEvent, QDropEvent

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config_store
from gui.worker import TranscribeWorker

SUPPORTED_EXT = {".mp3", ".m4a", ".wav"}


class DropArea(QLabel):
    """ドラッグアンドドロップを受け付けるエリア"""

    def __init__(self, on_files_dropped, parent=None):
        super().__init__(parent)
        self._callback = on_files_dropped
        self.setText("ここに音声ファイルをドロップ\n.mp3 / .m4a / .wav\n\nまたはクリックしてファイルを選択")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setAcceptDrops(True)
        self.setMinimumHeight(110)
        self.setStyleSheet(
            "QLabel { border: 2px dashed #888; border-radius: 8px; "
            "color: #888; font-size: 14px; padding: 16px; }"
            "QLabel:hover { border-color: #4a9eff; color: #4a9eff; }"
        )
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "音声ファイルを選択",
            "",
            "音声ファイル (*.mp3 *.m4a *.wav)",
        )
        if paths:
            self._callback(paths)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        paths = [u.toLocalFile() for u in urls]
        self._callback(paths)
        event.acceptProposedAction()


class MainPanel(QWidget):
    def __init__(self, log_callback, result_callback, parent=None):
        super().__init__(parent)
        self._log_cb = log_callback
        self._result_cb = result_callback
        self._files: list[str] = []
        self._worker = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 4)

        # DnD エリア
        self._drop_area = DropArea(self._on_files_received)
        layout.addWidget(self._drop_area)

        # ファイルリスト
        self._file_list_area = QScrollArea()
        self._file_list_area.setWidgetResizable(True)
        self._file_list_area.setMaximumHeight(100)
        self._file_list_area.setFrameShape(QFrame.Shape.NoFrame)
        self._file_list_widget = QWidget()
        self._file_list_layout = QVBoxLayout(self._file_list_widget)
        self._file_list_layout.setContentsMargins(0, 0, 0, 0)
        self._file_list_layout.addStretch()
        self._file_list_area.setWidget(self._file_list_widget)
        layout.addWidget(self._file_list_area)

        # コントロール行
        ctrl = QHBoxLayout()
        self._summary_cb = QCheckBox("要約モード")
        ctrl.addWidget(self._summary_cb)
        ctrl.addStretch()
        self._run_btn = QPushButton("▶ 処理開始")
        self._run_btn.setFixedWidth(120)
        self._run_btn.clicked.connect(self._start)
        ctrl.addWidget(self._run_btn)
        layout.addLayout(ctrl)

        # プログレスバー
        self._progress_label = QLabel("")
        layout.addWidget(self._progress_label)
        self._progressbar = QProgressBar()
        self._progressbar.setRange(0, 100)
        self._progressbar.setValue(0)
        layout.addWidget(self._progressbar)

    def _on_files_received(self, paths: list[str]):
        added = 0
        for p in paths:
            ext = os.path.splitext(p)[1].lower()
            if ext in SUPPORTED_EXT:
                if p not in self._files:
                    self._files.append(p)
                    added += 1
            else:
                self._log_cb(f"非対応ファイルをスキップ: {os.path.basename(p)}")
        if added:
            self._refresh_file_list()

    def _refresh_file_list(self):
        # ストレッチ以外を削除
        while self._file_list_layout.count() > 1:
            item = self._file_list_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        for path in self._files:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            size_mb = os.path.getsize(path) / 1024 / 1024
            label = QLabel(f"{os.path.basename(path)}  ({size_mb:.1f} MB)")
            row_layout.addWidget(label)
            row_layout.addStretch()
            remove_btn = QPushButton("×")
            remove_btn.setFixedWidth(28)
            remove_btn.clicked.connect(lambda _, p=path: self._remove_file(p))
            row_layout.addWidget(remove_btn)
            self._file_list_layout.insertWidget(
                self._file_list_layout.count() - 1, row
            )

    def _remove_file(self, path: str):
        if path in self._files:
            self._files.remove(path)
            self._refresh_file_list()

    def _start(self):
        if not self._files:
            self._log_cb("音声ファイルをドロップまたは選択してください")
            return

        settings = config_store.load()
        api_key = settings.get("api_key", "")
        if not api_key or not api_key.startswith("sk-"):
            self._log_cb("APIキーが設定されていません。⚙ 設定から入力してください。")
            return

        self._run_btn.setEnabled(False)
        self._progressbar.setValue(0)

        self._worker = TranscribeWorker(
            file_paths=list(self._files),
            api_key=api_key,
            transcribe_model=settings.get("transcribe_model", "gpt-4o-mini-transcribe"),
            summary_model=settings.get("summary_model", "gpt-4-turbo"),
            summary_enabled=self._summary_cb.isChecked(),
        )
        self._worker.log_signal.connect(self._log_cb)
        self._worker.progress_signal.connect(self._on_progress)
        self._worker.done_signal.connect(self._on_done)
        self._worker.error_signal.connect(self._on_error)
        self._worker.start()

    def _on_progress(self, value: float):
        self._progressbar.setValue(int(value * 100))
        self._progress_label.setText(f"処理中... {int(value * 100)}%")

    def _on_done(self, text: str, output_folder: str):
        self._progress_label.setText("完了")
        self._run_btn.setEnabled(True)
        self._result_cb(text, output_folder)

    def _on_error(self, msg: str):
        self._log_cb(f"エラー: {msg}")
        self._progress_label.setText("エラーが発生しました")
        self._run_btn.setEnabled(True)
