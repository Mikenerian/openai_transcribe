import sys
from pathlib import Path
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QLabel, QPushButton, QTextEdit, QSplitter,
)
from PyQt6.QtCore import Qt

if getattr(sys, 'frozen', False):
    _ROOT = Path(sys._MEIPASS)
else:
    _ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gui.settings_panel import SettingsPanel
from gui.main_panel import MainPanel
from gui.result_panel import ResultPanel


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("音声文字起こし")
        self.resize(660, 820)

        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # ヘッダー
        header = QWidget()
        header.setStyleSheet("background-color: #2b2b2b;")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(16, 10, 12, 10)
        title = QLabel("音声文字起こし")
        title.setStyleSheet("color: white; font-size: 18px; font-weight: bold;")
        h_layout.addWidget(title)
        h_layout.addStretch()
        settings_btn = QPushButton("⚙ 設定")
        settings_btn.setFixedWidth(80)
        settings_btn.clicked.connect(self._open_settings)
        h_layout.addWidget(settings_btn)
        root_layout.addWidget(header)

        # スプリッター（上: 操作エリア、下: ログ+結果）
        splitter = QSplitter(Qt.Orientation.Vertical)

        # 上部: メインパネル
        self._main_panel = MainPanel(
            log_callback=self._append_log,
            result_callback=self._show_result,
        )
        splitter.addWidget(self._main_panel)

        # 下部: ログ + 結果
        bottom = QWidget()
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(8, 4, 8, 8)

        log_label = QLabel("<b>ログ</b>")
        bottom_layout.addWidget(log_label)
        self._log_box = QTextEdit()
        self._log_box.setReadOnly(True)
        self._log_box.setMaximumHeight(120)
        bottom_layout.addWidget(self._log_box)

        self._result_panel = ResultPanel()
        bottom_layout.addWidget(self._result_panel, stretch=1)

        splitter.addWidget(bottom)
        splitter.setSizes([320, 480])

        root_layout.addWidget(splitter)

    def _append_log(self, msg: str):
        self._log_box.append(f"> {msg}")

    def _show_result(self, text: str, output_folder: str):
        self._result_panel.set_text(text, output_folder)

    def _open_settings(self):
        dlg = SettingsPanel(self)
        dlg.exec()
