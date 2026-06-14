import subprocess
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QTextEdit,
)
from PyQt6.QtGui import QGuiApplication


class ResultPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._output_folder = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 8)

        header = QHBoxLayout()
        header.addWidget(QLabel("<b>結果テキスト</b>"))
        header.addStretch()

        open_btn = QPushButton("📁 保存先を開く")
        open_btn.clicked.connect(self._open_folder)
        header.addWidget(open_btn)

        copy_btn = QPushButton("コピー")
        copy_btn.clicked.connect(self._copy)
        header.addWidget(copy_btn)

        layout.addLayout(header)

        self._text_edit = QTextEdit()
        self._text_edit.setReadOnly(True)
        self._text_edit.setPlaceholderText("ここに文字起こし結果が表示されます")
        layout.addWidget(self._text_edit)

    def set_text(self, text: str, output_folder: str = None):
        self._output_folder = output_folder
        self._text_edit.setPlainText(text)

    def clear(self):
        self._output_folder = None
        self._text_edit.clear()

    def _copy(self):
        QGuiApplication.clipboard().setText(self._text_edit.toPlainText())

    def _open_folder(self):
        if self._output_folder:
            subprocess.run(["open", self._output_folder])
