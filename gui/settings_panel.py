import sys
from pathlib import Path
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QLineEdit, QComboBox, QPushButton, QFormLayout,
)
from PyQt6.QtCore import Qt

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config_store

TRANSCRIBE_MODELS = ["gpt-4o-mini-transcribe", "gpt-4o-transcribe"]
SUMMARY_MODELS = ["gpt-4-turbo", "gpt-4o-mini"]


class SettingsPanel(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("設定")
        self.setFixedSize(460, 220)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)

        settings = config_store.load()

        layout = QVBoxLayout(self)
        form = QFormLayout()

        # API キー
        key_row = QHBoxLayout()
        self._key_edit = QLineEdit(settings.get("api_key", ""))
        self._key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._key_edit.setPlaceholderText("sk-...")
        toggle_btn = QPushButton("表示")
        toggle_btn.setFixedWidth(60)
        toggle_btn.clicked.connect(self._toggle_key)
        self._toggle_btn = toggle_btn
        key_row.addWidget(self._key_edit)
        key_row.addWidget(toggle_btn)
        form.addRow("OpenAI API キー:", key_row)

        # 文字起こしモデル
        self._transcribe_combo = QComboBox()
        self._transcribe_combo.addItems(TRANSCRIBE_MODELS)
        current_t = settings.get("transcribe_model", TRANSCRIBE_MODELS[0])
        if current_t in TRANSCRIBE_MODELS:
            self._transcribe_combo.setCurrentText(current_t)
        form.addRow("文字起こしモデル:", self._transcribe_combo)

        # 要約モデル
        self._summary_combo = QComboBox()
        self._summary_combo.addItems(SUMMARY_MODELS)
        current_s = settings.get("summary_model", SUMMARY_MODELS[0])
        if current_s in SUMMARY_MODELS:
            self._summary_combo.setCurrentText(current_s)
        form.addRow("要約モデル:", self._summary_combo)

        layout.addLayout(form)

        save_btn = QPushButton("保存")
        save_btn.clicked.connect(self._save)
        layout.addWidget(save_btn)

    def _toggle_key(self):
        if self._key_edit.echoMode() == QLineEdit.EchoMode.Password:
            self._key_edit.setEchoMode(QLineEdit.EchoMode.Normal)
            self._toggle_btn.setText("隠す")
        else:
            self._key_edit.setEchoMode(QLineEdit.EchoMode.Password)
            self._toggle_btn.setText("表示")

    def _save(self):
        config_store.save({
            "api_key": self._key_edit.text().strip(),
            "transcribe_model": self._transcribe_combo.currentText(),
            "summary_model": self._summary_combo.currentText(),
        })
        self.accept()
