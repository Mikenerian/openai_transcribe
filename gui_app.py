import sys
from pathlib import Path

# PyInstaller .app 内では sys._MEIPASS が展開先ディレクトリを指す
if getattr(sys, 'frozen', False):
    _ROOT = Path(sys._MEIPASS)
else:
    _ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from PyQt6.QtWidgets import QApplication
from gui.app import MainWindow

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("音声文字起こし")
    window = MainWindow()
    window.show()
    window.raise_()
    window.activateWindow()
    sys.exit(app.exec())
