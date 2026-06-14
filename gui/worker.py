import os
import sys
import shutil
import tempfile
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal
from openai import OpenAI

if getattr(sys, 'frozen', False):
    _PROJECT_ROOT = Path(sys._MEIPASS)
else:
    _PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import main as transcribe_module
import summarize as summarize_module


class TranscribeWorker(QThread):
    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(float)
    done_signal = pyqtSignal(str, str)   # (result_text, output_folder)
    error_signal = pyqtSignal(str)

    def __init__(
        self,
        file_paths: list,
        api_key: str,
        transcribe_model: str,
        summary_model: str,
        summary_enabled: bool,
    ):
        super().__init__()
        self.file_paths = file_paths
        self.api_key = api_key
        self.transcribe_model = transcribe_model
        self.summary_model = summary_model
        self.summary_enabled = summary_enabled

    def run(self):
        temp_dir = None
        output_folder = ""
        try:
            client = OpenAI(api_key=self.api_key)
            all_results = []

            for file_path in self.file_paths:
                audio_path = Path(file_path)
                output_folder = str(audio_path.parent)
                stem = audio_path.stem

                self.log_signal.emit(f"処理開始: {audio_path.name}")
                self.progress_signal.emit(0.0)

                temp_dir = tempfile.mkdtemp(prefix="whisper_gui_")
                input_dir = os.path.join(temp_dir, "input")
                conv_dir = os.path.join(temp_dir, "converted")
                out_dir = os.path.join(temp_dir, "output")
                for d in [input_dir, conv_dir, out_dir]:
                    os.makedirs(d, exist_ok=True)

                shutil.copy2(file_path, os.path.join(input_dir, audio_path.name))

                # transcribe_module のグローバル config を上書き
                transcribe_module.config.input_dir = input_dir
                transcribe_module.config.conv_dir = conv_dir
                transcribe_module.config.output_dir = out_dir

                self.log_signal.emit("音声ファイルを分割中...")
                if not transcribe_module.load_and_split_audio(
                    os.path.join(input_dir, audio_path.name)
                ):
                    self.error_signal.emit(f"音声分割に失敗: {audio_path.name}")
                    return
                self.progress_signal.emit(0.2)

                segments = transcribe_module.list_segmented_audio(conv_dir)
                total = len(segments)
                self.log_signal.emit(f"文字起こし開始: {total} セグメント")

                for i, seg_name in enumerate(segments):
                    txt_path = os.path.join(conv_dir, f"{Path(seg_name).stem}.txt")
                    if os.path.exists(txt_path):
                        self.log_signal.emit(f"スキップ (既存): {seg_name}")
                    else:
                        # transcribe_module の config にモデルを反映
                        txt = self._transcribe_segment(client, conv_dir, seg_name)
                        if txt:
                            transcribe_module.save_transcript(conv_dir, seg_name, txt)
                            self.log_signal.emit(f"完了: {seg_name}")
                        else:
                            self.log_signal.emit(f"失敗: {seg_name}")
                    self.progress_signal.emit(0.2 + 0.5 * (i + 1) / total)

                self.log_signal.emit("テキストを結合中...")
                transcribe_module.combine_text_files_efficient(conv_dir, out_dir)
                self.progress_signal.emit(0.75)

                combined_path = os.path.join(out_dir, f"{stem}.txt")
                if not os.path.exists(combined_path):
                    self.error_signal.emit("テキスト結合ファイルが見つかりません")
                    return

                transcript_text = Path(combined_path).read_text(encoding="utf-8")

                dest_txt = os.path.join(output_folder, f"{stem}.txt")
                shutil.copy2(combined_path, dest_txt)
                self.log_signal.emit(f"保存完了: {dest_txt}")

                result_text = transcript_text

                if self.summary_enabled:
                    self.log_signal.emit("要約を生成中...")
                    summarize_module.config.model = self.summary_model
                    summary = summarize_module.summarize_text_with_retry(
                        client, transcript_text, audio_path.name
                    )
                    if summary:
                        dest_summary = os.path.join(output_folder, f"{stem}_summary.txt")
                        summarize_module.write_text_file_safe(dest_summary, summary)
                        self.log_signal.emit(f"要約保存完了: {dest_summary}")
                        result_text = f"【文字起こし】\n{transcript_text}\n\n【要約】\n{summary}"
                    else:
                        self.log_signal.emit("要約の生成に失敗しました")

                self.progress_signal.emit(1.0)
                all_results.append(result_text)

                shutil.rmtree(temp_dir, ignore_errors=True)
                temp_dir = None

            combined_result = "\n\n---\n\n".join(all_results)
            self.done_signal.emit(combined_result, output_folder)

        except Exception as e:
            self.error_signal.emit(f"予期しないエラー: {e}")
        finally:
            if temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)

    def _transcribe_segment(self, client, conv_dir: str, seg_name: str):
        file_path = os.path.join(conv_dir, seg_name)
        try:
            with open(file_path, "rb") as f:
                transcript = client.audio.transcriptions.create(
                    model=self.transcribe_model,
                    file=f,
                )
            return transcript.text
        except Exception as e:
            self.log_signal.emit(f"API エラー: {e}")
            return None
