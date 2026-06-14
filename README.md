# 音声文字起こし GUI アプリ

**「安価に文字起こし（音声テキスト化）を実現する方法」**

note: [【ライター必見！】ChatGPTを生み出したOpenAIは音声文字起こしも超高性能だったので使い方をまとめる - Whisper APIについて｜おがくずにゃんこ](https://note.com/mikenerian/n/n3a43ada3a792)

※以降の説明にはClaudeを活用しています。

音声ファイルをドラッグアンドドロップするだけでテキスト化・要約まで行えるデスクトップアプリです。OpenAI の `gpt-4o-mini-transcribe` と `gpt-4-turbo` を活用し、コマンドライン不要で非エンジニアでも使えます。

> CLIで使いたい場合は [main ブランチ](../../tree/main) をご参照ください。

## 機能

- **ドラッグアンドドロップ**: 音声ファイルをウィンドウにドロップするだけで処理開始
- **文字起こし**: OpenAI `gpt-4o-mini-transcribe` による高精度な音声認識
- **要約モード**: GPT-4 による要約を ON/OFF で切り替え可能
- **設定の永続化**: APIキー・モデル設定をアプリ内に保存（リポジトリには含まれません）
- **結果の保存**: 文字起こし結果は音声ファイルと同じフォルダに `.txt` で保存

## 対応形式

- **入力**: MP3, M4A, WAV
- **出力**: UTF-8 テキストファイル

## 前提条件

1. **OpenAI API キー**
   - [OpenAI Platform](https://platform.openai.com/api-keys) でアカウント作成・API キー取得
   - ※事前に残高を確認ください

2. **ffmpeg**
   ```bash
   brew install ffmpeg
   ```

3. **Python 3.10+**

## セットアップ

```bash
git clone https://github.com/Mikenerian/openai_transcribe.git
cd openai_transcribe
git checkout app

python -m venv env
source env/bin/activate

pip install -r requirements.txt
```

## 起動方法

```bash
source env/bin/activate
python gui_app.py
```

## 使い方

1. **初回起動時**: 右上の「⚙ 設定」から OpenAI API キーを入力して保存
2. **音声ファイルをドロップ**（またはエリアをクリックしてファイルを選択）
3. 必要に応じて「要約モード」をチェック
4. 「▶ 処理開始」をクリック
5. 完了後、結果テキストが表示され、音声ファイルと同じフォルダに `.txt` が保存される

## ディレクトリ構造

```
openai_transcribe/
├── gui_app.py        # アプリ起動エントリポイント
├── config_store.py   # 設定の永続化（~/.config/whisper_gui/）
├── gui/
│   ├── app.py        # メインウィンドウ
│   ├── main_panel.py # DnD エリア・コントロール
│   ├── settings_panel.py # 設定ダイアログ
│   ├── result_panel.py   # 結果テキスト表示
│   └── worker.py     # バックグラウンド処理スレッド
├── main.py           # 文字起こしコアロジック（GUI から利用）
├── summarize.py      # 要約コアロジック（GUI から利用）
└── requirements.txt
```

## .app としてビルド（配布用）

macOS アプリとしてパッケージ化し、ダブルクリックで起動できる形式にできます。

```bash
source env/bin/activate
pyinstaller --windowed --name "音声文字起こし" \
  --add-data "main.py:." \
  --add-data "summarize.py:." \
  --add-data "config_store.py:." \
  --add-data "gui:gui" \
  gui_app.py
```

ビルド完了後、`dist/音声文字起こし.app` を相手に渡すだけで使えます。

## トラブルシューティング

**APIキーエラー**
→ 「⚙ 設定」から正しい API キー（`sk-` で始まる）を入力してください

**ffmpeg が見つからない**
→ `brew install ffmpeg` を実行してください

**レート制限エラー**
→ 自動的にリトライされます。しばらく待つか API プランを確認してください

## ライセンス

MIT License

## 貢献

pull request、issueは歓迎しますが、肝心の管理者の実力はClaude Code頼みです。

## 注意事項

- 本リポジトリが提供する機能によるアウトプットは個人利用の範囲で使用してください
- API 使用量に注意し、定期的に利用状況を確認してください
- 機密情報を含む音声の処理時は、OpenAI のデータ利用ポリシーを確認してください
