# 医療QAチャット

[sarashina2.2-0.5b-medqa-ja](https://huggingface.co/hayato-kitano/sarashina2.2-0.5b-medqa-ja) を使い、登録した6つの文書だけを根拠に答える Streamlit アプリです。

> 技術検証用です。診断・処方・治療の判断には使えません。

## 公開する

1. GitHub に新しいリポジトリを作り、このフォルダーの中身をすべて入れる（`app.py` が一番上に来るようにする）
2. [Streamlit Community Cloud](https://share.streamlit.io/) で「Create app」を選び、リポジトリと `app.py` を指定する
3. 公開後、質問の例を1つ押す。初回だけ、モデルのダウンロード（約1.6GB）と変換に数分かかる

APIキーなどの設定は不要です。

## 手元のPCで動かす

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 仕組み

1. 質問に近い見出しを、6文書から3つまで探す（文字の一致、BM25）
2. 質問の重要な語が文書に十分含まれなければ、モデルを使わずに回答を保留する
3. medqa-ja が、渡された文書だけをもとに `[1]` などの番号つきで答える

公開環境のメモリに収めるため、初回にモデルを int8 形式へ変換し、約1.6GBから約0.8GBに減らします。

| ファイル | 役割 |
|---|---|
| `pages/chat.py` | チャット画面 |
| `pages/evaluation.py` | 評価結果のページ |
| `medqa/search.py` | 文書の検索と保留の判定（`MIN_COVERAGE` を上げると保留が増える） |
| `medqa/model.py` | モデルの準備と回答生成 |
| `medqa/convert.py` | int8 への変換 |
| `docs/` | 根拠の文書（検証用に作成したもの） |
| `tests/` | テスト（`pip install pytest` のあと `python -m pytest`） |

Hugging Face のモデルを更新したら、`medqa/model.py` の `REVISION` も新しいコミットIDに変えてください。
