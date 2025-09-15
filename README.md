# 顔認証アルバム Web アプリ (Flask 最小構成)

Python 3.11+ / Flask / face_recognition / SQLite を用いた最小構成の顔認証アルバムです。
`python app.py` で起動し、http://127.0.0.1:5000 にアクセスします。

## セットアップ

1. 依存関係のインストール

```
python -m venv .venv
. .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2. 起動

```
python app.py
```

初回起動時に SQLite DB (`app.db`) と `static/uploads/` ディレクトリが自動作成されます。

## 使い方

- 画面右上「画像アップロード」から JPEG/PNG を複数選択してアップロードします（サイズ上限 5MB／枚）。
- 顔を検出し、既知人物に最も近いエンコーディング（閾値デフォルト 0.6）にマッチした場合はその人物に紐づきます。
- マッチしない場合は `unknown-<連番>` の新規人物として登録されます。
- トップの人物カードの「名前変更」フォームで `unknown-*` を任意の名前に変更できます。
  - 一度名前を付けると、その人物に紐づいた顔エンコーディングが「既知」となり、以後のアップロードで自動分類されます。
- カードの「アルバムを見る」から、人物ごとの写真一覧を確認できます。

### unknown の扱い

- マッチしなかった画像は、最小構成では「画像ごと」に `unknown-<連番>` として新しい人物を作成します（自動クラスタリングは行いません）。
- 同一人物の画像が複数ある場合でも、最初は複数の `unknown-*` ができる可能性があります。該当する `unknown-*` を名前変更すると以後はその人物として分類されます。

### 閾値の調整方法（既定: 0.6）

- 環境変数 `FACE_MATCH_THRESHOLD` を変更して起動してください（数値を小さくすると厳密に、大きくすると緩くなります）。

例: やや緩める場合

```
FACE_MATCH_THRESHOLD=0.62 python app.py
```

Windows PowerShell:

```
$env:FACE_MATCH_THRESHOLD=0.62; python app.py
```

### 画像サイズ制限

- `MAX_CONTENT_LENGTH` でアップロードサイズ上限を設定しています（デフォルト 5MB）。
- 必要に応じて環境変数で変更可能です。

### 代表サムネ

- 各人物に最初に紐づいた写真をサムネイルとして表示します。

## データモデル概要

- persons(id, name, thumbnail_path, created_at)
- encodings(id, person_id, encoding_json, created_at)
- photos(id, person_id, file_path, created_at)

エンコーディングは 128 次元ベクトルを JSON 配列として保存しています。

## トラブルシュート（face_recognition / dlib）

`face_recognition` は内部で `dlib` を使用します。環境によっては dlib のビルドが難しい場合があります。

- 可能であれば Python のバージョンに合った事前ビルド済みホイールを利用してください。
- Windows の場合、Visual Studio Build Tools と CMake が必要になることがあります。
- 代替として Anaconda/Miniconda で `conda install -c conda-forge dlib` を先に導入し、その後 `pip install face_recognition` を実行するとスムーズな場合があります。
- 実行時に CUDA/GPU は不要です（本アプリは HOG モデルを使用）。

## 構成

```
.
├── app.py                 # Flaskアプリ・ルーティング・アップロード/照合
├── models.py              # SQLAlchemyモデル/DBユーティリティ
├── requirements.txt
├── README.md
├── static/
│   └── uploads/           # 画像保存先（起動時に自動作成）
└── templates/
    ├── layout.html        # 共通レイアウト（Bootstrap・フラッシュ表示）
    ├── index.html         # アルバム一覧（アップロード/リネームUI）
    └── album.html         # 個別アルバム
```

## セキュリティ/プライバシ（最小）

- 画像はローカル `static/uploads/` のみ保存。
- 顔ベクトルは DB に保存しますが、外部送信は行いません。
- CSRF は最小構成のため未導入（導入する場合は Flask-WTF を検討）。

## DB 操作（ターミナル）

バックアップ推奨（重要）:

```
copy app.db app.backup.db  # PowerShell / cmd
```

件数の確認（PowerShell / Windows）:

```
python -c "import sqlite3; c=sqlite3.connect('face_app/app.db'); cur=c.cursor();\
print('persons',cur.execute('select count(*) from persons').fetchone()[0]);\
print('encodings',cur.execute('select count(*) from encodings').fetchone()[0]);\
print('photos',cur.execute('select count(*) from photos').fetchone()[0])"
```

人物一覧の表示（id と名前）:

```
python -c "import sqlite3; c=sqlite3.connect('face_app/app.db');\
print(c.execute('select id,name from persons order by id').fetchall())"
```

人物名の変更（id=3 を Taro に変更）:

```
python -c "import sqlite3; c=sqlite3.connect('face_app/app.db');\
c.execute(\"update persons set name='Taro' where id=3\"); c.commit(); print('OK')"
```

写真行の削除（id=10 の Photo を DB から削除）:

```
python -c "import sqlite3; c=sqlite3.connect('face_app/app.db');\
c.execute('delete from photos where id=10'); c.commit(); print('OK')"
```

対応する画像ファイルの手動削除（上の削除ではファイルは残るため）:

```
Remove-Item -Force .\face_app\static\uploads\YYYY-MM-DD\ファイル名.jpg  # PowerShell
```

備考:

- 本アプリでは UI から「写真削除」が可能です（アルバム画面の削除ボタン）。
- 直接 SQL を実行する場合は、アプリ停止中に行うと安全です。
- SQLite3 CLI がある環境では `sqlite3 face_app/app.db` で対話実行も可能です。
