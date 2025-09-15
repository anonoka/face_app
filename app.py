"""
最小構成の顔認証アルバム Web アプリ (Flask)

起動方法
    pip install -r requirements.txt
    python app.py

http://127.0.0.1:5000 でアクセス
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime
from typing import Optional, Tuple

from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    url_for,
    current_app,
)
import numpy as np
import face_recognition

from models import (
    Photo,
    Person,
    add_photo_with_encoding,
    find_best_match,
    get_all_persons,
    get_person_with_photos,
    get_session,
    init_db_and_dirs,
    remove_photo,
)


# ---- Flask 設定 ----


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-key")
    # アップロード最大 5MB（目安）。複数ファイル時は合計に注意。
    app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_CONTENT_LENGTH", 5 * 1024 * 1024))
    # 顔一致の閾値（小さいほど厳しい）。
    app.config["FACE_MATCH_THRESHOLD"] = float(os.environ.get("FACE_MATCH_THRESHOLD", 0.6))

    # 初期化
    init_db_and_dirs()

    register_routes(app)
    return app


ALLOWED_EXTS = {".jpg", ".jpeg", ".png"}


def allowed_file(filename: str) -> bool:
    """許可拡張子の判定"""
    _, ext = os.path.splitext(filename.lower())
    return ext in ALLOWED_EXTS


def unique_filename(original_name: str) -> str:
    """日時+UUIDで一意ファイル名を生成"""
    _, ext = os.path.splitext(original_name)
    ext = ext.lower()
    if ext not in ALLOWED_EXTS:
        # デフォルトは .jpg にする
        ext = ".jpg"
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{ts}-{uuid.uuid4().hex}{ext}"


def save_to_uploads(file_storage) -> Tuple[str, str]:
    """アップロードファイルを static/uploads/YYYY-MM-DD/ に保存
    Returns:
        (abs_path, rel_path_from_static)
    """
    today = datetime.now().strftime("%Y-%m-%d")
    rel_dir = os.path.join("uploads", today)  # static/ からの相対ディレクトリ
    # Flaskアプリの static フォルダ直下に保存（実行CWDに依存しない）
    static_root = current_app.static_folder
    abs_dir = os.path.join(static_root, rel_dir)
    os.makedirs(abs_dir, exist_ok=True)

    fname = unique_filename(file_storage.filename or "upload.jpg")
    abs_path = os.path.join(abs_dir, fname)
    file_storage.save(abs_path)
    return abs_path, os.path.join(rel_dir, fname).replace("\\", "/")


# ---- ルーティング ----


def register_routes(app: Flask) -> None:
    @app.route("/")
    def index():
        """アルバム一覧。人物カードとアップロードUI"""
        session = get_session()
        try:
            persons = get_all_persons(session)
            # 写真件数を数えて 0 件の人物は除外
            items = [(p, c) for (p, c) in ((p, len(p.photos)) for p in persons) if c > 0]
        finally:
            session.close()
        return render_template("index.html", persons_items=items)

    @app.route("/album/<int:person_id>")
    def album(person_id: int):
        """個別アルバム画面"""
        session = get_session()
        try:
            person = get_person_with_photos(session, person_id)
            if person is None:
                flash("指定の人物が見つかりません", "danger")
                return redirect(url_for("index"))
            # セッション閉鎖前に photos を評価しておく
            photos = list(person.photos)
        finally:
            session.close()
        return render_template("album.html", person=person, photos=photos)

    @app.route("/photo/<int:photo_id>/delete", methods=["POST"])
    def photo_delete(photo_id: int):
        """写真1枚を削除するエンドポイント
        - DBのPhoto行を削除
        - サムネが削除対象なら、残りの最新写真に付け替え
        - 物理ファイル（static/配下）はアプリ側で削除
        """
        session = get_session()
        person_id_for_redirect = None  # 削除後に遷移する人物アルバムID
        removed_rel_path = None        # 物理削除対象の相対パス
        try:
            person, removed_rel_path = remove_photo(session, photo_id)
            if person:
                person_id_for_redirect = person.id
        finally:
            session.close()

        if removed_rel_path:
            # 物理ファイルを削除（存在しない場合は無視）
            abs_path = os.path.join(current_app.static_folder, removed_rel_path)
            try:
                if os.path.exists(abs_path):
                    os.remove(abs_path)
            except Exception:
                # 失敗しても致命的ではないため通知のみ
                flash("画像ファイルの削除に失敗しました（DBからは削除済み）", "warning")
            else:
                flash("画像を削除しました", "success")
        else:
            flash("対象の画像が見つかりません", "warning")

        if person_id_for_redirect:
            return redirect(url_for("album", person_id=person_id_for_redirect))
        return redirect(url_for("index"))

    @app.route("/person/rename", methods=["POST"])
    def person_rename():
        """人物名の更新（空欄も許容）"""
        person_id = request.form.get("person_id", type=int)
        name = (request.form.get("name") or "").strip()
        if not person_id:
            flash("人物IDが不正です", "danger")
            return redirect(url_for("index"))

        session = get_session()
        try:
            person = session.get(Person, person_id)
            if not person:
                flash("対象の人物が見つかりません", "danger")
                return redirect(url_for("index"))
            person.name = name
            session.commit()
            flash("人物名を更新しました", "success")
        finally:
            session.close()
        return redirect(url_for("index"))

    @app.route("/upload", methods=["POST"])
    def upload():
        """画像アップロードと顔照合"""
        files = request.files.getlist("photos")
        if not files:
            flash("ファイルが選択されていません", "warning")
            return redirect(url_for("index"))

        threshold = float(app.config.get("FACE_MATCH_THRESHOLD", 0.6))

        saved = 0
        skipped = 0
        warned = 0

        session = get_session()
        try:
            for fs in files:
                if not fs or not fs.filename:
                    skipped += 1
                    continue
                if not allowed_file(fs.filename):
                    warned += 1
                    flash(f"不正な拡張子のためスキップ: {fs.filename}", "warning")
                    continue

                # 保存先の絶対/相対パスを取得
                abs_path, rel_path = save_to_uploads(fs)

                # 顔検出・エンコーディング
                try:
                    image = face_recognition.load_image_file(abs_path)
                    encs = face_recognition.face_encodings(
                        image,
                        known_face_locations=face_recognition.face_locations(image, model="hog"),
                    )
                except Exception:
                    encs = []

                chosen_person: Optional[Person] = None
                chosen_enc: Optional[np.ndarray] = None

                if encs:
                    # 複数の顔があっても、最も近い1人にだけ紐づけ（最小構成）
                    best_person = None
                    best_enc = None
                    for enc in encs:
                        person = find_best_match(session, np.array(enc, dtype=np.float32), threshold=threshold)
                        if person is not None:
                            best_person = person
                            best_enc = np.array(enc, dtype=np.float32)
                            break
                    if best_person is not None:
                        chosen_person = best_person
                        chosen_enc = best_enc
                    else:
                        # どれもマッチしなければ最初のエンコーディングで unknown を作成
                        chosen_enc = np.array(encs[0], dtype=np.float32)
                else:
                    # 顔が見つからない
                    warned += 1
                    flash(f"顔が検出できませんでした: {os.path.basename(abs_path)}", "warning")

                # 保存（人物は既知 or unknown 新規）
                add_photo_with_encoding(
                    session,
                    file_rel_path=rel_path,
                    encoding_vec=chosen_enc,
                    person=chosen_person,
                )
                saved += 1

            if saved:
                flash(f"{saved}件の画像を登録しました", "success")
            if warned and not saved:
                # すべて警告のみのケース
                flash("アップロードは完了しました（警告あり）", "warning")
        finally:
            session.close()

        return redirect(url_for("index"))


app = create_app()


if __name__ == "__main__":
    # Flask dev サーバー
    app.run(host="127.0.0.1", port=5000, debug=True)
