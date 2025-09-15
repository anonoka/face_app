"""
SQLite/SQLAlchemy モデルとユーティリティ

- Person: 人物
- Encoding: 顔エンコーディング（JSON化した128次元ベクトル）
- Photo: 写真

最小構成のため、セッション管理は簡易実装。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, List, Optional, Sequence, Tuple
from PIL import Image, ImageOps, ImageFile

import json
import os

import numpy as np
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker


# ---- SQLAlchemy Base / Engine ----


class Base(DeclarativeBase):
    pass


DB_PATH = os.environ.get("APP_DB_PATH", "sqlite:///app.db")  # SQLite の接続文字列（環境変数で切替可）
engine = create_engine(DB_PATH, echo=False, future=True)      # DB 接続エンジン
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)  # セッションファクトリ


# ---- Models ----


class Person(Base):
    """人物モデル。"""

    __tablename__ = "persons"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    thumbnail_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    encodings: Mapped[List["Encoding"]] = relationship("Encoding", back_populates="person", cascade="all, delete-orphan")
    photos: Mapped[List["Photo"]] = relationship("Photo", back_populates="person", cascade="all, delete-orphan")


class Encoding(Base):
    """顔エンコーディング。JSON文字列で保存（128次元）。"""

    __tablename__ = "encodings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    person_id: Mapped[int] = mapped_column(ForeignKey("persons.id"), index=True)
    encoding_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    person: Mapped[Person] = relationship("Person", back_populates="encodings")

    # 便利アクセサ
    def to_vector(self) -> np.ndarray:
        return np.array(json.loads(self.encoding_json), dtype=np.float32)

    @staticmethod
    def from_vector(vec: np.ndarray) -> "Encoding":
        return Encoding(encoding_json=json.dumps([float(x) for x in vec.tolist()]))


class Photo(Base):
    """写真ファイル。static/ からの相対パスを file_path に保存。"""

    __tablename__ = "photos"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    person_id: Mapped[int] = mapped_column(ForeignKey("persons.id"), index=True)
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    person: Mapped[Person] = relationship("Person", back_populates="photos")


# ---- DB Init ----


def init_db_and_dirs() -> None:
    """DBテーブル作成とアップロード先ディレクトリの用意。"""
    Base.metadata.create_all(engine)
    uploads_dir = os.path.join("static", "uploads")
    os.makedirs(uploads_dir, exist_ok=True)


# ---- Helpers ----


def get_session() -> Session:
    return SessionLocal()


def next_unknown_name(session: Session) -> str:
    """unknown-<連番> の次の名前を返す。

    連番の採番は簡易に unknown-% の件数+1 とする。
    """
    count = session.scalar(
        select(func.count()).select_from(Person).where(Person.name.like("unknown-%"))
    ) or 0  # 既存の unknown-* 件数（次の採番のため）
    return f"unknown-{count + 1}"


def get_all_persons(session: Session) -> List[Person]:
    """人物一覧（新しい順）。"""
    return list(session.scalars(select(Person).order_by(Person.created_at.desc())))


def get_person_with_photos(session: Session, person_id: int) -> Optional[Person]:
    """人物と写真を取得。"""
    return session.get(Person, person_id)


def get_known_encodings(session: Session) -> List[Tuple[int, np.ndarray]]:
    """(person_id, ベクトル) のリストを返す。"""
    rows = list(session.scalars(select(Encoding)))
    return [(e.person_id, e.to_vector()) for e in rows]


def find_best_match(session: Session, query_vec: np.ndarray, threshold: float = 0.6) -> Optional[Person]:
    """最も距離が近い人物を返す。閾値以上なら None。

    距離: ユークリッド距離
    """
    known = get_known_encodings(session)
    if not known:
        return None

    # ベクトル化計算
    ids = [pid for pid, _ in known]
    mat = np.stack([vec for _, vec in known], axis=0)  # (N, 128)
    diff = mat - query_vec[None, :]
    dists = np.sqrt(np.sum(diff * diff, axis=1))  # (N,)

    idx = int(np.argmin(dists))
    if float(dists[idx]) < float(threshold):
        person_id = ids[idx]
        return session.get(Person, person_id)
    return None


def ensure_thumbnail(person: Person, new_photo_rel_path: str) -> None:
    """代表サムネ未設定ならセット。"""
    if not person.thumbnail_path:
        person.thumbnail_path = new_photo_rel_path


def add_photo_with_encoding(
    session: Session,
    *,
    file_rel_path: str,
    encoding_vec: Optional[np.ndarray],
    person: Optional[Person] = None,
) -> Person:
    """写真とエンコーディングを保存。

    - person が None の場合は unknown-<n> で新規人物を作成
    - encoding_vec があれば Encoding を追加
    - 代表サムネ未設定なら今回の写真を設定
    """
    if person is None:
        # 既定では unknown-* を付けず、空欄の名前で作成する
        person = Person(name="")
        session.add(person)
        session.flush()  # id 採番

    if encoding_vec is not None:
        enc = Encoding.from_vector(encoding_vec)
        enc.person_id = person.id
        session.add(enc)

    photo = Photo(person_id=person.id, file_path=file_rel_path)
    session.add(photo)

    ensure_thumbnail(person, file_rel_path)

    session.commit()
    return person


# ここから写真削除に関する補助関数を追加
def choose_new_thumbnail(session: Session, person: Person) -> None:
    """人物に写真が残っていれば最新の写真をサムネに設定する

    写真が0件の場合は thumbnail_path を None にする。
    単純なロジック（新しい=created_atが最大）で選ぶ。
    """
    new_photo = session.scalars(
        select(Photo).where(Photo.person_id == person.id).order_by(Photo.created_at.desc())
    ).first()
    person.thumbnail_path = new_photo.file_path if new_photo else None


def remove_photo(session: Session, photo_id: int) -> Tuple[Optional[Person], Optional[str]]:
    """写真レコードを削除し、必要に応じてサムネを更新する

    戻り値は (人物, 削除ファイルの相対パス)。
    物理ファイル削除はアプリ側（Flaskルート）で行う。
    """
    photo = session.get(Photo, photo_id)  # 削除対象の写真レコード
    if not photo:
        return None, None

    person = session.get(Person, photo.person_id)  # 対象写真の人物
    removed_path = photo.file_path                 # 物理削除に使う相対パス

    # レコード削除
    session.delete(photo)
    session.flush()

    # サムネが削除対象だった場合は付け替え
    if person and person.thumbnail_path == removed_path:
        choose_new_thumbnail(session, person)

    session.commit()
    return person, removed_path

def load_image_as_uint8_rgb(path: str) -> np.ndarray:
    # EXIFの回転を補正しつつ開く
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)  # EXIF Orientation を反映

        # Pillowのモードを強制的にRGBへ
        # L(8bit灰)はRGBへ、RGBA/LAはアルファ捨て、CMYKやPもRGBへ
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        elif im.mode == "L":
            im = im.convert("RGB")

        arr = np.array(im)

    # dtypeを8bitに（16bit PNGなど）
    if arr.dtype == np.uint16:
        # 上位8bitを使用（ガンマを気にしないならこれでOK）
        arr = (arr >> 8).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)

    # RGBAが残っていたら3chに（念のため）
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]

    # C連続に
    arr = np.ascontiguousarray(arr)
    return arr
