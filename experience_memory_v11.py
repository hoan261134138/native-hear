"""Explicit, reversible user-scoped acoustic prototype memory.

No automatic writes, codebook fitting, external retrieval, or model adaptation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import sqlite3
import struct
from pathlib import Path

import numpy as np


VERSION = 1
MAX_DIMENSION = 4096
MAX_TRAJECTORY_VALUES = 16384
MAX_PROTOTYPES = 100000
MAX_DATABASE_BYTES = 128 * 1024 * 1024
_HEADER = struct.Struct(">4sBBHHHHHf")
_ENCODING = {"fp32": 1, "fp16": 2, "int8": 3}
_ENCODING_NAME = {value: key for key, value in _ENCODING.items()}


def _vector(values) -> np.ndarray:
    result = np.asarray(values, dtype=np.float32)
    if result.ndim != 1 or not 1 <= result.size <= MAX_DIMENSION:
        raise ValueError("prototype vector must be one-dimensional and bounded")
    if not np.isfinite(result).all() or not np.any(result):
        raise ValueError("prototype vector must be finite and nonzero")
    return result


def encode_vector(values, encoding: str = "fp32") -> tuple[bytes, float]:
    vector = _vector(values)
    if encoding == "fp32":
        return vector.astype("<f4", copy=False).tobytes(), 1.0
    if encoding == "fp16":
        encoded = vector.astype("<f2")
        if not np.isfinite(encoded).all():
            raise ValueError("vector exceeds FP16 finite range")
        return encoded.tobytes(), 1.0
    if encoding == "int8":
        scale = max(float(np.max(np.abs(vector))) / 127.0, np.finfo(np.float32).tiny)
        quantized = np.clip(np.rint(vector / scale), -127, 127).astype(np.int8)
        return quantized.tobytes(), scale
    raise ValueError("encoding must be fp32, fp16, or int8")


def decode_vector(payload: bytes, dimension: int, encoding: str, scale: float = 1.0) -> np.ndarray:
    if type(dimension) is not int or not 1 <= dimension <= MAX_DIMENSION:
        raise ValueError("invalid vector dimension")
    if encoding not in _ENCODING or not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid vector encoding or scale")
    dtype = {"fp32": "<f4", "fp16": "<f2", "int8": "i1"}[encoding]
    values = np.frombuffer(payload, dtype=dtype)
    if len(values) != dimension:
        raise ValueError("encoded vector byte length does not match dimension")
    decoded = values.astype(np.float32) * (scale if encoding == "int8" else 1.0)
    if not np.isfinite(decoded).all():
        raise ValueError("decoded prototype is not finite")
    return decoded


def orthogonal_hadamard_sign_sketch(
    vector, signs_a, signs_b,
) -> np.ndarray:
    """Apply H D_a H D_b / d; this is norm preserving, not a QJL estimator."""
    value = np.asarray(vector, dtype=np.float64)
    a = np.asarray(signs_a)
    b = np.asarray(signs_b)
    dimension = value.size if value.ndim == 1 else 0
    if (
        dimension < 1 or dimension & (dimension - 1) or a.shape != value.shape
        or b.shape != value.shape or not np.isfinite(value).all()
        or not np.all(np.isin(a, (-1, 1))) or not np.all(np.isin(b, (-1, 1)))
    ):
        raise ValueError("expected finite power-of-two vector and matching +/-1 signs")

    def fwht(source):
        result = source.copy()
        width = 1
        while width < dimension:
            view = result.reshape(-1, 2 * width)
            left = view[:, :width].copy()
            right = view[:, width:].copy()
            view[:, :width] = left + right
            view[:, width:] = left - right
            width *= 2
        return result

    # Each unnormalized H has operator norm sqrt(d); the final /d makes
    # this product of two transforms orthogonal when D entries are +/-1.
    return fwht(a * fwht(b * value)) / dimension


def _pack_nibbles(values) -> bytes:
    data = np.asarray(values)
    if data.size == 0:
        return b""
    if (
        data.ndim != 1 or data.size > MAX_TRAJECTORY_VALUES
        or data.size % 2 or not np.issubdtype(data.dtype, np.integer)
        or np.any(data < 0) or np.any(data > 15)
    ):
        raise ValueError("4-bit trajectory needs an even bounded number of values in [0, 15]")
    pair = data.astype(np.uint8).reshape(-1, 2)
    return bytes((pair[:, 0] << 4 | pair[:, 1]).tolist())


def _unpack_nibbles(payload: bytes, values: int) -> np.ndarray:
    if type(values) is not int or values < 0 or values > MAX_TRAJECTORY_VALUES or values % 2:
        raise ValueError("invalid packed trajectory length")
    data = np.frombuffer(payload, dtype=np.uint8)
    if len(data) * 2 != values:
        raise ValueError("packed trajectory length mismatch")
    result = np.empty(values, dtype=np.uint8)
    result[0::2] = data >> 4
    result[1::2] = data & 15
    return result


@dataclass(frozen=True)
class PrototypeRecord:
    record_id: str
    label: str
    provenance: str
    vector: np.ndarray
    trajectory4: np.ndarray
    encoding: str = "fp32"

    def serialize(self) -> bytes:
        for label, value, limit in (
            ("record_id", self.record_id, 128),
            ("label", self.label, 256),
            ("provenance", self.provenance, 512),
        ):
            if not isinstance(value, str) or not value.strip() or len(value.encode("utf-8")) > limit:
                raise ValueError(f"{label} must be nonempty and bounded")
        vector = _vector(self.vector)
        trajectory = np.asarray(self.trajectory4)
        if trajectory.ndim != 1 or trajectory.size % 2:
            raise ValueError("trajectory must contain an even number of 4-bit values")
        encoded_vector, scale = encode_vector(vector, self.encoding)
        encoded_trajectory = _pack_nibbles(trajectory)
        fields = (
            self.record_id.encode("utf-8"),
            self.label.encode("utf-8"),
            self.provenance.encode("utf-8"),
        )
        header = _HEADER.pack(
            b"NEAM", VERSION, _ENCODING[self.encoding], vector.size,
            trajectory.size, *(len(part) for part in fields), scale,
        )
        return header + b"".join(fields) + encoded_vector + encoded_trajectory

    @classmethod
    def deserialize(cls, data: bytes) -> "PrototypeRecord":
        if not isinstance(data, bytes) or len(data) < _HEADER.size:
            raise ValueError("invalid serialized prototype")
        magic, version, encoding_id, dim, trajectory_values, id_len, label_len, provenance_len, scale = (
            _HEADER.unpack_from(data)
        )
        if magic != b"NEAM" or version != VERSION or encoding_id not in _ENCODING_NAME:
            raise ValueError("unknown prototype format")
        encoding = _ENCODING_NAME[encoding_id]
        cursor = _HEADER.size
        lengths = (id_len, label_len, provenance_len)
        if (
            not 1 <= dim <= MAX_DIMENSION or trajectory_values > MAX_TRAJECTORY_VALUES
            or trajectory_values % 2 or sum(lengths) > 1024
        ):
            raise ValueError("prototype header exceeds limits")
        try:
            fields = []
            for length in lengths:
                fields.append(data[cursor:cursor + length].decode("utf-8"))
                cursor += length
        except UnicodeDecodeError as exc:
            raise ValueError("prototype metadata is not UTF-8") from exc
        vector_size = dim * {"fp32": 4, "fp16": 2, "int8": 1}[encoding]
        trajectory_size = trajectory_values // 2
        if len(data) != cursor + vector_size + trajectory_size:
            raise ValueError("prototype payload size mismatch")
        vector = decode_vector(data[cursor:cursor + vector_size], dim, encoding, scale)
        cursor += vector_size
        trajectory = _unpack_nibbles(data[cursor:], trajectory_values)
        return cls(*fields, vector, trajectory, encoding)

    @property
    def serialized_bytes(self) -> int:
        return len(self.serialize())


class ExperienceMemory:
    """SQLite prototypes partitioned by explicit user scope and audit history."""

    def __init__(self, path, user_scope: str, *, readonly: bool = False):
        if not isinstance(user_scope, str) or not user_scope.strip() or len(user_scope) > 128:
            raise ValueError("explicit user scope is required")
        self.user_scope = user_scope
        self.readonly = readonly
        location = Path(path).resolve()
        if location.exists() and location.stat().st_size > MAX_DATABASE_BYTES:
            raise ValueError("experience memory database exceeds size limit")
        self.db = (
            sqlite3.connect(location.as_uri() + "?mode=ro", uri=True)
            if readonly else sqlite3.connect(location)
        )
        self.db.execute("PRAGMA trusted_schema=OFF")
        self.db.execute("PRAGMA busy_timeout=2000")
        if readonly:
            self.db.execute("PRAGMA query_only=ON")
        else:
            self.db.execute("PRAGMA journal_mode=DELETE")
            page_size = self.db.execute("PRAGMA page_size").fetchone()[0]
            self.db.execute(f"PRAGMA max_page_count={MAX_DATABASE_BYTES // page_size}")
            self.db.executescript(
                """CREATE TABLE IF NOT EXISTS prototypes(
                    user_scope TEXT NOT NULL, record_id TEXT NOT NULL,
                    payload BLOB NOT NULL, active INTEGER NOT NULL,
                    PRIMARY KEY(user_scope,record_id));
                CREATE TABLE IF NOT EXISTS changes(
                    change_order INTEGER PRIMARY KEY AUTOINCREMENT,
                    action_id TEXT NOT NULL UNIQUE, user_scope TEXT NOT NULL,
                    record_id TEXT NOT NULL, previous_payload BLOB,
                    previous_active INTEGER, undone INTEGER NOT NULL DEFAULT 0,
                    created INTEGER NOT NULL DEFAULT (unixepoch()));"""
            )

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def put_verified(self, record: PrototypeRecord, *, verified_by_user: bool, action_id: str) -> None:
        if self.readonly:
            raise ValueError("experience memory is read-only")
        if verified_by_user is not True:
            raise ValueError("only explicitly user-verified prototypes may be stored")
        if not isinstance(action_id, str) or not action_id.strip() or len(action_id) > 128:
            raise ValueError("bounded action ID is required for reversible changes")
        if self.db.execute(
            "SELECT 1 FROM changes WHERE action_id=?", (action_id,)
        ).fetchone():
            raise ValueError("action ID already exists")
        payload = record.serialize()
        if len(payload) > 1_000_000:
            raise ValueError("prototype record exceeds storage limit")
        if self.db.execute(
            "SELECT count(*) FROM prototypes WHERE user_scope=?",
            (self.user_scope,),
        ).fetchone()[0] >= MAX_PROTOTYPES:
            raise ValueError("prototype count limit reached")
        with self.db:
            current = self.db.execute(
                "SELECT payload,active FROM prototypes WHERE user_scope=? AND record_id=?",
                (self.user_scope, record.record_id),
            ).fetchone()
            self.db.execute(
                "INSERT INTO changes(action_id,user_scope,record_id,previous_payload,previous_active) "
                "VALUES(?,?,?,?,?)",
                (action_id, self.user_scope, record.record_id,
                 current[0] if current else None, current[1] if current else None),
            )
            self.db.execute(
                "INSERT INTO prototypes(user_scope,record_id,payload,active) VALUES(?,?,?,1) "
                "ON CONFLICT(user_scope,record_id) DO UPDATE SET payload=excluded.payload,active=1",
                (self.user_scope, record.record_id, payload),
            )

    def deactivate(self, record_id: str, *, action_id: str) -> None:
        if self.readonly:
            raise ValueError("experience memory is read-only")
        if not isinstance(action_id, str) or not action_id.strip() or len(action_id) > 128:
            raise ValueError("bounded action ID is required for reversible changes")
        if self.db.execute(
            "SELECT 1 FROM changes WHERE action_id=?", (action_id,)
        ).fetchone():
            raise ValueError("action ID already exists")
        with self.db:
            row = self.db.execute(
                "SELECT payload,active FROM prototypes WHERE user_scope=? AND record_id=?",
                (self.user_scope, record_id),
            ).fetchone()
            if row is None:
                raise ValueError("prototype not found in this user scope")
            self.db.execute(
                "INSERT INTO changes(action_id,user_scope,record_id,previous_payload,previous_active) "
                "VALUES(?,?,?,?,?)",
                (action_id, self.user_scope, record_id, row[0], row[1]),
            )
            self.db.execute(
                "UPDATE prototypes SET active=0 WHERE user_scope=? AND record_id=?",
                (self.user_scope, record_id),
            )

    def undo(self, action_id: str) -> None:
        if self.readonly:
            raise ValueError("experience memory is read-only")
        row = self.db.execute(
            "SELECT change_order,record_id,previous_payload,previous_active,undone FROM changes "
            "WHERE action_id=? AND user_scope=?",
            (action_id, self.user_scope),
        ).fetchone()
        if row is None:
            raise ValueError("reversible action not found in this user scope")
        change_order, record_id, old_payload, old_active, undone = row
        if undone:
            raise ValueError("reversible action has already been undone")
        if self.db.execute(
            "SELECT 1 FROM changes WHERE user_scope=? AND record_id=? AND change_order>? AND undone=0 LIMIT 1",
            (self.user_scope, record_id, change_order),
        ).fetchone():
            raise ValueError("undo changes to each prototype in reverse order")
        with self.db:
            if old_payload is None:
                self.db.execute(
                    "DELETE FROM prototypes WHERE user_scope=? AND record_id=?",
                    (self.user_scope, record_id),
                )
            else:
                self.db.execute(
                    "UPDATE prototypes SET payload=?,active=? WHERE user_scope=? AND record_id=?",
                    (old_payload, old_active, self.user_scope, record_id),
                )
            self.db.execute(
                "UPDATE changes SET undone=1 WHERE action_id=? AND user_scope=?",
                (action_id, self.user_scope),
            )

    def search(self, query, *, limit: int = 20) -> list[dict]:
        vector = _vector(query)
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer from 1 to 100")
        rows = self.db.execute(
            "SELECT record_id,payload FROM prototypes WHERE user_scope=? AND active=1",
            (self.user_scope,),
        ).fetchall()
        if len(rows) > MAX_PROTOTYPES:
            raise ValueError("prototype count limit exceeded")
        results = []
        for record_id, payload in rows:
            record = PrototypeRecord.deserialize(payload)
            candidate = _vector(record.vector)
            if candidate.shape != vector.shape:
                continue
            score = float(
                np.dot(candidate, vector)
                / max(float(np.linalg.norm(candidate) * np.linalg.norm(vector)), 1e-20)
            )
            results.append({
                "record_id": record_id,
                "label": record.label,
                "similarity": score,
                "encoding": record.encoding,
                "verified_prototype": True,
            })
        return sorted(results, key=lambda row: (-row["similarity"], row["record_id"]))[:limit]

    def report(self) -> dict:
        row = self.db.execute(
            "SELECT count(*),coalesce(sum(length(payload)),0) FROM prototypes "
            "WHERE user_scope=? AND active=1",
            (self.user_scope,),
        ).fetchone()
        db_bytes = self.db.execute("PRAGMA page_count").fetchone()[0] * self.db.execute(
            "PRAGMA page_size"
        ).fetchone()[0]
        return {
            "active_records": row[0],
            "active_serialized_record_bytes": row[1],
            "database_page_bytes_including_indexes": db_bytes,
            "scope_isolated": True,
            "automatic_prediction_writes": False,
            "quantization_fit_performed": False,
        }
