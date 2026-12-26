"""Local-only BGE retrieval. The Store owns the connection and installs SCHEMA."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import aiosqlite
import numpy as np

log = logging.getLogger(__name__)

# A DELETE by the Store invalidates RAM hits and fences off in-flight warm batches.
SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_vectors (
    doc_id INTEGER PRIMARY KEY,
    fingerprint BLOB NOT NULL,
    vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_vector_epoch (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    epoch INTEGER NOT NULL
);
INSERT OR IGNORE INTO memory_vector_epoch VALUES (1, 0);
CREATE TRIGGER IF NOT EXISTS memory_vectors_deleted AFTER DELETE ON memory_vectors
BEGIN
    UPDATE memory_vector_epoch SET epoch = epoch + 1 WHERE id = 1;
END;
"""

_EPOCH = "SELECT epoch FROM memory_vector_epoch WHERE id = 1"
_UPSERT = f"""
INSERT INTO memory_vectors (doc_id, fingerprint, vector)
SELECT ?, ?, ? WHERE ({_EPOCH}) = ?
ON CONFLICT(doc_id) DO UPDATE SET fingerprint = excluded.fingerprint, vector = excluded.vector
"""
_VERSION = b"bge-small-zh-v1.5:75c43b06:cls-v1\0"
_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
_DIM = 512
_BATCH = 8
_SQL_BATCH = 400
_CACHE_LIMIT = 16_384
_QUERY_TIMEOUT = 0.75
_WARM_TIMEOUT = 15.0


def _fingerprints(docs: dict[int, str]) -> dict[int, bytes]:
    return {
        key: hashlib.sha256(_VERSION + text.encode()).digest()
        for key, text in docs.items()
        if text.strip()
    }


class _Encoder:
    def __init__(self, directory: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(directory / "model_quantized.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        # Individual encode() avoids the tokenizer's parallel batch thread pool.
        rows = [self.tokenizer.encode(text).ids for text in texts]
        ids = np.zeros((len(rows), max(map(len, rows))), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = row
            mask[i, : len(row)] = 1
        (hidden,) = self.session.run(
            ["last_hidden_state"],
            {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            },
        )
        cls = hidden[:, 0, :]
        norms = np.linalg.norm(cls, axis=1, keepdims=True)
        if cls.shape != (len(rows), _DIM) or not np.all(
            np.isfinite(norms) & (norms > 0)
        ):
            raise ValueError("Invalid BGE embeddings")
        return cls / norms


def _decode(blob: bytes) -> np.ndarray | None:
    if not isinstance(blob, bytes) or len(blob) != _DIM * 4:
        return None
    vector = np.frombuffer(blob, dtype="<f4")
    if not 0.999 < np.dot(vector, vector) < 1.001:
        return None
    return vector


class SemanticIndex:
    def __init__(self, model_dir: str, db: aiosqlite.Connection):
        self._directory = Path(model_dir)
        self._db = db
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bge")
        self._encoder: _Encoder | None = None
        self._closed = False
        self._warming = asyncio.Lock()
        self._cache_lock = asyncio.Lock()
        self._epoch: int | None = None
        # None records a DB miss, so partial warm-up does not cause per-turn re-reads.
        self._cache: dict[int, tuple[bytes, np.ndarray] | None] = {}

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self._encoder is None:
            self._encoder = _Encoder(self._directory)
        return self._encoder.encode(texts)

    async def _current_epoch(self) -> int:
        rows = await self._db.execute_fetchall(_EPOCH)
        return rows[0][0]

    async def _lookup(
        self, keys: dict[int, bytes]
    ) -> tuple[int, dict[int, np.ndarray]]:
        async with self._cache_lock:
            epoch = await self._current_epoch()
            if self._epoch != epoch:
                self._cache.clear()
                self._epoch = epoch
            missing = [key for key in keys if key not in self._cache]
            if len(self._cache) + len(missing) > _CACHE_LIMIT:
                # Keep the active set when a rolling history window moves on.
                self._cache = {
                    key: self._cache[key] for key in keys if key in self._cache
                }
            for start in range(0, len(missing), _SQL_BATCH):
                batch = missing[start : start + _SQL_BATCH]
                marks = ",".join("?" for _ in batch)
                rows = await self._db.execute_fetchall(
                    f"SELECT doc_id, fingerprint, vector FROM memory_vectors WHERE doc_id IN ({marks})",
                    batch,
                )
                self._cache.update(dict.fromkeys(batch))
                for key, fingerprint, blob in rows:
                    vector = _decode(blob)
                    if vector is not None:
                        self._cache[key] = (fingerprint, vector)
            hits = {
                key: entry[1]
                for key, fp in keys.items()
                if (entry := self._cache[key]) is not None and entry[0] == fp
            }
            return epoch, hits

    def _rank(self, query: str, hits: dict[int, np.ndarray]) -> dict[int, float]:
        vector = self._encode([_QUERY_PREFIX + query])[0]
        # einsum avoids a multi-threaded BLAS matrix product.
        sims = np.einsum("ij,j->i", np.stack(list(hits.values())), vector)
        return dict(zip(hits, sims.clip(-1, 1).tolist()))

    async def scores(self, query: str, docs: dict[int, str]) -> dict[int, float]:
        """Score only matching, cached documents. Bound queueing, DB and inference together."""
        if self._closed or not query.strip() or not docs:
            return {}
        try:
            async with asyncio.timeout(_QUERY_TIMEOUT):
                epoch, hits = await self._lookup(_fingerprints(docs))
                if not hits or self._closed:
                    return {}
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(
                    self._worker, self._rank, query, hits
                )
                if not self._closed and await self._current_epoch() == epoch:
                    return result
        except TimeoutError:
            log.debug("BGE query timed out")
        except Exception as exc:
            log.warning("BGE query unavailable: %s", type(exc).__name__)
        return {}

    async def warm(self, docs: dict[int, str]) -> int:
        """Hydrate persisted hits; return the number of new or changed vectors written."""
        written = 0
        async with self._warming:
            if self._closed or not docs:
                return 0
            try:
                docs = docs.copy()
                keys = _fingerprints(docs)
                epoch, hits = await self._lookup(keys)
                pending = [key for key in keys if key not in hits]
                loop = asyncio.get_running_loop()
                for start in range(0, len(pending), _BATCH):
                    if self._closed:
                        break
                    batch = pending[start : start + _BATCH]
                    texts = [docs[key] for key in batch]
                    vectors = await asyncio.wait_for(
                        loop.run_in_executor(self._worker, self._encode, texts),
                        _WARM_TIMEOUT,
                    )
                    # Do not hold the cache lock during inference. Publish only committed rows.
                    async with self._cache_lock:
                        if self._closed or self._epoch != epoch:
                            break
                        rows = [
                            (
                                key,
                                keys[key],
                                vector.astype("<f4", copy=False).tobytes(),
                                epoch,
                            )
                            for key, vector in zip(batch, vectors)
                        ]
                        await self._db.executemany(_UPSERT, rows)
                        await self._db.commit()
                        if await self._current_epoch() != epoch:
                            break
                        for key, vector in zip(batch, vectors):
                            self._cache[key] = (keys[key], vector)
                        written += len(batch)
            except Exception as exc:
                log.warning("BGE warm-up interrupted: %s", type(exc).__name__)
        return written

    async def close(self) -> None:
        """Stop background inference without closing the Store's SQLite connection."""
        self._closed = True
        async with self._warming, self._cache_lock:
            await asyncio.to_thread(
                self._worker.shutdown, wait=True, cancel_futures=True
            )
            self._encoder = None
            self._cache.clear()
