from __future__ import annotations

import queue
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable

_WRITERS: dict[str, "SQLiteWriter"] = {}
_WRITERS_LOCK = threading.Lock()


class SQLiteWriter:
    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(Path(db_path))
        self._queue: queue.Queue[tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any], Future[Any]] | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="picpick-writer", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break

            func, args, kwargs, future = item
            try:
                result = func(*args, **kwargs)
                future.set_result(result)
            except Exception as exc:  # pragma: no cover - exercised through queue failures.
                future.set_exception(exc)
            finally:
                self._queue.task_done()

    def submit(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Future[Any]:
        future: Future[Any] = Future()
        self._queue.put((func, args, kwargs, future))
        return future

    def shutdown(self, *, wait: bool = True) -> None:
        self._queue.put(None)
        if wait:
            self._thread.join(timeout=5.0)


def get_writer(db_path: str | Path) -> SQLiteWriter:
    key = str(Path(db_path).expanduser().resolve())
    with _WRITERS_LOCK:
        writer = _WRITERS.get(key)
        if writer is None:
            writer = SQLiteWriter(key)
            _WRITERS[key] = writer
        return writer


def shutdown_writer(db_path: str | Path) -> None:
    key = str(Path(db_path).expanduser().resolve())
    with _WRITERS_LOCK:
        writer = _WRITERS.pop(key, None)
    if writer is not None:
        writer.shutdown()


def shutdown_all_writers(db_paths: list[str | Path]) -> None:
    for db_path in set(str(Path(path).expanduser().resolve()) for path in db_paths):
        shutdown_writer(db_path)


__all__ = ["SQLiteWriter", "get_writer", "shutdown_all_writers", "shutdown_writer"]
