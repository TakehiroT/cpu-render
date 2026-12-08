"""Studio 単一ワーカースレッド向けの優先度付きディスパッチャと非同期ロック。

ThreadPoolExecutor(max_workers=1) のスレッド安全性を維持しつつ、
対話操作 (P0/P1) がバックグラウンド先読み (P2/P3) や統計処理 (P4) に
飢餓させられないよう優先度順に実行する。
"""

import asyncio
import contextlib
import heapq
import itertools
from enum import IntEnum


class Priority(IntEnum):
    """Studio ワーカーの実行優先度（数値が小さいほど高優先）。"""

    P0 = 0  # camera/preview・対話スクラブ
    P1 = 1  # /api/edit・明示的 /frame シーク・/api/frames バッチ・保存/再読込
    P2 = 2  # アクティブ提案の affectedRange 先読み
    P3 = 3  # プレイヘッド前方のバックグラウンド先読み
    P4 = 4  # バックグラウンド軽量統計・キャッシュスキャン


class PriorityAsyncLock:
    """asyncio.Lock 互換の優先度付き非同期ロック。

    `async with lock:` は既定で Priority.P1 として取得し、
    `async with lock.acquire_priority(Priority.P0):` で優先度を指定できる。
    """

    def __init__(self):
        self._locked = False
        self._waiters = []  # min-heap of (priority, seq, future)
        self._seq = itertools.count()

    def locked(self):
        return self._locked

    def has_higher_priority(self, priority):
        prio = int(priority)
        for p, _, fut in self._waiters:
            if not fut.done() and p < prio:
                return True
        return False

    async def acquire(self, priority=Priority.P1):
        prio = int(priority)
        if not self._locked and not self._has_live_waiters():
            self._locked = True
            return True
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        heapq.heappush(self._waiters, (prio, next(self._seq), fut))
        try:
            await fut
            return True
        except BaseException:
            if not fut.cancelled():
                # すでにロック所有権を受け取っていた場合は確実に解放する
                self.release()
            raise

    def _has_live_waiters(self):
        while self._waiters and self._waiters[0][2].done():
            heapq.heappop(self._waiters)
        return bool(self._waiters)

    def release(self):
        if not self._locked:
            raise RuntimeError("Lock is not acquired.")
        while self._waiters:
            _, _, fut = heapq.heappop(self._waiters)
            if not fut.done():
                fut.set_result(True)
                return
        self._locked = False

    async def __aenter__(self):
        await self.acquire(Priority.P1)
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.release()

    @contextlib.asynccontextmanager
    async def acquire_priority(self, priority):
        await self.acquire(priority)
        try:
            yield self
        finally:
            self.release()


class PriorityWorker:
    """ThreadPoolExecutor(max_workers=1) の前段に置く優先度付きディスパッチャ。

    1度に1件だけ executor へ投入するため、実行中に到着した高優先タスク (P0/P1) が
    待機中の低優先タスク (P2/P3/P4) を確実に追い越して直後に実行される。
    """

    def __init__(self, executor):
        self.executor = executor
        self._queue = []  # min-heap of (priority, seq, future, loop, fn, args)
        self._seq = itertools.count()
        self._busy = False
        self._current_priority = None
        self._closed = False

    def has_higher_priority(self, priority):
        prio = int(priority)
        if self._busy and self._current_priority is not None and self._current_priority < prio:
            return True
        for p, _, fut, _, _, _ in self._queue:
            if not fut.done() and p < prio:
                return True
        return False

    def submit(self, priority, fn, *args):
        if self._closed:
            raise RuntimeError("PriorityWorker is closed")
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        heapq.heappush(self._queue, (int(priority), next(self._seq), fut, loop, fn, args))
        self._pump()
        return fut

    def _pump(self):
        if self._busy or self._closed:
            return
        while self._queue:
            prio, _, fut, loop, fn, args = heapq.heappop(self._queue)
            if fut.done() or loop.is_closed():
                continue
            self._busy = True
            self._current_priority = prio
            try:
                exec_fut = loop.run_in_executor(self.executor, fn, *args)
            except BaseException as exc:
                self._busy = False
                self._current_priority = None
                if not fut.done():
                    fut.set_exception(exc)
                continue

            def _on_done(done_fut, target=fut):
                self._busy = False
                self._current_priority = None
                if not target.done():
                    if done_fut.cancelled():
                        target.cancel()
                    else:
                        exc = done_fut.exception()
                        if exc is not None:
                            target.set_exception(exc)
                        else:
                            target.set_result(done_fut.result())
                self._pump()

            exec_fut.add_done_callback(_on_done)
            return

    def close(self):
        self._closed = True
        while self._queue:
            _, _, fut, _, _, _ = heapq.heappop(self._queue)
            if not fut.done():
                fut.cancel()
