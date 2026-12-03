"""Multi-process decode: K decoder processes, frames in shared memory, one batching parent.

Why: in the threaded baseline every reader shares one interpreter, so per-frame Python
work (timestamps, ledger, colour conversion bookkeeping) serialises on the GIL and the
pipeline falls behind with cores idle. Here each decoder process owns a group of
cameras and a slice of a shared-memory frame ring; only a small tuple per frame crosses
a process boundary.

    decoder proc k:  readers (threads) -> write RGB into its own ring slots -> ready_q
    parent:          workers pull from ready_q, batch, detect, hand slots back to proc k

A decoder with no free slot drops the newest frame (`dropped_queue`): its share of the
buffer is full because the detector is behind.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import threading
import time
from dataclasses import dataclass
from multiprocessing import shared_memory
from multiprocessing.synchronize import Event as ProcessEvent

import numpy as np

from .ingest import ReaderOptions, start_readers
from .ledger import Ledger

log = logging.getLogger("turnstile.multiproc")


@dataclass
class Ring:
    name: str
    slots: int
    shape: tuple[int, int, int]

    def attach(self) -> tuple[shared_memory.SharedMemory, np.ndarray]:
        shm = shared_memory.SharedMemory(name=self.name)
        arr = np.ndarray((self.slots, *self.shape), dtype=np.uint8, buffer=shm.buf)
        return shm, arr


class ShmSink:
    def __init__(self, frames: np.ndarray, my_slots: list[int], returned: mp.Queue, ready: mp.Queue, ledger: Ledger):
        self.frames, self.ready, self.returned, self.ledger = frames, ready, returned, ledger
        self.free = list(my_slots)
        self.lock = threading.Lock()

    def _reclaim(self) -> None:
        while True:
            try:
                self.free.append(self.returned.get_nowait())
            except queue.Empty:
                return

    def __call__(self, cam, pts_s, t_decoded, t_captured, image) -> None:
        with self.lock:
            if not self.free:
                self._reclaim()
            if not self.free:
                self.ledger.mark(cam, "dropped_queue")
                return
            slot = self.free.pop()
        self.frames[slot] = image
        self.ready.put((slot, cam, pts_s, t_decoded, t_captured))


def decoder_main(
    proc_idx: int,
    urls: dict[str, str],
    opts: ReaderOptions,
    fps: float,
    ring: Ring,
    my_slots: list[int],
    returned: mp.Queue,
    ready: mp.Queue,
    stats: mp.Queue,
    stop: ProcessEvent,
) -> None:
    logging.basicConfig(
        level=logging.INFO, format=f"%(asctime)s dec{proc_idx} %(name)s %(message)s", datefmt="%H:%M:%S"
    )
    shm, frames = ring.attach()
    ledger = Ledger(fps)
    local_stop = threading.Event()
    sink = ShmSink(frames, my_slots, returned, ready, ledger)
    start_readers(urls, sink, ledger, local_stop, opts)
    try:
        while not stop.wait(0.5):
            stats.put(ledger.drain())
    finally:
        local_stop.set()
        time.sleep(0.2)
        stats.put(ledger.drain())
        del frames
        shm.close()


class DecoderPool:
    """Parent-side handle: starts decoder processes, exposes a frame source, merges their ledgers."""

    def __init__(
        self, urls: dict[str, str], procs: int, slots_per_proc: int, opts: ReaderOptions, fps: float, ledger: Ledger
    ):
        w, h = opts.size
        self.shape = (h, w, 3)
        self.slots_per_proc = slots_per_proc
        total = procs * slots_per_proc
        self.shm = shared_memory.SharedMemory(create=True, size=total * h * w * 3)
        self.frames = np.ndarray((total, *self.shape), dtype=np.uint8, buffer=self.shm.buf)
        ring = Ring(self.shm.name, total, self.shape)

        ctx = mp.get_context("spawn")
        self.ready: mp.Queue = ctx.Queue()
        self.stats: mp.Queue = ctx.Queue()
        self.stop = ctx.Event()
        self.returns: list[mp.Queue] = [ctx.Queue() for _ in range(procs)]
        self.ledger = ledger

        cams = list(urls.items())
        self.procs = []
        for k in range(procs):
            mine = dict(cams[k::procs])
            if not mine:
                continue
            slots = list(range(k * slots_per_proc, (k + 1) * slots_per_proc))
            p = ctx.Process(
                target=decoder_main,
                name=f"decoder-{k}",
                daemon=True,
                args=(k, mine, opts, fps, ring, slots, self.returns[k], self.ready, self.stats, self.stop),
            )
            p.start()
            self.procs.append(p)
        self._merger = threading.Thread(target=self._merge_loop, daemon=True)
        self._merger.start()

    def _merge_loop(self) -> None:
        while True:
            try:
                delta = self.stats.get(timeout=0.5)
            except queue.Empty:
                if self.stop.is_set():
                    return
                continue
            except (EOFError, OSError):
                return
            self.ledger.merge(delta)

    # frame source interface used by workers
    def get(self, timeout: float) -> tuple[int | None, str, float, np.ndarray]:
        slot, cam, _pts_s, _t_dec, t_cap = self.ready.get(timeout=timeout)
        return slot, cam, t_cap, self.frames[slot]

    def release(self, slot: int | None) -> None:
        if slot is not None:
            self.returns[slot // self.slots_per_proc].put(slot)

    def qsize(self) -> int:
        try:
            return self.ready.qsize()
        except NotImplementedError:  # macOS
            return -1

    def close(self) -> None:
        self.stop.set()
        for p in self.procs:
            p.join(3)
            if p.is_alive():
                p.terminate()
        self._merger.join(2)
        del self.frames
        self.shm.close()
        self.shm.unlink()
