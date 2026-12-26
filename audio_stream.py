"""Pure-Python PCM/WAV codecs and multi-client Web Audio streaming hub.

Replaces host OS audio backends (PipeWire/PulseAudio/ALSA) with a zero-dependency
in-memory pub/sub broker that feeds `/api/audio/stream?source=live|sentinel` with
48 kHz mono 16-bit signed little-endian PCM (`s16le`).

Design properties:
- Zero local soundcard or OS audio daemon dependency (headless RPi/SSH/Docker safe).
- Zero CPU/allocation when no browser is listening (`has_listeners()` is O(1)).
- Uniform packetization (default 20 ms = 1920 B) and time-bounded per-client queues
  (~480 ms cushion with drop-oldest backpressure) so both 13.65 ms raw DSP chunks and
  96 ms neural-denoise bursts stream steadily over Wi-Fi without micro-packet storms.
- Instantaneous flush + monotonic `epoch` counter so browsers drop stale audio
  immediately on frequency retune, mode switch, or pause.
"""

from __future__ import annotations

import os
import queue
import threading
import wave
from typing import Optional

import numpy as np

AUDIO_RATE_HZ = 48_000
AUDIO_CHANNELS = 1
VALID_AUDIO_SOURCES = ("live", "sentinel")


def float32_to_pcm16_bytes(audio_f32: np.ndarray, channels: int = 1) -> tuple[bytes, int]:
    """Convert float32 mono/stereo audio in [-1, 1] to interleaved little-endian s16 PCM bytes."""
    if audio_f32.size == 0:
        return b"", 0
    arr = audio_f32
    if channels == 2:
        if arr.ndim == 1:
            arr = np.repeat(arr[:, None], 2, axis=1)
        elif arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        n_frames = int(arr.shape[0])
    else:
        if arr.ndim == 2:
            arr = np.mean(arr, axis=1)
        n_frames = int(arr.shape[0])
    pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()
    return pcm, n_frames


def write_wav_f32(path: str, audio_f32: np.ndarray, sample_rate: int = AUDIO_RATE_HZ, channels: int = 1) -> int:
    """Write a float32 audio array directly to a 16-bit PCM WAV file; returns frame count."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    pcm, n_frames = float32_to_pcm16_bytes(audio_f32, channels=channels)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(int(channels))
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm)
    return n_frames


def _put_drop_oldest(q: queue.Queue, item: Optional[bytes]) -> None:
    if q.full():
        try:
            q.get_nowait()
        except queue.Empty:
            pass
    try:
        q.put_nowait(item)
    except queue.Full:
        pass


def _drain_queue(q: queue.Queue) -> None:
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            break


class AudioStreamHub:
    """Thread-safe pub/sub broker streaming packetized s16le PCM to any number of web clients."""

    def __init__(
        self,
        sample_rate: int = AUDIO_RATE_HZ,
        channels: int = AUDIO_CHANNELS,
        packet_ms: float = 20.0,
        max_buffer_ms: float = 480.0,
        max_queue_chunks: Optional[int] = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self._frame_bytes = self.channels * 2
        self._packet_bytes = (
            max(self._frame_bytes, int(round(self.sample_rate * (float(packet_ms) / 1000.0))) * self._frame_bytes)
            if packet_ms and packet_ms > 0
            else 0
        )
        if max_queue_chunks is not None:
            self._max_queue_chunks = max(4, int(max_queue_chunks))
        else:
            eff_ms = max(10.0, float(packet_ms) if packet_ms and packet_ms > 0 else 20.0)
            self._max_queue_chunks = max(8, int(round(float(max_buffer_ms) / eff_ms)))
        self._lock = threading.Lock()
        self._subs: dict[str, set[queue.Queue[Optional[bytes]]]] = {s: set() for s in VALID_AUDIO_SOURCES}
        self._pending: dict[str, bytearray] = {s: bytearray() for s in VALID_AUDIO_SOURCES}
        self._epoch: int = 0
        self._closed: bool = False

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def packet_bytes(self) -> int:
        return self._packet_bytes

    def normalize_source(self, source: str) -> str:
        s = str(source or "live").strip().lower()
        return s if s in self._subs else "live"

    def subscribe(self, source: str = "live") -> tuple[str, queue.Queue[Optional[bytes]]]:
        src = self.normalize_source(source)
        q: queue.Queue[Optional[bytes]] = queue.Queue(maxsize=self._max_queue_chunks)
        with self._lock:
            if self._closed:
                q.put_nowait(None)
            else:
                self._subs[src].add(q)
        return src, q

    def unsubscribe(self, source: str, q: queue.Queue[Optional[bytes]]) -> None:
        src = self.normalize_source(source)
        with self._lock:
            self._subs[src].discard(q)
            if not self._subs[src]:
                self._pending[src].clear()

    def has_listeners(self, source: Optional[str] = None) -> bool:
        with self._lock:
            if source is None:
                return any(bool(s) for s in self._subs.values())
            return bool(self._subs.get(source))

    def listener_count(self, source: Optional[str] = None) -> int:
        with self._lock:
            if source is None:
                return sum(len(s) for s in self._subs.values())
            return len(self._subs.get(source, ()))

    def publish(self, source: str, audio_f32: np.ndarray) -> None:
        """Encode, packetize, and broadcast float32 audio only when at least one client is listening."""
        if audio_f32.size == 0:
            return
        with self._lock:
            if not self._subs.get(source):
                return
        pcm, _ = float32_to_pcm16_bytes(audio_f32, channels=self.channels)
        if not pcm:
            return

        with self._lock:
            if self._closed:
                return
            targets = list(self._subs.get(source, ()))
            if not targets:
                return
            pkt_sz = self._packet_bytes
            if pkt_sz <= 0:
                packets = [pcm]
            else:
                packets = []
                buf = self._pending[source]
                buf.extend(pcm)
                if len(buf) >= pkt_sz:
                    limit = (len(buf) // pkt_sz) * pkt_sz
                    with memoryview(buf) as mv:
                        for off in range(0, limit, pkt_sz):
                            packets.append(bytes(mv[off : off + pkt_sz]))
                    del buf[:limit]
            for pkt in packets:
                for q in targets:
                    _put_drop_oldest(q, pkt)

    def flush(self, source: Optional[str] = None) -> int:
        """Clear pending/queued PCM chunks and advance `epoch` so web players flush their jitter buffers."""
        with self._lock:
            self._epoch += 1
            ep = self._epoch
            sources = (self.normalize_source(source),) if source is not None else VALID_AUDIO_SOURCES
            targets: list[queue.Queue[Optional[bytes]]] = []
            for s in sources:
                self._pending[s].clear()
                targets.extend(self._subs[s])
        for q in targets:
            _drain_queue(q)
        return ep

    def reopen(self) -> None:
        with self._lock:
            self._closed = False

    def close_all(self) -> None:
        """Wake and terminate all active streaming HTTP audio connections cleanly."""
        with self._lock:
            self._closed = True
            targets: list[queue.Queue[Optional[bytes]]] = []
            for s in VALID_AUDIO_SOURCES:
                self._pending[s].clear()
                targets.extend(self._subs[s])
                self._subs[s].clear()
        for q in targets:
            _drain_queue(q)
            _put_drop_oldest(q, None)
