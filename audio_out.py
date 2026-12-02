"""Lightweight Linux audio playback (PipeWire pw-cat / PulseAudio / ALSA)
plus streaming WAV audio recorder.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
import threading
import time
import wave
from typing import Optional

import numpy as np

_F_SETPIPE_SZ = 1031
_PIPE_TARGET_BYTES = 16384  # 16 KB ≈ 85 ms @ 48 kHz s16 stereo (keeps flush latency low while blocking at soundcard clock)


def float32_to_pcm16_bytes(audio_f32: np.ndarray, channels: int = 2) -> tuple[bytes, int]:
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


def write_wav_f32(path: str, audio_f32: np.ndarray, sample_rate: int = 48_000, channels: int = 1) -> int:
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


class AudioOutput:
    """Streams 48 kHz stereo (or mono) float32 audio to PipeWire (pw-cat) or ALSA (aplay)
    through an internal continuous-paced jitter buffer.

    Design:
    - The writer thread continuously feeds fixed 20 ms chunks into a small (16 KB ≈ 85 ms) OS pipe,
      so `stdin.write()` naturally blocks at the exact soundcard hardware clock (zero XRUN / zero clock drift).
    - Whenever the upstream jitter buffer runs dry (frequency retune, sample-rate switch, tab switch,
      mute/pause, AI warmup, disk I/O spike, or SDR-vs-soundcard crystal drift), the writer seamlessly
      outputs silence frames while automatically re-priming to 100 ms with a 5 ms fade-in ramp.
    """

    CHUNK_SEC = 0.020
    PREFILL_SEC = 0.10
    MAX_BUF_SEC = 0.28
    TRIM_TARGET_SEC = 0.18
    FADE_SEC = 0.005
    START_HEALTH_CHECK_SEC = 0.05
    _COMPACT_THRESHOLD = 65536

    def __init__(self, sample_rate: int = 48_000, channels: int = 2, latency_ms: int = 60) -> None:
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.latency_ms = int(latency_ms)
        self.backend_name: str = "none"
        self._lifecycle_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._error: Optional[str] = None

        self._frame_bytes = self.channels * 2
        self._chunk_frames = max(240, int(round(self.sample_rate * self.CHUNK_SEC)))
        self._chunk_bytes = self._chunk_frames * self._frame_bytes
        self._silence_chunk = bytes(self._chunk_bytes)
        self._prefill_bytes = int(round(self.sample_rate * self.PREFILL_SEC)) * self._frame_bytes
        self._max_buf_bytes = int(round(self.sample_rate * self.MAX_BUF_SEC)) * self._frame_bytes
        self._trim_target_bytes = int(round(self.sample_rate * self.TRIM_TARGET_SEC)) * self._frame_bytes

        self._buf_lock = threading.Lock()
        self._pcm_buf = bytearray()
        self._read_pos = 0
        self._priming: bool = True

    def _build_cmd(self) -> tuple[str, list[str]]:
        if shutil.which("pw-cat"):
            return (
                "PipeWire (pw-cat)",
                [
                    "pw-cat",
                    "--playback",
                    "--raw",
                    "--rate",
                    str(self.sample_rate),
                    "--channels",
                    str(self.channels),
                    "--format",
                    "s16",
                    "--latency",
                    f"{self.latency_ms}ms",
                    "--media-role",
                    "Music",
                    "-",
                ],
            )
        if shutil.which("paplay"):
            return (
                "PulseAudio (paplay)",
                [
                    "paplay",
                    "--raw",
                    f"--rate={self.sample_rate}",
                    f"--channels={self.channels}",
                    "--format=s16le",
                    f"--latency-msec={self.latency_ms}",
                ],
            )
        if shutil.which("aplay"):
            return (
                "ALSA (aplay)",
                [
                    "aplay",
                    "-q",
                    "-t",
                    "raw",
                    "-f",
                    "S16_LE",
                    "-c",
                    str(self.channels),
                    "-r",
                    str(self.sample_rate),
                ],
            )
        raise RuntimeError("No audio player found (install pipewire-audio, pulseaudio-utils, or alsa-utils).")

    @staticmethod
    def _close_stream(stream) -> None:
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass

    @staticmethod
    def _drain_stderr_bg(stream) -> None:
        """Continuously drain subprocess stderr so the OS pipe can never fill and deadlock the player."""
        try:
            while stream.read(4096):
                pass
        except OSError:
            pass
        finally:
            AudioOutput._close_stream(stream)

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._running:
                return
            self.backend_name, cmd = self._build_cmd()
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
            # Shrink OS pipe buffer to ~16 KB (≈85 ms) so mute/tab-switch response stays snappy
            # while still letting PipeWire lock cleanly onto the soundcard clock via blocking writes.
            if proc.stdin is not None:
                try:
                    fcntl.fcntl(proc.stdin.fileno(), _F_SETPIPE_SZ, _PIPE_TARGET_BYTES)
                except OSError:
                    pass
            # Brief health check so bad flags or audio-server failures are never silent
            time.sleep(self.START_HEALTH_CHECK_SEC)
            if proc.poll() is not None:
                err = ""
                if proc.stderr is not None:
                    try:
                        err = proc.stderr.read().decode(errors="replace").strip()
                    except OSError:
                        pass
                self._close_stream(proc.stdin)
                self._close_stream(proc.stderr)
                raise RuntimeError(f"音频输出启动失败 ({self.backend_name}): {err}")

            self._proc = proc
            if proc.stderr is not None:
                threading.Thread(
                    target=self._drain_stderr_bg,
                    args=(proc.stderr,),
                    name="audio-stderr-drain",
                    daemon=True,
                ).start()

            with self._buf_lock:
                self._pcm_buf.clear()
                self._read_pos = 0
                self._priming = True
            self._running = True
            self._error = None
            self._thread = threading.Thread(target=self._writer_loop, args=(proc,), name="audio-out", daemon=True)
            self._thread.start()

    def _fade_pcm_bytes(self, raw: bytes, fade_in: bool) -> bytes:
        n_frames = len(raw) // self._frame_bytes
        if n_frames <= 1:
            return raw
        ramp_frames = min(n_frames, max(2, int(round(self.sample_rate * self.FADE_SEC))))
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(n_frames, self.channels)
        if fade_in:
            ramp = np.linspace(0.0, 1.0, ramp_frames, dtype=np.float32)[:, None]
            arr[:ramp_frames] *= ramp
        else:
            ramp = np.linspace(1.0, 0.0, ramp_frames, dtype=np.float32)[:, None]
            arr[-ramp_frames:] *= ramp
        return np.clip(arr, -32768.0, 32767.0).astype("<i2").tobytes()

    def _consume_locked(self, nbytes: int) -> bytes:
        start = self._read_pos
        end = start + nbytes
        chunk = bytes(self._pcm_buf[start:end])
        self._read_pos = end
        if self._read_pos >= len(self._pcm_buf):
            self._pcm_buf.clear()
            self._read_pos = 0
        elif self._read_pos >= self._COMPACT_THRESHOLD:
            del self._pcm_buf[: self._read_pos]
            self._read_pos = 0
        return chunk

    def _next_chunk(self) -> bytes:
        fade_mode: Optional[bool] = None
        pad_silence = False
        with self._buf_lock:
            avail = len(self._pcm_buf) - self._read_pos
            if self._priming:
                if avail < self._prefill_bytes:
                    return self._silence_chunk
                self._priming = False
                chunk = self._consume_locked(self._chunk_bytes)
                fade_mode = True
            elif avail >= self._chunk_bytes:
                return self._consume_locked(self._chunk_bytes)
            else:
                # Upstream ran dry -> smoothly fade out any partial tail and enter auto-priming
                self._priming = True
                aligned = (avail // self._frame_bytes) * self._frame_bytes
                if aligned > 0:
                    chunk = bytes(self._pcm_buf[self._read_pos : self._read_pos + aligned])
                    self._pcm_buf.clear()
                    self._read_pos = 0
                    fade_mode = False
                    pad_silence = True
                else:
                    self._pcm_buf.clear()
                    self._read_pos = 0
                    return self._silence_chunk

        faded = self._fade_pcm_bytes(chunk, fade_in=bool(fade_mode))
        if pad_silence:
            return faded + bytes(self._chunk_bytes - len(faded))
        return faded

    def _writer_loop(self, proc: subprocess.Popen) -> None:
        if proc is None or proc.stdin is None:
            if self._proc is proc:
                self._running = False
            return
        stdin = proc.stdin
        try:
            while self._running and self._proc is proc:
                chunk = self._next_chunk()
                try:
                    stdin.write(chunk)
                except (BrokenPipeError, OSError, ValueError) as exc:
                    if self._running and self._proc is proc:
                        self._error = str(exc)
                    break
        finally:
            if self._proc is proc:
                self._running = False

    def flush(self) -> None:
        """Clear queued audio immediately and re-enter auto-priming on resume."""
        with self._buf_lock:
            self._pcm_buf.clear()
            self._read_pos = 0
            self._priming = True

    def write(self, audio_f32: np.ndarray) -> None:
        if not self._running or audio_f32.size == 0:
            return
        pcm, _ = float32_to_pcm16_bytes(audio_f32, channels=self.channels)
        if not pcm:
            return
        with self._buf_lock:
            self._pcm_buf.extend(pcm)
            avail = len(self._pcm_buf) - self._read_pos
            if avail > self._max_buf_bytes:
                excess = avail - self._trim_target_bytes
                excess = (excess // self._frame_bytes) * self._frame_bytes
                if excess > 0:
                    self._read_pos += excess
                    if self._read_pos >= self._COMPACT_THRESHOLD:
                        del self._pcm_buf[: self._read_pos]
                        self._read_pos = 0

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._running = False
            self.flush()
            proc = self._proc
            self._proc = None
            if proc is not None:
                # Terminate player first so any blocking stdin.write() wakes up immediately with BrokenPipeError
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            if self._thread is not None:
                self._thread.join(timeout=1.0)
                self._thread = None
            if proc is not None:
                self._close_stream(proc.stdin)
                self._close_stream(proc.stderr)


class WavRecorder:
    """Thread-safe streaming 16-bit stereo/mono WAV recorder."""

    def __init__(self, output_dir: str, sample_rate: int = 48_000, channels: int = 2) -> None:
        self.output_dir = output_dir
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self._lock = threading.Lock()
        self._wf: Optional[wave.Wave_write] = None
        self.filepath: Optional[str] = None
        self.started_at: float = 0.0
        self.samples_written: int = 0

    @property
    def active(self) -> bool:
        return self._wf is not None

    @property
    def duration_sec(self) -> float:
        with self._lock:
            if self._wf is None:
                return 0.0
            return self.samples_written / float(self.sample_rate)

    def start(self, freq_hz: int, mode: str, custom_path: Optional[str] = None) -> str:
        with self._lock:
            if self._wf is not None:
                self._close_locked()
            if custom_path:
                path = os.path.abspath(custom_path)
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            else:
                os.makedirs(self.output_dir, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                freq_mhz = freq_hz / 1e6
                fname = f"sdr_{freq_mhz:.3f}MHz_{mode}_{ts}.wav"
                path = os.path.join(self.output_dir, fname)
            wf = wave.open(path, "wb")
            wf.setnchannels(self.channels)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            self._wf = wf
            self.filepath = path
            self.started_at = time.time()
            self.samples_written = 0
            return path

    def write(self, audio_f32: np.ndarray) -> None:
        if self._wf is None or audio_f32.size == 0:
            return
        pcm, n_frames = float32_to_pcm16_bytes(audio_f32, channels=self.channels)
        with self._lock:
            if self._wf is not None:
                try:
                    self._wf.writeframes(pcm)
                    self.samples_written += n_frames
                except OSError:
                    self._close_locked()

    def _close_locked(self) -> Optional[str]:
        path = self.filepath
        if self._wf is not None:
            try:
                self._wf.close()
            except Exception:
                pass
            self._wf = None
        return path

    def stop(self) -> Optional[str]:
        with self._lock:
            return self._close_locked()
