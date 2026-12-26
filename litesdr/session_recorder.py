"""Synchronized Dual-Stream Pre-Record & Continuous Session Recorder (.wav + .sdrraw)
with multi-segment frequency/mode timeline tracking, on-demand microscope-grade
viewport spectrogram rendering, and offline raw-IQ re-demodulation.

Each recorded session produces cleanly 2 files in `recordings/`:
  1. `rec_YYYYMMDD_HHMMSS.wav`    — 48 kHz 16-bit mono audio as heard live
  2. `rec_YYYYMMDD_HHMMSS.sdrraw` — Self-describing Raw IQ + JSON timeline footer
     Format: [8B magic "LSDRRAW1"][8B uint64 iq_len][raw IQ payload][UTF-8 JSON footer]
"""

from __future__ import annotations

import base64
import collections
import functools
import json
import math
import os
import struct
import threading
import time
import wave
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import numpy as np
from scipy.fft import fft as _sp_fft

from .audio_stream import float32_to_pcm16_bytes
from .dsp import (
    StatefulFIRDecimator,
    build_complex_decimator_chain,
    freq_shift_iq,
    get_hann_window,
)
from .gpu_ai import render_demod_preview_wav
from .recording_store import (
    HEADER_SIZE,
    RAW_MAGIC,
    WF_DB_MAX,
    WF_DB_MIN,
    RecordingStore,
    complex_to_ci16_bytes,
    complex_to_cu8_bytes,
    decode_raw_bytes,
    read_sdrraw_footer,
)

if TYPE_CHECKING:
    from .gpu_ai import GPUNeuralEngine

_SPEC_CONTIG_READ_MAX_BYTES = 24 * 1024 * 1024
_SPEC_FFT_WORKERS = min(4, os.cpu_count() or 2)


@functools.lru_cache(maxsize=16)
def _cached_sdrraw_footer(raw_path: str, mtime_ns: int, size_bytes: int) -> dict[str, Any]:
    return read_sdrraw_footer(raw_path)


def _load_sdrraw_footer_cached(raw_path: str) -> dict[str, Any]:
    st = os.stat(raw_path)
    return _cached_sdrraw_footer(raw_path, st.st_mtime_ns, st.st_size)


class _IQRingItem(NamedTuple):
    ts: float
    raw_bytes: bytes
    rec_center: int
    iq_sr: int
    state_snap: dict[str, Any]


class _AudioRingItem(NamedTuple):
    ts: float
    pcm_bytes: bytes
    n_frames: int


class SessionRecorder:
    """Always-on Pre-Recording Ring Buffer + Seamless Continuous Dual-File (.wav + .sdrraw) Recorder.

    Lifecycle:
    - When `pre_record_enabled = True` and not actively recording: rolls synced Audio + Raw IQ
      + State Timeline in memory for the last `pre_record_sec` seconds.
    - `save_prerecord()`: dumps the buffered last `pre_record_sec` to disk (.wav + .sdrraw),
      while pre-recording keeps rolling seamlessly.
    - `start_continuous(include_prerecord=True)`: flushes pre-record buffer into a new (.wav + .sdrraw)
      pair and continues streaming live Audio + Raw IQ + State Timeline to disk.
    - `stop_continuous()`: finalizes (.wav + .sdrraw), indexes in SQLite, and automatically resumes
      pre-record buffering (when `pre_record_enabled` is True).
    """

    def __init__(self, recordings_dir: str, audio_rate: int = 48_000, channels: int = 1) -> None:
        self.recordings_dir = recordings_dir
        self.audio_rate = int(audio_rate)
        self.channels = int(channels)
        self.store = RecordingStore(recordings_dir)

        self._lock = threading.RLock()

        # Configurable settings (applies to BOTH pre-record & continuous recording!)
        self.pre_record_enabled: bool = True
        self.pre_record_sec: float = 30.0
        self.iq_bandwidth_hz: int = 0   # 0 = full span lossless cu8; 8k..3.2M = VFO baseband ci16_le
        self.iq_mode: str = "full_span"

        # Rolling pre-record ring buffers (with O(1) tracked byte sizes)
        self._iq_ring: collections.deque[_IQRingItem] = collections.deque()
        self._audio_ring: collections.deque[_AudioRingItem] = collections.deque()
        self._iq_ring_bytes: int = 0
        self._audio_ring_bytes: int = 0

        # Narrowband VFO baseband decimator chain (used when iq_bandwidth_hz > 0)
        self._vfo_decims: list[StatefulFIRDecimator] = []
        self._vfo_decim_key: tuple[int, int] = (0, 0)
        self._vfo_decim_out_sr: int = 0
        self._vfo_phase: float = 0.0

        # Active continuous recording session state
        self._active: bool = False
        self._wf_writer: Optional[wave.Wave_write] = None
        self._raw_file_obj = None
        self._cur_wav_name: Optional[str] = None
        self._cur_raw_name: Optional[str] = None
        self._cur_created_at: str = ""
        self._cur_trigger_type: str = "manual_continuous"
        self._cur_iq_mode: str = "full_span"
        self._cur_iq_bw_hz: int = 0
        self._cur_iq_format: str = "cu8"
        self._cur_t0_mono: float = 0.0
        self._cur_pre_included_sec: float = 0.0
        self._cur_iq_bytes_written: int = 0
        self._cur_audio_frames_written: int = 0
        self._cur_segments: list[dict[str, Any]] = []
        self._suspended_for_sentinel: bool = False

    @property
    def active(self) -> bool:
        return self._active

    @property
    def needs_audio(self) -> bool:
        return (self._active or self.pre_record_enabled) and not self._suspended_for_sentinel

    @property
    def duration_sec(self) -> float:
        with self._lock:
            if not self._active:
                return 0.0
            if self._cur_audio_frames_written > 0:
                return self._cur_audio_frames_written / float(self.audio_rate)
            return max(0.0, time.monotonic() - self._cur_t0_mono)

    @property
    def buffered_sec(self) -> float:
        with self._lock:
            if not self._iq_ring:
                return 0.0
            return max(0.0, min(self.pre_record_sec, self._iq_ring[-1].ts - self._iq_ring[0].ts))

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._active,
                "state": "recording" if self._active else ("buffering" if (self.pre_record_enabled and not self._suspended_for_sentinel) else "idle"),
                "duration_sec": round(self.duration_sec, 1),
                "pre_record_enabled": self.pre_record_enabled,
                "pre_record_sec": self.pre_record_sec,
                "buffered_sec": round(self.buffered_sec, 1),
                "buffer_mb": round((self._iq_ring_bytes + self._audio_ring_bytes) / (1024 * 1024), 1),
                "iq_mode": self.iq_mode,
                "iq_bandwidth_hz": self.iq_bandwidth_hz,
                "pre_included_sec": round(self._cur_pre_included_sec, 1) if self._active else 0.0,
                "segment_count": len(self._cur_segments) if self._active else 0,
                "band_count": RecordingStore.count_rf_bands(self._cur_segments, iq_mode=self._cur_iq_mode) if self._active else 0,
                "wav_file": self._cur_wav_name if self._active else None,
                "raw_file": self._cur_raw_name if self._active else None,
            }

    @staticmethod
    def _mode_tag_for_bw(bw_hz: int) -> str:
        if bw_hz <= 0:
            return "full_span"
        return f"vfo_{max(1, bw_hz // 1000)}k"

    def _reset_nb_dsp_locked(self) -> None:
        self._vfo_decims = []
        self._vfo_decim_key = (0, 0)

    def configure(
        self,
        pre_record_enabled: Optional[bool] = None,
        pre_record_sec: Optional[float] = None,
        iq_mode: Optional[str] = None,
        iq_bandwidth_hz: Optional[int] = None,
    ) -> dict[str, Any]:
        with self._lock:
            if pre_record_enabled is not None:
                self.pre_record_enabled = bool(pre_record_enabled)
                if not self.pre_record_enabled:
                    self._clear_rings_locked()
            if pre_record_sec is not None:
                self.pre_record_sec = max(5.0, min(180.0, float(pre_record_sec)))
                self._trim_rings_locked(time.monotonic())

            new_bw: Optional[int] = None
            if iq_bandwidth_hz is not None:
                bw_i = int(iq_bandwidth_hz)
                new_bw = 0 if bw_i <= 0 else max(8_000, min(3_200_000, bw_i))
            elif iq_mode is not None:
                if iq_mode == "full_span":
                    new_bw = 0
                elif iq_mode == "vfo_240k":
                    new_bw = 240_000

            if new_bw is not None and new_bw != self.iq_bandwidth_hz:
                self.iq_bandwidth_hz = new_bw
                self.iq_mode = self._mode_tag_for_bw(new_bw)
                if not self._active:
                    self._clear_rings_locked()
                    self._reset_nb_dsp_locked()
        return self.get_status()

    def set_sentinel_suspended(self, suspended: bool) -> None:
        pending_record: Optional[tuple[dict[str, Any], str, str]] = None
        with self._lock:
            self._suspended_for_sentinel = bool(suspended)
            if suspended:
                if self._active:
                    pending_record = self._close_active_files_locked()
                self._clear_rings_locked()
        if pending_record is not None:
            self._index_closed_session(*pending_record)

    def _clear_rings_locked(self) -> None:
        self._iq_ring.clear()
        self._audio_ring.clear()
        self._iq_ring_bytes = 0
        self._audio_ring_bytes = 0

    def _trim_rings_locked(self, now: float) -> None:
        cutoff = now - self.pre_record_sec - 0.5
        while self._iq_ring and self._iq_ring[0].ts < cutoff:
            self._iq_ring_bytes -= len(self._iq_ring.popleft().raw_bytes)
        while self._audio_ring and self._audio_ring[0].ts < cutoff:
            self._audio_ring_bytes -= len(self._audio_ring.popleft().pcm_bytes)

    @staticmethod
    def _selection_center_hz(st: dict[str, Any]) -> int:
        """Return the true frequency center of the current VFO passband selection."""
        tuned = int(st["tuned_hz"])
        mode = str(st.get("mode", "")).upper()
        bw = int(st.get("bandwidth_hz", 0))
        if mode == "USB":
            return tuned + bw // 2
        if mode == "LSB":
            return tuned - bw // 2
        return tuned

    def _pack_iq_for_bw(
        self, iq: np.ndarray, state_snap: dict[str, Any], bw_hz: int
    ) -> tuple[bytes, int, int]:
        sr = int(state_snap["sample_rate_hz"])
        hw_center = int(state_snap["center_hz"])
        if bw_hz <= 0:
            return complex_to_cu8_bytes(iq), sr, hw_center

        # Narrowband mode: determine output sample rate first, then clamp window center
        # inside [hw_center - (sr - out_sr)/2, hw_center + (sr - out_sr)/2] so edge VFOs
        # slide inward cleanly against the hardware span boundary (zero black zone, zero aliasing).
        if bw_hz >= sr:
            out_sr = sr
        else:
            key = (sr, int(bw_hz))
            if self._vfo_decim_key != key:
                self._vfo_decims, self._vfo_decim_out_sr = build_complex_decimator_chain(sr, int(bw_hz), min_rate_hz=8_000)
                self._vfo_decim_key = key
            out_sr = self._vfo_decim_out_sr

        sel_center = self._selection_center_hz(state_snap)
        max_shift = max(0, (sr - out_sr) // 2)
        clamped_shift = max(-max_shift, min(max_shift, sel_center - hw_center))
        rec_center = hw_center + clamped_shift

        shifted, self._vfo_phase = freq_shift_iq(iq, float(clamped_shift), sr, self._vfo_phase)

        if bw_hz >= sr:
            return complex_to_ci16_bytes(shifted), out_sr, rec_center

        bb = shifted
        for dec in self._vfo_decims:
            bb = dec.process(bb)
            if bb.size == 0:
                return b"", out_sr, rec_center
        return complex_to_ci16_bytes(bb), out_sr, rec_center

    @staticmethod
    def _append_segment(
        segments: list[dict[str, Any]],
        t_rel: float,
        byte_start: int,
        byte_len: int,
        iq_sr: int,
        rec_center: int,
        st: dict[str, Any],
    ) -> None:
        key_fields = ("center_hz", "tuned_hz", "sample_rate_hz", "mode", "bandwidth_hz", "gain_db", "ai_denoise")
        if segments:
            last = segments[-1]
            same = (
                last["iq_sample_rate"] == iq_sr
                and last.get("rec_center_hz", last["tuned_hz"]) == rec_center
                and all(last.get(k) == st.get(k) for k in key_fields)
            )
            if same:
                last["t_end"] = round(t_rel, 3)
                last["iq_byte_end"] = byte_start + byte_len
                return
            last["t_end"] = round(t_rel, 3)

        segments.append(
            {
                "idx": len(segments),
                "t_start": round(t_rel, 3),
                "t_end": round(t_rel, 3),
                "iq_byte_start": byte_start,
                "iq_byte_end": byte_start + byte_len,
                "iq_sample_rate": int(iq_sr),
                "rec_center_hz": int(rec_center),
                "center_hz": int(st["center_hz"]),
                "tuned_hz": int(st["tuned_hz"]),
                "vfo_offset_hz": round(float(st["vfo_offset_hz"]), 1),
                "sample_rate_hz": int(st["sample_rate_hz"]),
                "mode": str(st["mode"]),
                "bandwidth_hz": int(st["bandwidth_hz"]),
                "gain_db": st.get("gain_db"),
                "ai_denoise": bool(st.get("ai_denoise", False)),
            }
        )

    def _build_session_meta(
        self,
        *,
        created_at: str,
        ended_at: str,
        trigger_type: str,
        iq_mode: str,
        iq_format: str,
        duration_sec: float,
        pre_record_included_sec: float,
        wav_file: str,
        raw_file: str,
        segments: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "version": 2,
            "created_at": created_at,
            "ended_at": ended_at,
            "trigger_type": trigger_type,
            "iq_mode": iq_mode,
            "iq_format": iq_format,
            "duration_sec": round(duration_sec, 2),
            "pre_record_included_sec": round(pre_record_included_sec, 2),
            "audio_sample_rate": self.audio_rate,
            "audio_channels": self.channels,
            "wav_file": wav_file,
            "raw_file": raw_file,
            "segments": segments,
        }

    @staticmethod
    def _write_sdrraw_footer(f_raw, meta: dict[str, Any], iq_bytes_written: int) -> None:
        footer_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        f_raw.write(footer_bytes)
        f_raw.seek(8)
        f_raw.write(struct.pack("<Q", iq_bytes_written))

    # ------------------------------------------------------------------
    # Live Ingestion (called by RX loop & Async Audio Worker)
    # ------------------------------------------------------------------
    def push_iq(self, iq: np.ndarray, state_snap: dict[str, Any]) -> None:
        """Feed live IQ chunk + current tuning state."""
        if iq.size == 0:
            return
        now = time.monotonic()
        with self._lock:
            if self._suspended_for_sentinel:
                return
            if not self._active and not self.pre_record_enabled:
                return

            bw_hz = self._cur_iq_bw_hz if self._active else self.iq_bandwidth_hz
            raw_bytes, iq_sr, rec_center = self._pack_iq_for_bw(iq, state_snap, bw_hz)
            if not raw_bytes:
                return

            if self._active and self._raw_file_obj is not None:
                t_rel = max(0.0, now - self._cur_t0_mono)
                b_start = self._cur_iq_bytes_written
                try:
                    self._raw_file_obj.write(raw_bytes)
                except OSError:
                    return
                self._cur_iq_bytes_written += len(raw_bytes)
                self._append_segment(
                    self._cur_segments, t_rel, b_start, len(raw_bytes), iq_sr, rec_center, state_snap
                )
            elif self.pre_record_enabled:
                self._iq_ring.append(_IQRingItem(now, raw_bytes, rec_center, iq_sr, dict(state_snap)))
                self._iq_ring_bytes += len(raw_bytes)
                self._trim_rings_locked(now)

    def push_audio(self, audio_f32: np.ndarray) -> None:
        """Feed live post-processed audio chunk (48 kHz, synced with speaker output)."""
        if audio_f32.size == 0:
            return
        now = time.monotonic()
        pcm, n_frames = float32_to_pcm16_bytes(audio_f32, channels=self.channels)
        with self._lock:
            if self._suspended_for_sentinel:
                return
            if self._active and self._wf_writer is not None:
                self._wf_writer.writeframes(pcm)
                self._cur_audio_frames_written += n_frames
            elif self.pre_record_enabled:
                self._audio_ring.append(_AudioRingItem(now, pcm, n_frames))
                self._audio_ring_bytes += len(pcm)
                self._trim_rings_locked(now)

    # ------------------------------------------------------------------
    # Save Pre-Record / Start Continuous / Stop Continuous
    # ------------------------------------------------------------------
    def _collect_prerecord_window_locked(
        self,
    ) -> tuple[list[_IQRingItem], list[_AudioRingItem], float]:
        if not self._iq_ring:
            return [], [], time.monotonic()
        end_ts = self._iq_ring[-1].ts
        min_ts = end_ts - self.pre_record_sec
        iq_items = [x for x in self._iq_ring if x.ts >= min_ts]
        if not iq_items:
            return [], [], end_ts
        start_ts = iq_items[0].ts
        aud_items = [x for x in self._audio_ring if x.ts >= start_ts - 0.12]
        return iq_items, aud_items, start_ts

    def _unique_session_base(self, prefix: str) -> str:
        base = prefix
        idx = 2
        while os.path.exists(os.path.join(self.recordings_dir, f"{base}.sdrraw")) or os.path.exists(
            os.path.join(self.recordings_dir, f"{base}.wav")
        ):
            base = f"{prefix}_{idx}"
            idx += 1
        return base

    def _open_wav_writer(self, wav_path: str) -> wave.Wave_write:
        wf = wave.open(wav_path, "wb")
        wf.setnchannels(self.channels)
        wf.setsampwidth(2)
        wf.setframerate(self.audio_rate)
        return wf

    def save_prerecord(self) -> dict[str, Any]:
        """Save the buffered pre-record window directly to (.wav + .sdrraw) without interrupting buffering."""
        with self._lock:
            if self._active:
                raise RuntimeError("当前正在连续录制中，停止录制时会自动保存完整记录")
            if not self.pre_record_enabled:
                raise RuntimeError("预录制开关未开启")
            iq_items, aud_items, start_ts = self._collect_prerecord_window_locked()
            if not iq_items:
                raise RuntimeError("预录缓冲尚无足够数据，请等待 1~2 秒")
            end_ts = iq_items[-1].ts
            dur = max(0.1, end_ts - start_ts)
            iq_mode = self.iq_mode
            iq_fmt = "cu8" if iq_mode == "full_span" else "ci16_le"

        ts_file = time.strftime("%Y%m%d_%H%M%S")
        ts_str = time.strftime("%Y-%m-%d %H:%M:%S")
        base_name = self._unique_session_base(f"rec_{ts_file}_pre")
        wav_name = f"{base_name}.wav"
        raw_name = f"{base_name}.sdrraw"
        wav_path = os.path.join(self.recordings_dir, wav_name)
        raw_path = os.path.join(self.recordings_dir, raw_name)

        aud_frames = 0
        with self._open_wav_writer(wav_path) as wf:
            for item in aud_items:
                wf.writeframes(item.pcm_bytes)
                aud_frames += item.n_frames

        segments: list[dict[str, Any]] = []
        iq_bytes_written = 0

        with open(raw_path, "wb") as f_raw:
            f_raw.write(RAW_MAGIC + struct.pack("<Q", 0))
            for item in iq_items:
                t_rel = max(0.0, item.ts - start_ts)
                self._append_segment(
                    segments, t_rel, iq_bytes_written, len(item.raw_bytes), item.iq_sr, item.rec_center, item.state_snap
                )
                f_raw.write(item.raw_bytes)
                iq_bytes_written += len(item.raw_bytes)
            actual_dur = max(dur, aud_frames / float(self.audio_rate) if aud_frames > 0 else dur)
            if segments:
                segments[-1]["t_end"] = round(actual_dur, 3)

            meta = self._build_session_meta(
                created_at=ts_str,
                ended_at=ts_str,
                trigger_type="prerecord_only",
                iq_mode=iq_mode,
                iq_format=iq_fmt,
                duration_sec=actual_dur,
                pre_record_included_sec=actual_dur,
                wav_file=wav_name,
                raw_file=raw_name,
                segments=segments,
            )
            self._write_sdrraw_footer(f_raw, meta, iq_bytes_written)

        return self.store.add_session(meta, os.path.getsize(wav_path), os.path.getsize(raw_path))

    def start_continuous(self, include_prerecord: bool = True) -> dict[str, Any]:
        """Begin continuous dual-file (.wav + .sdrraw) recording, optionally seeded with pre-record buffer."""
        with self._lock:
            if self._active:
                return self.get_status()
            iq_items: list[_IQRingItem] = []
            aud_items: list[_AudioRingItem] = []
            now = time.monotonic()
            start_ts = now
            pre_sec = 0.0

            if include_prerecord and self.pre_record_enabled and self._iq_ring:
                iq_items, aud_items, start_ts = self._collect_prerecord_window_locked()
                if iq_items:
                    pre_sec = max(0.0, iq_items[-1].ts - start_ts)

            ts_file = time.strftime("%Y%m%d_%H%M%S")
            created_at = time.strftime("%Y-%m-%d %H:%M:%S")
            base_name = self._unique_session_base(f"rec_{ts_file}")
            wav_name = f"{base_name}.wav"
            raw_name = f"{base_name}.sdrraw"
            iq_mode = self.iq_mode
            iq_bw_hz = self.iq_bandwidth_hz
            iq_fmt = "cu8" if iq_mode == "full_span" else "ci16_le"
            trigger_type = "prerecord_continuous" if pre_sec > 0.1 else "manual_continuous"

            wav_path = os.path.join(self.recordings_dir, wav_name)
            raw_path = os.path.join(self.recordings_dir, raw_name)

            wf: Optional[wave.Wave_write] = None
            f_raw = None
            segments: list[dict[str, Any]] = []
            iq_bytes_written = 0
            audio_frames_written = 0
            try:
                wf = self._open_wav_writer(wav_path)
                for item in aud_items:
                    wf.writeframes(item.pcm_bytes)
                    audio_frames_written += item.n_frames

                f_raw = open(raw_path, "wb")
                f_raw.write(RAW_MAGIC + struct.pack("<Q", 0))
                for item in iq_items:
                    t_rel = max(0.0, item.ts - start_ts)
                    self._append_segment(
                        segments, t_rel, iq_bytes_written, len(item.raw_bytes), item.iq_sr, item.rec_center, item.state_snap
                    )
                    f_raw.write(item.raw_bytes)
                    iq_bytes_written += len(item.raw_bytes)
            except Exception:
                if wf is not None:
                    try:
                        wf.close()
                    except Exception:
                        pass
                if f_raw is not None:
                    try:
                        f_raw.close()
                    except Exception:
                        pass
                for p in (wav_path, raw_path):
                    if os.path.isfile(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
                raise

            self._cur_created_at = created_at
            self._cur_wav_name = wav_name
            self._cur_raw_name = raw_name
            self._cur_iq_mode = iq_mode
            self._cur_iq_bw_hz = iq_bw_hz
            self._cur_iq_format = iq_fmt
            self._cur_trigger_type = trigger_type
            self._cur_t0_mono = start_ts
            self._cur_pre_included_sec = pre_sec
            self._cur_iq_bytes_written = iq_bytes_written
            self._cur_audio_frames_written = audio_frames_written
            self._cur_segments = segments
            self._wf_writer = wf
            self._raw_file_obj = f_raw
            self._active = True
            self._clear_rings_locked()
            return self.get_status()

    def _close_active_files_locked(self) -> Optional[tuple[dict[str, Any], str, str]]:
        """Close active recording handles & reset state under lock; returns `(meta, wav_path, raw_path)` for indexing."""
        if not self._active:
            return None
        self._active = False
        wav_name = self._cur_wav_name
        raw_name = self._cur_raw_name
        wav_path = os.path.join(self.recordings_dir, wav_name) if wav_name else ""
        raw_path = os.path.join(self.recordings_dir, raw_name) if raw_name else ""

        if self._wf_writer is not None:
            try:
                self._wf_writer.close()
            except Exception:
                pass
            self._wf_writer = None

        dur_audio = self._cur_audio_frames_written / float(self.audio_rate) if self._cur_audio_frames_written > 0 else 0.0
        dur_wall = max(0.1, time.monotonic() - self._cur_t0_mono)
        actual_dur = dur_audio if dur_audio > 0.05 else max(dur_audio, dur_wall)
        if self._cur_segments:
            self._cur_segments[-1]["t_end"] = round(actual_dur, 3)

        meta = self._build_session_meta(
            created_at=self._cur_created_at,
            ended_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            trigger_type=self._cur_trigger_type,
            iq_mode=self._cur_iq_mode,
            iq_format=self._cur_iq_format,
            duration_sec=actual_dur,
            pre_record_included_sec=self._cur_pre_included_sec,
            wav_file=wav_name or "",
            raw_file=raw_name or "",
            segments=self._cur_segments,
        )

        if self._raw_file_obj is not None:
            try:
                actual_iq_bytes = max(0, int(self._raw_file_obj.tell()) - HEADER_SIZE)
                self._write_sdrraw_footer(self._raw_file_obj, meta, actual_iq_bytes)
                self._raw_file_obj.close()
            except Exception:
                pass
            self._raw_file_obj = None

        self._cur_wav_name = None
        self._cur_raw_name = None
        self._clear_rings_locked()
        self._reset_nb_dsp_locked()
        return (meta, wav_path, raw_path) if (wav_path and raw_path) else None

    def _index_closed_session(self, meta: dict[str, Any], wav_path: str, raw_path: str) -> Optional[dict[str, Any]]:
        if os.path.isfile(wav_path) and os.path.isfile(raw_path):
            return self.store.add_session(meta, os.path.getsize(wav_path), os.path.getsize(raw_path))
        return None

    def stop_continuous(self) -> Optional[dict[str, Any]]:
        """Stop active continuous recording, save (.wav + .sdrraw), and auto-return to pre-recording."""
        with self._lock:
            closed = self._close_active_files_locked()
        if closed is None:
            return None
        return self._index_closed_session(*closed)

    # ------------------------------------------------------------------
    # Offline Replay: On-Demand Microscope Spectrogram & Slice Re-Demod
    # ------------------------------------------------------------------
    @staticmethod
    def _coalesce_rf_blocks(
        segs: list[dict[str, Any]],
        iq_mode: str,
        duration_sec: float,
    ) -> list[dict[str, Any]]:
        is_full = (not iq_mode) or (iq_mode == "full_span")
        blocks: list[dict[str, Any]] = []
        for seg in segs:
            sr = int(seg.get("iq_sample_rate") or seg.get("sample_rate_hz") or 2_400_000)
            c_hz = int(seg["center_hz"]) if is_full else int(seg.get("rec_center_hz", seg["tuned_hz"]))
            t0 = float(seg.get("t_start", 0.0))
            t1 = float(seg.get("t_end", t0))
            b0 = int(seg.get("iq_byte_start", 0))
            b1 = int(seg.get("iq_byte_end", b0))
            if (
                blocks
                and blocks[-1]["center_hz"] == c_hz
                and blocks[-1]["sr"] == sr
                and b0 == blocks[-1]["byte_end"]
            ):
                blocks[-1]["t_end"] = max(blocks[-1]["t_end"], t1)
                blocks[-1]["byte_end"] = b1
            else:
                blocks.append(
                    {
                        "center_hz": c_hz,
                        "sr": sr,
                        "f_min": float(c_hz - sr * 0.5),
                        "f_max": float(c_hz + sr * 0.5),
                        "t_start": t0,
                        "t_end": t1,
                        "byte_start": b0,
                        "byte_end": b1,
                    }
                )
        if blocks and duration_sec > blocks[-1]["t_end"]:
            blocks[-1]["t_end"] = duration_sec
        return blocks

    @staticmethod
    def _resample_spec_cols(
        sub_db: np.ndarray,
        b0_raw: np.ndarray,
        b1_raw: np.ndarray,
        m_lo: int,
        bins_per_px: float,
    ) -> np.ndarray:
        """Map cropped dB FFT rows `(k, m_cnt)` onto output viewport columns `(k, w_cnt)`."""
        m_cnt = sub_db.shape[1]
        if bins_per_px > 1.25 and m_cnt > 1:
            starts = np.clip(np.floor(b0_raw - m_lo).astype(np.intp), 0, m_cnt - 1)
            end_m = min(m_cnt, max(int(starts[-1]) + 1, int(math.ceil(float(b1_raw[-1]) - m_lo))))
            if starts.size == 1 or bool(np.all(starts[1:] > starts[:-1])):
                s0 = int(starts[0])
                return np.maximum.reduceat(sub_db[:, s0:end_m], starts - s0, axis=1)
            i0 = starts
            i1 = np.clip(np.ceil(b1_raw - m_lo).astype(np.intp), i0 + 1, m_cnt)
            return np.column_stack([np.max(sub_db[:, a:c], axis=1) for a, c in zip(i0.tolist(), i1.tolist())])
        bf = np.clip((b0_raw + b1_raw) * 0.5 - m_lo, 0.0, float(m_cnt - 1))
        i0 = np.floor(bf).astype(np.intp)
        i1 = np.minimum(m_cnt - 1, i0 + 1)
        frac = (bf - i0).astype(np.float32)
        return sub_db[:, i0] * (1.0 - frac) + sub_db[:, i1] * frac

    def render_viewport_spectrogram(
        self,
        session_id: str,
        t_start: Optional[float] = None,
        t_end: Optional[float] = None,
        f_start: Optional[float] = None,
        f_end: Optional[float] = None,
        width: int = 960,
        height: int = 320,
    ) -> dict[str, Any]:
        """Compute an on-demand microscope-grade viewport spectrogram directly from `.sdrraw` raw IQ.

        Automatically chooses the optimal power-of-2 FFT size up to 65536 (36.6 Hz RBW @ 2.4 MHz)
        for the requested frequency zoom, reading only the required time slices via seek().
        Encoded as `uint8` grid: `0` = unrecorded black region, `1..255` = [WF_DB_MIN, WF_DB_MAX] dBFS.
        """
        sid = str(session_id)
        sess = self.store.get_session(sid, include_waterfall=False)
        if not sess:
            raise ValueError(f"Recording session {sid} not found")
        raw_path = os.path.join(self.recordings_dir, sess["raw_file"])
        if not os.path.isfile(raw_path):
            raise FileNotFoundError("原始记录文件 (.sdrraw) 不存在")

        footer = _load_sdrraw_footer_cached(raw_path)
        segs = footer.get("segments") or []
        iq_format = str(footer.get("iq_format", "cu8"))
        iq_mode = str(footer.get("iq_mode", "full_span"))
        bps = 2 if iq_format == "cu8" else 4
        dur = max(0.05, float(footer.get("duration_sec", sess.get("duration_sec", 0.5))))

        blocks = self._coalesce_rf_blocks(segs, iq_mode, dur)
        out_cols = max(128, min(1400, int(width)))
        req_rows = max(48, min(400, int(height)))

        if not blocks:
            empty = np.zeros((req_rows, out_cols), dtype=np.uint8)
            return {
                "session_id": sid,
                "t_start": 0.0,
                "t_end": dur,
                "f_start": float(f_start or 98e6),
                "f_end": float(f_end or 102e6),
                "rows": req_rows,
                "cols": out_cols,
                "db_min": WF_DB_MIN,
                "db_max": WF_DB_MAX,
                "fft_size": 0,
                "rbw_hz": 0.0,
                "spec_b64": base64.b64encode(empty.tobytes()).decode("ascii"),
            }

        global_f0 = min(b["f_min"] for b in blocks)
        global_f1 = max(b["f_max"] for b in blocks)
        vt0 = max(0.0, float(t_start)) if t_start is not None else 0.0
        vt1 = min(dur, max(vt0 + 0.02, float(t_end))) if t_end is not None else dur
        vf0 = float(f_start) if f_start is not None else global_f0
        vf1 = max(vf0 + 500.0, float(f_end)) if f_end is not None else global_f1
        view_span_f = vf1 - vf0

        visible_blocks: list[dict[str, Any]] = []
        for b in blocks:
            if b["t_end"] <= vt0 or b["t_start"] >= vt1:
                continue
            if b["f_max"] <= vf0 or b["f_min"] >= vf1:
                continue
            blk_samples = (b["byte_end"] - b["byte_start"]) // bps
            if blk_samples < 64:
                continue
            max_pow2 = 1 << max(6, int(math.floor(math.log2(blk_samples))))
            ideal_fft = max(2048.0, float(b["sr"]) * out_cols / view_span_f)
            target_fft = 1 << max(11, int(math.ceil(math.log2(ideal_fft))))
            fft_n = min(65536, max_pow2, max(64, target_fft))
            visible_blocks.append({**b, "blk_samples": blk_samples, "fft_n": fft_n})

        max_fft = max((b["fft_n"] for b in visible_blocks), default=2048)
        row_cap = 320 if max_fft <= 8192 else (240 if max_fft <= 16384 else (192 if max_fft <= 32768 else 160))
        out_rows = min(req_rows, row_cap)

        grid = np.zeros((out_rows, out_cols), dtype=np.uint8)
        if not visible_blocks:
            return {
                "session_id": sid,
                "t_start": vt0,
                "t_end": vt1,
                "f_start": vf0,
                "f_end": vf1,
                "rows": out_rows,
                "cols": out_cols,
                "db_min": WF_DB_MIN,
                "db_max": WF_DB_MAX,
                "fft_size": 0,
                "rbw_hz": 0.0,
                "spec_b64": base64.b64encode(grid.tobytes()).decode("ascii"),
            }

        row_ts = vt0 + ((np.arange(out_rows, dtype=np.float64) + 0.5) / out_rows) * (vt1 - vt0)
        col_span = view_span_f / float(out_cols)
        db_span = float(WF_DB_MAX - WF_DB_MIN)
        min_rbw = min(b["sr"] / float(b["fft_n"]) for b in visible_blocks)

        with open(raw_path, "rb") as f:
            for b in visible_blocks:
                row_idxs = np.flatnonzero((row_ts >= b["t_start"]) & (row_ts <= b["t_end"]))
                if row_idxs.size == 0:
                    continue
                x_lo = max(0, int(math.floor(((b["f_min"] - vf0) / view_span_f) * out_cols)))
                x_hi = min(out_cols - 1, int(math.ceil(((b["f_max"] - vf0) / view_span_f) * out_cols)) - 1)
                if x_hi < x_lo:
                    continue

                fft_n = int(b["fft_n"])
                blk_samples = int(b["blk_samples"])
                b_dur = max(1e-6, b["t_end"] - b["t_start"])
                k = int(row_idxs.size)

                fracs = np.clip((row_ts[row_idxs] - b["t_start"]) / b_dur, 0.0, 1.0)
                centers = np.rint(fracs * blk_samples).astype(np.int64)
                s0_arr = np.clip(centers - (fft_n // 2), 0, max(0, blk_samples - fft_n))

                frame_bytes = fft_n * bps
                min_s = int(s0_arr.min())
                max_s = int(s0_arr.max()) + fft_n
                span_bytes = (max_s - min_s) * bps

                raw_buf = bytearray(k * frame_bytes)
                mv = memoryview(raw_buf)
                base_off = HEADER_SIZE + int(b["byte_start"])
                if span_bytes <= _SPEC_CONTIG_READ_MAX_BYTES and span_bytes <= k * frame_bytes * 2:
                    f.seek(base_off + min_s * bps)
                    span_raw = f.read(span_bytes)
                    span_mv = memoryview(span_raw)
                    span_len = len(span_raw)
                    for ri, s0 in enumerate(s0_arr.tolist()):
                        off = (s0 - min_s) * bps
                        avail = min(frame_bytes, max(0, span_len - off))
                        if avail > 0:
                            dst = ri * frame_bytes
                            mv[dst : dst + avail] = span_mv[off : off + avail]
                else:
                    for ri, s0 in enumerate(s0_arr.tolist()):
                        f.seek(base_off + s0 * bps)
                        chunk = f.read(frame_bytes)
                        if chunk:
                            dst = ri * frame_bytes
                            mv[dst : dst + len(chunk)] = chunk

                frames = decode_raw_bytes(raw_buf, iq_format).reshape(k, fft_n)
                win, win_norm = get_hann_window(fft_n)
                frames = frames * win[None, :]
                specs = _sp_fft(frames, axis=1, workers=_SPEC_FFT_WORKERS, overwrite_x=True)

                xs = np.arange(x_lo, x_hi + 1, dtype=np.float64)
                f_left = vf0 + xs * col_span
                f_right = f_left + col_span
                b0_raw = ((f_left - b["f_min"]) / b["sr"]) * fft_n
                b1_raw = ((f_right - b["f_min"]) / b["sr"]) * fft_n

                m_lo = max(0, int(math.floor(float(b0_raw[0]))))
                m_hi = min(fft_n - 1, int(math.ceil(float(b1_raw[-1]))))
                unshifted_idx = (np.arange(m_lo, m_hi + 1, dtype=np.intp) + (fft_n // 2)) % fft_n
                sub = specs[:, unshifted_idx]
                inv_norm2 = np.float32(1.0 / (win_norm * win_norm))
                pwr = (sub.real * sub.real + sub.imag * sub.imag) * inv_norm2
                sub_db = (10.0 * np.log10(pwr + 1e-12)).astype(np.float32, copy=False)

                bins_per_px = col_span / (b["sr"] / float(fft_n))
                col_db = self._resample_spec_cols(sub_db, b0_raw, b1_raw, m_lo, bins_per_px)
                norm = np.clip((col_db - WF_DB_MIN) / db_span, 0.0, 1.0)
                q_u8 = (1.0 + np.rint(norm * 254.0)).astype(np.uint8)
                grid[row_idxs[:, None], np.arange(x_lo, x_hi + 1)[None, :]] = q_u8

        return {
            "session_id": sid,
            "t_start": vt0,
            "t_end": vt1,
            "f_start": vf0,
            "f_end": vf1,
            "rows": out_rows,
            "cols": out_cols,
            "db_min": WF_DB_MIN,
            "db_max": WF_DB_MAX,
            "fft_size": max_fft,
            "rbw_hz": round(min_rbw, 1),
            "spec_b64": base64.b64encode(grid.tobytes()).decode("ascii"),
        }

    @staticmethod
    def _extract_slice_iq(
        raw_path: str,
        t_start: float,
        t_end: float,
        target_freq_hz: Optional[int],
    ) -> tuple[np.ndarray, int, float, int, float, float]:
        """Validate time/frequency selection against `.sdrraw` segments and load the corresponding IQ slice."""
        footer = _load_sdrraw_footer_cached(raw_path)
        segs = footer.get("segments", [])
        if not segs:
            raise ValueError("该录制不包含有效频段分段信息")

        iq_format = footer.get("iq_format", "cu8")
        iq_mode = footer.get("iq_mode", "full_span")
        bytes_per_sample = 2 if iq_format == "cu8" else 4

        t0 = max(0.0, float(t_start))
        t1 = min(float(footer.get("duration_sec", t0 + 10.0)), max(t0 + 0.3, float(t_end)))
        # Cap single offline re-demod slice to 45s for snappy web response
        if t1 - t0 > 45.0:
            t1 = t0 + 45.0

        overlapping = [s for s in segs if s["t_end"] > t0 + 1e-3 and s["t_start"] < t1 - 1e-3]
        if not overlapping:
            raise ValueError("所选时段为空白未录制区，请在有效频段内选择")

        if iq_mode == "full_span":
            distinct_rf = {(int(s["center_hz"]), int(s["iq_sample_rate"])) for s in overlapping}
        else:
            distinct_rf = {(int(s.get("rec_center_hz", s["tuned_hz"])), int(s["iq_sample_rate"])) for s in overlapping}
        if len(distinct_rf) > 1:
            raise ValueError("不允许跨频段解调：所选时段跨越了多个不同的中心频率或采样率，会导致声音不连贯，请在单个连续段内选择")

        sr = int(overlapping[0]["iq_sample_rate"])
        ref_center = (
            int(overlapping[0]["center_hz"])
            if iq_mode == "full_span"
            else int(overlapping[0].get("rec_center_hz", overlapping[0]["tuned_hz"]))
        )
        tgt_f = int(target_freq_hz) if target_freq_hz is not None else int(overlapping[0]["tuned_hz"])
        vfo_off = float(tgt_f - ref_center)
        max_off = sr * 0.48
        if abs(vfo_off) > max_off:
            raise ValueError(
                f"目标频率 {tgt_f/1e6:.4f} MHz 落在空白未录制区（该段有效范围 "
                f"{(ref_center-max_off)/1e6:.3f} ~ {(ref_center+max_off)/1e6:.3f} MHz）"
            )

        block_t0 = float(overlapping[0]["t_start"])
        block_t1 = max(block_t0 + 0.01, float(overlapping[-1]["t_end"]))
        clip_t0 = max(block_t0, t0)
        clip_t1 = min(block_t1, t1)
        if clip_t1 - clip_t0 < 0.05:
            raise ValueError("收敛后的有效时长过短，请重新框选")

        byte_start = int(overlapping[0]["iq_byte_start"])
        byte_end = int(overlapping[-1]["iq_byte_end"])
        block_total_bytes = max(0, byte_end - byte_start)

        frac0 = (clip_t0 - block_t0) / (block_t1 - block_t0)
        frac1 = (clip_t1 - block_t0) / (block_t1 - block_t0)
        rel_b0 = (int(block_total_bytes * frac0) // bytes_per_sample) * bytes_per_sample
        rel_b1 = (int(block_total_bytes * frac1) // bytes_per_sample) * bytes_per_sample
        read_len = max(bytes_per_sample * 1024, rel_b1 - rel_b0)
        read_len = min(read_len, block_total_bytes - rel_b0)

        with open(raw_path, "rb") as f:
            f.seek(HEADER_SIZE + byte_start + rel_b0)
            raw_bytes = f.read(read_len)

        iq = decode_raw_bytes(raw_bytes, iq_format)
        if iq.size < 1024:
            raise ValueError("所选时间段内的原始 IQ 数据不足")
        return iq, sr, vfo_off, tgt_f, clip_t0, clip_t1

    def redemodulate_slice(
        self,
        session_id: str,
        t_start: float,
        t_end: float,
        target_freq_hz: Optional[int],
        mode: str,
        bandwidth_hz: Optional[int],
        denoise: bool,
        denoise_profile: str,
        denoise_strength: float = 0.92,
        ai: Optional[GPUNeuralEngine] = None,
    ) -> dict[str, Any]:
        sid = str(session_id)
        sess = self.store.get_session(sid, include_waterfall=False)
        if not sess:
            raise ValueError(f"Recording session {sid} not found")
        raw_path = os.path.join(self.recordings_dir, sess["raw_file"])
        if not os.path.isfile(raw_path):
            raise FileNotFoundError("原始记录文件 (.sdrraw) 不存在")

        iq, sr, vfo_off, tgt_f, clip_t0, clip_t1 = self._extract_slice_iq(
            raw_path, t_start, t_end, target_freq_hz
        )

        mode_u = mode.upper()
        out_name = self.store.preview_filename(sid)
        out_path = os.path.join(self.store.previews_dir, out_name)

        n_frames, used_bw, eff_strength, prof_label = render_demod_preview_wav(
            iq,
            sr,
            out_path,
            mode=mode_u,
            bandwidth_hz=bandwidth_hz,
            vfo_offset_hz=vfo_off,
            denoise=bool(denoise),
            denoise_profile=denoise_profile,
            denoise_strength=denoise_strength,
            ai=ai,
            on_before_replace=lambda: self.store.remove_previews(sid),
        )

        result = {
            "session_id": sid,
            "t_start": round(clip_t0, 2),
            "t_end": round(clip_t1, 2),
            "freq_hz": tgt_f,
            "mode": mode_u,
            "bandwidth_hz": used_bw,
            "denoise": bool(denoise),
            "denoise_profile": denoise_profile,
            "denoise_profile_label": prof_label,
            "denoise_strength": round(eff_strength, 3),
            "duration_sec": round(n_frames / 48_000.0, 2),
            "audio_url": f"/api/recordings/preview/{out_name}?t={int(time.time() * 1000)}",
            "file_path": os.path.abspath(out_path),
        }
        self.store.set_session_preview(sid, result)
        return result
