"""Pure-NumPy real-time SDR DSP engine:
- Windowed-sinc stateful FIR decimators (zero inter-chunk clicks/slip)
- Demodulators: WFM (with 50us/75us de-emphasis), NFM, AM, USB, LSB, CW
- Channel-power S-meter & smooth squelch
- Smooth AGC & soft audio limiter
- Real-time smoothed FFT spectrum analyzer & shared PSD utilities
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import resample_poly

MODES = ("WFM", "NFM", "AM", "USB", "LSB", "CW")

# Demodulator DSP constants
_SQL_HYSTERESIS_DB = 1.5
_SQL_RAMP_SAMPLES = 640  # ~13 ms @ 48 kHz
_SIGNAL_EMA_ALPHA = 0.3
_WFM_DEVIATION_HZ = 75_000.0
_WFM_GAIN_SCALE = 0.45
_NFM_DEVIATION_HZ = 5_000.0
_NFM_GAIN_SCALE = 0.35
_SSB_BFO_HZ = 1_500.0
_CW_BFO_HZ = 700.0


@dataclass(frozen=True)
class ModeSpec:
    name: str
    description: str
    default_bw_hz: int
    default_step_hz: int
    min_bw_hz: int
    max_bw_hz: int


MODE_SPECS: dict[str, ModeSpec] = {
    "WFM": ModeSpec("WFM", "Wideband FM Broadcast", 220_000, 100_000, 5_000, 240_000),
    "NFM": ModeSpec("NFM", "Narrowband FM (VHF/UHF)", 12_500, 12_500, 2_000, 40_000),
    "AM": ModeSpec("AM", "Amplitude Modulation (Air/SW)", 10_000, 5_000, 1_000, 40_000),
    "USB": ModeSpec("USB", "Upper Sideband", 2_700, 1_000, 500, 16_000),
    "LSB": ModeSpec("LSB", "Lower Sideband", 2_700, 1_000, 500, 16_000),
    "CW": ModeSpec("CW", "Morse Code (700 Hz tone)", 500, 500, 300, 4_000),
}


def get_mode_bw_bounds(
    mode: str,
    *,
    sample_rate_hz: Optional[int] = None,
    inter_rate_hz: Optional[int] = None,
    audio_rate_hz: int = 48_000,
) -> tuple[int, int]:
    """Return physical `(min_bw_hz, max_bw_hz)` for `mode` given current DSP sample rates."""
    spec = MODE_SPECS.get(str(mode).upper(), MODE_SPECS["NFM"])
    hi = int(spec.max_bw_hz)
    if spec.name == "WFM":
        if inter_rate_hz is not None and inter_rate_hz > 0:
            hi = min(hi, int(inter_rate_hz))
        elif sample_rate_hz is not None and sample_rate_hz > 0:
            hi = min(hi, int(sample_rate_hz))
    elif spec.name in ("NFM", "AM"):
        hi = min(hi, int(audio_rate_hz * 0.84))
    else:
        hi = min(hi, int(audio_rate_hz * 0.42))
    if sample_rate_hz is not None and sample_rate_hz > 0:
        hi = min(hi, max(300, int(sample_rate_hz * 0.90)))
    hi = max(300, hi)
    lo = min(int(spec.min_bw_hz), hi)
    return lo, hi


def clamp_mode_bandwidth(
    mode: str,
    bandwidth_hz: int,
    *,
    sample_rate_hz: Optional[int] = None,
    inter_rate_hz: Optional[int] = None,
    audio_rate_hz: int = 48_000,
) -> int:
    """Clamp `bandwidth_hz` into the physical effective passband range of `mode`."""
    lo, hi = get_mode_bw_bounds(
        mode,
        sample_rate_hz=sample_rate_hz,
        inter_rate_hz=inter_rate_hz,
        audio_rate_hz=audio_rate_hz,
    )
    return max(lo, min(hi, int(bandwidth_hz)))


@functools.lru_cache(maxsize=32)
def get_hann_window(fft_size: int) -> tuple[np.ndarray, float]:
    """Return a cached `(float32_hann_window, sum_norm)` pair for `fft_size`."""
    win = np.hanning(int(fft_size)).astype(np.float32)
    win.setflags(write=False)
    return win, float(np.sum(win))


def compute_avg_psd_power(
    iq: np.ndarray,
    fft_size: int,
    max_frames: int = 8,
) -> np.ndarray:
    """Compute fftshift'd average normalized linear power spectrum over up to `max_frames` non-overlapping FFT frames.

    NOTE: Does NOT subtract per-frame DC mean, which would create a wide DC notch at 0 Hz
    that attenuates centered narrowband AM/NFM carriers by >20 dB.
    """
    fft_n = int(fft_size)
    win, win_norm = get_hann_window(fft_n)
    n_frames = min(int(max_frames), iq.size // fft_n)
    frames = iq[: n_frames * fft_n].reshape(n_frames, fft_n)
    specs = np.fft.fftshift(np.fft.fft(frames * win[None, :], axis=1), axes=1)
    pwr = np.mean(specs.real * specs.real + specs.imag * specs.imag, axis=0)
    pwr /= (win_norm * win_norm)
    return pwr


def compute_avg_psd_db(
    iq: np.ndarray,
    fft_size: int,
    max_frames: int = 8,
) -> np.ndarray:
    """Compute fftshift'd average power spectrum in dBFS (float32)."""
    pwr = compute_avg_psd_power(iq, fft_size, max_frames=max_frames)
    return (10.0 * np.log10(pwr + 1e-12)).astype(np.float32, copy=False)


def freq_shift_iq(
    iq: np.ndarray,
    offset_hz: float,
    sample_rate_hz: float,
    phase: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Shift complex64 IQ by `-offset_hz` (moves target at `+offset_hz` to DC) with continuous phase."""
    n = iq.size
    if n == 0 or abs(offset_hz) <= 0.5:
        return iq, phase
    step = -2.0 * math.pi * float(offset_hz) / float(sample_rate_hz)
    ph = phase + step * np.arange(n, dtype=np.float64)
    new_phase = float((phase + step * n) % (2.0 * math.pi))
    return iq * np.exp(1j * ph).astype(np.complex64), new_phase


def resample_audio(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """High-quality polyphase audio resampler for 1D mono (or multi-channel) float32 audio."""
    src_i, dst_i = int(src_rate), int(dst_rate)
    if audio.size == 0 or src_i <= 0 or dst_i <= 0 or src_i == dst_i:
        return audio.astype(np.float32, copy=False)
    g = math.gcd(src_i, dst_i)
    up, down = dst_i // g, src_i // g
    try:
        return resample_poly(audio, up, down, axis=0).astype(np.float32, copy=False)
    except Exception:
        n_in = audio.shape[0]
        n_out = max(1, int(round(n_in * float(dst_i) / float(src_i))))
        x_old = np.arange(n_in, dtype=np.float64)
        x_new = np.linspace(0.0, max(0.0, n_in - 1.0), n_out, dtype=np.float64)
        if audio.ndim == 2:
            cols = [np.interp(x_new, x_old, audio[:, ch]).astype(np.float32) for ch in range(audio.shape[1])]
            return np.column_stack(cols)
        return np.interp(x_new, x_old, audio).astype(np.float32)


class StatefulLinearResampler:
    """Click-free streaming fractional resampler keeping exact phase across live chunks.

    Used when an SDR hardware sample rate is not an integer multiple of 48 kHz (e.g. 1.024 MHz
    or 2.048 MHz) so live Web Audio and WAV recordings receive exact 48,000 Hz without drift.
    """

    def __init__(self) -> None:
        self._prev: float = 0.0
        self._has_prev: bool = False
        self._pos: float = 0.0

    def reset(self) -> None:
        self._prev = 0.0
        self._has_prev = False
        self._pos = 0.0

    def process(self, audio: np.ndarray, src_rate_hz: float, dst_rate_hz: float) -> np.ndarray:
        if audio.size == 0:
            return audio.astype(np.float32, copy=False)
        if src_rate_hz <= 0.0 or dst_rate_hz <= 0.0 or abs(src_rate_hz - dst_rate_hz) <= 1.0:
            return audio.astype(np.float32, copy=False)

        x = audio.astype(np.float32, copy=False)
        if self._has_prev:
            buf = np.empty(x.size + 1, dtype=np.float32)
            buf[0] = self._prev
            buf[1:] = x
        else:
            buf = x
            self._has_prev = True

        if buf.size < 2:
            self._prev = float(buf[-1])
            return np.empty(0, dtype=np.float32)

        step = float(src_rate_hz) / float(dst_rate_hz)
        span = float(buf.size - 1)
        max_pos = span - 1e-9
        if self._pos > max_pos:
            self._pos -= span
            self._prev = float(buf[-1])
            return np.empty(0, dtype=np.float32)

        m = int(math.floor((max_pos - self._pos) / step)) + 1
        p = self._pos + np.arange(m, dtype=np.float64) * step
        i0 = np.minimum(buf.size - 2, p.astype(np.intp))
        frac = (p - i0).astype(np.float32)
        out = (buf[i0] * (1.0 - frac) + buf[i0 + 1] * frac).astype(np.float32, copy=False)
        self._pos = (self._pos + m * step) - span
        self._prev = float(buf[-1])
        return out


def demodulate_iq_offline(
    iq: np.ndarray,
    sample_rate_hz: int,
    mode: str,
    bandwidth_hz: Optional[int] = None,
    vfo_offset_hz: float = 0.0,
    output_rate_hz: int = 48_000,
) -> tuple[np.ndarray, int]:
    """Demodulate a baseband IQ buffer offline into 1D mono `output_rate_hz` float32 audio.

    Returns `(audio_1d, effective_bandwidth_hz)`.
    """
    sr = int(sample_rate_hz)
    aud_sr = min(int(output_rate_hz), sr)
    dm = Demodulator(sample_rate_hz=sr, audio_rate_hz=aud_sr, mode=mode.upper())
    if bandwidth_hz:
        dm.set_bandwidth(int(bandwidth_hz))
    if abs(vfo_offset_hz) > 0.5:
        dm.set_vfo_offset(float(vfo_offset_hz))

    parts: list[np.ndarray] = []
    chunk_sz = max(2048, sr // 10)
    for off in range(0, iq.size, chunk_sz):
        a = dm.process(iq[off : off + chunk_sz])
        if a.size > 0:
            parts.append(a.astype(np.float32, copy=False))

    if not parts:
        raise ValueError("解调输出为空")
    audio_raw = np.concatenate(parts, axis=0)
    actual_aud_sr = max(1, int(round(dm.actual_audio_rate_hz)))
    audio_out = resample_audio(audio_raw, actual_aud_sr, int(output_rate_hz))
    return audio_out, int(dm.bandwidth_hz)


def design_lowpass_fir(cutoff_hz: float, sample_rate_hz: float, num_taps: int) -> np.ndarray:
    """Design a linear-phase Blackman-windowed low-pass FIR filter."""
    if num_taps % 2 == 0:
        num_taps += 1
    fc = max(1e-5, min(0.495, float(cutoff_hz) / float(sample_rate_hz)))
    m = num_taps - 1
    n = np.arange(num_taps, dtype=np.float64) - m / 2.0
    h = 2.0 * fc * np.sinc(2.0 * fc * n)
    h *= np.blackman(num_taps)
    s = np.sum(h)
    if s != 0:
        h /= s
    return h.astype(np.float32)


def design_deemphasis_fir(tau_sec: float, sample_rate_hz: float, num_taps: int = 29) -> np.ndarray:
    """Exact truncated impulse response of 1st-order FM de-emphasis IIR (<-80 dB tail)."""
    alpha = math.exp(-1.0 / (tau_sec * sample_rate_hz))
    k = np.arange(num_taps, dtype=np.float64)
    h = (1.0 - alpha) * (alpha ** k)
    h /= np.sum(h)
    return h.astype(np.float32)


class StatefulFIRDecimator:
    """Streaming FIR low-pass + integer decimator with exact phase & state continuity."""

    def __init__(self, taps: np.ndarray, decim: int, is_complex: bool = True) -> None:
        self.taps_rev = np.ascontiguousarray(taps[::-1], dtype=np.float32)
        self.num_taps = len(taps)
        self.decim = max(1, int(decim))
        self.dtype = np.complex64 if is_complex else np.float32
        self._buf = np.zeros(self.num_taps - 1, dtype=self.dtype)

    def reset(self) -> None:
        self._buf = np.zeros(self.num_taps - 1, dtype=self.dtype)

    def process(self, x: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return np.empty(0, dtype=self.dtype)
        data = np.concatenate((self._buf, x.astype(self.dtype, copy=False)))
        avail = data.size - (self.num_taps - 1)
        if avail <= 0:
            self._buf = data
            return np.empty(0, dtype=self.dtype)

        n_out = avail // self.decim
        if n_out <= 0:
            self._buf = data
            return np.empty(0, dtype=self.dtype)

        consumed = n_out * self.decim
        seg = data[: consumed + self.num_taps - 1]
        if self.dtype == np.complex64:
            # Extract contiguous 1D real/imag arrays before sliding_window_view so
            # each row has unit inner stride for zero-copy float32 BLAS SGEMV.
            re = np.ascontiguousarray(seg.real, dtype=np.float32)
            im = np.ascontiguousarray(seg.imag, dtype=np.float32)
            win_re = sliding_window_view(re, self.num_taps)[0:consumed:self.decim]
            win_im = sliding_window_view(im, self.num_taps)[0:consumed:self.decim]
            out = np.empty(n_out, dtype=np.complex64)
            out.real = win_re @ self.taps_rev
            out.imag = win_im @ self.taps_rev
        else:
            win = sliding_window_view(seg, self.num_taps)[0:consumed:self.decim]
            out = (win @ self.taps_rev).astype(np.float32, copy=False)

        self._buf = data[consumed:]
        return out


def build_complex_decimator_chain(
    sample_rate_hz: int,
    target_rate_hz: int,
    min_rate_hz: int = 8_000,
) -> tuple[list[StatefulFIRDecimator], int]:
    """Build a 1- or 2-stage complex FIR decimator chain from `sample_rate_hz` down to `target_rate_hz`."""
    sr = int(sample_rate_hz)
    tgt = int(target_rate_hz)
    if tgt <= 0 or tgt >= sr:
        return [], sr
    max_decim = max(1, sr // max(1_000, int(min_rate_hz)))
    decim = max(1, min(max_decim, int(round(sr / float(tgt)))))
    if decim <= 1:
        return [], sr
    if decim <= 20:
        actual_sr = sr // decim
        nt = min(127, max(35, decim * 5 + 1)) | 1
        taps = design_lowpass_fir(actual_sr * 0.43, sr, num_taps=nt)
        return [StatefulFIRDecimator(taps, decim, is_complex=True)], actual_sr

    # Two-stage FIR decimation for narrowband IQ (e.g. 2.4M -> 12k / 10k / 8k)
    d1 = max(2, int(round(math.sqrt(decim))))
    best_d1, best_d2, best_err = d1, max(2, int(round(decim / d1))), 1e9
    for cand in range(max(2, d1 - 8), min(decim // 2, d1 + 9)):
        c2 = max(2, int(round(decim / float(cand))))
        prod = cand * c2
        if sr // prod < min_rate_hz:
            continue
        err = abs(prod - decim)
        if err < best_err:
            best_err = err
            best_d1, best_d2 = cand, c2
            if err == 0:
                break
    inter_sr = sr // best_d1
    actual_sr = inter_sr // best_d2
    nt1 = min(95, max(35, best_d1 * 4 + 1)) | 1
    nt2 = min(127, max(45, best_d2 * 5 + 1)) | 1
    taps1 = design_lowpass_fir(inter_sr * 0.42, sr, num_taps=nt1)
    taps2 = design_lowpass_fir(actual_sr * 0.43, inter_sr, num_taps=nt2)
    return [
        StatefulFIRDecimator(taps1, best_d1, is_complex=True),
        StatefulFIRDecimator(taps2, best_d2, is_complex=True),
    ], actual_sr


class StatefulRealFIR:
    """Streaming real FIR filter (decimation = 1)."""

    def __init__(self, taps: np.ndarray) -> None:
        self.taps_rev = np.ascontiguousarray(taps[::-1], dtype=np.float32)
        self.num_taps = len(taps)
        self._state = np.zeros(self.num_taps - 1, dtype=np.float32)

    def reset(self) -> None:
        self._state = np.zeros(self.num_taps - 1, dtype=np.float32)

    def process(self, x: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return np.empty(0, dtype=np.float32)
        data = np.concatenate((self._state, x.astype(np.float32, copy=False)))
        win = sliding_window_view(data, self.num_taps)
        out = (win @ self.taps_rev).astype(np.float32, copy=False)
        self._state = data[-(self.num_taps - 1) :]
        return out


class SpectrumAnalyzer:
    """Exponentially-smoothed real-time FFT spectrum analyzer."""

    VALID_FFT_SIZES = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)

    def __init__(self, fft_size: int = 4096, avg_alpha: float = 0.38) -> None:
        self.fft_size = 4096
        self.avg_alpha = avg_alpha
        self._avg_db: Optional[np.ndarray] = None
        self._iq_acc: np.ndarray = np.empty(0, dtype=np.complex64)
        self.set_fft_size(fft_size)

    def set_fft_size(self, fft_size: int) -> int:
        sz = int(fft_size)
        if sz not in self.VALID_FFT_SIZES:
            sz = min(self.VALID_FFT_SIZES, key=lambda v: abs(v - sz))
        self.fft_size = sz
        get_hann_window(sz)  # warm cache
        self._avg_db = None
        self._iq_acc = np.empty(0, dtype=np.complex64)
        return self.fft_size

    def reset(self) -> None:
        self._avg_db = None
        self._iq_acc = np.empty(0, dtype=np.complex64)

    def update(self, iq: np.ndarray) -> np.ndarray:
        if iq.size < self.fft_size:
            if self._iq_acc.size == 0:
                self._iq_acc = np.ascontiguousarray(iq, dtype=np.complex64)
            else:
                merged = np.concatenate((self._iq_acc, iq))
                self._iq_acc = merged[-self.fft_size :] if merged.size > self.fft_size else merged
            if self._iq_acc.size < self.fft_size:
                return self._avg_db if self._avg_db is not None else np.full(self.fft_size, -90.0, dtype=np.float32)
            src = self._iq_acc
        else:
            if self._iq_acc.size:
                self._iq_acc = np.empty(0, dtype=np.complex64)
            src = iq

        db = compute_avg_psd_db(src, self.fft_size, max_frames=8)
        if self._avg_db is None:
            self._avg_db = db
        else:
            self._avg_db = (1.0 - self.avg_alpha) * self._avg_db + self.avg_alpha * db
        return self._avg_db


class Demodulator:
    """Multi-mode real-time SDR demodulator (IQ -> 48 kHz float32 audio)."""

    def __init__(
        self,
        sample_rate_hz: int = 960_000,
        audio_rate_hz: int = 48_000,
        mode: str = "WFM",
        deemphasis_us: float = 50.0,
    ) -> None:
        self.sample_rate_hz = int(sample_rate_hz)
        self.audio_rate_hz = int(audio_rate_hz)
        self.deemphasis_us = float(deemphasis_us)
        self.mode = "WFM"
        self.bandwidth_hz = MODE_SPECS["WFM"].default_bw_hz
        self.vfo_offset_hz: float = 0.0  # Instant digital VFO offset from RF center
        self.squelch_db: Optional[float] = None  # None = squelch off
        self.signal_db: float = -90.0
        self.squelch_open: bool = True

        # Streaming state
        self._prev_iq = np.complex64(1.0 + 0j)
        self._dc_audio = 0.0
        self._agc_gain = 4.0
        self._sql_env = 1.0
        self._vfo_phase = 0.0
        self._mix_phase = 0.0
        self._bfo_phase = 0.0

        # Filter stages (built in set_mode)
        self._stage1: StatefulFIRDecimator
        self._wfm_chan_lpf: Optional[StatefulFIRDecimator] = None
        self._stage2: StatefulFIRDecimator
        self._nb_chan_lpf: Optional[StatefulFIRDecimator] = None
        self._deemph: StatefulRealFIR
        self._audio_hp_lpf: StatefulRealFIR
        self._inter_rate = 240_000
        self.actual_audio_rate_hz: float = float(self.audio_rate_hz)
        self.last_baseband_iq: Optional[np.ndarray] = None
        self.last_baseband_rate_hz: float = float(self.audio_rate_hz)
        self.set_mode(mode)

    def _compute_decimation(self, mode: Optional[str] = None) -> tuple[int, int, int]:
        """Split sample_rate -> inter_rate -> audio_rate cleanly."""
        m = (mode or self.mode).upper()
        total = max(1, int(round(self.sample_rate_hz / self.audio_rate_hz)))
        if m == "WFM":
            # Target intermediate rate around 192-240 kHz
            best_d2 = 1
            for d2 in (5, 4, 6, 3, 2, 1):
                if total % d2 == 0 and (self.audio_rate_hz * d2) >= 180_000:
                    best_d2 = d2
                    break
            d1 = max(1, total // best_d2)
            return d1, best_d2, self.sample_rate_hz // d1
        # Narrowband modes: decimate in two gentle stages down to 48 kHz
        best_d2 = 1
        for d2 in (5, 4, 6, 8, 3, 2, 1):
            if total % d2 == 0 and d2 <= total:
                best_d2 = d2
                break
        d1 = max(1, total // best_d2)
        return d1, best_d2, self.sample_rate_hz // d1

    def bandwidth_bounds(self, mode: Optional[str] = None) -> tuple[int, int]:
        """Return physical `(min_bw_hz, max_bw_hz)` enforceable for `mode` at current sample rates."""
        m = (mode or self.mode).upper()
        _, _, inter_rate = self._compute_decimation(m)
        return get_mode_bw_bounds(
            m,
            sample_rate_hz=self.sample_rate_hz,
            inter_rate_hz=inter_rate,
            audio_rate_hz=self.audio_rate_hz,
        )

    def set_sample_rate(self, sample_rate_hz: int) -> None:
        self.sample_rate_hz = int(sample_rate_hz)
        lo, hi = self.bandwidth_bounds()
        self.bandwidth_hz = max(lo, min(hi, int(self.bandwidth_hz)))
        self._rebuild_filters()

    def set_mode(self, mode: str, bandwidth_hz: Optional[int] = None) -> None:
        m = mode.upper()
        if m not in MODE_SPECS:
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = m
        req_bw = int(bandwidth_hz) if bandwidth_hz else MODE_SPECS[m].default_bw_hz
        lo, hi = self.bandwidth_bounds(m)
        self.bandwidth_hz = max(lo, min(hi, req_bw))
        self._rebuild_filters()

    def set_bandwidth(self, bandwidth_hz: int) -> None:
        lo, hi = self.bandwidth_bounds()
        self.bandwidth_hz = max(lo, min(hi, int(bandwidth_hz)))
        self._rebuild_filters()

    def set_vfo_offset(self, offset_hz: float) -> None:
        max_off = self.sample_rate_hz * 0.45
        self.vfo_offset_hz = max(-max_off, min(max_off, float(offset_hz)))

    def reset_state(self) -> None:
        self._prev_iq = np.complex64(1.0 + 0j)
        self._dc_audio = 0.0
        self._agc_gain = 4.0
        self._vfo_phase = 0.0
        self._mix_phase = 0.0
        self._bfo_phase = 0.0
        self._stage1.reset()
        if self._wfm_chan_lpf is not None:
            self._wfm_chan_lpf.reset()
        self._stage2.reset()
        if self._nb_chan_lpf is not None:
            self._nb_chan_lpf.reset()
        self._deemph.reset()
        self._audio_hp_lpf.reset()
        self.last_baseband_iq = None

    def _rebuild_filters(self) -> None:
        d1, d2, inter_rate = self._compute_decimation()
        self._inter_rate = inter_rate
        self.actual_audio_rate_hz = float(self.sample_rate_hz) / float(max(1, d1 * d2))

        if self.mode == "WFM":
            self._nb_chan_lpf = None
            # Stage 1: anti-alias decimation to intermediate rate (~240 kHz)
            cutoff1 = min(max(self.bandwidth_hz * 0.55, 25_000.0), inter_rate * 0.48)
            taps1 = design_lowpass_fir(cutoff1, self.sample_rate_hz, num_taps=41)
            self._stage1 = StatefulFIRDecimator(taps1, d1, is_complex=True)

            # Sharp intermediate-rate RF channel filter so narrowing WFM bandwidth
            # (240k down to 5k physical floor) is smooth, monotonic, and genuinely selective
            if self.bandwidth_hz < inter_rate * 0.94:
                nt_wfm = 193 if self.bandwidth_hz < 25_000 else (129 if self.bandwidth_hz < 80_000 else 65)
                taps_ch = design_lowpass_fir(self.bandwidth_hz * 0.5, inter_rate, num_taps=nt_wfm)
                self._wfm_chan_lpf = StatefulFIRDecimator(taps_ch, 1, is_complex=True)
            else:
                self._wfm_chan_lpf = None

            # Stage 2: 15 kHz mono audio LPF + decimate to audio_rate
            cutoff2 = min(15_000.0, inter_rate * 0.44, self.actual_audio_rate_hz * 0.45)
            taps2 = design_lowpass_fir(cutoff2, inter_rate, num_taps=45)
            self._stage2 = StatefulFIRDecimator(taps2, d2, is_complex=False)

            deemph_taps = design_deemphasis_fir(self.deemphasis_us * 1e-6, self.actual_audio_rate_hz, 29)
            self._deemph = StatefulRealFIR(deemph_taps)
        else:
            self._wfm_chan_lpf = None
            # Stage 1: anti-alias decimation to intermediate rate (~240 kHz).
            # Keep full anti-alias passband (~0.40 * inter_rate) here while Stage 2 + nb_chan_lpf
            # perform exact narrowband channel selectivity; this also gives the physical signal
            # inspector mode-independent wideband VFO baseband IQ regardless of user mode/BW.
            cutoff1 = inter_rate * 0.40
            taps1 = design_lowpass_fir(cutoff1, self.sample_rate_hz, num_taps=41)
            self._stage1 = StatefulFIRDecimator(taps1, d1, is_complex=True)

            # Stage 2: decimate to audio rate; for narrow channels (< 12 kHz) perform final
            # selectivity at audio rate (~48 kHz) where Blackman FIR reaches crisp 300 Hz resolution
            if self.mode in ("USB", "LSB"):
                half_bw = min(self.bandwidth_hz * 0.5, self.actual_audio_rate_hz * 0.42)
            elif self.mode == "CW":
                half_bw = max(150.0, min(self.bandwidth_hz * 0.5, self.actual_audio_rate_hz * 0.42))
            else:
                half_bw = min(self.bandwidth_hz * 0.5, self.actual_audio_rate_hz * 0.42)

            if self.bandwidth_hz < 12_000:
                aa_cut = min(self.actual_audio_rate_hz * 0.42, max(half_bw * 1.6, 8_000.0))
                taps2 = design_lowpass_fir(aa_cut, inter_rate, num_taps=65)
                self._stage2 = StatefulFIRDecimator(taps2, d2, is_complex=True)
                nt_nb = (
                    385
                    if self.bandwidth_hz < 500
                    else (
                        257
                        if self.bandwidth_hz < 1_000
                        else (193 if self.bandwidth_hz < 2_500 else (129 if self.bandwidth_hz < 6_000 else 97))
                    )
                )
                taps_nb = design_lowpass_fir(half_bw, self.actual_audio_rate_hz, num_taps=nt_nb)
                self._nb_chan_lpf = StatefulFIRDecimator(taps_nb, 1, is_complex=True)
            else:
                nt2 = 129 if self.bandwidth_hz < 20_000 else 65
                taps2 = design_lowpass_fir(half_bw, inter_rate, num_taps=nt2)
                self._stage2 = StatefulFIRDecimator(taps2, d2, is_complex=True)
                self._nb_chan_lpf = None

            deemph_taps = design_deemphasis_fir(self.deemphasis_us * 1e-6, self.actual_audio_rate_hz, 21)
            self._deemph = StatefulRealFIR(deemph_taps)

        # Gentle 220 Hz low-pass used as subtractor for audio HPF (removes DC / CTCSS hum)
        hp_taps = design_lowpass_fir(220.0, self.actual_audio_rate_hz, num_taps=81)
        self._audio_hp_lpf = StatefulRealFIR(hp_taps)
        self._prev_iq = np.complex64(1.0 + 0j)
        self._agc_gain = 4.0

    def _freq_shift(self, x: np.ndarray, shift_hz: float, rate_hz: float) -> np.ndarray:
        shifted, self._mix_phase = freq_shift_iq(x, -shift_hz, rate_hz, self._mix_phase)
        return shifted

    def _update_signal_db(self, z: np.ndarray) -> None:
        pwr = float(np.mean(z.real * z.real + z.imag * z.imag))
        inst_db = 10.0 * math.log10(pwr + 1e-12)
        self.signal_db = (1.0 - _SIGNAL_EMA_ALPHA) * self.signal_db + _SIGNAL_EMA_ALPHA * inst_db

    def _fm_discriminate(self, z: np.ndarray) -> np.ndarray:
        """Polar FM discriminator with inter-chunk phase continuity."""
        z_ext = np.empty(z.size + 1, dtype=np.complex64)
        z_ext[0] = self._prev_iq
        z_ext[1:] = z
        self._prev_iq = z[-1]
        return np.angle(z_ext[1:] * np.conj(z_ext[:-1])).astype(np.float32)

    def _finalize_wfm_mono(self, mpx: np.ndarray) -> Optional[np.ndarray]:
        audio_sum = self._stage2.process(mpx)
        if audio_sum.size == 0:
            return None
        audio_sum = self._deemph.process(audio_sum)
        m = float(np.mean(audio_sum))
        self._dc_audio = 0.95 * self._dc_audio + 0.05 * m
        return audio_sum - self._dc_audio

    def _apply_agc(self, audio: np.ndarray, target_rms: float = 0.22, max_gain: float = 60.0) -> np.ndarray:
        rms = float(np.sqrt(np.mean(audio * audio) + 1e-10))
        desired = min(max_gain, target_rms / max(rms, 1e-5))
        # Fast attack when signal spikes, gentle release when signal fades
        alpha = 0.40 if desired < self._agc_gain else 0.08
        next_gain = (1.0 - alpha) * self._agc_gain + alpha * desired
        ramp = np.linspace(self._agc_gain, next_gain, audio.size, dtype=np.float32)
        self._agc_gain = next_gain
        return audio * ramp

    def _demod_wfm(self, iq: np.ndarray) -> Optional[np.ndarray]:
        z1 = self._stage1.process(iq)
        if z1.size == 0:
            return None
        self.last_baseband_iq = z1
        self.last_baseband_rate_hz = float(self._inter_rate)
        z = z1
        if self._wfm_chan_lpf is not None:
            z = self._wfm_chan_lpf.process(z)
            if z.size == 0:
                return None
        self._update_signal_db(z)
        demod = self._fm_discriminate(z)
        # Scale FM deviation (±75 kHz at ~240 kHz rate -> ~±1.96 rad)
        demod *= float(self._inter_rate / (2.0 * math.pi * _WFM_DEVIATION_HZ)) * _WFM_GAIN_SCALE
        return self._finalize_wfm_mono(demod)

    def _narrowband_channel_filter(self, iq: np.ndarray) -> Optional[np.ndarray]:
        z = self._stage2.process(iq)
        if z.size == 0:
            return None
        if self._nb_chan_lpf is not None:
            z = self._nb_chan_lpf.process(z)
            if z.size == 0:
                return None
        return z

    def _demod_nfm(self, iq: np.ndarray) -> Optional[np.ndarray]:
        z1 = self._stage1.process(iq)
        if z1.size == 0:
            return None
        self.last_baseband_iq = z1
        self.last_baseband_rate_hz = float(self._inter_rate)
        z = self._narrowband_channel_filter(z1)
        if z is None:
            return None
        self._update_signal_db(z)
        demod = self._fm_discriminate(z)
        # ±5 kHz deviation at audio rate -> ~±0.65 rad
        audio = demod * float(self.actual_audio_rate_hz / (2.0 * math.pi * _NFM_DEVIATION_HZ)) * _NFM_GAIN_SCALE
        audio = self._deemph.process(audio)
        # Remove sub-audible CTCSS / DC
        return audio - self._audio_hp_lpf.process(audio)

    def _demod_am(self, iq: np.ndarray) -> Optional[np.ndarray]:
        z1 = self._stage1.process(iq)
        if z1.size == 0:
            return None
        self.last_baseband_iq = z1
        self.last_baseband_rate_hz = float(self._inter_rate)
        z = self._narrowband_channel_filter(z1)
        if z is None:
            return None
        self._update_signal_db(z)
        env = np.abs(z).astype(np.float32)
        # Remove AM carrier DC component
        audio = env - self._audio_hp_lpf.process(env)
        return self._apply_agc(audio, target_rms=0.22, max_gain=80.0)

    def _demod_ssb_cw(self, iq: np.ndarray) -> Optional[np.ndarray]:
        # USB / LSB / CW via Weaver frequency shift -> LPF -> real BFO mix
        z1 = self._stage1.process(iq)
        if z1.size == 0:
            return None
        self.last_baseband_iq = z1
        self.last_baseband_rate_hz = float(self._inter_rate)
        if self.mode == "USB":
            bfo_hz = self.bandwidth_hz * 0.5
            shifted = self._freq_shift(z1, -bfo_hz, self._inter_rate)
        elif self.mode == "LSB":
            bfo_hz = -self.bandwidth_hz * 0.5
            shifted = self._freq_shift(z1, -bfo_hz, self._inter_rate)
        else:  # CW
            bfo_hz = _CW_BFO_HZ
            shifted = z1

        z = self._narrowband_channel_filter(shifted)
        if z is None:
            return None
        self._update_signal_db(z)

        # Mix back up by BFO frequency at audio rate with continuous phase
        n = z.size
        step = 2.0 * math.pi * abs(bfo_hz) / self.actual_audio_rate_hz
        ph = self._bfo_phase + step * np.arange(n, dtype=np.float64)
        self._bfo_phase = float((self._bfo_phase + step * n) % (2.0 * math.pi))
        if self.mode == "LSB":
            audio = (z.real * np.cos(ph) + z.imag * np.sin(ph)).astype(np.float32)
        else:
            audio = (z.real * np.cos(ph) - z.imag * np.sin(ph)).astype(np.float32)
        return self._apply_agc(audio, target_rms=0.22, max_gain=120.0)

    def _apply_squelch(self, audio: np.ndarray) -> np.ndarray:
        if self.squelch_db is None:
            self.squelch_open = True
            target_sql = 1.0
        else:
            # 1.5 dB hysteresis prevents chatter around threshold
            if self.squelch_open:
                if self.signal_db < self.squelch_db - _SQL_HYSTERESIS_DB:
                    self.squelch_open = False
            else:
                if self.signal_db >= self.squelch_db:
                    self.squelch_open = True
            target_sql = 1.0 if self.squelch_open else 0.0

        if self._sql_env != target_sql:
            ramp_len = min(audio.size, _SQL_RAMP_SAMPLES)
            ramp = np.linspace(self._sql_env, target_sql, ramp_len, dtype=np.float32)
            audio[:ramp_len] *= ramp
            audio[ramp_len:] *= target_sql
            self._sql_env = target_sql
        elif target_sql == 0.0:
            audio.fill(0.0)
        return audio

    def process(self, iq: np.ndarray) -> np.ndarray:
        """Demodulate a chunk of complex64 IQ samples -> float32 audio in [-1, 1]."""
        if iq.size == 0:
            return np.empty(0, dtype=np.float32)

        # Note: Do NOT subtract raw chunk_mean from IQ here.
        # RTL-SDR R820T/R828D uses Low-IF digital DDC with negligible DC bias, and subtracting
        # chunk_mean notches out 0 Hz, attenuating/distorting centered AM & NFM carriers by ~10 dB.
        # Post-demod audio DC is cleanly removed by self._audio_hp_lpf / self._dc_audio.

        # Instant digital VFO shift (shifts target station at +vfo_offset_hz down to baseband 0 Hz)
        if abs(self.vfo_offset_hz) > 0.5:
            iq, self._vfo_phase = freq_shift_iq(iq, self.vfo_offset_hz, self.sample_rate_hz, self._vfo_phase)

        if self.mode == "WFM":
            audio = self._demod_wfm(iq)
        elif self.mode == "NFM":
            audio = self._demod_nfm(iq)
        elif self.mode == "AM":
            audio = self._demod_am(iq)
        else:
            audio = self._demod_ssb_cw(iq)

        if audio is None or audio.size == 0:
            return np.empty(0, dtype=np.float32)

        audio = self._apply_squelch(audio)
        # Soft tanh limiter at unity gain (playback volume/mute is applied at output
        # stage so recordings and Web PCM streams are unaffected by speaker gain)
        return np.tanh(audio).astype(np.float32, copy=False)
