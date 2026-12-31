"""Unified RF Band Scanner & Adaptive CFAR/MAD Spectrum Threshold Analyzer.

Shared by manual CLI/Web band sweeps (fixed SNR threshold) and autonomous Sentinel
patrol sweeps (adaptive per-window CFAR/MAD noise floor & SNR analysis).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import numpy as np

from .bandplan import infer_channel_profile, infer_fallback_bw, lookup_bandplan
from .bookmarks import format_frequency
from .dsp import MODE_SPECS, clamp_mode_bandwidth, compute_avg_psd_power, get_hann_window
from .sdr_device import BaseSDRDevice, DeviceInfo


def analyze_spectrum_thresholds(inner_db: np.ndarray) -> dict[str, float]:
    """Automatically derive noise floor, noise sigma, and adaptive CFAR SNR/power thresholds.

    Uses robust lower-half median + MAD (Median Absolute Deviation) so strong in-band
    signals do not bias the noise floor or variance estimate.
    """
    if inner_db.size < 16:
        return {
            "floor_db": -95.0,
            "sigma_db": 1.5,
            "noise_headroom_db": 3.5,
            "auto_snr_db": 9.8,
            "strong_snr_db": 14.8,
            "auto_min_peak_db": -85.2,
            "strong_min_peak_db": -80.2,
        }

    q50 = float(np.percentile(inner_db, 50))
    noise_bins = inner_db[inner_db <= q50 + 3.0]
    if noise_bins.size < max(16, inner_db.size // 8):
        q60 = float(np.percentile(inner_db, 60))
        noise_bins = inner_db[inner_db <= q60]
    if noise_bins.size < 8:
        noise_bins = inner_db

    floor_db = float(np.median(noise_bins))
    mad = float(np.median(np.abs(noise_bins - floor_db)))
    sigma_db = max(0.8, 1.4826 * mad)
    noise_p99 = float(np.percentile(noise_bins, 99)) if noise_bins.size >= 16 else (floor_db + 3.0 * sigma_db)
    noise_headroom_db = max(2.8, noise_p99 - floor_db)

    auto_snr_db = float(max(6.5, min(20.0, 4.2 * sigma_db + 3.5)))
    strong_snr_db = float(max(14.0, min(28.0, auto_snr_db + 5.0)))
    auto_min_peak_db = float(max(-105.0, floor_db + auto_snr_db))
    strong_min_peak_db = float(max(-100.0, floor_db + strong_snr_db))

    return {
        "floor_db": round(floor_db, 1),
        "sigma_db": round(sigma_db, 2),
        "noise_headroom_db": round(noise_headroom_db, 2),
        "auto_snr_db": round(auto_snr_db, 1),
        "strong_snr_db": round(strong_snr_db, 1),
        "auto_min_peak_db": round(auto_min_peak_db, 1),
        "strong_min_peak_db": round(strong_min_peak_db, 1),
    }


def measure_peak_local_metrics(
    db: np.ndarray,
    peak_bin: int,
    *,
    bin_hz: float,
    margin: int,
    half_window_hz: float,
) -> tuple[float, float]:
    """Return `(local_prominence_db, occupied_width_hz)` for a spectral peak.

    The local floor is the median of a ring around the expected channel core (excluding
    the peak core and the window DC bin). Flat/broadband noise humps therefore have tiny
    prominence, while real narrowband carriers stand well above their local surroundings.
    Width is contiguous support above the local floor + 3 dB (used for bandplan sanity).
    """
    n = int(db.size)
    pbin = max(0, min(n - 1, int(peak_bin)))
    val = float(db[pbin])
    core_bins = max(2, int(math.ceil(max(1_000.0, float(half_window_hz) * 1.2) / max(1e-6, bin_hz))))
    ring_span_hz = max(20_000.0, float(half_window_hz) * 4.0)
    outer_bins = core_bins + max(4, int(round(ring_span_hz / max(1e-6, bin_hz))))
    m = max(0, int(margin))
    lo = max(m, pbin - outer_bins)
    hi = min(n - m, pbin + outer_bins + 1)
    idx = np.arange(lo, hi)
    if idx.size:
        keep = (np.abs(idx - pbin) > core_bins) & (np.abs(idx - (n // 2)) > 2)
        ring = db[idx[keep]]
    else:
        ring = np.empty(0, dtype=np.float32)
    if ring.size < 4:
        inner = db[m : n - m] if n > 2 * m else db
        local_floor = float(np.median(inner)) if inner.size else val
    else:
        local_floor = float(np.median(ring))
    prominence = max(0.0, val - local_floor)

    thr = max(local_floor + 3.0, val - 20.0)
    gap_allow = 2
    left = pbin
    gap = 0
    for i in range(pbin - 1, m - 1, -1):
        if float(db[i]) >= thr:
            left = i
            gap = 0
        else:
            gap += 1
            if gap >= gap_allow:
                break
    right = pbin
    gap = 0
    for i in range(pbin + 1, n - m):
        if float(db[i]) >= thr:
            right = i
            gap = 0
        else:
            gap += 1
            if gap >= gap_allow:
                break
    width_hz = max(bin_hz, float(right - left + 1) * bin_hz)
    return prominence, width_hz


def _compute_window_psd_db(
    iq: np.ndarray, fft_n: int, bin_hz: float, smooth_hz: float = 5_000.0
) -> np.ndarray:
    acc = compute_avg_psd_power(iq, fft_n, max_frames=8)
    smooth_bins = max(1, min(7, int(round(smooth_hz / bin_hz))))
    if smooth_bins > 1:
        kernel = np.ones(smooth_bins, dtype=np.float32) / smooth_bins
        acc = np.convolve(acc, kernel, mode="same")
    return (10.0 * np.log10(acc + 1e-12)).astype(np.float32, copy=False)


def _merge_peaks(
    peaks: list[tuple[int, float, float, Optional[dict[str, float]], Optional[dict[str, Any]]]],
    min_sep_hz: int,
) -> list[dict[str, Any]]:
    peaks.sort(key=lambda x: x[0])
    merged_raw: list[tuple[int, float, float, Optional[dict[str, float]], Optional[dict[str, Any]]]] = []
    for item in peaks:
        f_hz, _pwr, snr, _wstats, _wbh = item
        if merged_raw and abs(f_hz - merged_raw[-1][0]) < min_sep_hz:
            if snr > merged_raw[-1][2]:
                merged_raw[-1] = item
        else:
            merged_raw.append(item)

    merged: list[dict[str, Any]] = []
    for f_hz, pwr, snr, wstats, wbh in merged_raw:
        entry: dict[str, Any] = {
            "freq_hz": f_hz,
            "freq_text": format_frequency(f_hz),
            "power_db": round(pwr, 1),
            "snr_db": round(snr, 1),
        }
        if wstats is not None:
            entry["auto_stats"] = wstats
        if wbh is not None:
            entry["wb_health"] = wbh
        merged.append(entry)
    return merged


def extract_spectrum_peaks(
    spec_db: np.ndarray,
    center_hz: int,
    sample_rate_hz: int,
    min_snr_db: float,
    *,
    margin_ratio: float = 0.10,
    floor_db: Optional[float] = None,
    min_peak_db: Optional[float] = None,
    min_sep_hz: int = 25_000,
    lo_hz: Optional[int] = None,
    hi_hz: Optional[int] = None,
    snap_step_hz: int = 0,
    window_stats: Optional[dict[str, float]] = None,
) -> list[dict[str, Any]]:
    """Vectorized local-maximum peak finder + separation merger for a single FFT spectrum."""
    n = int(spec_db.size)
    if n < 64:
        return []
    margin = int(n * margin_ratio)
    inner = spec_db[margin : n - margin]
    if inner.size < 3:
        return []

    fl = float(floor_db) if floor_db is not None else float(np.percentile(inner, 25))
    req_snr = float(min_snr_db)
    req_pk = float(min_peak_db) if min_peak_db is not None else (fl + req_snr)
    bin_hz = float(sample_rate_hz) / float(n)

    mid = inner[1:-1]
    mask = (mid >= req_pk) & ((mid - fl) >= req_snr) & (mid >= inner[:-2]) & (mid >= inner[2:])
    idxs = np.flatnonzero(mask) + 1
    if idxs.size == 0:
        return []

    peaks: list[tuple[int, float, float, Optional[dict[str, float]], Optional[dict[str, Any]]]] = []
    for idx in idxs.tolist():
        val = float(inner[idx])
        snr = val - fl
        bin_idx = margin + idx
        f_hz = int(round(center_hz + (bin_idx - n / 2.0) * bin_hz))
        if lo_hz is not None and f_hz < lo_hz:
            continue
        if hi_hz is not None and f_hz > hi_hz:
            continue
        if snap_step_hz >= 25_000:
            f_hz = int(round(f_hz / snap_step_hz) * snap_step_hz)
        peaks.append((f_hz, val, snr, window_stats, None))
    return _merge_peaks(peaks, min_sep_hz=min_sep_hz)


def sweep_rf_band(
    sdr: BaseSDRDevice,
    info: DeviceInfo,
    start_hz: int,
    end_hz: int,
    *,
    step_hz: int = 100_000,
    fixed_snr_db: Optional[float] = 8.0,
    manual_floor_db: Optional[float] = None,
    manual_snr_db: Optional[float] = None,
    snr_scale: float = 1.0,
    restore_prev: bool = True,
    should_abort: Optional[Callable[[], bool]] = None,
    on_window_spectrum: Optional[Callable[[np.ndarray, int, int], None]] = None,
    inspect_candidates: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, float], int]:
    """Sweep [start_hz, end_hz] with the hardware lock held by the caller.

    When `fixed_snr_db` is None, runs automatic per-window CFAR/MAD noise-floor analysis;
    `manual_floor_db` / `manual_snr_db` optionally override the detection reference while keeping
    auto noise diagnostics in returned stats. Returns `(merged_peaks, aggregate_stats, last_center_hz)`.
    """
    lo = max(info.freq_min_hz, min(int(start_hz), int(end_hz)))
    hi = min(info.freq_max_hz, max(int(start_hz), int(end_hz)))
    step_hz = max(5_000, int(step_hz))

    prev_center = sdr.center_freq_hz
    sr = sdr.sample_rate_hz
    usable_bw = int(sr * 0.72)
    fft_n = 4096 if step_hz <= 5_000 else 2048
    bin_hz = sr / float(fft_n)
    smooth_hz = min(5_000.0, max(1_500.0, step_hz * 0.6))
    margin = int(fft_n * 0.14)

    peaks: list[tuple[int, float, float, Optional[dict[str, float]], Optional[dict[str, Any]]]] = []
    win_stats_list: list[dict[str, float]] = []
    last_center = prev_center
    use_auto = fixed_snr_db is None
    wb_inspector = None
    if inspect_candidates:
        from .signal_inspector import inspect_wideband_candidate
        wb_inspector = inspect_wideband_candidate

    cur_center = lo + usable_bw // 2
    if cur_center > hi:
        cur_center = (lo + hi) // 2

    empty_streak = 0
    try:
        while True:
            if should_abort is not None and should_abort():
                break
            sdr.set_center_freq(cur_center)
            last_center = cur_center
            sdr.read_iq(32768)
            iq = sdr.read_iq(32768)

            if iq.size == 0:
                empty_streak += 1
                if empty_streak >= 3:
                    from .sdr_device import SDRDeviceError

                    raise SDRDeviceError("USB 巡逻扫频静默超时 (连续空读)")
            else:
                empty_streak = 0

            if iq.size >= fft_n:
                db = _compute_window_psd_db(iq, fft_n, bin_hz, smooth_hz=smooth_hz)
                if on_window_spectrum is not None:
                    on_window_spectrum(db, cur_center, sr)
                inner = db[margin : fft_n - margin]

                if use_auto:
                    wstats = analyze_spectrum_thresholds(inner)
                    win_stats_list.append(wstats)
                    floor_db = float(manual_floor_db) if manual_floor_db is not None else wstats["floor_db"]
                    if manual_snr_db is not None:
                        ms = max(3.0, min(30.0, float(manual_snr_db)))
                        req_snr = max(3.0, ms * float(snr_scale))
                        req_pk = floor_db + req_snr
                    else:
                        req_snr = max(4.5, wstats["auto_snr_db"] * float(snr_scale))
                        req_pk = max(-108.0, floor_db + req_snr)
                else:
                    wstats = None
                    floor_db = float(np.percentile(inner, 25))
                    req_snr = float(fixed_snr_db)
                    req_pk = floor_db + req_snr

                mid = inner[1:-1]
                mask = (mid >= req_pk) & ((mid - floor_db) >= req_snr) & (mid >= inner[:-2]) & (mid >= inner[2:])
                dc_skip_bins = max(2, int(math.ceil(1500.0 / max(1.0, bin_hz))))
                min_prom = max(8.0, min(12.0, float(req_snr) * 0.55))
                for idx in (np.flatnonzero(mask) + 1).tolist():
                    val = float(inner[idx])
                    snr = val - floor_db
                    bin_idx = margin + idx
                    # Hardware DC offset sits at the scan window center; never treat it as a signal.
                    if abs(bin_idx - fft_n / 2.0) <= dc_skip_bins:
                        continue
                    f_hz = int(round(cur_center + (bin_idx - fft_n / 2.0) * bin_hz))
                    if lo <= f_hz <= hi:
                        if step_hz >= 25_000:
                            f_hz = int(round(f_hz / step_hz) * step_hz)
                        lo_off, hi_off, _, _ = infer_channel_profile(f_hz)
                        prom, width_hz = measure_peak_local_metrics(
                            db,
                            bin_idx,
                            bin_hz=bin_hz,
                            margin=margin,
                            half_window_hz=max(abs(lo_off), abs(hi_off)),
                        )
                        if prom < min_prom:
                            continue
                        bp = lookup_bandplan(f_hz)
                        max_bw = float((bp or {}).get("max_bw_hz") or 0.0)
                        if max_bw > 0.0 and width_hz > max_bw * 2.0:
                            continue
                        wbh = wb_inspector(db, cur_center, sr, f_hz) if wb_inspector is not None else None
                        peaks.append((f_hz, val, snr, wstats, wbh))

            if cur_center + usable_bw // 2 >= hi:
                break
            cur_center = min(hi, cur_center + usable_bw)
    finally:
        if restore_prev:
            try:
                sdr.set_center_freq(prev_center)
                sdr.read_iq(32768)
            except Exception:
                pass

    if win_stats_list:
        agg_stats = {
            "floor_db": round(float(np.median([s["floor_db"] for s in win_stats_list])), 1),
            "sigma_db": round(float(np.median([s["sigma_db"] for s in win_stats_list])), 2),
            "noise_headroom_db": round(float(np.median([s["noise_headroom_db"] for s in win_stats_list])), 2),
            "auto_snr_db": round(float(np.median([s["auto_snr_db"] for s in win_stats_list])), 1),
            "strong_snr_db": round(float(np.median([s["strong_snr_db"] for s in win_stats_list])), 1),
            "auto_min_peak_db": round(float(np.median([s["auto_min_peak_db"] for s in win_stats_list])), 1),
            "strong_min_peak_db": round(float(np.median([s["strong_min_peak_db"] for s in win_stats_list])), 1),
        }
    else:
        agg_stats = analyze_spectrum_thresholds(np.empty(0, dtype=np.float32))

    merged = _merge_peaks(peaks, min_sep_hz=max(3_500, int(round(step_hz * 0.72))))
    return merged, agg_stats, last_center


def extract_rf_telemetry(
    iq: np.ndarray,
    sample_rate_hz: int,
    center_freq_hz: int,
) -> dict[str, Any]:
    """Compute objective, model-agnostic RF physical measurements from baseband complex IQ."""
    if iq.size < 2048:
        return {
            "center_freq_hz": int(center_freq_hz),
            "sample_rate_hz": int(sample_rate_hz),
            "peak_offset_hz": 0.0,
            "peak_db": -100.0,
            "noise_floor_db": -100.0,
            "snr_db": 0.0,
            "occupied_bw_hz": 0.0,
            "spectral_flatness": 0.0,
            "envelope_cv": 0.0,
            "duty_cycle": 0.0,
            "spectrum_preview_db": [],
        }

    fft_n = max(512, min(4096, 1 << int(math.floor(math.log2(iq.size)))))
    pwr = compute_avg_psd_power(iq, fft_n, max_frames=32)
    db = 10.0 * np.log10(pwr + 1e-12)
    freqs = (np.arange(fft_n) - fft_n / 2.0) * (sample_rate_hz / float(fft_n))

    noise_floor_db = float(np.percentile(db, 20))
    peak_idx = int(np.argmax(db))
    peak_db = float(db[peak_idx])
    peak_offset_hz = float(freqs[peak_idx])
    snr_db = max(0.0, peak_db - noise_floor_db)

    bw_thresh = max(noise_floor_db + 4.0, peak_db - 10.0)
    above = freqs[db >= bw_thresh]
    occ_bw_hz = float(above[-1] - above[0]) if above.size >= 2 else float(sample_rate_hz / fft_n)

    in_band = pwr[db >= bw_thresh]
    if in_band.size >= 4:
        flatness = math.exp(float(np.mean(np.log(in_band + 1e-12)))) / float(np.mean(in_band) + 1e-12)
    else:
        flatness = 0.0

    step = max(1, iq.size // 32768)
    env = np.abs(iq[::step])
    env_mean = float(np.mean(env)) + 1e-9
    env_cv = float(np.std(env) / env_mean)
    env_thr = float(np.percentile(env, 25)) * 1.8
    duty_cycle = float(np.mean(env > env_thr))

    bins_out = 128
    stride = max(1, fft_n // bins_out)
    preview = [
        round(float(np.max(db[i * stride : (i + 1) * stride])), 1)
        for i in range(min(bins_out, fft_n // stride))
    ]

    return {
        "center_freq_hz": int(center_freq_hz),
        "sample_rate_hz": int(sample_rate_hz),
        "peak_offset_hz": round(peak_offset_hz, 1),
        "peak_db": round(peak_db, 1),
        "noise_floor_db": round(noise_floor_db, 1),
        "snr_db": round(snr_db, 1),
        "occupied_bw_hz": round(occ_bw_hz, 0),
        "spectral_flatness": round(flatness, 3),
        "envelope_cv": round(env_cv, 3),
        "duty_cycle": round(duty_cycle, 3),
        "spectrum_preview_db": preview,
    }


# Per-mode adaptive bandwidth priors: (auto_floor_hz, auto_ceiling_hz, core_search_hz, min_adj_sep_hz)
_ADAPTIVE_BW_PRIORS: dict[str, tuple[int, int, float, float]] = {
    "WFM": (100_000, 220_000, 35_000.0, 130_000.0),
    "NFM": (8_000, 25_000, 3_500.0, 7_500.0),
    "AM": (4_500, 12_000, 2_500.0, 3_800.0),
    "USB": (2_200, 4_000, 2_400.0, 2_800.0),
    "LSB": (2_200, 4_000, 2_400.0, 2_800.0),
    "CW": (400, 1_200, 400.0, 450.0),
}


def compute_max_hold_psd_db(
    iq: np.ndarray,
    fft_size: int,
    max_frames: int = 32,
) -> np.ndarray:
    """Compute fftshift'd per-bin max-hold PSD in dBFS (captures widest speech/modulation excursion)."""
    fft_n = max(256, min(int(fft_size), 1 << int(math.floor(math.log2(max(256, iq.size))))))
    win, win_norm = get_hann_window(fft_n)
    total_frames = iq.size // fft_n
    if total_frames <= 0:
        return np.full(fft_n, -100.0, dtype=np.float32)
    n_frames = min(int(max_frames), total_frames)
    if total_frames > n_frames:
        starts = np.linspace(0, iq.size - fft_n, n_frames, dtype=np.int64)
        frames = np.stack([iq[s : s + fft_n] for s in starts], axis=0)
    else:
        frames = iq[: n_frames * fft_n].reshape(n_frames, fft_n)
    specs = np.fft.fftshift(np.fft.fft(frames * win[None, :], axis=1), axes=1)
    pwr = specs.real * specs.real + specs.imag * specs.imag
    max_pwr = np.max(pwr, axis=0) / (win_norm * win_norm)
    return (10.0 * np.log10(max_pwr + 1e-12)).astype(np.float32, copy=False)


def _snap_bw_hz(bw_hz: float) -> int:
    v = float(bw_hz)
    if v < 4_000.0:
        step = 100.0
    elif v < 25_000.0:
        step = 500.0
    elif v < 100_000.0:
        step = 1_000.0
    else:
        step = 5_000.0
    return int(round(v / step) * step)


def _band_fallback_bw(mode: str, freq_hz: Optional[int]) -> int:
    m = mode.upper()
    spec = MODE_SPECS.get(m, MODE_SPECS["NFM"])
    return infer_fallback_bw(m, freq_hz, int(spec.default_bw_hz))


def estimate_adaptive_bandwidth(
    psd_db: np.ndarray,
    sample_rate_hz: int,
    target_offset_hz: float,
    mode: str,
    *,
    freq_hz: Optional[int] = None,
    max_bw_override_hz: Optional[int] = None,
) -> dict[str, Any]:
    """Estimate optimal demodulation filter bandwidth from measured PSD via:
    1) Occupied signal envelope (OBW) around target peak, and
    2) Adjacent-channel valley truncation (avoids neighbor carrier whistles, e.g. 5 kHz HF spacing).
    """
    m = str(mode).upper()
    if m not in MODE_SPECS:
        m = "NFM"
    sr = int(sample_rate_hz)
    n = int(psd_db.size)
    auto_floor, auto_ceil, core_search_hz, min_adj_sep_hz = _ADAPTIVE_BW_PRIORS[m]
    if max_bw_override_hz is not None and max_bw_override_hz > 0:
        auto_ceil = min(auto_ceil, int(max_bw_override_hz))

    fallback = clamp_mode_bandwidth(m, _band_fallback_bw(m, freq_hz), sample_rate_hz=sr)
    if n < 64 or sr <= 0:
        return {
            "bandwidth_hz": fallback,
            "signal_detected": False,
            "snr_db": 0.0,
            "obw_hz": 0,
            "adj_limited": False,
            "adj_limit_hz": None,
        }

    bin_hz = sr / float(n)
    center_f = n / 2.0 + float(target_offset_hz) / bin_hz
    c_bin = max(0, min(n - 1, int(round(center_f))))

    # Fine smoothing for peak/adjacent-carrier detection; slightly broader smoothing for voice OBW envelope
    fine_hz = 2_500.0 if m == "WFM" else (120.0 if m == "CW" else 250.0)
    fine_bins = max(1, min(9 if m == "WFM" else 3, int(round(fine_hz / bin_hz))))
    raw_f32 = psd_db.astype(np.float32, copy=False)
    sm = (
        np.convolve(raw_f32, np.ones(fine_bins, dtype=np.float32) / fine_bins, mode="same")
        if fine_bins > 1
        else raw_f32
    )
    env_hz = 4_000.0 if m == "WFM" else (150.0 if m == "CW" else 650.0)
    env_bins = max(1, min(15 if m == "WFM" else 7, int(round(env_hz / bin_hz))))
    sm_env = (
        np.convolve(raw_f32, np.ones(env_bins, dtype=np.float32) / env_bins, mode="same")
        if env_bins > 1
        else raw_f32
    )

    # Local noise floor estimate
    if sr <= 64_000:
        margin = max(2, int(n * 0.08))
        local = sm[margin : n - margin]
    else:
        loc_half = max(32, int(round(max(30_000.0, auto_ceil * 1.5) / bin_hz)))
        l0 = max(0, c_bin - loc_half)
        l1 = min(n, c_bin + loc_half + 1)
        local = sm[l0:l1]
    floor_db = float(analyze_spectrum_thresholds(local)["floor_db"]) if local.size >= 16 else float(np.percentile(sm, 25))

    # Locate target peak respecting mode sideband geometry
    core_bins = max(1, int(round(core_search_hz / bin_hz)))
    if m == "USB":
        p_lo, p_hi = c_bin, min(n, c_bin + core_bins + 1)
    elif m == "LSB":
        p_lo, p_hi = max(0, c_bin - core_bins), c_bin + 1
    else:
        p_lo, p_hi = max(0, c_bin - core_bins), min(n, c_bin + core_bins + 1)
    if p_hi <= p_lo:
        p_lo, p_hi = max(0, c_bin - 1), min(n, c_bin + 2)
    peak_bin = p_lo + int(np.argmax(sm[p_lo:p_hi]))
    peak_db = float(sm[peak_bin])
    snr_db = max(0.0, peak_db - floor_db)

    if snr_db < 4.5:
        return {
            "bandwidth_hz": fallback,
            "signal_detected": False,
            "snr_db": round(snr_db, 1),
            "obw_hz": 0,
            "adj_limited": False,
            "adj_limit_hz": None,
        }

    # Constraint B first: detect independent adjacent-channel carriers beyond `min_adj_sep_hz`
    # and locate the deepest valley between our signal and the nearest neighbor.
    adj_min_bins = max(3, int(round(min_adj_sep_hz / bin_hz)))
    adj_max_hz = min(sr * 0.42, max(min_adj_sep_hz * 1.8, auto_ceil * (1.25 if m in ("USB", "LSB") else 0.85)))
    adj_max_bins = max(adj_min_bins + 2, int(round(adj_max_hz / bin_hz)))
    adj_req_db = max(floor_db + 7.5, peak_db - 24.0)

    def _find_adjacent_valley(step: int) -> tuple[Optional[int], Optional[float]]:
        for d in range(adj_min_bins, adj_max_bins + 1):
            idx = peak_bin + step * d
            if idx <= 0 or idx >= n - 1:
                break
            v = float(sm[idx])
            if not (v >= adj_req_db and v >= float(sm[idx - 1]) and v >= float(sm[idx + 1])):
                continue
            seg_lo = min(peak_bin, idx) + 1
            seg_hi = max(peak_bin, idx)
            if seg_hi <= seg_lo:
                continue
            seg = sm[seg_lo:seg_hi]
            v_rel = int(np.argmin(seg))
            v_db = float(seg[v_rel])
            # Confirm a genuine spectral valley separates our signal from this adjacent carrier
            if v_db > min(peak_db, v) - 6.0:
                continue
            # Take midpoint of the contiguous trough around argmin (within +2 dB) so flat noise
            # floors center cleanly while distant sideband dips never pull the valley off-center.
            t_lo = v_rel
            while t_lo > 0 and float(seg[t_lo - 1]) <= v_db + 2.0:
                t_lo -= 1
            t_hi = v_rel
            while t_hi + 1 < seg.size and float(seg[t_hi + 1]) <= v_db + 2.0:
                t_hi += 1
            v_bin = seg_lo + int(round(0.5 * (t_lo + t_hi)))
            valley_off = abs(v_bin - center_f) * bin_hz
            adj_off = abs(idx - center_f) * bin_hz
            # Keep adjacent carrier deep in the FIR stopband (not merely past the -6 dB knee)
            guard_off = min(valley_off * 0.94, adj_off * (0.78 if m in ("USB", "LSB") else 0.58))
            return v_bin, guard_off
        return None, None

    left_v_bin, left_limit_hz = _find_adjacent_valley(-1)
    right_v_bin, right_limit_hz = _find_adjacent_valley(+1)

    # Constraint A: occupied signal envelope (OBW) bounded by any detected adjacent valley
    # AM voice sidebands typically sit 12-26 dB below the carrier, so allow deeper drop_db for AM
    drop_db = 26.0 if m == "AM" else (16.0 if m == "WFM" else 20.0)
    env_thr = max(floor_db + 4.0, float(sm_env[peak_bin]) - drop_db)
    obw_max_bins = max(2, int(round((auto_ceil if m in ("USB", "LSB") else auto_ceil * 0.65) / bin_hz)))

    def _scan_obw_side(step: int, stop_bin: Optional[int]) -> int:
        edge = peak_bin
        below_streak = 0
        for d in range(1, obw_max_bins + 1):
            idx = peak_bin + step * d
            if idx < 0 or idx >= n:
                break
            if stop_bin is not None and ((step < 0 and idx <= stop_bin) or (step > 0 and idx >= stop_bin)):
                edge = stop_bin
                break
            if float(sm_env[idx]) >= env_thr:
                edge = idx
                below_streak = 0
            else:
                below_streak += 1
                if below_streak >= 2:
                    break
        return edge

    lo_edge = _scan_obw_side(-1, left_v_bin)
    hi_edge = _scan_obw_side(+1, right_v_bin)

    if m == "USB":
        obw_hz = max(0.0, (hi_edge - center_f) * bin_hz)
        adj_limit_hz = right_limit_hz
    elif m == "LSB":
        obw_hz = max(0.0, (center_f - lo_edge) * bin_hz)
        adj_limit_hz = left_limit_hz
    else:
        half_lo = max(0.0, (center_f - lo_edge) * bin_hz)
        half_hi = max(0.0, (hi_edge - center_f) * bin_hz)
        obw_hz = 2.0 * max(half_lo, half_hi)
        side_limits = [v for v in (left_limit_hz, right_limit_hz) if v is not None]
        adj_limit_hz = (2.0 * min(side_limits)) if side_limits else None

    # Combine OBW (+15% margin), safe voice floor, ceiling, and adjacent-channel truncation
    est = max(float(auto_floor), obw_hz * 1.15)
    est = min(est, float(auto_ceil))
    adj_limited = False
    if adj_limit_hz is not None and adj_limit_hz < est:
        adj_floor = max(float(MODE_SPECS[m].min_bw_hz), float(auto_floor) * 0.78)
        est = max(adj_floor, adj_limit_hz)
        adj_limited = True

    snapped = _snap_bw_hz(est)
    final_bw = clamp_mode_bandwidth(m, snapped, sample_rate_hz=sr)
    return {
        "bandwidth_hz": int(final_bw),
        "signal_detected": True,
        "snr_db": round(snr_db, 1),
        "obw_hz": int(round(obw_hz)),
        "adj_limited": bool(adj_limited),
        "adj_limit_hz": int(round(adj_limit_hz)) if adj_limit_hz is not None else None,
    }
