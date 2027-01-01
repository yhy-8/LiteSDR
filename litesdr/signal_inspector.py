"""Pure NumPy/SciPy Mode-Independent Physical Signal Classifier & Health Inspector.

Completely independent of whichever demodulation mode the user currently selected:
1. Measures the signal's true intrinsic occupied bandwidth (`obw_hz`, `-6 dB` / `-12 dB` / `-20 dB`)
   directly from the spectrum, and adapts core/shoulder geometry to the signal's OWN width.
2. Runs 7 explainable physical & EMI checks (zero neural models):
   - Noise floor significance & spectral flatness (CFAR/MAD SNR, Z-score, Wiener entropy)
   - Adaptive core-to-shoulder cleanliness (main peak isolation, shoulder spurs, core energy ratio, symmetry)
   - Periodic mechanical impulse / clock EMI detector (USB 1 kHz SOF, 50/100/120 Hz hum, clock pulse trains)
   - Fine internal spectral comb detector (catches 0.4–5 kHz comb sidebands inside a narrow cluster)
   - Wideband comb/harmonic scanner (catches 15–260 kHz SMPS / DC-DC / display clock combs)
   - Intrinsic modulation classifier (auto-distinguishes WFM broadcast, AM voice, NFM voice,
     FSK digital, ASK/OOK burst, SSB voice, CW, dead carrier/crystal spur)
   - Center frequency stability & drift morphology (crystal-stable vs erratic wander vs linear Doppler)
   - Bandplan & channel grid prior context (ITU R3 / China national allocation alignment)
3. Reports verdict, auto-detected signal type (`sub_label`), suggested demodulation mode (if mismatched
   with user's active mode), calibrated confidence, and concise Chinese physical evidence lines.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Optional
import time

import numpy as np
from scipy.signal import butter, sosfilt

from .band_scanner import analyze_spectrum_thresholds
from .bandplan import lookup_bandplan
from .dsp import compute_avg_psd_power, freq_shift_iq

VERDICT_META: dict[str, dict[str, str]] = {
    "valid": {"label": "有效信号", "tone": "ok"},
    "carrier": {"label": "纯载波", "tone": "carrier"},
    "interference": {"label": "疑似干扰", "tone": "bad"},
    "uncertain": {"label": "信号偏弱", "tone": "warn"},
    "noise_floor": {"label": "无信号", "tone": "muted"},
    "analyzing": {"label": "检测中...", "tone": "muted"},
}

_VALID_MODES = ("WFM", "NFM", "AM", "USB", "LSB", "CW")


def _robust_local_floor(
    spec_db: np.ndarray,
    center_bin: int,
    half_win_bins: int,
    exclude_core_bins: int = 0,
) -> tuple[float, float]:
    n = int(spec_db.size)
    lo = max(0, center_bin - half_win_bins)
    hi = min(n, center_bin + half_win_bins + 1)
    seg = spec_db[lo:hi]
    if exclude_core_bins > 0 and seg.size > exclude_core_bins * 2 + 16:
        c_rel = center_bin - lo
        mask = np.ones(seg.size, dtype=bool)
        mask[max(0, c_rel - exclude_core_bins) : min(seg.size, c_rel + exclude_core_bins + 1)] = False
        outer = seg[mask]
        if outer.size >= 16:
            seg = outer
    if seg.size < 16:
        st = analyze_spectrum_thresholds(spec_db[max(0, int(n * 0.08)) : min(n, int(n * 0.92))])
        return float(st["floor_db"]), float(st["sigma_db"])
    st = analyze_spectrum_thresholds(seg)
    return float(st["floor_db"]), float(st["sigma_db"])


def _measure_intrinsic_bandwidth(
    spec_db: np.ndarray,
    peak_bin: int,
    floor_db: float,
    sigma_db: float,
    bin_hz: float,
    max_scan_hz: float = 165_000.0,
) -> tuple[float, float, float]:
    """Measure contiguous occupied bandwidth around `peak_bin` at -6 dB, -12 dB (OBW), and -20 dB."""
    n = int(spec_db.size)
    # Light smoothing so narrow voice/FM dips inside a single station don't prematurely break contiguous OBW
    sm_bins = max(1, min(7, int(round(800.0 / max(1.0, bin_hz)))))
    if sm_bins > 1 and n >= sm_bins * 3:
        sm = np.convolve(spec_db.astype(np.float32, copy=False), np.ones(sm_bins, dtype=np.float32) / sm_bins, mode="same")
    else:
        sm = spec_db
    peak_sm = float(sm[peak_bin])
    max_bins = max(2, min(n // 2 - 2, int(round(max_scan_hz / max(1.0, bin_hz)))))

    def _scan_width(drop_db: float, gap_allow: int = 3) -> float:
        thr = max(floor_db + max(4.2, 2.4 * sigma_db), peak_sm - drop_db)
        lo_b = peak_bin
        gap = 0
        for d in range(1, max_bins + 1):
            idx = peak_bin - d
            if idx < 0:
                break
            if float(sm[idx]) >= thr:
                lo_b = idx
                gap = 0
            else:
                gap += 1
                if gap >= gap_allow:
                    break
        hi_b = peak_bin
        gap = 0
        for d in range(1, max_bins + 1):
            idx = peak_bin + d
            if idx >= n:
                break
            if float(sm[idx]) >= thr:
                hi_b = idx
                gap = 0
            else:
                gap += 1
                if gap >= gap_allow:
                    break
        return max(bin_hz, float(hi_b - lo_b + 1) * bin_hz)

    bw6 = _scan_width(6.0, gap_allow=2)
    bw12 = _scan_width(12.0, gap_allow=3)
    bw20 = _scan_width(20.0, gap_allow=4)
    return bw6, bw12, bw20


def _analyze_core_shoulder_agnostic(
    spec_db: np.ndarray,
    sr_hz: float,
    target_offset_hz: float,
) -> dict[str, Any]:
    """Mode-independent spectral measurement: locates peak, measures intrinsic OBW,
    and evaluates core-to-shoulder cleanliness at the signal's OWN natural bandwidth scale.
    """
    n = int(spec_db.size)
    bin_hz = float(sr_hz) / float(max(1, n))
    max_obs_hz = sr_hz * 0.44

    center_f = n / 2.0 + float(target_offset_hz) / bin_hz
    c_bin = max(0, min(n - 1, int(round(center_f))))

    # Initial floor estimate over broad local region
    init_half_bins = min(n // 2 - 2, max(24, int(round(min(max_obs_hz, 180_000.0) / bin_hz))))
    init_fl, init_sig = _robust_local_floor(spec_db, c_bin, init_half_bins, exclude_core_bins=max(2, int(round(6_000.0 / bin_hz))))

    # Search ±15 kHz around tuned VFO first; only widen to ±45 kHz if no local peak exists (e.g. off-center WFM)
    s_narrow = max(2, int(round(min(max_obs_hz * 0.7, 15_000.0) / bin_hz)))
    p_lo, p_hi = max(0, c_bin - s_narrow), min(n, c_bin + s_narrow + 1)
    peak_bin = p_lo + int(np.argmax(spec_db[p_lo:p_hi]))
    peak_db = float(spec_db[peak_bin])
    if (peak_db - init_fl) < 6.0 and sr_hz >= 200_000:
        s_wide = max(s_narrow, int(round(min(max_obs_hz * 0.6, 45_000.0) / bin_hz)))
        w_lo, w_hi = max(0, c_bin - s_wide), min(n, c_bin + s_wide + 1)
        cand_bin = w_lo + int(np.argmax(spec_db[w_lo:w_hi]))
        if float(spec_db[cand_bin]) > peak_db + 3.0:
            peak_bin = cand_bin
            peak_db = float(spec_db[peak_bin])

    peak_off_hz = (peak_bin - n / 2.0) * bin_hz

    # Twin-tone (2FSK/GFSK) centering: if a comparable secondary lobe (>= peak_db - 6 dB) exists
    # within 1.0..8.5 kHz of the peak, center on the power-weighted centroid so both mark/space
    # tones stay inside the core instead of one tone spilling into the shoulder as an asymmetric spur.
    twin_span_hz = 0.0
    if (peak_db - init_fl) >= 10.0 and sr_hz >= 24_000:
        tw_half = max(3, int(round(min(max_obs_hz * 0.5, 8_500.0) / bin_hz)))
        t_lo, t_hi = max(0, peak_bin - tw_half), min(n, peak_bin + tw_half + 1)
        seg_tw = spec_db[t_lo:t_hi]
        strong_rel = np.flatnonzero(seg_tw >= (peak_db - 6.0))
        if strong_rel.size >= 2:
            strong_bins = t_lo + strong_rel
            span_hz = float((strong_bins[-1] - strong_bins[0]) * bin_hz)
            mid_lo, mid_hi = int(strong_bins[0]) + 1, int(strong_bins[-1])
            has_valley = mid_hi > mid_lo and float(np.min(spec_db[mid_lo:mid_hi])) <= (peak_db - 4.5)
            # Only recenter for bimodal twin-tone FSK (two separated lobes with a clear valley in between)
            if has_valley and 1_200.0 <= span_hz <= 10_000.0 and (strong_rel.size / float(max(1, seg_tw.size))) < 0.35:
                w_lin = np.power(10.0, (seg_tw[strong_rel] - peak_db) / 10.0)
                c_bin_tw = int(round(float(np.sum(strong_bins * w_lin) / (float(np.sum(w_lin)) + 1e-18))))
                peak_bin = max(0, min(n - 1, c_bin_tw))
                peak_off_hz = (peak_bin - n / 2.0) * bin_hz
                twin_span_hz = span_hz

    # Measure intrinsic occupied bandwidth directly from PSD (independent of user's demod mode!)
    bw6, obw_hz, bw20 = _measure_intrinsic_bandwidth(
        spec_db, peak_bin, init_fl, init_sig, bin_hz, max_scan_hz=min(max_obs_hz * 0.85, 165_000.0)
    )
    if twin_span_hz > 0.0:
        obw_hz = max(obw_hz, twin_span_hz + 1_500.0)
        bw6 = max(bw6, twin_span_hz + 1_000.0)

    # Choose natural core/shoulder geometry from the signal's OWN measured OBW!
    if obw_hz >= 45_000.0:
        bw_scale = "wide"
        core_half = min(92_000.0, max(35_000.0, obw_hz * 0.56))
        sh_in = core_half + 20_000.0
        sh_out = min(max_obs_hz, core_half + 95_000.0)
    elif obw_hz >= 12_000.0:
        bw_scale = "medium"
        # Evaluate shoulder tightly enough to expose messy 10-40 kHz interference skirts!
        core_half = max(4_500.0, min(9_500.0, bw6 * 0.75 + 2_000.0))
        sh_in = core_half + 1_800.0
        sh_out = min(max_obs_hz, max(24_000.0, obw_hz * 1.9))
    elif obw_hz >= 2_500.0:
        bw_scale = "narrow"
        core_half = max(2_200.0, min(5_200.0, obw_hz * 0.58))
        sh_in = core_half + 1_500.0
        sh_out = min(max_obs_hz, max(14_000.0, core_half * 3.5))
    else:
        bw_scale = "ultra_narrow"
        core_half = 2_000.0
        sh_in = 3_500.0
        sh_out = min(max_obs_hz, 14_000.0)

    eff_sh_out = max(core_half + bin_hz * 3.0, min(sh_out, max_obs_hz))
    eff_sh_in = min(sh_in, max(core_half + bin_hz * 1.5, eff_sh_out * 0.45))

    # Refine local noise floor excluding the signal's own core
    loc_half_hz = max(eff_sh_out * 2.5, 55_000.0 if bw_scale != "wide" else 360_000.0)
    loc_half_bins = min(n // 2 - 2, max(24, int(round(loc_half_hz / bin_hz))))
    core_bins = max(1, int(round(core_half / bin_hz)))
    floor_db, sigma_db = _robust_local_floor(spec_db, peak_bin, loc_half_bins, exclude_core_bins=core_bins)

    # Re-measure intrinsic bandwidth with refined floor
    bw6, obw_hz, bw20 = _measure_intrinsic_bandwidth(
        spec_db, peak_bin, floor_db, sigma_db, bin_hz, max_scan_hz=min(max_obs_hz * 0.85, 165_000.0)
    )
    if twin_span_hz > 0.0:
        obw_hz = max(obw_hz, twin_span_hz + 1_500.0)
        bw6 = max(bw6, twin_span_hz + 1_000.0)

    snr_db = max(0.0, peak_db - floor_db)
    z_score = snr_db / max(0.8, sigma_db)

    freqs = (np.arange(n, dtype=np.float64) - n / 2.0) * bin_hz
    rel = freqs - peak_off_hz
    abs_rel = np.abs(rel)

    core_mask = abs_rel <= core_half
    sh_mask = (abs_rel >= eff_sh_in) & (abs_rel <= eff_sh_out)

    core_db = spec_db[core_mask]
    sh_db = spec_db[sh_mask]

    # Spectral flatness over core + inner shoulder
    flat_mask = abs_rel <= max(core_half * 2.2, eff_sh_in * 1.4)
    flat_db = spec_db[flat_mask]
    if flat_db.size >= 6:
        lin_p = np.power(10.0, np.clip(flat_db, -140.0, 20.0) / 10.0)
        geom = math.exp(float(np.mean(np.log(lin_p + 1e-18))))
        arith = float(np.mean(lin_p)) + 1e-18
        spectral_flatness = max(0.0, min(1.0, geom / arith))
    else:
        spectral_flatness = 1.0

    # Carrier dominance: linear power within ±450 Hz of peak vs total excess power in core
    floor_lin = 10.0 ** (floor_db / 10.0)
    core_ex = np.maximum(0.0, np.power(10.0, core_db / 10.0) - floor_lin)
    sh_ex = np.maximum(0.0, np.power(10.0, sh_db / 10.0) - floor_lin) if sh_db.size else np.empty(0)
    tot_ex = float(np.sum(core_ex)) + float(np.sum(sh_ex))
    core_energy_ratio = float(np.sum(core_ex) / tot_ex) if tot_ex > 1e-18 else 0.0

    carr_mask = abs_rel <= max(450.0, bin_hz * 1.6)
    carr_ex = np.maximum(0.0, np.power(10.0, spec_db[carr_mask] / 10.0) - floor_lin)
    core_sum = float(np.sum(core_ex))
    carrier_dominance = float(np.sum(carr_ex) / core_sum) if core_sum > 1e-18 else 0.0

    # Shoulder metrics
    if sh_db.size >= 4:
        sh_p90 = float(np.percentile(sh_db, 90))
        sh_max = float(np.max(sh_db))
        core_to_shoulder_db = peak_db - sh_p90
        core_to_shoulder_max_db = peak_db - sh_max
    else:
        sh_p90 = floor_db
        sh_max = floor_db
        core_to_shoulder_db = snr_db
        core_to_shoulder_max_db = snr_db

    # Shoulder abnormal spur count: must rise significantly above BOTH local noise floor
    # AND -24 dBc relative to main peak (prevents harmless -35 dBc FM/FSK skirt ripples at +50 dB SNR).
    spur_thr = max(floor_db + max(6.0, 3.2 * sigma_db), peak_db - 24.0)
    min_spur_sep_hz = 750.0 if bw_scale != "wide" else 18_000.0
    min_spur_sep_bins = max(2, int(round(min_spur_sep_hz / bin_hz)))

    sh_indices = np.flatnonzero(sh_mask)
    spur_bins: list[int] = []
    if sh_indices.size >= 3:
        if bin_hz < 350.0 and n >= 16:
            sm_sp = np.convolve(spec_db, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
        else:
            sm_sp = spec_db
        cand_spurs: list[tuple[int, float]] = []
        for idx in sh_indices.tolist():
            if idx <= 0 or idx >= n - 1:
                continue
            v = float(sm_sp[idx])
            if v >= spur_thr and v >= float(sm_sp[idx - 1]) and v >= float(sm_sp[idx + 1]):
                cand_spurs.append((idx, v))
        cand_spurs.sort(key=lambda t: t[1], reverse=True)
        for idx, _v in cand_spurs:
            if all(abs(idx - kept) >= min_spur_sep_bins for kept in spur_bins):
                spur_bins.append(idx)

    shoulder_spur_count = len(spur_bins)

    # Sideband symmetry (both core-edge and shoulder)
    sideband_symmetry = 1.0
    shoulder_asym_db = 0.0
    left_mask = (rel <= -eff_sh_in) & (rel >= -eff_sh_out)
    right_mask = (rel >= eff_sh_in) & (rel <= eff_sh_out)
    l_db = spec_db[left_mask][::-1]
    r_db = spec_db[right_mask]
    m_len = min(l_db.size, r_db.size)
    if m_len >= 4:
        l_ex = np.maximum(0.0, l_db[:m_len] - floor_db)
        r_ex = np.maximum(0.0, r_db[:m_len] - floor_db)
        shoulder_asym_db = abs(float(np.percentile(l_db[:m_len], 90)) - float(np.percentile(r_db[:m_len], 90)))
        norm_l = float(np.linalg.norm(l_ex))
        norm_r = float(np.linalg.norm(r_ex))
        if norm_l > 2.0 or norm_r > 2.0:
            denom = max(1e-6, norm_l * norm_r)
            sideband_symmetry = float(np.dot(l_ex, r_ex) / denom) if (norm_l > 0.5 and norm_r > 0.5) else 0.0

    # Skirt ratio (bw20 / max(bw6, 1k)): clean voice/FM has steep skirts; messy clock/impulse EMI has fat ragged skirts
    skirt_ratio = float(bw20 / max(1_500.0, bw6))

    return {
        "peak_bin": peak_bin,
        "peak_db": round(peak_db, 1),
        "peak_offset_hz": round(peak_off_hz, 1),
        "floor_db": round(floor_db, 1),
        "sigma_db": round(sigma_db, 2),
        "snr_db": round(snr_db, 1),
        "z_score": round(z_score, 2),
        "spectral_flatness": round(spectral_flatness, 3),
        "bw_scale": bw_scale,
        "bw_6db_hz": round(bw6, 0),
        "obw_hz": round(obw_hz, 0),
        "bw_20db_hz": round(bw20, 0),
        "skirt_ratio": round(skirt_ratio, 2),
        "carrier_dominance": round(carrier_dominance, 3),
        "core_to_shoulder_db": round(core_to_shoulder_db, 1),
        "core_to_shoulder_max_db": round(core_to_shoulder_max_db, 1),
        "shoulder_spur_count": int(shoulder_spur_count),
        "core_energy_ratio": round(core_energy_ratio, 3),
        "sideband_symmetry": round(sideband_symmetry, 3),
        "shoulder_asym_db": round(shoulder_asym_db, 1),
        "bin_hz": round(bin_hz, 1),
    }


def _extract_distinct_peaks(
    seg: np.ndarray,
    thr: float,
    to_coord,
    min_sep_hz: float,
    limit: int,
) -> list[float]:
    """Find strongest local maxima in `seg` above `thr`, enforcing `min_sep_hz` separation."""
    mid = seg[1:-1]
    rel_idxs = np.flatnonzero((mid >= thr) & (mid >= seg[:-2]) & (mid >= seg[2:])) + 1
    if rel_idxs.size == 0:
        return []
    raw = sorted(
        [(float(to_coord(ri)), float(seg[ri])) for ri in rel_idxs.tolist()],
        key=lambda x: x[1],
        reverse=True,
    )
    kept: list[float] = []
    for coord, _val in raw[:limit]:
        if all(abs(coord - prev) >= min_sep_hz for prev in kept):
            kept.append(coord)
    return kept


def _find_comb_order(
    peaks: np.ndarray,
    anchors: list[float],
    min_df: float,
    max_df: float,
    tol_hz: float,
    max_k: int,
    *,
    allow_sparse_symmetric: bool = False,
    skip_df_fn=None,
) -> tuple[int, float]:
    """Search for equal-spaced harmonic comb teeth around `anchors` within `[min_df, max_df]`."""
    best_order = 0
    best_df = 0.0
    for f0 in anchors:
        rel_d = np.abs(peaks - f0)
        for df in rel_d[(rel_d >= min_df) & (rel_d <= max_df)].tolist():
            if skip_df_fn is not None and skip_df_fn(df):
                continue
            pos = 0
            for k in range(1, max_k + 1):
                if np.any(np.abs(peaks - (f0 + k * df)) <= tol_hz):
                    pos += 1
                else:
                    break
            neg = 0
            for k in range(1, max_k + 1):
                if np.any(np.abs(peaks - (f0 - k * df)) <= tol_hz):
                    neg += 1
                else:
                    break
            order = pos + neg
            if allow_sparse_symmetric and pos >= 1 and neg >= 1:
                sparse = sum(
                    1 for k in (-4, -3, -2, -1, 1, 2, 3, 4) if np.any(np.abs(peaks - (f0 + k * df)) <= tol_hz)
                )
                order = max(order, sparse)
            if order > best_order:
                best_order = order
                best_df = float(df)
    return int(best_order), float(best_df)


def _check_fine_spectral_comb(
    spec_db: np.ndarray,
    sr_hz: float,
    peak_bin: int,
    floor_db: float,
    sigma_db: float,
) -> dict[str, Any]:
    """Detect fine internal equal-spaced comb teeth (e.g. 1 kHz USB SOF sidebands) within +-25 kHz."""
    n = int(spec_db.size)
    bin_hz = float(sr_hz) / float(max(1, n))
    if n < 512 or bin_hz > 260.0:
        return {"fine_comb_order": 0, "fine_comb_spacing_hz": 0.0}

    half_bins = min(n // 2 - 2, int(round(25_000.0 / bin_hz)))
    lo = max(1, peak_bin - half_bins)
    hi = min(n - 1, peak_bin + half_bins)
    seg = spec_db[lo:hi]
    if seg.size < 16:
        return {"fine_comb_order": 0, "fine_comb_spacing_hz": 0.0}

    thr = floor_db + max(9.0, 4.5 * sigma_db)
    peaks_off = _extract_distinct_peaks(
        seg, thr, lambda ri: (lo + ri - peak_bin) * bin_hz, min_sep_hz=280.0, limit=45
    )
    if len(peaks_off) < 5:
        return {"fine_comb_order": 0, "fine_comb_spacing_hz": 0.0}

    arr = np.array(peaks_off, dtype=np.float64)
    best_order, best_df = _find_comb_order(
        arr,
        arr[:4].tolist(),
        min_df=400.0,
        max_df=5_000.0,
        tol_hz=max(bin_hz * 1.8, 65.0),
        max_k=8,
    )
    return {"fine_comb_order": best_order, "fine_comb_spacing_hz": round(best_df, 1)}


def _check_wideband_comb(
    spec_db: np.ndarray,
    center_hz: float,
    sr_hz: float,
    target_freq_hz: float,
    is_wideband_fm_broadcast: bool = False,
) -> dict[str, Any]:
    """Wideband equal-spacing comb/harmonic scan (catches 15-260 kHz SMPS & clock interference)."""
    n = int(spec_db.size)
    if n < 256 or sr_hz < 180_000:
        return {"comb_order": 0, "comb_spacing_hz": 0.0, "checked": False}

    # Skip 100/200 kHz raster multiples inside FM broadcast band when the signal itself is WFM-like;
    # for wide WFM stations, ignore spacings < 180 kHz so internal 19/38/57 kHz stereo/Bessel lobes are never flagged.
    skip_fm_raster = (87_000_000 <= target_freq_hz <= 108_000_000) and is_wideband_fm_broadcast
    min_comb_df = 180_000.0 if is_wideband_fm_broadcast else 15_000.0

    margin = int(n * 0.08)
    inner = spec_db[margin : n - margin]
    st = analyze_spectrum_thresholds(inner)
    thr = float(st["floor_db"]) + max(8.5, 4.4 * float(st["sigma_db"]))
    bin_hz = float(sr_hz) / float(n)

    peaks_hz = _extract_distinct_peaks(
        inner,
        thr,
        lambda ri: center_hz + (margin + ri - n / 2.0) * bin_hz,
        min_sep_hz=6_000.0,
        limit=64,
    )
    if len(peaks_hz) < 4:
        return {"comb_order": 0, "comb_spacing_hz": 0.0, "checked": True}

    peaks_arr = np.array(peaks_hz, dtype=np.float64)
    anchor_idxs = np.flatnonzero(np.abs(peaks_arr - target_freq_hz) <= 12_000.0)
    if anchor_idxs.size == 0:
        return {"comb_order": 0, "comb_spacing_hz": 0.0, "checked": True}

    skip_fn = (
        (lambda df: abs(df - round(df / 100_000.0) * 100_000.0) < 4_000.0) if skip_fm_raster else None
    )
    best_order, best_spacing = _find_comb_order(
        peaks_arr,
        [float(peaks_arr[i]) for i in anchor_idxs.tolist()[:4]],
        min_df=min_comb_df,
        max_df=260_000.0,
        tol_hz=max(bin_hz * 2.0, 1_250.0),
        max_k=5,
        allow_sparse_symmetric=True,
        skip_df_fn=skip_fn,
    )
    return {
        "comb_order": best_order,
        "comb_spacing_hz": round(best_spacing, 0),
        "checked": True,
    }


def _check_periodic_impulse_emi(env: np.ndarray, sr_hz: float) -> dict[str, Any]:
    """Detect mechanical periodic clock / USB SOF / mains-hum pulse trains in signal envelope.

    Real human speech and random digital payloads have broadband/aperiodic envelopes;
    USB 1 kHz SOF, HDMI/PCIe clocks, and switching hum lock envelope power into sharp
    integer harmonics (f0, 2*f0, 3*f0...) with high period-to-period waveform correlation.
    """
    empty = {
        "periodic_emi": False,
        "periodic_freq_hz": 0.0,
        "periodic_harmonics": 0,
        "periodic_corr": 0.0,
        "periodic_energy_ratio": 0.0,
    }
    if env.size < 512 or sr_hz < 4_000.0:
        return empty

    # Guard against unit-normalization false positives on clean constant-envelope signals
    # (e.g. WFM/NFM/FSK with 1-3% USB/mains supply ripple riding on the RTL-SDR ADC).
    raw_mean = float(np.mean(env)) + 1e-12
    raw_cv = float(np.std(env) / raw_mean)
    if raw_cv < 0.22:
        return empty

    # Downsample envelope gently to ~16–24 kHz for fast, crisp 25–8000 Hz spectral inspection
    dec = max(1, int(sr_hz // 20_000.0))
    n_d = env.size // dec
    if n_d < 256:
        return empty
    ev = env[: n_d * dec].reshape(n_d, dec).mean(axis=1) if dec > 1 else env
    e_sr = sr_hz / float(dec)
    # Limit to at most 2.0s for sub-millisecond FFT speed
    max_n = min(ev.size, int(round(e_sr * 2.0)))
    ev = ev[:max_n]
    ev_ac = ev - float(np.mean(ev))
    if float(np.std(ev_ac)) < 1e-6:
        return empty

    n_fft = ev_ac.size
    win = np.hanning(n_fft)
    spec = np.abs(np.fft.rfft(ev_ac * win)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / e_sr)
    df_bin = float(e_sr) / float(n_fft)

    valid = (freqs >= 45.0) & (freqs <= min(4_500.0, e_sr * 0.42))
    v_spec = spec[valid]
    v_freqs = freqs[valid]
    if v_spec.size < 32:
        return empty

    v_db = 10.0 * np.log10(v_spec + 1e-18)
    med_db = float(np.median(v_db))
    pk_rel = int(np.argmax(v_db))
    f_fund = float(v_freqs[pk_rel])
    pk_prom = float(v_db[pk_rel] - med_db)
    if pk_prom < 18.0:
        return empty

    # Check if f_fund is actually 2x a lower fundamental (e.g. 2000 Hz stronger than 1000 Hz)
    for div in (2, 3):
        sub_f = f_fund / float(div)
        if sub_f >= 45.0:
            sub_idx = int(round(sub_f / df_bin))
            if 1 <= sub_idx < spec.size - 1:
                sub_db = 10.0 * math.log10(float(np.max(spec[max(0, sub_idx - 2) : min(spec.size, sub_idx + 3)])) + 1e-18)
                if sub_db >= med_db + 16.0 and sub_db >= float(v_db[pk_rel]) - 10.0:
                    f_fund = sub_f
                    break

    # Count sharp integer harmonics k = 1..6 and compute fraction of total envelope AC power in them
    tot_ac_pwr = float(np.sum(spec[freqs >= 2.0])) + 1e-18
    harm_pwr = 0.0
    harm_count = 0
    tol_bins = max(2, int(round(max(12.0, f_fund * 0.012) / max(0.1, df_bin))))
    for k in range(1, 7):
        fk = k * f_fund
        if fk >= e_sr * 0.45:
            break
        ci = int(round(fk / df_bin))
        lo_i = max(0, ci - tol_bins)
        hi_i = min(spec.size, ci + tol_bins + 1)
        if hi_i <= lo_i:
            continue
        seg_p = spec[lo_i:hi_i]
        seg_max_db = 10.0 * math.log10(float(np.max(seg_p)) + 1e-18)
        if seg_max_db >= med_db + 12.0:
            harm_count += 1
            harm_pwr += float(np.sum(seg_p))

    energy_ratio = float(harm_pwr / tot_ac_pwr)
    if harm_count < 3 or energy_ratio < 0.28:
        return {
            "periodic_emi": False,
            "periodic_freq_hz": round(f_fund, 1),
            "periodic_harmonics": int(harm_count),
            "periodic_corr": 0.0,
            "periodic_energy_ratio": round(energy_ratio, 3),
        }

    # Verify mechanical period-to-period waveform repeatability (excludes random speech / modulated tones)
    period_samps = int(round(e_sr / f_fund))
    corr_mean = 0.0
    if 8 <= period_samps <= ev_ac.size // 6:
        n_frames = min(40, ev_ac.size // period_samps)
        frames = ev_ac[: n_frames * period_samps].reshape(n_frames, period_samps)
        norms = np.linalg.norm(frames, axis=1)
        valid_f = norms > 1e-6
        if int(np.sum(valid_f)) >= 6:
            fn = frames[valid_f] / norms[valid_f, None]
            # Correlation of each frame with mean template
            tmpl = np.mean(fn, axis=0)
            t_norm = float(np.linalg.norm(tmpl))
            if t_norm > 1e-6:
                corr_mean = float(np.mean(fn @ (tmpl / t_norm)))

    # Voiced human speech also puts stable pitch harmonics (e.g. ~73 Hz glottal pulses)
    # into the AM envelope, but with much shallower envelope CV. Require a deeply
    # impulsive envelope, and for low pitch (<150 Hz, overlapping adult voice) demand
    # a nearly pure, highly repeatable comb before calling it mechanical clock EMI.
    is_emi = (
        raw_cv >= 0.40
        and (
            (harm_count >= 3 and energy_ratio >= 0.40 and corr_mean >= 0.58)
            or (harm_count >= 4 and energy_ratio >= 0.30 and corr_mean >= 0.65)
        )
        and (f_fund >= 150.0 or (energy_ratio >= 0.65 and corr_mean >= 0.90))
    )
    return {
        "periodic_emi": bool(is_emi),
        "periodic_freq_hz": round(f_fund, 1),
        "periodic_harmonics": int(harm_count),
        "periodic_corr": round(corr_mean, 3),
        "periodic_energy_ratio": round(energy_ratio, 3),
    }


def _extract_active_iq(
    iq: np.ndarray,
    sr_hz: float,
    focus_offset_hz: float = 0.0,
    focus_half_hz: Optional[float] = None,
) -> tuple[np.ndarray, float, list[float]]:
    """Extract active signal frames (strips Sentinel hangover silence) & focused power-weighted centroid track."""
    n = iq.size
    if n < 512 or sr_hz <= 0:
        return iq, 0.0, []

    blk = max(256, min(8192, int(round(sr_hz * 0.12))))
    nb = n // blk
    if nb < 3:
        return iq, n / float(sr_hz), []

    fft_n = 1 << int(math.floor(math.log2(max(256, min(2048, blk)))))
    win = np.hanning(fft_n).astype(np.float32)
    bin_hz = float(sr_hz) / float(fft_n)
    dc_bin = fft_n // 2
    freqs_fft = (np.arange(fft_n, dtype=np.float64) - dc_bin) * bin_hz

    if focus_half_hz is not None and focus_half_hz > 0:
        f_lo = int(max(0, math.floor(dc_bin + (focus_offset_hz - focus_half_hz) / bin_hz)))
        f_hi = int(min(fft_n, math.ceil(dc_bin + (focus_offset_hz + focus_half_hz) / bin_hz) + 1))
        if f_hi <= f_lo + 2:
            f_lo, f_hi = 0, fft_n
    else:
        f_lo, f_hi = 0, fft_n

    blk_snrs = np.empty(nb, dtype=np.float32)
    blk_peak_hz = np.empty(nb, dtype=np.float64)
    for i in range(nb):
        seg = iq[i * blk : i * blk + fft_n]
        sp = np.fft.fftshift(np.fft.fft(seg * win))
        pwr = sp.real * sp.real + sp.imag * sp.imag
        db = 10.0 * np.log10(pwr + 1e-12)
        fl = float(np.median(db))
        sub_db = db[f_lo:f_hi]
        pi_rel = int(np.argmax(sub_db))
        pi = f_lo + pi_rel
        pk_val = float(db[pi])
        blk_snrs[i] = pk_val - fl
        sub_pwr = pwr[f_lo:f_hi]
        sub_freqs = freqs_fft[f_lo:f_hi]
        sig_mask = sub_db >= max(fl + 6.0, pk_val - 12.0)
        if int(np.sum(sig_mask)) >= 1:
            w_p = sub_pwr[sig_mask].astype(np.float64)
            blk_peak_hz[i] = float(np.sum(sub_freqs[sig_mask] * w_p) / (float(np.sum(w_p)) + 1e-18))
        else:
            blk_peak_hz[i] = (pi - dc_bin) * bin_hz

    max_snr = float(np.max(blk_snrs))
    if max_snr < 5.0:
        return iq, n / float(sr_hz), []

    act_thr = max(6.0, max_snr - 9.0)
    act_idxs = np.flatnonzero(blk_snrs >= act_thr)
    if act_idxs.size == 0:
        return iq, n / float(sr_hz), []

    active_chunks = [iq[int(i) * blk : (int(i) + 1) * blk] for i in act_idxs.tolist()]
    active_iq = np.concatenate(active_chunks)
    peak_track = [float(blk_peak_hz[int(i)]) for i in act_idxs.tolist()]
    return active_iq, active_iq.size / float(sr_hz), peak_track


def _analyze_modulation_and_stability(
    iq: np.ndarray,
    sr_hz: float,
    peak_offset_hz: float,
    obw_hz: float,
    bw_scale: str,
    peak_freq_history: Optional[list[float]] = None,
) -> dict[str, Any]:
    """Mode-independent narrowband/wideband modulation fingerprint + periodic EMI + frequency stability.

    Filters `iq` to the signal's OWN measured bandwidth (`obw_hz`), never the user's selected mode!
    """
    if iq.size < 512 or sr_hz <= 0:
        return {
            "has_iq": False,
            "active_sec": 0.0,
            "env_cv": 0.0,
            "am_mod_index": 0.0,
            "syllabic_ratio": 0.0,
            "inst_freq_mad_hz": 0.0,
            "inst_freq_std_hz": 0.0,
            "inst_freq_span_hz": 0.0,
            "fsk_bimodal": 0.0,
            "kurtosis_excess": 0.0,
            "freq_jitter_hz": 0.0,
            "drift_linear_r2": 0.0,
            "drift_slope_hz_s": 0.0,
            "periodic_emi": False,
            "periodic_freq_hz": 0.0,
            "periodic_harmonics": 0,
            "periodic_corr": 0.0,
            "periodic_energy_ratio": 0.0,
            "fine_comb_order": 0,
            "fine_comb_spacing_hz": 0.0,
            "sb_checked": False,
            "sb_med_ex_db": 0.0,
            "sb_p90_ex_db": 0.0,
            "sb_max_ex_db": 0.0,
            "narrow_env_cv": 0.0,
        }

    # Focus active-frame extraction around the target peak so wideband noise never corrupts frequency track
    focus_half = max(6_000.0, min(sr_hz * 0.40, obw_hz * 1.25))
    active_iq, active_sec, auto_track = _extract_active_iq(
        iq, sr_hz, focus_offset_hz=peak_offset_hz, focus_half_hz=focus_half
    )

    # Cap working IQ slice to 1.5s for fast sub-25ms evaluation even at 240 kHz
    max_work = int(round(sr_hz * 1.5))
    if active_iq.size > max_work:
        active_iq = active_iq[:max_work]

    # Shift to signal center and filter to the signal's OWN natural bandwidth!
    # Keep at least ±6.5 kHz for narrowband signals when sample rate allows so twin-tone
    # 2FSK/4FSK (±2.4–5 kHz) never loses its opposite tone to a tight LPF.
    z, _ = freq_shift_iq(active_iq, peak_offset_hz, sr_hz, 0.0)
    nyq = sr_hz * 0.5
    if bw_scale == "wide":
        mod_lpf_hz = min(95_000.0, max(40_000.0, obw_hz * 0.58))
    elif bw_scale == "medium":
        mod_lpf_hz = min(14_000.0, max(7_500.0, obw_hz * 0.58))
    else:
        mod_lpf_hz = min(7_500.0, max(6_500.0 if sr_hz >= 20_000 else 3_600.0, obw_hz * 0.70))

    cutoff = min(mod_lpf_hz, nyq * 0.82)
    if cutoff < nyq * 0.78 and z.size >= 64:
        sos = butter(4, cutoff / nyq, btype="low", output="sos")
        z_nb = sosfilt(sos, z).astype(np.complex64, copy=False)
        trim = min(z_nb.size // 8, max(16, int(sr_hz * 0.015)))
        if z_nb.size > trim * 2 + 64:
            z_nb = z_nb[trim:]
    else:
        z_nb = z

    env = np.abs(z_nb).astype(np.float64)
    env_mean = float(np.mean(env)) + 1e-12
    env_cv = float(np.std(env) / env_mean)

    # Periodic mechanical impulse / USB SOF / hum detector on envelope
    per_emi = _check_periodic_impulse_emi(env, sr_hz)

    # Fine internal spectral comb + RF voice/data sideband excess check (400-3500 Hz vs 6-18 kHz floor)
    # Distinguishes real AM/NFM/FSK sidebands from pure wideband thermal noise beating against a dead carrier.
    fine_comb = {"fine_comb_order": 0, "fine_comb_spacing_hz": 0.0}
    sb_checked = False
    sb_med_ex_db = 0.0
    sb_p90_ex_db = 0.0
    sb_max_ex_db = 0.0
    if active_iq.size >= 2048:
        fc_fft = max(1024, min(8192, 1 << int(math.floor(math.log2(active_iq.size)))))
        fc_bin_hz = sr_hz / float(fc_fft)
        if fc_bin_hz <= 260.0:
            p_fc = compute_avg_psd_power(z, fc_fft, max_frames=16)
            db_fc = (10.0 * np.log10(p_fc + 1e-12)).astype(np.float32, copy=False)
            fl_fc, sig_fc = _robust_local_floor(db_fc, fc_fft // 2, min(fc_fft // 2 - 2, max(32, int(35_000.0 / fc_bin_hz))))
            fine_comb = _check_fine_spectral_comb(db_fc, sr_hz, fc_fft // 2, fl_fc, sig_fc)
            if sr_hz >= 16_000 and bw_scale != "wide":
                fc_abs = np.abs((np.arange(fc_fft, dtype=np.float64) - fc_fft / 2.0) * fc_bin_hz)
                if sr_hz >= 24_000:
                    ref_lo, ref_hi = 6_000.0, min(sr_hz * 0.42, 18_000.0)
                else:
                    # Low-rate Sentinel captures (airband/NFM ~16-24 kS/s): keep the reference
                    # band inside the decimator flat passband to avoid filter-rolloff bias.
                    ref_lo, ref_hi = 3_600.0, min(sr_hz * 0.30, 5_000.0)
                ref_m = (fc_abs >= ref_lo) & (fc_abs <= ref_hi)
                sb_lo = max(400.0, fc_bin_hz * 6.0)
                sb_m = (fc_abs >= sb_lo) & (fc_abs <= 3_500.0)
                if int(np.sum(ref_m)) >= 16 and int(np.sum(sb_m)) >= 8:
                    ref_db = db_fc[ref_m]
                    sb_db = db_fc[sb_m]
                    ref_med = float(np.median(ref_db))
                    ref_p90 = float(np.percentile(ref_db, 90))
                    sb_med_ex_db = float(np.median(sb_db)) - ref_med
                    sb_p90_ex_db = float(np.percentile(sb_db, 90)) - ref_p90
                    sb_max_ex_db = float(np.max(sb_db)) - ref_med
                    sb_checked = True

    # Tight ±350 Hz carrier envelope CV (strips wideband thermal noise while preserving CW Morse on/off keying)
    narrow_env_cv = env_cv
    if bw_scale != "wide" and z.size >= 256 and sr_hz >= 2_000:
        nb_dec = max(1, int(round(sr_hz / 4_000.0)))
        n_nb = z.size // nb_dec
        if n_nb >= 64:
            z_ds = z[: n_nb * nb_dec].reshape(n_nb, nb_dec).mean(axis=1)
            nb_sr = sr_hz / float(nb_dec)
            nb_cut = min(0.45, 350.0 / (nb_sr * 0.5))
            if nb_cut < 0.44:
                sos_nb = butter(3, nb_cut, btype="low", output="sos")
                z_carr = sosfilt(sos_nb, z_ds)
                nb_trim = min(z_carr.size // 6, max(12, int(round(nb_sr * 0.025))))
                if z_carr.size > nb_trim + 24:
                    z_carr = z_carr[nb_trim:]
                c_env = np.abs(z_carr).astype(np.float64)
                narrow_env_cv = float(np.std(c_env) / (float(np.mean(c_env)) + 1e-12))

    # Audio-band AM modulation index (280 - 2800 Hz AC energy / DC carrier)
    am_mod_index = 0.0
    if sr_hz >= 7_000 and env.size >= 256:
        hi_f = min(2_800.0, sr_hz * 0.42)
        lo_f = 280.0
        if hi_f > lo_f + 200.0:
            sos_bp = butter(3, [lo_f / (sr_hz * 0.5), hi_f / (sr_hz * 0.5)], btype="bandpass", output="sos")
            env_aud = sosfilt(sos_bp, env - env_mean)
            am_mod_index = float(np.sqrt(np.mean(env_aud * env_aud)) / env_mean)

    # 1.8 - 12 Hz speech syllabic cadence energy ratio
    syllabic_ratio = 0.0
    if active_sec >= 0.45 and env.size >= 256:
        dec = max(1, int(round(sr_hz / 100.0)))
        n_d = env.size // dec
        if n_d >= 32:
            env_ds = env[: n_d * dec].reshape(n_d, dec).mean(axis=1)
            env_ds = env_ds - np.mean(env_ds)
            ds_sr = sr_hz / float(dec)
            spec_e = np.abs(np.fft.rfft(env_ds * np.hanning(n_d))) ** 2
            ef = np.fft.rfftfreq(n_d, d=1.0 / ds_sr)
            tot_e = float(np.sum(spec_e[ef >= 0.6])) + 1e-18
            syl_e = float(np.sum(spec_e[(ef >= 1.8) & (ef <= 12.0)]))
            syllabic_ratio = float(syl_e / tot_e)

    # Instantaneous frequency activity
    dphi = np.angle(z_nb[1:] * np.conj(z_nb[:-1])).astype(np.float64)
    inst_hz_raw = dphi * (sr_hz / (2.0 * math.pi))
    if bw_scale != "wide" and sr_hz >= 10_000 and inst_hz_raw.size >= 64:
        sm_len = max(3, min(35, int(round(sr_hz / 2_800.0))))
        kernel = np.ones(sm_len, dtype=np.float64) / float(sm_len)
        inst_hz = np.convolve(inst_hz_raw, kernel, mode="same")
    else:
        inst_hz = inst_hz_raw
    amp_gate = env[1:] >= (float(np.percentile(env, 35)) * 0.85)
    gated_hz = inst_hz[amp_gate] if int(np.sum(amp_gate)) >= 32 else inst_hz
    med_if = float(np.median(gated_hz))
    inst_freq_mad_hz = float(1.4826 * np.median(np.abs(gated_hz - med_if)))
    inst_freq_std_hz = float(np.std(gated_hz))
    if gated_hz.size >= 32:
        _if_p5, _if_p95 = np.percentile(gated_hz, [5.0, 95.0])
        inst_freq_span_hz = float(max(0.0, _if_p95 - _if_p5))
    else:
        inst_freq_span_hz = 0.0

    # FSK bimodal / discrete-level score (use light ~7 kHz smoothing at high sample rates so
    # wideband single-sample phase noise averages out while sharp FSK mark/space peaks remain distinct)
    fsk_bimodal = 0.0
    if inst_freq_mad_hz >= 250.0 and gated_hz.size >= 256 and bw_scale != "wide":
        if sr_hz > 64_000 and inst_hz_raw.size >= 64:
            fsk_sm = max(3, min(19, int(round(sr_hz / 14_000.0))))
            fsk_src = np.convolve(inst_hz_raw, np.ones(fsk_sm, dtype=np.float64) / float(fsk_sm), mode="same")
        else:
            fsk_src = inst_hz_raw
        raw_gated = fsk_src[amp_gate] if int(np.sum(amp_gate)) >= 32 else fsk_src
        lo_q, hi_q = np.percentile(raw_gated, [2, 98])
        span_q = float(hi_q - lo_q)
        if span_q >= 600.0:
            pad_q = span_q * 0.12
            hist, _ = np.histogram(raw_gated, bins=24, range=(lo_q - pad_q, hi_q + pad_q))
            h_f = hist.astype(np.float64) / max(1.0, float(np.sum(hist)))
            l_pks = [
                h_f[i]
                for i in range(1, 23)
                if h_f[i] >= h_f[i - 1] and h_f[i] >= h_f[i + 1] and h_f[i] >= 0.07
            ]
            if len(l_pks) >= 2:
                top2 = sorted(l_pks, reverse=True)[:2]
                center_val = float(np.min(h_f[7:17]))
                if top2[1] > max(0.015, center_val * 2.0):
                    fsk_bimodal = min(1.0, (top2[0] + top2[1]) * 2.2)

    p2 = float(np.mean(env * env)) + 1e-18
    p4 = float(np.mean(env ** 4))
    kurtosis_excess = float((p4 / (p2 * p2)) - 2.0)

    # Center frequency stability & linear drift morphology
    track = list(peak_freq_history) if (peak_freq_history and len(peak_freq_history) >= 4) else auto_track
    freq_jitter_hz = 0.0
    drift_linear_r2 = 0.0
    drift_slope_hz_s = 0.0
    if len(track) >= 4:
        y = np.array(track, dtype=np.float64)
        x = np.arange(y.size, dtype=np.float64)
        if y.size >= 5:
            y_med = np.array([float(np.median(y[max(0, i - 1) : min(y.size, i + 2)])) for i in range(y.size)])
        else:
            y_med = y
        var_y = float(np.var(y_med))
        if var_y > 1.0:
            slope, intercept = np.polyfit(x, y_med, 1)
            pred = slope * x + intercept
            resid = y_med - pred
            ss_res = float(np.sum(resid * resid))
            ss_tot = float(np.sum((y_med - np.mean(y_med)) ** 2)) + 1e-12
            drift_linear_r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot))
            freq_jitter_hz = float(np.std(resid))
            dt_step = max(0.1, active_sec / max(1, y.size))
            drift_slope_hz_s = float(slope / dt_step)
        else:
            freq_jitter_hz = float(np.std(y))

    return {
        "has_iq": True,
        "active_sec": round(active_sec, 2),
        "env_cv": round(env_cv, 3),
        "am_mod_index": round(am_mod_index, 3),
        "syllabic_ratio": round(syllabic_ratio, 3),
        "inst_freq_mad_hz": round(inst_freq_mad_hz, 1),
        "inst_freq_std_hz": round(inst_freq_std_hz, 1),
        "inst_freq_span_hz": round(inst_freq_span_hz, 1),
        "fsk_bimodal": round(fsk_bimodal, 3),
        "kurtosis_excess": round(kurtosis_excess, 3),
        "freq_jitter_hz": round(freq_jitter_hz, 1),
        "drift_linear_r2": round(drift_linear_r2, 3),
        "drift_slope_hz_s": round(drift_slope_hz_s, 1),
        **per_emi,
        **fine_comb,
        "sb_checked": sb_checked,
        "sb_med_ex_db": round(sb_med_ex_db, 2),
        "sb_p90_ex_db": round(sb_p90_ex_db, 2),
        "sb_max_ex_db": round(sb_max_ex_db, 1),
        "narrow_env_cv": round(narrow_env_cv, 3),
    }


def _check_bandplan_prior(
    freq_hz: float,
    obw_hz: float,
    bw_scale: str,
    bp: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Bandplan channel raster alignment & occupied bandwidth sanity (soft prior)."""
    if bp is None:
        return {
            "band_label": None,
            "step_hz": 0,
            "grid_aligned": None,
            "grid_err_hz": 0.0,
            "bw_sane": True,
        }
    step_hz = int(bp.get("step_hz") or 0)
    grid_aligned: Optional[bool] = None
    grid_err_hz = 0.0
    if step_hz >= 5_000:
        nearest = round(freq_hz / float(step_hz)) * step_hz
        grid_err_hz = abs(freq_hz - nearest)
        tol = min(step_hz * 0.22, 2_500.0 if freq_hz >= 30_000_000 else 1_200.0)
        grid_aligned = grid_err_hz <= tol

    max_bw = float(bp.get("max_bw_hz") or 0)
    bw_sane = True
    if max_bw > 0 and obw_hz > 0:
        bw_sane = obw_hz <= max_bw * 1.8

    return {
        "band_label": bp.get("label"),
        "step_hz": step_hz,
        "grid_aligned": grid_aligned,
        "grid_err_hz": round(grid_err_hz, 0),
        "bw_sane": bw_sane,
    }


@dataclass(frozen=True)
class SignalFeatures:
    """Unified mode-independent RF physical feature vector shared across all signal profiles."""

    cs: dict[str, Any]
    comb: dict[str, Any]
    mod: dict[str, Any]
    bp: Optional[dict[str, Any]]
    snr_db: float
    obw_hz: float
    bw_6db_hz: float
    bw_scale: str
    carrier_dominance: float
    core_to_shoulder_db: float
    shoulder_spur_count: int
    has_iq: bool
    env_cv: float
    narrow_env_cv: float
    am_mod_index: float
    syllabic_ratio: float
    inst_freq_mad_hz: float
    inst_freq_std_hz: float
    inst_freq_span_hz: float
    fsk_bimodal: float
    periodic_emi: bool
    periodic_freq_hz: float
    periodic_harmonics: int
    periodic_corr: float
    sb_checked: bool
    sb_med_ex_db: float
    sb_p90_ex_db: float
    sb_max_ex_db: float
    has_real_sidebands: bool


@dataclass(frozen=True)
class ProfileMatch:
    """Classification verdict fragment produced by a SignalProfile matcher."""

    kind: str
    sub_label: str
    suggested_mode: Optional[str]
    score_delta: float
    reason: Optional[dict[str, str]] = None
    track_narrow_drift: bool = True


@dataclass(frozen=True)
class SignalProfile:
    """Declarative, pluggable RF signal classification profile.

    New demodulators/decoders (e.g. DMR, LoRa, FT8, BPSK, APT/LRPT) only need to register a
    `SignalProfile` via `register_signal_profile()` to inherit unified feature extraction,
    temporal accumulation, asymmetric lock hysteresis, and UI badges.
    """

    profile_id: str
    priority: int
    track_narrow_drift: bool
    matcher: Callable[[SignalFeatures], Optional[ProfileMatch]]


def _build_signal_features(
    cs: dict[str, Any],
    comb: dict[str, Any],
    mod: dict[str, Any],
    bp: Optional[dict[str, Any]],
) -> SignalFeatures:
    has_iq = bool(mod.get("has_iq", False))
    env_cv = float(mod.get("env_cv", 0.0)) if has_iq else 0.0
    sb_checked = bool(mod.get("sb_checked", False)) if has_iq else False
    sb_med_ex = float(mod.get("sb_med_ex_db", 0.0)) if has_iq else 0.0
    sb_p90_ex = float(mod.get("sb_p90_ex_db", 0.0)) if has_iq else 0.0
    sb_max_ex = float(mod.get("sb_max_ex_db", 0.0)) if has_iq else 0.0
    has_real_sb = (
        (not sb_checked)
        or (sb_p90_ex >= 2.0)
        or (sb_max_ex >= 24.0 and sb_med_ex >= 1.5)
        or (sb_max_ex >= 28.0)
    )
    return SignalFeatures(
        cs=cs,
        comb=comb,
        mod=mod,
        bp=bp,
        snr_db=float(cs["snr_db"]),
        obw_hz=float(cs["obw_hz"]),
        bw_6db_hz=float(cs["bw_6db_hz"]),
        bw_scale=str(cs["bw_scale"]),
        carrier_dominance=float(cs["carrier_dominance"]),
        core_to_shoulder_db=float(cs["core_to_shoulder_db"]),
        shoulder_spur_count=int(cs["shoulder_spur_count"]),
        has_iq=has_iq,
        env_cv=env_cv,
        narrow_env_cv=float(mod.get("narrow_env_cv", env_cv)) if has_iq else 0.0,
        am_mod_index=float(mod.get("am_mod_index", 0.0)) if has_iq else 0.0,
        syllabic_ratio=float(mod.get("syllabic_ratio", 0.0)) if has_iq else 0.0,
        inst_freq_mad_hz=float(mod.get("inst_freq_mad_hz", 0.0)) if has_iq else 0.0,
        inst_freq_std_hz=float(mod.get("inst_freq_std_hz", 0.0)) if has_iq else 0.0,
        inst_freq_span_hz=float(mod.get("inst_freq_span_hz", 0.0)) if has_iq else 0.0,
        fsk_bimodal=float(mod.get("fsk_bimodal", 0.0)) if has_iq else 0.0,
        periodic_emi=bool(mod.get("periodic_emi", False)) if has_iq else False,
        periodic_freq_hz=float(mod.get("periodic_freq_hz", 0.0)) if has_iq else 0.0,
        periodic_harmonics=int(mod.get("periodic_harmonics", 0)) if has_iq else 0,
        periodic_corr=float(mod.get("periodic_corr", 0.0)) if has_iq else 0.0,
        sb_checked=sb_checked,
        sb_med_ex_db=sb_med_ex,
        sb_p90_ex_db=sb_p90_ex,
        sb_max_ex_db=sb_max_ex,
        has_real_sidebands=has_real_sb,
    )


def _match_periodic_emi(f: SignalFeatures) -> Optional[ProfileMatch]:
    if not (f.has_iq and f.periodic_emi):
        return None
    return ProfileMatch(
        kind="periodic_emi",
        sub_label="时钟/脉冲干扰",
        suggested_mode=None,
        score_delta=-2.9,
        reason={
            "sign": "-",
            "text": f"检测到 {f.periodic_freq_hz:.0f} Hz 周期性机械脉冲谐波（{f.periodic_harmonics} 阶，周期相关度 {f.periodic_corr:.2f}，典型 USB/时钟总线辐射）",
        },
        track_narrow_drift=True,
    )


def _match_dead_carrier_or_narrow_cw(f: SignalFeatures) -> Optional[ProfileMatch]:
    if not f.has_iq or f.snr_db < 10.0:
        return None
    if f.obw_hz < 4_000.0 and f.env_cv < 0.08 and f.am_mod_index < 0.04 and f.inst_freq_mad_hz < 75.0:
        return ProfileMatch(
            kind="dead_carrier",
            sub_label="空载波/晶振",
            suggested_mode=None,
            score_delta=0.0,
            reason={
                "sign": "i",
                "text": f"几乎无幅度/频率调制起伏（包络 CV {f.env_cv:.3f}，瞬频波动 ±{f.inst_freq_mad_hz:.0f} Hz），疑似空载波或晶振杂散",
            },
            track_narrow_drift=True,
        )
    if f.sb_checked and f.obw_hz <= 1_800.0 and f.carrier_dominance >= 0.85 and not f.has_real_sidebands:
        if f.narrow_env_cv >= 0.35 and f.inst_freq_mad_hz < 200.0:
            return ProfileMatch(
                kind="cw",
                sub_label="CW 电报",
                suggested_mode="CW",
                score_delta=1.25,
                reason={"sign": "+", "text": f"识别为窄带 CW 通断电报（带宽 {f.obw_hz:.0f} Hz，窄带包络 CV {f.narrow_env_cv:.2f}）"},
                track_narrow_drift=True,
            )
        return ProfileMatch(
            kind="dead_carrier",
            sub_label="空载波/晶振",
            suggested_mode=None,
            score_delta=0.0,
            reason={
                "sign": "i",
                "text": f"单频窄带载波且 ±3.5 kHz 内无有效调制边带（边带抬升 {f.sb_p90_ex_db:+.1f} dB，窄带包络 CV {f.narrow_env_cv:.3f}），疑似空载波或晶振杂散",
            },
            track_narrow_drift=True,
        )
    return None


def _match_wfm_broadcast(f: SignalFeatures) -> Optional[ProfileMatch]:
    if not f.has_iq:
        if f.bw_scale == "wide" and f.obw_hz >= 55_000.0:
            return ProfileMatch("wfm", "WFM 广播", "WFM", 0.5, None, track_narrow_drift=False)
        return None
    if f.obw_hz >= 50_000.0 and f.env_cv < 0.32 and f.inst_freq_mad_hz >= 3_000.0:
        return ProfileMatch(
            kind="wfm",
            sub_label="WFM 广播",
            suggested_mode="WFM",
            score_delta=1.45,
            reason={
                "sign": "+",
                "text": f"识别为宽带调频广播（实测带宽 {f.obw_hz / 1000.0:.0f} kHz，恒包络 CV {f.env_cv:.2f}，频偏 ±{f.inst_freq_mad_hz / 1000.0:.1f} kHz）",
            },
            track_narrow_drift=False,
        )
    return None


def _match_fsk_digital(f: SignalFeatures) -> Optional[ProfileMatch]:
    if (
        f.has_iq
        and f.bw_scale != "wide"
        and f.env_cv < 0.30
        and f.am_mod_index < 0.08
        and f.fsk_bimodal >= 0.50
        and f.inst_freq_mad_hz >= 320.0
    ):
        return ProfileMatch(
            kind="fsk",
            sub_label="FSK 数字",
            suggested_mode="NFM",
            score_delta=1.35,
            reason={
                "sign": "+",
                "text": f"识别为 FSK 数字调制（恒包络 CV {f.env_cv:.2f}，瞬频离散度 {f.fsk_bimodal:.2f}，频偏 ±{f.inst_freq_mad_hz:.0f} Hz）",
            },
            track_narrow_drift=False,
        )
    return None


def _match_nfm_voice(f: SignalFeatures) -> Optional[ProfileMatch]:
    # Real NFM voice carries residual envelope noise from AGC/noise/multipath, so do not
    # require near-zero AM modulation; require genuine FM modulation and a low
    # AM-to-envelope ratio (AM speech concentrates envelope variation in speech band).
    am_ratio = f.am_mod_index / max(1e-6, f.env_cv)
    if (
        f.has_iq
        and f.obw_hz <= 32_000.0
        and f.inst_freq_mad_hz >= 100.0
        and f.inst_freq_std_hz >= 130.0
        and am_ratio <= 0.80
        and f.env_cv <= 0.55
        and f.am_mod_index <= 0.35
    ):
        return ProfileMatch(
            kind="nfm_voice",
            sub_label="NFM 语音",
            suggested_mode="NFM",
            score_delta=1.40,
            reason={
                "sign": "+",
                "text": f"识别为窄带调频信号（包络 CV {f.env_cv:.2f}，AM/包络比 {am_ratio:.2f}，瞬频偏移 ±{f.inst_freq_mad_hz:.0f} Hz）",
            },
            track_narrow_drift=True,
        )
    return None


def _match_cw_morse(f: SignalFeatures) -> Optional[ProfileMatch]:
    if f.has_iq and f.obw_hz <= 2_000.0 and f.env_cv >= 0.18 and f.am_mod_index < 0.075 and f.inst_freq_mad_hz < 160.0:
        return ProfileMatch(
            kind="cw",
            sub_label="CW 电报",
            suggested_mode="CW",
            score_delta=1.25,
            reason={"sign": "+", "text": f"识别为窄带 CW 通断电报（带宽 {f.obw_hz:.0f} Hz，包络 CV {f.env_cv:.2f}）"},
            track_narrow_drift=True,
        )
    return None


def _match_am_voice(f: SignalFeatures) -> Optional[ProfileMatch]:
    if not f.has_iq:
        return None
    # AM voice must have negligible FM deviation; otherwise an NFM signal with
    # residual envelope ripple would satisfy the AM envelope thresholds too.
    if f.inst_freq_std_hz >= 130.0 or f.inst_freq_mad_hz >= 100.0:
        return None
    has_am_carrier = (f.bw_6db_hz <= 3_500.0 and f.carrier_dominance >= 0.28) or (
        f.obw_hz <= 12_000.0 and f.inst_freq_mad_hz < 950.0
    )
    if (
        f.obw_hz <= 16_000.0
        and has_am_carrier
        and (f.has_real_sidebands or f.obw_hz >= 1_800.0)
        and 0.10 <= f.env_cv <= 0.72
        and (f.am_mod_index >= 0.055 or f.syllabic_ratio >= 0.14)
    ):
        return ProfileMatch(
            kind="am_voice",
            sub_label="AM 语音",
            suggested_mode="AM",
            score_delta=1.45,
            reason={
                "sign": "+",
                "text": f"识别为 AM 调幅语音（载波集中，包络 CV {f.env_cv:.2f}，语音频带调制深度 {int(round(f.am_mod_index * 100))}%）",
            },
            track_narrow_drift=True,
        )
    return None


def _match_ssb_voice(f: SignalFeatures) -> Optional[ProfileMatch]:
    if (
        f.has_iq
        and 1_200.0 <= f.obw_hz <= 5_500.0
        and f.carrier_dominance < 0.45
        and 0.24 <= f.env_cv <= 0.78
        and (f.am_mod_index >= 0.07 or f.syllabic_ratio >= 0.15)
    ):
        bp_m = str((f.bp or {}).get("mode") or "").upper()
        sugg_ssb = "LSB" if "LSB" in bp_m else "USB"
        return ProfileMatch(
            kind="ssb",
            sub_label="SSB 语音",
            suggested_mode=sugg_ssb,
            score_delta=1.25,
            reason={"sign": "+", "text": f"识别为单边带 SSB 语音（带宽 {f.obw_hz / 1000.0:.1f} kHz，包络 CV {f.env_cv:.2f}）"},
            track_narrow_drift=True,
        )
    return None


def _match_ask_digital(f: SignalFeatures) -> Optional[ProfileMatch]:
    if (
        f.has_iq
        and f.obw_hz <= 35_000.0
        and f.env_cv >= 0.55
        and f.am_mod_index >= 0.12
        and f.shoulder_spur_count <= 1
        and f.core_to_shoulder_db >= 12.0
    ):
        return ProfileMatch(
            kind="ask",
            sub_label="ASK 数字",
            suggested_mode="AM",
            score_delta=1.05,
            reason={"sign": "+", "text": f"识别为非周期通断脉冲/数字突发（包络 CV {f.env_cv:.2f}，肩部洁净）"},
            track_narrow_drift=True,
        )
    return None


def _match_weak_carrier(f: SignalFeatures) -> Optional[ProfileMatch]:
    if f.has_iq and f.snr_db >= 13.0 and f.env_cv < 0.11 and f.inst_freq_mad_hz < 110.0 and f.obw_hz < 5_000.0:
        return ProfileMatch(
            kind="weak_carrier",
            sub_label="",
            suggested_mode=None,
            score_delta=0.0,
            reason={"sign": "i", "text": f"调制活跃度偏低（包络 CV {f.env_cv:.2f}，瞬频 ±{f.inst_freq_mad_hz:.0f} Hz）"},
            track_narrow_drift=True,
        )
    return None


SIGNAL_PROFILES: list[SignalProfile] = [
    SignalProfile("periodic_emi", priority=10, track_narrow_drift=True, matcher=_match_periodic_emi),
    SignalProfile("dead_carrier", priority=20, track_narrow_drift=True, matcher=_match_dead_carrier_or_narrow_cw),
    SignalProfile("wfm_broadcast", priority=30, track_narrow_drift=False, matcher=_match_wfm_broadcast),
    SignalProfile("fsk_digital", priority=40, track_narrow_drift=False, matcher=_match_fsk_digital),
    SignalProfile("nfm_voice", priority=50, track_narrow_drift=True, matcher=_match_nfm_voice),
    SignalProfile("cw_morse", priority=60, track_narrow_drift=True, matcher=_match_cw_morse),
    SignalProfile("am_voice", priority=70, track_narrow_drift=True, matcher=_match_am_voice),
    SignalProfile("ssb_voice", priority=80, track_narrow_drift=True, matcher=_match_ssb_voice),
    SignalProfile("ask_digital", priority=90, track_narrow_drift=True, matcher=_match_ask_digital),
    SignalProfile("weak_carrier", priority=100, track_narrow_drift=True, matcher=_match_weak_carrier),
]


def register_signal_profile(profile: SignalProfile) -> None:
    """Register (or replace by profile_id) a declarative signal profile in priority order."""
    SIGNAL_PROFILES[:] = [p for p in SIGNAL_PROFILES if p.profile_id != profile.profile_id]
    SIGNAL_PROFILES.append(profile)
    SIGNAL_PROFILES.sort(key=lambda p: p.priority)


def unregister_signal_profile(profile_id: str) -> None:
    """Remove a registered signal profile by profile_id."""
    SIGNAL_PROFILES[:] = [p for p in SIGNAL_PROFILES if p.profile_id != profile_id]


def _classify_intrinsic_signal_type(
    cs: dict[str, Any],
    comb: dict[str, Any],
    mod: dict[str, Any],
    bp: Optional[dict[str, Any]],
) -> ProfileMatch:
    """Evaluate all registered SignalProfiles in priority order on unified SignalFeatures."""
    feat = _build_signal_features(cs, comb, mod, bp)
    for prof in SIGNAL_PROFILES:
        matched = prof.matcher(feat)
        if matched is not None:
            return matched
    if not feat.has_iq:
        return ProfileMatch("unknown", "", None, 0.0, None, track_narrow_drift=(feat.bw_scale != "wide"))
    return ProfileMatch(
        kind="unknown",
        sub_label="",
        suggested_mode=None,
        score_delta=0.0,
        reason={
            "sign": "i",
            "text": f"调制形态不典型（实测带宽 {feat.obw_hz / 1000.0:.1f} kHz，包络 CV {feat.env_cv:.2f}，瞬频 ±{feat.inst_freq_mad_hz:.0f} Hz）",
        },
        track_narrow_drift=(feat.bw_scale != "wide"),
    )


def _synthesize_verdict(
    cs: dict[str, Any],
    comb: dict[str, Any],
    mod: dict[str, Any],
    bp_chk: dict[str, Any],
    bp: Optional[dict[str, Any]],
    *,
    user_mode: str,
    is_live: bool,
    sample_duration_sec: float,
) -> dict[str, Any]:
    """Synthesize mode-independent classification + physical reliability confidence."""
    reasons: list[dict[str, str]] = []
    snr = float(cs["snr_db"])
    z_score = float(cs["z_score"])
    flat = float(cs["spectral_flatness"])
    c2s = float(cs["core_to_shoulder_db"])
    spurs = int(cs["shoulder_spur_count"])
    core_ratio = float(cs["core_energy_ratio"])
    sym = float(cs["sideband_symmetry"])
    asym_db = float(cs["shoulder_asym_db"])
    obw = float(cs["obw_hz"])
    bw_scale = str(cs["bw_scale"])
    skirt_ratio = float(cs["skirt_ratio"])

    comb_order = int(comb.get("comb_order", 0))
    comb_spacing = float(comb.get("comb_spacing_hz", 0.0))

    has_iq = bool(mod.get("has_iq", False))
    fsk_bi = float(mod.get("fsk_bimodal", 0.0))
    jitter_hz = float(mod.get("freq_jitter_hz", 0.0))
    lin_r2 = float(mod.get("drift_linear_r2", 0.0))
    slope_hz_s = float(mod.get("drift_slope_hz_s", 0.0))
    fine_comb_order = int(mod.get("fine_comb_order", 0))
    fine_comb_df = float(mod.get("fine_comb_spacing_hz", 0.0))

    max_conf = 90 if is_live else (96 if sample_duration_sec >= 1.8 else 91)

    # ------------------------------------------------------------------
    # Gate 0: Pure Noise Floor
    # ------------------------------------------------------------------
    if (
        snr < 5.2
        or (snr < 7.2 and z_score < 3.6 and flat > 0.58)
        or (snr < 10.5 and c2s < 3.8 and flat > 0.58 and core_ratio < 0.42)
    ):
        reasons.append({"sign": "i", "text": f"当前 VFO 内未发现显著高于底噪的信号（SNR +{snr:.1f} dB，底噪 {cs['floor_db']:.1f} dB）"})
        if flat >= 0.55:
            reasons.append({"sign": "i", "text": f"谱平坦度较高（{flat:.2f}），呈典型随机热噪声形态"})
        conf = min(max_conf, int(round(72 + max(0.0, 6.0 - min(snr, 6.0)) * 3.5)))
        return _pack_result("noise_floor", "", None, conf, reasons, cs, comb, mod, bp_chk, user_mode)

    valid_score = 0.0
    interf_score = 0.0
    carrier_score = 0.0

    # ------------------------------------------------------------------
    # Feature 1: SNR & Spectral Flatness
    # ------------------------------------------------------------------
    if snr >= 14.0:
        valid_score += 0.85
        reasons.append({"sign": "+", "text": f"信噪比充足（+{snr:.1f} dB，实测占用 {obw / 1000.0:.1f} kHz）"})
    elif snr >= 8.5:
        valid_score += 0.45
        reasons.append({"sign": "+", "text": f"信噪比良好（+{snr:.1f} dB，实测占用 {obw / 1000.0:.1f} kHz）"})
    else:
        reasons.append({"sign": "i", "text": f"信号偏弱（SNR +{snr:.1f} dB，处于临界识别区）"})

    if flat > 0.72 and snr < 12.0:
        interf_score += 0.7
        reasons.append({"sign": "-", "text": f"谱平坦度偏高（{flat:.2f}），缺乏清晰调制包络结构"})

    # ------------------------------------------------------------------
    # Feature 2: Adaptive Core-to-Shoulder Cleanliness (Signal's OWN scale!)
    # ------------------------------------------------------------------
    clean_c2s_thr = 13.5 if bw_scale != "wide" else 11.0
    bad_c2s_thr = 8.0 if bw_scale != "wide" else 6.5

    if c2s >= clean_c2s_thr and spurs == 0 and core_ratio >= 0.62:
        valid_score += 1.85
        reasons.append({"sign": "+", "text": f"主核突出、肩部洁净（主峰比旁瓣高 +{c2s:.1f} dB，旁瓣毛刺 0 个）"})
    elif c2s >= 10.5 and spurs <= 1 and core_ratio >= 0.50:
        valid_score += 0.95
        reasons.append({"sign": "+", "text": f"主核较集中（主核/肩部差 +{c2s:.1f} dB，旁瓣毛刺 {spurs} 个）"})
    elif spurs >= 3 or (c2s < bad_c2s_thr and spurs >= 2) or core_ratio < 0.36:
        interf_score += 2.15 if (spurs >= 3 and c2s < 10.5) else 1.60
        reasons.append({
            "sign": "-",
            "text": f"主峰旁瓣杂乱（检测到 {spurs} 个突出毛刺，主核/肩部差仅 +{c2s:.1f} dB，主核能量占比 {int(round(core_ratio * 100))}%）",
        })
    elif spurs == 2 or c2s < bad_c2s_thr:
        interf_score += 1.05
        reasons.append({"sign": "-", "text": f"肩部偏宽或存在次峰毛刺（主核/肩部差 +{c2s:.1f} dB，毛刺 {spurs} 个）"})
    else:
        reasons.append({"sign": "i", "text": f"主核/肩部差 +{c2s:.1f} dB（旁瓣毛刺 {spurs} 个）"})

    if bw_scale != "wide" and asym_db >= 9.0 and sym < 0.35 and spurs >= 1:
        interf_score += 0.55
        reasons.append({"sign": "-", "text": f"左右边带明显不对称（肩部差 {asym_db:.1f} dB，对称度 {sym:.2f}）"})

    if bw_scale != "wide" and skirt_ratio >= 8.5 and spurs >= 2:
        interf_score += 0.65
        reasons.append({"sign": "-", "text": f"频谱裙边异常发散（-20 dB 宽度达 {cs['bw_20db_hz'] / 1000.0:.1f} kHz）"})

    # ------------------------------------------------------------------
    # Feature 3 & 4: Declarative Signal Profile Match + Periodic & Fine Comb EMI
    # ------------------------------------------------------------------
    prof_match = _classify_intrinsic_signal_type(cs, comb, mod, bp)
    kind = prof_match.kind
    sub_label = prof_match.sub_label
    suggested_mode = prof_match.suggested_mode
    mod_delta = prof_match.score_delta
    if prof_match.reason is not None:
        reasons.append(prof_match.reason)

    interf_sub = ""
    if kind == "periodic_emi":
        interf_score += abs(mod_delta)
        interf_sub = "时钟脉冲"
    elif kind == "dead_carrier":
        carrier_score += 2.5
    elif kind == "weak_carrier":
        carrier_score += 1.2
    elif mod_delta > 0:
        valid_score += mod_delta

    # Fine internal spectral comb (narrowband only: e.g. 1 kHz USB SOF teeth inside messy/pulsed core;
    # wideband FM broadcasts have legitimate internal stereo/pilot/audio lobes and are excluded)
    fine_comb_bad = (
        bw_scale != "wide"
        and fine_comb_order >= 5
        and (spurs >= 2 or float(mod.get("env_cv", 0.0)) >= 0.75 or bool(mod.get("periodic_emi")))
    )
    if fine_comb_bad:
        interf_score += 2.1
        if not interf_sub:
            interf_sub = "脉冲梳状"
        reasons.append({
            "sign": "-",
            "text": f"信号内部检测到 ±{fine_comb_df:.0f} Hz 密集等距梳状谱线（{fine_comb_order} 阶，典型时钟/开关脉冲）",
        })

    # Wideband comb / harmonic check (15 - 260 kHz SMPS / DC-DC)
    if comb_order >= 3:
        interf_score += 2.6
        if not interf_sub:
            interf_sub = "梳状干扰"
        reasons.append({
            "sign": "-",
            "text": f"全视宽检测到 ±{comb_spacing / 1000.0:.1f} kHz 等间距梳状谐波（{comb_order} 阶，典型开关电源/时钟干扰）",
        })
    elif comb_order == 2 and spurs >= 1:
        interf_score += 0.9
        reasons.append({
            "sign": "-",
            "text": f"全视宽疑似 ±{comb_spacing / 1000.0:.1f} kHz 重复谐波（2 阶）",
        })
    elif comb.get("checked"):
        valid_score += 0.25

    # ------------------------------------------------------------------
    # Feature 5: Frequency Stability & Drift Morphology (profile-aware)
    # ------------------------------------------------------------------
    if has_iq and mod.get("active_sec", 0.0) >= 0.45 and prof_match.track_narrow_drift and bw_scale != "wide":
        if jitter_hz > 780.0 and lin_r2 < 0.65 and fsk_bi < 0.45:
            interf_score += 1.65
            if not interf_sub:
                interf_sub = "漂移杂散"
            reasons.append({
                "sign": "-",
                "text": f"中心频率存在不规则摇摆漂移（残差抖动 ±{jitter_hz:.0f} Hz，非单调多普勒）",
            })
        elif abs(slope_hz_s) >= 25.0 and lin_r2 >= 0.80 and jitter_hz < 350.0:
            valid_score += 0.45
            reasons.append({
                "sign": "+",
                "text": f"检测到平滑线性频漂（{slope_hz_s:+.0f} Hz/s，R²={lin_r2:.2f}，符合卫星多普勒特征）",
            })
        elif jitter_hz <= 380.0:
            valid_score += 0.35
            reasons.append({"sign": "+", "text": f"中心频率稳定（抖动 ±{jitter_hz:.0f} Hz）"})

    # ------------------------------------------------------------------
    # Feature 6: Bandplan & Channel Grid Prior (Soft Prior)
    # ------------------------------------------------------------------
    b_lbl = bp_chk.get("band_label")
    if b_lbl:
        step_hz = int(bp_chk.get("step_hz") or 0)
        if not bp_chk.get("bw_sane", True):
            interf_score += 0.85
            reasons.append({
                "sign": "-",
                "text": f"实测占用带宽 {obw / 1000.0:.1f} kHz 超出「{b_lbl}」常规信道宽度",
            })
        elif bp_chk.get("grid_aligned") is True and step_hz >= 5_000 and interf_score < 1.5:
            valid_score += 0.25
            step_txt = f"{step_hz / 1000.0:g}kHz"
            reasons.append({"sign": "+", "text": f"符合「{b_lbl}」{step_txt} 标准信道栅格"})

    # ------------------------------------------------------------------
    # Final Decision & Mode-Mismatch Suggestion
    # ------------------------------------------------------------------
    um = str(user_mode or "").upper()
    if not interf_sub and spurs >= 3:
        interf_sub = "宽肩杂散"

    # Priority 1: Clear interference (periodic impulse EMI / comb harmonics / messy shoulders / wander)
    if (kind == "periodic_emi" or fine_comb_bad) or (interf_score >= 2.0 and interf_score >= valid_score * 0.65):
        margin = max(0.4, interf_score - valid_score * 0.25)
        conf = int(round(62 + 34 * (1.0 - math.exp(-margin * 0.55))))
        conf = max(60, min(max_conf, conf))
        # Put negative (interference) reasons first so tooltip is immediately clear
        reasons.sort(key=lambda r: 0 if r["sign"] == "-" else (1 if r["sign"] == "i" else 2))
        return _pack_result("interference", interf_sub, None, conf, reasons, cs, comb, mod, bp_chk, um)

    # Priority 2: Unmodulated dead carrier / crystal spur
    if carrier_score >= 2.0 and interf_score < 1.8:
        conf = int(round(62 + 32 * (1.0 - math.exp(-carrier_score * 0.55))))
        conf = max(60, min(max_conf, conf))
        return _pack_result("carrier", sub_label or "空载波", None, conf, reasons, cs, comb, mod, bp_chk, um)

    # Priority 3: Clean legitimate modulated signal
    if valid_score >= 2.1 and interf_score < 1.3 and snr >= 8.0:
        margin = valid_score - interf_score * 0.8
        conf = int(round(56 + 40 * (1.0 - math.exp(-max(0.3, margin) * 0.42))))
        conf = max(58, min(max_conf, conf))
        if suggested_mode and um in _VALID_MODES and suggested_mode != um:
            reasons.append({
                "sign": "i",
                "text": f"建议切换解调模式至 {suggested_mode}（当前为 {um}，不影响物理有效判定）",
            })
        return _pack_result("valid", sub_label, suggested_mode, conf, reasons, cs, comb, mod, bp_chk, um)

    # Priority 4: Moderate interference outweighing weak positive evidence
    if interf_score >= 1.35 and interf_score > valid_score:
        conf = int(round(54 + 26 * (1.0 - math.exp(-(interf_score - valid_score * 0.3) * 0.6))))
        conf = max(52, min(max_conf - 6, conf))
        reasons.sort(key=lambda r: 0 if r["sign"] == "-" else (1 if r["sign"] == "i" else 2))
        return _pack_result("interference", interf_sub, None, conf, reasons, cs, comb, mod, bp_chk, um)

    # Priority 5: Honest uncertain / weak
    uncertain_sub = "待确认" if snr >= 9.0 else ""
    if snr >= 9.0 and interf_score >= 0.8 and valid_score >= 1.0:
        reasons.append({"sign": "i", "text": "正负物理证据存在冲突（可能为弱信号叠加本地干扰），建议人工复核"})
    conf = int(round(45 + min(30.0, snr * 1.4)))
    conf = max(42, min(78, conf))
    return _pack_result("uncertain", uncertain_sub, suggested_mode, conf, reasons, cs, comb, mod, bp_chk, um)


def _pack_result(
    verdict: str,
    sub_label: str,
    suggested_mode: Optional[str],
    confidence: int,
    reasons: list[dict[str, str]],
    cs: dict[str, Any],
    comb: dict[str, Any],
    mod: dict[str, Any],
    bp_chk: dict[str, Any],
    user_mode: str,
) -> dict[str, Any]:
    meta = VERDICT_META.get(verdict, VERDICT_META["uncertain"])
    label = meta["label"]
    if verdict == "uncertain" and sub_label == "待确认":
        label = "待确认"
        sub_label = ""
    return {
        "verdict": verdict,
        "label": label,
        "sub_label": sub_label,
        "suggested_mode": suggested_mode,
        "tone": meta["tone"],
        "confidence": int(max(0, min(96, confidence))),
        "mode": suggested_mode or user_mode or "AUTO",
        "reasons": reasons[:6],
        "metrics": {
            "snr_db": cs["snr_db"],
            "floor_db": cs["floor_db"],
            "spectral_flatness": cs["spectral_flatness"],
            "obw_hz": cs["obw_hz"],
            "bw_scale": cs["bw_scale"],
            "bw_sane": bool(bp_chk.get("bw_sane", True)),
            "core_to_shoulder_db": cs["core_to_shoulder_db"],
            "shoulder_spur_count": cs["shoulder_spur_count"],
            "core_energy_ratio": cs["core_energy_ratio"],
            "sideband_symmetry": cs["sideband_symmetry"],
            "comb_order": comb.get("comb_order", 0),
            "comb_spacing_hz": comb.get("comb_spacing_hz", 0.0),
            "fine_comb_order": mod.get("fine_comb_order", 0),
            "periodic_emi": bool(mod.get("periodic_emi", False)),
            "periodic_freq_hz": mod.get("periodic_freq_hz", 0.0),
            "env_cv": mod.get("env_cv", 0.0),
            "am_mod_index": mod.get("am_mod_index", 0.0),
            "inst_freq_mad_hz": mod.get("inst_freq_mad_hz", 0.0),
            "inst_freq_std_hz": mod.get("inst_freq_std_hz", 0.0),
            "inst_freq_span_hz": mod.get("inst_freq_span_hz", 0.0),
            "freq_jitter_hz": mod.get("freq_jitter_hz", 0.0),
            "band_label": bp_chk.get("band_label"),
        },
    }


def inspect_wideband_candidate(
    spec_db: np.ndarray,
    center_hz: float,
    sample_rate_hz: float,
    target_freq_hz: float,
    *,
    mode: str = "AUTO",
    custom_bandplan: Any = None,
) -> dict[str, Any]:
    """Fast Stage-1 wideband pre-screen (spectrum only, mode-independent)."""
    bp = lookup_bandplan(target_freq_hz, custom_bandplan)
    target_off = float(target_freq_hz) - float(center_hz)
    cs = _analyze_core_shoulder_agnostic(spec_db, float(sample_rate_hz), target_off)
    comb = _check_wideband_comb(
        spec_db,
        float(center_hz),
        float(sample_rate_hz),
        float(target_freq_hz),
        is_wideband_fm_broadcast=(cs["bw_scale"] == "wide"),
    )
    bp_chk = _check_bandplan_prior(float(target_freq_hz), float(cs["obw_hz"]), cs["bw_scale"], bp)
    res = _synthesize_verdict(
        cs,
        comb,
        {"has_iq": False},
        bp_chk,
        bp,
        user_mode=mode,
        is_live=True,
        sample_duration_sec=0.15,
    )
    obvious_comb = (
        res["verdict"] == "interference"
        and res["confidence"] >= 85
        and (comb["comb_order"] >= 3 and (cs["shoulder_spur_count"] >= 2 or cs["core_to_shoulder_db"] < 9.0))
    )
    bp_max_bw = float((bp or {}).get("max_bw_hz") or 0.0)
    obvious_bw = bool(
        bp_max_bw > 0.0
        and not bp_chk.get("bw_sane", True)
        and float(cs.get("obw_hz", 0.0)) >= bp_max_bw * 2.2
    )
    res["is_obvious_interference"] = bool(obvious_comb or obvious_bw)
    return res


def inspect_signal_physics(
    iq: Optional[np.ndarray],
    sample_rate_hz: float,
    freq_hz: float,
    *,
    mode: str = "AUTO",
    vfo_offset_hz: float = 0.0,
    wideband_spec_db: Optional[np.ndarray] = None,
    wideband_center_hz: Optional[float] = None,
    wideband_sr_hz: Optional[float] = None,
    peak_freq_history: Optional[list[float]] = None,
    sample_duration_sec: Optional[float] = None,
    is_live: bool = False,
    custom_bandplan: Any = None,
) -> dict[str, Any]:
    """Unified mode-independent physical signal classification & health inspection."""
    bp = lookup_bandplan(freq_hz, custom_bandplan)

    # 1. Mode-independent core/shoulder & intrinsic OBW measurement
    # Prefer the baseband IQ when its sample rate covers this band's typical channel width;
    # the raw wideband PSD is much coarser for narrowband airband/NFM captures.
    use_wb_for_cs = False
    if wideband_spec_db is not None and wideband_sr_hz and wideband_spec_db.size >= 256:
        wb_bin = float(wideband_sr_hz) / float(wideband_spec_db.size)
        bp_max_bw = float((bp or {}).get("max_bw_hz") or 0.0)
        req_sr = max(10_000.0, bp_max_bw * 1.1) if bp_max_bw > 0.0 else 12_000.0
        iq_covers_band = iq is not None and iq.size >= 512 and float(sample_rate_hz) >= req_sr
        if (not iq_covers_band) and (wb_bin <= 750.0 or iq is None or iq.size < 512):
            use_wb_for_cs = True

    if use_wb_for_cs and wideband_spec_db is not None and wideband_sr_hz:
        wb_c = float(wideband_center_hz) if wideband_center_hz is not None else (float(freq_hz) - float(vfo_offset_hz))
        cs = _analyze_core_shoulder_agnostic(wideband_spec_db, float(wideband_sr_hz), float(freq_hz) - wb_c)
    elif iq is not None and iq.size >= 512:
        act_iq, _, _ = _extract_active_iq(iq, float(sample_rate_hz))
        src_iq = act_iq if act_iq.size >= 512 else iq
        fft_n = max(256, min(4096, 1 << int(math.floor(math.log2(src_iq.size)))))
        pwr = compute_avg_psd_power(src_iq, fft_n, max_frames=32)
        db = (10.0 * np.log10(pwr + 1e-12)).astype(np.float32, copy=False)
        cs = _analyze_core_shoulder_agnostic(db, float(sample_rate_hz), float(vfo_offset_hz))
    else:
        empty_cs = {
            "peak_bin": 0, "peak_db": -100.0, "peak_offset_hz": 0.0, "floor_db": -100.0,
            "sigma_db": 1.5, "snr_db": 0.0, "z_score": 0.0, "spectral_flatness": 1.0,
            "bw_scale": "narrow", "bw_6db_hz": 0.0, "obw_hz": 0.0, "bw_20db_hz": 0.0,
            "skirt_ratio": 1.0, "carrier_dominance": 0.0,
            "core_to_shoulder_db": 0.0, "core_to_shoulder_max_db": 0.0,
            "shoulder_spur_count": 0, "core_energy_ratio": 0.0, "sideband_symmetry": 1.0,
            "shoulder_asym_db": 0.0, "bin_hz": 0.0,
        }
        return _pack_result(
            "noise_floor", "", None, 75,
            [{"sign": "i", "text": "等待有效射频样本..."}],
            empty_cs, {"comb_order": 0, "comb_spacing_hz": 0.0, "checked": False},
            {"has_iq": False}, {"band_label": bp.get("label") if bp else None}, mode,
        )

    # 2. Wideband comb harmonic check (if full-span PSD available)
    if wideband_spec_db is not None and wideband_sr_hz and wideband_sr_hz >= 180_000:
        wb_c = float(wideband_center_hz) if wideband_center_hz is not None else (float(freq_hz) - float(vfo_offset_hz))
        comb = _check_wideband_comb(
            wideband_spec_db,
            wb_c,
            float(wideband_sr_hz),
            float(freq_hz),
            is_wideband_fm_broadcast=(cs["bw_scale"] == "wide"),
        )
    else:
        comb = {"comb_order": 0, "comb_spacing_hz": 0.0, "checked": False}

    # 3. Mode-independent intrinsic modulation, periodic impulse EMI & frequency stability
    if iq is not None and iq.size >= 512:
        if use_wb_for_cs:
            fft_nb = max(256, min(2048, 1 << int(math.floor(math.log2(iq.size)))))
            p_nb = compute_avg_psd_power(iq, fft_nb, max_frames=8)
            db_nb = 10.0 * np.log10(p_nb + 1e-12)
            nb_bin_hz = float(sample_rate_hz) / float(fft_nb)
            f_nb = (np.arange(fft_nb, dtype=np.float64) - fft_nb / 2.0) * nb_bin_hz
            pk_i = int(np.argmax(db_nb))
            pk_v = float(db_nb[pk_i])
            # Use power-weighted centroid of bins within -8 dB of peak & ±6 kHz so twin-tone 2FSK centers cleanly!
            c_mask = (db_nb >= pk_v - 8.0) & (np.abs(f_nb - f_nb[pk_i]) <= 6_500.0)
            if int(np.sum(c_mask)) >= 1:
                w_nb = p_nb[c_mask].astype(np.float64)
                pk_nb_off = float(np.sum(f_nb[c_mask] * w_nb) / (float(np.sum(w_nb)) + 1e-18))
            else:
                pk_nb_off = float(f_nb[pk_i])
            nb_peak_off = pk_nb_off if abs(pk_nb_off) < sample_rate_hz * 0.4 else 0.0
        else:
            nb_peak_off = float(cs["peak_offset_hz"])
        mod = _analyze_modulation_and_stability(
            iq,
            float(sample_rate_hz),
            nb_peak_off,
            float(cs["obw_hz"]),
            str(cs["bw_scale"]),
            peak_freq_history=peak_freq_history,
        )
    else:
        mod = {"has_iq": False}

    # 4. Bandplan prior
    bp_chk = _check_bandplan_prior(float(freq_hz), float(cs["obw_hz"]), str(cs["bw_scale"]), bp)

    dur = float(sample_duration_sec) if sample_duration_sec is not None else (
        (iq.size / float(sample_rate_hz)) if (iq is not None and sample_rate_hz > 0) else 0.2
    )
    return _synthesize_verdict(
        cs,
        comb,
        mod,
        bp_chk,
        bp,
        user_mode=mode,
        is_live=is_live,
        sample_duration_sec=dur,
    )


class LiveSignalHealthTracker:
    """Universal temporal accumulator & asymmetric lock state machine for Live Manual Console.

    Signal-type-agnostic design:
    1. Warmup (`~0.55s`): emits calm `analyzing` ("检测中...") until enough IQ samples are buffered.
    2. Rolling 2.5s wideband spectrum P85 envelope (`spec_window_frames=8`) + 1.6s IQ buffer:
       rejects single-frame transient spikes while preserving full occupied bandwidth across
       speech/music/CW pauses (no scale collapse into false dead-carrier/drift/comb).
    3. Asymmetric `(verdict, sub_label)` lock hysteresis with NO single-frame bypass backdoor:
       fast initial lock out of `analyzing`/`noise_floor`, rock-solid resistance to brief fades/pauses.
    """

    def __init__(
        self,
        window_sec: float = 1.6,
        spec_window_frames: int = 8,
        warmup_sec: float = 0.55,
    ) -> None:
        self.window_sec = float(window_sec)
        self.spec_window_frames = max(3, int(spec_window_frames))
        self.warmup_sec = float(warmup_sec)
        self._bb_chunks: deque[np.ndarray] = deque()
        self._bb_samples: int = 0
        self._bb_rate_hz: float = 48_000.0
        self._spec_hist: deque[np.ndarray] = deque(maxlen=self.spec_window_frames)
        self._spec_meta: tuple[int, int, int] = (0, 0, 0)  # (center_hz, sr_hz, fft_n)
        self._peak_hist: deque[float] = deque(maxlen=12)
        self._last_tuned_hz: int = 0
        self._reset_mono: float = time.monotonic()
        self._eval_count: int = 0
        self._stable_key: tuple[str, str] = ("analyzing", "")
        self._stable_conf: float = 70.0
        self._pending_key: Optional[tuple[str, str]] = None
        self._pending_streak: int = 0
        self._latest_result: Optional[dict[str, Any]] = None

    def reset(self) -> None:
        self._bb_chunks.clear()
        self._bb_samples = 0
        self._spec_hist.clear()
        self._spec_meta = (0, 0, 0)
        self._peak_hist.clear()
        self._reset_mono = time.monotonic()
        self._eval_count = 0
        self._stable_key = ("analyzing", "")
        self._stable_conf = 70.0
        self._pending_key = None
        self._pending_streak = 0
        self._latest_result = None

    def push_baseband(self, bb_iq: np.ndarray, bb_rate_hz: float, tuned_hz: int, mode: str = "AUTO") -> None:
        if bb_iq is None or bb_iq.size == 0 or bb_rate_hz <= 0:
            return
        if abs(int(tuned_hz) - self._last_tuned_hz) > 5_000 or abs(float(bb_rate_hz) - self._bb_rate_hz) > 500.0:
            self.reset()
            self._last_tuned_hz = int(tuned_hz)
            self._bb_rate_hz = float(bb_rate_hz)

        self._bb_chunks.append(bb_iq.astype(np.complex64, copy=False))
        self._bb_samples += int(bb_iq.size)
        max_samples = max(4096, int(round(self._bb_rate_hz * self.window_sec)))
        while self._bb_samples > max_samples and len(self._bb_chunks) > 1:
            dropped = self._bb_chunks.popleft()
            self._bb_samples -= int(dropped.size)

    def _accumulate_wideband_spec(self, spec_db: np.ndarray, center_hz: int, sample_rate_hz: int) -> np.ndarray:
        meta = (int(center_hz), int(sample_rate_hz), int(spec_db.size))
        if meta != self._spec_meta:
            self._spec_hist.clear()
            self._spec_meta = meta
        self._spec_hist.append(spec_db.astype(np.float32, copy=True))
        n_frames = len(self._spec_hist)
        if n_frames == 1:
            return self._spec_hist[0]
        if n_frames == 2:
            return np.maximum(self._spec_hist[0], self._spec_hist[1])
        # P85 across the rolling 2.5s window: ignores 1-frame outlier glitches while keeping
        # full active occupied bandwidth stable across brief speech/music/CW silence pauses.
        stack = np.stack(list(self._spec_hist), axis=0)
        return np.percentile(stack, 85, axis=0).astype(np.float32, copy=False)

    @staticmethod
    def _analyzing_result(mode: str, custom_bandplan: Any, tuned_hz: int) -> dict[str, Any]:
        bp = lookup_bandplan(tuned_hz, custom_bandplan)
        return {
            "verdict": "analyzing",
            "label": VERDICT_META["analyzing"]["label"],
            "sub_label": "",
            "suggested_mode": None,
            "tone": VERDICT_META["analyzing"]["tone"],
            "confidence": 0,
            "mode": str(mode or "AUTO"),
            "reasons": [{"sign": "i", "text": "正在采集射频特征样本，稍候锁定信号类型..."}],
            "metrics": {"band_label": bp.get("label") if bp else None},
        }

    def evaluate(
        self,
        *,
        wideband_spec_db: np.ndarray,
        center_hz: int,
        sample_rate_hz: int,
        tuned_hz: int,
        mode: str = "AUTO",
        custom_bandplan: Any = None,
    ) -> dict[str, Any]:
        if abs(int(tuned_hz) - self._last_tuned_hz) > 5_000:
            self.reset()
            self._last_tuned_hz = int(tuned_hz)

        accum_spec = self._accumulate_wideband_spec(wideband_spec_db, center_hz, sample_rate_hz)
        iq_buf = np.concatenate(list(self._bb_chunks)) if self._bb_chunks else None
        dur_sec = (iq_buf.size / self._bb_rate_hz) if (iq_buf is not None and self._bb_rate_hz > 0) else 0.0

        # Option A warmup: hold calm "检测中..." until enough baseband samples are collected (~0.55s)
        if self.warmup_sec > 0.0 and dur_sec < self.warmup_sec:
            if iq_buf is not None or (time.monotonic() - self._reset_mono) < self.warmup_sec:
                res = self._analyzing_result(mode, custom_bandplan, tuned_hz)
                self._latest_result = res
                return res

        raw = inspect_signal_physics(
            iq_buf,
            self._bb_rate_hz,
            float(tuned_hz),
            mode=mode,
            vfo_offset_hz=float(tuned_hz - center_hz),
            wideband_spec_db=accum_spec,
            wideband_center_hz=float(center_hz),
            wideband_sr_hz=float(sample_rate_hz),
            peak_freq_history=list(self._peak_hist) if len(self._peak_hist) >= 4 else None,
            sample_duration_sec=max(0.2, dur_sec),
            is_live=True,
            custom_bandplan=custom_bandplan,
        )

        # Track narrowband center-frequency stability via power-weighted centroid (never on wideband FM!)
        if raw["metrics"]["bw_scale"] == "wide" or raw["verdict"] == "noise_floor":
            self._peak_hist.clear()
        elif raw["metrics"]["snr_db"] >= 6.0 and iq_buf is not None and iq_buf.size >= 512:
            n_last = min(iq_buf.size, max(512, int(self._bb_rate_hz * 0.16)))
            seg = iq_buf[-n_last:]
            fft_n = max(256, min(2048, 1 << int(math.floor(math.log2(seg.size)))))
            p = compute_avg_psd_power(seg, fft_n, max_frames=3)
            p_db = 10.0 * np.log10(p + 1e-12)
            pk_i = int(np.argmax(p_db))
            pk_v = float(p_db[pk_i])
            bin_hz = self._bb_rate_hz / float(fft_n)
            f_arr = (np.arange(fft_n, dtype=np.float64) - fft_n / 2.0) * bin_hz
            c_m = (p_db >= pk_v - 6.0) & (np.abs(f_arr - f_arr[pk_i]) <= 4_500.0)
            if int(np.sum(c_m)) >= 1:
                w = p[c_m].astype(np.float64)
                pk_off = float(np.sum(f_arr[c_m] * w) / (float(np.sum(w)) + 1e-18))
            else:
                pk_off = float(f_arr[pk_i])
            self._peak_hist.append(pk_off)

        self._eval_count += 1
        v_new = raw["verdict"]
        sub_new = str(raw.get("sub_label") or "")
        new_key = (v_new, sub_new)
        c_new = float(raw["confidence"])
        v_cur, _sub_cur = self._stable_key

        if self._latest_result is None or v_cur == "analyzing":
            # Immediate lock on first post-warmup evaluation
            self._stable_key = new_key
            self._stable_conf = c_new
            self._pending_key = None
            self._pending_streak = 0
        elif new_key == self._stable_key:
            self._pending_key = None
            self._pending_streak = 0
            self._stable_conf = 0.72 * self._stable_conf + 0.28 * c_new
        else:
            # Asymmetric hysteresis on (verdict, sub_label) with NO single-frame bypass!
            if v_cur == "noise_floor" and v_new != "noise_floor":
                req_streak = 1 if raw["metrics"]["snr_db"] >= 12.0 else 2
            elif v_new == "noise_floor":
                req_streak = 2 if raw["metrics"]["snr_db"] < 3.5 else 3
            else:
                # Settling phase (first ~1.6s): 3 consistent frames; settled lock: 5 consistent frames (~1.6s)
                req_streak = 3 if self._eval_count <= 5 else 5

            if self._pending_key == new_key:
                self._pending_streak += 1
            else:
                self._pending_key = new_key
                self._pending_streak = 1

            if self._pending_streak >= req_streak:
                self._stable_key = new_key
                self._stable_conf = c_new
                self._pending_key = None
                self._pending_streak = 0

        if new_key != self._stable_key and self._latest_result is not None:
            out = dict(self._latest_result)
            out["confidence"] = int(round(self._stable_conf))
            out["metrics"] = raw["metrics"]
            self._latest_result = out
            return out

        raw["confidence"] = int(round(self._stable_conf))
        self._latest_result = raw
        return raw

    @property
    def latest(self) -> Optional[dict[str, Any]]:
        return dict(self._latest_result) if self._latest_result is not None else None
