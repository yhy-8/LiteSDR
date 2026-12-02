"""RTL-SDR hardware abstraction supporting both Linux V4L2 SDR (/dev/swradio*)
and librtlsdr (via ctypes, zero extra Python packages required).
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import fcntl
import glob
import os
import queue
import struct
import sys
import threading
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

_c_stderr_lock = threading.RLock()
_c_stderr_depth = 0


@contextlib.contextmanager
def _suppress_c_stderr() -> Iterator[None]:
    """Temporarily redirect OS fd 2 (C stderr) to /dev/null around noisy librtlsdr calls."""
    global _c_stderr_depth
    with _c_stderr_lock:
        if _c_stderr_depth > 0:
            _c_stderr_depth += 1
            try:
                yield
            finally:
                _c_stderr_depth -= 1
            return
        saved_fd: Optional[int] = None
        devnull_fd: Optional[int] = None
        try:
            try:
                sys.stderr.flush()
            except Exception:
                pass
            saved_fd = os.dup(2)
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull_fd, 2)
            _c_stderr_depth = 1
        except OSError:
            for fd in (devnull_fd, saved_fd):
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            yield
            return
        try:
            yield
        finally:
            _c_stderr_depth = 0
            try:
                os.dup2(saved_fd, 2)
            except OSError:
                pass
            for fd in (devnull_fd, saved_fd):
                try:
                    os.close(fd)
                except OSError:
                    pass

_RTLSDR_READ_ASYNC_CB = ctypes.CFUNCTYPE(
    None,
    ctypes.POINTER(ctypes.c_ubyte),
    ctypes.c_uint32,
    ctypes.c_void_p,
)

# ---------------------------------------------------------------------------
# Linux V4L2 ioctl definitions (x86_64 / standard Linux ABI)
# ---------------------------------------------------------------------------
_IOC_NRBITS = 8
_IOC_TYPEBITS = 8
_IOC_SIZEBITS = 14
_IOC_DIRBITS = 2
_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = _IOC_NRSHIFT + _IOC_NRBITS
_IOC_SIZESHIFT = _IOC_TYPESHIFT + _IOC_TYPEBITS
_IOC_DIRSHIFT = _IOC_SIZESHIFT + _IOC_SIZEBITS
_IOC_NONE = 0
_IOC_WRITE = 1
_IOC_READ = 2


def _IOC(d: int, t: str, nr: int, sz: int) -> int:
    return (
        (d << _IOC_DIRSHIFT)
        | (ord(t) << _IOC_TYPESHIFT)
        | (nr << _IOC_NRSHIFT)
        | (sz << _IOC_SIZESHIFT)
    )


def _IOR(t: str, nr: int, sz: int) -> int:
    return _IOC(_IOC_READ, t, nr, sz)


def _IOW(t: str, nr: int, sz: int) -> int:
    return _IOC(_IOC_WRITE, t, nr, sz)


def _IOWR(t: str, nr: int, sz: int) -> int:
    return _IOC(_IOC_READ | _IOC_WRITE, t, nr, sz)


VIDIOC_QUERYCAP = _IOR("V", 0, 104)
VIDIOC_G_TUNER = _IOWR("V", 29, 84)
VIDIOC_S_CTRL = _IOWR("V", 28, 8)
VIDIOC_QUERYCTRL = _IOWR("V", 36, 68)
VIDIOC_G_FREQUENCY = _IOWR("V", 56, 44)
VIDIOC_S_FREQUENCY = _IOW("V", 57, 44)

V4L2_TUNER_ADC = 4
V4L2_TUNER_RF = 5
V4L2_CTRL_FLAG_NEXT_CTRL = 0x80000000

# Standard V4L2 RF tuner controls
V4L2_CID_RF_TUNER_BANDWIDTH_AUTO = 0x00A2090B
V4L2_CID_RF_TUNER_BANDWIDTH = 0x00A2090C
V4L2_CID_RF_TUNER_LNA_GAIN_AUTO = 0x00A20915
V4L2_CID_RF_TUNER_LNA_GAIN = 0x00A20916


@dataclass
class DeviceInfo:
    backend: str
    device_name: str
    tuner_name: str
    freq_min_hz: int
    freq_max_hz: int
    sample_rate_hz: int
    supports_manual_gain: bool
    supports_bandwidth: bool
    available_gains_db: list[float]
    max_sample_rate_hz: int = 2_400_000
    if_bw_min_hz: int = 100_000
    if_bw_max_hz: int = 8_000_000


class SDRDeviceError(RuntimeError):
    """Raised when an RTL-SDR device cannot be opened or configured."""


class BaseSDRDevice:
    """Common interface for RTL-SDR backends."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.center_freq_hz: int = 100_000_000
        self.sample_rate_hz: int = 960_000
        self.ppm: float = 0.0
        self.gain_db: Optional[float] = None  # None = Auto AGC
        self.bandwidth_hz: Optional[int] = None  # None = Auto
        self._standby: bool = False
        self._lut = ((np.arange(256, dtype=np.float32) - 127.5) / 127.5)

    @property
    def is_standby(self) -> bool:
        return self._standby

    def open(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def enter_standby(self) -> None:
        """Power down / release active RF streaming while retaining cached device metadata & target settings."""
        self._standby = True

    def exit_standby(self) -> None:
        """Wake hardware from standby, re-apply target settings, and resume streaming."""
        self._standby = False

    def read_iq(self, num_samples: int = 32768) -> np.ndarray:
        raise NotImplementedError

    def flush_buffer(self) -> None:
        """Discard any buffered unread IQ samples (no-op for synchronous backends)."""
        return None

    def set_center_freq(self, freq_hz: int) -> int:
        raise NotImplementedError

    def set_sample_rate(self, rate_hz: int) -> int:
        raise NotImplementedError

    def set_gain(self, gain_db: Optional[float]) -> Optional[float]:
        raise NotImplementedError

    def set_bandwidth(self, bw_hz: Optional[int]) -> Optional[int]:
        raise NotImplementedError

    def set_ppm(self, ppm: float) -> float:
        self.ppm = float(ppm)
        self.set_center_freq(self.center_freq_hz)
        return self.ppm

    def get_info(self) -> DeviceInfo:
        raise NotImplementedError

    def _u8_to_complex(self, raw: bytes) -> np.ndarray:
        u8 = np.frombuffer(raw, dtype=np.uint8)
        n = (len(u8) // 2) * 2
        if n == 0:
            return np.empty(0, dtype=np.complex64)
        # Interleaved float32 [I0, Q0, I1, Q1, ...] maps directly onto complex64 with zero copy.
        return self._lut[u8[:n]].view(np.complex64)


class V4L2SDRDevice(BaseSDRDevice):
    """Linux kernel V4L2 SDR backend (/dev/swradio0 via rtl2832_sdr)."""

    MAX_SAMPLE_RATE_HZ = 2_400_000

    def __init__(self, device_path: Optional[str] = None) -> None:
        super().__init__()
        self.device_path = device_path or self._find_device()
        self._fd: Optional[int] = None
        self._card = "RTL2832 SDR"
        self._driver = "rtl2832_sdr"
        self._tuner = "R820T/V4L2"
        self._freq_min = 50_000_000
        self._freq_max = 2_000_000_000
        self._controls: dict[int, tuple[str, int, int, int, int]] = {}

    @staticmethod
    def _find_device() -> str:
        devs = sorted(glob.glob("/dev/swradio*"))
        if not devs:
            raise SDRDeviceError("No /dev/swradio* device found.")
        return devs[0]

    @staticmethod
    def is_available(device_path: Optional[str] = None) -> bool:
        paths = [device_path] if device_path else sorted(glob.glob("/dev/swradio*"))
        for p in paths:
            if p and os.path.exists(p) and os.access(p, os.R_OK | os.W_OK):
                return True
        return False

    def open(self) -> None:
        if self._fd is not None:
            return
        try:
            self._fd = os.open(self.device_path, os.O_RDWR)
        except OSError as exc:
            raise SDRDeviceError(f"Cannot open {self.device_path}: {exc}") from exc

        # Query capabilities
        buf = bytearray(104)
        try:
            fcntl.ioctl(self._fd, VIDIOC_QUERYCAP, buf)
            drv, card, _bus = struct.unpack_from("16s32s32s", buf, 0)
            self._driver = drv.rstrip(b"\x00").decode(errors="replace")
            self._card = card.rstrip(b"\x00").decode(errors="replace")
        except OSError:
            pass

        # Query RF tuner (index 1)
        tbuf = bytearray(84)
        struct.pack_into("I", tbuf, 0, 1)
        try:
            fcntl.ioctl(self._fd, VIDIOC_G_TUNER, tbuf)
            _idx, name, _tt, _cap, rlow, rhigh = struct.unpack_from("I32sIIII", tbuf, 0)
            tname = name.rstrip(b"\x00").decode(errors="replace")
            self._tuner = tname if (tname and "<unknown>" not in tname) else "R820T/Kernel AGC"
            if rlow > 0 and rhigh > rlow:
                self._freq_min = rlow
                self._freq_max = rhigh
        except OSError:
            pass

        # Enumerate V4L2 controls
        cid = V4L2_CTRL_FLAG_NEXT_CTRL
        for _ in range(64):
            cbuf = bytearray(68)
            struct.pack_into("I", cbuf, 0, cid)
            try:
                fcntl.ioctl(self._fd, VIDIOC_QUERYCTRL, cbuf)
            except OSError:
                break
            rid, _ctype, cname, mn, mx, step, default, _flags = struct.unpack_from(
                "II32siiiii", cbuf, 0
            )
            self._controls[rid] = (
                cname.rstrip(b"\x00").decode(errors="replace"),
                mn,
                mx,
                step,
                default,
            )
            cid = rid | V4L2_CTRL_FLAG_NEXT_CTRL

        self.set_sample_rate(self.sample_rate_hz)
        self.set_center_freq(self.center_freq_hz)
        self.set_bandwidth(None)
        self._standby = False

    def enter_standby(self) -> None:
        with self._lock:
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = None
            self._standby = True

    def exit_standby(self) -> None:
        with self._lock:
            if self._fd is not None:
                self._standby = False
                return
            try:
                self._fd = os.open(self.device_path, os.O_RDWR)
                fb = bytearray(44)
                struct.pack_into("III", fb, 0, 0, V4L2_TUNER_ADC, int(self.sample_rate_hz))
                fcntl.ioctl(self._fd, VIDIOC_S_FREQUENCY, fb)
                gb = bytearray(44)
                struct.pack_into("I", gb, 0, 0)
                fcntl.ioctl(self._fd, VIDIOC_G_FREQUENCY, gb)
                self.sample_rate_hz = int(struct.unpack_from("III", gb, 0)[2])
                self._ioctl_set_rf_freq_locked(self.center_freq_hz)
                self._apply_gain_locked(self.gain_db)
                self._apply_bandwidth_locked(self.bandwidth_hz)
                self._standby = False
            except OSError as exc:
                if self._fd is not None:
                    try:
                        os.close(self._fd)
                    except OSError:
                        pass
                    self._fd = None
                self._standby = True
                raise SDRDeviceError(f"Cannot wake {self.device_path}: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = None
            self._standby = False

    def _ioctl_set_rf_freq_locked(self, freq_hz: int) -> int:
        clamped = max(self._freq_min, min(self._freq_max, int(freq_hz)))
        corrected = int(round(clamped * (1.0 + self.ppm * 1e-6)))
        corrected = max(self._freq_min, min(self._freq_max, corrected))
        self.center_freq_hz = clamped
        if self._fd is not None:
            fb = bytearray(44)
            struct.pack_into("III", fb, 0, 1, V4L2_TUNER_RF, corrected)
            fcntl.ioctl(self._fd, VIDIOC_S_FREQUENCY, fb)
        return clamped

    def _apply_gain_locked(self, gain_db: Optional[float]) -> Optional[float]:
        if V4L2_CID_RF_TUNER_LNA_GAIN in self._controls:
            if gain_db is None:
                self._set_ctrl(V4L2_CID_RF_TUNER_LNA_GAIN_AUTO, 1)
                self.gain_db = None
            else:
                self._set_ctrl(V4L2_CID_RF_TUNER_LNA_GAIN_AUTO, 0)
                _, mn, mx, _step, _def = self._controls[V4L2_CID_RF_TUNER_LNA_GAIN]
                v = max(mn, min(mx, int(round(gain_db))))
                self._set_ctrl(V4L2_CID_RF_TUNER_LNA_GAIN, v)
                self.gain_db = float(v)
        else:
            # Kernel r820t uses built-in hardware AGC; manual gain is not exposed
            self.gain_db = None
        return self.gain_db

    def _apply_bandwidth_locked(self, bw_hz: Optional[int]) -> Optional[int]:
        if V4L2_CID_RF_TUNER_BANDWIDTH not in self._controls:
            self.bandwidth_hz = None
            return None
        if bw_hz is None or bw_hz <= 0:
            self._set_ctrl(V4L2_CID_RF_TUNER_BANDWIDTH_AUTO, 1)
            self.bandwidth_hz = None
        else:
            _, mn, mx, _step, _def = self._controls[V4L2_CID_RF_TUNER_BANDWIDTH]
            clamped = max(mn, min(mx, int(bw_hz)))
            self._set_ctrl(V4L2_CID_RF_TUNER_BANDWIDTH_AUTO, 0)
            self._set_ctrl(V4L2_CID_RF_TUNER_BANDWIDTH, clamped)
            self.bandwidth_hz = clamped
        return self.bandwidth_hz

    def set_sample_rate(self, rate_hz: int) -> int:
        with self._lock:
            if self._fd is None:
                self.sample_rate_hz = int(rate_hz)
                return self.sample_rate_hz
            fb = bytearray(44)
            struct.pack_into("III", fb, 0, 0, V4L2_TUNER_ADC, int(rate_hz))
            try:
                fcntl.ioctl(self._fd, VIDIOC_S_FREQUENCY, fb)
            except OSError:
                # Reopen V4L2 stream if driver rejects live sample-rate change
                old_fd = self._fd
                self._fd = None
                try:
                    os.close(old_fd)
                except OSError:
                    pass
                self._fd = os.open(self.device_path, os.O_RDWR)
                fcntl.ioctl(self._fd, VIDIOC_S_FREQUENCY, fb)
                self._ioctl_set_rf_freq_locked(self.center_freq_hz)
                self._apply_gain_locked(self.gain_db)
                self._apply_bandwidth_locked(self.bandwidth_hz)
            gb = bytearray(44)
            struct.pack_into("I", gb, 0, 0)
            fcntl.ioctl(self._fd, VIDIOC_G_FREQUENCY, gb)
            actual = struct.unpack_from("III", gb, 0)[2]
            self.sample_rate_hz = int(actual)
            return self.sample_rate_hz

    def set_center_freq(self, freq_hz: int) -> int:
        with self._lock:
            return self._ioctl_set_rf_freq_locked(freq_hz)

    def _set_ctrl(self, cid: int, val: int) -> bool:
        if self._fd is None or cid not in self._controls:
            return False
        cbuf = bytearray(8)
        struct.pack_into("Ii", cbuf, 0, cid, int(val))
        try:
            fcntl.ioctl(self._fd, VIDIOC_S_CTRL, cbuf)
            return True
        except OSError:
            return False

    def set_gain(self, gain_db: Optional[float]) -> Optional[float]:
        with self._lock:
            return self._apply_gain_locked(gain_db)

    def set_bandwidth(self, bw_hz: Optional[int]) -> Optional[int]:
        with self._lock:
            return self._apply_bandwidth_locked(bw_hz)

    def read_iq(self, num_samples: int = 32768) -> np.ndarray:
        with self._lock:
            fd = self._fd
            if fd is None:
                raise SDRDeviceError("Device is not open.")
            nbytes = int(num_samples) * 2
            chunks = []
            remaining = nbytes
            while remaining > 0:
                data = os.read(fd, remaining)
                if not data:
                    break
                chunks.append(data)
                remaining -= len(data)
        raw = b"".join(chunks) if len(chunks) > 1 else (chunks[0] if chunks else b"")
        return self._u8_to_complex(raw)

    def get_info(self) -> DeviceInfo:
        has_gain = V4L2_CID_RF_TUNER_LNA_GAIN in self._controls
        gains: list[float] = []
        if has_gain:
            _, mn, mx, step, _ = self._controls[V4L2_CID_RF_TUNER_LNA_GAIN]
            gains = [float(v) for v in range(mn, mx + 1, max(1, step))]
        bw_min, bw_max = 300_000, 8_000_000
        if V4L2_CID_RF_TUNER_BANDWIDTH in self._controls:
            _, bmn, bmx, _, _ = self._controls[V4L2_CID_RF_TUNER_BANDWIDTH]
            bw_min, bw_max = int(bmn), int(bmx)
        return DeviceInfo(
            backend=f"V4L2 ({self.device_path})",
            device_name=self._card,
            tuner_name=self._tuner,
            freq_min_hz=self._freq_min,
            freq_max_hz=self._freq_max,
            sample_rate_hz=self.sample_rate_hz,
            supports_manual_gain=has_gain,
            supports_bandwidth=V4L2_CID_RF_TUNER_BANDWIDTH in self._controls,
            available_gains_db=gains,
            max_sample_rate_hz=self.MAX_SAMPLE_RATE_HZ,
            if_bw_min_hz=bw_min,
            if_bw_max_hz=bw_max,
        )


class LibRTLSDRDevice(BaseSDRDevice):
    """Direct librtlsdr backend via ctypes (supports manual RF gain, <50 MHz, PPM)."""

    # RTL-SDR Blog V4 supports 500 kHz ~ 1766 MHz via built-in HF upconverter
    FREQ_MIN_HZ = 500_000
    FREQ_MAX_HZ = 1_766_000_000
    MAX_SAMPLE_RATE_HZ = 2_400_000
    ASYNC_BUF_COUNT = 15
    ASYNC_BUF_LEN = 65536
    IQ_QUEUE_MAX = 64

    _TUNER_NAMES = {
        0: "Unknown",
        1: "E4000",
        2: "FC0012",
        3: "FC0013",
        4: "FC2580",
        5: "R820T",
        6: "R828D",
    }

    _lib_lock = threading.Lock()
    _cached_lib: Optional[ctypes.CDLL] = None
    _lib_probed: bool = False

    def __init__(self, device_index: int = 0) -> None:
        super().__init__()
        self.device_index = device_index
        self._lib = self._load_lib()
        self._dev = ctypes.c_void_p()
        self._tuner_name = "Unknown"
        self._device_name = "RTL-SDR"
        self._gains_db: list[float] = []
        # Continuous 15-URB async USB queue (eliminates sync-read FIFO drops & real-time audio stutter)
        self._iq_q: queue.Queue[Optional[bytes]] = queue.Queue(maxsize=self.IQ_QUEUE_MAX)
        self._buf_lock = threading.Lock()
        self._read_buf = bytearray()
        self._async_thread: Optional[threading.Thread] = None
        self._async_cb = None
        self._async_running = False
        self._stopping_async = False
        self._async_error: Optional[str] = None
        self._discard_next = 0

    @staticmethod
    def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
        lib.rtlsdr_get_device_count.restype = ctypes.c_uint32
        lib.rtlsdr_open.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32]
        lib.rtlsdr_open.restype = ctypes.c_int
        lib.rtlsdr_get_device_name.argtypes = [ctypes.c_uint32]
        lib.rtlsdr_get_device_name.restype = ctypes.c_char_p
        lib.rtlsdr_get_tuner_type.argtypes = [ctypes.c_void_p]
        lib.rtlsdr_get_tuner_type.restype = ctypes.c_int
        lib.rtlsdr_get_tuner_gains.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        lib.rtlsdr_get_tuner_gains.restype = ctypes.c_int
        lib.rtlsdr_set_sample_rate.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.rtlsdr_set_sample_rate.restype = ctypes.c_int
        lib.rtlsdr_set_center_freq.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.rtlsdr_set_center_freq.restype = ctypes.c_int
        lib.rtlsdr_set_tuner_gain_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.rtlsdr_set_tuner_gain_mode.restype = ctypes.c_int
        lib.rtlsdr_set_tuner_gain.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.rtlsdr_set_tuner_gain.restype = ctypes.c_int
        lib.rtlsdr_set_agc_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.rtlsdr_set_agc_mode.restype = ctypes.c_int
        lib.rtlsdr_set_freq_correction.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.rtlsdr_set_freq_correction.restype = ctypes.c_int
        lib.rtlsdr_reset_buffer.argtypes = [ctypes.c_void_p]
        lib.rtlsdr_reset_buffer.restype = ctypes.c_int
        lib.rtlsdr_read_sync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.rtlsdr_read_sync.restype = ctypes.c_int
        lib.rtlsdr_read_async.argtypes = [
            ctypes.c_void_p,
            _RTLSDR_READ_ASYNC_CB,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.rtlsdr_read_async.restype = ctypes.c_int
        lib.rtlsdr_cancel_async.argtypes = [ctypes.c_void_p]
        lib.rtlsdr_cancel_async.restype = ctypes.c_int
        lib.rtlsdr_close.argtypes = [ctypes.c_void_p]
        lib.rtlsdr_close.restype = ctypes.c_int
        if hasattr(lib, "rtlsdr_set_tuner_bandwidth"):
            lib.rtlsdr_set_tuner_bandwidth.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            lib.rtlsdr_set_tuner_bandwidth.restype = ctypes.c_int
        return lib

    @classmethod
    def _load_lib(cls) -> Optional[ctypes.CDLL]:
        with cls._lib_lock:
            if cls._lib_probed:
                return cls._cached_lib
            cls._lib_probed = True
            local_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")
            local_candidates: list[str] = [
                os.path.join(local_dir, "librtlsdr.so.0"),
                os.path.join(local_dir, "librtlsdr.so.2"),
                os.path.join(local_dir, "librtlsdr.so"),
            ]
            # Also match versioned filenames (e.g. librtlsdr.so.2.0.1) so exported copies
            # without symlinks still load the bundled full-featured driver directly.
            for matched in sorted(glob.glob(os.path.join(local_dir, "librtlsdr.so*")), reverse=True):
                if matched not in local_candidates:
                    local_candidates.append(matched)
            for cand in local_candidates:
                if os.path.exists(cand):
                    try:
                        cls._cached_lib = cls._configure_lib(ctypes.CDLL(cand))
                        return cls._cached_lib
                    except OSError:
                        pass
            name = ctypes.util.find_library("rtlsdr")
            if name:
                try:
                    cls._cached_lib = cls._configure_lib(ctypes.CDLL(name))
                    return cls._cached_lib
                except OSError:
                    pass
            for cand in ("librtlsdr.so.2", "librtlsdr.so.0", "librtlsdr.so"):
                try:
                    cls._cached_lib = cls._configure_lib(ctypes.CDLL(cand))
                    return cls._cached_lib
                except OSError:
                    continue
            return None

    @classmethod
    def is_available(cls) -> bool:
        lib = cls._load_lib()
        if lib is None:
            return False
        try:
            return int(lib.rtlsdr_get_device_count()) > 0
        except Exception:
            return False

    def open(self) -> None:
        if self._lib is None:
            raise SDRDeviceError("librtlsdr.so not installed.")
        lib = self._lib

        with _suppress_c_stderr():
            rc = lib.rtlsdr_open(ctypes.byref(self._dev), self.device_index)
        if rc != 0:
            raise SDRDeviceError(
                f"rtlsdr_open({self.device_index}) failed (rc={rc}). "
                "Kernel dvb_usb_rtl28xxu driver may be claiming the device."
            )

        raw_name = lib.rtlsdr_get_device_name(self.device_index)
        if raw_name:
            self._device_name = raw_name.decode(errors="replace")
        ttype = lib.rtlsdr_get_tuner_type(self._dev)
        self._tuner_name = self._TUNER_NAMES.get(ttype, f"Tuner#{ttype}")

        count = lib.rtlsdr_get_tuner_gains(self._dev, None)
        if count > 0:
            arr = (ctypes.c_int * count)()
            lib.rtlsdr_get_tuner_gains(self._dev, arr)
            self._gains_db = [v / 10.0 for v in arr]

        with self._lock:
            self._apply_params_locked()
            self._start_async_locked()
            self._standby = False

    def _close_dev_locked(self) -> None:
        if self._dev and self._dev.value:
            try:
                with _suppress_c_stderr():
                    self._lib.rtlsdr_close(self._dev)
            except Exception:
                pass
            self._dev = ctypes.c_void_p()

    def _apply_gain_locked(self, gain_db: Optional[float]) -> Optional[float]:
        if gain_db is None:
            self.gain_db = None
            if self._dev and self._dev.value:
                self._lib.rtlsdr_set_tuner_gain_mode(self._dev, 0)
                self._lib.rtlsdr_set_agc_mode(self._dev, 1)
            return None
        target = float(gain_db)
        if self._gains_db:
            target = float(min(self._gains_db, key=lambda g: abs(g - target)))
        self.gain_db = target
        if self._dev and self._dev.value:
            self._lib.rtlsdr_set_tuner_gain_mode(self._dev, 1)
            self._lib.rtlsdr_set_agc_mode(self._dev, 0)
            self._lib.rtlsdr_set_tuner_gain(self._dev, int(round(target * 10)))
        return self.gain_db

    def _apply_params_locked(self) -> None:
        assert self._lib is not None
        if not (self._dev and self._dev.value):
            return
        with _suppress_c_stderr():
            self._lib.rtlsdr_set_sample_rate(self._dev, int(self.sample_rate_hz))
        ppm_int = int(round(self.ppm))
        if ppm_int != 0:
            self._lib.rtlsdr_set_freq_correction(self._dev, ppm_int)
        self._lib.rtlsdr_set_center_freq(self._dev, int(self.center_freq_hz))
        self._apply_gain_locked(self.gain_db)
        if hasattr(self._lib, "rtlsdr_set_tuner_bandwidth"):
            self._lib.rtlsdr_set_tuner_bandwidth(self._dev, int(self.bandwidth_hz or 0))
        self._lib.rtlsdr_reset_buffer(self._dev)

    def enter_standby(self) -> None:
        """Stop async USB URBs and close the librtlsdr handle so the tuner/ADC enter hardware standby."""
        with self._lock:
            self._stop_async_locked()
            self._close_dev_locked()
            self._standby = True

    def exit_standby(self) -> None:
        """Re-open the librtlsdr handle, re-apply all cached RF parameters, and restart 15-URB async capture."""
        if self._lib is None:
            raise SDRDeviceError("librtlsdr.so not installed.")
        with self._lock:
            if self._dev and self._dev.value:
                self._standby = False
                if not self._async_running:
                    self._start_async_locked()
                return
            dev = ctypes.c_void_p()
            with _suppress_c_stderr():
                rc = self._lib.rtlsdr_open(ctypes.byref(dev), self.device_index)
            if rc != 0:
                self._standby = True
                raise SDRDeviceError(
                    f"唤醒 RTL-SDR 失败 (rtlsdr_open rc={rc})，请检查设备是否仍连接。"
                )
            self._dev = dev
            try:
                self._apply_params_locked()
                self._start_async_locked()
                self._standby = False
            except Exception as exc:
                self._stop_async_locked()
                self._close_dev_locked()
                self._standby = True
                raise SDRDeviceError(f"唤醒 RTL-SDR 初始化失败: {exc}") from exc

    def _drain_iq_q(self) -> None:
        while True:
            try:
                self._iq_q.get_nowait()
            except queue.Empty:
                break
        with self._buf_lock:
            self._read_buf.clear()

    def flush_buffer(self) -> None:
        self._drain_iq_q()

    def _start_async_locked(self) -> None:
        if self._async_running or not (self._dev and self._dev.value):
            return
        lib = self._lib
        assert lib is not None
        self._drain_iq_q()
        lib.rtlsdr_reset_buffer(self._dev)
        self._stopping_async = False
        self._async_error = None
        self._discard_next = 0

        alloc_done = threading.Event()

        def _on_data(buf, length, _ctx) -> None:
            if not alloc_done.is_set():
                alloc_done.set()
            n = int(length)
            if n <= 0 or self._stopping_async:
                return
            if self._discard_next > 0:
                self._discard_next -= 1
                return
            raw = ctypes.string_at(buf, n)
            if self._iq_q.full():
                try:
                    self._iq_q.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._iq_q.put_nowait(raw)
            except queue.Full:
                pass

        self._async_cb = _RTLSDR_READ_ASYNC_CB(_on_data)
        self._async_running = True
        dev_handle = self._dev
        cb_ref = self._async_cb

        def _runner() -> None:
            try:
                rc = lib.rtlsdr_read_async(
                    dev_handle, cb_ref, None, self.ASYNC_BUF_COUNT, self.ASYNC_BUF_LEN
                )
                if rc != 0 and not self._stopping_async:
                    self._async_error = f"rtlsdr_read_async failed (rc={rc})"
            except Exception as exc:
                if not self._stopping_async:
                    self._async_error = str(exc)
            finally:
                alloc_done.set()
                self._async_running = False
                try:
                    self._iq_q.put_nowait(None)
                except queue.Full:
                    pass

        with _suppress_c_stderr():
            self._async_thread = threading.Thread(target=_runner, name="rtlsdr-async", daemon=True)
            self._async_thread.start()
            # Wait briefly until zero-copy URB allocation completes & first callback arrives
            # so "Allocating 15 zero-copy buffers" stays silent without muting stderr long-term.
            alloc_done.wait(timeout=0.5)

    def _stop_async_locked(self) -> None:
        if not self._async_running and self._async_thread is None:
            return
        self._stopping_async = True
        if self._dev and self._dev.value and self._lib is not None:
            try:
                self._lib.rtlsdr_cancel_async(self._dev)
            except Exception:
                pass
        t = self._async_thread
        still_alive = False
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
            still_alive = t.is_alive()
        # Only drop the ctypes callback reference once the C reader thread has actually exited;
        # releasing it early risks a use-after-free segfault inside libusb.
        if not still_alive:
            self._async_thread = None
            self._async_cb = None
        self._async_running = False
        self._drain_iq_q()

    def close(self) -> None:
        with self._lock:
            self._stop_async_locked()
            self._close_dev_locked()
            self._standby = False

    def set_sample_rate(self, rate_hz: int) -> int:
        with self._lock:
            was_running = self._async_running
            if was_running:
                self._stop_async_locked()
            self.sample_rate_hz = int(rate_hz)
            if self._dev and self._dev.value:
                with _suppress_c_stderr():
                    self._lib.rtlsdr_set_sample_rate(self._dev, self.sample_rate_hz)
                self._lib.rtlsdr_reset_buffer(self._dev)
            if was_running:
                self._start_async_locked()
            return self.sample_rate_hz

    def set_center_freq(self, freq_hz: int) -> int:
        clamped = max(self.FREQ_MIN_HZ, min(self.FREQ_MAX_HZ, int(freq_hz)))
        with self._lock:
            self.center_freq_hz = clamped
            if self._dev and self._dev.value:
                self._lib.rtlsdr_set_center_freq(self._dev, clamped)
                if self._async_running:
                    self._drain_iq_q()
                    self._discard_next = 1
            return clamped

    def set_gain(self, gain_db: Optional[float]) -> Optional[float]:
        with self._lock:
            return self._apply_gain_locked(gain_db)

    def set_bandwidth(self, bw_hz: Optional[int]) -> Optional[int]:
        with self._lock:
            self.bandwidth_hz = bw_hz if (bw_hz and bw_hz > 0) else None
            if self._dev and self._dev.value and hasattr(self._lib, "rtlsdr_set_tuner_bandwidth"):
                self._lib.rtlsdr_set_tuner_bandwidth(self._dev, int(self.bandwidth_hz or 0))
            return self.bandwidth_hz

    def set_ppm(self, ppm: float) -> float:
        with self._lock:
            self.ppm = float(ppm)
            if self._dev and self._dev.value:
                self._lib.rtlsdr_set_freq_correction(self._dev, int(round(self.ppm)))
            return self.ppm

    def read_iq(self, num_samples: int = 32768) -> np.ndarray:
        if not (self._dev and self._dev.value):
            raise SDRDeviceError("Device is not open.")
        nbytes = int(num_samples) * 2
        if self._async_running:
            while True:
                with self._buf_lock:
                    if len(self._read_buf) >= nbytes:
                        raw = bytes(self._read_buf[:nbytes])
                        del self._read_buf[:nbytes]
                        return self._u8_to_complex(raw)
                try:
                    chunk = self._iq_q.get(timeout=2.0)
                except queue.Empty:
                    if self._async_error:
                        raise SDRDeviceError(self._async_error)
                    return np.empty(0, dtype=np.complex64)
                if chunk is None:
                    if self._async_error:
                        raise SDRDeviceError(self._async_error)
                    return np.empty(0, dtype=np.complex64)
                with self._buf_lock:
                    # Fast path: when buffer is empty and URB chunk size matches exactly (common 65536B case)
                    if not self._read_buf and len(chunk) == nbytes:
                        return self._u8_to_complex(chunk)
                    self._read_buf.extend(chunk)

        # Fallback synchronous read if async reader is not running
        with self._lock:
            if not (self._dev and self._dev.value):
                raise SDRDeviceError("Device is not open.")
            buf = (ctypes.c_ubyte * nbytes)()
            n_read = ctypes.c_int(0)
            rc = self._lib.rtlsdr_read_sync(self._dev, buf, nbytes, ctypes.byref(n_read))
            if rc != 0:
                raise SDRDeviceError(f"rtlsdr_read_sync failed (rc={rc})")
            raw = ctypes.string_at(buf, n_read.value)
        return self._u8_to_complex(raw)

    def get_info(self) -> DeviceInfo:
        return DeviceInfo(
            backend=f"librtlsdr (#{self.device_index})",
            device_name=self._device_name,
            tuner_name=self._tuner_name,
            freq_min_hz=self.FREQ_MIN_HZ,
            freq_max_hz=self.FREQ_MAX_HZ,
            sample_rate_hz=self.sample_rate_hz,
            supports_manual_gain=bool(self._gains_db),
            supports_bandwidth=hasattr(self._lib, "rtlsdr_set_tuner_bandwidth"),
            available_gains_db=list(self._gains_db),
            max_sample_rate_hz=self.MAX_SAMPLE_RATE_HZ,
            if_bw_min_hz=100_000,
            if_bw_max_hz=8_000_000,
        )


def _parse_device_index(device: Optional[str]) -> int:
    return int(device) if (device and device.isdigit()) else 0


def open_sdr(
    backend: str = "auto",
    device: Optional[str] = None,
    sample_rate: int = 960_000,
    center_freq: int = 100_000_000,
) -> BaseSDRDevice:
    """Open an RTL-SDR device using the requested or auto-detected backend."""
    backend = backend.lower()
    errors: list[str] = []

    if backend == "v4l2":
        candidates: list[BaseSDRDevice] = [V4L2SDRDevice(device)]
    elif backend == "rtlsdr":
        candidates = [LibRTLSDRDevice(_parse_device_index(device))]
    elif backend == "auto":
        candidates = []
        # Prefer librtlsdr (full Blog V4 / R828D / manual RF gain / 0.5-1766 MHz support)
        if LibRTLSDRDevice.is_available():
            candidates.append(LibRTLSDRDevice(_parse_device_index(device)))
        if V4L2SDRDevice.is_available(device):
            candidates.append(V4L2SDRDevice(device))
        if not candidates:
            raise SDRDeviceError(
                "No RTL-SDR device found.\n"
                "Check `lsusb` for Realtek RTL2838 and ensure /dev/swradio0 or librtlsdr is available."
            )
    else:
        raise SDRDeviceError(f"Unknown backend: {backend!r} (use auto, v4l2, or rtlsdr)")

    for dev in candidates:
        try:
            dev.sample_rate_hz = int(sample_rate)
            dev.center_freq_hz = int(center_freq)
            dev.open()
            return dev
        except Exception as exc:
            errors.append(f"{type(dev).__name__}: {exc}")
            try:
                dev.close()
            except Exception:
                pass

    raise SDRDeviceError("Failed to open RTL-SDR:\n  " + "\n  ".join(errors))
