#!/usr/bin/env python3
"""LiteSDR — 轻量级 Linux RTL-SDR 工作台.

Usage:
  ./LiteSDR        # 启动 Web 控制面板（未插设备也可离线启动）
  ./LiteSDR info   # 查看已连接的 RTL-SDR 硬件与驱动状态
"""

from __future__ import annotations

import argparse
import shutil
import signal
import subprocess
import sys
import threading
import webbrowser

from bookmarks import format_frequency
from radio_engine import RadioEngine
from sdr_device import SDRDeviceError, open_sdr
from web_server import start_web_server


def _open_browser_quietly(url: str) -> None:
    """Open the Web UI without letting Snap/Chromium/Firefox dump stderr noise into LiteSDR's console."""
    xdg = shutil.which("xdg-open")
    if xdg:
        try:
            subprocess.Popen(
                [xdg, url],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return
        except OSError:
            pass
    try:
        webbrowser.open(url)
    except Exception:
        pass


def _cmd_info(args: argparse.Namespace) -> int:
    try:
        dev = open_sdr(backend=args.backend, device=args.device, sample_rate=args.rate)
    except SDRDeviceError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    try:
        info = dev.get_info()
        print("RTL-SDR 设备信息:")
        print(f"  驱动后端 : {info.backend}")
        print(f"  设备名称 : {info.device_name}")
        print(f"  调谐芯片 : {info.tuner_name}")
        print(f"  频率范围 : {info.freq_min_hz / 1e6:.2f} MHz ~ {info.freq_max_hz / 1e6:.2f} MHz")
        print(f"  当前采样 : {info.sample_rate_hz / 1e6:.3f} MHz")
        print(
            f"  手动增益 : {'支持 (' + str(len(info.available_gains_db)) + ' 档)' if info.supports_manual_gain else '由内核硬件 AGC 自动控制'}"
        )
        print(f"  中频带宽 : {'支持手动调节' if info.supports_bandwidth else '自动'}")
    finally:
        dev.close()
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    engine = RadioEngine(
        backend=args.backend,
        device=args.device,
        sample_rate_hz=args.rate,
        enable_audio=True,
        require_web_client=True,
        persist_settings=True,
    )

    stop_evt = threading.Event()

    def _on_sig(_signum, _frame):
        stop_evt.set()

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    srv = None
    browser_timer: threading.Timer | None = None
    started = False
    try:
        try:
            connected = engine.start(allow_no_device=True)
            started = True
        except SDRDeviceError as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 1

        st0 = engine.get_state()
        dev = st0.get("device")
        cur_freq_hz = int(st0["tuned_hz"])
        cur_mode = str(st0["mode"])
        cur_sr = int(st0["sample_rate_hz"])
        audio_backend = str(st0["audio_backend"])

        srv, actual_port = start_web_server(engine, host=args.host, port=args.port)
        url = f"http://{args.host}:{actual_port}"
        print("LiteSDR 已启动！")
        if connected and dev is not None:
            print(f"  设备   : {dev['name']} ({dev['backend']})")
            print(f"  初始台 : {format_frequency(cur_freq_hz)} [{cur_mode}] | 采样率 {cur_sr/1e6:.2f} MHz")
            print(f"  音频   : {audio_backend} (随网页开启及当前页面自动发声/静音)")
        else:
            print("  设备   : 未检测到 SDR 硬件（离线模式启动，插入设备后可在网页顶部点击「重连」）")
        print(f"  控制面板: {url}")
        print("按 Ctrl+C 停止服务并退出。")
        if not args.no_browser:
            browser_timer = threading.Timer(0.4, _open_browser_quietly, args=(url,))
            browser_timer.daemon = True
            browser_timer.start()
        while not stop_evt.is_set():
            stop_evt.wait(0.3)
    finally:
        if browser_timer is not None:
            browser_timer.cancel()
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        engine.stop()
        if started:
            print("已安全关闭 LiteSDR。")
    return 0


def _add_device_args(p: argparse.ArgumentParser, rate_default: int | None = 2_400_000) -> None:
    p.add_argument("-r", "--rate", type=int, default=rate_default, help="IQ 采样率 Hz (默认恢复上次保存，出厂 2400000)")
    p.add_argument("--backend", default="auto", choices=("auto", "v4l2", "rtlsdr"), help="驱动后端 (默认 auto)")
    p.add_argument("--device", default=None, help="设备路径 (/dev/swradio0) 或编号 (0)")


def build_parsers() -> tuple[argparse.ArgumentParser, dict[str, argparse.ArgumentParser]]:
    main_p = argparse.ArgumentParser(
        prog="LiteSDR",
        description="LiteSDR — 轻量级 Linux RTL-SDR 工作台",
        epilog="子命令:\n  LiteSDR info    查看已连接的 RTL-SDR 硬件与驱动状态\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_device_args(main_p, rate_default=None)
    main_p.add_argument("--host", default="127.0.0.1", help="Web 监听地址 (默认 127.0.0.1)")
    main_p.add_argument("--port", type=int, default=8080, help="Web 端口 (默认 8080)")
    main_p.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")

    p_info = argparse.ArgumentParser(prog="LiteSDR info", description="查看已连接的 RTL-SDR 硬件与驱动状态")
    _add_device_args(p_info)
    p_info.set_defaults(func=_cmd_info)

    return main_p, {"info": p_info}


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    main_p, sub_ps = build_parsers()
    if raw_argv and raw_argv[0] in sub_ps:
        args = sub_ps[raw_argv[0]].parse_args(raw_argv[1:])
        return args.func(args)
    args = main_p.parse_args(raw_argv)
    return _cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
