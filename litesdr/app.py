#!/usr/bin/env python3
"""LiteSDR — 轻量级 Linux RTL-SDR 工作台.

Usage:
  ./LiteSDR.sh [服务启动参数]          # 启动 Web + HTTP API 服务（纯网页音频，未插设备也可离线启动）
  ./LiteSDR.sh info                    # 查看 RTL-SDR 硬件与驱动状态
  ./LiteSDR.sh <子命令> [参数...]      # 纯 CLI 远程/本机控制运行中的 LiteSDR 服务（零重依赖，毫秒启动）
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import webbrowser

from . import PROJECT_ROOT
from .bookmarks import format_frequency
from .cli import (
    CLIError,
    LiteSDRClient,
    build_cli_parsers,
    extract_leading_client_args,
    run_cli_subcommand,
)
from .instance_lock import InstanceLock, discover_running_instance, resolve_default_api_url


def _print_missing_dep_error(exc: ModuleNotFoundError) -> int:
    print(
        f"当前 Python ({sys.executable}) 缺少依赖 {exc.name}，请先执行: "
        f'{sys.executable} -m pip install -r "{os.path.join(PROJECT_ROOT, "requirements.txt")}"\n'
        "（也可在 .env 中设置 LITESDR_PYTHON=/path/to/python 指定虚拟/Conda 环境）",
        file=sys.stderr,
    )
    return 1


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


def _emit_device_info(dev: dict, sample_rate_hz: int, *, source: str, as_json: bool) -> None:
    if as_json:
        print(
            json.dumps(
                {"source": source, "sample_rate_hz": int(sample_rate_hz), "device": dev},
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    gains = dev.get("available_gains_db") or []
    header = "RTL-SDR 设备信息 (来自运行中的 LiteSDR 服务):" if source == "daemon" else "RTL-SDR 设备信息:"
    print(header)
    print(f"  驱动后端 : {dev['backend']}")
    print(f"  设备名称 : {dev['name']}")
    print(f"  调谐芯片 : {dev['tuner']}")
    print(f"  频率范围 : {dev['freq_min_hz'] / 1e6:.2f} MHz ~ {dev['freq_max_hz'] / 1e6:.2f} MHz")
    print(f"  当前采样 : {int(sample_rate_hz) / 1e6:.3f} MHz")
    print(
        f"  手动增益 : {'支持 (' + str(len(gains)) + ' 档)' if dev.get('supports_manual_gain') else '由内核硬件 AGC 自动控制'}"
    )
    print(f"  中频带宽 : {'支持手动调节' if dev.get('supports_bandwidth') else '自动'}")


def _query_daemon_device_info(api_url: str, timeout: float) -> tuple[dict, int] | None:
    st = LiteSDRClient(str(api_url), timeout=timeout).get("/api/state?compact=1")
    if st.get("device_connected") and st.get("device"):
        return st["device"], int(st.get("sample_rate_hz", 0))
    return None


def _cmd_info(args: argparse.Namespace, leading_opts: dict | None = None) -> int:
    opts = leading_opts or {}
    as_json = bool(getattr(args, "json", opts.get("json", False)))
    explicit_url = getattr(args, "url", opts.get("url")) or os.environ.get("LITESDR_URL")
    timeout = float(getattr(args, "timeout", opts.get("timeout", 3.0)))
    want_direct = bool(args.device is not None or args.backend != "auto")

    def _emit_err(msg: str) -> int:
        if as_json:
            print(json.dumps({"error": msg}, ensure_ascii=False, indent=2), file=sys.stderr)
        else:
            print(f"错误: {msg}", file=sys.stderr)
        return 1

    # 1. Explicit --url / LITESDR_URL (remote or specified daemon): query HTTP directly without touching local USB or numpy.
    if explicit_url and not want_direct:
        try:
            res = _query_daemon_device_info(str(explicit_url), timeout)
        except CLIError as exc:
            return _emit_err(str(exc))
        if res is None:
            return _emit_err(f"LiteSDR 服务 ({explicit_url}) 当前未连接 SDR 设备")
        _emit_device_info(res[0], res[1], source="daemon", as_json=as_json)
        return 0

    # 2. Local daemon already running: query its HTTP API first (avoids numpy startup & USB contention).
    running = None if want_direct else discover_running_instance()
    if running and running.get("url"):
        try:
            res = _query_daemon_device_info(str(running["url"]), timeout)
            if res is not None:
                _emit_device_info(res[0], res[1], source="daemon", as_json=as_json)
                return 0
        except CLIError:
            pass

    # 3. Direct USB hardware probe (lazy-imports numpy/sdr_device only when needed).
    try:
        from .sdr_device import SDRDeviceError, open_sdr
    except ModuleNotFoundError as exc:
        return _print_missing_dep_error(exc)

    try:
        dev = open_sdr(backend=args.backend, device=args.device, sample_rate=args.rate)
    except SDRDeviceError as exc:
        # Fallback to default local URL if an unlocked daemon owns USB.
        fallback_url = resolve_default_api_url()
        try:
            res = _query_daemon_device_info(fallback_url, timeout)
            if res is not None:
                _emit_device_info(res[0], res[1], source="daemon", as_json=as_json)
                return 0
        except CLIError:
            pass
        return _emit_err(str(exc))
    try:
        info = dev.get_info()
        dev_dict = {
            "backend": info.backend,
            "name": info.device_name,
            "tuner": info.tuner_name,
            "freq_min_hz": info.freq_min_hz,
            "freq_max_hz": info.freq_max_hz,
            "supports_manual_gain": info.supports_manual_gain,
            "supports_bandwidth": info.supports_bandwidth,
            "available_gains_db": info.available_gains_db,
        }
        _emit_device_info(dev_dict, info.sample_rate_hz, source="direct", as_json=as_json)
    finally:
        dev.close()
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    inst_lock = InstanceLock()
    acquired, existing = inst_lock.acquire()
    if not acquired:
        pid_txt = f"PID {existing['pid']}" if (existing and existing.get("pid")) else "另一个进程"
        existing_url = str(existing.get("url", "")) if existing else ""
        loc = f", {existing_url}" if existing_url else ""
        if not args.no_browser and existing_url:
            print(f"LiteSDR 服务已在运行 ({pid_txt}{loc})，正在打开现有控制面板；命令行控制请使用 ./LiteSDR.sh status 或 ./LiteSDR.sh schema。")
            _open_browser_quietly(existing_url)
            return 0
        print(
            f"错误: LiteSDR 服务已在运行 ({pid_txt}{loc})，禁止重复启动；请使用 ./LiteSDR.sh status / schema / call 控制。",
            file=sys.stderr,
        )
        return 1

    # Lazy import heavy DSP/HTTP modules only when launching the server daemon.
    try:
        from .radio_engine import RadioEngine
        from .sdr_device import SDRDeviceError
        from .web_server import start_web_server
    except ModuleNotFoundError as exc:
        inst_lock.release()
        return _print_missing_dep_error(exc)

    engine = RadioEngine(
        backend=args.backend,
        device=args.device,
        sample_rate_hz=args.rate,
        persist_settings=True,
        autostart_sentinel=bool(args.autostart_sentinel),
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
        sent_running = bool((st0.get("sentinel") or {}).get("running"))

        srv, actual_port = start_web_server(engine, host=args.host, port=args.port)
        client_url = inst_lock.publish(args.host, actual_port)
        bind_url = f"http://{args.host}:{actual_port}"
        print("LiteSDR 已启动！")
        if connected and dev is not None:
            print(f"  设备   : {dev['name']} ({dev['backend']})")
            print(f"  初始台 : {format_frequency(cur_freq_hz)} [{cur_mode}] | 采样率 {cur_sr/1e6:.2f} MHz")
        else:
            print("  设备   : 未检测到 SDR 硬件（离线模式启动，插入设备后自动重连或调用 POST /api/hardware/reconnect）")
        print("  音频   : 纯 Web Audio 实时流 (/api/audio/stream, 48 kHz s16le，无需本机声卡)")
        if args.autostart_sentinel:
            if sent_running:
                print("  循环监听: 已自动启动")
            elif st0.get("error"):
                print(f"  循环监听: 未能自动启动 ({st0['error']})")
            elif not connected:
                print("  循环监听: 等待 SDR 上线后自动启动")
        if bind_url != client_url:
            print(f"  控制面板: {bind_url} (本机访问 {client_url})")
        else:
            print(f"  控制面板: {client_url}")
        print("按 Ctrl+C 停止服务并退出。")
        if not args.no_browser:
            browser_timer = threading.Timer(0.4, _open_browser_quietly, args=(client_url,))
            browser_timer.daemon = True
            browser_timer.start()
        while not stop_evt.is_set():
            stop_evt.wait(0.3)
    finally:
        if browser_timer is not None:
            browser_timer.cancel()
        # Close active SSE & Web Audio streams first so HTTP handler threads exit cleanly before shutdown.
        engine.stop()
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        inst_lock.release()
        if started:
            print("已安全关闭 LiteSDR。")
    return 0


def _add_device_args(p: argparse.ArgumentParser, rate_default: int | None = 2_400_000) -> None:
    p.add_argument("-r", "--rate", type=int, default=rate_default, help="IQ 采样率 Hz (默认恢复上次保存，出厂 2400000)")
    p.add_argument("--backend", default="auto", choices=("auto", "v4l2", "rtlsdr"), help="驱动后端 (默认 auto)")
    p.add_argument("--device", default=None, help="设备路径 (/dev/swradio0) 或编号 (0)")


_MAIN_EPILOG = """控制子命令（零重依赖毫秒启动，自动发现本机运行端口，默认输出紧凑 JSON；均支持 --url / LITESDR_URL / --pretty）:
  ./LiteSDR.sh info [--json]                      查看 RTL-SDR 硬件与驱动状态（服务占用时自动转查服务）
  ./LiteSDR.sh schema                             一次获取全部 HTTP API 端点、参数与合法枚举（Agent 入口）
  ./LiteSDR.sh status [--full]                    查看运行中服务的实时状态、配置与本地数据目录路径
  ./LiteSDR.sh call [GET|POST] <path> [k=v ...]   直接调用任意 HTTP API（GET 拼查询串，POST 组 JSON 体，支持 --data）

示例:
  ./LiteSDR.sh schema
  ./LiteSDR.sh status
  ./LiteSDR.sh call POST /api/tune text=433.92M mode=NFM bandwidth_hz=25000
  ./LiteSDR.sh call POST /api/sentinel/control action=set_bands enable='["ism433","70cm"]'
  ./LiteSDR.sh call GET /api/sentinel/events limit=20 compact=1
"""


def build_parsers() -> tuple[argparse.ArgumentParser, dict[str, argparse.ArgumentParser], dict[str, argparse.ArgumentParser]]:
    main_p = argparse.ArgumentParser(
        prog="LiteSDR",
        description="LiteSDR — 轻量级 Linux RTL-SDR 工作台（服务端 + 完整 CLI 控制）",
        epilog=_MAIN_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_device_args(main_p, rate_default=None)
    main_p.add_argument("--host", default="127.0.0.1", help="Web/API 监听地址 (默认 127.0.0.1)")
    main_p.add_argument("--port", type=int, default=8080, help="Web/API 端口 (默认 8080)")
    main_p.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    main_p.add_argument("--autostart-sentinel", action="store_true", help="启动后自动进入后台循环监听")

    p_info = argparse.ArgumentParser(prog="LiteSDR info", description="查看已连接的 RTL-SDR 硬件与驱动状态")
    _add_device_args(p_info)
    p_info.add_argument("--url", default=argparse.SUPPRESS, help="服务占用 USB 时回退查询的 LiteSDR 地址")
    p_info.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="以 JSON 格式输出设备信息")
    p_info.add_argument("--timeout", type=float, default=argparse.SUPPRESS, help="HTTP 回退查询超时秒数")
    p_info.set_defaults(func=_cmd_info)

    cli_ps = build_cli_parsers()
    return main_p, {"info": p_info}, cli_ps


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    main_p, local_ps, cli_ps = build_parsers()

    leading_opts, rest_argv = extract_leading_client_args(raw_argv)
    if rest_argv and rest_argv[0] in local_ps:
        args = local_ps[rest_argv[0]].parse_args(rest_argv[1:])
        return args.func(args, leading_opts)
    if rest_argv and rest_argv[0] in cli_ps:
        return run_cli_subcommand(rest_argv[0], rest_argv[1:], leading_opts, cli_ps)

    args = main_p.parse_args(raw_argv)
    return _cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
