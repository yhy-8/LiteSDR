"""Minimal zero-dependency HTTP API CLI bridge for LiteSDR (Agent-first, JSON-native).

Single source of truth: LiteSDR's HTTP JSON API is shared identically by the Web UI
and external Agents. Instead of mirroring Web UI menus into hundreds of parallel CLI
subcommands, this module exposes three ultra-thin commands with automatic `.litesdr.lock`
port discovery and compact JSON output:

  ./LiteSDR.sh schema                                  # Discover all endpoints, fields & enums in 1 call
  ./LiteSDR.sh status                                  # Compact runtime state + local data paths
  ./LiteSDR.sh call [GET|POST] <path> [k=v ...]        # Invoke any API endpoint directly
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

from .instance_lock import DEFAULT_API_URL, resolve_default_api_url

CLI_COMMAND_NAMES = ("schema", "status", "call")
_DIRECT_OPENER = build_opener(ProxyHandler({}))

_LONG_OP_PATHS = (
    "/api/scan",
    "/api/sentinel/preview",
    "/api/recordings/redemod",
    "/api/recording/action",
)


class CLIError(RuntimeError):
    """Structured CLI error carrying optional HTTP status & JSON payload."""

    def __init__(self, message: str, *, status: Optional[int] = None, payload: Any = None) -> None:
        super().__init__(message)
        self.status = status
        self.payload = payload


def _reject_json_const(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {token}")


def parse_cli_value(raw: str) -> Any:
    """Parse a `key=value` token as JSON literal when valid (bool/null/number/list/dict), else str."""
    s = raw.strip()
    low = s.lower()
    if low in ("null", "none"):
        return None
    if low in ("true", "false"):
        return low == "true"
    try:
        return json.loads(s, parse_constant=_reject_json_const)
    except Exception:
        return raw


def _dump_json(data: Any, *, pretty: bool = False) -> str:
    if pretty:
        return json.dumps(data, ensure_ascii=False, indent=2)
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


class LiteSDRClient:
    """Zero-dependency HTTP JSON client for a running LiteSDR daemon."""

    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    def request(
        self,
        method: str,
        path: str,
        payload: Any = None,
        *,
        timeout: Optional[float] = None,
    ) -> Any:
        rel = path if path.startswith("/") else f"/{path}"
        url = f"{self.base_url}{rel}"
        body: Optional[bytes] = None
        headers = {"Accept": "application/json"}
        if method.upper() == "POST":
            body = json.dumps({} if payload is None else payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"

        req = Request(url, data=body, headers=headers, method=method.upper())
        eff_timeout = self.timeout if timeout is None else float(timeout)
        try:
            with _DIRECT_OPENER.open(req, timeout=eff_timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
                err_payload = json.loads(err_body)
            except Exception:
                err_payload = {"error": err_body or str(exc), "status": exc.code}
            msg = err_payload.get("error") if isinstance(err_payload, dict) else None
            raise CLIError(msg or f"HTTP {exc.code}: {exc.reason}", status=exc.code, payload=err_payload) from None
        except URLError as exc:
            reason = getattr(exc, "reason", exc)
            raise CLIError(
                f"无法连接到 LiteSDR 服务 ({self.base_url}): {reason}"
                "（请确认 ./LiteSDR.sh 已启动，或通过 --url / LITESDR_URL 指定地址）"
            ) from None
        except TimeoutError:
            raise CLIError(f"请求超时 ({eff_timeout:.0f}s): {method.upper()} {rel}") from None

    def get(self, path: str, *, timeout: Optional[float] = None) -> Any:
        return self.request("GET", path, timeout=timeout)

    def post(self, path: str, payload: Optional[dict[str, Any]] = None, *, timeout: Optional[float] = None) -> Any:
        return self.request("POST", path, payload or {}, timeout=timeout)


def extract_leading_client_args(argv: list[str]) -> tuple[dict[str, Any], list[str]]:
    """Peel leading `--url`, `--timeout`, `--pretty`, `--json` flags before a subcommand."""
    opts: dict[str, Any] = {}
    i, n = 0, len(argv)
    while i < n:
        tok = argv[i]
        if tok in ("--json", "--pretty"):
            opts[tok[2:]] = True
            i += 1
        elif tok in ("--url", "--timeout") and i + 1 < n:
            opts[tok[2:]] = argv[i + 1]
            i += 2
        elif tok.startswith(("--url=", "--timeout=")):
            k, v = tok[2:].split("=", 1)
            opts[k] = v
            i += 1
        else:
            break
    return opts, argv[i:]


def _make_client_parent() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--url", default=argparse.SUPPRESS, help=f"LiteSDR 服务地址 (默认自动发现或 {DEFAULT_API_URL})")
    p.add_argument("--timeout", type=float, default=argparse.SUPPRESS, help="HTTP 请求超时秒数")
    p.add_argument("--pretty", action="store_true", default=argparse.SUPPRESS, help="缩进格式化 JSON 输出（默认紧凑省 Token）")
    p.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="JSON 输出（默认已是 JSON，保留兼容）")
    return p


def _resolve_opts(
    args: argparse.Namespace,
    leading: dict[str, Any],
    *,
    default_timeout: float = 30.0,
) -> tuple[LiteSDRClient, bool]:
    url = getattr(args, "url", leading.get("url")) or resolve_default_api_url()
    pretty = bool(getattr(args, "pretty", leading.get("pretty", False)))
    timeout = float(getattr(args, "timeout", leading.get("timeout", default_timeout)))
    return LiteSDRClient(str(url), timeout=timeout), pretty


def _cmd_schema(args: argparse.Namespace, leading: dict[str, Any]) -> int:
    client, pretty = _resolve_opts(args, leading)
    print(_dump_json(client.get("/api/schema"), pretty=pretty))
    return 0


def _cmd_status(args: argparse.Namespace, leading: dict[str, Any]) -> int:
    client, pretty = _resolve_opts(args, leading)
    path = "/api/state" if args.full else "/api/state?compact=1"
    print(_dump_json(client.get(path), pretty=pretty))
    return 0


def _cmd_call(args: argparse.Namespace, leading: dict[str, Any]) -> int:
    tokens = list(args.tokens)
    if not tokens:
        raise CLIError("缺少请求路径，例如: ./LiteSDR.sh call GET /api/state compact=1 或 ./LiteSDR.sh call POST /api/tune text=433.92M")

    first_u = tokens[0].upper()
    if first_u in ("GET", "POST"):
        if len(tokens) < 2:
            raise CLIError(f"缺少 API 路径: ./LiteSDR.sh call {first_u} <path>")
        method = first_u
        path = tokens[1]
        kv_tokens = tokens[2:]
    elif tokens[0].startswith("/"):
        path = tokens[0]
        kv_tokens = tokens[1:]
        method = "POST" if (kv_tokens or args.data is not None) else "GET"
    else:
        raise CLIError(f"首个参数应为 GET/POST 或 /api/... 路径，收到: {tokens[0]!r}")

    payload: Any = None
    if args.data is not None:
        try:
            payload = json.loads(args.data)
        except json.JSONDecodeError as exc:
            raise CLIError(f"--data 不是合法 JSON: {exc}") from None

    if method == "GET":
        if payload is not None:
            raise CLIError("GET 请求不支持 --data，请改用 key=val 查询参数或 POST")
        if kv_tokens:
            q_pairs: list[tuple[str, str]] = []
            for item in kv_tokens:
                if "=" not in item:
                    raise CLIError(f"查询参数格式应为 key=val，收到: {item!r}")
                k, v = item.split("=", 1)
                q_pairs.append((k.strip(), v))
            sep = "&" if "?" in path else "?"
            path = f"{path}{sep}{urlencode(q_pairs)}"
    else:
        if kv_tokens:
            if payload is None:
                payload = {}
            elif not isinstance(payload, dict):
                raise CLIError("--data 为非对象 JSON 时不能混用 key=val 参数")
            for item in kv_tokens:
                if "=" not in item:
                    raise CLIError(f"POST 参数格式应为 key=val，收到: {item!r}")
                k, v = item.split("=", 1)
                k = k.strip()
                if not k:
                    raise CLIError(f"无效参数键: {item!r}")
                payload[k] = parse_cli_value(v)

    base_path = path.split("?", 1)[0]
    default_to = 120.0 if any(base_path.startswith(p) for p in _LONG_OP_PATHS) else 30.0
    client, pretty = _resolve_opts(args, leading, default_timeout=default_to)
    res = client.request(method, path, payload=payload)
    print(_dump_json(res, pretty=pretty))
    return 0


def build_cli_parsers() -> dict[str, argparse.ArgumentParser]:
    """Build minimal pure-CLI control parsers keyed by command name."""
    common = _make_client_parent()
    parsers: dict[str, argparse.ArgumentParser] = {}

    def _new(name: str, desc: str, func: Callable[[argparse.Namespace, dict[str, Any]], int]) -> argparse.ArgumentParser:
        p = argparse.ArgumentParser(prog=f"LiteSDR {name}", description=desc, parents=[common])
        p.set_defaults(_cli_func=func)
        parsers[name] = p
        return p

    _new("schema", "一次获取全部可用 HTTP API 端点、参数与枚举契约（Agent 首选入口）", _cmd_schema)

    p_status = _new("status", "获取运行中服务的紧凑实时状态与数据目录路径 (JSON)", _cmd_status)
    p_status.add_argument("--full", action="store_true", help="包含完整静态频段标尺与预设")

    p_call = _new("call", "直接调用任意 LiteSDR HTTP API（自动发现本机端口，默认输出紧凑 JSON）", _cmd_call)
    p_call.add_argument("tokens", nargs="+", help="[GET|POST] <path> [key=val ...]")
    p_call.add_argument("--data", default=None, help="原始 JSON 请求体（用于 POST）")

    return parsers


def run_cli_subcommand(
    cmd: str,
    cmd_argv: list[str],
    leading_opts: dict[str, Any],
    parsers: dict[str, argparse.ArgumentParser],
) -> int:
    """Parse and execute a thin CLI control command with JSON error reporting."""
    args = parsers[cmd].parse_args(cmd_argv)
    pretty = bool(getattr(args, "pretty", leading_opts.get("pretty", False)))
    try:
        return int(args._cli_func(args, leading_opts))
    except CLIError as exc:
        err_obj = exc.payload if isinstance(exc.payload, dict) else {"error": str(exc)}
        print(_dump_json(err_obj, pretty=pretty), file=sys.stderr)
        return 1
    except ValueError as exc:
        print(_dump_json({"error": str(exc)}, pretty=pretty), file=sys.stderr)
        return 1
