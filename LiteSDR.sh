#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Optional local environment override (gitignored, e.g. LITESDR_PYTHON=/path/to/python)
if [[ -f "$DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$DIR/.env"
  set +a
fi

# Normalize Clash socks:// proxy so HuggingFace/httpx downloads work cleanly
# When HTTP(S)_PROXY is already set, prefer it over socks:// (avoids missing socksio)
if [[ -n "${HTTPS_PROXY:-}${https_proxy:-}" ]]; then
  if [[ "${ALL_PROXY:-}" == socks* ]]; then unset ALL_PROXY; fi
  if [[ "${all_proxy:-}" == socks* ]]; then unset all_proxy; fi
else
  if [[ "${ALL_PROXY:-}" == socks://* ]]; then
    export ALL_PROXY="socks5://${ALL_PROXY#socks://}"
  fi
  if [[ "${all_proxy:-}" == socks://* ]]; then
    export all_proxy="socks5://${all_proxy#socks://}"
  fi
fi

# Resolve Python interpreter (LITESDR_PYTHON override -> local venv -> active python3)
if [[ -n "${LITESDR_PYTHON:-}" && -x "$LITESDR_PYTHON" ]]; then
  PY="$LITESDR_PYTHON"
elif [[ -x "$DIR/.venv/bin/python" ]]; then
  PY="$DIR/.venv/bin/python"
elif [[ -x "$DIR/venv/bin/python" ]]; then
  PY="$DIR/venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "未找到 python3 环境，请先安装 Python 3 并安装 requirements.txt 依赖。" >&2
  exit 1
fi

exec env PYTHONPATH="$DIR${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m litesdr "$@"
