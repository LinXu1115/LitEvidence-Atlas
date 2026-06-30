#!/usr/bin/env bash
# ============================================================
#  litkb · 本地启动器(macOS / Linux)
#  无 Docker / 无 Postgres / 无 GROBID —— 默认 SQLite,853 用 MinerU 云端 API。
#  做的事:建虚拟环境 → 装依赖 → 建库(SQLite)→ 启动 Web 服务 → 打开浏览器。
# ============================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP="$ROOT/LibKb-main"
VENV="$APP/.venv"
cd "$APP"
export PYTHONUTF8=1

# 1) 选一个 Python 3.11+
pick_python() {
  for exe in python3.13 python3.12 python3.11 python3 python; do
    if command -v "$exe" >/dev/null 2>&1; then
      if "$exe" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] >= (3,11) else 1)' >/dev/null 2>&1; then
        echo "$exe"; return 0
      fi
    fi
  done
  return 1
}

if [ ! -x "$VENV/bin/python" ]; then
  BASE_PY="$(pick_python || true)"
  if [ -z "${BASE_PY:-}" ]; then
    echo "找不到 Python 3.11+。请先安装(macOS: brew install python;Linux: 用系统包管理器),然后重跑本脚本。" >&2
    exit 1
  fi
  echo "正在创建虚拟环境 .venv (用 $BASE_PY)..."
  "$BASE_PY" -m venv "$VENV"
else
  # 已有 .venv:若其 Python 低于 3.11,自动删掉重建。
  if ! "$VENV/bin/python" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] >= (3,11) else 1)' >/dev/null 2>&1; then
    echo "已有的 .venv 低于 Python 3.11,正在删除并重建..."
    rm -rf "$VENV"
    BASE_PY="$(pick_python || true)"
    if [ -z "${BASE_PY:-}" ]; then
      echo "找不到 Python 3.11+。请先安装一个新版本,然后重跑本脚本。" >&2
      exit 1
    fi
    echo "正在用 $BASE_PY 重建虚拟环境 .venv..."
    "$BASE_PY" -m venv "$VENV"
  fi
fi

PY="$VENV/bin/python"

# 2) 装依赖(只装 Web 服务三件套 + 主依赖;不装 mineru / torch / GROBID)
echo "正在安装依赖(首次较慢,请耐心等待)..."
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -e ".[server]"

# 3) 确保有 .env
if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp ".env.example" ".env"
fi

# 4) 数据目录
mkdir -p data data/uploads data/853-runs data/library/originals

# 5) 建库(SQLite,幂等)
echo "正在初始化本地数据库(SQLite)..."
"$PY" -m litkb.cli init

# 6) 启动服务 + 打开浏览器
URL="http://127.0.0.1:8000/ingest.html"
echo ""
echo "litkb 本地版已就绪:$URL"
echo "按 Ctrl+C 可停止服务。数据保存在 LibKb-main/data/litkb.db。"
echo ""
(
  sleep 3
  if command -v open >/dev/null 2>&1; then open "$URL"
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL"
  fi
) >/dev/null 2>&1 &
exec "$PY" -m uvicorn server:app --host 127.0.0.1 --port 8000
