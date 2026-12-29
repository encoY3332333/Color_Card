#!/usr/bin/env bash
# 取色卡 Color Card AI 版：macOS / Linux 一键启动
set -e
cd "$(dirname "$0")"
echo "============================================"
echo "   取色卡 Color Card  AI 版  一键启动"
echo "============================================"

PY=$(command -v python3 || command -v python)
if [ -z "$PY" ]; then
  echo "[错误] 未检测到 python3，请先安装 Python 3.9+"
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "[1/3] 创建虚拟环境 .venv ..."
  "$PY" -m venv .venv
  echo "[2/3] 升级 pip ..."
  .venv/bin/python -m pip install -q --upgrade pip
  echo "[3/3] 安装依赖（约 100MB，首次较慢）..."
  .venv/bin/python -m pip install -r requirements.txt
fi

echo "正在启动取色卡 ..."
exec .venv/bin/python main.py
