#!/usr/bin/env bash
# 用法: ./scripts/package.sh <窗口号>   例: ./scripts/package.sh 3
# 基线为架构文档 13.4 原文;经确认的补强:
#   1) 打包前检查 HEAD 是否已打 w<N>(或返工 tag w<N>.x),未打则显式警告;
#   2) verify-report.txt 明确保留在 zip 内(10.4 回传协议),仅被 .gitignore 排除、不被 zip 排除。
set -euo pipefail
N=${1:?用法: package.sh <窗口号>}
NAME="litkb-w${N}-$(date +%Y%m%d).zip"

# 补强 1:tag 自检
if ! git tag --points-at HEAD | grep -qE "^w${N}(\.[0-9]+)?$"; then
  echo "警告: HEAD 未打 tag w${N} —— 交付前应先 git commit 汇总提交并 git tag w${N}(见 13.2)" >&2
fi

git add -A && git status --short            # 提醒:打包前应已 commit + tag
zip -r "$NAME" . \
  -x "*.venv/*" -x "*venv/*" -x "*__pycache__*" -x "*.pyc" \
  -x "data/*" -x "*.pdf" -x "*.db" -x "*.sqlite*" \
  -x ".env" -x "*.pytest_cache*" -x "*node_modules*" -x "*.zip" \
  -x "*.ruff_cache*" -x "*.egg-info*"
echo "==> $NAME ($(du -h "$NAME" | cut -f1))"
