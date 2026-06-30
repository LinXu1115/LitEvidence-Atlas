#!/usr/bin/env bash
# 在你的本地机器运行,生成 verify-report.txt(按 10.4 回传协议,随下一窗口的 zip 一起带回)。
# 设计:任何一步失败都不中断,全部记录,最后给出 PASS/FAIL 汇总;脚本退出码 0=全过,1=有失败。
# 用法: ./scripts/verify.sh
set -uo pipefail

# 解释器统一(W1 verify-report 修复):pip / python3 在 Windows 等环境可能指向
# 不同的 Python,导致"装在 A、测在 B"。所有 Python 步骤统一走同一个解释器,
# 默认 `python`,可用环境变量覆盖,如:PYTHON=python3 ./scripts/verify.sh
PYTHON=${PYTHON:-python}

REPORT="verify-report.txt"
: > "$REPORT"
PASS=0; FAIL=0; SKIP=0

log() { printf '%s\n' "$*" | tee -a "$REPORT"; }
section() { log ""; log "===== $* ====="; }

info_cmd() {
  # 环境信息类命令:失败只记录,不计入 FAIL
  log "\$ $*"
  { "$@" >>"$REPORT" 2>&1; } || log "(不可用)"
}

run_step() {
  # run_step <步骤名> <命令...>
  local name="$1"; shift
  section "$name"
  log "\$ $*"
  if "$@" >>"$REPORT" 2>&1; then
    log "[PASS] $name"; PASS=$((PASS+1))
  else
    local rc=$?
    if [ "$rc" -eq 5 ]; then
      # pytest exit 5 = 该层暂无测试用例(本窗口可能尚未提供 integration 用例)
      log "[SKIP] $name(exit 5:无该层测试用例)"; SKIP=$((SKIP+1))
    else
      log "[FAIL] $name(exit $rc)"; FAIL=$((FAIL+1))
    fi
  fi
}

section "环境信息"
log "时间: $(date '+%Y-%m-%d %H:%M:%S %Z')"
info_cmd uname -a
log "PYTHON=$PYTHON"
info_cmd "$PYTHON" --version
info_cmd "$PYTHON" -m pip --version
info_cmd git --version
info_cmd docker --version
info_cmd docker compose version
section "仓库状态"
info_cmd git log --oneline -5
info_cmd git tag
info_cmd git status --short

run_step "pip install -e .[dev]"        "$PYTHON" -m pip install -e ".[dev]"
run_step "ruff check"                    "$PYTHON" -m ruff check .
run_step "docker compose up -d"          docker compose up -d
run_step "docker compose ps(人工核对 healthy)" docker compose ps
run_step "pytest -m offline"             "$PYTHON" -m pytest -m offline
run_step "pytest -m integration"         "$PYTHON" -m pytest -m integration

section "汇总"
log "PASS=$PASS  FAIL=$FAIL  SKIP=$SKIP"
if [ "$FAIL" -gt 0 ]; then
  log "结论: FAIL —— 请将本文件放入 zip 回传,并把关键报错 traceback 直接粘贴在消息里(10.4)"
  exit 1
fi
log "结论: PASS —— 请将本文件放入 zip 随下一窗口回传"
