#!/bin/bash
# 5C claude-code 9-cell run at max effort.

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$REPO"

export CC_HARD_CAP_S=7200

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
unset PAPER_CC_EFFORT
unset PAPER_REASONING_EFFORT
export CLAUDE_CODE_SESSION_ID="${CLAUDE_CODE_SESSION_ID:-}"
export CLAUDECODE="${CLAUDECODE:-1}"
export PAPER_CC_BIN="${PAPER_CC_BIN:-claude}"
echo "[cc-max] effort=max (default)  proxy=unset  CC_SID_set=$([ -n "$CLAUDE_CODE_SESSION_ID" ] && echo yes || echo NO)  cc_bin=$PAPER_CC_BIN"

ok=$(python3 -c "
import subprocess, json, os
cc = os.environ.get('PAPER_CC_BIN', 'claude')
r = subprocess.run([cc,'--print','--output-format','json','--model','opus','--effort','max','say ok'],
    capture_output=True, text=True, timeout=30)
try:
    d = json.loads(r.stdout)
    print(1 if d.get('result','').strip().lower().startswith('ok') and not d.get('is_error') else 0)
except: print(0)
")
echo "[cc-max] pre-flight: $ok/1"
if [ "$ok" != "1" ]; then
  echo "[cc-max] ❌ cc auth not healthy"; exit 1
fi

PYTHON=$(which python3)
WRAPPER="$REPO/experiments/_launchers/run_one_5c_cell.py"

declare -a CELLS=(
  "claude-code T-BIO-01 1"
  "claude-code T-BIO-01 2"
  "claude-code T-BIO-01 3"
  "claude-code T-BIO-06 1"
  "claude-code T-BIO-06 2"
  "claude-code T-BIO-06 3"
  "claude-code T-BIO-07 1"
  "claude-code T-BIO-07 2"
  "claude-code T-BIO-07 3"
)

SEM_LIMIT=2
for spec in "${CELLS[@]}"; do
  read -r bl task rep <<< "$spec"
  while [ $(jobs -r | wc -l) -ge "$SEM_LIMIT" ]; do
    sleep 5
  done
  echo "[cc-max $(date +%H:%M:%S)] START $bl $task R$rep"
  PYTHONPATH="$REPO" "$PYTHON" "$WRAPPER" "$bl" "$task" "$rep" &
done

wait
echo "[cc-max $(date +%H:%M:%S)] ALL 9 cc cells finished"
