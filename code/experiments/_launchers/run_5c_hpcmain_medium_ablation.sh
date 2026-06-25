#!/bin/bash
# 5C hpc-main medium-effort control experiment (3 tasks x 3 reps = 9 cells)

set -uo pipefail
REPO=/home/agent/paper_repo
cd "$REPO"

export OPENAI_API_BASE_URL=$(grep "^OPENAI_API_BASE_URL" "$REPO/hpc-agent-fork/Backend/agent-api/.env" | head -1 | cut -d= -f2 | tr -d ' "')
export OPENAI_API_KEY=$(grep "^OPENAI_API_KEY" "$REPO/hpc-agent-fork/Backend/agent-api/.env" | cut -d= -f2 | tr -d ' "')
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export PAPER_REASONING_EFFORT=medium
unset PAPER_CC_EFFORT
echo "[hpcmain-medium] endpoint=$OPENAI_API_BASE_URL  effort=medium (ablation)"


export PAPER_RUNS_DIR="$REPO/data/runs_5c_tbio_hpcmain_medium/"
mkdir -p "$PAPER_RUNS_DIR"
echo "[hpcmain-medium] runs_dir=$PAPER_RUNS_DIR (separate, will not touch xhigh data)"


echo "[hpcmain-medium] checking if fork container has PAPER_REASONING_EFFORT..."
fork_effort=$(docker exec hpc-agent-paper-agent-api sh -c 'echo ${PAPER_REASONING_EFFORT:-NOT_SET}' 2>/dev/null)
echo "[hpcmain-medium] fork PAPER_REASONING_EFFORT = $fork_effort"
if [ "$fork_effort" != "medium" ]; then
  echo "[hpcmain-medium] fork container has no medium env. Need to change .env via docker compose + restart so the fork uses medium."
  echo "[hpcmain-medium]    Before running, confirm: cd hpc-agent-fork && echo 'PAPER_REASONING_EFFORT=medium' >> Backend/agent-api/.env && docker compose restart agent-api"
  echo "[hpcmain-medium] Aborting now to avoid producing invalid data (fork uses xhigh, not medium)"
  exit 1
fi

PYTHON=$(which python3)
WRAPPER="$REPO/experiments/_launchers/run_one_5c_cell.py"

declare -a CELLS=(
  "hpc-main T-BIO-01 1"
  "hpc-main T-BIO-01 2"
  "hpc-main T-BIO-01 3"
  "hpc-main T-BIO-06 1"
  "hpc-main T-BIO-06 2"
  "hpc-main T-BIO-06 3"
  "hpc-main T-BIO-07 1"
  "hpc-main T-BIO-07 2"
  "hpc-main T-BIO-07 3"
)

SEM_LIMIT=2
for spec in "${CELLS[@]}"; do
  read -r bl task rep <<< "$spec"
  while [ $(jobs -r | wc -l) -ge "$SEM_LIMIT" ]; do
    sleep 5
  done
  echo "[hpcmain-medium $(date +%H:%M:%S)] START $bl $task R$rep"
  PYTHONPATH="$REPO" "$PYTHON" "$WRAPPER" "$bl" "$task" "$rep" &
done

wait
echo "[hpcmain-medium $(date +%H:%M:%S)] ALL 9 cells finished"
