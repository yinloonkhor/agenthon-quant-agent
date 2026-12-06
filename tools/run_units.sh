#!/usr/bin/env bash
# Run the agent on practice units in parallel streams, each stream pinned to one API key, and score every unit with
# its own checks (tools/check_unit.ps1). The keys MODEL_TOKEN, MODEL_TOKEN2, MODEL_TOKEN3 come from the competition
# repo's .env and are only set inside the container; this script never reads or prints them.
#
# Usage (Git Bash on Windows):
#   T1_REPO=/d/Playground/track1-coding-public TAG=r1 UNITS="t1-a t1-b ..." bash tools/run_units.sh
#
# Settings (environment):
#   T1_REPO          competition repo with units/ and .env                       (required)
#   TAG, UNITS       run name; space-separated unit names                         (required)
#   AGENT_DIR        agent code mounted at /agent                                 (default: agent_smol)
#   IMAGE            any build of agent_smol, used as the runtime                 (default: t1-smol:dev)
#   KEYS             key numbers to use (1 = MODEL_TOKEN, 2 = ..2, 3 = ..3)        (default: "1 2 3")
#   STREAMS_PER_KEY  parallel units per key; keep total streams <= 6 on 16 GB RAM  (default: 2)
#   RUNS_DIR         where outputs, traces, logs and summary.txt go               (default: runs)
#   MIN_FREE_MB      wait before a unit while C: has less free space; 0 = off     (default: 2560)
#
# Units are dealt round-robin to the keys; streams of one key share a queue, so no unit runs twice. A run stopped by the
# API (429 / 5xx / connection) is paused 60 s and rerun on the next key, at most twice.
set -u
export MSYS_NO_PATHCONV=1
HERE=$(cd "$(dirname "$0")" && pwd); TOP=$(cd "$HERE/.." && pwd)
: "${T1_REPO:?set T1_REPO to the competition repo (the folder with units/ and .env)}"
: "${TAG:?set TAG}"; : "${UNITS:?set UNITS}"
AGENT_DIR=${AGENT_DIR:-$TOP/agent_smol}; IMAGE=${IMAGE:-t1-smol:dev}; KEYS=${KEYS:-1 2 3}
SPK=${STREAMS_PER_KEY:-2}; RUNS=${RUNS_DIR:-$TOP/runs}; MINFREE=${MIN_FREE_MB:-2560}
OUT_ROOT="$RUNS/$TAG"; mkdir -p "$OUT_ROOT"; SUMMARY="$OUT_ROOT/summary.txt"
REPO_M=$(cygpath -m "$T1_REPO"); AGENT_M=$(cygpath -m "$AGENT_DIR"); ROOT_M=$(cygpath -m "$OUT_ROOT")
CRASHES=""; [ -n "${LOCALAPPDATA:-}" ] && CRASHES="$(cygpath -u "$LOCALAPPDATA")/Temp/wsl-crashes"
[ -f "$T1_REPO/.env" ] || { echo "no .env in $T1_REPO"; exit 2; }

disk_guard() {  # WSL writes crash dumps and Docker grows its disk on C:; a full C: hangs Docker
  [ -n "$CRASHES" ] && rm -f "$CRASHES"/*.dmp 2>/dev/null
  [ "$MINFREE" -gt 0 ] || return 0
  for _ in $(seq 1 30); do
    FREE=$(powershell.exe -NoProfile -Command "[math]::Floor((Get-PSDrive C).Free/1MB)" | tr -d '\r')
    [ "${FREE:-0}" -ge "$MINFREE" ] && return 0
    echo "$TAG | $1 waiting: C: has ${FREE} MB free" | tee -a "$SUMMARY"; sleep 60
  done
}

run_unit() {  # $1 unit, $2 key number
  local UNIT=$1 TOK=$2 OUT="$OUT_ROOT/out-$1" TRACE="$OUT_ROOT/trace-$1" SETTOK RC START END STOP CHECK ATTEMPT
  for ATTEMPT in 1 2 3; do
    rm -rf "${OUT:?}" "${TRACE:?}"; mkdir -p "$OUT" "$TRACE"; chmod 777 "$OUT" "$TRACE"
    case "$TOK" in 2) SETTOK='export MODEL_TOKEN="$MODEL_TOKEN2"; ';; 3) SETTOK='export MODEL_TOKEN="$MODEL_TOKEN3"; ';; *) SETTOK='';; esac
    START=$(date +%s)
    docker run --rm --env-file "$REPO_M/.env" \
      --read-only --user 65534:65534 --cap-drop=ALL --security-opt no-new-privileges \
      --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m --pids-limit 256 --ulimit nofile=1024:1024 --ulimit nproc=256:256 \
      -e QFBENCH_SEED=0 -e QFBENCH_NETWORK=restricted \
      -v "$REPO_M/units/$UNIT:/input:ro" -v "$ROOT_M/out-$UNIT:/output" -v "$ROOT_M/out-$UNIT:/app/output" \
      -v "$AGENT_M:/agent:ro" -v "$ROOT_M/trace-$UNIT:/trace" -e AGENT_TRACE_DIR=/trace \
      --entrypoint sh "$IMAGE" -c "${SETTOK}exec python /agent/solve.py solve --task-dir /input --out /app/output" \
      > "$OUT_ROOT/$UNIT.stdout.txt" 2> "$OUT_ROOT/$UNIT.log"
    RC=$?; END=$(date +%s)
    if grep -qE "stopped: (RateLimitError|InternalServerError|APIConnectionError)" "$OUT_ROOT/$UNIT.log" && [ "$ATTEMPT" -lt 3 ]; then
      echo "$TAG | $UNIT stopped by the API on attempt $ATTEMPT (key $TOK); pausing 60 s, rerunning on the next key" | tee -a "$SUMMARY"
      TOK=$(( TOK % 3 + 1 )); sleep 60; continue
    fi
    break
  done
  STOP=$(grep -oE "stopped: [A-Za-z]+" "$OUT_ROOT/$UNIT.log" | head -1)
  CHECK=$(powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w "$HERE/check_unit.ps1")" -Unit "$UNIT" \
          -Out "$(cygpath -w "$OUT")" -Repo "$(cygpath -w "$T1_REPO")" | tr -d '\r')
  echo "$TAG | $UNIT rc=$RC wall=$((END-START))s | $(grep -E 'requests used' "$OUT_ROOT/$UNIT.log" | tail -1 | cut -c1-60) | attempt=$ATTEMPT key$TOK ${STOP:-finished} | $CHECK" | tee -a "$SUMMARY"
}

stream() {  # $1 key, $2 queue dir, $3.. units
  local KEY=$1 QUEUE=$2; shift 2
  for UNIT in "$@"; do
    mkdir "$QUEUE/$UNIT" 2>/dev/null || continue  # atomic claim: streams of one key never run a unit twice
    disk_guard "$UNIT"; run_unit "$UNIT" "$KEY"
  done
}

read -r -a KEYARR <<< "$KEYS"; read -r -a UNITARR <<< "$UNITS"; NK=${#KEYARR[@]}
for i in "${!KEYARR[@]}"; do
  KEY=${KEYARR[$i]}; MINE=()
  for j in "${!UNITARR[@]}"; do [ $(( j % NK )) -eq "$i" ] && MINE+=("${UNITARR[$j]}"); done
  [ ${#MINE[@]} -eq 0 ] && continue
  QUEUE="$OUT_ROOT/.queue_k$KEY"; rm -rf "${QUEUE:?}"; mkdir -p "$QUEUE"
  for _ in $(seq 1 "$SPK"); do stream "$KEY" "$QUEUE" "${MINE[@]}" & sleep 4; done
done
wait
rm -rf "$OUT_ROOT"/.queue_k*
echo "== $TAG: $(grep -c 'reward=1' "$SUMMARY") passed of $(grep -c 'reward=' "$SUMMARY") scored  (summary: $SUMMARY)"
