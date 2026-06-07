#!/usr/bin/env bash
#
# elastic-static phase 1 acceptance driver (spec §10).
#
# Host-side orchestrator: loops the budget sweep, fires each run via
# `adb shell` against an already-pushed llm_demo on the target device,
# captures stdout to host-side log files, then parses locally. The device
# is treated as a pure execution environment — no shell scripts or python
# get pushed to it.
#
# Usage:
#   tools/elastic/run_acceptance.sh
#
# Configurable via env vars (defaults shown):
#   DEVICE_SERIAL    adb -s argument                              (auto-pick if only one)
#   DEVICE_DIR       remote dir holding llm_demo + .so + this run /data/local/tmp/hyzheng/elastic_static
#   MODEL_CONFIG     remote path to config.json                   /data/local/tmp/MNN_OP13_LLM/model/config_gpu.json
#   PROMPT_FILE      remote path to prompt.txt                    /data/local/tmp/MNN_OP13_LLM/prompt.txt
#   MODEL_WEIGHT_MB  weight size used to set per-run budget (MB)  2100
#   KV_MB            kv cache reservation                          128
#   MISC_MB          misc / scratch reservation                    256
#   LOG_DIR          host-side dir for per-run logs                ./elastic_acceptance_<timestamp>
#   PARSER           path to parse_acceptance.py                   ./tools/elastic/parse_acceptance.py
#   PER_RUN_TIMEOUT  shell timeout per llm_demo call (sec)         900
#   EVICT_POLICY     eviction policy to sweep: mru | lru | both    mru
#                    "both" runs the whole sweep once per policy into
#                    <LOG_DIR>/<policy>/ so MRU vs LRU can be compared.
#

set -uo pipefail

DEVICE_SERIAL="${DEVICE_SERIAL:-}"
DEVICE_DIR="${DEVICE_DIR:-/data/local/tmp/hyzheng/elastic_static}"
MODEL_CONFIG="${MODEL_CONFIG:-/data/local/tmp/MNN_OP13_LLM/model/config_gpu.json}"
PROMPT_FILE="${PROMPT_FILE:-/data/local/tmp/MNN_OP13_LLM/prompt.txt}"
MODEL_WEIGHT_MB="${MODEL_WEIGHT_MB:-2100}"
KV_MB="${KV_MB:-128}"
MISC_MB="${MISC_MB:-256}"
PER_RUN_TIMEOUT="${PER_RUN_TIMEOUT:-900}"
PARSER="${PARSER:-$(dirname "$0")/parse_acceptance.py}"
EVICT_POLICY="${EVICT_POLICY:-mru}"
case "$EVICT_POLICY" in
    mru|lru|both) ;;
    *) echo "error: EVICT_POLICY must be mru|lru|both (got '$EVICT_POLICY')" >&2; exit 2 ;;
esac

# Auto-pick serial when exactly one device is attached.
if [[ -z "$DEVICE_SERIAL" ]]; then
    serials=$(adb devices | awk '/^[A-Za-z0-9]+\tdevice$/ {print $1}')
    n=$(echo "$serials" | wc -l)
    if [[ "$n" -eq 1 ]]; then
        DEVICE_SERIAL="$serials"
    else
        echo "error: multiple/zero devices attached — set DEVICE_SERIAL" >&2
        echo "$serials" >&2
        exit 2
    fi
fi
echo "[host] target device: $DEVICE_SERIAL"

LOG_DIR="${LOG_DIR:-./elastic_acceptance_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOG_DIR"
echo "[host] logs: $LOG_DIR"

# Budget sweep. spec §10 #3 wants the eval tok/s to be monotonically lower as
# budget tightens — the canary that eviction is actually firing. We sweep the
# range where it's interesting: above the 384 MB kv+misc reservation but below
# the full model size, in roughly even steps.
declare -a RUNS=(
    "off:0"                                  # baseline: elastic disabled
    "ceil:${MODEL_WEIGHT_MB}"                # elastic on, budget=model size (no eviction needed)
    "b90:$(( MODEL_WEIGHT_MB * 90 / 100 ))"  # slight pressure
    "b80:$(( MODEL_WEIGHT_MB * 80 / 100 ))"
    "b70:$(( MODEL_WEIGHT_MB * 70 / 100 ))"
    "b60:$(( MODEL_WEIGHT_MB * 60 / 100 ))"  # heaviest in this sweep
)

run_one() {
    local name="$1"
    local budget="$2"
    local policy="$3"
    local out_dir="$4"
    local log="$out_dir/${name}.log"

    # Build the env prefix the device-side shell will see. We unset the
    # elastic vars for the off run so a stale env from a prior test can't
    # contaminate the baseline; for elastic-on runs we set the vars that
    # ElasticConfig::from_env consumes (including the eviction policy).
    local env_str
    if [[ "$name" == "off" ]]; then
        env_str="unset MNN_ELASTIC_ENABLED MNN_ELASTIC_BUDGET_MB MNN_ELASTIC_EVICT_POLICY"
    else
        env_str="export MNN_ELASTIC_ENABLED=1; \
export MNN_ELASTIC_BUDGET_MB=${budget}; \
export MNN_ELASTIC_KV_CACHE_MB=${KV_MB}; \
export MNN_ELASTIC_MISC_MB=${MISC_MB}; \
export MNN_ELASTIC_EVICT_POLICY=${policy}"
    fi

    echo "[host] run ${name} (budget=${budget} MB, policy=${policy}) → ${log}"
    # NOTE: the inner sh runs on device (mksh-like). Quote single-quoted
    # heredoc-style to ship verbatim. The outer set -e isn't applied to the
    # adb session, so the shell exit code reflects llm_demo's.
    adb -s "$DEVICE_SERIAL" shell "
cd '${DEVICE_DIR}' || exit 1
export LD_LIBRARY_PATH=.
${env_str}
timeout ${PER_RUN_TIMEOUT} ./llm_demo '${MODEL_CONFIG}' '${PROMPT_FILE}' 2>&1
echo \"__ADB_EXIT_CODE__=\$?\"
" > "$log" 2>&1
    # Show a one-line summary of the run.
    grep -E "decode speed|prefill speed|__ADB_EXIT_CODE__" "$log" | tail -3
    echo
}

# Which policies to sweep. "both" runs the full budget sweep once per policy
# into its own subdir so MRU and LRU can be compared side by side.
declare -a POLICIES
if [[ "$EVICT_POLICY" == "both" ]]; then
    POLICIES=(mru lru)
else
    POLICIES=("$EVICT_POLICY")
fi

for policy in "${POLICIES[@]}"; do
    if [[ "${#POLICIES[@]}" -gt 1 ]]; then
        out_dir="$LOG_DIR/$policy"
        mkdir -p "$out_dir"
        echo "[host] ===== policy=${policy} → ${out_dir} ====="
    else
        out_dir="$LOG_DIR"
    fi
    for spec in "${RUNS[@]}"; do
        name="${spec%%:*}"
        budget="${spec##*:}"
        run_one "$name" "$budget" "$policy" "$out_dir"
    done

    if command -v python3 >/dev/null 2>&1; then
        echo "[host] parsing logs (policy=${policy})…"
        python3 "$PARSER" --log-dir "$out_dir" \
            --budget-mb "$MODEL_WEIGHT_MB" \
            --prompt-tokens 32 || true
    else
        echo "[host] python3 missing; logs are in ${out_dir}"
    fi
done

if [[ "${#POLICIES[@]}" -gt 1 ]]; then
    echo
    echo "[host] A/B comparison done. Compare eval tok/s between:"
    echo "         ${LOG_DIR}/mru/   (default, expected faster under pressure)"
    echo "         ${LOG_DIR}/lru/   (worse for cyclic LLM access)"
fi
