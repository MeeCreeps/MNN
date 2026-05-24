#!/usr/bin/env bash
#
# elastic-static phase 1 acceptance driver (spec §10).
#
# Runs llm_demo five times with different budgets and feeds the logs into
# parse_acceptance.py for the ASCII comparison table + monotonicity check.
# Must be run on the target device (e.g. OnePlus 12 / Adreno 750) — Claude
# can't run this from a host x86 box because there's no OpenCL GPU.
#
# Usage:
#   bash tools/elastic/run_acceptance.sh <model_config.json> <prompt.txt> [budget_total_mb]
#
# If budget_total_mb is omitted, the script auto-detects by summing the
# .mnn file sizes next to the config.
#
# Required outputs from llm_demo on stdout:
#   * Generated token text (any format — captured verbatim for diff)
#   * A "speed" or "tok/s" line per run for the parser
#   * The [elastic-metrics] lines emitted by ElasticMetrics::dump_line
#     (already wired into OpenCLElasticContext::advance_token)
#
# Env vars consumed:
#   ELASTIC_PROMPT_TOKENS   token budget to generate (default 32 — matches
#                           spec §10 #1 "n=32" identical-string check)
#   ELASTIC_KV_MB           kv_cache reservation (default 128, spec §9)
#   ELASTIC_MISC_MB         scratch reservation  (default 256, spec §9)
#   LLM_DEMO                path to llm_demo binary (default ./build/llm_demo)
#

set -uo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: $0 <model_config.json> <prompt.txt> [budget_total_mb]" >&2
    exit 2
fi

CONFIG_JSON="$1"
PROMPT_FILE="$2"
BUDGET_TOTAL_MB="${3:-}"
LLM_DEMO="${LLM_DEMO:-./build/llm_demo}"
PROMPT_TOKENS="${ELASTIC_PROMPT_TOKENS:-32}"
KV_MB="${ELASTIC_KV_MB:-128}"
MISC_MB="${ELASTIC_MISC_MB:-256}"

if [[ ! -x "$LLM_DEMO" ]]; then
    echo "error: llm_demo not found / not executable at $LLM_DEMO" >&2
    echo "set LLM_DEMO env var to the correct path" >&2
    exit 3
fi
if [[ ! -f "$CONFIG_JSON" ]]; then
    echo "error: config not found: $CONFIG_JSON" >&2
    exit 3
fi
if [[ ! -f "$PROMPT_FILE" ]]; then
    echo "error: prompt not found: $PROMPT_FILE" >&2
    exit 3
fi

# Auto-detect model size if not provided: sum .mnn files next to the config.
if [[ -z "$BUDGET_TOTAL_MB" ]]; then
    MODEL_DIR=$(dirname "$CONFIG_JSON")
    BYTES=$(find "$MODEL_DIR" -maxdepth 2 -type f -name '*.mnn' -printf '%s\n' \
            2>/dev/null | awk '{s+=$1} END {print s+0}')
    if [[ "$BYTES" -eq 0 ]]; then
        echo "error: no .mnn files under $MODEL_DIR; pass budget_total_mb explicitly" >&2
        exit 4
    fi
    BUDGET_TOTAL_MB=$(( (BYTES + 1024*1024 - 1) / (1024*1024) ))
    echo "[run] auto-detected model size: ${BYTES} bytes (~${BUDGET_TOTAL_MB} MB)"
fi

# Budget points. Order matters for the monotonicity check in the parser:
# ceiling first (largest budget, lightest pressure) then progressively tighter.
# "off" runs without elastic to baseline ceiling overhead (spec §10 #4) and
# to source the reference tokens for the consistency check (spec §10 #1).
declare -a RUNS=(
    "off:0"
    "ceil:${BUDGET_TOTAL_MB}"
    "b50:$(( BUDGET_TOTAL_MB * 50 / 100 ))"
    "b30:$(( BUDGET_TOTAL_MB * 30 / 100 ))"
    "b20:$(( BUDGET_TOTAL_MB * 20 / 100 ))"
)

LOG_DIR="$(pwd)/elastic_acceptance_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
echo "[run] logs → $LOG_DIR"

for spec in "${RUNS[@]}"; do
    name="${spec%%:*}"
    budget="${spec##*:}"
    log="$LOG_DIR/${name}.log"

    if [[ "$name" == "off" ]]; then
        # Baseline: elastic disabled.
        env -u MNN_ELASTIC_ENABLED -u MNN_ELASTIC_BUDGET_MB \
            "$LLM_DEMO" "$CONFIG_JSON" "$PROMPT_FILE" \
            > "$log" 2>&1
    else
        # Setting BUDGET_MB auto-enables elastic (ElasticConfig::from_env
        # convenience path). KV + MISC reservations + spec-§7 token_embd
        # outside-budget treatment are the defaults from ElasticConfig.
        MNN_ELASTIC_ENABLED=1 \
        MNN_ELASTIC_BUDGET_MB="$budget" \
        MNN_ELASTIC_KV_CACHE_MB="$KV_MB" \
        MNN_ELASTIC_MISC_MB="$MISC_MB" \
            "$LLM_DEMO" "$CONFIG_JSON" "$PROMPT_FILE" \
            > "$log" 2>&1
    fi
    echo "[run] ${name} (budget=${budget} MB) → $log ($(wc -l < "$log") lines)"
done

# Hand off to the parser.
PARSER="$(dirname "$0")/parse_acceptance.py"
if [[ -x "$PARSER" ]] || command -v python3 >/dev/null 2>&1; then
    python3 "$PARSER" --log-dir "$LOG_DIR" \
        --budget-mb "$BUDGET_TOTAL_MB" \
        --prompt-tokens "$PROMPT_TOKENS"
else
    echo "[run] python3 not available; logs are in $LOG_DIR — run parse_acceptance.py manually"
fi
