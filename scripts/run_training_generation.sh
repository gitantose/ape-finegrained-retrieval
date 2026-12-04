#!/usr/bin/env bash
# Start or inspect a prepared generation directory from any working directory.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
action=${1:-status}
output=${2:-runs/training-data/proposition-generation-v1}
module=ape_retrieval.training_data.generation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

case "$action" in
    run|verify)
        exec .venv/bin/python -u -m "$module" "$action" --output "$output"
        ;;
    resume)
        [[ -f "$output/preflight.json" && ! -e "$output/verification.json" ]] || {
            printf 'A prepared, unfinished generation is required.\n' >&2
            exit 1
        }
        setsid --fork .venv/bin/python -u -m "$module" run --output "$output" \
            </dev/null >>"$output/progress.log" 2>>"$output/errors.log"
        ;;
    stop)
        read -r pid <"$output/pid"
        [[ "$pid" =~ ^[0-9]+$ ]] && grep -zFxq "$module" "/proc/$pid/cmdline" &&
            grep -zFxq run "/proc/$pid/cmdline" && kill -TERM "$pid"
        ;;
    status)
        [[ -d "$output" ]] || { printf 'No prepared generation at %s\n' "$output"; exit 0; }
        if [[ -f "$output/verification.json" ]]; then
            printf 'Verified generation at %s\n' "$output"
        elif [[ -s "$output/pid" ]] && read -r pid <"$output/pid" &&
                [[ "$pid" =~ ^[0-9]+$ ]] && grep -zFxq "$module" "/proc/$pid/cmdline" 2>/dev/null; then
            printf 'Worker PID %s\n' "$pid"
        else
            printf 'No active worker at %s\n' "$output"
        fi
        if [[ -s "$output/resources.json" ]]; then cat "$output/resources.json"; fi
        if [[ -s "$output/progress.log" ]]; then tail -2 "$output/progress.log"; fi
        if [[ -s "$output/errors.log" ]]; then tail -2 "$output/errors.log"; fi
        ;;
    *)
        printf 'Usage: %s [run|resume|stop|status|verify] [output-directory]\n' "$0" >&2
        exit 2
        ;;
esac
