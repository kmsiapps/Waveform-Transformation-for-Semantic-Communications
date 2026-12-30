#!/usr/bin/env bash
set -u
set -o pipefail

cd "$(dirname "$0")/.."
CONFIG="${1:-configs/paper/jsac_minor.yaml}"

if ! python scripts/run_jsac_multi_image.py validate --config "$CONFIG"; then
    echo "Environment validation failed." >&2
    exit 1
fi
if ! RUN_ROOT="$(python scripts/run_jsac_multi_image.py init --config "$CONFIG")"; then
    echo "Run initialization failed." >&2
    exit 1
fi
mkdir -p "$RUN_ROOT/logs" "$RUN_ROOT/status"

if [[ -f "$RUN_ROOT/status/COMPLETE" ]]; then
    echo "Already complete: $RUN_ROOT"
    exit 0
fi
if [[ -f "$RUN_ROOT/status/controller.pid" ]]; then
    OLD_PID="$(tr -d '[:space:]' < "$RUN_ROOT/status/controller.pid")"
    if [[ "$OLD_PID" =~ ^[0-9]+$ ]] && kill -0 "$OLD_PID" 2>/dev/null && [[ "$OLD_PID" != "$$" ]]; then
        echo "Already running: $RUN_ROOT (PID $OLD_PID)" >&2
        exit 1
    fi
fi

echo "$$" > "$RUN_ROOT/status/controller.pid"
date -u +%FT%TZ > "$RUN_ROOT/status/started_at.txt"
rm -f "$RUN_ROOT/status/COMPLETE" "$RUN_ROOT/status/FAILED"
echo "Run root: $RUN_ROOT"
echo "Status: python scripts/check_jsac_multi_image_status.py --config $CONFIG"

GPU_FOR_WORKER=(0 1 2 3 0 1 2 3)
PIDS=()
for WORKER in 0 1 2 3 4 5 6 7; do
    GPU="${GPU_FOR_WORKER[$WORKER]}"
    env \
        CUDA_VISIBLE_DEVICES="$GPU" \
        CUDA_MODULE_LOADING=LAZY \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        OMP_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 \
        OPENBLAS_NUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1 \
        TF_NUM_INTRAOP_THREADS=1 \
        TF_NUM_INTEROP_THREADS=1 \
        python scripts/run_jsac_multi_image.py worker \
            --worker-index "$WORKER" --config "$CONFIG" \
            >> "$RUN_ROOT/logs/worker_${WORKER}_gpu${GPU}.log" 2>&1 &
    PID=$!
    PIDS+=("$PID")
    echo "$PID" > "$RUN_ROOT/status/worker_${WORKER}.pid"
done

FAILED_WORKERS=()
for WORKER in 0 1 2 3 4 5 6 7; do
    if ! wait "${PIDS[$WORKER]}"; then
        FAILED_WORKERS+=("$WORKER")
        echo "Worker $WORKER failed; it will be resumed after the other workers exit." >&2
    fi
done

UNRECOVERED=0
for WORKER in "${FAILED_WORKERS[@]}"; do
    RECOVERED=0
    for ATTEMPT in 1 2 3; do
        GPU=$(( (WORKER + ATTEMPT - 1) % 4 ))
        echo "Retry $ATTEMPT/3: worker $WORKER on GPU $GPU"
        if env \
            CUDA_VISIBLE_DEVICES="$GPU" \
            CUDA_MODULE_LOADING=LAZY \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            OMP_NUM_THREADS=1 \
            MKL_NUM_THREADS=1 \
            OPENBLAS_NUM_THREADS=1 \
            NUMEXPR_NUM_THREADS=1 \
            TF_NUM_INTRAOP_THREADS=1 \
            TF_NUM_INTEROP_THREADS=1 \
            python scripts/run_jsac_multi_image.py worker \
                --worker-index "$WORKER" --config "$CONFIG" \
                >> "$RUN_ROOT/logs/retry_worker_${WORKER}_${ATTEMPT}_gpu${GPU}.log" 2>&1; then
            RECOVERED=1
            break
        fi
    done
    if [[ "$RECOVERED" -ne 1 ]]; then
        UNRECOVERED=1
    fi
done
if [[ "$UNRECOVERED" -ne 0 ]]; then
    date -u +%FT%TZ > "$RUN_ROOT/status/FAILED"
    exit 1
fi

if ! python scripts/run_jsac_multi_image.py merge --config "$CONFIG" \
    >> "$RUN_ROOT/logs/merge.log" 2>&1; then
    date -u +%FT%TZ > "$RUN_ROOT/status/FAILED"
    exit 1
fi

AWGN_PIDS=()
for MODEL_SNR in 0 10 20; do
    GPU=$(( MODEL_SNR == 0 ? 0 : (MODEL_SNR == 10 ? 1 : 2) ))
    env CUDA_VISIBLE_DEVICES="$GPU" CUDA_MODULE_LOADING=LAZY \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        python scripts/run_jsac_multi_image.py awgn \
            --model-snr "$MODEL_SNR" --config "$CONFIG" \
            >> "$RUN_ROOT/logs/awgn_${MODEL_SNR}dB_gpu${GPU}.log" 2>&1 &
    AWGN_PIDS+=("$!")
done
AWGN_FAILED=0
for PID in "${AWGN_PIDS[@]}"; do
    if ! wait "$PID"; then AWGN_FAILED=1; fi
done
if [[ "$AWGN_FAILED" -ne 0 ]]; then
    date -u +%FT%TZ > "$RUN_ROOT/status/FAILED"
    exit 1
fi

if ! env CUDA_VISIBLE_DEVICES=3 CUDA_MODULE_LOADING=LAZY \
    python scripts/run_jsac_multi_image.py analyze \
        --device cuda:0 --config "$CONFIG" \
        >> "$RUN_ROOT/logs/analysis.log" 2>&1; then
    date -u +%FT%TZ > "$RUN_ROOT/status/FAILED"
    exit 1
fi

date -u +%FT%TZ > "$RUN_ROOT/status/COMPLETE"
echo "Complete: $RUN_ROOT"

