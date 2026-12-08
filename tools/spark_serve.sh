#!/bin/bash
# Merge and serve Gemma 4 26B-A4B variants on one local 121 GB machine (aarch64, vLLM's docker image), for
# tools/spark_eval.py. Nothing here trains. Run it on that machine, and only while no other large model is loaded.
#
#   spark_serve.sh merge NAME ADAPTER[@WEIGHT] [ADAPTER[@WEIGHT] ...]   fold adapters into the stock model -> ~/models/NAME
#   spark_serve.sh check NAME OTHER          compare two model folders tensor by tensor
#   spark_serve.sh start NAME                serve ~/models/NAME on port 8001 under the model name "gemma"
#   spark_serve.sh wait                      block until the server answers (or its container has died)
#   spark_serve.sh stop                      stop and remove the server container
#   spark_serve.sh free                      block until 100 GB of memory is available again (after a stop)
#   spark_serve.sh rm NAME                   delete a merged folder made by "merge" (never the stock model)
# "start" refuses unless 100 GB of memory is available (MIN_FREE_GB), so two large models never load together.
#
# ADAPTER is a folder under ~/halo-eval/adapters (adapter_config.json + adapter_model.safetensors).
# The merge runs on the CPU inside the same image (it has torch); see tools/merge_adapter.py for the rule.
# The server is told to use 1,120 tokens per image: vLLM takes that from --mm-processor-kwargs, not from the
# processor file. Decoding is set per request by the client (temperature 0).
set -e
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:nightly-3f1bcfd82bb2e93fcd364fc7a5491718453a77e2}"
MODELS="$HOME/models"
WORK="$HOME/halo-eval"
STOCK="gemma-4-26B-A4B-it"
PORT="${PORT:-8001}"
CNAME="gemma_eval"
THREADS="${THREADS:-8}"
MERGE_MEM="${MERGE_MEM:-6g}"
MIN_FREE_GB="${MIN_FREE_GB:-100}"

case "$1" in
  merge)
    NAME="$2"; shift 2
    [ -z "$NAME" ] || [ "$NAME" = "$STOCK" ] && { echo "pick a new folder name"; exit 1; }
    ARGS=""
    for a in "$@"; do ARGS="$ARGS --adapter /work/adapters/$a"; done
    # capped (THREADS cores, MERGE_MEM of memory incl. file cache) so a merge can run beside another loaded model
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp --entrypoint python3 \
      --cpus "$THREADS" --memory "$MERGE_MEM" \
      -v "$MODELS:/models" -v "$WORK:/work" "$IMAGE" \
      -I /work/merge_adapter.py --stock "/models/$STOCK" --out "/models/$NAME" $ARGS --image-tokens 1120 --threads "$THREADS"
    ;;
  check)
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp --entrypoint python3 \
      -v "$MODELS:/models" -v "$WORK:/work" "$IMAGE" -I /work/merge_adapter.py --check "/models/$2" "/models/$3"
    ;;
  start)
    NAME="$2"
    [ -d "$MODELS/$NAME" ] || { echo "no such model folder: $MODELS/$NAME"; exit 1; }
    docker rm -f "$CNAME" >/dev/null 2>&1 || true
    AVAIL=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    [ "$AVAIL" -ge "$MIN_FREE_GB" ] || { echo "refusing to start: only $AVAIL GB of memory available (need $MIN_FREE_GB); is another model still loaded?"; exit 1; }
    if [ "${PREFETCH:-0}" = "1" ]; then  # optional: read the weights once in order first (measured: no gain, the load is not disk-bound)
      T0=$(date +%s); cat "$MODELS/$NAME"/*.safetensors > /dev/null; echo "weights read into the file cache in $(( $(date +%s) - T0 )) s"
    fi
    docker run -d --name "$CNAME" --gpus all --network host --ipc host -v "$MODELS:/models" "$IMAGE" \
      --model "/models/$NAME" --served-model-name gemma --port "$PORT" \
      --max-model-len 16384 --max-num-seqs "${SEQS:-16}" --gpu-memory-utilization 0.75 --dtype bfloat16 \
      --limit-mm-per-prompt '{"image": 1}' --mm-processor-kwargs '{"max_soft_tokens": 1120}'
    echo "started $CNAME serving $NAME on port $PORT"
    ;;
  wait)
    for i in $(seq 1 180); do
      if curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" | grep -q '"gemma"'; then echo "READY after about $((i * 5)) s"; exit 0; fi
      if [ -z "$(docker ps -q -f name=^${CNAME}$)" ]; then echo "container is not running:"; docker logs --tail 30 "$CNAME" 2>&1 | cut -c1-300; exit 1; fi
      sleep 5
    done
    echo "not ready after 15 minutes"; docker logs --tail 15 "$CNAME" 2>&1 | cut -c1-300; exit 1
    ;;
  stop)
    docker rm -f "$CNAME" >/dev/null 2>&1 && echo "stopped $CNAME" || echo "no $CNAME container"
    ;;
  free)
    for i in $(seq 1 60); do
      AVAIL=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
      if [ "$AVAIL" -ge "$MIN_FREE_GB" ]; then echo "memory available: $AVAIL GB"; exit 0; fi
      sleep 5
    done
    echo "still only $AVAIL GB of memory available after 5 minutes"; exit 1
    ;;
  rm)
    NAME="$2"
    [ -n "$NAME" ] && [ "$NAME" != "$STOCK" ] && [ -f "$MODELS/$NAME/merge_recipe.json" ] || { echo "refusing: $NAME is not a folder made by merge"; exit 1; }
    rm -rf "${MODELS:?}/$NAME" && echo "removed $MODELS/$NAME"
    ;;
  *)
    sed -n 2,17p "$0"; exit 1
    ;;
esac
