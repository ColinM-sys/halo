#!/bin/bash
# Run the entry's one-command scorer (competition/eval_model.py) on one local 121 GB machine (aarch64, the Python of
# vLLM's docker image), one model folder after another, on all OSWorld-G screens. Run it on that machine, and only
# while no other large model is loaded: each run waits until 100 GB of memory is available and gives up otherwise.
# Only the screen test runs here; it executes no model-written code.
#
#   spark_scorer.sh TAG FOLDER:OUTNAME[:SEED] [FOLDER:OUTNAME[:SEED] ...]
#
# FOLDER is a model folder under ~/models: the stock model, or one made by "spark_serve.sh merge". Each run writes
# ~/halo-eval/out/OUTNAME.json, OUTNAME_replies.json and OUTNAME.log, and the chain writes out/chain_TAG.done when it
# ends. To stop early: "touch ~/halo-eval/STOP" (no further run starts) and "docker rm -f scorer_eval" (ends the run
# in progress).
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:nightly-3f1bcfd82bb2e93fcd364fc7a5491718453a77e2}"
WORK="$HOME/halo-eval"
TAG="$1"; shift
[ -n "$TAG" ] && [ $# -ge 1 ] || { sed -n 2,12p "$0"; exit 1; }
mkdir -p "$WORK/out" "$WORK/hf_cache"
rm -f "$WORK/out/chain_$TAG.done" "$WORK/STOP"
for spec in "$@"; do
  IFS=: read -r NAME OUT SEED <<< "$spec"
  SEED="${SEED:-0}"
  if [ -e "$WORK/STOP" ]; then echo "=== $(date +%T) STOP file found: $NAME not started"; break; fi
  [ -d "$HOME/models/$NAME" ] || { echo "=== no such model folder: $NAME"; continue; }
  bash "$WORK/spark_serve.sh" stop >/dev/null 2>&1
  bash "$WORK/spark_serve.sh" free || { echo "=== $(date +%T) not enough free memory: $NAME not started"; break; }
  echo "=== $(date +%T) scorer on $NAME, all screens, seed $SEED -> out/$OUT.json"
  docker rm -f scorer_eval >/dev/null 2>&1
  docker run --rm --name scorer_eval --gpus all --network host --ipc host \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/work/hf_cache -e PYTHONPATH=/work/pylib \
    -v "$HOME/models:/models:ro" -v "$WORK:/work" --entrypoint python3 "$IMAGE" \
    /work/eval_model.py --model "/models/$NAME" --sets osworld --seed "$SEED" --out "/work/out/$OUT.json" \
    > "$WORK/out/$OUT.log" 2>&1
  echo "=== $(date +%T) finished $NAME (exit $?): $(grep -a '^RESULT' "$WORK/out/$OUT.log" | tail -1)"
done
docker rm -f scorer_eval >/dev/null 2>&1
bash "$WORK/spark_serve.sh" free
echo "=== $(date +%T) chain $TAG ended; containers running: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
date > "$WORK/out/chain_$TAG.done"
