#!/bin/bash
# The same tests on any GPU, in the same order and with the same settings, so that the results of different GPUs
# compare (bench/README.md, "Protocol"). From the repository root:
#
#   bash bench/run_gpu.sh [PHASE...]          default: data stock release kernels
#   bash bench/run_gpu.sh -- run NAME FLAGS   this server with other flags, saved under NAME
#
#   setup    a venv with the Dockerfile's packages ($WORK/venv) and the checkpoint ($CHECKPOINT); not needed in the
#            Docker image
#   data     the long documents and the pictures ($WORK/data), and the pictures' checksum
#   stock    the checkpoint's own engine: BF16, eager, no graphs; the speed baseline and the decision reference
#   release  this server with its defaults, from an empty compile cache (the warm-up a first start takes)
#   kernels  bench/kernels.py
#
# Results go to $OUT (default results/gpus/<the GPU's name>), one file per run and test; server logs, caches and
# data to $WORK (default runs/gpu).
set -u
WORK=${WORK:-runs/gpu}
CHECKPOINT=${CHECKPOINT:-$WORK/d1-2B}
PORT=${PORT:-8080}
URL=http://127.0.0.1:$PORT
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
OUT=${OUT:-results/gpus/$(echo "$GPU" | tr 'A-Z' 'a-z' | sed 's/nvidia //; s/geforce //; s/[^a-z0-9]\+/-/g; s/-$//')}
mkdir -p "$OUT" "$WORK/data" "$WORK/logs"
[ -f "$WORK/venv/bin/activate" ] && . "$WORK/venv/bin/activate"
step() { echo "$(date +%T) $*" | tee -a "$WORK/status"; }

setup() {
  python3 -m venv "$WORK/venv" && . "$WORK/venv/bin/activate"
  pip install -q torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
  pip install -q torchao==0.17.0 transformers==5.22.1 accelerate==1.16.0 huggingface_hub==2.4.0 tokenizers==0.23.3 safetensors==0.8.0 \
    pillow==12.3.0 numpy==2.5.4
  [ -f "$CHECKPOINT/config.json" ] || hf download LiquidAI/d1-2B --local-dir "$CHECKPOINT"
  step setup done
}

data() {
  python bench/gen_long.py data/borderline.json "$WORK/data/long.json" > /dev/null
  python bench/gen_pictures.py "$WORK/data/pictures" ${FONTS:-} > /dev/null
  (cd "$WORK/data/pictures" && cat $(ls *.png | sort) | sha256sum | cut -c1-16) > "$OUT/pictures.sha256"
  step "data done, pictures $(cat "$OUT/pictures.sha256")"
}

machine() {
  nvidia-smi --query-gpu=name,compute_cap,memory.total,power.limit,clocks.max.sm,driver_version --format=csv \
    > "$OUT/gpu.csv"
  [ -f "$OUT/host.txt" ] || echo "$(nproc) CPUs of an$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)" > "$OUT/host.txt"
}

serve() {  # serve NAME FLAGS...: start a server, wait out its warm-up
  local name=$1; shift
  TORCH_LOGS=recompiles TORCHINDUCTOR_CACHE_DIR=$WORK/cache-$name/inductor TRITON_CACHE_DIR=$WORK/cache-$name/triton \
    python -m d1_serve_fast --checkpoint "$CHECKPOINT" --port "$PORT" "$@" > "$WORK/logs/$name.log" 2>&1 &
  echo $! > "$WORK/server.pid"
  local start=$(date +%s) code
  rm -f "$OUT/$name.ready-s.txt"
  while true; do  # /health: 2 no answer yet, 1 answering while the warm-up's later steps run, 0 warmed up
    python -c "import json, sys, urllib.request
try: d = json.loads(urllib.request.urlopen('$URL/health').read())
except Exception: sys.exit(2)
json.dump(d, sys.stdout); sys.exit(d['status'] != 'ok')" > "$OUT/$name.health.json" 2>/dev/null
    code=$?
    [ $code -le 1 ] && [ ! -f "$OUT/$name.ready-s.txt" ] && echo "$(( $(date +%s) - start ))" > "$OUT/$name.ready-s.txt"
    [ $code -eq 0 ] && break
    sleep 5
    kill -0 "$(cat "$WORK/server.pid")" 2>/dev/null || { step "$name: the server stopped, see $WORK/logs/$name.log"; return 1; }
  done
  echo "$(( $(date +%s) - start ))" > "$OUT/$name.warmup-s.txt"
  wc -l < "$WORK/logs/$name.log" > "$WORK/$name.ready-line"
  step "$name answering after $(cat "$OUT/$name.ready-s.txt") s, warmed up after $(cat "$OUT/$name.warmup-s.txt") s"
}

halt() {
  kill "$(cat "$WORK/server.pid")" 2>/dev/null
  while kill -0 "$(cat "$WORK/server.pid")" 2>/dev/null; do sleep 1; done
}

tests() {  # tests NAME: speed by length and at once, then the five decision sets
  local name=$1
  python bench/speed.py --url $URL --rounds 10 --out "$OUT/$name.speed.json" > /dev/null
  python bench/score.py --url $URL --texts data/texts.json --out "$OUT/$name.texts.json" > /dev/null
  python bench/score.py --url $URL --texts data/borderline.json --out "$OUT/$name.border.json" > /dev/null
  python bench/score.py --url $URL --texts data/borderline.json --concurrency 4 --out "$OUT/$name.border4.json" > /dev/null
  python bench/score.py --url $URL --texts "$WORK/data/long.json" --out "$OUT/$name.long.json" > /dev/null
  python bench/score.py --url $URL --pictures "$WORK/data/pictures" --out "$OUT/$name.pictures.json" > /dev/null
  step "$name tests done"
}

stock() {
  machine
  rm -rf "$WORK/cache-stock"
  serve stock --quant none --compile none --no-graphs --no-fuse --no-shifted-conv --no-warm || return 1
  tests stock
  halt
}

run() {  # run NAME FLAGS...: this server with these flags, from an empty compile cache
  local name=$1; shift
  machine
  rm -rf "$WORK/cache-$name"
  serve "$name" --fast-pictures "$@" || return 1
  python bench/sweep.py --url $URL --out "$OUT/$name.sweep.json" > /dev/null
  tests "$name"
  python bench/stress.py $URL 30 "$WORK/data/pictures" > "$OUT/$name.stress.txt" 2>&1
  tail -n +$(( $(cat "$WORK/$name.ready-line") + 1 )) "$WORK/logs/$name.log" | grep -c "Recompiling function" \
    > "$OUT/$name.recompiles.txt"
  step "$name done, compiles after the warm-up: $(cat "$OUT/$name.recompiles.txt")"
  halt
}

release() { run release; }

kernels() {
  python bench/kernels.py > "$OUT/kernels.txt" 2>&1
  step kernels done
}

if [ "${1:-}" = "--" ]; then
  shift; "$@"
else
  for phase in ${@:-data stock release kernels}; do $phase; done
fi
