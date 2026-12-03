#!/bin/bash
# TensorRT engines of the vision tower with its projector from trt_export.py's float16 exports (HALF=1), built strongly
# typed: each layer keeps the graph's type, so the model's own float32 casts stay float32. Prints the GPU time and,
# where a float32 export of the same picture is there (NAME without _h), the engine's error against it.
#   bash build_vision.sh WORK_DIR vision_h vision_crop_h   (WORK_DIR/onnx/NAME.onnx -> WORK_DIR/engines/NAME.plan)
set -e
work=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$work/engines" "$work/logs"
for name in "$@"; do
  /usr/src/tensorrt/bin/trtexec --onnx="$work/onnx/$name.onnx" --stronglyTyped --saveEngine="$work/engines/$name.plan" \
    --useCudaGraph --noDataTransfers --warmUp=1000 --iterations=100 --avgRuns=100 > "$work/logs/$name.log" 2>&1
  echo "$name: $(grep -o 'GPU Compute Time: .*median = [0-9.]* ms' "$work/logs/$name.log" | grep -o 'median = .*' | head -1)"
  ref="$work/onnx/${name%_h}"
  [ -f "$ref.out.npy" ] && python3 "$here/trt_check.py" "$work/engines/$name.plan" "$ref" 2>&1 | tail -1
done
