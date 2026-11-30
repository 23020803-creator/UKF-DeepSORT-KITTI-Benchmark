#!/usr/bin/env bash
# @file build_reid_engine.sh
# @brief Build engine ReID dynamic batch bằng trtexec trên Jetson.
# Đối số: ONNX, engine mới, tên input thật, opt batch và max batch.
# Profile min batch=1 hỗ trợ batch cuối; từ chối ghi đè engine để giữ baseline.

set -euo pipefail
if (( $# < 3 || $# > 5 )); then
    echo "Usage: $0 ONNX OUTPUT_NEW_ENGINE INPUT_TENSOR_NAME [OPT_BATCH=4] [MAX_BATCH=8]" >&2
    exit 2
fi
ONNX_PATH="$1"
ENGINE_PATH="$2"
INPUT_NAME="$3"
OPT_BATCH="${4:-4}"
MAX_BATCH="${5:-8}"
[[ -f "$ONNX_PATH" && ! -e "$ENGINE_PATH" ]] || { echo "ONNX missing or output already exists; retain baseline engine" >&2; exit 2; }
[[ "$OPT_BATCH" =~ ^[1-9][0-9]*$ && "$MAX_BATCH" =~ ^[1-9][0-9]*$ ]] || exit 2
(( OPT_BATCH <= MAX_BATCH )) || exit 2
# Workspace 512 MiB là giới hạn builder; kiểm RAM/log nếu cần điều chỉnh profile hoặc workspace.
/usr/src/tensorrt/bin/trtexec --onnx="$ONNX_PATH" --saveEngine="$ENGINE_PATH" --fp16 --workspace=512 \
    --minShapes="${INPUT_NAME}:1x3x128x128" \
    --optShapes="${INPUT_NAME}:${OPT_BATCH}x3x128x128" \
    --maxShapes="${INPUT_NAME}:${MAX_BATCH}x3x128x128"
