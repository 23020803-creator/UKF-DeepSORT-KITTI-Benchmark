#!/usr/bin/env bash
# @file build.sh
# @brief Build từ vị trí script, không phụ thuộc thư mục gọi lệnh.
# BUILD_DIR chọn thư mục output; JOBS chọn số job, mặc định 2 để hạn chế RAM Nano.
# Các đối số còn lại được truyền nguyên vẹn cho CMake; không tự cài thư viện hay tạo swap.

set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-$SCRIPT_DIR/build}"
JOBS="${JOBS:-2}"
mkdir -p "$BUILD_DIR"
# Dùng subshell để giữ nguyên thư mục làm việc của tiến trình gọi script.
( cd "$BUILD_DIR"; cmake "$SCRIPT_DIR" -DCMAKE_BUILD_TYPE=Release "$@" )
cmake --build "$BUILD_DIR" -- -j"$JOBS"
echo "Executable: $BUILD_DIR/ukf_deepsort"
