#!/usr/bin/env bash
# @file benchmark.sh
# @brief Chạy lần lượt CPU preprocess, CUDA preprocess và CUDA có CMC overlap.
# Đối số: video, YOLO engine, ReID engine và thư mục kết quả mới.
# BINARY chọn executable; REID_BATCH mặc định 1. Không sửa power mode hoặc clock thiết bị.

set -euo pipefail
if (( $# != 4 )); then
    echo "Usage: $0 VIDEO YOLO_ENGINE REID_ENGINE NEW_RUN_DIRECTORY" >&2; exit 2
fi
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BINARY="${BINARY:-$SCRIPT_DIR/../build/ukf_deepsort}"
OUT="$4"
# mkdir không dùng -p để từ chối thư mục đã tồn tại, tránh trộn/ghi đè lượt đo.
mkdir "$OUT"
# Manifest ghi hash artifact và cấu hình nguồn; binary hash nhận diện cả bản build từ source chưa commit.
{
    date -u
    uname -a
    cat /etc/nv_tegra_release 2>/dev/null || true
    git -C "$SCRIPT_DIR" rev-parse HEAD 2>/dev/null || true
    git -C "$SCRIPT_DIR" diff --stat 2>/dev/null || true
    sha256sum "$BINARY" "$1" "$2" "$3"
    command -v nvpmodel >/dev/null && nvpmodel -q || true
} > "$OUT/manifest.txt"
# Cùng artifact/config cho ba chế độ; không xem CPU preprocess là CPU inference.
for MODE in cpu cuda cuda_overlap; do
    FLAGS=()
    [[ "$MODE" == cpu ]] || FLAGS+=(--cuda-preprocess)
    [[ "$MODE" != cuda_overlap ]] || FLAGS+=(--cmc-overlap)
    "$BINARY" "$1" "$2" "$3" --warmup 10 --log-every 0 \
        --reid-batch "${REID_BATCH:-1}" "${FLAGS[@]}" \
        --timings "$OUT/$MODE-timings.csv" --tracks "$OUT/$MODE-tracks.csv" \
        --mot-car "$OUT/$MODE-car.txt" --mot-person "$OUT/$MODE-person.txt" --kitti "$OUT/$MODE-kitti.txt" \
        > "$OUT/$MODE.log" 2>&1
    cat "$OUT/$MODE.log"
done
