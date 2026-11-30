/**
 * @file Validation.hpp
 * @brief Kiểm tra feature và clip bbox dùng chung giữa các module.
 * @details Các hàm chỉ xác thực cấu trúc/số học; valid_feature() không thay thế bước chuẩn hóa L2.
 */
#pragma once
#include "utils/Types.hpp"
#include <cmath>
namespace ukf_deepsort {
/**
 * @brief Kiểm đủ 256 chiều, giá trị hữu hạn và norm khác 0; không chuẩn hóa vector.
 * @param[in] feature Vector cần kiểm, chưa bắt buộc norm bằng 1.
 * @return true nếu đủ 256 chiều và norm bình phương hữu hạn lớn hơn 1e-12.
 */
inline bool valid_feature(const std::vector<float>& feature) {
    if (feature.size() != 256) return false;
    double norm = 0;
    for (float v : feature) {
        if (!std::isfinite(v)) return false;
        norm += double(v) * v;
    }
    return norm > 1e-12 && std::isfinite(norm);
}
/**
 * @brief Clip hai góc vào [0,width]×[0,height] và tính lại TLWH nếu giao còn diện tích.
 * @param[in] b BBox TLWH liên tục, chưa clip.
 * @param[in] width Chiều rộng ảnh dương theo pixel.
 * @param[in] height Chiều cao ảnh dương theo pixel.
 * @param[out] out Chỉ được ghi khi giao với ảnh có chiều rộng/cao dương.
 * @return false nếu bbox lỗi hoặc nằm hoàn toàn ngoài ảnh; true nếu out hợp lệ.
 */
inline bool clip_bbox(const BBox& b, int width, int height, BBox& out) {
    if (width <= 0 || height <= 0 || !std::isfinite(b.x) || !std::isfinite(b.y) ||
        !std::isfinite(b.w) || !std::isfinite(b.h) || b.w <= 0 || b.h <= 0 ||
        !std::isfinite(b.x2()) || !std::isfinite(b.y2())) return false;
    float x1 = std::clamp(b.x1(), 0.f, float(width));
    float y1 = std::clamp(b.y1(), 0.f, float(height));
    float x2 = std::clamp(b.x2(), 0.f, float(width));
    float y2 = std::clamp(b.y2(), 0.f, float(height));
    if (x2 <= x1 || y2 <= y1) return false;
    /** @brief Khởi tạo bbox theo tọa độ TLWH liên tục tính bằng pixel. */
    out = BBox(x1, y1, x2 - x1, y2 - y1); return true;
}
}
