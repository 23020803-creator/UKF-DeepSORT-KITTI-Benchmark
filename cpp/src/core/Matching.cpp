/**
 * @file Matching.cpp
 * @brief Tính chi phí ghép và loại cặp không hợp lệ trước assignment.
 * @details Cosine dùng feature đã chuẩn hóa; Mahalanobis dùng XYAH liên tục và covariance UKF. IoM trong mã là giao chia diện tích nhỏ hơn, có tính đối xứng.
 */
#include "core/Matching.hpp"
#include "third_party/Hungarian.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include "utils/Validation.hpp"

namespace ukf_deepsort {
namespace matching {

/** @brief Tính cost 1 − cosine cho từng cặp track/detection có feature hợp lệ. */
std::vector<std::vector<double>> compute_cosine_distance(
    const std::vector<Track*>& tracks,
    const std::vector<Detection>& detections)
{
    size_t m = tracks.size();
    size_t n = detections.size();
    if (m == 0 || n == 0) return {};

    // Cost mặc định 1 biểu diễn cặp chưa có bằng chứng khớp; caller áp ngưỡng sau đó.
    std::vector<std::vector<double>> cost_matrix(m, std::vector<double>(n, 1.0));

    for (size_t i = 0; i < m; ++i) {
        const auto& feat_t = tracks[i]->smooth_feature();
        if (!valid_feature(feat_t)) continue;

        for (size_t j = 0; j < n; ++j) {
            const auto& feat_d = detections[j].feature;
            if (!valid_feature(feat_d)) continue;

            // Caller cung cấp feature L2; tích lũy double và không clamp NaN thành match tốt.
            double dot = 0.0;
            size_t len = std::min(feat_t.size(), feat_d.size());
            for (size_t k = 0; k < len; ++k) {
                dot += double(feat_t[k]) * feat_d[k];
            }

            if (!std::isfinite(dot)) continue;
            double dist = 1.0 - dot;
            cost_matrix[i][j] = std::max(0.0, std::min(dist, 2.0));
        }
    }

    return cost_matrix;
}

/** @brief Tính cost hình học bằng IoU, có tăng điểm bằng IoM đối xứng khi IoM > 0.8. */
std::vector<std::vector<double>> compute_iou_matrix(
    const std::vector<Track*>& tracks,
    const std::vector<Detection>& detections,
    int  ,
    int  )
{
    size_t m = tracks.size();
    size_t n = detections.size();
    if (m == 0 || n == 0) return {};

    // Cost mặc định 1 biểu diễn cặp chưa có bằng chứng khớp; caller áp ngưỡng sau đó.
    std::vector<std::vector<double>> cost_matrix(m, std::vector<double>(n, 1.0));

    for (size_t i = 0; i < m; ++i) {
        BBox box1 = tracks[i]->to_tlwh();
        for (size_t j = 0; j < n; ++j) {
            const BBox& box2 = detections[j].bbox;

            float x_left   = std::max(box1.x, box2.x);
            float y_top    = std::max(box1.y, box2.y);
            float x_right  = std::min(box1.x + box1.w, box2.x + box2.w);
            float y_bottom = std::min(box1.y + box1.h, box2.y + box2.h);

            if (x_right < x_left || y_bottom < y_top) {
                cost_matrix[i][j] = 1.0;
                continue;
            }

            float intersection = (x_right - x_left) * (y_bottom - y_top);
            float area1 = box1.area();
            float area2 = box2.area();

            float iou = intersection / (area1 + area2 - intersection + 1e-6f);
            float min_area = std::min(area1, area2);
            // IoM = giao/min(diện tích), đối xứng; khác với giao/diện tích một phía.
            float iom = intersection / (min_area + 1e-6f);

            // Ưu tiên hộp lồng nhau khi IoM cao; đây là chính sách cần chấm chất lượng riêng.
            float best_metric = (iom > 0.8f) ? std::max(iou, iom) : iou;
            cost_matrix[i][j] = 1.0 - static_cast<double>(best_metric);
        }
    }

    return cost_matrix;
}

/** @brief Tính bình phương khoảng cách XYAH có xét covariance dự đoán và nhiễu đo. */
std::vector<std::vector<double>> compute_mahalanobis_distance(
    const std::vector<Track*>& tracks,
    const std::vector<Detection>& detections)
{
    size_t m = tracks.size();
    size_t n = detections.size();
    if (m == 0 || n == 0) return {};

    std::vector<std::vector<double>> dist_matrix(m, std::vector<double>(n, 1e5));

    for (size_t i = 0; i < m; ++i) {
        const auto& raw_state = tracks[i]->ukf().mean();
        if (!raw_state.allFinite() || raw_state(2) <= 0 || raw_state(3) <= 0) continue;
        double h = raw_state(3);
        Eigen::Vector4d mean_proj = raw_state.head<4>();

        // Observation tuyến tính lấy cùng block XYAH như correction UKF.
        Eigen::Matrix4d P_proj = tracks[i]->ukf().covariance().block<4, 4>(0, 0);

        double std_pos = 0.03 * std::max(h, 1.0);
        Eigen::Matrix4d R = Eigen::Matrix4d::Zero();
        R(0, 0) = std_pos * std_pos;
        R(1, 1) = std_pos * std_pos;
        R(2, 2) = 1e-4;
        R(3, 3) = std_pos * std_pos;

        Eigen::Matrix4d S = P_proj + R;
        // Phân rã một lần cho mỗi track, tái sử dụng khi xét mọi detection.
        Eigen::LLT<Eigen::Matrix4d> llt(S);
        if (llt.info() != Eigen::Success) {
            S += Eigen::Matrix4d::Identity() * 1e-6;
            llt.compute(S);
        }

        if (llt.info() != Eigen::Success) continue;
        for (size_t j = 0; j < n; ++j) {
            auto z = Track::tlwh_to_xyah(detections[j].bbox);
            Eigen::Vector4d innovation = z - mean_proj;

            Eigen::Vector4d y = llt.solve(innovation);
            double sq_maha = innovation.dot(y);
            dist_matrix[i][j] = std::isfinite(sq_maha) && sq_maha >= 0 ? sq_maha : 1e5;
        }
    }

    return dist_matrix;
}

/** @brief Chặn cặp sai lớp/vượt ngưỡng rồi giải Hungarian và trả các chỉ số cục bộ. */
void linear_assignment(
    std::vector<std::vector<double>>& cost_matrix,
    const std::vector<Track*>& tracks,
    const std::vector<Detection>& detections,
    double max_distance,
    std::vector<std::pair<int, int>>& matches,
    std::vector<int>& unmatched_tracks,
    std::vector<int>& unmatched_detections)
{
    matches.clear();
    unmatched_tracks.clear();
    unmatched_detections.clear();

    if (cost_matrix.empty() || tracks.empty() || detections.empty()) {
        for (size_t i = 0; i < tracks.size(); ++i) unmatched_tracks.push_back(static_cast<int>(i));
        for (size_t j = 0; j < detections.size(); ++j) unmatched_detections.push_back(static_cast<int>(j));
        return;
    }

    size_t m = tracks.size();
    size_t n = detections.size();

    // Chặn class, NaN và ngưỡng trước solver để cặp lỗi không chiếm assignment tốt.
    constexpr double INFTY_COST = 1e5;
    for (size_t r = 0; r < m; ++r) {
        for (size_t c = 0; c < n; ++c) {
            if (tracks[r]->class_id() != detections[c].class_id || !std::isfinite(cost_matrix[r][c]) || cost_matrix[r][c] > max_distance) {
                cost_matrix[r][c] = INFTY_COST;
            }
        }
    }

    std::vector<int> assignment;
    HungarianAlgorithm::Solve(cost_matrix, assignment);

    // Chỉ số detection liên tục cho phép dùng mask thay cấu trúc cây.
    std::vector<bool> assigned_dets(n,false);
    for (size_t r = 0; r < m; ++r) {
        int c = assignment[r];
        if (c >= 0 && cost_matrix[r][c] <= max_distance) {
            matches.emplace_back(static_cast<int>(r), c);
            assigned_dets[c] = true;
        } else {
            unmatched_tracks.push_back(static_cast<int>(r));
        }
    }

    for (size_t c = 0; c < n; ++c) {
        if (!assigned_dets[c]) {
            unmatched_detections.push_back(static_cast<int>(c));
        }
    }
}

}
}
