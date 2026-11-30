/**
 * @file Track.cpp
 * @brief Cập nhật chuyển động, feature và vòng đời của một quỹ đạo.
 * @details Các luật soft reboot, giới hạn vận tốc và bảo vệ feature sát biên là heuristic hiện có, cần đánh giá theo dữ liệu triển khai.
 */
#include "core/Track.hpp"
#include <cmath>
#include <numeric>
#include "utils/Validation.hpp"

namespace ukf_deepsort {

/** @brief Đổi TLWH thành [tâm x, tâm y, tỷ lệ rộng/cao, chiều cao]. */
TrackUKF::MeasurementVector Track::tlwh_to_xyah(const BBox& bbox) {
    TrackUKF::MeasurementVector meas;
    meas(0) = bbox.x + bbox.w * 0.5;
    meas(1) = bbox.y + bbox.h * 0.5;
    meas(2) = (bbox.h > 1e-4f) ? (bbox.w / bbox.h) : 1.0;
    meas(3) = bbox.h;
    return meas;
}

/** @brief Đổi mean UKF từ XYAH sang bbox TLWH liên tục, chưa clip theo ảnh. */
BBox Track::to_tlwh() const {
    /** @brief Truy cập vector trạng thái 8 chiều của bộ lọc. */
    const auto& mean = ukf_.mean();
    /** @brief Truy cập vector trạng thái 8 chiều của bộ lọc. */
    double cx = mean(0);
    /** @brief Truy cập vector trạng thái 8 chiều của bộ lọc. */
    double cy = mean(1);
    /** @brief Truy cập vector trạng thái 8 chiều của bộ lọc. */
    double a  = mean(2);
    /** @brief Truy cập vector trạng thái 8 chiều của bộ lọc. */
    double h  = mean(3);
    double w  = a * h;

    float x = static_cast<float>(cx - w * 0.5);
    float y = static_cast<float>(cy - h * 0.5);
    /** @brief Khởi tạo bbox theo tọa độ TLWH liên tục tính bằng pixel. */
    return BBox(x, y, static_cast<float>(w), static_cast<float>(h));
}

/** @brief Khởi tạo UKF, ngoại hình và chính sách vòng đời của một track. */
Track::Track(double fps, int track_id, int class_id, const BBox& bbox, const std::vector<float>& feature, int n_init, int max_age)
    : track_id_(track_id), class_id_(class_id), ukf_(fps), last_bbox_(bbox), n_init_(std::max(1, n_init)), max_age_(std::max(1, max_age)) {

    /** @brief Đặt mean từ observation XYAH, vận tốc ban đầu bằng 0 và khởi tạo covariance. */
    ukf_.initiate(tlwh_to_xyah(bbox));
    // Trường hợp chỉ cần một observation phải được xác nhận ngay ở constructor.
    if (n_init_ == 1) state_ = TrackState::CONFIRMED;

    // Chỉ cập nhật ngoại hình từ embedding hợp lệ; rỗng không có nghĩa vector zero.
    if (valid_feature(feature)) {
        smooth_feature_ = feature;

        double sum_sq = 0.0;
        for (float v : smooth_feature_) sum_sq += v * v;
        double norm = std::sqrt(sum_sq);
        if (norm > 1e-6) {
            for (float& v : smooth_feature_) v /= static_cast<float>(norm);
        }
    }
}

/** @brief Dự đoán UKF rồi tăng tuổi track và bộ đếm mất dấu. */
void Track::predict(const cv::Mat& H_camera) {
    /** @brief Dự đoán UKF rồi tăng tuổi track và bộ đếm mất dấu. */
    ukf_.predict(H_camera);
    age_++;
    time_since_update_++;
}

/** @brief Cập nhật UKF, ngoại hình và số lần quan sát của track. */
void Track::update(const BBox& bbox, const std::vector<float>& feature, int img_w, int img_h) {
    /** @brief Đổi TLWH thành [tâm x, tâm y, tỷ lệ rộng/cao, chiều cao]. */
    auto meas = tlwh_to_xyah(bbox);

    /** @brief Truy cập vector trạng thái 8 chiều của bộ lọc. */
    double current_w = ukf_.mean()(2) * ukf_.mean()(3);
    double new_w = bbox.w;

    /** @brief Truy cập vector trạng thái 8 chiều của bộ lọc. */
    double old_vx = ukf_.mean()(4);
    /** @brief Truy cập vector trạng thái 8 chiều của bộ lọc. */
    double old_vy = ukf_.mean()(5);

    // Soft reboot khi kích thước đổi mạnh hoặc track vừa được tìm lại.
    if (new_w > 1.5 * current_w || new_w < 0.6 * current_w || time_since_update_ > 1) {

        // Reset các chiều quan sát và tương quan chéo; giữ block vận tốc còn lại.
        for (int i=0;i<4;++i) {
            ukf_.covariance().row(i).setZero();
            ukf_.covariance().col(i).setZero();
        }
        ukf_.covariance()(0, 0) = std::pow(2.0 * meas(3), 2.0);
        ukf_.covariance()(1, 1) = std::pow(2.0 * meas(3), 2.0);
        ukf_.covariance()(2, 2) = 1e-1;
        ukf_.covariance()(3, 3) = std::pow(1.0 * meas(3), 2.0);
    }

    /** @brief Cập nhật UKF, ngoại hình và số lần quan sát của track. */
    ukf_.update(meas);
    last_bbox_ = bbox;

    /** @brief Truy cập vector trạng thái 8 chiều của bộ lọc. */
    double new_vx = ukf_.mean()(4);
    /** @brief Truy cập vector trạng thái 8 chiều của bộ lọc. */
    double new_vy = ukf_.mean()(5);

    // Heuristic giới hạn thay đổi vận tốc hiện theo kích thước hộp; chưa scale theo dt.
    double max_acc_x = 0.15 * bbox.w;
    double max_acc_y = 0.15 * bbox.h;

    if (std::abs(new_vx - old_vx) > max_acc_x) {
        ukf_.mean()(4) = old_vx + (new_vx > old_vx ? max_acc_x : -max_acc_x);
    }
    if (std::abs(new_vy - old_vy) > max_acc_y) {
        ukf_.mean()(5) = old_vy + (new_vy > old_vy ? max_acc_y : -max_acc_y);
    }
    if (std::abs(old_vy) > 5.0 && (old_vy * ukf_.mean()(5) < 0)) {
        ukf_.mean()(5) = 0.0;
    }

    // Chỉ cập nhật ngoại hình từ embedding hợp lệ; rỗng không có nghĩa vector zero.
    if (valid_feature(feature)) {
        float margin = 15.0f;
        bool is_safe_inside = (bbox.x > margin && bbox.y > margin &&
                               bbox.x + bbox.w < img_w - margin &&
                               bbox.y + bbox.h < img_h - margin);

        // Bỏ cập nhật appearance gần biên để giảm ảnh hưởng crop bị cắt.
        if (is_safe_inside) {
            std::vector<float> norm_feat = feature;
            double sum_sq = 0.0;
            for (float v : norm_feat) sum_sq += v * v;
            double norm = std::sqrt(sum_sq);
            if (norm > 1e-6) {
                for (float& v : norm_feat) v /= static_cast<float>(norm);
            }

            if (smooth_feature_.empty()) {
                smooth_feature_ = norm_feat;
            } else {
                // EMA giữ 90% feature cũ rồi chuẩn hóa lại để dùng dot product như cosine.
                float alpha = 0.9f;
                for (size_t i = 0; i < smooth_feature_.size() && i < norm_feat.size(); ++i) {
                    smooth_feature_[i] = alpha * smooth_feature_[i] + (1.0f - alpha) * norm_feat[i];
                }

                sum_sq = 0.0;
                for (float v : smooth_feature_) sum_sq += v * v;
                norm = std::sqrt(sum_sq);
                if (norm > 1e-6) {
                    for (float& v : smooth_feature_) v /= static_cast<float>(norm);
                }
            }
        }
    }

    hits_++;
    time_since_update_ = 0;
    if (state_ == TrackState::TENTATIVE && hits_ >= n_init_) {
        state_ = TrackState::CONFIRMED;
    }
}

/** @brief Xóa track tạm thời hoặc track đã mất dấu quá max_age. */
void Track::mark_missed() {
    if (state_ == TrackState::TENTATIVE) {
        state_ = TrackState::DELETED;
    } else if (time_since_update_ > max_age_) {
        state_ = TrackState::DELETED;
    }
}

}
