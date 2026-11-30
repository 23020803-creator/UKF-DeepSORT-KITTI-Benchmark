/**
 * @file Track.hpp
 * @brief Khai báo một quỹ đạo với UKF, ngoại hình và trạng thái vòng đời.
 * @details Track sở hữu bộ lọc và feature làm mượt; tracker sở hữu các đối tượng Track.
 */
#pragma once

#include "utils/Types.hpp"
#include "core/UKF.hpp"
#include <vector>
#include <memory>

namespace ukf_deepsort {

/** @brief Một quỹ đạo sở hữu UKF và feature EMA, chuyển trạng thái tạm thời → xác nhận → xóa. */
class Track {
public:
    /**
     * @brief Khởi tạo UKF, ngoại hình và chính sách vòng đời của một track.
     * @param[in] fps FPS nguồn dùng để đặt dt UKF.
     * @param[in] track_id ID cấp bởi tracker.
     * @param[in] class_id Mã lớp COCO.
     * @param[in] bbox Observation TLWH ban đầu theo pixel.
     * @param[in] feature Feature ban đầu; có thể rỗng.
     * @param[in] n_init Số observation để xác nhận, được chặn tối thiểu 1.
     * @param[in] max_age Số bước mất dấu cho phép, được chặn tối thiểu 1.
     */
    Track(double fps, int track_id, int class_id, const BBox& bbox, const std::vector<float>& feature, int n_init = 3, int max_age = 30);

    /**
     * @brief Dự đoán UKF rồi tăng tuổi track và số bước mất dấu.
     * @param[in] H_camera Transform CMC 2×3 hoặc ma trận rỗng.
     */
    void predict(const cv::Mat& H_camera = cv::Mat());
    /**
     * @brief Correction UKF, cập nhật observation, feature và bộ đếm xác nhận.
     * @param[in] bbox Observation TLWH hợp lệ theo pixel.
     * @param[in] feature Feature 256 chiều hợp lệ hoặc rỗng để giữ ngoại hình cũ.
     * @param[in] img_w Chiều rộng ảnh dùng để bảo vệ feature sát biên.
     * @param[in] img_h Chiều cao ảnh dùng để bảo vệ feature sát biên.
     */
    void update(const BBox& bbox, const std::vector<float>& feature, int img_w, int img_h);
    /** @brief Xóa track tạm thời hoặc track đã mất dấu quá max_age. */
    void mark_missed();

    /** @brief Kiểm tra track còn ở giai đoạn chờ xác nhận. */
    inline bool is_tentative() const { return state_ == TrackState::TENTATIVE; }
    /** @brief Kiểm tra track đã đạt số lần quan sát cần thiết. */
    inline bool is_confirmed() const { return state_ == TrackState::CONFIRMED; }
    /** @brief Kiểm tra track đã được đánh dấu chờ xóa. */
    inline bool is_deleted() const { return state_ == TrackState::DELETED; }

    /** @brief Đổi mean UKF từ XYAH sang bbox TLWH liên tục, chưa clip theo ảnh. */
    BBox to_tlwh() const;

    /** @brief Lấy ID của quỹ đạo trong sequence hiện tại. */
    inline int track_id() const { return track_id_; }
    /** @brief Lấy mã lớp COCO của quỹ đạo. */
    inline int class_id() const { return class_id_; }
    /** @brief Lấy trạng thái vòng đời hiện tại. */
    inline TrackState state() const { return state_; }
    /** @brief Lấy tổng số observation đã ghi nhận, gồm lần khởi tạo. */
    inline int hits() const { return hits_; }
    /** @brief Lấy tuổi track theo số bước frame, bắt đầu từ 1. */
    inline int age() const { return age_; }
    /** @brief Lấy số bước dự đoán kể từ lần cập nhật observation gần nhất. */
    inline int time_since_update() const { return time_since_update_; }
    /** @brief Lấy tham chiếu chỉ đọc đến feature ngoại hình đã làm mượt. */
    inline const std::vector<float>& smooth_feature() const { return smooth_feature_; }
    /** @brief Truy cập bộ lọc do track sở hữu; overload không const cho phép sửa trạng thái. */
    inline const TrackUKF& ukf() const { return ukf_; }
    /** @brief Truy cập bộ lọc do track sở hữu; overload không const cho phép sửa trạng thái. */
    inline TrackUKF& ukf() { return ukf_; }
    /** @brief Lấy bbox observation được lưu gần nhất. */
    inline const BBox& last_bbox() const { return last_bbox_; }

    /** @brief Đổi TLWH thành [tâm x, tâm y, tỷ lệ rộng/cao, chiều cao]. */
    static TrackUKF::MeasurementVector tlwh_to_xyah(const BBox& bbox);

private:
    int track_id_{0}; ///< ID được tracker cấp, không đổi trong đời track.
    int class_id_{0}; ///< Class COCO giữ từ lúc tạo track.
    TrackUKF ukf_; ///< Bộ lọc thuộc quyền sở hữu của track.

    BBox last_bbox_; ///< Observation lưu gần nhất, khác bbox dự đoán hiện tại.
    std::vector<float> smooth_feature_; ///< Feature EMA đã L2, có thể rỗng.

    int hits_{1}; ///< Tổng số observation, bắt đầu bằng lần khởi tạo.
    int age_{1}; ///< Số bước frame đã sống, gồm frame tạo track.
    int time_since_update_{0}; ///< Số bước dự đoán từ observation gần nhất.
    TrackState state_{TrackState::TENTATIVE}; ///< Trạng thái vòng đời hiện tại.

    int n_init_{3}; ///< Số observation để xác nhận.
    int max_age_{30}; ///< Xóa track xác nhận khi time_since_update > max_age.
};

}
