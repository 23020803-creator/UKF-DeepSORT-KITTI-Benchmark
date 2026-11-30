/**
 * @file Visualizer.cpp
 * @brief Vẽ kết quả theo dõi với màu ổn định theo ID.
 * @details Chỉ giữ lịch sử các ID có trong lần vẽ hiện tại; mỗi quỹ đạo lưu tối đa 30 điểm.
 */
#include "utils/Visualizer.hpp"
#include <string>
#include <set>

namespace ukf_deepsort {

/** @brief Khởi tạo bảng màu dùng để hiển thị ID. */
Visualizer::Visualizer() {

    color_palette_ = {
        cv::Scalar(255, 56, 56),   cv::Scalar(255, 157, 151), cv::Scalar(255, 112, 31),
        cv::Scalar(255, 178, 29),  cv::Scalar(207, 210, 49),  cv::Scalar(72, 249, 10),
        cv::Scalar(146, 204, 23),  cv::Scalar(61, 219, 134),  cv::Scalar(26, 147, 52),
        cv::Scalar(0, 212, 187),   cv::Scalar(44, 153, 168),  cv::Scalar(0, 194, 255),
        cv::Scalar(52, 69, 147),   cv::Scalar(100, 115, 255), cv::Scalar(0, 24, 236),
        cv::Scalar(132, 56, 255),  cv::Scalar(82, 0, 133),    cv::Scalar(203, 56, 255),
        cv::Scalar(255, 149, 200), cv::Scalar(255, 55, 199)
    };
}

/** @brief Chọn màu ổn định bằng ID modulo kích thước bảng màu. */
cv::Scalar Visualizer::get_color(int id) const {
    if (color_palette_.empty()) return cv::Scalar(0, 255, 0);
    return color_palette_[static_cast<size_t>(id) % color_palette_.size()];
}

/** @brief Vẽ bbox, ID, đuôi quỹ đạo và FPS trực tiếp lên ảnh BGR. */
void Visualizer::draw(cv::Mat& image, const std::vector<TrackResult>& results, double fps) {
    if (image.empty()) return;

    // Xóa lịch sử ID không xuất hiện để bộ nhớ không tăng mãi theo số track từng tạo.
    std::set<int> active;
    for (const auto& r : results) active.insert(r.track_id);
    for (auto it = trajectories_.begin(); it != trajectories_.end();) {
        if (!active.count(it->first)) it = trajectories_.erase(it); else ++it;
    }
    for (const auto& res : results) {
        cv::Scalar color = get_color(res.track_id);
        cv::Rect rect(static_cast<int>(res.bbox.x), static_cast<int>(res.bbox.y),
                      static_cast<int>(res.bbox.w), static_cast<int>(res.bbox.h));

        cv::rectangle(image, rect, color, 2);

        cv::Point center(static_cast<int>(res.bbox.cx()), static_cast<int>(res.bbox.cy()));
        // Mỗi ID giữ tối đa 30 tâm hộp; frame mất detection sẽ mất lịch sử khi vẽ lần sau.
        auto& pts = trajectories_[res.track_id];
        pts.push_back(center);
        if (pts.size() > 30) pts.pop_front();

        for (size_t i = 1; i < pts.size(); ++i) {
            cv::line(image, pts[i - 1], pts[i], color, 2);
        }

        std::string cls_str = traffic_class_name(res.class_id);
        std::string label = "ID:" + std::to_string(res.track_id) + " " + cls_str;

        int baseLine = 0;
        cv::Size label_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
        int top = std::max(rect.y, label_size.height);

        cv::rectangle(image, cv::Point(rect.x, top - label_size.height),
                             cv::Point(rect.x + label_size.width, top + baseLine), color, cv::FILLED);
        cv::putText(image, label, cv::Point(rect.x, top),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
    }

    // Nhãn là FPS caller truyền vào, không tự đo throughput tại visualizer.
    if (fps > 0.0) {
        std::string fps_text = "FPS: " + std::to_string(static_cast<int>(fps));
        cv::putText(image, fps_text, cv::Point(20, 40),
                    cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);
    }
}

}
