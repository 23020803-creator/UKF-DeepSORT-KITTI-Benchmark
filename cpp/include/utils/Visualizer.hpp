/**
 * @file Visualizer.hpp
 * @brief Khai báo vẽ bbox, ID và lịch sử quỹ đạo lên frame.
 * @details draw() sửa trực tiếp ảnh đầu vào; không mở cửa sổ và không lưu video.
 */
#pragma once

#include "utils/Types.hpp"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <map>
#include <deque>

namespace ukf_deepsort {

/** @brief Bộ vẽ có lịch sử ID; sửa ảnh caller truyền vào và giữ tối đa 30 điểm mỗi ID. */
class Visualizer {
public:
    /** @brief Khởi tạo bảng màu dùng để hiển thị ID. */
    Visualizer();

    /**
     * @brief Vẽ bbox, ID, đuôi quỹ đạo và FPS trực tiếp lên ảnh BGR.
     * @param[in,out] image Frame BGR bị vẽ trực tiếp; caller không dùng đồng thời cho CMC.
     * @param[in] results Các kết quả cần hiển thị.
     * @param[in] fps FPS để vẽ nhãn; giá trị không dương sẽ ẩn nhãn FPS.
     */
    void draw(cv::Mat& image, const std::vector<TrackResult>& results, double fps = -1.0);

private:
    std::map<int, std::deque<cv::Point>> trajectories_; ///< Các ID đang hiển thị; mỗi deque tối đa 30 điểm.
    std::vector<cv::Scalar> color_palette_; ///< Bảng màu BGR chọn lặp theo ID.

    /** @brief Chọn màu ổn định bằng ID modulo kích thước bảng màu. */
    cv::Scalar get_color(int id) const;
};

}
