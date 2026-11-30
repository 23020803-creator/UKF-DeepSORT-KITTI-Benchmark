/**
 * @file YoloDetector.hpp
 * @brief Khai báo detector YOLO và NMS theo 6 lớp giao thông.
 * @details Hỗ trợ engine 80 lớp COCO (ánh xạ về 6 lớp giao thông 0..5) hoặc engine 6 lớp giao thông trực tiếp (0: Person, 1: Bicycle, 2: Car, 3: Motorbike, 4: Bus, 5: Truck).
 */
#pragma once

#include "models/TrtEngine.hpp"
#include "models/CudaPreprocess.hpp"
#include "utils/Types.hpp"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>
#include <memory>

namespace ukf_deepsort {

/** @brief Detector cho 6 lớp giao thông, dùng CPU hoặc CUDA preprocessing với cùng contract model. */
class YoloDetector {
public:
    /**
     * @brief Nạp engine YOLO và kiểm contract FP32 cho 6 lớp giao thông hoặc 80 lớp COCO.
     * @param[in] engine_path Đường dẫn engine YOLO với contract được hỗ trợ.
     * @param[in] conf_thresh Ngưỡng score class để giữ detection.
     * @param[in] nms_thresh Ngưỡng IoU để suppress hộp cùng lớp.
     * @throws std::runtime_error Nếu engine không đúng contract.
     */
    explicit YoloDetector(const std::string& engine_path, float conf_thresh = 0.55f, float nms_thresh = 0.45f);

    /**
     * @brief Chạy tiền xử lý CPU/CUDA, inference và decode/NMS trên cùng frame.
     * @param[in] image Frame BGR CV_8UC3 trên ảnh gốc.
     * @param[in] gpu Frame GPU tương ứng hoặc nullptr để preprocess CPU; không sở hữu.
     * @return Detection thuộc 6 lớp giao thông (0..5) sau NMS; rỗng có nghĩa không có detection đạt ngưỡng.
     * @throws std::runtime_error Nếu input/runtime hoặc suy luận lỗi.
     */
    std::vector<Detection> detect(const cv::Mat& image, const CudaFrame* gpu = nullptr);

    /** @brief Kiểm tra engine đã được tạo; contract được xác nhận ở bước cấu hình. */
    inline bool is_valid() const { return engine_ && engine_->is_valid(); }

private:
    std::unique_ptr<TrtEngine> engine_; ///< Engine YOLO do detector sở hữu.
    float conf_thresh_{0.55f}; ///< Ngưỡng score class trước NMS.
    float nms_thresh_{0.45f}; ///< Ngưỡng IoU suppress cùng class.

    int input_w_{640}; ///< Chiều rộng input model theo pixel.
    int input_h_{640}; ///< Chiều cao input model theo pixel.
    int num_classes_{80}; ///< Số lớp trong output tensor của engine (6 hoặc 80).
    int num_anchors_{8400}; ///< Tổng số anchor theo kích thước input.

    std::vector<float> input_buffer_; ///< Host RGB/CHW FP32 [1,3,640,640].
    std::vector<float> output_buffer_; ///< Host FP32 [1,84,8400], layout kênh trước vị trí.

    /**
     * @brief Letterbox 640×640, padding 114 rồi đổi RGB/CHW và chia 255 trên CPU.
     * @param[in] image Frame BGR 8-bit hợp lệ.
     * @param[out] scale Tỷ lệ resize dùng khi đổi bbox về ảnh gốc.
     * @param[out] pad_x Padding trái theo pixel tensor 640×640.
     * @param[out] pad_y Padding trên theo pixel tensor 640×640.
     */
    void preprocess(const cv::Mat& image, float& scale, int& pad_x, int& pad_y);
    /**
     * @brief Giải mã layout [1,84,8400], đổi bbox về ảnh gốc và NMS theo lớp.
     * @param[in] image Ảnh gốc cung cấp giới hạn clip bbox.
     * @param[in] scale Tỷ lệ resize của lần preprocess tương ứng.
     * @param[in] pad_x Padding trái đã dùng.
     * @param[in] pad_y Padding trên đã dùng.
     * @return Detection lớp người/xe sau clip và NMS theo lớp.
     */
    std::vector<Detection> postprocess(const cv::Mat& image, float scale, int pad_x, int pad_y);
    /**
     * @brief Giữ hộp có score cao và loại hộp chồng lấp vượt ngưỡng trong cùng lớp.
     * @param[in,out] dets Danh sách được sắp xếp theo score rồi thay bằng các hộp giữ lại.
     * @param[in] nms_thresh Ngưỡng IoU suppress giữa các hộp cùng class.
     */
    static void nms(std::vector<Detection>& dets, float nms_thresh);
};

}
