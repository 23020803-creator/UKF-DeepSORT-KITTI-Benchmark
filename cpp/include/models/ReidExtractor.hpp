/**
 * @file ReidExtractor.hpp
 * @brief Khai báo trích xuất feature ReID 256 chiều theo micro-batch.
 * @details Input [B,3,128,128], output [B,256], FP32 I/O; engine có thể dùng FP16 nội bộ. Chỉ gom crop trong cùng frame.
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

/** @brief Chủ sở hữu engine ReID và buffer micro-batch, không dùng đồng thời từ nhiều luồng. */
class ReidExtractor {
public:
    /**
     * @brief Nạp engine ReID, kiểm contract và cấp host buffer theo batch yêu cầu.
     * @param[in] engine_path Đường dẫn engine ReID FP32 I/O.
     * @param[in] batch Micro-batch tối đa mỗi lượt; phải nằm trong profile và hỗ trợ tail batch 1.
     * @throws std::runtime_error Nếu engine/shape/batch không được hỗ trợ.
     */
    explicit ReidExtractor(const std::string& engine_path, int batch = 1);

    /**
     * @brief Trích xuất feature cho các crop hợp lệ cùng frame và gán về detection gốc.
     * @param[in] image Frame BGR CV_8UC3 trên ảnh gốc.
     * @param[in,out] detections Xóa feature cũ; điền feature chuẩn hóa cho crop hợp lệ.
     * @param[in] gpu nullptr để preprocess CPU; hoặc frame GPU khớp image, không chuyển sở hữu.
     * @throws std::runtime_error Nếu ảnh/runtime/shape/inference không hợp lệ.
     */
    void extract(const cv::Mat& image, std::vector<Detection>& detections, const CudaFrame* gpu = nullptr);

    /**
     * @brief Trích xuất một crop bằng cùng đường xử lý của danh sách detection.
     * @param[in] crop Ảnh BGR CV_8UC3 của một đối tượng.
     * @return Feature L2 256 chiều; rỗng nếu crop rỗng hoặc output feature lỗi.
     * @throws std::runtime_error Nếu runtime hoặc suy luận thất bại.
     */
    std::vector<float> extract_crop(const cv::Mat& crop);

    /** @brief Kiểm tra engine đã được tạo; contract được xác nhận ở bước cấu hình. */
    inline bool is_valid() const { return engine_ && engine_->is_valid(); }

private:
    std::unique_ptr<TrtEngine> engine_; ///< Engine/context/buffer GPU được sở hữu duy nhất.

    int input_w_{128}; ///< Chiều rộng tensor crop theo pixel.
    int input_h_{128}; ///< Chiều cao tensor crop theo pixel.
    int feat_dim_{256}; ///< Số chiều embedding đầu ra của model.
    int batch_size_{1}; ///< Micro-batch yêu cầu, mặc định 1; không vượt max profile.

    std::vector<float> input_buffer_; ///< Tensor host FP32 [B,3,128,128], dùng cho đường CPU.
    std::vector<float> output_buffer_; ///< Output host [B,256], được đọc sau khi inference đồng bộ.

    /**
     * @brief Resize crop về 128×128, đổi RGB/CHW và chuẩn hóa ImageNet trên CPU.
     * @param[in] crop ROI BGR 8-bit hợp lệ; có thể không liên tục theo hàng.
     * @param[out] destination Buffer host đủ 3×128×128 float cho một slot.
     */
    void preprocess_crop(const cv::Mat& crop, float* destination);
};

}
