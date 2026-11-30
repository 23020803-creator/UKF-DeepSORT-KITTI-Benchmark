/**
 * @file CudaPreprocess.hpp
 * @brief Khai báo frame GPU dùng chung và các hàm tiền xử lý CUDA.
 * @details Chỉ có triển khai khi bật USE_CUDA_PREPROCESS; mã CPU dùng khai báo trước của CudaFrame để giữ cùng chữ ký API.
 */
#pragma once
#ifdef USE_CUDA_PREPROCESS
#include <cuda_runtime_api.h>
#include <cstddef>
namespace ukf_deepsort {

/** @brief Chủ sở hữu ảnh GPU có pitch; main upload xong trước khi YOLO/ReID đọc. */
class CudaFrame {
public:
    /** @brief Giải phóng buffer ảnh GPU nếu đã được cấp phát. */
    ~CudaFrame();
    /** @brief Tạo chủ sở hữu buffer ảnh GPU; bản sao bị cấm để tránh giải phóng trùng. */
    CudaFrame() = default;
    /** @brief Cấm sao chép để không chia sẻ hoặc giải phóng trùng tài nguyên sở hữu. */
    CudaFrame(const CudaFrame&) = delete;
    /** @brief Cấm gán sao chép tài nguyên đang được sở hữu. */
    CudaFrame& operator=(const CudaFrame&) = delete;
    /**
     * @brief Sao chép frame BGR có stride lên GPU và chờ bản sao hoàn thành.
     * @param[in] source Con trỏ ảnh BGR host, còn hợp lệ đến khi hàm trả về.
     * @param[in] step Stride nguồn theo byte, tối thiểu width×3.
     * @param[in] width Chiều rộng ảnh theo pixel.
     * @param[in] height Chiều cao ảnh theo pixel.
     * @return true nếu copy và chờ stream hoàn tất; false khi input/CUDA lỗi.
     */
    bool upload(const unsigned char* source, size_t step, int width, int height);
    /** @brief Lấy con trỏ chỉ đọc tới buffer ảnh GPU; caller không sở hữu buffer. */
    const unsigned char* data() const { return data_; }
    /** @brief Lấy số byte giữa hai hàng liên tiếp trong buffer GPU. */
    size_t pitch() const { return pitch_; }
private:
    unsigned char* data_{nullptr}; ///< Ảnh BGR device sở hữu bởi CudaFrame.
    size_t pitch_{0}; ///< Stride device theo byte, có thể lớn hơn width×3.
    int width_{0}, height_{0}; ///< Kích thước đang cấp; đổi kích thước mới cấp lại buffer.
};
/**
 * @brief Gửi kernel letterbox/RGB/CHW của YOLO vào stream được chỉ định.
 * @param[in] frame Ảnh GPU đã upload, phải còn sống đến khi stream hoàn tất.
 * @param[in] width Chiều rộng ảnh gốc.
 * @param[in] height Chiều cao ảnh gốc.
 * @param[in] resized_w Chiều rộng vùng ảnh sau resize.
 * @param[in] resized_h Chiều cao vùng ảnh sau resize.
 * @param[in] pad_x Padding trái theo pixel tensor.
 * @param[in] pad_y Padding trên theo pixel tensor.
 * @param[out] output Buffer device đủ 3×640×640 float, không alias nguồn.
 * @param[in] stream Stream dùng chung với inference tiếp theo.
 * @return Trạng thái gửi kernel; caller vẫn phải chờ và kiểm lỗi thực thi.
 */
bool cuda_yolo(const CudaFrame& frame, int width, int height, int resized_w, int resized_h,
               int pad_x, int pad_y, float* output, cudaStream_t stream,
               int dst_w = 640, int dst_h = 640);
/**
 * @brief Gửi kernel crop/resize/chuẩn hóa ReID vào stream được chỉ định.
 * @param[in] frame Ảnh GPU đã upload và còn sống trong lúc kernel chạy.
 * @param[in] x Góc trái ROI theo pixel ảnh gốc.
 * @param[in] y Góc trên ROI theo pixel ảnh gốc.
 * @param[in] width Chiều rộng ROI hợp lệ trong ảnh.
 * @param[in] height Chiều cao ROI hợp lệ trong ảnh.
 * @param[out] output Buffer device đủ 3×128×128 float cho một slot.
 * @param[in] stream Stream dùng chung với inference tiếp theo.
 * @return Trạng thái gửi kernel; không bảo đảm GPU đã hoàn tất.
 */
bool cuda_reid(const CudaFrame& frame, int x, int y, int width, int height,
               float* output, cudaStream_t stream);
}
#else
namespace ukf_deepsort { class CudaFrame; }
#endif
