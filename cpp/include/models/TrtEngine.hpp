/**
 * @file TrtEngine.hpp
 * @brief Khai báo wrapper TensorRT 8.2 với quyền sở hữu tài nguyên duy nhất.
 * @details Hỗ trợ explicit batch, tối đa một profile, một input và một output FP32 linear trên device. infer() có chờ hoàn tất; một instance không dùng đồng thời từ nhiều luồng.
 */
#pragma once
#include <string>
#include <vector>
#include <cstddef>
#ifdef USE_TENSORRT
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#endif
namespace ukf_deepsort {

/** @brief Chủ sở hữu duy nhất của engine/context/stream/buffer; infer() có đồng bộ hoàn tất. */
class TrtEngine {
public:
    /**
     * @brief Nạp engine và tạo tài nguyên CUDA/TensorRT với quyền sở hữu duy nhất.
     * @param[in] path Đường dẫn engine đã build trên thiết bị/SDK tương thích.
     * @note Khi nạp lỗi, is_valid() là false; caller kiểm configure() trước khi infer().
     */
    explicit TrtEngine(const std::string& path);
    /** @brief Chờ công việc đang chạy và giải phóng buffer, context, engine, runtime, stream. */
    ~TrtEngine();
    /** @brief Cấm sao chép để không chia sẻ hoặc giải phóng trùng tài nguyên sở hữu. */
    TrtEngine(const TrtEngine&) = delete;
    /** @brief Cấm gán sao chép tài nguyên đang được sở hữu. */
    TrtEngine& operator=(const TrtEngine&) = delete;
    /** @brief Kiểm tra engine đã được tạo; contract được xác nhận ở bước cấu hình. */
    bool is_valid() const { return valid_; }
    /**
     * @brief Kiểm contract shape/profile và cấp device buffer theo batch tối đa.
     * @param[in] input Shape input mong đợi; chiều đầu biểu diễn batch.
     * @param[in] output Shape output mong đợi; chiều đầu thay theo batch thực.
     * @return true nếu contract hợp lệ, buffer được cấp và batch trở về 1.
     * @note Có thể dùng RAM GPU theo max profile dù lượt chạy chỉ chọn batch nhỏ.
     */
    bool configure(const std::vector<int>& input, const std::vector<int>& output);
    /**
     * @brief Đặt batch thực, xác nhận shape input/output và bảo đảm capacity buffer.
     * @param[in] batch Batch thực nằm trong min/max profile đã xác nhận.
     * @return true nếu shape input/output resolve đúng và buffer đủ; false nếu lỗi.
     */
    bool set_batch(int batch);
    /** @brief Lấy batch tối đa của profile sau khi configure() thành công. */
    int max_batch() const { return max_batch_; }
    /**
     * @brief Thực hiện suy luận và chờ output host sẵn sàng trước khi trả về.
     * @param[in] input Buffer host FP32 nếu device=false; bị bỏ qua nếu device=true.
     * @param[in] inputs Capacity input theo số float, không phải byte.
     * @param[out] output Buffer host nhận output FP32, còn sống đến khi hàm trả về.
     * @param[in] outputs Capacity output theo số float, không phải byte.
     * @param[in] device true khi kernel đã ghi vào device_input() trên cùng stream.
     * @return true nếu enqueue, copy và chờ đều thành công; output lỗi không được sử dụng.
     * @note Hàm blocking với caller, không an toàn khi gọi đồng thời trên một instance.
     */
    bool infer(const float* input, size_t inputs, float* output, size_t outputs, bool device = false);
    /** @brief Lấy kích thước input hiện tại theo byte; index khác 0 trả 0. */
    size_t get_input_size(int index = 0) const;
    /** @brief Lấy kích thước output hiện tại theo byte; index khác 0 trả 0. */
    size_t get_output_size(int index = 0) const;
#ifdef USE_TENSORRT
    /** @brief Lấy stream do engine sở hữu để xếp kernel tiền xử lý đúng thứ tự. */
    cudaStream_t stream() const { return stream_; }
    /** @brief Lấy buffer input GPU sau configure(); caller không giải phóng hoặc giữ qua đổi buffer. */
    float* device_input() { return static_cast<float*>(buffers_[input_idx_]); }
#endif
private:
    bool valid_{false}, configured_{false}; ///< valid: đã tạo tài nguyên; configured: đã xác nhận contract.
    int input_idx_{-1}, output_idx_{-1}, min_batch_{1}, max_batch_{1}; ///< Chỉ số binding và miền batch của profile 0.
    std::vector<int> input_shape_, output_shape_; ///< Shape contract; chiều đầu thay theo batch thực.
    size_t input_count_{0}, output_count_{0}; ///< Số float đang dùng, không phải số byte hay capacity tối đa.
#ifdef USE_TENSORRT
    nvinfer1::IRuntime* runtime_{nullptr}; ///< Tài nguyên TensorRT sở hữu riêng, hủy trong destructor.
    nvinfer1::ICudaEngine* engine_{nullptr}; ///< Engine đã deserialize, sống lâu hơn context.
    nvinfer1::IExecutionContext* context_{nullptr}; ///< Context duy nhất, không chạy đồng thời nhiều caller.
    cudaStream_t stream_{nullptr}; ///< Stream non-blocking riêng cho preprocess/inference theo thứ tự.
    std::vector<void*> buffers_; ///< Buffer GPU sở hữu theo chỉ số binding.
    std::vector<size_t> capacities_; ///< Capacity đã cấp theo byte cho từng buffer.
    /** @brief Chỉ tăng capacity khi cần, tái sử dụng buffer nếu đã đủ kích thước. */
    bool allocate();
#endif
};
}
