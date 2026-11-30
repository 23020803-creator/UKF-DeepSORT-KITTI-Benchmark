/**
 * @file TrtEngine.cpp
 * @brief Nạp engine, xác thực binding và thực hiện suy luận có kiểm tra lỗi.
 * @details Buffer được sở hữu bởi wrapper; đặt shape thực trước khi suy luận và không đọc output nếu enqueue/copy/sync thất bại.
 */
#include "models/TrtEngine.hpp"
#include "utils/Profiling.hpp"
#include <fstream>
#include <iostream>
#include <limits>
namespace ukf_deepsort {
#ifdef USE_TENSORRT
namespace {
/** @brief Logger sống trong suốt vòng đời các đối tượng TensorRT trong tiến trình. */
class Logger final : public nvinfer1::ILogger {
    /** @brief Chuyển cảnh báo và lỗi TensorRT sang luồng stderr. */
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << message << '\n';
    }
} logger;
/** @brief Báo lỗi CUDA và trả trạng thái thành công cho caller. */
bool cuda_ok(cudaError_t status) {
    if (status == cudaSuccess) return true;
    std::cerr << "[CUDA] " << cudaGetErrorString(status) << '\n'; return false;
}
/** @brief Tính số phần tử của shape đã resolve; trả 0 nếu còn chiều lỗi hoặc tràn số. */
size_t volume(nvinfer1::Dims dims) {
    size_t size = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0 || size > std::numeric_limits<size_t>::max() / size_t(dims.d[i])) return 0;
        size *= dims.d[i];
    }
    return dims.nbDims > 0 ? size : 0;
}
/** @brief So shape thực với contract, thay chiều đầu bằng batch đang dùng. */
bool matches(nvinfer1::Dims dims, const std::vector<int>& expected, int batch) {
    if (dims.nbDims != int(expected.size())) return false;
    for (int i = 0; i < dims.nbDims; ++i)
        if (dims.d[i] != (i == 0 ? batch : expected[i])) return false;
    return true;
}
}
#endif
/** @brief Nạp engine và tạo tài nguyên CUDA/TensorRT với quyền sở hữu duy nhất. */
TrtEngine::TrtEngine(const std::string& path) {
#ifdef USE_TENSORRT
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0) { std::cerr << "Cannot read engine: " << path << '\n'; return; }
    std::vector<char> bytes(static_cast<size_t>(file.tellg()));
    file.seekg(0);
    if (!file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) return;
    runtime_ = nvinfer1::createInferRuntime(logger);
    if (!runtime_) return;
    // Engine phải được build tương thích thiết bị/TensorRT đích; deserialize có thể lỗi.
    engine_ = runtime_->deserializeCudaEngine(bytes.data(), bytes.size());
    if (!engine_ || engine_->hasImplicitBatchDimension() || engine_->getNbOptimizationProfiles() > 1 || engine_->getNbBindings() != 2) {
        std::cerr << "Require explicit batch, one input/output, at most one profile\n"; return;
    }
    // FP16 bên trong engine vẫn có thể dùng I/O FP32; kiểm metadata thay vì suy từ tên file.
    for (int i = 0; i < 2; ++i) {
        if (engine_->isShapeBinding(i) || !engine_->isExecutionBinding(i) ||
            engine_->getLocation(i) != nvinfer1::TensorLocation::kDEVICE ||
            engine_->getBindingDataType(i) != nvinfer1::DataType::kFLOAT ||
            engine_->getBindingFormat(i) != nvinfer1::TensorFormat::kLINEAR) {
            std::cerr << "Require device linear FP32 execution bindings\n"; return;
        }
        (engine_->bindingIsInput(i) ? input_idx_ : output_idx_) = i;
        std::cout << "[binding] " << engine_->getBindingName(i) << " FP32 [";
        auto dims = engine_->getBindingDimensions(i);
        for (int d = 0; d < dims.nbDims; ++d) std::cout << (d ? "," : "") << dims.d[d];
        std::cout << "]\n";
    }
    if (input_idx_ < 0 || output_idx_ < 0) return;
    context_ = engine_->createExecutionContext();
    if (!context_ || !cuda_ok(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking))) return;
    buffers_.resize(2, nullptr); capacities_.resize(2, 0); valid_ = true;
#else
    (void)path; std::cerr << "TensorRT disabled: inference unavailable\n";
#endif
}
/** @brief Chờ công việc đang chạy và giải phóng buffer, context, engine, runtime, stream. */
TrtEngine::~TrtEngine() {
#ifdef USE_TENSORRT
    // Chờ công việc trước khi hủy bộ nhớ mà GPU có thể còn tham chiếu.
    if (stream_) cudaStreamSynchronize(stream_);
    for (void* buffer : buffers_) if (buffer) cudaFree(buffer);
    if (context_) context_->destroy();
    if (engine_) engine_->destroy();
    if (runtime_) runtime_->destroy();
    if (stream_) cudaStreamDestroy(stream_);
#endif
}
/** @brief Kiểm contract shape/profile và cấp device buffer theo batch tối đa. */
bool TrtEngine::configure(const std::vector<int>& input, const std::vector<int>& output) {
#ifdef USE_TENSORRT
    if (!valid_ || input.empty() || output.empty()) return false;
    input_shape_ = input; output_shape_ = output;
    auto dims = engine_->getBindingDimensions(input_idx_);
    if (dims.nbDims != int(input.size())) return false;
    bool dynamic = dims.d[0] == -1;
    for (int i = 1; i < dims.nbDims; ++i) if (dims.d[i] != input[i]) return false;
    // Chỉ chiều batch được động; các chiều C/H/W phải khớp contract cố định.
    if (dynamic) {
        auto lo = engine_->getProfileDimensions(input_idx_, 0, nvinfer1::OptProfileSelector::kMIN);
        auto hi = engine_->getProfileDimensions(input_idx_, 0, nvinfer1::OptProfileSelector::kMAX);
        min_batch_ = lo.d[0]; max_batch_ = hi.d[0];
    } else min_batch_ = max_batch_ = dims.d[0];
    if (min_batch_ != 1 || max_batch_ < 1) { std::cerr << "Require batch 1 support for tail batches\n"; return false; }
    configured_ = true;

    // Cấp trước capacity tối đa rồi trở lại batch 1; đổi batch sau không cấp phát lại.
    if (!set_batch(max_batch_) || !set_batch(1)) { configured_ = false; return false; }
    return true;
#else
    (void)input; (void)output; return false;
#endif
}
/** @brief Đặt batch thực, xác nhận shape input/output và bảo đảm capacity buffer. */
bool TrtEngine::set_batch(int batch) {
#ifdef USE_TENSORRT
    if (!valid_ || !configured_ || batch < min_batch_ || batch > max_batch_) return false;
    auto dims = engine_->getBindingDimensions(input_idx_);
    if (dims.d[0] == -1) {
        dims.d[0] = batch;
        if (!context_->setBindingDimensions(input_idx_, dims) || !context_->allInputDimensionsSpecified()) return false;
    } else if (dims.d[0] != batch) return false;
    // Chỉ tính volume sau resolve; tuyệt đối không nhân chiều -1 vào size_t.
    auto in = context_->getBindingDimensions(input_idx_);
    auto out = context_->getBindingDimensions(output_idx_);
    if (!matches(in, input_shape_, batch) || !matches(out, output_shape_, batch)) return false;
    /** @brief Tính số phần tử của shape đã resolve; trả 0 nếu còn chiều lỗi hoặc tràn số. */
    input_count_ = volume(in); output_count_ = volume(out);
    /** @brief Chỉ tăng capacity khi cần, tái sử dụng buffer nếu đã đủ kích thước. */
    return input_count_ && output_count_ && allocate();
#else
    (void)batch; return false;
#endif
}
#ifdef USE_TENSORRT
/** @brief Chỉ tăng capacity khi cần, tái sử dụng buffer nếu đã đủ kích thước. */
bool TrtEngine::allocate() {
    const size_t counts[2] = {input_count_, output_count_};
    const int indices[2] = {input_idx_, output_idx_};
    for (int k = 0; k < 2; ++k) {
        int i = indices[k];
        if (counts[k] > std::numeric_limits<size_t>::max() / sizeof(float)) return false;
        size_t bytes = counts[k] * sizeof(float);
        if (capacities_[i] >= bytes) continue;
        void* buffer = nullptr;
        if (!cuda_ok(cudaMalloc(&buffer, bytes))) return false;
        if (buffers_[i]) cudaFree(buffers_[i]);
        buffers_[i] = buffer; capacities_[i] = bytes;
    }
    return true;
}
#endif
/** @brief Thực hiện suy luận và chờ output host sẵn sàng trước khi trả về. */
bool TrtEngine::infer(const float* input, size_t inputs, float* output, size_t outputs, bool device) {
    ProfileRange range("TensorRT/infer");
#ifdef USE_TENSORRT
    if (!valid_ || !configured_ || (!device && !input) || !output || inputs < input_count_ || outputs < output_count_) return false;
    bool ok = true;
    // Đường CPU cần H2D; đường CUDA đã ghi input vào buffer device trên cùng stream.
    if (!device) {
        ProfileRange copy("TensorRT/H2D");
        ok = cuda_ok(cudaMemcpyAsync(buffers_[input_idx_], input, get_input_size(), cudaMemcpyHostToDevice, stream_));
    }
    if (ok) {
        ProfileRange enqueue("TensorRT/enqueue");
        ok = context_->enqueueV2(buffers_.data(), stream_, nullptr);
    }
    if (ok) {
        ProfileRange copy("TensorRT/D2H");
        ok = cuda_ok(cudaMemcpyAsync(output, buffers_[output_idx_], get_output_size(), cudaMemcpyDeviceToHost, stream_));
    }

    /** @brief Báo lỗi CUDA và trả trạng thái thành công cho caller. */
    // Luôn drain stream kể cả khi enqueue/copy lỗi trước khi caller tái dùng buffer.
    const bool completed = cuda_ok(cudaStreamSynchronize(stream_));
    return ok && completed;
#else
    (void)input; (void)inputs; (void)output; (void)outputs; (void)device; return false;
#endif
}
/** @brief Lấy kích thước input hiện tại theo byte; index khác 0 trả 0. */
size_t TrtEngine::get_input_size(int index) const { return index == 0 ? input_count_ * sizeof(float) : 0; }
/** @brief Lấy kích thước output hiện tại theo byte; index khác 0 trả 0. */
size_t TrtEngine::get_output_size(int index) const { return index == 0 ? output_count_ * sizeof(float) : 0; }
}
