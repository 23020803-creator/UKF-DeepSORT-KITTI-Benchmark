/**
 * @file CudaPreprocess.cu
 * @brief Tiền xử lý YOLO/ReID trực tiếp vào input buffer TensorRT.
 * @details Nguồn BGR 8-bit có pitch theo byte; đích FP32 RGB/CHW. Kernel chạy trên stream do caller truyền; sai số nội suy cần đối chiếu OpenCV trên board.
 */
#include "models/CudaPreprocess.hpp"
#include <cuda_runtime.h>
#include <cstdio>
namespace ukf_deepsort {
namespace {
/** @brief Báo lỗi CUDA và trả false để caller dừng đường tiền xử lý. */
bool check(cudaError_t status) {
    if (status == cudaSuccess) return true;
    fprintf(stderr, "CUDA preprocess: %s\n", cudaGetErrorString(status)); return false;
}

/** @brief Nội suy bilinear theo tâm pixel trong ROI và lượng tử về mức pixel 8-bit. */
__device__ float sample(const unsigned char* image, size_t pitch, int ox, int oy,
                        int w, int h, float x, float y, int channel) {
    // Clamp trong ROI để nội suy ở biên không đọc pixel ngoài vùng crop.
    x = fminf(fmaxf(x, 0.f), float(w - 1));
    y = fminf(fmaxf(y, 0.f), float(h - 1));
    int x0 = int(floorf(x)), y0 = int(floorf(y));
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float fx = x - x0, fy = y - y0;
    const unsigned char* r0 = image + (oy + y0) * pitch;
    const unsigned char* r1 = image + (oy + y1) * pitch;
    float top = r0[(ox+x0)*3+channel]*(1-fx) + r0[(ox+x1)*3+channel]*fx;
    float bottom = r1[(ox+x0)*3+channel]*(1-fx) + r1[(ox+x1)*3+channel]*fx;
    // Lượng tử về mức byte trước normalize để gần đường cv::resize trên ảnh 8-bit.
    return floorf(top*(1-fy) + bottom*fy + 0.5f);
}
/** @brief Mỗi luồng ghi ba kênh RGB của một pixel trong tensor YOLO dst_w×dst_h. */
__global__ void yolo_kernel(const unsigned char* image, size_t pitch, int w, int h,
                            int rw, int rh, int px, int py, int dst_w, int dst_h, float* output) {
    // Một luồng xử lý một vị trí không gian; ba plane đầu ra tách biệt.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = dst_w * dst_h;
    if (i >= plane) return;
    int x = i % dst_w - px, y = i / dst_w - py;
    for (int c = 0; c < 3; ++c) {
        float v = 114.f;
        if (x >= 0 && y >= 0 && x < rw && y < rh)
            v = sample(image, pitch, 0, 0, w, h, (x+.5f)*w/rw-.5f, (y+.5f)*h/rh-.5f, 2-c);
        output[c*plane+i] = v/255.f;
    }
}
/** @brief Mỗi luồng ghi ba kênh ImageNet của một pixel crop ReID 128×128. */
__global__ void reid_kernel(const unsigned char* image, size_t pitch, int ox, int oy,
                            int w, int h, float* output) {
    // Một luồng xử lý một vị trí không gian; ba plane đầu ra tách biệt.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128*128) return;
    float x = (i%128+.5f)*w/128-.5f, y = (i/128+.5f)*h/128-.5f;
    const float mean[3] = {.485f,.456f,.406f};
    const float stddev[3] = {.229f,.224f,.225f};
    for (int c = 0; c < 3; ++c)
        output[c*128*128+i] = (sample(image,pitch,ox,oy,w,h,x,y,2-c)/255.f-mean[c])/stddev[c];
}
}
/** @brief Giải phóng buffer ảnh GPU nếu đã được cấp phát. */
CudaFrame::~CudaFrame() { if (data_) cudaFree(data_); }
/** @brief Sao chép frame BGR có stride lên GPU và chờ bản sao hoàn thành. */
bool CudaFrame::upload(const unsigned char* source, size_t step, int width, int height) {
    if (!source || width <= 0 || height <= 0 || step < size_t(width)*3) return false;
    // Chỉ cấp lại ảnh GPU khi kích thước đổi; pitch có thể lớn hơn width×3.
    if (width != width_ || height != height_) {
        unsigned char* buffer = nullptr; size_t pitch = 0;
        if (!check(cudaMallocPitch(reinterpret_cast<void**>(&buffer), &pitch, size_t(width)*3, height))) return false;
        if (data_) cudaFree(data_);
        data_ = buffer; pitch_ = pitch; width_ = width; height_ = height;
    }
/** @brief Báo lỗi CUDA và trả false để caller dừng đường tiền xử lý. */
    bool copied = check(cudaMemcpy2DAsync(data_, pitch_, source, step, size_t(width)*3, height, cudaMemcpyHostToDevice, nullptr));
/** @brief Báo lỗi CUDA và trả false để caller dừng đường tiền xử lý. */
    // Chờ upload trước khi các stream non-blocking của hai engine đọc chung frame.
    bool finished = check(cudaStreamSynchronize(nullptr));
    return copied && finished;
}
/** @brief Gửi kernel letterbox/RGB/CHW của YOLO vào stream được chỉ định. */
bool cuda_yolo(const CudaFrame& frame, int w, int h, int rw, int rh, int px, int py,
               float* output, cudaStream_t stream, int dst_w, int dst_h) {
    if (dst_w <= 0 || dst_h <= 0) return false;
    int blocks = (dst_w * dst_h + 255) / 256;
    // Chỉ gửi kernel; infer() tiếp theo dùng cùng stream và kiểm lỗi khi synchronize.
    yolo_kernel<<<blocks,256,0,stream>>>(frame.data(),frame.pitch(),w,h,rw,rh,px,py,dst_w,dst_h,output);
/** @brief Báo lỗi CUDA và trả false để caller dừng đường tiền xử lý. */
    return check(cudaGetLastError());
}
/** @brief Gửi kernel crop/resize/chuẩn hóa ReID vào stream được chỉ định. */
bool cuda_reid(const CudaFrame& frame, int x, int y, int w, int h, float* output, cudaStream_t stream) {
    /** @brief Lấy con trỏ chỉ đọc tới buffer ảnh GPU; caller không sở hữu buffer. */
    // Mỗi lần ghi đúng một slot crop; caller chọn offset slot trong batch.
    reid_kernel<<<64,256,0,stream>>>(frame.data(),frame.pitch(),x,y,w,h,output);
/** @brief Báo lỗi CUDA và trả false để caller dừng đường tiền xử lý. */
    return check(cudaGetLastError());
}
}
