/**
 * @file ReidExtractor.cpp
 * @brief Tiền xử lý crop, suy luận theo batch và gán feature về detection.
 * @details Giữ ánh xạ slot → detection gốc; bỏ crop lỗi và chuẩn hóa L2 từng feature hợp lệ.
 */
#include "models/ReidExtractor.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include "utils/Validation.hpp"
#include "utils/Profiling.hpp"

namespace ukf_deepsort {

/** @brief Nạp engine ReID, kiểm contract và cấp host buffer theo batch yêu cầu. */
ReidExtractor::ReidExtractor(const std::string& engine_path, int batch) {
    engine_ = std::make_unique<TrtEngine>(engine_path);
    if (!engine_->configure({1,3,128,128}, {1,256})) throw std::runtime_error("Unsupported ReID engine contract");
    if (batch < 1 || batch > engine_->max_batch()) throw std::runtime_error("ReID batch exceeds engine profile; rebuild engine with explicit shapes");
    batch_size_ = batch;
    input_buffer_.resize(size_t(batch_size_)*3*input_h_*input_w_);
    output_buffer_.resize(size_t(batch_size_)*feat_dim_);
}

/** @brief Resize crop về 128×128, đổi RGB/CHW và chuẩn hóa ImageNet trên CPU. */
void ReidExtractor::preprocess_crop(const cv::Mat& crop, float* destination) {
    cv::Mat resized;
    cv::resize(crop, resized, cv::Size(input_w_, input_h_));

    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    // Chuẩn hóa đúng RGB/ImageNet của model; không áp trực tiếp lên thứ tự BGR.
    constexpr float mean[3] = {0.485f, 0.456f, 0.406f};
    constexpr float std_dev[3] = {0.229f, 0.224f, 0.225f};

    int channel_size = input_w_ * input_h_;
    float* r_plane = destination;
    float* g_plane = destination + channel_size;
    float* b_plane = destination + 2 * channel_size;

    for (int y = 0; y < input_h_; ++y) {
        const cv::Vec3b* ptr = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < input_w_; ++x) {
            int idx = y * input_w_ + x;
            r_plane[idx] = (ptr[x][0] / 255.0f - mean[0]) / std_dev[0];
            g_plane[idx] = (ptr[x][1] / 255.0f - mean[1]) / std_dev[1];
            b_plane[idx] = (ptr[x][2] / 255.0f - mean[2]) / std_dev[2];
        }
    }
}

/** @brief Trích xuất một crop bằng cùng đường xử lý của danh sách detection. */
std::vector<float> ReidExtractor::extract_crop(const cv::Mat& crop) {
    if (crop.empty()) return {};
    /** @brief Khởi tạo detection với bbox, score, class và feature tùy chọn. */
    std::vector<Detection> detections{Detection(BBox(0,0,float(crop.cols),float(crop.rows)),1,0)};
    extract(crop,detections);
    return detections.front().feature;
}

/** @brief Trích xuất feature cho các crop hợp lệ cùng frame và gán về detection gốc. */
void ReidExtractor::extract(const cv::Mat& image, std::vector<Detection>& detections, const CudaFrame* gpu) {
    if (image.empty() || image.type() != CV_8UC3 || !is_valid()) throw std::runtime_error("Invalid ReID input/runtime");
    std::vector<size_t> indices;
    std::vector<cv::Rect> rois;
    indices.reserve(detections.size()); rois.reserve(detections.size());
    for (size_t i = 0; i < detections.size(); ++i) {
        // Xóa feature cũ trước khi kiểm crop để không tái dùng embedding của frame trước.
        detections[i].feature.clear();
        BBox clipped;
        if (!clip_bbox(detections[i].bbox,image.cols,image.rows,clipped)) continue;
        // Floor/ceil hai góc đã clip để ROI pixel bao trọn vùng liên tục hợp lệ.
        int x = int(std::floor(clipped.x)), y = int(std::floor(clipped.y));
        int x2 = int(std::ceil(clipped.x2())), y2 = int(std::ceil(clipped.y2()));
        indices.push_back(i); rois.emplace_back(x,y,x2-x,y2-y);
    }
    constexpr size_t stride = 3*128*128;
    // Micro-batch chỉ gồm crop cùng frame; batch cuối dùng count thật, không chờ frame sau.
    for (size_t start = 0; start < indices.size(); start += batch_size_) {
        int count = int(std::min(size_t(batch_size_), indices.size()-start));
        // Engine batch 1 không thể chạy batch lớn chỉ bằng đổi kích thước vector host.
        if (!engine_->set_batch(count)) throw std::runtime_error("ReID shape rejected");
        bool device = false;
        {
            ProfileRange range("ReID/preprocess_batch");
            for (int slot = 0; slot < count; ++slot) {
                const auto& roi = rois[start+slot];
#ifdef USE_CUDA_PREPROCESS
                if (gpu) {
                    if (!cuda_reid(*gpu,roi.x,roi.y,roi.width,roi.height,engine_->device_input()+size_t(slot)*stride,engine_->stream()))
                        throw std::runtime_error("CUDA ReID preprocess failed");
                    device = true;
                } else
#endif
                { (void)gpu; preprocess_crop(image(roi),input_buffer_.data()+size_t(slot)*stride); }
            }
        }
        if (!engine_->infer(input_buffer_.data(),input_buffer_.size(),output_buffer_.data(),output_buffer_.size(),device))
            throw std::runtime_error("ReID inference failed");
        ProfileRange range("ReID/normalize_scatter");
        for (int slot = 0; slot < count; ++slot) {
            auto first = output_buffer_.begin()+size_t(slot)*feat_dim_;
            std::vector<float> feature(first, first+feat_dim_);
            if (!valid_feature(feature)) continue;
            double norm = 0; for (float v : feature) norm += double(v)*v;
            norm = std::sqrt(norm);
            for (float& v : feature) v = float(v/norm);
            // Gán theo mapping gốc vì crop lỗi đã bị loại khỏi danh sách batch.
            detections[indices[start+slot]].feature = std::move(feature);
        }
    }
}
}
