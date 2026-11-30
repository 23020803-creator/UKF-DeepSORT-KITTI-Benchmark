/**
 * @file YoloDetector.cpp
 * @brief Letterbox, suy luận và giải mã YOLO cho 6 lớp giao thông.
 * @details Hỗ trợ engine 80 lớp COCO (argmax cả 80 lớp rồi ánh xạ về 6 lớp giao thông 0..5) hoặc engine 6 lớp giao thông trực tiếp; chuyển bbox về ảnh gốc và clip hai góc trước NMS.
 */
#include "models/YoloDetector.hpp"
#include <algorithm>
#include <iostream>
#include <cmath>
#include <stdexcept>
#include "utils/Validation.hpp"
#include "utils/Profiling.hpp"

namespace ukf_deepsort {

/** @brief Nạp YOLO và kiểm contract FP32 cho 80 lớp COCO hoặc 6 lớp giao thông. */
YoloDetector::YoloDetector(const std::string& engine_path, float conf_thresh, float nms_thresh)
    : conf_thresh_(conf_thresh), nms_thresh_(nms_thresh) {
    engine_ = std::make_unique<TrtEngine>(engine_path);
    bool configured = false;
    const std::pair<int, int> resolutions[] = {{640, 640}, {384, 640}};
    for (const auto& res : resolutions) {
        int h = res.first, w = res.second;
        int anchors = (h / 8) * (w / 8) + (h / 16) * (w / 16) + (h / 32) * (w / 32);
        for (int cls : {6, 80}) {
            if (engine_->configure({1, 3, h, w}, {1, 4 + cls, anchors}) && engine_->max_batch() == 1) {
                input_h_ = h;
                input_w_ = w;
                num_classes_ = cls;
                num_anchors_ = anchors;
                configured = true;
                break;
            }
        }
        if (configured) break;
    }
    if (!configured)
        throw std::runtime_error("Unsupported YOLO engine: require FP32 [1,3,640,640] or [1,3,384,640] with 6 or 80 classes");
    input_buffer_.resize(1 * 3 * input_h_ * input_w_, 0.0f);
    output_buffer_.resize(1 * (4 + num_classes_) * num_anchors_, 0.0f);
}

/** @brief Letterbox 640×640, padding 114 rồi đổi RGB/CHW và chia 255 trên CPU. */
void YoloDetector::preprocess(const cv::Mat& image, float& scale, int& pad_x, int& pad_y) {
    // Giữ tỷ lệ ảnh, sau đó resize và padding đối xứng theo số pixel nguyên.
    float r = std::min(static_cast<float>(input_w_) / image.cols, static_cast<float>(input_h_) / image.rows);
    int new_unpad_w = std::max(1, static_cast<int>(std::round(image.cols * r)));
    int new_unpad_h = std::max(1, static_cast<int>(std::round(image.rows * r)));

    cv::Mat resized;
    cv::resize(image, resized, cv::Size(new_unpad_w, new_unpad_h));

    pad_x = (input_w_ - new_unpad_w) / 2;
    pad_y = (input_h_ - new_unpad_h) / 2;

    // Màu padding 114 phải giống đường CUDA và quy ước export model.
    cv::Mat padded(input_h_, input_w_, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(padded(cv::Rect(pad_x, pad_y, new_unpad_w, new_unpad_h)));

    scale = r;

    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);

    int channel_size = input_w_ * input_h_;
    /** @brief Lấy con trỏ chỉ đọc tới buffer ảnh GPU; caller không sở hữu buffer. */
    // CHW gồm ba plane liên tiếp; không ghi xen kẽ RGB như layout HWC.
    float* r_plane = input_buffer_.data();
    /** @brief Lấy con trỏ chỉ đọc tới buffer ảnh GPU; caller không sở hữu buffer. */
    float* g_plane = input_buffer_.data() + channel_size;
    /** @brief Lấy con trỏ chỉ đọc tới buffer ảnh GPU; caller không sở hữu buffer. */
    float* b_plane = input_buffer_.data() + 2 * channel_size;

    for (int y = 0; y < input_h_; ++y) {
        const cv::Vec3b* ptr = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < input_w_; ++x) {
            int idx = y * input_w_ + x;
            r_plane[idx] = ptr[x][0] / 255.0f;
            g_plane[idx] = ptr[x][1] / 255.0f;
            b_plane[idx] = ptr[x][2] / 255.0f;
        }
    }
}

/** @brief Giữ hộp có score cao và loại hộp chồng lấp vượt ngưỡng trong cùng lớp. */
void YoloDetector::nms(std::vector<Detection>& dets, float nms_thresh) {
    std::sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) {
        return a.conf > b.conf;
    });

    std::vector<Detection> keep;
    std::vector<bool> suppressed(dets.size(), false);

    for (size_t i = 0; i < dets.size(); ++i) {
        if (suppressed[i]) continue;
        keep.push_back(dets[i]);

        const BBox& b1 = dets[i].bbox;
        float a1 = b1.area();

        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (suppressed[j]) continue;
            if (dets[i].class_id != dets[j].class_id) continue;

            const BBox& b2 = dets[j].bbox;
            // Hoàn tác padding và scale; clip cả hai góc để không nới rộng hộp ở biên.
            float x1 = std::max(b1.x, b2.x);
            float y1 = std::max(b1.y, b2.y);
            float x2 = std::min(b1.x + b1.w, b2.x + b2.w);
            float y2 = std::min(b1.y + b1.h, b2.y + b2.h);

            if (x2 > x1 && y2 > y1) {
                float inter = (x2 - x1) * (y2 - y1);
                float iou = inter / (a1 + b2.area() - inter + 1e-6f);
                if (iou > nms_thresh) {
                    suppressed[j] = true;
                }
            }
        }
    }
    dets = keep;
}

/** @brief Giải mã layout [1,4+num_classes,num_anchors], đổi bbox về ảnh gốc và NMS theo 6 lớp giao thông. */
std::vector<Detection> YoloDetector::postprocess(const cv::Mat& image, float scale, int pad_x, int pad_y) {
    std::vector<Detection> raw_dets;

    const int num_anchors = num_anchors_;

    // Layout channel-first: phần tử kênh c, vị trí i nằm tại c×num_anchors+i.
    for (int i = 0; i < num_anchors; ++i) {

        float max_score = 0.0f;
        int max_cls = -1;

        // Argmax toàn bộ các lớp của engine trước khi ánh xạ sang 6 lớp giao thông.
        for (int c = 0; c < num_classes_; ++c) {
            float score = output_buffer_[(4 + c) * num_anchors + i];
            if (score > max_score) {
                max_score = score;
                max_cls = c;
            }
        }

        int traffic_cls = (num_classes_ == 6) ? max_cls : coco_to_traffic_class(max_cls);
        if (traffic_cls >= 0 && max_score >= conf_thresh_) {
            float cx = output_buffer_[0 * num_anchors + i];
            float cy = output_buffer_[1 * num_anchors + i];
            float w  = output_buffer_[2 * num_anchors + i];
            float h  = output_buffer_[3 * num_anchors + i];

            // Hoàn tác padding và scale; clip cả hai góc để không nới rộng hộp ở biên.
            float x1 = (cx - w * 0.5f - pad_x) / scale;
            float y1 = (cy - h * 0.5f - pad_y) / scale;
            BBox clipped;
            if (!std::isfinite(max_score) || !clip_bbox(BBox(x1,y1,w/scale,h/scale), image.cols, image.rows, clipped)) continue;
            raw_dets.emplace_back(clipped, max_score, traffic_cls);
        }
    }

    nms(raw_dets, nms_thresh_);
    return raw_dets;
}

/** @brief Chạy tiền xử lý CPU/CUDA, inference và decode/NMS trên cùng frame. */
std::vector<Detection> YoloDetector::detect(const cv::Mat& image, const CudaFrame* gpu) {
    if (image.empty() || image.type() != CV_8UC3 || !is_valid()) throw std::runtime_error("Invalid YOLO input/runtime");
    float scale = std::min(float(input_w_)/image.cols, float(input_h_)/image.rows);
    int rw = std::max(1, int(std::round(image.cols*scale)));
    int rh = std::max(1, int(std::round(image.rows*scale)));
    int pad_x = (input_w_-rw)/2, pad_y = (input_h_-rh)/2;
    bool device = false;
    {
        ProfileRange range("YOLO/preprocess");
#ifdef USE_CUDA_PREPROCESS
        if (gpu) {
            if (!cuda_yolo(*gpu,image.cols,image.rows,rw,rh,pad_x,pad_y,engine_->device_input(),engine_->stream(),input_w_,input_h_))
                throw std::runtime_error("CUDA YOLO preprocess failed");
            device = true;
        } else
#endif
        { (void)gpu; preprocess(image,scale,pad_x,pad_y); }
    }
    // Inference lỗi phải báo lỗi, không giả làm một frame không có detection.
    if (!engine_->infer(input_buffer_.data(),input_buffer_.size(),output_buffer_.data(),output_buffer_.size(),device))
        throw std::runtime_error("YOLO inference failed");
    ProfileRange range("YOLO/decode_NMS");
    /** @brief Giải mã layout [1,84,8400], đổi bbox về ảnh gốc và NMS theo lớp. */
    return postprocess(image,scale,pad_x,pad_y);
}
}
