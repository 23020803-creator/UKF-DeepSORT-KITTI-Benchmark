/**
 * @file main.cpp
 * @brief Điều phối pipeline theo dõi và cấu hình chạy trên Jetson Nano.
 * @details Đọc frame theo thứ tự; CMC → YOLO → ReID → tracker → xuất kết quả. CMC có thể chạy chồng lấp, nhưng phải hoàn thành trước tracker và trước khi frame bị sửa hoặc tái sử dụng.
 */
#include "core/CMC.hpp"
#include "core/Tracker.hpp"
#include "models/YoloDetector.hpp"
#include "models/ReidExtractor.hpp"
#include "utils/Visualizer.hpp"
#include "utils/Profiling.hpp"
#include <opencv2/opencv.hpp>
#include <chrono>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <future>
#include <string>
#include <cctype>
#include <cmath>
#include <stdexcept>
using namespace ukf_deepsort;
using Clock = std::chrono::steady_clock;
/** @brief Đổi khoảng thời gian của steady_clock sang mili giây. */
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
/** @brief Cấu hình của một lượt chạy; FPS nguồn tách biệt với throughput xử lý. */
struct Options {
    std::string source="0", yolo="../weights/yolo11n_fp16.engine", reid="../weights/unified/unified_reid_fp16.engine";
    std::string timings, tracks, mot_car, mot_person, kitti;
    bool cuda=false, overlap=false, draw=false, cmc=true;
    int batch=1, warmup=10, log_every=30, max_age=30, n_init=3;
    double fps=0, conf=.55, nms=.45, cosine=.42, iou=.7;
    int opencv_threads=0;
};
/** @brief Đọc số nguyên và từ chối phần ký tự thừa hoặc giá trị ngoài miền kiểu. */
static int integer(const std::string& text) {
    size_t used=0; int result=std::stoi(text,&used);
    if (used!=text.size()) throw std::runtime_error("Invalid integer: "+text);
    return result;
}
/** @brief Đọc số thực và từ chối ký tự thừa; miền giá trị được kiểm tại parse(). */
static double number(const std::string& text) {
    size_t used=0; double result=std::stod(text,&used);
    if (used!=text.size()) throw std::runtime_error("Invalid number: "+text);
    return result;
}
/** @brief Đọc ba đối số vị trí và các cờ cấu hình, từ chối tùy chọn/giá trị không hợp lệ. */
static Options parse(int argc, char** argv) {
    Options o;
    int i=1;
    if (i<argc && argv[i][0]!='-') o.source=argv[i++];
    if (i<argc && argv[i][0]!='-') o.yolo=argv[i++];
    if (i<argc && argv[i][0]!='-') o.reid=argv[i++];
    while (i<argc) {
        std::string flag=argv[i++];
        auto value=[&]() -> std::string { if (i>=argc) throw std::runtime_error("Missing value: "+flag); return argv[i++]; };
        if (flag=="--cuda-preprocess") o.cuda=true;
        else if (flag=="--cmc-overlap") o.overlap=true;
        else if (flag=="--no-cmc") o.cmc=false;
        else if (flag=="--draw") o.draw=true;
        else if (flag=="--reid-batch") o.batch=integer(value());
        else if (flag=="--det-conf") o.conf=number(value());
        else if (flag=="--nms") o.nms=number(value());
        else if (flag=="--cosine") o.cosine=number(value());
        else if (flag=="--iou") o.iou=number(value());
        else if (flag=="--opencv-threads") o.opencv_threads=integer(value());
        else if (flag=="--fps") o.fps=number(value());
        else if (flag=="--warmup") o.warmup=integer(value());
        else if (flag=="--log-every") o.log_every=integer(value());
        else if (flag=="--max-age") o.max_age=integer(value());
        else if (flag=="--n-init") o.n_init=integer(value());
        else if (flag=="--timings") o.timings=value();
        else if (flag=="--tracks") o.tracks=value();
        else if (flag=="--mot-car") o.mot_car=value();
        else if (flag=="--mot-person") o.mot_person=value();
        else if (flag=="--kitti") o.kitti=value();
        else throw std::runtime_error("Unknown option: "+flag);
    }
    if (o.batch<1 || o.warmup<0 || o.log_every<0 || !std::isfinite(o.fps) || o.fps<0 || o.max_age<1 || o.n_init<1)
        throw std::runtime_error("Invalid numeric option");
#ifndef USE_CUDA_PREPROCESS
    if (o.cuda) throw std::runtime_error("Rebuild with ENABLE_CUDA_PREPROCESS=ON");
#endif
    for (double threshold : {o.conf,o.nms,o.cosine,o.iou})
        if (!std::isfinite(threshold) || threshold<0 || threshold>=1) throw std::runtime_error("Threshold must be in [0,1)");
    if (o.opencv_threads<0) throw std::runtime_error("Invalid OpenCV thread count");
    return o;
}
/** @brief Mở file đầu ra tùy chọn và bật ngoại lệ khi ghi thất bại. */
static std::ofstream open_output(const std::string& path) {
    std::ofstream file;
    if (!path.empty()) {
        file.open(path); if (!file) throw std::runtime_error("Cannot open output: "+path);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << std::fixed << std::setprecision(6);
    }
    return file;
}
/** @brief Chạy pipeline một sequence và báo lỗi bằng exit code khác 0. */
int main(int argc, char** argv) {
    if (argc==2 && std::string(argv[1])=="--help") {
        std::cout << "ukf_deepsort VIDEO YOLO_ENGINE REID_ENGINE [options]\n"
            "--cuda-preprocess --reid-batch N --cmc-overlap --no-cmc --draw\n"
            "--det-conf X --nms X --cosine X --iou X --opencv-threads N\n"
            "--fps SOURCE_FPS --warmup N --log-every N --max-age N --n-init N\n"
            "--timings CSV --tracks CSV --mot-car TXT --mot-person TXT --kitti TXT\n";
        return 0;
    }
    try {
        const auto o=parse(argc,argv);
        if (o.opencv_threads>0) cv::setNumThreads(o.opencv_threads);
        cv::VideoCapture cap;
        bool camera=!o.source.empty();
        for (unsigned char c:o.source) camera=camera && std::isdigit(c);
        if (camera) cap.open(std::stoi(o.source)); else cap.open(o.source);
        if (!cap.isOpened()) throw std::runtime_error("Cannot open input: "+o.source);
        // FPS nguồn dùng cho dt UKF; không dùng tốc độ suy luận để thay thời gian video.
        double fps=o.fps>0 ? o.fps : cap.get(cv::CAP_PROP_FPS);
        if (!std::isfinite(fps) || fps<=0) { fps=10; std::cerr << "Source FPS unknown: using 10; override --fps\n"; }
        auto init_start=Clock::now();
        SparseOpticalFlowCMC cmc(100,.01,30,.35);
        YoloDetector detector(o.yolo,float(o.conf),float(o.nms));
        ReidExtractor reid(o.reid,o.batch);
        Tracker tracker(o.max_age,o.n_init,o.cosine,o.iou,fps);
        Visualizer visualizer;
#ifdef USE_CUDA_PREPROCESS
        CudaFrame device_frame;
#endif
        auto timings=open_output(o.timings), tracks=open_output(o.tracks);
        auto mot_car=open_output(o.mot_car), mot_person=open_output(o.mot_person);
        auto kitti=open_output(o.kitti);
        // CSV ghi thời gian wall từng đoạn; CMC chạy chồng lấp không được cộng hai lần.
        if (timings.is_open()) timings << "frame,warmup,detections,tracks,read_ms,upload_ms,cmc_ms,yolo_ms,reid_ms,cmc_wait_ms,tracker_ms,output_draw_ms,frame_work_ms\n";
        if (tracks.is_open()) tracks << "frame,id,class_id,x,y,w,h,confidence\n";
        std::cout << "source=" << o.source << " source_fps=" << fps << " cuda=" << o.cuda
            << " reid_batch=" << o.batch << " cmc=" << o.cmc << " overlap=" << o.overlap
            << " max_age=" << o.max_age << " n_init=" << o.n_init << " conf=" << o.conf << " nms=" << o.nms << " cosine=" << o.cosine << " iou=" << o.iou
            << " opencv_threads=" << cv::getNumThreads()
            << " warmup=" << o.warmup << " draw=" << o.draw << " OpenCV=" << CV_VERSION
            << " init_ms=" << ms(init_start,Clock::now()) << '\n';
        std::cout << "yolo=" << o.yolo << " reid=" << o.reid << '\n';
        cv::Mat frame;
        int index=0, measured=0;
        double work_total=0, steady_work=0;
        auto all_start=Clock::now(), steady_start=all_start;
        while (true) {
            // Mốc frame bao gồm đọc video; init model đã được ghi riêng trước vòng lặp.
            const auto begin=Clock::now();
            { ProfileRange range("video/read"); if (!cap.read(frame) || frame.empty()) break; }
            auto read_end=Clock::now();
            ++index;
            if (index==o.warmup+1) steady_start=begin;
            ProfileRange frame_range("frame");
            if (frame.type()!=CV_8UC3) throw std::runtime_error("Require CV_8UC3 BGR video");

            double cmc_ms=0;
            // Task CMC chỉ đọc frame; các biến được capture phải sống đến khi future được join.
            auto apply_cmc=[&]() {
                ProfileRange range("CMC"); auto start=Clock::now();
                auto H=cmc.apply(frame); cmc_ms=ms(start,Clock::now()); return H;
            };
            // Khai báo future sau các biến capture để destructor chờ trước khi các biến đó hết đời.
            std::future<cv::Mat> future;
            cv::Mat H;
            if (o.cmc && o.overlap) future=std::async(std::launch::async,apply_cmc);
            const CudaFrame* gpu=nullptr;
            auto upload_start=Clock::now();
#ifdef USE_CUDA_PREPROCESS
            if (o.cuda) {
                ProfileRange range("frame/upload");
                if (!device_frame.upload(frame.data,frame.step,frame.cols,frame.rows)) throw std::runtime_error("Frame upload failed");
                gpu=&device_frame;
            }
#endif
            double upload_ms=ms(upload_start,Clock::now());
            if (o.cmc && !o.overlap) H=apply_cmc();
            auto yolo_start=Clock::now();
            std::vector<Detection> dets;
            { ProfileRange range("YOLO"); dets=detector.detect(frame,gpu); }
            auto reid_start=Clock::now();
            { ProfileRange range("ReID"); reid.extract(frame,dets,gpu); }
            auto wait_start=Clock::now();
            // Rào đồng bộ bắt buộc: tracker cần H cùng frame, draw/read không được sửa ảnh sớm.
            if (future.valid()) H=future.get();
            auto track_start=Clock::now();
            { ProfileRange range("tracker"); tracker.update(dets,frame.cols,frame.rows,H,index); }
            auto results=tracker.get_results(true,index);
            auto output_start=Clock::now();
            double processing=ms(yolo_start,output_start);
            {
                ProfileRange range("output/draw_write");
                if (o.draw) visualizer.draw(frame,results,1000/std::max(processing,.001));
                for (const auto& r:results) {
                    const auto& b=r.bbox;
                    if (tracks.is_open()) tracks << index << ',' << r.track_id << ',' << r.class_id << ',' << b.x << ',' << b.y << ',' << b.w << ',' << b.h << ',' << r.conf << '\n';
                    // KITTI dùng frame 0-based, bbox XYXY; các thuộc tính 3D chưa có được ghi unknown.
                    if (kitti.is_open()) kitti << index-1 << ' ' << r.track_id << ' ' << kitti_class_name(r.class_id)
                        << " -1 -1 -10 " << b.x << ' ' << b.y << ' ' << b.x2() << ' ' << b.y2()
                        << " -1000 -1000 -1000 -1000 -1000 -1000 -10 " << r.conf << '\n';
                    // MOT dùng frame 1-based và TLWH; xuất riêng nhóm phương tiện và nhóm người/xe đạp.
                    auto& mot=is_vehicle_class(r.class_id) ? mot_car : mot_person;
                    if (mot.is_open()) mot << index << ',' << r.track_id << ',' << b.x << ',' << b.y << ',' << b.w << ',' << b.h << ',' << r.conf << ',' << r.class_id << ",-1,-1\n";
                }
            }
            // frame_work chưa gồm ghi chính dòng timing và log console phía sau.
            auto work_end=Clock::now();
            double work=ms(begin,work_end); work_total+=work;
            if (index>o.warmup) { ++measured; steady_work+=work; }
            if (timings.is_open()) timings << index << ',' << (index<=o.warmup) << ',' << dets.size() << ',' << results.size()
                << ',' << ms(begin,read_end) << ',' << upload_ms << ',' << cmc_ms << ',' << ms(yolo_start,reid_start)
                << ',' << ms(reid_start,wait_start) << ',' << ms(wait_start,track_start) << ',' << ms(track_start,output_start)
                << ',' << ms(output_start,work_end) << ',' << work << '\n';
            if (o.log_every && index%o.log_every==0) std::cout << "Frame " << index << " tracks=" << results.size() << " work_ms=" << work << '\n';
        }

        // Flush trước thống kê wall throughput; EOF/read cuối và flush vẫn nằm trong thời gian tổng.
        if (timings.is_open()) timings.flush();
        if (tracks.is_open()) tracks.flush();
        if (mot_car.is_open()) mot_car.flush();
        if (mot_person.is_open()) mot_person.flush();
        if (kitti.is_open()) kitti.flush();
        auto finished=Clock::now();
        std::cout << "frames=" << index << " measured_frames=" << measured
            << " wall_fps=" << (index ? index*1000/ms(all_start,finished) : 0)
            << " steady_wall_fps=" << (measured ? measured*1000/ms(steady_start,finished) : 0)
            << " mean_frame_work_ms=" << (index ? work_total/index : 0)
            << " steady_mean_frame_work_ms=" << (measured ? steady_work/measured : 0) << '\n';
        return index ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "[ERROR] " << error.what() << '\n'; return 1;
    }
}
