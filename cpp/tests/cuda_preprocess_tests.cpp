/**
 * @file cuda_preprocess_tests.cpp
 * @brief Đối chiếu tiền xử lý CUDA với OpenCV trên GPU thực.
 * @details Kiểm ảnh có stride, kích thước lẻ, ảnh một pixel và ROI lệch gốc; dung sai tính theo một mức lượng tử pixel cộng biên số học.
 */
#include "models/CudaPreprocess.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <vector>
using namespace ukf_deepsort;
/** @brief Dừng kiểm thử bằng ngoại lệ khi điều kiện đối chiếu không đạt. */
static void check(bool ok) { if (!ok) throw std::runtime_error("CUDA preprocess parity failed"); }
/** @brief Chạy kiểm thử của file; lỗi đối chiếu làm tiến trình thất bại. */
int main() {
    cudaStream_t stream=nullptr; float* device=nullptr;
    check(cudaStreamCreate(&stream)==cudaSuccess);
    check(cudaMalloc(reinterpret_cast<void**>(&device),3*640*640*sizeof(float))==cudaSuccess);
    CudaFrame frame;

    // Đổi kích thước và dùng ROI không liên tục để kiểm stride lẫn tái cấp buffer.
    for (auto size : {cv::Size(1242,375),cv::Size(641,479),cv::Size(19,100),cv::Size(1,1)}) {
        cv::Mat storage(size.height+7,size.width+9,CV_8UC3); cv::randu(storage,0,256);
        cv::Mat image=storage(cv::Rect(3,2,size.width,size.height));
        check(frame.upload(image.data,image.step,image.cols,image.rows));
        float scale=std::min(640.f/image.cols,640.f/image.rows);
        int rw=std::max(1,int(std::round(image.cols*scale))), rh=std::max(1,int(std::round(image.rows*scale)));
        int px=(640-rw)/2,py=(640-rh)/2;
        check(cuda_yolo(frame,image.cols,image.rows,rw,rh,px,py,device,stream));
        std::vector<float> actual(3*640*640);
        check(cudaMemcpyAsync(actual.data(),device,actual.size()*sizeof(float),cudaMemcpyDeviceToHost,stream)==cudaSuccess);
        check(cudaStreamSynchronize(stream)==cudaSuccess);
        cv::Mat resized, padded(640,640,CV_8UC3,cv::Scalar(114,114,114));
        cv::resize(image,resized,cv::Size(rw,rh)); resized.copyTo(padded(cv::Rect(px,py,rw,rh)));
        // Đối chiếu từng phần tử RGB/CHW với ảnh OpenCV đã resize/letterbox.
        double max_error=0;
        for (int y=0;y<640;++y) for (int x=0;x<640;++x) for (int c=0;c<3;++c) {
            double expected=padded.at<cv::Vec3b>(y,x)[2-c]/255.f;
            max_error=std::max(max_error,std::abs(actual[c*640*640+y*640+x]-expected));
        }
        std::cout<<"YOLO "<<size<<" max_abs="<<max_error<<'\n'; check(max_error<=1.1/255.);
        // ROI lệch gốc giúp phát hiện lỗi cộng offset khi GPU crop.
        int ox=image.cols>3 ? 1 : 0, oy=image.rows>3 ? 1 : 0;
        cv::Rect roi(ox,oy,image.cols-2*ox,image.rows-2*oy);
        check(cuda_reid(frame,roi.x,roi.y,roi.width,roi.height,device,stream));
        actual.resize(3*128*128);
        check(cudaMemcpyAsync(actual.data(),device,actual.size()*sizeof(float),cudaMemcpyDeviceToHost,stream)==cudaSuccess);
        check(cudaStreamSynchronize(stream)==cudaSuccess);
        cv::resize(image(roi),resized,cv::Size(128,128));
        // Chuẩn hóa cùng ImageNet; dung sai quy đổi từ mức pixel qua từng stddev.
        const float mean[3]={.485f,.456f,.406f},dev[3]={.229f,.224f,.225f};
        max_error=0;
        for (int y=0;y<128;++y) for (int x=0;x<128;++x) for (int c=0;c<3;++c) {
            double expected=(resized.at<cv::Vec3b>(y,x)[2-c]/255.f-mean[c])/dev[c];
            double error=std::abs(actual[c*128*128+y*128+x]-expected);
            max_error=std::max(max_error,error); check(error<=1.1/(255.*dev[c]));
        }
        std::cout<<"ReID "<<size<<" max_abs="<<max_error<<'\n';
    }
    cudaFree(device); cudaStreamDestroy(stream);
}
