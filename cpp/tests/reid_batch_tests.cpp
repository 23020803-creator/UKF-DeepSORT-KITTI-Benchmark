/**
 * @file reid_batch_tests.cpp
 * @brief So feature batch 1 với batch nhiều trên cùng engine dynamic.
 * @details Kiểm crop lỗi, mapping slot và batch cuối; đây là kiểm thử tường minh cần đường dẫn engine thật.
 */
#include "models/ReidExtractor.hpp"
#include <iostream>
#include <cmath>
#include <stdexcept>
using namespace ukf_deepsort;
/** @brief Chạy kiểm thử của file; lỗi đối chiếu làm tiến trình thất bại. */
int main(int argc,char** argv) {
    if (argc!=3) { std::cerr<<"Usage: reid_batch_tests DYNAMIC_ENGINE BATCH\n"; return 2; }
    try {
        // Cùng một artifact engine cho hai batch để tránh so nhầm khác biệt model/export.
        ReidExtractor single(argv[1],1), batch(argv[1],std::stoi(argv[2]));
        cv::Mat backing(390,670,CV_8UC3); cv::randu(backing,0,256);
        auto frame=backing(cv::Rect(3,5,640,375));
        double worst=1;
        // Các số crop tạo cả batch đầy, batch cuối thiếu phần tử và không có crop hợp lệ.
        for (int n : {0,1,3,4,5,9}) {
            std::vector<Detection> reference;
            for (int i=0;i<n;++i) reference.emplace_back(BBox(float(10+i*40),20,70,110),.9f,2);
            // Chèn crop lỗi trước crop thật để kiểm mapping không bị dịch một slot.
            reference.emplace(reference.begin(),BBox(-100,10,10,10),.9f,2);
            auto candidate=reference;
            single.extract(frame,reference); batch.extract(frame,candidate);
            if (!candidate.front().feature.empty()) throw std::runtime_error("Invalid crop assigned a feature");
            for (size_t i=1;i<candidate.size();++i) {
                const auto& a=reference[i].feature; const auto& b=candidate[i].feature;
                if (a.size()!=256 || b.size()!=256) throw std::runtime_error("Missing feature");
                // Hai feature đã L2; cosine < 0.999 hoặc NaN báo drift hay mapping sai.
                double dot=0; for (int k=0;k<256;++k) dot+=double(a[k])*b[k];
                worst=std::min(worst,dot);
                if (!std::isfinite(dot) || dot<.999) throw std::runtime_error("Batch feature drift or slot mapping error");
            }
        }
        std::cout<<"PASS: empty/invalid crop mapping and batch tails; min cosine="<<worst<<'\n';
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
