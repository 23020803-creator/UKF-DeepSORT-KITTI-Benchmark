/**
 * @file portable_tests.cpp
 * @brief Kiểm thử validation và Hungarian không cần OpenCV/TensorRT.
 * @details So solver với nghiệm vét cạn của 1.000 ma trận nhỏ; seed cố định để tái lập kết quả.
 */
#include "utils/Validation.hpp"
#include "third_party/Hungarian.hpp"
#include "models/TrtEngine.hpp"
#include <algorithm>
#include <stdexcept>
#include <random>
#include <limits>
#include <iostream>
#include <type_traits>
using namespace ukf_deepsort;
/** @brief Dừng kiểm thử bằng ngoại lệ khi điều kiện đối chiếu không đạt. */
static void check(bool value) { if (!value) throw std::runtime_error("portable regression failed"); }
/** @brief Vét cạn các hoán vị để làm nghiệm tham chiếu cho ma trận nhỏ. */
static double brute(const std::vector<std::vector<double>>& matrix) {
    int rows=int(matrix.size()), cols=int(matrix[0].size());
    if (rows>cols) {
        std::vector<std::vector<double>> t(cols,std::vector<double>(rows));
        for (int i=0;i<rows;++i) for (int j=0;j<cols;++j) t[j][i]=matrix[i][j];
        return brute(t);
    }
    std::vector<int> p(cols); for (int i=0;i<cols;++i) p[i]=i;
    double best=std::numeric_limits<double>::infinity();
    do { double sum=0; for (int i=0;i<rows;++i) sum+=matrix[i][p[i]]; best=std::min(best,sum); }
    while (std::next_permutation(p.begin(),p.end()));
    return best;
}
/** @brief Chạy kiểm thử của file; lỗi đối chiếu làm tiến trình thất bại. */
int main() {
    static_assert(!std::is_copy_constructible<TrtEngine>::value,"engine must have one owner");
    // Kiểm tra ánh xạ 6 lớp giao thông chuẩn hóa (Person, Bicycle, Car, Motorbike, Bus, Truck).
    check(coco_to_traffic_class(0)==0 && coco_to_traffic_class(1)==1 && coco_to_traffic_class(2)==2);
    check(coco_to_traffic_class(3)==3 && coco_to_traffic_class(5)==4 && coco_to_traffic_class(7)==5);
    check(coco_to_traffic_class(4)==-1 && coco_to_traffic_class(6)==-1);
    check(!is_vehicle_class(0) && !is_vehicle_class(1));
    check(is_vehicle_class(2) && is_vehicle_class(3) && is_vehicle_class(4) && is_vehicle_class(5));
    // Ca biên: clip hai góc, hộp ngoài ảnh, kích thước âm và NaN/Inf.
    BBox out;
    check(clip_bbox(BBox(-10,-5,50,20),100,100,out));
    check(out.x==0 && out.y==0 && out.w==40 && out.h==15);
    check(!clip_bbox(BBox(-20,1,10,10),100,100,out));
    check(!clip_bbox(BBox(100,1,10,10),100,100,out));
    check(!clip_bbox(BBox(1,1,-1,5),100,100,out));
    check(!clip_bbox(BBox(std::numeric_limits<float>::quiet_NaN(),0,10,10),100,100,out));
    check(!clip_bbox(BBox(0,0,std::numeric_limits<float>::infinity(),10),100,100,out));
    // Feature rỗng/zero/sai chiều/NaN không được biến thành cosine match hợp lệ.
    std::vector<float> f(256,0); check(!valid_feature(f)); f[17]=1; check(valid_feature(f));
    f[22]=std::numeric_limits<float>::quiet_NaN(); check(!valid_feature(f));
    check(!valid_feature(std::vector<float>(255,1)));
    // Solver phải từ chối ma trận ragged và cost không hữu hạn.
    for (const auto& invalid : std::vector<std::vector<std::vector<double>>>{
        {{1,2},{3}}, {{},{3}}, {{std::numeric_limits<double>::infinity()}}
    }) {
        bool rejected=false; std::vector<int> assignment;
        try { HungarianAlgorithm::Solve(invalid,assignment); } catch (const std::invalid_argument&) { rejected=true; }
        check(rejected);
    }
    // Seed cố định; đối chiếu cả cost tối ưu, số cặp và tính duy nhất của cột.
    std::mt19937 random(42); std::uniform_int_distribution<int> values(-50,100);
    for (int rows=1;rows<=5;++rows) for (int cols=1;cols<=5;++cols) for (int trial=0;trial<40;++trial) {
        std::vector<std::vector<double>> matrix(rows,std::vector<double>(cols));
        for (auto& row:matrix) for (auto& v:row) v=values(random)/10.;
        std::vector<int> assignment; double sum=HungarianAlgorithm::Solve(matrix,assignment);
        check(assignment.size()==size_t(rows)); std::vector<bool> used(cols,false); int count=0; double actual=0;
        for (int i=0;i<rows;++i) if (assignment[i]>=0) {
            int c=assignment[i]; check(c<cols && !used[c]); used[c]=true; ++count; actual+=matrix[i][c];
        }
        check(count==std::min(rows,cols)); check(std::abs(actual-sum)<1e-8); check(std::abs(sum-brute(matrix))<1e-8);
    }
    std::cout << "PASS: bbox/feature validation, ownership, 1000 rectangular assignments vs exhaustive oracle\n";
}
