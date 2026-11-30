/**
 * @file core_tests.cpp
 * @brief Kiểm thử hồi quy tracker, UKF và matching bằng dữ liệu tổng hợp.
 * @details Kiểm tra vòng đời, nhiều recovery match, covariance CMC, correction tuyến tính và tọa độ ngoài kích thước KITTI cũ.
 */
#include "core/Tracker.hpp"
#include "core/Matching.hpp"
#include <stdexcept>
#include <iostream>
#include <limits>
using namespace ukf_deepsort;
/** @brief Dừng kiểm thử bằng ngoại lệ khi điều kiện đối chiếu không đạt. */
static void check(bool v) { if (!v) throw std::runtime_error("core regression failed"); }
/** @brief Chạy kiểm thử của file; lỗi đối chiếu làm tiến trình thất bại. */
int main() {
    std::vector<float> feature(256,0); feature[0]=1;

    // Đối chiếu n_init=1 và max_age=1 có được truyền xuống Track hay không.
    Tracker tracker(1,1,.42,.7,10);
    /** @brief Khởi tạo bbox theo tọa độ TLWH liên tục tính bằng pixel. */
    std::vector<Detection> detections{{BBox(200,100,80,100),.9f,2,feature},{BBox(500,100,80,100),.9f,2,feature}};
    /** @brief Kiểm tra engine đã được tạo; contract được xác nhận ở bước cấu hình. */
    tracker.update(detections,1920,1080,cv::Mat(),1);
    check(tracker.get_results(true,1).size()==2);
    /** @brief Kiểm tra engine đã được tạo; contract được xác nhận ở bước cấu hình. */
    tracker.update({},1920,1080,cv::Mat(),2);
    check(tracker.get_results(false,2).size()==2);
    /** @brief Kiểm tra engine đã được tạo; contract được xác nhận ở bước cấu hình. */
    tracker.update({},1920,1080,cv::Mat(),3);
    check(tracker.get_results(false,3).empty());

    // Tọa độ ngoài khung KITTI cũ phải được giữ nguyên; kiểm state/covariance hữu hạn qua nhiều bước.
    TrackUKF filter(10); TrackUKF::MeasurementVector z; z<<1600,700,.8,100;
    /** @brief Đặt mean từ observation XYAH, vận tốc ban đầu bằng 0 và khởi tạo covariance. */
    filter.initiate(z); check((TrackUKF::measurement_function(filter.mean())-z).norm()<1e-10);
    for (int i=0;i<100;++i) {
        filter.predict(); filter.update(z);
        check(filter.mean().allFinite()); check(filter.covariance().allFinite());
        Eigen::LLT<TrackUKF::StateCovariance> llt(filter.covariance()); check(llt.info()==Eigen::Success);
    }

    // Đối chiếu CMC với phép biến đổi mean/J·P·Jᵀ thực hiện tường minh.
    TrackUKF transformed(10); transformed.initiate(z);
    /** @brief Truy cập vector trạng thái 8 chiều của bộ lọc. */
    transformed.mean()(4)=10; transformed.mean()(5)=2; transformed.mean()(7)=.01;
    /** @brief Truy cập ma trận covariance trạng thái 8×8. */
    transformed.covariance()(0,4)=transformed.covariance()(4,0)=5;
    auto expected=transformed;
    cv::Mat H=(cv::Mat_<double>(2,3)<<1.1,0,3,0,1.1,-2);
    TrackUKF::StateCovariance J=TrackUKF::StateCovariance::Identity();
    J(0,0)=J(1,1)=J(3,3)=J(4,4)=J(5,5)=1.1;
    /** @brief Truy cập vector trạng thái 8 chiều của bộ lọc. */
    expected.mean()=J*expected.mean(); expected.mean()(0)+=3; expected.mean()(1)-=2;
    /** @brief Truy cập ma trận covariance trạng thái 8×8. */
    expected.covariance()=(J*expected.covariance()*J.transpose()).eval();
    /** @brief Kiểm tra engine đã được tạo; contract được xác nhận ở bước cấu hình. */
    expected.predict(); transformed.predict(H);
    check((transformed.mean()-expected.mean()).norm()<1e-7);
    check((transformed.covariance()-expected.covariance()).norm()<1e-5);

    // Correction XYAH phải cho mean giống nghiệm Kalman tuyến tính trực tiếp.
    TrackUKF linear(10); linear.initiate(z);
    /** @brief Truy cập vector trạng thái 8 chiều của bộ lọc. */
    auto before=linear.mean(); auto prior=linear.covariance(); auto observed=z; observed(0)+=8;
    Eigen::Matrix4d R=Eigen::Matrix4d::Zero();
    R(0,0)=R(1,1)=R(3,3)=9; R(2,2)=1e-4;
    Eigen::Matrix4d S=prior.block<4,4>(0,0)+R;
    Eigen::Matrix<double,8,4> K=S.ldlt().solve(prior.leftCols<4>().transpose()).transpose();
    auto exact=(before+K*(observed-z)).eval(); linear.update(observed);
    check((linear.mean()-exact).norm()<1e-8);
    Track track(10,1,2,BBox(1560,650,80,100),feature,1,30);
    /** @brief Khởi tạo bbox theo tọa độ TLWH liên tục tính bằng pixel. */
    std::vector<Track*> tracks{&track}; std::vector<Detection> dets{{BBox(1560,650,80,100),.9f,2,feature}};
    /** @brief Tính bình phương khoảng cách XYAH có xét covariance dự đoán và nhiễu đo. */
    auto distance=matching::compute_mahalanobis_distance(tracks,dets); check(distance[0][0]<1e-8);
    std::vector<std::vector<double>> cost{{std::numeric_limits<double>::quiet_NaN()}};
    std::vector<std::pair<int,int>> matches; std::vector<int> ut,ud;
    matching::linear_assignment(cost,tracks,dets,.7,matches,ut,ud); check(matches.empty());

    // Hai cặp recovery trong cùng vòng phải dùng snapshot mapping, không lệch sau erase.
    Tracker recovery(30,1,.05,.7,10);
    /** @brief Kiểm tra engine đã được tạo; contract được xác nhận ở bước cấu hình. */
    recovery.update(detections,1920,1080,cv::Mat(),1);
    std::vector<float> orthogonal(256,0); orthogonal[1]=1;
    for (auto& d:detections) d.feature=orthogonal;
    /** @brief Kiểm tra engine đã được tạo; contract được xác nhận ở bước cấu hình. */
    recovery.update(detections,1920,1080,cv::Mat(),2);
    /** @brief Lấy kết quả các track đã xác nhận, có thể chỉ lấy track vừa được quan sát. */
    auto result=recovery.get_results(true,2); check(result.size()==2);
    check(result[0].track_id==1 && result[1].track_id==2);

    // Hai bbox không giao nhau không được cứu lại chỉ vì cost bằng 1.
    for (auto& d:detections) d.bbox.y+=500;
    /** @brief Kiểm tra engine đã được tạo; contract được xác nhận ở bước cấu hình. */
    recovery.update(detections,1920,1080,cv::Mat(),3);
    /** @brief Lấy kết quả các track đã xác nhận, có thể chỉ lấy track vừa được quan sát. */
    result=recovery.get_results(true,3); check(result.size()==2);
    check(result[0].track_id>2 && result[1].track_id>2);
    std::cout<<"PASS: lifecycle, recovery, arbitrary-resolution gating, finite/SPD UKF\n";
}
