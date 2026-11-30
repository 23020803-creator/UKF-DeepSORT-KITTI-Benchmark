/**
 * @file UKF.hpp
 * @brief Khai báo bộ lọc trạng thái 8 chiều với dự đoán CTRV.
 * @details State: [cx, cy, a, h, vx, vy, omega, gamma]. Vị trí/chiều cao tính bằng pixel; vận tốc pixel/giây; omega radian/giây; gamma là tốc độ log-height mỗi giây. Observation là XYAH liên tục, không clip theo ảnh.
 */
#pragma once

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <vector>

namespace ukf_deepsort {

/** @brief Bộ lọc 8 chiều: prediction sigma CTRV, correction tuyến tính XYAH và bù CMC. */
class TrackUKF {
public:
    static constexpr int DIM_X = 8; ///< Số chiều state.
    static constexpr int DIM_Z = 4; ///< Số chiều observation XYAH.
    static constexpr int NUM_SIGMAS = 2 * DIM_X + 1; ///< 17 điểm sigma cho state 8 chiều.

    using StateVector = Eigen::Matrix<double, DIM_X, 1>;
    using StateCovariance = Eigen::Matrix<double, DIM_X, DIM_X>;
    using MeasurementVector = Eigen::Matrix<double, DIM_Z, 1>;
    using MeasurementCovariance = Eigen::Matrix<double, DIM_Z, DIM_Z>;

    /** @brief Khởi tạo trọng số sigma và dt theo FPS nguồn; FPS không dương dùng dt = 0.1 giây. */
    explicit TrackUKF(double fps = 10.0);

    /**
     * @brief Đặt mean từ observation XYAH, vận tốc ban đầu bằng 0 và khởi tạo covariance.
     * @param[in] measurement Observation [cx,cy,a,h] hữu hạn, chiều cao dương.
     * @note Caller xác thực bbox trước khi khởi tạo; không suy vận tốc từ một observation.
     */
    void initiate(const MeasurementVector& measurement);

    /**
     * @brief Bù camera rồi dự đoán state/covariance bằng sigma CTRV.
     * @param[in] H_camera Transform 2×3, một kênh, chuyển về CV_64F; có thể rỗng.
     * @throws std::runtime_error Nếu xuất hiện state/covariance không hữu hạn.
     */
    void predict(const cv::Mat& H_camera = cv::Mat());

    /**
     * @brief Correction tuyến tính XYAH bằng LDLT và covariance dạng Joseph.
     * @param[in] measurement Observation [cx,cy,a,h] cùng tọa độ ảnh gốc.
     * @throws std::runtime_error Nếu measurement/covariance lỗi hoặc solver thất bại.
     */
    void update(const MeasurementVector& measurement);

    /** @brief Truy cập vector trạng thái 8 chiều của bộ lọc. */
    inline const StateVector& mean() const { return x_; }
    /** @brief Truy cập vector trạng thái 8 chiều của bộ lọc. */
    inline StateVector& mean() { return x_; }

    /** @brief Truy cập ma trận covariance trạng thái 8×8. */
    inline const StateCovariance& covariance() const { return P_; }
    /** @brief Truy cập ma trận covariance trạng thái 8×8. */
    inline StateCovariance& covariance() { return P_; }

    /** @brief Chiếu state sang bốn chiều XYAH liên tục, không clip hay dùng sentinel. */
    static MeasurementVector measurement_function(const StateVector& x);

    /**
     * @brief Lan truyền CTRV trong dt giây và biến đổi chiều cao theo exp(gamma·dt).
     * @param[in] x State [cx,cy,a,h,vx,vy,omega,gamma].
     * @param[in] dt Bước thời gian tính bằng giây.
     * @return State sau dt; dùng nhánh chuyển động thẳng khi |omega| < 1e-4.
     */
    static StateVector transition_function(const StateVector& x, double dt);

private:
    double dt_{0.1}; ///< Bước thời gian giây, hiện cố định theo FPS nguồn.

    StateVector x_{StateVector::Zero()}; ///< Mean [cx,cy,a,h,vx,vy,omega,gamma].
    StateCovariance P_{StateCovariance::Identity()}; ///< Covariance 8×8, gồm cả tương quan chéo giữa các chiều.

    double alpha_{0.3}; ///< Độ phân tán các sigma quanh mean.
    double beta_{2.0}; ///< Hiệu chỉnh prior phân bố; 2 thường dùng với Gaussian.
    double kappa_{0.0}; ///< Tham số phụ của phép biến đổi sigma.
    double lambda_{0.0}; ///< Hệ số suy ra từ alpha, kappa và số chiều.

    Eigen::Matrix<double, NUM_SIGMAS, 1> Wm_; ///< Trọng số khôi phục mean.
    Eigen::Matrix<double, NUM_SIGMAS, 1> Wc_; ///< Trọng số khôi phục covariance.

    /** @brief Tính trọng số mean/covariance của phép biến đổi sigma theo Merwe. */
    void init_sigma_weights();
    /** @brief Tạo nhiễu quá trình theo chiều cao; hiện chưa hiệu chỉnh Q theo dt biến thiên. */
    StateCovariance get_dynamic_Q(double h) const;
    /** @brief Đối xứng và chặn trị riêng covariance; dùng jitter nếu phân rã eigen thất bại. */
    static StateCovariance enforce_spd(const StateCovariance& matrix, double min_eig = 1e-5);
    /** @brief Đối xứng và chặn trị riêng covariance đo; dùng jitter nếu phân rã thất bại. */
    static MeasurementCovariance enforce_spd_meas(const MeasurementCovariance& matrix, double min_eig = 1e-5);
};

}
