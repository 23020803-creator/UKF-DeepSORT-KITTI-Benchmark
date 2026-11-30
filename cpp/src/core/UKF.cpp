/**
 * @file UKF.cpp
 * @brief Dự đoán sigma CTRV và correction tuyến tính cho observation XYAH.
 * @details P là covariance trạng thái, Q là nhiễu quá trình, R là nhiễu đo. CMC biến đổi cả mean và các tương quan chéo trong P.
 */
#include "core/UKF.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace ukf_deepsort {

/** @brief Khởi tạo trọng số sigma và dt theo FPS nguồn; FPS không dương dùng dt = 0.1 giây. */
TrackUKF::TrackUKF(double fps) {
    dt_ = (fps > 0.0) ? (1.0 / fps) : 0.1;
    init_sigma_weights();
}

/** @brief Tính trọng số mean/covariance của phép biến đổi sigma theo Merwe. */
void TrackUKF::init_sigma_weights() {
    double n = static_cast<double>(DIM_X);
    lambda_ = alpha_ * alpha_ * (n + kappa_) - n;
    double c = n + lambda_;

    // Sigma trung tâm có trọng số riêng; Wc bổ sung hiệu chỉnh phân bố theo beta.
    Wm_(0) = lambda_ / c;
    Wc_(0) = lambda_ / c + (1.0 - alpha_ * alpha_ + beta_);

    for (int i = 1; i < NUM_SIGMAS; ++i) {
        Wm_(i) = 0.5 / c;
        Wc_(i) = 0.5 / c;
    }
}

/** @brief Đối xứng và chặn trị riêng covariance; dùng jitter nếu phân rã eigen thất bại. */
TrackUKF::StateCovariance TrackUKF::enforce_spd(const StateCovariance& matrix, double min_eig) {
    if (!matrix.allFinite()) throw std::runtime_error("Non-finite UKF covariance");
    StateCovariance sym = (matrix + matrix.transpose()) * 0.5;
    Eigen::SelfAdjointEigenSolver<StateCovariance> es(sym);
    if (es.info() == Eigen::Success) {
        Eigen::Matrix<double, DIM_X, 1> ev = es.eigenvalues().cwiseMax(min_eig);
        return es.eigenvectors() * ev.asDiagonal() * es.eigenvectors().transpose();
    }
    // Fallback chỉ thêm jitter; không chứng minh mọi ma trận đầu vào đều trở thành SPD.
    return sym + StateCovariance::Identity() * min_eig;
}

/** @brief Đối xứng và chặn trị riêng covariance đo; dùng jitter nếu phân rã thất bại. */
TrackUKF::MeasurementCovariance TrackUKF::enforce_spd_meas(const MeasurementCovariance& matrix, double min_eig) {
    if (!matrix.allFinite()) throw std::runtime_error("Non-finite UKF measurement covariance");
    MeasurementCovariance sym = (matrix + matrix.transpose()) * 0.5;
    Eigen::SelfAdjointEigenSolver<MeasurementCovariance> es(sym);
    if (es.info() == Eigen::Success) {
        Eigen::Matrix<double, DIM_Z, 1> ev = es.eigenvalues().cwiseMax(min_eig);
        return es.eigenvectors() * ev.asDiagonal() * es.eigenvectors().transpose();
    }
    // Fallback chỉ thêm jitter khi phân rã thất bại; caller vẫn kiểm solver.
    return sym + MeasurementCovariance::Identity() * min_eig;
}

/** @brief Tạo nhiễu quá trình theo chiều cao; hiện chưa hiệu chỉnh Q theo dt biến thiên. */
TrackUKF::StateCovariance TrackUKF::get_dynamic_Q(double h) const {
    // Q hiện tăng theo kích thước mục tiêu, chưa mô hình hóa dt biến thiên.
    double std_pos = 0.05 * h;
    double std_vel = 0.5 * h;

    StateCovariance Q = StateCovariance::Zero();
    Q(0, 0) = std_pos * std_pos;
    Q(1, 1) = std_pos * std_pos;
    Q(3, 3) = std_pos * std_pos;
    Q(2, 2) = 1e-4;

    Q(4, 4) = std_vel * std_vel;
    Q(5, 5) = std_vel * std_vel;
    Q(6, 6) = 1e-4;
    Q(7, 7) = 1e-4;

    /** @brief Đối xứng và chặn trị riêng covariance; dùng jitter nếu phân rã eigen thất bại. */
    return enforce_spd(Q);
}

/** @brief Đặt mean từ observation XYAH, vận tốc ban đầu bằng 0 và khởi tạo covariance. */
void TrackUKF::initiate(const MeasurementVector& measurement) {
    x_.setZero();
    x_.head<4>() = measurement;

    double h = measurement(3);
    P_.setZero();

    double p_pos = (0.1 * h) * (0.1 * h);
    P_(0, 0) = p_pos;
    P_(1, 1) = p_pos;
    P_(3, 3) = p_pos;
    P_(2, 2) = 1e-2;

    // Khởi tạo bất định vận tốc lớn vì observation đầu chưa cung cấp vận tốc.
    double p_vel = (10.0 * h) * (10.0 * h);
    P_(4, 4) = p_vel;
    P_(5, 5) = p_vel;
    P_(6, 6) = 1e-2;
    P_(7, 7) = 1e-2;

    /** @brief Đối xứng và chặn trị riêng covariance; dùng jitter nếu phân rã eigen thất bại. */
    P_ = enforce_spd(P_);
}

/** @brief Chiếu state sang bốn chiều XYAH liên tục, không clip hay dùng sentinel. */
TrackUKF::MeasurementVector TrackUKF::measurement_function(const StateVector& x) {

    return x.head<DIM_Z>();
}

/** @brief Lan truyền CTRV trong dt giây và biến đổi chiều cao theo exp(gamma·dt). */
TrackUKF::StateVector TrackUKF::transition_function(const StateVector& x, double dt) {
    double cx    = x(0);
    double cy    = x(1);
    double a     = x(2);
    double h     = x(3);
    double vx    = x(4);
    double vy    = x(5);
    double omega = x(6);
    double gamma = x(7);

    double cx_new, cy_new, vx_new, vy_new;
    // Dùng giới hạn chuyển động thẳng để tránh chia cho omega gần 0.
    if (std::abs(omega) < 1e-4) {
        cx_new = cx + vx * dt;
        cy_new = cy + vy * dt;
        vx_new = vx;
        vy_new = vy;
    } else {
        double sin_w = std::sin(omega * dt);
        double cos_w = std::cos(omega * dt);
        cx_new = cx + (vx / omega) * sin_w - (vy / omega) * (1.0 - cos_w);
        cy_new = cy + (vx / omega) * (1.0 - cos_w) + (vy / omega) * sin_w;

        vx_new = vx * cos_w - vy * sin_w;
        vy_new = vx * sin_w + vy * cos_w;
    }

    double a_new = a;
    // Gamma là tốc độ log-height; chiều cao đổi theo hàm mũ trong dt giây.
    double h_new = h * std::exp(gamma * dt);

    StateVector out;
    out << cx_new, cy_new, a_new, h_new, vx_new, vy_new, omega, gamma;
    return out;
}

/** @brief Bù CMC rồi lan truyền sigma để dự đoán mean/covariance. */
void TrackUKF::predict(const cv::Mat& H_camera) {

    // Ánh xạ mean và covariance từ hệ ảnh trước sang hệ ảnh hiện tại.
    if (!H_camera.empty() && H_camera.rows == 2 && H_camera.cols == 3 && H_camera.channels() == 1) {
        cv::Mat affine;
        H_camera.convertTo(affine,CV_64F);
        if (cv::checkRange(affine)) {
            Eigen::Matrix2d A;
            A << affine.at<double>(0,0),affine.at<double>(0,1),
                 affine.at<double>(1,0),affine.at<double>(1,1);
            double scale = std::sqrt(std::abs(A.determinant()));
            if (std::isfinite(scale) && scale > 1e-6) {
                x_.head<2>() = (A*x_.head<2>()).eval();
                x_(0) += affine.at<double>(0,2); x_(1) += affine.at<double>(1,2);
                x_.segment<2>(4) = (A*x_.segment<2>(4)).eval();
                x_(3) *= scale;

                // J giữ gamma không đổi; phép nhân toàn P truyền cả covariance chéo.
                StateCovariance J = StateCovariance::Identity();
                J.block<2,2>(0,0) = A; J.block<2,2>(4,4) = A; J(3,3) = scale;
                P_ = (J*P_*J.transpose()).eval();
            }
        }
    }

    /** @brief Đối xứng và chặn trị riêng covariance; dùng jitter nếu phân rã eigen thất bại. */
    P_ = enforce_spd(P_);
    /** @brief Tạo nhiễu quá trình theo chiều cao; hiện chưa hiệu chỉnh Q theo dt biến thiên. */
    StateCovariance Q = get_dynamic_Q(x_(3));

    double n = static_cast<double>(DIM_X);
    double gamma = std::sqrt(n + lambda_);

    // Lấy căn covariance để tạo 17 sigma points quanh mean dự đoán.
    Eigen::SelfAdjointEigenSolver<StateCovariance> es(P_);
    Eigen::Matrix<double, DIM_X, 1> ev = es.eigenvalues().cwiseMax(1e-5);
    StateCovariance sqrtP = es.eigenvectors() * ev.cwiseSqrt().asDiagonal();

    Eigen::Matrix<double, DIM_X, NUM_SIGMAS> sigmas;
    sigmas.col(0) = x_;
    for (int i = 0; i < DIM_X; ++i) {
        sigmas.col(i + 1)         = x_ + gamma * sqrtP.col(i);
        sigmas.col(i + 1 + DIM_X) = x_ - gamma * sqrtP.col(i);
    }

    // Lan truyền từng sigma qua CTRV, rồi khôi phục moment bằng trọng số Merwe.
    Eigen::Matrix<double, DIM_X, NUM_SIGMAS> sigmas_f;
    for (int i = 0; i < NUM_SIGMAS; ++i) {
        sigmas_f.col(i) = transition_function(sigmas.col(i), dt_);
    }

    StateVector x_pred = StateVector::Zero();
    for (int i = 0; i < NUM_SIGMAS; ++i) {
        x_pred += Wm_(i) * sigmas_f.col(i);
    }

    StateCovariance P_pred = StateCovariance::Zero();
    for (int i = 0; i < NUM_SIGMAS; ++i) {
        StateVector diff = sigmas_f.col(i) - x_pred;
        P_pred += Wc_(i) * (diff * diff.transpose());
    }
    // Bổ sung nhiễu quá trình sau khi cộng moment của các sigma đã lan truyền.
    P_pred += Q;

    x_ = x_pred;
    if (!x_.allFinite()) throw std::runtime_error("Non-finite UKF prediction");
    /** @brief Đối xứng và chặn trị riêng covariance; dùng jitter nếu phân rã eigen thất bại. */
    P_ = enforce_spd(P_pred);
}

/** @brief Correction XYAH bằng giải hệ LDLT và covariance Joseph. */
void TrackUKF::update(const MeasurementVector& measurement) {
    double h = std::max(x_(3), 1.0);
    double std_pos = 0.03 * h;
    double std_h   = 0.03 * h;

    MeasurementCovariance R = MeasurementCovariance::Zero();
    R(0, 0) = std_pos * std_pos;
    R(1, 1) = std_pos * std_pos;
    R(2, 2) = 1e-4;
    R(3, 3) = std_h * std_h;
    /** @brief Đối xứng và chặn trị riêng covariance đo; dùng jitter nếu phân rã thất bại. */
    R = enforce_spd_meas(R);

    if (!measurement.allFinite()) throw std::runtime_error("Non-finite UKF measurement");
    // Observation tuyến tính nên không cần sinh lại sigma trong correction.
    MeasurementVector z_pred = x_.head<DIM_Z>();
    /** @brief Đối xứng và chặn trị riêng covariance đo; dùng jitter nếu phân rã thất bại. */
    MeasurementCovariance Pzz = enforce_spd_meas(P_.block<DIM_Z,DIM_Z>(0,0) + R);
    Eigen::Matrix<double,DIM_X,DIM_Z> Pxz = P_.leftCols<DIM_Z>();
    // Giải hệ để lấy Kalman gain, tránh tạo nghịch đảo Pzz tường minh.
    Eigen::LDLT<MeasurementCovariance> solver(Pzz);
    if (solver.info() != Eigen::Success || !solver.isPositive()) throw std::runtime_error("UKF correction factorization failed");
    Eigen::Matrix<double,DIM_X,DIM_Z> K = solver.solve(Pxz.transpose()).transpose();
    x_ += K*(measurement-z_pred);
    if (!x_.allFinite()) throw std::runtime_error("Non-finite UKF correction");

    // Dạng Joseph giảm sai số đối xứng/PSD do làm tròn trong phép trừ covariance.
    StateCovariance I_KH = StateCovariance::Identity();
    I_KH.leftCols<DIM_Z>() -= K;
    /** @brief Đối xứng và chặn trị riêng covariance; dùng jitter nếu phân rã eigen thất bại. */
    P_ = enforce_spd((I_KH*P_*I_KH.transpose() + K*R*K.transpose()).eval());
}

}
