/**
 * @file Hungarian.hpp
 * @brief Khai báo solver Hungarian cho ma trận chi phí chữ nhật.
 * @details Solve() là API đang sử dụng; các khai báo private cũ được giữ nguyên trong đợt chỉ sửa comment.
 */
#pragma once

#include <vector>

namespace ukf_deepsort {

/** @brief Solver assignment chữ nhật; ngưỡng ghép và class gating do caller xử lý. */
class HungarianAlgorithm {
public:
    /**
     * @brief Tìm assignment có tổng cost nhỏ nhất cho ma trận chữ nhật hữu hạn.
     * @param[in] costMatrix Ma trận chữ nhật hữu hạn; hỗ trợ số hàng/cột khác nhau.
     * @param[out] assignment Cột 0-based cho từng hàng gốc; -1 nếu hàng không được ghép.
     * @return Tổng cost tối ưu; 0 nếu không có hàng hoặc cột.
     * @throws std::invalid_argument Nếu hàng không đều hoặc cost không hữu hạn.
     */
    static double Solve(const std::vector<std::vector<double>>& costMatrix, std::vector<int>& assignment);

private:
    // Khai báo lịch sử chưa có triển khai trong solver hiện tại; không được gọi từ Solve().
    static void assignmentoptimal(int* assignment, double* cost, double* distMatrixIn, int nOfRows, int nOfColumns);
    static void buildassignmentvector(int* assignment, bool* starMatrix, int nOfRows, int nOfColumns);
    static void computeassignmentcost(int* assignment, double* cost, double* distMatrixIn, int nOfRows);
    static void step2a(int* assignment, double* distMatrix, bool* starMatrix, bool* newStarMatrix, bool* primeMatrix, bool* coveredColumns, bool* coveredRows, int nOfRows, int nOfColumns, int minDim);
    static void step2b(int* assignment, double* distMatrix, bool* starMatrix, bool* newStarMatrix, bool* primeMatrix, bool* coveredColumns, bool* coveredRows, int nOfRows, int nOfColumns, int minDim);
    static void step3(int* assignment, double* distMatrix, bool* starMatrix, bool* newStarMatrix, bool* primeMatrix, bool* coveredColumns, bool* coveredRows, int nOfRows, int nOfColumns, int minDim);
    static void step4(int* assignment, double* distMatrix, bool* starMatrix, bool* newStarMatrix, bool* primeMatrix, bool* coveredColumns, bool* coveredRows, int nOfRows, int nOfColumns, int minDim, int row, int col);
    static void step5(int* assignment, double* distMatrix, bool* starMatrix, bool* newStarMatrix, bool* primeMatrix, bool* coveredColumns, bool* coveredRows, int nOfRows, int nOfColumns, int minDim);
};

}
