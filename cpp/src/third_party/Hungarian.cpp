/**
 * @file Hungarian.cpp
 * @brief Giải assignment bằng Hungarian với đường tăng ngắn nhất dạng lặp.
 * @details Dùng hệ số thế đối ngẫu và đường tăng; chuyển vị nếu số hàng lớn hơn số cột rồi ánh xạ nghiệm về ma trận gốc.
 */
#include "third_party/Hungarian.hpp"
#include <vector>
#include <algorithm>
#include <limits>
#include <cmath>
#include <stdexcept>

namespace ukf_deepsort {

/** @brief Tìm assignment có tổng cost nhỏ nhất cho ma trận chữ nhật hữu hạn. */
double HungarianAlgorithm::Solve(const std::vector<std::vector<double>>& costMatrix, std::vector<int>& assignment) {
    int nRows = static_cast<int>(costMatrix.size());
    if (nRows == 0) {
        assignment.clear();
        return 0.0;
    }
    int nCols = static_cast<int>(costMatrix[0].size());
    for (const auto& row : costMatrix) {
        if (row.size() != size_t(nCols)) throw std::invalid_argument("Hungarian: ragged matrix");
        for (double value : row)
            if (!std::isfinite(value)) throw std::invalid_argument("Hungarian: non-finite cost");
    }

    if (nCols == 0) {
        assignment.assign(nRows, -1);
        return 0.0;
    }

    bool transposed = false;
    std::vector<std::vector<double>> C = costMatrix;
    int n = nRows;
    int m = nCols;

    // Đưa về số hàng ≤ số cột; cuối hàm phải đảo mapping về ma trận gốc.
    if (n > m) {
        transposed = true;
        C.assign(m, std::vector<double>(n, 0.0));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < m; ++j) {
                C[j][i] = costMatrix[i][j];
            }
        }
        std::swap(n, m);
    }

    // u/v là thế đối ngẫu; p lưu hàng ghép với cột, way lưu đường tăng trước đó.
    std::vector<double> u(n + 1, 0.0);
    std::vector<double> v(m + 1, 0.0);
    std::vector<int> p(m + 1, 0);
    std::vector<int> way(m + 1, 0);

    const double INF = std::numeric_limits<double>::infinity();

    // Chỉ số nội bộ 1-based; cột 0 là nút giả để khởi đầu mỗi đường tăng.
    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(m + 1, INF);
        std::vector<bool> used(m + 1, false);

        // Mở rộng đường tăng đến khi gặp cột tự do; minv/way lưu đường đi tốt nhất.
        do {
            used[j0] = true;
            int i0 = p[j0];
            double delta = INF;
            int j1 = 0;

            for (int j = 1; j <= m; ++j) {
                if (!used[j]) {
                    // Cost rút gọn theo thế đối ngẫu; minv giữ khoảng cách tốt nhất tới cột chưa xét.
                    double cur = C[i0 - 1][j - 1] - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }

            // Cập nhật thế với delta để mở rộng đường tăng mà giữ tính khả thi đối ngẫu.
            for (int j = 0; j <= m; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        // Truy vết way để đảo các cạnh, thêm một cặp vào assignment hiện tại.
        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    // Theo đối ngẫu, -v[0] là tổng cost tối ưu của assignment hiện tại.
    double total_cost = -v[0];

    // Chuyển nghiệm 1-based về cột 0-based; hàng không ghép giữ -1.
    if (!transposed) {
        assignment.assign(nRows, -1);
        for (int j = 1; j <= m; ++j) {
            if (p[j] > 0) {
                assignment[p[j] - 1] = j - 1;
            }
        }
    } else {
        assignment.assign(nRows, -1);
        for (int j = 1; j <= m; ++j) {
            if (p[j] > 0) {
                assignment[j - 1] = p[j] - 1;
            }
        }
    }

    return total_cost;
}

}
