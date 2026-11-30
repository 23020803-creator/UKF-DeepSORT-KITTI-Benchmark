# Quy chuẩn comment C++ tiếng Việt

Áp dụng cho mã dự án trong `main.cpp`, `include/`, `src/`, `tests/`, CMake và script shell. Không áp dụng vào thư viện tải để kiểm tra, thư mục build, file nhị phân hoặc tài liệu Markdown đã có. Dùng UTF-8, giữ nguyên định danh, tên thuật toán và tên API thư viện.

## 1. Mô tả file

Đầu mỗi file C++/CUDA có Doxygen:

```cpp
/**
 * @file ReidExtractor.cpp
 * @brief Trích xuất feature ReID theo micro-batch trong cùng frame.
 * @details Giữ ánh xạ slot về detection gốc và chuẩn hóa L2 từng feature.
 */
```

`@brief` nêu vai trò file. `@details` nêu hợp đồng dữ liệu, thuật toán hoặc giới hạn cần biết trước khi đọc. Không ghi lịch sử hội thoại hay cam kết hiệu năng chưa đo.

## 2. Lớp, cấu trúc và API

- Lớp/cấu trúc có `@brief` mô tả trách nhiệm, quyền sở hữu hoặc trạng thái được lưu.
- Hợp đồng hàm nằm ở header: `@param[in]`, `@param[out]`, `@param[in,out]` theo chiều dữ liệu; `@return` nêu cả kết quả lỗi nếu có.
- Chỉ ghi `@throws` cho ngoại lệ thực sự được triển khai; dùng `@pre` cho điều kiện caller phải bảo đảm nhưng hàm chưa tự kiểm tra.
- Hàm lấy giá trị đơn giản chỉ cần Doxygen một dòng. Định nghĩa trong `.cpp` có mô tả ngắn; không lặp lại toàn bộ danh sách tham số đã có ở header.
- Hàm hủy và thao tác copy bị cấm phải giải thích tài nguyên hoặc lý do cấm copy. Không mô tả một constructor bị `delete` như thao tác đang thực thi.

```cpp
/**
 * @brief Clip hai góc bbox vào ảnh và tính lại TLWH.
 * @param[in] b BBox liên tục theo pixel, chưa clip.
 * @param[in] width Chiều rộng ảnh dương theo pixel.
 * @param[in] height Chiều cao ảnh dương theo pixel.
 * @param[out] out Chỉ được ghi khi giao với ảnh còn diện tích dương.
 * @return false nếu bbox lỗi hoặc hoàn toàn ngoài ảnh.
 */
bool clip_bbox(const BBox& b, int width, int height, BBox& out);
```

## 3. Biến thành viên và đơn vị

Dùng `///<` sau khai báo khi cần giải thích đơn vị, hệ tọa độ, shape, quyền sở hữu hoặc giá trị đặc biệt:

```cpp
double dt_{0.1}; ///< Bước thời gian giây theo FPS nguồn.
std::vector<float> feature; ///< Embedding L2; rỗng nếu chưa có feature hợp lệ.
```

Phân biệt rõ pixel với pixel/giây, số float với số byte, shape hiện tại với capacity đã cấp, tọa độ ảnh gốc với ảnh thu nhỏ, chỉ số cục bộ với chỉ số danh sách gốc.

## 4. Comment bên trong thuật toán

Dùng `//` để giải thích mục đích, bất biến hoặc lý do của một nhóm lệnh. Không diễn giải máy móc từng phép gán/vòng lặp. Không dùng các hàng dấu `====` để trang trí.

```cpp
// Giữ snapshot vì erase unmatched sẽ làm đổi vị trí các chỉ số còn lại.
const auto recovery_track_indices = unmatched_trks_idx;
```

Các đoạn cần giải thích gồm: gating và mapping association; state/covariance UKF; hệ tọa độ CMC; dtype/layout/shape tensor; stream và thời điểm đồng bộ; batch tail và scatter feature; phạm vi timing; seed và nghiệm tham chiếu của test.

Nêu đúng giới hạn hiện tại: `infer()` có chờ GPU, IoM dùng diện tích nhỏ hơn nên đối xứng, fallback jitter không tự chứng minh mọi covariance là SPD, confidence track hiện là placeholder. Heuristic phải được gọi là heuristic, không mô tả như bảo đảm độ chính xác.

## 5. CMake và shell

Dùng `#` với `@file`, `@brief` ở đầu file và mô tả tham số/biến môi trường. Giữ shebang ở dòng đầu script. Comment tập trung vào cấu hình, tương thích SDK, giới hạn RAM và cách tránh ghi đè baseline; không đổi chuỗi thông báo hay câu lệnh chỉ để dịch comment.

## 6. Kiểm tra khi chỉ sửa comment

Đợt chuẩn hóa này đối chiếu token C++ trước/sau khi loại comment, gồm cả nội dung string/character literal. Với CMake/shell, đối chiếu nguyên các dòng lệnh không phải comment. Mục tiêu là giữ nguyên logic, định danh, giá trị, tùy chọn build và thông báo runtime.

Comment không được thay thế kiểm thử. Các giới hạn kiểm chứng TensorRT/CUDA trên Nano vẫn theo [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).
