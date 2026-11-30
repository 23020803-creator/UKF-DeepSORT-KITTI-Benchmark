/**
 * @file Profiling.hpp
 * @brief Đánh dấu phạm vi NVTX theo vòng đời đối tượng.
 * @details Khi không bật USE_NVTX, lớp vẫn biên dịch nhưng không ghi sự kiện; các điểm đo không thay đổi luồng xử lý.
 */
#pragma once
#ifdef USE_NVTX
#include <nvToolsExt.h>
#endif
namespace ukf_deepsort {
/** @brief Đối tượng RAII ghép cặp mở/đóng NVTX; phải sống và hủy trên cùng luồng. */
class ProfileRange {
public:
    /**
     * @brief Mở phạm vi NVTX trên luồng hiện tại nếu instrumentation được bật.
     * @param[in] name Tên phạm vi NVTX, không dùng để điều khiển luồng xử lý.
     */
    explicit ProfileRange(const char* name) {
#ifdef USE_NVTX
        nvtxRangePushA(name);
#else
        (void)name;
#endif
    }
    /** @brief Đóng phạm vi NVTX đã mở bởi constructor trên cùng luồng. */
    ~ProfileRange() {
#ifdef USE_NVTX
        nvtxRangePop();
#endif
    }
    /** @brief Cấm sao chép để không chia sẻ hoặc giải phóng trùng tài nguyên sở hữu. */
    ProfileRange(const ProfileRange&) = delete;
    /** @brief Cấm gán sao chép tài nguyên đang được sở hữu. */
    ProfileRange& operator=(const ProfileRange&) = delete;
};
}
