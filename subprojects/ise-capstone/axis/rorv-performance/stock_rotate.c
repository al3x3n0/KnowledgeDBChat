#include <arm_sve.h>

svuint32_t stock_rotate(svuint32_t data, svuint32_t right_count,
                       svuint32_t left_count) {
    svbool_t all = svptrue_b32();
    svuint32_t low = svlsr_u32_x(all, data, right_count);
    svuint32_t high = svlsl_u32_x(all, data, left_count);
    return svorr_u32_x(all, low, high);
}
