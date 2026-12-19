#pragma once

#include <atomic>

namespace ba
{
inline std::atomic<bool> transform_only{false};
inline std::atomic<unsigned> blas_builds{0};
inline std::atomic<unsigned> tlas_builds{0};
inline std::atomic<unsigned> tlas_refits{0};
} // namespace ba
