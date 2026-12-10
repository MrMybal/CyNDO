// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/host_allocator.hpp"
#include "cynnl/core/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace cyndo {

using cynnl::Result;
using cynnl::Status;
using cynnl::StatusCode;
using cynnl::Vector;

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3() noexcept = default;
    constexpr Vec3(float x_, float y_, float z_) noexcept : x(x_), y(y_), z(z_) {}

    [[nodiscard]] constexpr float& operator[](uint32_t i) noexcept { return i == 0 ? x : (i == 1 ? y : z); }
    [[nodiscard]] constexpr float operator[](uint32_t i) const noexcept { return i == 0 ? x : (i == 1 ? y : z); }

    [[nodiscard]] constexpr Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    [[nodiscard]] constexpr Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    [[nodiscard]] constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    [[nodiscard]] constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    [[nodiscard]] constexpr Vec3 operator/(float s) const noexcept { return {x / s, y / s, z / s}; }

    constexpr Vec3& operator+=(const Vec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    constexpr Vec3& operator-=(const Vec3& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
    constexpr Vec3& operator*=(float s) noexcept { x *= s; y *= s; z *= s; return *this; }
};

[[nodiscard]] constexpr Vec3 operator*(float s, const Vec3& v) noexcept { return v * s; }

[[nodiscard]] constexpr float dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

[[nodiscard]] constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}

[[nodiscard]] constexpr float lengthSq(const Vec3& v) noexcept { return dot(v, v); }
[[nodiscard]] inline float length(const Vec3& v) noexcept { return std::sqrt(lengthSq(v)); }

[[nodiscard]] inline Vec3 normalizeSafe(const Vec3& v, float eps = 1e-12f) noexcept {
    const float l = length(v);
    return (l > eps) ? (v / l) : Vec3{0.0f, 0.0f, 0.0f};
}

// Column-major 3x3 matrix: m[col][row]
struct Mat3 {
    std::array<Vec3, 3> cols{};

    constexpr Mat3() noexcept = default;
    constexpr Mat3(const Vec3& c0, const Vec3& c1, const Vec3& c2) noexcept : cols{c0, c1, c2} {}

    [[nodiscard]] static constexpr Mat3 identity() noexcept {
        return Mat3{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
    }

    [[nodiscard]] constexpr Vec3& col(uint32_t j) noexcept { return cols[j]; }
    [[nodiscard]] constexpr const Vec3& col(uint32_t j) const noexcept { return cols[j]; }

    [[nodiscard]] constexpr float operator()(uint32_t row, uint32_t c) const noexcept {
        return cols[c][row];
    }
    [[nodiscard]] constexpr float& operator()(uint32_t row, uint32_t c) noexcept {
        return cols[c][row];
    }

    [[nodiscard]] constexpr Vec3 operator*(const Vec3& v) const noexcept {
        return cols[0] * v.x + cols[1] * v.y + cols[2] * v.z;
    }

    [[nodiscard]] constexpr Mat3 operator*(const Mat3& b) const noexcept {
        return Mat3{(*this) * b.cols[0], (*this) * b.cols[1], (*this) * b.cols[2]};
    }

    [[nodiscard]] constexpr Mat3 operator+(const Mat3& b) const noexcept {
        return Mat3{cols[0] + b.cols[0], cols[1] + b.cols[1], cols[2] + b.cols[2]};
    }

    [[nodiscard]] constexpr Mat3 operator*(float s) const noexcept {
        return Mat3{cols[0] * s, cols[1] * s, cols[2] * s};
    }

    [[nodiscard]] constexpr Mat3 transpose() const noexcept {
        return Mat3{
            {cols[0].x, cols[1].x, cols[2].x},
            {cols[0].y, cols[1].y, cols[2].y},
            {cols[0].z, cols[1].z, cols[2].z}
        };
    }

    [[nodiscard]] constexpr float det() const noexcept {
        return dot(cols[0], cross(cols[1], cols[2]));
    }

    [[nodiscard]] constexpr float frobeniusSq() const noexcept {
        return lengthSq(cols[0]) + lengthSq(cols[1]) + lengthSq(cols[2]);
    }

    [[nodiscard]] constexpr Mat3 cofactor() const noexcept {
        return Mat3{
            cross(cols[1], cols[2]),
            cross(cols[2], cols[0]),
            cross(cols[0], cols[1])
        };
    }

    [[nodiscard]] inline Mat3 inverse(float eps = 1e-18f) const noexcept {
        const float d = det();
        if (std::abs(d) <= eps) {
            return Mat3{};
        }
        return cofactor().transpose() * (1.0f / d);
    }
};

// Constants matching Slang public module cyndo.slang
inline constexpr uint32_t kNodeInputDim = 20u;
inline constexpr uint32_t kNodeLatentDim = 32u;
inline constexpr uint32_t kNodeUpdateInputDim = 64u; // [h_i (32), agg_i (32)] <= cynnl::kMaxEncodingInputDim
inline constexpr uint32_t kNodeOutputDim = 3u;
inline constexpr uint32_t kMaxMessagePassingSteps = 4u;

} // namespace cyndo
