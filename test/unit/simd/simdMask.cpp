/* Copyright 2024 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <iostream>
#include <string>
#include <tuple>

/** @file
 *
 *  This file is testing simd mask functionality.
 *  We do not use constexpr because depending on the implementation the underlying native types are not constexpr.
 *  At least in any case the constructor of std::simd_mask is not constexpr.
 */

TEST_CASE("simd mask 1D", "[simd mask vector]")
{
    using namespace alpaka;

    auto mask = makeSimdMask<uint32_t>(true);
    CHECK(mask.width() == 1);
    CHECK(mask.x() == true);
    CHECK(mask.r() == true);
    CHECK(mask.s0() == true);
    CHECK(mask[0] == true);

    auto maskTrue = SimdMask<uint32_t, 1u>::fill(true);
    CHECK((maskTrue == SimdMask<uint32_t, 1u>(true)).reduce(std::logical_and{}));
}

namespace
{
    template<typename T>
    concept HasMaskBits = requires(T const& mask) { mask.toBits(); };

    static_assert(!HasMaskBits<alpaka::SimdMask<uint8_t, 65u>>);

    template<typename T, uint32_t T_width>
    void checkMaskBits()
    {
        using Mask = alpaka::SimdMask<T, T_width>;
        CHECK(Mask::fill(false).toBits() == 0u);
        CHECK(Mask::fill(true).toBits() == (~uint64_t{0} >> (64u - T_width)));

        for(uint32_t lane = 0; lane < T_width; ++lane)
        {
            auto mask = Mask::fill(false);
            mask[lane] = true;
            CHECK(mask.toBits() == (uint64_t{1} << lane));
        }
    }
} // namespace

TEST_CASE("SIMD mask bits follow lane order", "[simd mask vector]")
{
    checkMaskBits<uint32_t, 1u>();
    checkMaskBits<uint32_t, 3u>();
    checkMaskBits<uint8_t, 16u>();
    checkMaskBits<uint8_t, 32u>();
    checkMaskBits<uint8_t, 64u>();

    auto const values = alpaka::Simd<int, 4u>{-1, 0, -2, 1};
    CHECK((values < 0).toBits() == 0b0101u);
}
