// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <stddef.h>
#include <stdint.h>

namespace PyroWave
{
// Joint multi-stream rate-distortion allocation for PyroWave.
//
// Each stream's analyze pass fills 128 distortion-per-word buckets (1.5 dB per
// bucket, each with 16 spatial subdivisions) in its bucket buffer, then computes
// their cumulative savings prefix sum. Rather than solving each stream against a
// rigid per-stream byte wall, joint RDO finds one global bucket threshold across
// all streams in the frame against the frame's total byte budget while shifting
// higher-bpp streams (e.g. foveated insets) upward in bucket space so a uniformly
// complex frame preserves the requested inset-vs-periphery bpp split, and any
// simpler stream automatically donates unused bytes to busier streams (matching
// stereo sharpness across L/R eyes).
//
// solve_joint_rdo() is the exact bit-for-bit C++ reference for shaders/joint_rdo.comp.

static constexpr uint32_t JointRdoMaxStreams = 4;
static constexpr uint32_t JointRdoBuckets = 128;
static constexpr uint32_t JointRdoSubdivisions = 16;
static constexpr uint32_t JointRdoBucketStride = JointRdoBuckets * JointRdoSubdivisions;
static constexpr uint32_t JointRdoBucketOffsetBytes = 64;
static constexpr uint32_t JointRdoSofHeaderBytes = 8;

// High-rate transform coding yields ~6 dB SNR per bit/pixel (D ~ 2^(-2*bpp)), and
// PyroWave's buckets are spaced 1.5 dB apart (2 * log2(dD/dW)), giving 4 buckets
// per 1.0 bpp difference between higher-density and lower-density streams.
static constexpr double JointRdoBucketsPerBpp = 4.0;
static constexpr int32_t JointRdoMaxBucketBias = 24;

struct JointRdoPlan
{
	uint32_t total_bytes = 0;
	std::array<uint32_t, JointRdoMaxStreams> stream_max_bytes = {};
	std::array<int32_t, JointRdoMaxStreams> bucket_bias = {};
};

// Builds the frame-level total cap, per-stream buffer/access-unit water-filling
// caps, and non-negative bucket priority biases from each stream's nominal budget
// and encoded pixel count (width * height).
//
// - max_access_unit_bytes caps any single stream's upper bound (0 or UINT32_MAX
//   means no extra wire cap beyond the frame total).
// - bias_override >= 0 overrides the automatic delta-bpp bucket bias for streams
//   whose nominal bpp exceeds the frame minimum; pass < 0 for automatic bias.
JointRdoPlan plan_joint_rdo(const uint32_t *stream_budgets,
                            const uint32_t *stream_pixels,
                            size_t stream_count,
                            uint32_t max_access_unit_bytes = UINT32_MAX,
                            int32_t bias_override = -1);

// Exact floor((a * b) / d) for 0 <= a <= d and d > 0, matching the shader's
// 32-bit umulExtended restoring division.
uint32_t joint_rdo_mul_div_u32(uint32_t a, uint32_t b, uint32_t d);

// Solves the per-stream required word savings (req[s], written into
// buckets[s].consumed_payload before dispatching resolve_rate_control with
// target_payload_size = 0). bucket_end_savings[s][b] is
// total_savings_per_bucket[b * 16 + 15] for stream s.
std::array<uint32_t, JointRdoMaxStreams> solve_joint_rdo(
		uint32_t stream_count,
		const std::array<uint32_t, JointRdoMaxStreams> &consumed_words,
		const std::array<std::array<uint32_t, JointRdoBuckets>, JointRdoMaxStreams> &bucket_end_savings,
		uint32_t total_target_words,
		const std::array<uint32_t, JointRdoMaxStreams> &max_words,
		const std::array<int32_t, JointRdoMaxStreams> &bucket_bias);

// Maximum decomposition level skipped by compute_skip_box_8x8 (levels 0..2; coarse levels 3 and 4 / LL stay intact).
static constexpr int SkipBoxMaxLevels = 3;

struct SkipBlockBox8x8
{
	int32_t min_x = 0;
	int32_t min_y = 0;
	int32_t max_x = 0;
	int32_t max_y = 0;

	bool empty() const { return min_x >= max_x || min_y >= max_y; }
};

// Converts an occluded pixel rectangle [pixel_min_x, pixel_max_x) x [pixel_min_y, pixel_max_y) into the tightest
// 8x8 band-block skip box at `level` whose CDF 9/7 inverse-synthesis footprint stays strictly inside the rectangle.
SkipBlockBox8x8 compute_skip_box_8x8(uint32_t pixel_min_x, uint32_t pixel_min_y,
                                     uint32_t pixel_max_x, uint32_t pixel_max_y,
                                     int level);
}
