// SPDX-License-Identifier: MIT
#include "pyrowave_joint_rdo.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace PyroWave
{
namespace
{
int32_t clamp_i32(int32_t value, int32_t lo, int32_t hi)
{
	return std::max<int32_t>(lo, std::min<int32_t>(hi, value));
}
}

JointRdoPlan plan_joint_rdo(const uint32_t *stream_budgets,
                            const uint32_t *stream_pixels,
                            size_t stream_count,
                            uint32_t max_access_unit_bytes,
                            int32_t bias_override)
{
	JointRdoPlan plan;
	if (!stream_budgets || !stream_pixels || stream_count == 0)
		return plan;

	const size_t count = std::min<size_t>(stream_count, JointRdoMaxStreams);
	const uint64_t au_cap = max_access_unit_bytes == 0 ? uint64_t(UINT32_MAX) : uint64_t(max_access_unit_bytes);

	uint64_t total = 0;
	std::array<double, JointRdoMaxStreams> bpp = {};
	double min_bpp = std::numeric_limits<double>::infinity();
	for (size_t i = 0; i < count; ++i)
	{
		total += stream_budgets[i];
		bpp[i] = stream_pixels[i] > 0
			? (double(stream_budgets[i]) * 8.0 / double(stream_pixels[i]))
			: 0.0;
		min_bpp = std::min(min_bpp, bpp[i]);
	}
	if (!std::isfinite(min_bpp))
		min_bpp = 0.0;
	plan.total_bytes = uint32_t(std::min<uint64_t>(total, uint64_t(UINT32_MAX)));

	const uint64_t even_share = total / count;
	for (size_t i = 0; i < count; ++i)
	{
		// Allow each stream to grow up to 2x its nominal budget (and at least an even
		// share of the frame), bounded by both the frame total and any per-AU wire cap.
		// This lets a detailed inset absorb unused periphery bytes without quadrupling
		// GPU->host staging transfers.
		const uint64_t cap = std::min<uint64_t>(
			au_cap,
			std::min<uint64_t>(total, std::max<uint64_t>(uint64_t(stream_budgets[i]) * 2u, even_share)));
		plan.stream_max_bytes[i] = uint32_t(cap & ~uint64_t(3u));
		if (plan.stream_max_bytes[i] < stream_budgets[i])
			plan.stream_max_bytes[i] = uint32_t(std::min<uint64_t>(stream_budgets[i], au_cap));

		const double delta_bpp = bpp[i] - min_bpp;
		if (bias_override >= 0)
		{
			plan.bucket_bias[i] = delta_bpp > 1e-6 ? clamp_i32(bias_override, 0, JointRdoMaxBucketBias) : 0;
		}
		else
		{
			const int32_t raw_bias = int32_t(std::lround(JointRdoBucketsPerBpp * delta_bpp));
			plan.bucket_bias[i] = clamp_i32(raw_bias, 0, JointRdoMaxBucketBias);
		}
	}

	return plan;
}

uint32_t joint_rdo_mul_div_u32(uint32_t a, uint32_t b, uint32_t d)
{
	if (d == 0 || a == 0 || b == 0)
		return 0;
	if (a >= d)
		return b;

	const uint64_t product = uint64_t(a) * uint64_t(b);
	uint32_t r = uint32_t(product >> 32);
	const uint32_t lo = uint32_t(product & 0xFFFFFFFFu);
	uint32_t q = 0;
	for (int i = 31; i >= 0; --i)
	{
		const uint32_t carry = r >> 31u;
		r = (r << 1u) | ((lo >> uint32_t(i)) & 1u);
		if (carry != 0u || r >= d)
		{
			r -= d;
			q |= (1u << uint32_t(i));
		}
	}
	return q;
}

std::array<uint32_t, JointRdoMaxStreams> solve_joint_rdo(
		uint32_t stream_count,
		const std::array<uint32_t, JointRdoMaxStreams> &consumed_words,
		const std::array<std::array<uint32_t, JointRdoBuckets>, JointRdoMaxStreams> &bucket_end_savings,
		uint32_t total_target_words,
		const std::array<uint32_t, JointRdoMaxStreams> &max_words,
		const std::array<int32_t, JointRdoMaxStreams> &bucket_bias)
{
	std::array<uint32_t, JointRdoMaxStreams> required = {};
	const uint32_t count = std::min<uint32_t>(stream_count, JointRdoMaxStreams);
	if (count == 0)
		return required;

	std::array<uint32_t, JointRdoMaxStreams> max_save = {};
	std::array<uint32_t, JointRdoMaxStreams> min_save = {};
	std::array<int32_t, JointRdoMaxStreams> bias = {};
	uint32_t total_consumed = 0;
	uint32_t total_min_save = 0;
	uint32_t total_max_save = 0;
	int32_t max_bias = 0;

	for (uint32_t i = 0; i < count; ++i)
	{
		max_save[i] = std::min(bucket_end_savings[i][JointRdoBuckets - 1], consumed_words[i]);
		min_save[i] = consumed_words[i] > max_words[i]
			? std::min(consumed_words[i] - max_words[i], max_save[i])
			: 0u;
		bias[i] = clamp_i32(bucket_bias[i], 0, JointRdoMaxBucketBias);
		max_bias = std::max(max_bias, bias[i]);
		total_consumed += consumed_words[i];
		total_min_save += min_save[i];
		total_max_save += max_save[i];
	}

	if (total_consumed <= total_target_words)
		return min_save;

	const uint32_t need = total_consumed - total_target_words;
	if (need <= total_min_save)
		return min_save;
	if (total_max_save <= need)
		return max_save;

	auto eff_save = [&](uint32_t s, int32_t global_bucket) -> uint32_t {
		const int32_t idx = global_bucket - bias[s];
		uint32_t cum = 0;
		if (idx >= int32_t(JointRdoBuckets))
			cum = max_save[s];
		else if (idx >= 0)
			cum = std::min(bucket_end_savings[s][size_t(idx)], max_save[s]);
		return std::max(cum, min_save[s]);
	};

	int32_t lo = 0;
	int32_t hi = int32_t(JointRdoBuckets - 1) + max_bias;
	while (lo < hi)
	{
		const int32_t mid = lo + (hi - lo) / 2;
		uint32_t sum = 0;
		for (uint32_t i = 0; i < count; ++i)
			sum += eff_save(i, mid);
		if (sum >= need)
			hi = mid;
		else
			lo = mid + 1;
	}

	const int32_t b_star = lo;
	std::array<uint32_t, JointRdoMaxStreams> base = {};
	std::array<uint32_t, JointRdoMaxStreams> delta = {};
	uint32_t sum_base = 0;
	uint32_t sum_delta = 0;
	for (uint32_t i = 0; i < count; ++i)
	{
		base[i] = eff_save(i, b_star - 1);
		const uint32_t high = eff_save(i, b_star);
		delta[i] = high > base[i] ? (high - base[i]) : 0u;
		sum_base += base[i];
		sum_delta += delta[i];
	}

	const uint32_t rem = need > sum_base ? (need - sum_base) : 0u;
	std::array<uint32_t, JointRdoMaxStreams> extra = {};
	uint32_t used = 0;
	if (rem > 0 && sum_delta > 0)
	{
		for (uint32_t i = 0; i < count; ++i)
		{
			extra[i] = delta[i] > 0 ? joint_rdo_mul_div_u32(rem, delta[i], sum_delta) : 0u;
			used += extra[i];
		}
		uint32_t leftover = rem > used ? (rem - used) : 0u;
		for (uint32_t i = 0; i < count && leftover > 0; ++i)
		{
			if (extra[i] < delta[i])
			{
				++extra[i];
				--leftover;
			}
		}
	}

	for (uint32_t i = 0; i < count; ++i)
		required[i] = std::min(base[i] + extra[i], max_save[i]);

	return required;
}

SkipBlockBox8x8 compute_skip_box_8x8(uint32_t pixel_min_x, uint32_t pixel_min_y,
                                     uint32_t pixel_max_x, uint32_t pixel_max_y,
                                     int level)
{
	if (level < 0 || level >= SkipBoxMaxLevels || pixel_min_x >= pixel_max_x || pixel_min_y >= pixel_max_y)
		return {};

	// One 8x8 band block at decomposition `level` spans (16 << level) output pixels per axis.
	// CDF 9/7 inverse synthesis adds a support apron of apron_lo on the low edge and apron_hi on the high edge
	// when propagating from `level` back to level 0 (conservative for both 4:4:4 and 4:2:0 chroma).
	const int64_t span = int64_t(16) << level;
	const int64_t apron_lo = (int64_t(3) << (level + 1)) - 3;
	const int64_t apron_hi = (int64_t(3) << (level + 1)) - 2;

	const int64_t hi_x = int64_t(pixel_max_x) - apron_hi;
	const int64_t hi_y = int64_t(pixel_max_y) - apron_hi;
	if (hi_x <= 0 || hi_y <= 0)
		return {};

	const int64_t min_bx = (int64_t(pixel_min_x) + apron_lo + span - 1) / span;
	const int64_t max_bx = hi_x / span;
	const int64_t min_by = (int64_t(pixel_min_y) + apron_lo + span - 1) / span;
	const int64_t max_by = hi_y / span;
	if (min_bx >= max_bx || min_by >= max_by)
		return {};

	return { int32_t(min_bx), int32_t(min_by), int32_t(max_bx), int32_t(max_by) };
}
}
