// SPDX-License-Identifier: MIT

#include "pyrowave_joint_rdo.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace
{
using namespace PyroWave;

int g_failures = 0;

void expect(bool cond, const char *msg, int line)
{
	if (!cond)
	{
		fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
		++g_failures;
	}
}

#define EXPECT(cond, msg) expect((cond), (msg), __LINE__)

std::array<uint32_t, JointRdoBuckets> make_prefix(const std::array<uint32_t, JointRdoBuckets> &per_bucket)
{
	std::array<uint32_t, JointRdoBuckets> out = {};
	uint32_t acc = 0;
	for (uint32_t i = 0; i < JointRdoBuckets; ++i)
	{
		acc += per_bucket[i];
		out[i] = acc;
	}
	return out;
}

void test_plan_defaults_and_scaling()
{
	// 20 px/deg layout: periphery 1680x1344 @ 1.0 bpp, inset 1904x1520 @ 2.25 bpp.
	const uint32_t per_px = 1680u * 1344u;
	const uint32_t in_px = 1904u * 1520u;
	const uint32_t per_bytes = uint32_t(1.0 * double(per_px) / 8.0);
	const uint32_t in_bytes = uint32_t(2.25 * double(in_px) / 8.0);
	const uint32_t budgets[4] = { per_bytes, in_bytes, per_bytes, in_bytes };
	const uint32_t pixels[4] = { per_px, in_px, per_px, in_px };

	const JointRdoPlan plan = plan_joint_rdo(budgets, pixels, 4);
	EXPECT(plan.total_bytes == 2u * per_bytes + 2u * in_bytes, "total_bytes is exact sum of stream budgets");
	EXPECT(plan.bucket_bias[0] == 0 && plan.bucket_bias[2] == 0 &&
	       plan.bucket_bias[1] == 5 && plan.bucket_bias[3] == 5,
	       "2.25 vs 1.0 bpp yields +5 bucket inset bias");
	EXPECT(plan.stream_max_bytes[0] == ((per_bytes * 2u) & ~3u) &&
	       plan.stream_max_bytes[1] == ((in_bytes * 2u) & ~3u),
	       "each stream cap allows doubling its nominal share");
	EXPECT((plan.stream_max_bytes[0] % 4u) == 0u && (plan.stream_max_bytes[1] % 4u) == 0u,
	       "per-stream caps are 4-byte aligned");

	// Equal bpp stays unbiased even when bias_override is set.
	const uint32_t equal_budgets[4] = { in_bytes, in_bytes, in_bytes, in_bytes };
	const uint32_t equal_pixels[4] = { in_px, in_px, in_px, in_px };
	const JointRdoPlan equal_plan = plan_joint_rdo(equal_budgets, equal_pixels, 4, UINT32_MAX, 6);
	EXPECT(equal_plan.bucket_bias == (std::array<int32_t, 4>{ 0, 0, 0, 0 }),
	       "equal-bpp streams stay unbiased even with bias_override");

	// Explicit override applies only to higher-bpp streams and clamps to JointRdoMaxBucketBias.
	const JointRdoPlan override_plan = plan_joint_rdo(budgets, pixels, 4, UINT32_MAX, 99);
	EXPECT(override_plan.bucket_bias == (std::array<int32_t, 4>{ 0, JointRdoMaxBucketBias, 0, JointRdoMaxBucketBias }),
	       "large bias_override clamps to JointRdoMaxBucketBias");

	// Rate-capped budgets (0.6x) narrow delta bpp from 1.25 -> 0.75 -> bias 3.
	const uint32_t scaled_budgets[4] = {
		per_bytes * 6u / 10u, in_bytes * 6u / 10u,
		per_bytes * 6u / 10u, in_bytes * 6u / 10u
	};
	const JointRdoPlan scaled_plan = plan_joint_rdo(scaled_budgets, pixels, 4);
	EXPECT(scaled_plan.bucket_bias == (std::array<int32_t, 4>{ 0, 3, 0, 3 }),
	       "rate-capped budgets narrow inset bucket bias proportionally");

	// Per-AU wire cap bounds stream_max_bytes cleanly.
	const uint32_t au_cap = 1000000u;
	const JointRdoPlan capped_plan = plan_joint_rdo(budgets, pixels, 4, au_cap);
	EXPECT(capped_plan.stream_max_bytes[1] <= au_cap, "max_access_unit_bytes caps stream_max_bytes");
}

void test_mul_div_precision()
{
	EXPECT(joint_rdo_mul_div_u32(0, 12345, 100) == 0, "zero numerator");
	EXPECT(joint_rdo_mul_div_u32(100, 12345, 100) == 12345, "a == d returns b");
	EXPECT(joint_rdo_mul_div_u32(500000u, 7000000u, 1000000u) == 3500000u,
	       "large product avoids u32 overflow");
	const uint32_t expected = uint32_t((uint64_t(0x7FFFFFFEu) * uint64_t(0x80000001u)) / uint64_t(0x7FFFFFFFu));
	EXPECT(joint_rdo_mul_div_u32(0x7FFFFFFEu, 0x80000001u, 0x7FFFFFFFu) == expected,
	       "near-u32-max exact restoring division");
}

void test_solver_lossless_and_saturated()
{
	std::array<std::array<uint32_t, JointRdoBuckets>, 4> buckets = {};
	for (uint32_t s = 0; s < 4; ++s)
	{
		std::array<uint32_t, JointRdoBuckets> per = {};
		per[10] = 1000;
		per[20] = 2000;
		buckets[s] = make_prefix(per);
	}
	const std::array<uint32_t, 4> consumed = { 4000, 4000, 4000, 4000 };
	const std::array<uint32_t, 4> caps = { 10000, 10000, 10000, 10000 };
	const std::array<int32_t, 4> bias = { 0, 5, 0, 5 };

	const auto lossless = solve_joint_rdo(4, consumed, buckets, 20000, caps, bias);
	EXPECT(lossless == (std::array<uint32_t, 4>{ 0, 0, 0, 0 }), "fitting frame requires zero savings");

	const auto floor_clamped = solve_joint_rdo(4, consumed, buckets, 2000, caps, bias);
	EXPECT(floor_clamped == (std::array<uint32_t, 4>{ 3000, 3000, 3000, 3000 }),
	       "below-LL target clamps to max_save preserving locked LL");
}

void test_solver_asymmetric_borrowing_and_bias()
{
	std::array<std::array<uint32_t, JointRdoBuckets>, 4> buckets = {};
	std::array<uint32_t, JointRdoBuckets> dark_per = {};
	dark_per[5] = 200;
	buckets[0] = make_prefix(dark_per);
	buckets[2] = make_prefix(dark_per);

	std::array<uint32_t, JointRdoBuckets> busy_in = {};
	for (uint32_t b = 10; b < 30; ++b)
		busy_in[b] = 450;
	buckets[1] = make_prefix(busy_in);
	buckets[3] = make_prefix(busy_in);

	const std::array<uint32_t, 4> consumed = { 500, 10000, 500, 10000 };
	const std::array<uint32_t, 4> caps = { 20000, 20000, 20000, 20000 };
	const std::array<int32_t, 4> bias = { 0, 5, 0, 5 };
	const auto req = solve_joint_rdo(4, consumed, buckets, 15000, caps, bias);
	const uint32_t total_req = req[0] + req[1] + req[2] + req[3];
	EXPECT(total_req == 6000, "exact total word savings match budget");
	EXPECT(req[0] == 200 && req[2] == 200 && req[1] == 2800 && req[3] == 2800,
	       "insets symmetrically borrow all unused periphery budget");

	// Uniform complexity with +5 bias protects insets by 7.5 dB.
	std::array<std::array<uint32_t, JointRdoBuckets>, 4> uniform = {};
	for (uint32_t s = 0; s < 4; ++s)
		uniform[s] = make_prefix(busy_in);
	const std::array<uint32_t, 4> u_consumed = { 10000, 10000, 10000, 10000 };
	const auto u_req = solve_joint_rdo(4, u_consumed, uniform, 35500, caps, bias);
	EXPECT(u_req == (std::array<uint32_t, 4>{ 2250, 0, 2250, 0 }),
	       "inset +5 bucket bias protects insets by 7.5 dB on uniform scenes");
}

void test_solver_per_stream_cap_water_filling()
{
	std::array<std::array<uint32_t, JointRdoBuckets>, 4> buckets = {};
	std::array<uint32_t, JointRdoBuckets> per = {};
	for (uint32_t b = 10; b < 30; ++b)
		per[b] = 500;
	for (uint32_t s = 0; s < 4; ++s)
		buckets[s] = make_prefix(per);

	const std::array<uint32_t, 4> consumed = { 2000, 12000, 2000, 4000 };
	const std::array<uint32_t, 4> caps = { 8000, 8000, 8000, 8000 };
	const std::array<int32_t, 4> bias = { 0, 0, 0, 0 };

	const auto cap_dominated = solve_joint_rdo(4, consumed, buckets, 18000, caps, bias);
	EXPECT(cap_dominated == (std::array<uint32_t, 4>{ 0, 4000, 0, 0 }),
	       "when per-stream cap forces more savings than global need, siblings stay untouched");

	const auto blended = solve_joint_rdo(4, consumed, buckets, 13000, caps, bias);
	const uint32_t total = blended[0] + blended[1] + blended[2] + blended[3];
	EXPECT(total == 7000, "blended cap + global RDO matches exact word need");
	EXPECT(blended[1] >= 4000, "capped stream always respects its max_words ceiling");
	EXPECT(blended[0] == 1000 && blended[2] == 1000 && blended[3] == 1000 && blended[1] == 4000,
	       "siblings take remaining 3000 savings symmetrically while stream 1 holds at cap");
}

void test_solver_stream_counts_and_bias_clamp()
{
	std::array<std::array<uint32_t, JointRdoBuckets>, 4> buckets = {};
	std::array<uint32_t, JointRdoBuckets> per = {};
	for (uint32_t b = 8; b < 40; ++b)
		per[b] = 300;
	for (uint32_t s = 0; s < 4; ++s)
		buckets[s] = make_prefix(per);

	const std::array<uint32_t, 4> consumed = { 10000, 10000, 10000, 10000 };
	const std::array<uint32_t, 4> caps = { 10000, 10000, 10000, 10000 };

	const auto zero_streams = solve_joint_rdo(0, consumed, buckets, 5000, caps, { 0, 0, 0, 0 });
	EXPECT(zero_streams == (std::array<uint32_t, 4>{ 0, 0, 0, 0 }), "zero streams returns zero savings");

	const auto one_stream = solve_joint_rdo(1, consumed, buckets, 7250, caps, { 5, 0, 0, 0 });
	EXPECT(one_stream == (std::array<uint32_t, 4>{ 2750, 0, 0, 0 }), "single stream solves exact savings");

	const auto two_streams = solve_joint_rdo(2, consumed, buckets, 16900, caps, { 0, 2, 0, 0 });
	EXPECT(two_streams[0] + two_streams[1] == 3100 && two_streams[2] == 0 && two_streams[3] == 0,
	       "two-stream solve hits exact word need and leaves lanes 2..3 zero");
	EXPECT(two_streams[0] > two_streams[1], "higher bias protects stream 1 in two-stream solve");

	const std::array<uint32_t, 4> caps3 = { 10000, 7000, 10000, 10000 };
	const auto three_streams = solve_joint_rdo(3, consumed, buckets, 25000, caps3, { 0, 4, 0, 0 });
	EXPECT(three_streams[0] + three_streams[1] + three_streams[2] == 5000 && three_streams[3] == 0,
	       "three-stream solve hits exact word need and leaves lane 3 zero");
	EXPECT(three_streams[1] >= 3000, "three-stream solve respects stream 1 cap");

	const std::array<int32_t, 4> extreme_bias = { -1000, std::numeric_limits<int32_t>::max(), -5, 999999 };
	const std::array<int32_t, 4> clamped_bias = { 0, JointRdoMaxBucketBias, 0, JointRdoMaxBucketBias };
	const auto extreme_result = solve_joint_rdo(4, consumed, buckets, 25000, caps, extreme_bias);
	const auto clamped_result = solve_joint_rdo(4, consumed, buckets, 25000, caps, clamped_bias);
	EXPECT(extreme_result == clamped_result &&
	       extreme_result[0] + extreme_result[1] + extreme_result[2] + extreme_result[3] == 15000,
	       "out-of-range biases clamp to [0, JointRdoMaxBucketBias] without signed overflow");
}

void test_skip_box_cdf97_apron()
{
	// Typical 30 px/deg periphery occluded interior box [224, 724) x [302, 580).
	const uint32_t px_min_x = 224, px_min_y = 302, px_max_x = 724, px_max_y = 580;
	for (int level = -1; level < 5; ++level)
	{
		const SkipBlockBox8x8 box = compute_skip_box_8x8(px_min_x, px_min_y, px_max_x, px_max_y, level);
		if (level < 0 || level >= SkipBoxMaxLevels)
		{
			EXPECT(box.empty(), "levels outside 0..<SkipBoxMaxLevels (including level 3 and LL) are never skipped");
			continue;
		}
		EXPECT(!box.empty(), "30 px/deg occluded interior box yields non-empty skip blocks on levels 0..2");
		const int64_t span = int64_t(16) << level;
		const int64_t apron_lo = (int64_t(3) << (level + 1)) - 3;
		const int64_t apron_hi = (int64_t(3) << (level + 1)) - 2;

		// Every skipped 8x8 block's full CDF 9/7 inverse-synthesis footprint stays strictly inside [min, max - 1].
		EXPECT(box.min_x * span - apron_lo >= int64_t(px_min_x) &&
		       box.max_x * span - 1 + apron_hi <= int64_t(px_max_x) - 1 &&
		       box.min_y * span - apron_lo >= int64_t(px_min_y) &&
		       box.max_y * span - 1 + apron_hi <= int64_t(px_max_y) - 1,
		       "skipped 8x8 block CDF 9/7 synthesis footprint stays strictly inside occluded pixel rect");

		// Neighboring non-skipped blocks just outside the range reach outside [min, max - 1].
		EXPECT((box.min_x - 1) * span - apron_lo < int64_t(px_min_x) &&
		       (box.max_x + 1) * span - 1 + apron_hi > int64_t(px_max_x) - 1 &&
		       (box.min_y - 1) * span - apron_lo < int64_t(px_min_y) &&
		       (box.max_y + 1) * span - 1 + apron_hi > int64_t(px_max_y) - 1,
		       "skip-box block bounds are tight around the CDF 9/7 apron");
	}

	EXPECT(compute_skip_box_8x8(100, 100, 100, 200, 0).empty(), "empty pixel rect yields empty skip box");
	EXPECT(compute_skip_box_8x8(10, 10, 20, 20, 0).empty(), "sub-block pixel rect yields empty skip box");
	EXPECT(compute_skip_box_8x8(0, 0, 2, 2, 0).empty(), "apron-larger-than-rect yields empty skip box");
}
}

int main()
{
	test_plan_defaults_and_scaling();
	test_mul_div_precision();
	test_solver_lossless_and_saturated();
	test_solver_asymmetric_borrowing_and_bias();
	test_solver_per_stream_cap_water_filling();
	test_solver_stream_counts_and_bias_clamp();
	test_skip_box_cdf97_apron();

	if (g_failures != 0)
	{
		fprintf(stderr, "joint_rdo_test: %d failure(s)\n", g_failures);
		return 1;
	}
	printf("joint_rdo_test: PASS\n");
	return 0;
}
