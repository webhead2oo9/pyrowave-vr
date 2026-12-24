// SPDX-License-Identifier: MIT

// Standalone tests for the Metal bitstream validator, zero-copy frame parser,
// and batched multi-stream Metal GPU decode.

#import <Metal/Metal.h>

#include "pyrowave_metal.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

namespace
{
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

struct LogCapture
{
	std::string latest;
};

void capture_log(void *userdata, const char *msg)
{
	if (userdata && msg)
		static_cast<LogCapture *>(userdata)->latest = msg;
}

std::vector<uint8_t> concat(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b)
{
	std::vector<uint8_t> out;
	out.reserve(a.size() + b.size());
	out.insert(out.end(), a.begin(), a.end());
	out.insert(out.end(), b.begin(), b.end());
	return out;
}

struct ParseOutcome
{
	pyrowave_result result = PYROWAVE_ERROR_GENERIC;
	std::vector<uint32_t> offsets;
	std::string error;
};

ParseOutcome parse_standalone(const std::vector<uint8_t> &bytes,
                              int width, int height,
                              pyrowave_chroma_subsampling chroma,
                              size_t misalign = 0)
{
	ParseOutcome out;
	LogCapture log;
	pyrowave_frame_parser_create_info info = {};
	info.width = width;
	info.height = height;
	info.chroma = chroma;
	info.message_callback = capture_log;
	info.message_userdata = &log;

	pyrowave_frame_parser parser = nullptr;
	out.result = pyrowave_frame_parser_create(&info, &parser);
	if (out.result != PYROWAVE_SUCCESS)
	{
		out.error = log.latest;
		return out;
	}

	const size_t block_count = pyrowave_frame_parser_block_count(parser);
	out.offsets.assign(block_count, 0);
	std::vector<uint8_t> padded(misalign, 0xAA);
	padded.insert(padded.end(), bytes.begin(), bytes.end());
	out.result = pyrowave_frame_parser_parse(
			parser, padded.data() + misalign, bytes.size(),
			out.offsets.data(), out.offsets.size());
	out.error = log.latest;
	pyrowave_frame_parser_destroy(parser);
	return out;
}

bool reference_validate_block(uint16_t ballot,
                              const std::vector<uint16_t> &codes,
                              const std::vector<uint8_t> &qs,
                              const std::vector<uint8_t> &pkt,
                              size_t total_bytes)
{
	const unsigned int count = unsigned(__builtin_popcount(ballot));
	size_t offset = 8 + 3 * count;
	if (offset > total_bytes)
		return false;

	unsigned int sign_bits = 0;
	for (unsigned int b = 0; b < count; b++)
	{
		const uint16_t code = codes[b];
		const unsigned int q = qs[b] & 15u;
		for (unsigned int sb = 0; sb < 8; sb++)
		{
			const unsigned int planes = q + ((code >> (2u * sb)) & 3u);
			if (planes > total_bytes - offset)
				return false;
			uint8_t nz = 0;
			for (unsigned int p = 0; p < planes; p++)
				nz |= pkt[offset++];
			if (code != 0)
				sign_bits += unsigned(__builtin_popcount(nz));
		}
	}
	return (sign_bits + 7u) / 8u <= total_bytes - offset;
}

// Encodes a synthetic YUV frame with Metal's PyroWave encoder to obtain a real
// bitstream access unit (complete SOF header + coded 32x32 blocks).
std::vector<uint8_t> encode_synthetic_frame(pyrowave_device device,
                                            int width, int height,
                                            pyrowave_chroma_subsampling chroma,
                                            size_t max_bytes,
                                            uint32_t seed)
{
	pyrowave_encoder_create_info enc_info = {};
	enc_info.device = device;
	enc_info.width = width;
	enc_info.height = height;
	enc_info.chroma = chroma;

	pyrowave_encoder encoder = nullptr;
	EXPECT(pyrowave_encoder_create(&enc_info, &encoder) == PYROWAVE_SUCCESS, "create Metal encoder");
	if (!encoder)
		return {};

	const bool c420 = chroma == PYROWAVE_CHROMA_SUBSAMPLING_420;
	const int cw = c420 ? width / 2 : width;
	const int ch = c420 ? height / 2 : height;

	std::vector<uint8_t> y_plane(size_t(width) * size_t(height));
	std::vector<uint8_t> cb_plane(size_t(cw) * size_t(ch));
	std::vector<uint8_t> cr_plane(size_t(cw) * size_t(ch));

	for (int y = 0; y < height; y++)
	{
		for (int x = 0; x < width; x++)
		{
			// Mix smooth gradients, sharp 2px bars, and dark floor regions.
			uint32_t v = (y < height / 4)
				? 8u
				: uint32_t((x * 3 + y * 5 + int(seed * 17)) & 0xFF);
			if (((x / 2) ^ (y / 2)) & 1)
				v = (v + 64u) & 0xFFu;
			y_plane[size_t(y) * size_t(width) + size_t(x)] = uint8_t(v);
		}
	}
	for (int y = 0; y < ch; y++)
	{
		for (int x = 0; x < cw; x++)
		{
			cb_plane[size_t(y) * size_t(cw) + size_t(x)] = uint8_t((128 + ((x * 7 + int(seed * 13)) % 96) - 48) & 0xFF);
			cr_plane[size_t(y) * size_t(cw) + size_t(x)] = uint8_t((128 + ((y * 11 + int(seed * 29)) % 96) - 48) & 0xFF);
		}
	}

	pyrowave_cpu_buffer cpu_buf = {};
	cpu_buf.data[0] = y_plane.data();
	cpu_buf.data[1] = cb_plane.data();
	cpu_buf.data[2] = cr_plane.data();
	cpu_buf.row_stride_in_bytes[0] = size_t(width);
	cpu_buf.row_stride_in_bytes[1] = size_t(cw);
	cpu_buf.row_stride_in_bytes[2] = size_t(cw);
	cpu_buf.plane_size_in_bytes[0] = y_plane.size();
	cpu_buf.plane_size_in_bytes[1] = cb_plane.size();
	cpu_buf.plane_size_in_bytes[2] = cr_plane.size();
	cpu_buf.width = width;
	cpu_buf.height = height;
	cpu_buf.format = c420 ? PYROWAVE_CPU_BUFFER_FORMAT_YUV420P : PYROWAVE_CPU_BUFFER_FORMAT_YUV444P;

	pyrowave_rate_control rc = {};
	rc.maximum_bitstream_size = max_bytes;
	EXPECT(pyrowave_encoder_encode_cpu(encoder, &cpu_buf, &rc) == PYROWAVE_SUCCESS, "Metal encode_cpu");

	size_t num_packets = 0;
	EXPECT(pyrowave_encoder_compute_num_packets(encoder, max_bytes + 65536, &num_packets) == PYROWAVE_SUCCESS,
	       "Metal compute_num_packets");

	std::vector<pyrowave_packet> packets(num_packets ? num_packets : 1);
	std::vector<uint8_t> bitstream(max_bytes + 65536);
	size_t out_packets = 0;
	EXPECT(pyrowave_encoder_packetize(encoder, packets.data(), max_bytes + 65536, &out_packets,
	                                  bitstream.data(), bitstream.size()) == PYROWAVE_SUCCESS,
	       "Metal packetize");

	size_t total_size = 0;
	for (size_t i = 0; i < out_packets; i++)
		total_size = std::max(total_size, packets[i].offset + packets[i].size);
	bitstream.resize(total_size);

	pyrowave_encoder_destroy(encoder);
	return bitstream;
}

id<MTLTexture> make_r16_plane(id<MTLDevice> mtl, int width, int height)
{
	MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Unorm
	                                                                                width:NSUInteger(width)
	                                                                               height:NSUInteger(height)
	                                                                            mipmapped:NO];
	desc.storageMode = MTLStorageModeShared;
	desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
	return [mtl newTextureWithDescriptor:desc];
}

std::vector<uint16_t> read_r16_plane(id<MTLTexture> tex)
{
	std::vector<uint16_t> out(tex.width * tex.height);
	[tex getBytes:out.data()
	  bytesPerRow:tex.width * sizeof(uint16_t)
	   fromRegion:MTLRegionMake2D(0, 0, tex.width, tex.height)
	  mipmapLevel:0];
	return out;
}

void test_parser_and_validator(pyrowave_device device)
{
	const std::vector<uint8_t> start = { 0x7f, 0xc0, 0x1f, 0x80, 1, 0, 0, 0 };
	const std::vector<uint8_t> empty = { 0, 0, 2, 0, 0, 0, 0, 0 };

	// Empty block & duplicate remain valid; zero/1-word duplicates rejected without looping.
	EXPECT(parse_standalone(concat(start, empty), 128, 128, PYROWAVE_CHROMA_SUBSAMPLING_420).result == PYROWAVE_SUCCESS,
	       "valid empty block accepted");
	EXPECT(parse_standalone(concat(start, concat(empty, empty)), 128, 128, PYROWAVE_CHROMA_SUBSAMPLING_420).result ==
	       PYROWAVE_SUCCESS, "duplicate empty block accepted");

	auto zero_dup = parse_standalone(concat(start, concat(empty, { 0, 0, 0, 0, 0, 0, 0, 0 })),
	                                 128, 128, PYROWAVE_CHROMA_SUBSAMPLING_420);
	EXPECT(zero_dup.result == PYROWAVE_ERROR_CORRUPT_BITSTREAM && !zero_dup.error.empty(),
	       "zero-length duplicate rejected with diagnostic");

	auto one_word_dup = parse_standalone(concat(start, concat(empty, { 0, 0, 1, 0, 0, 0, 0, 0 })),
	                                     128, 128, PYROWAVE_CHROMA_SUBSAMPLING_420);
	EXPECT(one_word_dup.result == PYROWAVE_ERROR_CORRUPT_BITSTREAM, "1-word duplicate rejected");

	auto missing_ballot = parse_standalone(concat(start, { 0xff, 0xff, 2, 0, 0, 0, 0, 0 }),
	                                       128, 128, PYROWAVE_CHROMA_SUBSAMPLING_420);
	EXPECT(missing_ballot.result == PYROWAVE_ERROR_CORRUPT_BITSTREAM && !missing_ballot.error.empty(),
	       "missing ballot metadata rejected with diagnostic");

	auto missing_planes = parse_standalone(concat(start, { 1, 0, 3, 0, 0, 0, 0, 0, 3, 0, 15, 0 }),
	                                       128, 128, PYROWAVE_CHROMA_SUBSAMPLING_420);
	EXPECT(missing_planes.result == PYROWAVE_ERROR_CORRUPT_BITSTREAM, "missing magnitude bitplanes rejected");

	// Exact sign boundary: 9 magnitude bytes (all 0xFF) -> 64 signs -> 8 sign bytes required.
	std::vector<uint8_t> short_signs = { 1, 0, 5, 0, 0, 0, 0, 0, 1, 0, 1 };
	short_signs.insert(short_signs.end(), 9, 0xFF);
	EXPECT(parse_standalone(concat(start, short_signs), 128, 128, PYROWAVE_CHROMA_SUBSAMPLING_420).result ==
	       PYROWAVE_ERROR_CORRUPT_BITSTREAM, "missing signs rejected");
	std::vector<uint8_t> exact_signs = short_signs;
	exact_signs.insert(exact_signs.end(), 8, 0);
	exact_signs[2] = 7;
	EXPECT(parse_standalone(concat(start, exact_signs), 128, 128, PYROWAVE_CHROMA_SUBSAMPLING_420).result ==
	       PYROWAVE_SUCCESS, "exact signs accepted");

	// Incomplete frame & stale sequence handling.
	auto incomplete = parse_standalone(start, 128, 128, PYROWAVE_CHROMA_SUBSAMPLING_420);
	EXPECT(incomplete.result == PYROWAVE_ERROR_CORRUPT_BITSTREAM &&
	       incomplete.error.find("Incomplete") != std::string::npos, "incomplete frame rejected");

	const std::vector<uint8_t> stale_seq = { 0x7f, 0xc0, 0x1f, 0xF0, 1, 0, 0, 0 }; // sequence 7 < 0 (mod 8)
	const std::vector<uint8_t> aligned_junk(8, 0xFF);
	EXPECT(parse_standalone(concat(concat(start, empty), concat(stale_seq, { 1, 2 })),
	                        128, 128, PYROWAVE_CHROMA_SUBSAMPLING_420).result == PYROWAVE_ERROR_CORRUPT_BITSTREAM,
	       "non-4-byte-aligned trailing bytes rejected");
	EXPECT(parse_standalone(concat(concat(start, empty), concat(stale_seq, aligned_junk)),
	                        128, 128, PYROWAVE_CHROMA_SUBSAMPLING_420).result == PYROWAVE_SUCCESS,
	       "aligned stale sequence after complete frame accepted");
	EXPECT(parse_standalone(concat(start, concat(stale_seq, aligned_junk)),
	                        128, 128, PYROWAVE_CHROMA_SUBSAMPLING_420).result == PYROWAVE_ERROR_CORRUPT_BITSTREAM,
	       "stale sequence after incomplete frame rejected");

	// Mid-access-unit sequence restart clears prior blocks and indexes the new sequence's blocks.
	const std::vector<uint8_t> seq1_start = { 0x7f, 0xc0, 0x1f, 0x90, 1, 0, 0, 0 };
	const std::vector<uint8_t> seq1_block1 = { 0, 0, 2, 0x10, 0, 1, 0, 0 };
	auto restarted = parse_standalone(concat(concat(start, empty), concat(seq1_start, seq1_block1)),
	                                  128, 128, PYROWAVE_CHROMA_SUBSAMPLING_420);
	EXPECT(restarted.result == PYROWAVE_SUCCESS && restarted.offsets[0] == UINT32_MAX && restarted.offsets[1] == 6,
	       "mid-AU sequence restart resets offsets and indexes new block");

	// 500-case randomized edge-boundary check: SWAR validator vs reference on both push_packet and parse_frame.
	pyrowave_decoder_create_info dec_info = {};
	dec_info.device = device;
	dec_info.width = 128;
	dec_info.height = 128;
	dec_info.chroma = PYROWAVE_CHROMA_SUBSAMPLING_420;
	pyrowave_decoder dec = nullptr;
	EXPECT(pyrowave_decoder_create(&dec_info, &dec) == PYROWAVE_SUCCESS, "create validator test decoder");
	if (!dec)
		return;

	uint64_t rng = 0x9E3779B97F4A7C15ULL;
	auto next = [&]() {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		return rng;
	};

	for (int i = 0; i < 500; i++)
	{
		const uint16_t ballot = uint16_t(((next() >> 48) & 0x000Fu) | 1u);
		const unsigned int count = unsigned(__builtin_popcount(ballot));
		std::vector<uint16_t> codes(count);
		std::vector<uint8_t> qs(count);
		size_t mag_len = 0;
		for (unsigned int b = 0; b < count; b++)
		{
			switch (i % 5)
			{
			case 0:
				codes[b] = 0;
				qs[b] = uint8_t(next() % 10);
				break;
			case 1:
				codes[b] = uint16_t((next() >> 32) & 0x5555u);
				qs[b] = 0;
				break;
			case 2:
				codes[b] = uint16_t(next() >> 48);
				qs[b] = uint8_t(next() % 6);
				break;
			case 3:
				codes[b] = uint16_t(next() >> 48);
				qs[b] = uint8_t(6 + (next() % 10));
				break;
			default:
				codes[b] = uint16_t(next() >> 48);
				qs[b] = uint8_t(next() % 16);
				break;
			}
			for (unsigned int sb = 0; sb < 8; sb++)
				mag_len += (qs[b] & 15u) + ((codes[b] >> (2u * sb)) & 3u);
		}

		const size_t exact_sign_cap = size_t(count) * 8u;
		const size_t pad_variant = size_t(next() % 16);
		const size_t raw_bytes = 8 + 3 * count + mag_len + std::min(exact_sign_cap, pad_variant);
		const size_t words = std::max<size_t>(2, (raw_bytes + 3) / 4);
		const size_t total_bytes = words * 4;
		std::vector<uint8_t> pkt(total_bytes, 0);
		pkt[0] = uint8_t(ballot & 0xFFu);
		pkt[1] = uint8_t(ballot >> 8);
		pkt[2] = uint8_t(words & 0xFFu);
		pkt[3] = uint8_t((words >> 8) & 0x0Fu);
		size_t off = 8;
		for (uint16_t c : codes)
		{
			pkt[off++] = uint8_t(c & 0xFFu);
			pkt[off++] = uint8_t(c >> 8);
		}
		for (uint8_t q : qs)
			pkt[off++] = q;
		while (off < total_bytes)
			pkt[off++] = uint8_t(next() >> 56);

		const bool expected = reference_validate_block(ballot, codes, qs, pkt, total_bytes);
		const auto au = concat(start, pkt);

		pyrowave_decoder_clear(dec);
		const bool push_ok =
				pyrowave_decoder_push_packet(dec, au.data(), au.size()) == PYROWAVE_SUCCESS &&
				pyrowave_decoder_decode_is_ready(dec, false);
		const bool standalone_ok =
				parse_standalone(au, 128, 128, PYROWAVE_CHROMA_SUBSAMPLING_420, size_t(i & 3)).result == PYROWAVE_SUCCESS;
		EXPECT(push_ok == expected, "push_packet matches reference validator");
		EXPECT(standalone_ok == expected, "parse_frame matches reference validator");
	}

	pyrowave_decoder_destroy(dec);
}

void test_batched_gpu_decode(id<MTLDevice> mtl, pyrowave_device device)
{
	id<MTLCommandQueue> queue = [mtl newCommandQueue];
	EXPECT(queue != nil, "create Metal command queue");
	if (!queue)
		return;

	struct StreamCase
	{
		int width;
		int height;
		pyrowave_chroma_subsampling chroma;
		size_t budget;
		uint32_t seed;
	};
	const StreamCase cases[3] = {
		{ 128, 128, PYROWAVE_CHROMA_SUBSAMPLING_420, 4096, 1 },
		{ 129, 127, PYROWAVE_CHROMA_SUBSAMPLING_444, 8192, 2 },
		{ 192, 160, PYROWAVE_CHROMA_SUBSAMPLING_444, 12288, 3 },
	};

	std::vector<uint8_t> bitstreams[3];
	std::vector<uint32_t> parsed_offsets[3];
	pyrowave_decoder decoders[3] = {};
	id<MTLTexture> ref_planes[3][3] = {};
	id<MTLTexture> batch_planes[3][3] = {};

	for (int i = 0; i < 3; i++)
	{
		bitstreams[i] = encode_synthetic_frame(device, cases[i].width, cases[i].height,
		                                       cases[i].chroma, cases[i].budget, cases[i].seed);
		EXPECT(!bitstreams[i].empty(), "synthetic frame encoded non-empty bitstream");

		// Verify unaligned pre-parsing at all byte alignments 0..3.
		for (size_t misalign = 0; misalign < 4; misalign++)
		{
			auto parsed = parse_standalone(bitstreams[i], cases[i].width, cases[i].height,
			                               cases[i].chroma, misalign);
			EXPECT(parsed.result == PYROWAVE_SUCCESS && parsed.error.empty(),
			       "pre-parse real encoded frame across alignments");
			if (misalign == 0)
				parsed_offsets[i] = std::move(parsed.offsets);
		}

		pyrowave_decoder_create_info dec_info = {};
		dec_info.device = device;
		dec_info.width = cases[i].width;
		dec_info.height = cases[i].height;
		dec_info.chroma = cases[i].chroma;
		EXPECT(pyrowave_decoder_create(&dec_info, &decoders[i]) == PYROWAVE_SUCCESS, "create stream decoder");

		const bool c420 = cases[i].chroma == PYROWAVE_CHROMA_SUBSAMPLING_420;
		const int cw = c420 ? cases[i].width / 2 : cases[i].width;
		const int ch = c420 ? cases[i].height / 2 : cases[i].height;
		for (int p = 0; p < 3; p++)
		{
			const int pw = p == 0 ? cases[i].width : cw;
			const int ph = p == 0 ? cases[i].height : ch;
			ref_planes[i][p] = make_r16_plane(mtl, pw, ph);
			batch_planes[i][p] = make_r16_plane(mtl, pw, ph);
		}
	}

	// 1. Reference decode: legacy push_packet + per-stream decode_gpu_buffer.
	id<MTLCommandBuffer> ref_cmd = [queue commandBuffer];
	for (int i = 0; i < 3; i++)
	{
		pyrowave_decoder_clear(decoders[i]);
		EXPECT(pyrowave_decoder_push_packet(decoders[i], bitstreams[i].data(), bitstreams[i].size()) == PYROWAVE_SUCCESS,
		       "legacy push_packet");
		EXPECT(pyrowave_decoder_decode_is_ready(decoders[i], false), "legacy decode_is_ready");
		pyrowave_gpu_buffers bufs = {};
		for (int p = 0; p < 3; p++)
			bufs.planes[p] = (__bridge void *)ref_planes[i][p];
		EXPECT(pyrowave_decoder_decode_gpu_buffer(decoders[i], (__bridge void *)ref_cmd, &bufs) == PYROWAVE_SUCCESS,
		       "legacy decode_gpu_buffer");
	}
	[ref_cmd commit];
	[ref_cmd waitUntilCompleted];
	EXPECT(ref_cmd.status == MTLCommandBufferStatusCompleted, "reference command buffer completed");

	// 2. Batched pre-parsed decode sharing one concurrent compute encoder across all 3 streams.
	id<MTLCommandBuffer> batch_cmd = [queue commandBuffer];
	pyrowave_decode_batch_item items[3] = {};
	for (int i = 0; i < 3; i++)
	{
		items[i].decoder = decoders[i];
		for (int p = 0; p < 3; p++)
			items[i].buffers.planes[p] = (__bridge void *)batch_planes[i][p];
		items[i].offsets = parsed_offsets[i].data();
		items[i].offset_count = parsed_offsets[i].size();
		items[i].payload = bitstreams[i].data();
		items[i].payload_bytes = bitstreams[i].size();
	}
	EXPECT(pyrowave_decoder_decode_gpu_batch((__bridge void *)batch_cmd, items, 3) == PYROWAVE_SUCCESS,
	       "batched decode_gpu_batch");
	[batch_cmd commit];
	[batch_cmd waitUntilCompleted];
	EXPECT(batch_cmd.status == MTLCommandBufferStatusCompleted, "batched command buffer completed");

	// Bit-exact comparison across every texel of every plane of every stream.
	for (int i = 0; i < 3; i++)
	{
		for (int p = 0; p < 3; p++)
		{
			const auto ref_px = read_r16_plane(ref_planes[i][p]);
			const auto batch_px = read_r16_plane(batch_planes[i][p]);
			EXPECT(ref_px == batch_px, "batched decode matches single-stream decode bit-for-bit");
		}
	}

	// 3. Batch argument validation.
	id<MTLCommandBuffer> err_cmd = [queue commandBuffer];
	pyrowave_decode_batch_item dup[2] = { items[0], items[0] };
	EXPECT(pyrowave_decoder_decode_gpu_batch((__bridge void *)err_cmd, dup, 2) == PYROWAVE_ERROR_INVALID_ARGUMENT,
	       "duplicate decoder handle rejected");
	EXPECT(pyrowave_decoder_decode_gpu_batch((__bridge void *)err_cmd, nullptr, 0) == PYROWAVE_ERROR_INVALID_ARGUMENT,
	       "empty batch rejected");

	auto bad_offsets = parsed_offsets[0];
	bad_offsets[0] = uint32_t(bitstreams[0].size() / 4);
	pyrowave_decode_batch_item bad_item = items[0];
	bad_item.offsets = bad_offsets.data();
	EXPECT(pyrowave_decoder_decode_gpu_batch((__bridge void *)err_cmd, &bad_item, 1) == PYROWAVE_ERROR_INVALID_ARGUMENT,
	       "out-of-range pre-parsed offset rejected");

	for (int i = 0; i < 3; i++)
		pyrowave_decoder_destroy(decoders[i]);
}

void test_fp32_low_res_pyramid_precision(id<MTLDevice> mtl)
{
	auto create_device_with_precision = [&](const char *precision_str) -> pyrowave_device {
		if (precision_str)
			setenv("PYROWAVE_PRECISION", precision_str, 1);
		else
			unsetenv("PYROWAVE_PRECISION");
		pyrowave_device_create_info info = {};
		info.mtl_device = (__bridge void *)mtl;
		pyrowave_device dev = nullptr;
		EXPECT(pyrowave_device_create(&info, &dev) == PYROWAVE_SUCCESS && dev != nullptr,
		       "create Metal PyroWave device for precision test");
		return dev;
	};

	const char *saved_env = getenv("PYROWAVE_PRECISION");
	std::string saved_precision = saved_env ? std::string(saved_env) : std::string();
	const bool had_env = saved_env != nullptr;

	pyrowave_device dev_p2 = create_device_with_precision("2");
	pyrowave_device dev_p1 = create_device_with_precision("1");
	pyrowave_device dev_p0 = create_device_with_precision("0");

	if (had_env)
		setenv("PYROWAVE_PRECISION", saved_precision.c_str(), 1);
	else
		unsetenv("PYROWAVE_PRECISION");

	if (!dev_p2 || !dev_p1 || !dev_p0)
	{
		if (dev_p0) pyrowave_device_destroy(dev_p0);
		if (dev_p1) pyrowave_device_destroy(dev_p1);
		if (dev_p2) pyrowave_device_destroy(dev_p2);
		return;
	}

	// Encode on precision 2 (FP32 reference), then compare decoded outputs across precision 2, 1, and 0.
	const int w = 256, h = 256;
	const auto bs_detail = encode_synthetic_frame(dev_p2, w, h, PYROWAVE_CHROMA_SUBSAMPLING_420, 16384, 7);
	EXPECT(!bs_detail.empty(), "encode detail frame for precision comparison");

	// Also encode a near-black frame with subtle dark gradients where coarse LL FP16 rounding shows up.
	pyrowave_encoder dark_enc = nullptr;
	pyrowave_encoder_create_info eci = {};
	eci.device = dev_p1;
	eci.width = w;
	eci.height = h;
	eci.chroma = PYROWAVE_CHROMA_SUBSAMPLING_420;
	EXPECT(pyrowave_encoder_create(&eci, &dark_enc) == PYROWAVE_SUCCESS && dark_enc != nullptr,
	       "create precision-1 Metal encoder");
	std::vector<uint8_t> dark_y(size_t(w) * size_t(h));
	std::vector<uint8_t> dark_c(size_t(w / 2) * size_t(h / 2), 128);
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
			dark_y[size_t(y) * size_t(w) + size_t(x)] = uint8_t((x / 32 + y / 32) % 6);
	pyrowave_cpu_buffer dark_cpu = {};
	dark_cpu.data[0] = dark_y.data();
	dark_cpu.data[1] = dark_c.data();
	dark_cpu.data[2] = dark_c.data();
	dark_cpu.row_stride_in_bytes[0] = size_t(w);
	dark_cpu.row_stride_in_bytes[1] = size_t(w / 2);
	dark_cpu.row_stride_in_bytes[2] = size_t(w / 2);
	dark_cpu.plane_size_in_bytes[0] = dark_y.size();
	dark_cpu.plane_size_in_bytes[1] = dark_c.size();
	dark_cpu.plane_size_in_bytes[2] = dark_c.size();
	dark_cpu.width = w;
	dark_cpu.height = h;
	dark_cpu.format = PYROWAVE_CPU_BUFFER_FORMAT_YUV420P;
	pyrowave_rate_control rc = {};
	rc.maximum_bitstream_size = 16384;
	EXPECT(pyrowave_encoder_encode_cpu(dark_enc, &dark_cpu, &rc) == PYROWAVE_SUCCESS, "precision-1 Metal encode_cpu");
	size_t dark_pkts = 0;
	EXPECT(pyrowave_encoder_compute_num_packets(dark_enc, 32768, &dark_pkts) == PYROWAVE_SUCCESS,
	       "dark compute_num_packets");
	std::vector<pyrowave_packet> pkts(dark_pkts ? dark_pkts : 1);
	std::vector<uint8_t> bs_dark(32768);
	size_t out_pkts = 0;
	EXPECT(pyrowave_encoder_packetize(dark_enc, pkts.data(), 32768, &out_pkts, bs_dark.data(), bs_dark.size()) ==
	       PYROWAVE_SUCCESS, "dark packetize");
	size_t dark_size = 0;
	for (size_t i = 0; i < out_pkts; i++)
		dark_size = std::max(dark_size, pkts[i].offset + pkts[i].size);
	bs_dark.resize(dark_size);
	pyrowave_encoder_destroy(dark_enc);

	id<MTLCommandQueue> queue = [mtl newCommandQueue];
	auto decode_with = [&](pyrowave_device dev, const std::vector<uint8_t> &bs) -> std::vector<uint16_t> {
		pyrowave_decoder_create_info dci = {};
		dci.device = dev;
		dci.width = w;
		dci.height = h;
		dci.chroma = PYROWAVE_CHROMA_SUBSAMPLING_420;
		pyrowave_decoder dec = nullptr;
		EXPECT(pyrowave_decoder_create(&dci, &dec) == PYROWAVE_SUCCESS && dec != nullptr, "create precision decoder");
		id<MTLTexture> planes[3] = {
			make_r16_plane(mtl, w, h),
			make_r16_plane(mtl, w / 2, h / 2),
			make_r16_plane(mtl, w / 2, h / 2),
		};
		EXPECT(pyrowave_decoder_push_packet(dec, bs.data(), bs.size()) == PYROWAVE_SUCCESS, "push precision packet");
		EXPECT(pyrowave_decoder_decode_is_ready(dec, false), "precision decode_is_ready");
		id<MTLCommandBuffer> cmd = [queue commandBuffer];
		pyrowave_gpu_buffers bufs = {};
		for (int p = 0; p < 3; p++)
			bufs.planes[p] = (__bridge void *)planes[p];
		EXPECT(pyrowave_decoder_decode_gpu_buffer(dec, (__bridge void *)cmd, &bufs) == PYROWAVE_SUCCESS,
		       "precision decode_gpu_buffer");
		[cmd commit];
		[cmd waitUntilCompleted];
		EXPECT(cmd.status == MTLCommandBufferStatusCompleted, "precision command buffer completed");
		auto y_out = read_r16_plane(planes[0]);
		pyrowave_decoder_destroy(dec);
		return y_out;
	};

	auto max_abs_diff = [](const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) -> int {
		int m = 0;
		for (size_t i = 0; i < a.size() && i < b.size(); i++)
		{
			int d = abs(int(a[i]) - int(b[i]));
			if (d > m) m = d;
		}
		return m;
	};

	const auto detail_p2 = decode_with(dev_p2, bs_detail);
	const auto detail_p1 = decode_with(dev_p1, bs_detail);
	const auto detail_p0 = decode_with(dev_p0, bs_detail);
	const int detail_diff_p1 = max_abs_diff(detail_p1, detail_p2);
	const int detail_diff_p0 = max_abs_diff(detail_p0, detail_p2);
	printf("metal_vr_test: detail max16 diff vs FP32: p1=%d p0=%d\n", detail_diff_p1, detail_diff_p0);
	EXPECT(detail_diff_p1 <= 64, "precision 1 split FP32 pyramid closely tracks FP32 on detail frame");
	EXPECT(detail_diff_p0 < 1024, "precision 0 smoke decode stays bounded");

	const auto dark_p2 = decode_with(dev_p2, bs_dark);
	const auto dark_p1 = decode_with(dev_p1, bs_dark);
	const int dark_diff_p1 = max_abs_diff(dark_p1, dark_p2);
	printf("metal_vr_test: near-black max16 diff vs FP32: p1=%d\n", dark_diff_p1);
	EXPECT(dark_diff_p1 <= 64, "precision 1 split FP32 pyramid closely tracks FP32 on near-black frame");

	pyrowave_device_destroy(dev_p0);
	pyrowave_device_destroy(dev_p1);
	pyrowave_device_destroy(dev_p2);
}
}

int main()
{
	@autoreleasepool
	{
		id<MTLDevice> mtl = MTLCreateSystemDefaultDevice();
		if (!mtl || !pyrowave_device_is_supported((__bridge void *)mtl))
		{
			printf("metal_vr_test: SKIP (Apple7+ Metal device not available)\n");
			return 0;
		}

		LogCapture dev_log;
		pyrowave_device_create_info dev_info = {};
		dev_info.mtl_device = (__bridge void *)mtl;
		dev_info.message_callback = capture_log;
		dev_info.message_userdata = &dev_log;

		pyrowave_device device = nullptr;
		EXPECT(pyrowave_device_create(&dev_info, &device) == PYROWAVE_SUCCESS, "create Metal PyroWave device");
		if (!device)
			return 1;

		test_parser_and_validator(device);
		test_batched_gpu_decode(mtl, device);

		pyrowave_device_destroy(device);

		test_fp32_low_res_pyramid_precision(mtl);

		if (g_failures != 0)
		{
			fprintf(stderr, "metal_vr_test: %d failure(s)\n", g_failures);
			return 1;
		}
		printf("metal_vr_test: PASS\n");
		return 0;
	}
}
