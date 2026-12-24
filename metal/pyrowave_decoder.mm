// Copyright (c) 2026 Hans-Kristian Arntzen
// SPDX-License-Identifier: MIT

// Metal backend for the PyroWave decoder. Mirrors the compute path of
// pyrowave_decoder.cpp; the fragment iDWT path is not ported. The device object
// and the wavelet pyramid it shares with the encoder live in
// pyrowave_common.mm.

#include "pyrowave_common.hpp"

#include <memory>
#include <string.h>
#include <vector>

using namespace PyroWave;

namespace
{
// Push constant layouts. These must match the Registers structs SPIRV-Cross
// emitted into shaders/metal/*.metal. MSL gives int2 an 8 byte alignment, so
// the dequant struct is padded out to 24 bytes even though only 20 are used.
struct DequantPush
{
	int32_t resolution[2];
	int32_t output_layer;
	int32_t block_offset_32x32;
	int32_t block_stride_32x32;
	int32_t padding;
};
static_assert(sizeof(DequantPush) == 24, "DequantPush layout mismatch.");

struct IdwtPush
{
	int32_t resolution[2];
	float inv_resolution[2];
};
static_assert(sizeof(IdwtPush) == 16, "IdwtPush layout mismatch.");

// How many decodes a caller may have in flight before acquiring a slot waits for the
// oldest. Two would do for the intended display loop; four is headroom at ~1 MB per
// slot at 4K.
constexpr size_t UploadSlotCount = 4;

struct UploadSlot
{
	id<MTLBuffer> offsets;
	id<MTLBuffer> payload;
	id<MTLCommandBuffer> consumer;

	void reclaim()
	{
		if (!consumer)
			return;
		// Returns immediately unless the caller really is UploadSlotCount ahead.
		[consumer waitUntilCompleted];
		consumer = nil;
	}

	// No destructor: ARC releases both buffers, and Metal keeps anything a command
	// buffer still references alive on its own.
};
}

struct pyrowave_decoder_opaque
{
	pyrowave_device device = nullptr;

	BlockLayout layout;
	BitstreamParser parser;
	WaveletPyramid wavelet;

	// Fixed size on purpose: a vector that appended whenever no slot was free grew
	// without bound when a caller submitted faster than the GPU drained.
	UploadSlot upload_slots[UploadSlotCount];
	size_t next_upload_slot = 0;
};

struct pyrowave_frame_parser_opaque
{
	BlockLayout layout;
	BitstreamParser parser;
};

namespace
{
// Overallocates so that a steadily sized stream stops reallocating.
bool ensure_buffer(pyrowave_device device, __strong id<MTLBuffer> *buffer, size_t size)
{
	if (*buffer && (*buffer).length >= size)
		return true;

	size_t allocate = size * 2;
	if (allocate < 64 * 1024)
		allocate = 64 * 1024;

	*buffer = [device->mtl newBufferWithLength:allocate options:MTLResourceStorageModeShared];
	if (!*buffer)
	{
		device->log("Failed to allocate a %zu byte upload buffer.", allocate);
		return false;
	}

	return true;
}

UploadSlot *acquire_upload_slot(pyrowave_decoder decoder, size_t offsets_size, size_t payload_size)
{
	UploadSlot *slot = &decoder->upload_slots[decoder->next_upload_slot];
	decoder->next_upload_slot = (decoder->next_upload_slot + 1) % UploadSlotCount;

	// Applies back pressure rather than allocating another slot.
	slot->reclaim();

	if (!ensure_buffer(decoder->device, &slot->offsets, offsets_size) ||
	    !ensure_buffer(decoder->device, &slot->payload, payload_size))
		return nullptr;

	return slot;
}

void encode_dequant(pyrowave_decoder decoder, id<MTLComputeCommandEncoder> enc, UploadSlot *slot)
{
	auto &layout = decoder->layout;

	[enc setComputePipelineState:decoder->device->dequant_pipeline];
	// The u8/u16/u32 aliases of the payload collapse into a single binding in MSL.
	[enc setBuffer:slot->payload offset:0 atIndex:0];
	[enc setBuffer:slot->offsets offset:0 atIndex:2];

	for (int level = 0; level < DecompositionLevels; level++)
	{
		for (int component = 0; component < NumComponents; component++)
		{
			// Ignore top-level CbCr when doing 420 subsampling.
			if (level == 0 && component != 0 && layout.chroma == ChromaSubsampling::Chroma420)
				continue;

			[enc setTexture:decoder->wavelet.component_layer_views[component][level] atIndex:0];

			for (int band = (level == DecompositionLevels - 1 ? 0 : 1); band < 4; band++)
			{
				DequantPush push = {};
				push.resolution[0] = layout.level_width(level);
				push.resolution[1] = layout.level_height(level);
				push.output_layer = band;
				push.block_offset_32x32 = layout.block_meta[component][level][band].block_offset_32x32;
				push.block_stride_32x32 = layout.block_meta[component][level][band].block_stride_32x32;
				[enc setBytes:&push length:sizeof(push) atIndex:1];

				[enc dispatchThreadgroups:MTLSizeMake((push.resolution[0] + 31) / 32,
				                                     (push.resolution[1] + 31) / 32, 1)
				      threadsPerThreadgroup:MTLSizeMake(DequantThreadgroupSize, 1, 1)];
			}
		}
	}
}

void encode_idwt_dispatch(pyrowave_decoder decoder, id<MTLComputeCommandEncoder> enc,
                          const IdwtPush &push, id<MTLTexture> input, id<MTLTexture> output,
                          int input_level, bool dc_shift)
{
	id<MTLComputePipelineState> pipeline =
			(!dc_shift && input_level >= WaveletFP16Levels && decoder->device->idwt_low_res_pipeline) ?
			decoder->device->idwt_low_res_pipeline :
			decoder->device->idwt_pipeline[dc_shift ? 1 : 0];
	[enc setComputePipelineState:pipeline];
	[enc setBytes:&push length:sizeof(push) atIndex:0];
	[enc setTexture:input atIndex:0];
	[enc setTexture:output atIndex:1];
	[enc setSamplerState:decoder->device->mirror_repeat_sampler atIndex:0];
	[enc dispatchThreadgroups:MTLSizeMake((push.resolution[0] + 15) / 16,
	                                     (push.resolution[1] + 15) / 16, 1)
	      threadsPerThreadgroup:MTLSizeMake(IdwtThreadgroupSize, 1, 1)];
}

void encode_idwt_level(pyrowave_decoder decoder, id<MTLComputeCommandEncoder> enc,
                       id<MTLTexture> const planes[3], int input_level)
{
	auto &layout = decoder->layout;
	const bool chroma_420 = layout.chroma == ChromaSubsampling::Chroma420;

	IdwtPush push = {};
	// The shader transposes on load, so resolution is swapped here.
	push.resolution[0] = layout.level_height(input_level);
	push.resolution[1] = layout.level_width(input_level);
	push.inv_resolution[0] = 1.0f / float(push.resolution[0]);
	push.inv_resolution[1] = 1.0f / float(push.resolution[1]);

	if (input_level == 0)
	{
		// Final level writes the output planes directly. Under 420 the chroma
		// planes were already finished one level earlier.
		const int components = chroma_420 ? 1 : NumComponents;
		for (int c = 0; c < components; c++)
		{
			encode_idwt_dispatch(decoder, enc, push,
			                     decoder->wavelet.component_layer_views[c][input_level],
			                     planes[c], input_level, true);
		}
	}
	else
	{
		for (int c = 0; c < NumComponents; c++)
		{
			const bool final_chroma = chroma_420 && c != 0 && input_level == 1;
			id<MTLTexture> output = final_chroma ?
			                       planes[c] :
			                       decoder->wavelet.component_ll_views[c][input_level - 1];

			encode_idwt_dispatch(decoder, enc, push,
			                     decoder->wavelet.component_layer_views[c][input_level],
			                     output, input_level, final_chroma);
		}
	}
}

bool validate_plane(pyrowave_device device, id<MTLTexture> texture, int index, int width, int height)
{
	if (!texture)
	{
		device->log("Output plane %d is NULL.", index);
		return false;
	}

	if (texture.textureType != MTLTextureType2D)
	{
		device->log("Output plane %d must be MTLTextureType2D.", index);
		return false;
	}

	if (int(texture.width) != width || int(texture.height) != height)
	{
		device->log("Output plane %d is %ux%u, expected %dx%d.",
		            index, unsigned(texture.width), unsigned(texture.height), width, height);
		return false;
	}

	if ((texture.usage & MTLTextureUsageShaderWrite) == 0)
	{
		device->log("Output plane %d was not created with MTLTextureUsageShaderWrite.", index);
		return false;
	}

	return true;
}
}

//////
// Public API

pyrowave_result pyrowave_decoder_create(const pyrowave_decoder_create_info *info, pyrowave_decoder *decoder)
{
	if (!info || !decoder || !info->device)
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	if (info->chroma != PYROWAVE_CHROMA_SUBSAMPLING_420 &&
	    info->chroma != PYROWAVE_CHROMA_SUBSAMPLING_444)
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	const bool chroma_420 = info->chroma == PYROWAVE_CHROMA_SUBSAMPLING_420;
	if (chroma_420 && ((info->width & 1) != 0 || (info->height & 1) != 0))
	{
		info->device->log("420 subsampling requires even dimensions, got %dx%d.",
		                  info->width, info->height);
		return PYROWAVE_ERROR_INVALID_ARGUMENT;
	}

	auto created = std::unique_ptr<pyrowave_decoder_opaque>(new (std::nothrow) pyrowave_decoder_opaque);
	if (!created)
		return PYROWAVE_ERROR_OUT_OF_HOST_MEMORY;

	created->device = info->device;

	if (!created->layout.init(info->width, info->height,
	                          chroma_420 ? ChromaSubsampling::Chroma420 : ChromaSubsampling::Chroma444))
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	created->parser.init(&created->layout);
	created->parser.set_log_callback(
	    [](void *userdata, const char *msg) { static_cast<pyrowave_device>(userdata)->log("%s", msg); },
	    created->device);

	if (!created->wavelet.init(created->device, created->layout))
		return PYROWAVE_ERROR_OUT_OF_DEVICE_MEMORY;

	*decoder = created.release();
	return PYROWAVE_SUCCESS;
}

void pyrowave_decoder_destroy(pyrowave_decoder decoder)
{
	delete decoder;
}

void pyrowave_decoder_clear(pyrowave_decoder decoder)
{
	if (decoder)
		decoder->parser.clear();
}

pyrowave_result pyrowave_decoder_push_packet(pyrowave_decoder decoder, const void *data, size_t size)
{
	if (!decoder || (!data && size != 0))
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	if (!decoder->parser.push_packet(data, size))
		return PYROWAVE_ERROR_CORRUPT_BITSTREAM;

	return PYROWAVE_SUCCESS;
}

bool pyrowave_decoder_decode_is_ready(pyrowave_decoder decoder, bool allow_partial_frame)
{
	return decoder && decoder->parser.decode_is_ready(allow_partial_frame);
}

bool pyrowave_decoder_decode_is_ready_with_sideband(pyrowave_decoder decoder, bool allow_partial_frame,
                                                    int num_pristine_bands, float minimum_packet_ratio,
                                                    const uint32_t *active_block_mask, size_t word_count)
{
	// num_pristine_bands is range checked only by an assert in has_pristine_bands(),
	// matching the Vulkan C API. It indexes block_meta[..][DecompositionLevels - band][..],
	// so a large enough value walks off the front of the array with NDEBUG.
	if (!decoder)
		return false;

	return decoder->parser.decode_is_ready(allow_partial_frame, num_pristine_bands, minimum_packet_ratio,
	                                       active_block_mask, word_count);
}

pyrowave_result pyrowave_decoder_decode_gpu_batch(pyrowave_mtl_command_buffer command_buffer,
                                                  const pyrowave_decode_batch_item *items,
                                                  size_t count)
{
	if (!command_buffer || !items || count == 0)
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	pyrowave_device device = nullptr;
	struct ResolvedItem
	{
		pyrowave_decoder decoder = nullptr;
		id<MTLTexture> planes[3] = {};
		const uint32_t *offsets = nullptr;
		size_t offset_count = 0;
		const void *payload = nullptr;
		size_t payload_bytes = 0;
		bool use_internal_parser = false;
		UploadSlot *slot = nullptr;
	};
	constexpr size_t InlineBatchCapacity = 4;
	ResolvedItem inline_resolved[InlineBatchCapacity];
	std::vector<ResolvedItem> heap_resolved;
	ResolvedItem *resolved = inline_resolved;
	if (count > InlineBatchCapacity)
	{
		heap_resolved.resize(count);
		resolved = heap_resolved.data();
	}

	for (size_t i = 0; i < count; i++)
	{
		const auto &item = items[i];
		auto &dst = resolved[i];
		if (!item.decoder)
			return PYROWAVE_ERROR_INVALID_ARGUMENT;

		if (i == 0)
			device = item.decoder->device;
		else if (item.decoder->device != device)
			return PYROWAVE_ERROR_INVALID_ARGUMENT;

		// Distinct decoders are required so concurrent passes never race on the same wavelet pyramid.
		for (size_t j = 0; j < i; j++)
		{
			if (resolved[j].decoder == item.decoder)
				return PYROWAVE_ERROR_INVALID_ARGUMENT;
		}

		dst.decoder = item.decoder;
		const auto &layout = item.decoder->layout;
		const int chroma_width = layout.chroma == ChromaSubsampling::Chroma420 ?
		                         layout.width / 2 : layout.width;
		const int chroma_height = layout.chroma == ChromaSubsampling::Chroma420 ?
		                          layout.height / 2 : layout.height;

		for (int p = 0; p < 3; p++)
		{
			dst.planes[p] = (__bridge id<MTLTexture>)(item.buffers.planes[p]);
			const int expected_width = p == 0 ? layout.width : chroma_width;
			const int expected_height = p == 0 ? layout.height : chroma_height;
			if (!validate_plane(device, dst.planes[p], p, expected_width, expected_height))
				return PYROWAVE_ERROR_INVALID_ARGUMENT;
		}

		if (item.offsets)
		{
			if (item.offset_count != size_t(layout.block_count_32x32) ||
			    (item.payload_bytes != 0 && !item.payload) ||
			    (item.payload_bytes & 3u) != 0)
				return PYROWAVE_ERROR_INVALID_ARGUMENT;

			const size_t payload_words = item.payload_bytes / sizeof(uint32_t);
			for (size_t k = 0; k < item.offset_count; k++)
			{
				const uint32_t o = item.offsets[k];
				if (o != UINT32_MAX && (payload_words < 2 || size_t(o) > payload_words - 2))
					return PYROWAVE_ERROR_INVALID_ARGUMENT;
			}

			dst.offsets = item.offsets;
			dst.offset_count = item.offset_count;
			dst.payload = item.payload;
			dst.payload_bytes = item.payload_bytes;
			dst.use_internal_parser = false;
		}
		else
		{
			if (item.offset_count != 0 || item.payload || item.payload_bytes != 0)
				return PYROWAVE_ERROR_INVALID_ARGUMENT;

			const auto &offsets = item.decoder->parser.dequant_offsets();
			const auto &payload = item.decoder->parser.payload();
			dst.offsets = offsets.data();
			dst.offset_count = offsets.size();
			dst.payload = payload.data();
			dst.payload_bytes = payload.size() * sizeof(uint32_t);
			dst.use_internal_parser = true;
		}
	}

	for (size_t i = 0; i < count; i++)
	{
		auto &dst = resolved[i];
		const size_t offsets_size = dst.offset_count * sizeof(uint32_t);
		// The dequant shader can read slightly past the end of the payload, so pad.
		const size_t payload_size = dst.payload_bytes + 16;

		dst.slot = acquire_upload_slot(dst.decoder, offsets_size, payload_size);
		if (!dst.slot)
			return PYROWAVE_ERROR_OUT_OF_DEVICE_MEMORY;

		if (offsets_size)
			memcpy(dst.slot->offsets.contents, dst.offsets, offsets_size);
		if (dst.payload_bytes)
			memcpy(dst.slot->payload.contents, dst.payload, dst.payload_bytes);
		memset(static_cast<uint8_t *>(dst.slot->payload.contents) + dst.payload_bytes, 0, 16);
	}

	auto *cmd = (__bridge id<MTLCommandBuffer>)(command_buffer);

	// Per pass timestamps, null unless collection is on. Timing the command buffer
	// as a whole would be meaningless: it is the caller's and may carry other work.
	auto batch = device->timestamps->begin_batch();

	// Run all streams' dequant and level-interleaved iDWT in one concurrent compute
	// encoder with DecompositionLevels texture barriers (1 after dequant, then 1
	// before each subsequent iDWT level). Eliminating per-stream and dequant->idwt
	// encoder boundaries cuts command-processor overhead and preemption windows.
	auto enc = begin_compute_pass(cmd, MTLDispatchTypeConcurrent, batch.get(), "decode");
	if (!enc)
		return PYROWAVE_ERROR_GENERIC;

	// Once work is recorded into `cmd`, retain every slot until `cmd` finishes.
	for (size_t i = 0; i < count; i++)
		resolved[i].slot->consumer = cmd;

	enc.label = @("pyrowave decode");
	for (size_t i = 0; i < count; i++)
		encode_dequant(resolved[i].decoder, enc, resolved[i].slot);

	for (int input_level = DecompositionLevels - 1; input_level >= 0; input_level--)
	{
		[enc memoryBarrierWithScope:MTLBarrierScopeTextures];

		for (size_t i = 0; i < count; i++)
			encode_idwt_level(resolved[i].decoder, enc, resolved[i].planes, input_level);
	}
	[enc endEncoding];

	if (batch)
		batch->submit(cmd);

	for (size_t i = 0; i < count; i++)
	{
		if (resolved[i].use_internal_parser)
			resolved[i].decoder->parser.mark_frame_decoded();
	}
	return PYROWAVE_SUCCESS;
}

pyrowave_result pyrowave_decoder_decode_gpu_buffer(pyrowave_decoder decoder,
                                                   pyrowave_mtl_command_buffer command_buffer,
                                                   const pyrowave_gpu_buffers *buffers)
{
	if (!decoder || !command_buffer || !buffers)
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	pyrowave_decode_batch_item item = {};
	item.decoder = decoder;
	item.buffers = *buffers;
	return pyrowave_decoder_decode_gpu_batch(command_buffer, &item, 1);
}

pyrowave_result pyrowave_frame_parser_create(const pyrowave_frame_parser_create_info *info,
                                             pyrowave_frame_parser *parser)
{
	if (!info || !parser)
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	if (info->chroma != PYROWAVE_CHROMA_SUBSAMPLING_420 &&
	    info->chroma != PYROWAVE_CHROMA_SUBSAMPLING_444)
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	const bool chroma_420 = info->chroma == PYROWAVE_CHROMA_SUBSAMPLING_420;
	if (chroma_420 && ((info->width & 1) != 0 || (info->height & 1) != 0))
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	auto created = std::unique_ptr<pyrowave_frame_parser_opaque>(new (std::nothrow) pyrowave_frame_parser_opaque);
	if (!created)
		return PYROWAVE_ERROR_OUT_OF_HOST_MEMORY;

	if (!created->layout.init(info->width, info->height,
	                          chroma_420 ? ChromaSubsampling::Chroma420 : ChromaSubsampling::Chroma444))
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	created->parser.init_layout_only(&created->layout);
	if (info->message_callback)
		created->parser.set_log_callback(info->message_callback, info->message_userdata);

	*parser = created.release();
	return PYROWAVE_SUCCESS;
}

void pyrowave_frame_parser_destroy(pyrowave_frame_parser parser)
{
	delete parser;
}

size_t pyrowave_frame_parser_block_count(pyrowave_frame_parser parser)
{
	return parser ? size_t(parser->layout.block_count_32x32) : 0;
}

pyrowave_result pyrowave_frame_parser_parse(pyrowave_frame_parser parser,
                                            const void *data, size_t size,
                                            uint32_t *offsets_out, size_t offsets_count)
{
	if (!parser || (!data && size != 0) || !offsets_out ||
	    offsets_count != size_t(parser->layout.block_count_32x32))
		return PYROWAVE_ERROR_INVALID_ARGUMENT;

	if (!parser->parser.parse_frame(data, size, offsets_out, offsets_count))
		return PYROWAVE_ERROR_CORRUPT_BITSTREAM;

	return PYROWAVE_SUCCESS;
}
