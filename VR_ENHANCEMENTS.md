# VR Enhancements in `pyrowave-vr`

`pyrowave-vr` is a MIT-licensed fork of [`Themaister/pyrowave`](https://github.com/Themaister/pyrowave) with encoder and Apple Silicon Metal decoder enhancements developed for low-latency foveated stereo VR streaming (two eyes × two foveated layers = four streams per frame).

Everything remains bitstream-compatible with upstream PyroWave: streams encoded by `pyrowave-vr` decode with upstream PyroWave decoders, and vice versa.

---

## Summary of Enhancements

1. **Configurable VR Angular-Density CSF (`pyrowave_encoder_set_csf_params`)** — replaces the hardcoded desktop 32.64 cpd Nyquist model with per-stream angular density and optional chroma frequency roll-off.
2. **Coarse LL Base-Band `q = 0` Lock** — reserves exact unquantized bytes for the coarsest LL subband (`1/1024`th of each plane) before RDO so dark/black floors never drift between foveated periphery and inset seams on OLED displays.
3. **Multi-Stream Shared-Device Hardening & Optional Granite Error Unwind** — 5 Granite frame contexts for 4-stream shared devices, deferred image destruction with full-context retirement on destroy, `VK_ACCESS_2_SHADER_SAMPLED_READ_BIT` release barrier fix, 8-byte SOF budget floor, bounded `pyrowave_encoder_wait_gpu_batch()`, and optional `patches/granite_submit_result.patch`.
4. **Stage-Interleaved Multi-Stream Batching & GPU Joint RDO (`pyrowave_encoder_encode_gpu_batch`)** — encodes 1–4 streams in a single stage-interleaved Vulkan command buffer and solves joint rate-distortion allocation across all streams on the GPU (`shaders/joint_rdo.comp`) with zero CPU readback stall.
5. **Metal Branchless SWAR Coded-Block Validator & Hardening** — validates every coded block's headers, magnitude bitplanes, and sign bytes before GPU dequant using a branch-free little-endian SWAR loop (`-O3`), unaligned-safe `memcpy` reads, duplicate `payload_words < 2` rejection, and device log routing.
6. **Metal Zero-Copy Standalone Frame Parser & Batched Single-Encoder Decode** — lock-free `pyrowave_frame_parser_*` for parallel per-stream CPU pre-parsing off the GPU thread, plus `pyrowave_decoder_decode_gpu_batch()` sharing a single concurrent `MTLComputeCommandEncoder` across all streams.
7. **Metal FP32 Low-Frequency Wavelet Pyramid Split (`WaveletFP16Levels = 2`)** — splits `precision == 1` (`DefaultPrecision`) into `R16Float` on fine levels `0..1` and `R32Float` + FP32 threadgroup DWT/iDWT on coarse levels `2..4`, matching Vulkan's precision split while cutting peak 16-bit reconstruction error vs FP32 by nearly half and speeding up Apple Silicon decode.
8. **Spatial RDO Skip-Box Quantization (`pyrowave_encoder_set_skip_boxes`) & Bounded Staging Readbacks** — skips 8×8 high-frequency wavelet blocks strictly inside occluded VR regions (e.g., periphery hidden behind a foveated inset) with zero CDF 9/7 synthesis leakage into visible pixels, letting joint RDO redistribute freed bytes to visible periphery and fovea blocks; bounds GPU→host staging copies to the active frame budget + metadata.

---

## 1. Configurable VR Angular-Density CSF

Upstream PyroWave models the Mannos-Sakrison contrast sensitivity function for a 96 DPI desktop monitor at 1 m (`cpd_nyquist = 0.34 * 96 = 32.64 cpd`). On a VR headset, each encoded stream spans a much wider field of view at lower angular pixel density (`~16 px/°` periphery → `8 cpd` Nyquist; `~30 px/°` foveated inset → `15 cpd` Nyquist). At `32.64 cpd`, fine detail levels 0–1 fall past the CSF knee and are under-weighted by roughly **25×** in RDO.

### API

```c
// Overrides the RDO contrast-sensitivity model's Nyquist spatial frequency
// (cycles/degree; default 32.64) and chroma frequency multiplier (default 1.0;
// >1 rolls off fine chroma faster than luma). Non-finite or non-positive values
// keep the current value.
void pyrowave_encoder_set_csf_params(pyrowave_encoder encoder,
                                     float cpd_nyquist,
                                     float chroma_cpd_scale);
```

### Recommended VR Parameters

For a stream whose angular density is `px_per_deg` (horizontal or vertical pixels divided by its encoded field-of-view in degrees):

- `cpd_nyquist = clamp(0.5 * px_per_deg, 4.0, 24.0)`
- `chroma_cpd_scale = 1.0` for `4:2:0` (chroma is already 2× subsampled)
- `chroma_cpd_scale = 1.3` for `4:4:4` (preserves chroma crispness on colored UI/text while shifting a bit more budget to fine luma edges)

### Measured Quality Impact (RTX 4090, 960×768 10-bit 4-Quadrant VR Detail Pattern)

| Mode & Bitrate | Stock `32.64 cpd` Y-PSNR | Tuned VR CSF Y-PSNR | Fine 1–2 px HUD RMSE (10-bit) |
|---|---|---|---|
| `4:2:0 @ 1.50 bpp` (`8 cpd`, chroma `1.0`) | `26.94 dB` | **`30.00 dB` (+3.06 dB)** | `72.38 → 37.74` (**−47.9%**) |
| `4:2:0 @ 2.25 bpp` (`15 cpd`, chroma `1.0`) | `31.08 dB` | **`33.67 dB` (+2.59 dB)** | `35.13 → 22.73` (**−35.3%**) |
| `4:4:4 @ 1.75 bpp` (`15 cpd`, chroma `1.3`) | `24.64 dB` | **`28.84 dB` (+4.20 dB)** | `105.29 → 42.88` (**−59.3%**, colored chroma `−46.1%`) |
| `4:4:4 @ 2.25 bpp` (`15 cpd`, chroma `1.3`) | `27.50 dB` | **`31.47 dB` (+3.97 dB)** | `66.08 → 31.51` (**−52.3%**) |

---

## 2. Coarse LL Base-Band `q = 0` Lock

Under extreme mixed-detail scenes (e.g., high-frequency foliage or noise in one half of the frame and dark shadow or space in the other), RDO can quantize the coarsest LL base band (`level = 4, band = 0`, representing only `1/1024`th of each plane). Dropping even one LL bitplane shifts the DC black floor and chroma midpoint across a 32×32 tile, creating a visible seam where a foveated inset blends onto its periphery on micro-OLED headsets.

### How It Works

- Whenever the stream's target budget exceeds `Encoder::get_ll_max_bytes()` (worst-case exact bound for all 3 components' LL base blocks plus header overhead), `analyze_rdo()` dispatches the LL band first to accumulate its exact unquantized words in `consumed_payload`, clears the RDO bucket array starting at `RDOBucketOffset` so `resolve_rate_control.comp` never drops LL bitplanes, and then analyzes all remaining high-frequency bands.
- If a caller supplies an ultra-tiny budget below `get_ll_max_bytes()`, LL falls back to normal RDO with an `8×` CSF protection multiplier (`64×` distortion weight).

### Measured Black-Floor Stability (RTX 4090, Half-Frame White Noise vs Dark Floor)

| Stream | Target Floor | Decoded Mean Y (16-bit) | Decoded Cb / Cr (target `32800`) |
|---|---|---|---|
| Periphery `1568×1248` 4:2:0 @ 144 KB | `Y = 0` | `0.018` | `32797.0` |
| Inset `1760×1408` 4:4:4 @ 411 KB | `Y = 0` | `0.010` | `32797.0` |
| Periphery `1568×1248` 4:2:0 @ 144 KB | `Y = 4` | `3.992` | `32797.0` |
| Inset `1760×1408` 4:4:4 @ 411 KB | `Y = 4` | `3.981` | `32797.0` |

---

## 3. Multi-Stream Shared-Device Hardening & Optional Granite Error Unwind

- **5 Granite frame contexts** in `pyrowave_create_device_by_compat()`: allows 4 foveated VR streams sharing one `pyrowave_device` to submit independently without stalling on a sibling stream's fence.
- **Deferred image destruction**: `pyrowave_image_destroy()` no longer pumps `next_frame_context()` on every texture teardown; `pyrowave_encoder_destroy()` and `pyrowave_decoder_destroy()` retire all frame contexts in one pass.
- **Release barrier access mask fix**: `pyrowave_encoder_encode_gpu_inner()` releases read-only input images with `VK_ACCESS_2_SHADER_SAMPLED_READ_BIT` instead of `VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT`.
- **8-byte SOF budget validation**: rejects target sizes below the mandatory 8-byte `BitstreamSequenceHeader`.
- **Bounded GPU staging copies**: both `pyrowave_encoder_encode_gpu()` and `pyrowave_encoder_encode_gpu_batch()` copy only `target_bitstream_size + meta_size` (rather than the full high-water buffer capacity) into the cached host staging buffer, and `pyrowave_encoder_get_mapped_raw_bitstream()` returns that bounded copied byte count so dynamic bitrate drops stop copying stale trailing bytes.
- **Bounded GPU waits**: adds `PYROWAVE_ERROR_DEVICE_LOST = -9`, `PYROWAVE_GPU_TIMEOUT_NS`, and `pyrowave_encoder_wait_gpu_batch()`, deduplicating shared fences across batched streams and routing all packet/readback waits through bounded timeouts.
- **Optional Granite submit-result patch (`patches/granite_submit_result.patch`)**: `pyrowave-vr` builds out of the box against stock upstream Granite (`53090429` from `checkout_granite.sh`). To propagate `VK_ERROR_DEVICE_LOST` cleanly from `vkQueueSubmit2` and `vkWaitForFences`/`vkWaitSemaphores` without corrupting Granite timelines or query pools:

```bash
git -C Granite apply ../patches/granite_submit_result.patch
cmake -B build -DPYROWAVE_GRANITE_SUBMIT_CHECKED=ON -DCMAKE_BUILD_TYPE=Release
```

---

## 4. Stage-Interleaved Multi-Stream Batching & GPU Joint RDO

In foveated stereo VR, four streams share one frame's network bitrate budget: left periphery, left inset, right periphery, and right inset. Encoding them independently hits two problems:

1. **Rigid per-stream byte walls** waste bandwidth whenever peripheries are dark/blurry or one eye is occluded, starving the foveated inset.
2. **Per-stream barriers and submissions** under-utilize wide GPUs across small coarse DWT levels and add host/driver submit overhead.

### API

```c
typedef struct pyrowave_batch_encode_stream
{
    pyrowave_encoder encoder;
    const pyrowave_gpu_sync_operation *acquire;
    const pyrowave_gpu_sync_operation *release;
    const pyrowave_gpu_buffers *buffers;
    size_t max_bitstream_size;
    int bucket_bias;
} pyrowave_batch_encode_stream;

pyrowave_result pyrowave_encoder_encode_gpu_batch(
    pyrowave_device device,
    const pyrowave_batch_encode_stream *streams,
    size_t stream_count,
    size_t total_bitstream_size,
    const uint32_t *joint_rdo_spirv,     // Pass NULL, 0 to use built-in shader
    size_t joint_rdo_spirv_bytes);
```

### How It Works

1. `Encoder::encode_batch()` interleaves all 1–4 streams stage-by-stage in **one Vulkan command buffer**:
   - Level-interleaved DWT (one barrier per decomposition level across all streams)
   - Quantize all streams → Analyze RDO (with joint LL `q = 0` lock when the total and per-stream caps fit LL) → Finalize histograms
   - **Joint RDO shader (`shaders/joint_rdo.comp`)**: single-invocation compute shader (precompiled into `shaders/joint_rdo_spv.hpp`, regenerated with `python3 shaders/compile_joint_rdo.py`). Binary-searches a single global distortion-per-word bucket threshold across all active streams' 128 cumulative buckets under per-stream `bucket_bias` (1.5 dB per bucket; `4 * delta_bpp` preserves inset priority on uniform scenes) and per-stream `max_bitstream_size` water-filling caps, splits the straddle bucket proportionally using exact 32-bit `umulExtended` division, and writes each stream's required word savings directly into its `consumed_payload` slot.
   - Stock `resolve_rate_control.comp` runs with `target_payload_size = 0`, executing the joint allocation on the GPU with **zero CPU readback stall**, followed by block packing and batched staging copies under a single shared GPU fence.
2. `pyrowave_joint_rdo.hpp` / `pyrowave_joint_rdo.cpp` provide the bit-for-bit C++14 reference solver (`PyroWave::solve_joint_rdo()`) and bucket-bias/cap planner (`PyroWave::plan_joint_rdo()`).

### Measured Quality & Speed (RTX 4090, 4-Stream Foveated Stereo @ 1,214,208 B Cap, Bias +5)

Streams: 2× periphery `1248×1008` 4:2:0 + 2× inset `1408×1136` 4:4:4.

| Scenario | Independent Per-Stream RDO | GPU Joint 4-Stream RDO | Delta |
|---|---|---|---|
| Dark peripheries + detailed insets | `905,824 B` used (308 KB wasted), insets `31.55 dB` | **`1,214,008 B` (`99.98%` fill), insets `35.52 dB`** (periph `72.22 dB`) | **+3.97 dB** on insets |
| Asymmetric L/R insets | Right inset `449,832 B`, `31.55 dB` | Right inset **`899,564 B`, `43.62 dB`** (left `72.44 dB`) | **+12.07 dB** on busy eye |
| Uniform detail | Insets `31.55 dB` | Insets **`31.93 dB`**, L/R stereo matched to **`0.00 dB`** | **+0.38 dB**, symmetric stereo |
| 4-stream encode wall time (`n = 50`) | `1.388 ms` serial-in-1-CB / `0.885–0.897 ms` 4× independent | **`0.967–0.987 ms` p50** (`0.887–0.905 ms` GPU) | **~0.08 ms** overhead for full 4-stream joint RDO |
| GPU vs C++ reference parity | — | **`261 / 261` cases, `0` mismatches** | Bit-exact |

---

## 5 & 6. Apple Silicon Metal Parser & Batched Multi-Stream Decode

When decoding 4 foveated VR streams at 90–100 Hz on Apple Silicon (M-series Mac / Apple Vision Pro):

- **Hardened & SWAR-accelerated parser (`metal/pyrowave_bitstream.cpp`)**:
  - `validate_coded_block()` verifies every coded 32×32 block's `CodeWords`, `QScale`, magnitude bitplanes, and sign byte counts before the Metal dequant shader reads the payload.
  - Uses fast paths for empty (`code == 0`), 0/1-plane (`q_bits == 0 && (code & 0xAAAA) == 0`), and a branch-free little-endian SWAR loop (`q_bits <= 5` with an 8-byte lookahead bounds guard), compiled with `-O3` (`GCC_OPTIMIZATION_LEVEL = 3` in Xcode Release builds).
  - Replaces cast-dereferences with `memcpy` for unaligned network buffers, rejects `payload_words < 2` before duplicate short-circuiting, defers `payload_data_cpu` allocation until first packet insertion, clears offsets via `memset(0xFF)`, and routes diagnostics through the owning device callback.
- **Zero-copy standalone frame parser (`pyrowave_frame_parser_*`)**:
  - Parses and validates a complete single-frame access unit directly into caller-owned `offsets_out` indexing the raw bitstream buffer—no payload copy and no `pyrowave_decoder` lock required, enabling parallel per-stream CPU parsing on worker threads as frames arrive.
- **Single-encoder batched GPU decode (`pyrowave_decoder_decode_gpu_batch`)**:
  - Encodes dequant for all streams, then runs level-interleaved iDWT (`DecompositionLevels` texture barriers total) inside **one concurrent `MTLComputeCommandEncoder`**, eliminating per-stream and dequant→iDWT encoder boundaries and zeroing the 16-byte payload tail padding.

### Measured Apple Silicon Decode Speed

| Measurement | Before (Upstream Serial / Per-Stream) | After (`pyrowave-vr` SWAR + Pre-Parse + 1-Encoder Batch) | Speedup |
|---|---|---|---|
| Mac M5 CPU parse (`1.48 MB` 4-stream frame) | `2.290 ms` (`-Os`) | **`0.265–0.281 ms`** (`-O3`) | **8.1–8.6× faster** |
| Mac M5 upload + batched encode | — | **`0.059 ms`** | Single-copy + 1 encoder |
| Vision Pro M5 full 4-stream `decodeMs` | `7.2–11.7 ms` p50 / `8.6–13.4 ms` p95 (`3504×2800`/eye, `1.48 MB/f`) | **`2.5–3.2 ms` p50 / `2.7–5.0 ms` p95** (`4192×3360`/eye, `2.13 MB/f`) | **3.6× faster** on 43% larger frames |

---

## 7. Metal FP32 Low-Frequency Wavelet Pyramid Split

Upstream Metal's default `precision == 1` stored all 5 decomposition levels in a single `MTLPixelFormatR16Float` texture array and ran FP16-storage threadgroup DWT/iDWT on every level, whereas the Vulkan backend already split coarse levels `>= WaveletFP16Levels` (`2`) into `R32Float` to protect DC/LL precision.

- `WaveletPyramid` (`metal/pyrowave_common.hpp`, `metal/pyrowave_common.mm`) now allocates fine levels `0..1` in `R16Float` (`texture`) and coarse levels `2..4` in `R32Float` (`low_res_texture`), matching Vulkan's `WaveletFP16Levels = 2`.
- Coarse levels `>= WaveletFP16Levels` dispatch FP32-threadgroup `idwt_low_res_pipeline` (decode) and `dwt_low_res_pipeline` (encode) compiled from `idwt_msl_source` / `dwt_msl_source` (`DCShift = false`).
- **Measured on Apple M5 (`PyroWaveMetal` + `pyrowave-metal-vr-test`):**
  - Peak 16-bit error vs full FP32 (`precision == 2`) dropped **`64 → 34` (−47%)** on an RTX 4090 `4:2:0` bitstream and **`51 → 36` (−29%)** on a synthetic near-black LL scene.
  - 4-stream GPU decode dropped from **`1.335 ms` p50** (upstream all-`R16Float`) to **`1.078 ms` p50** (vs `1.893 ms` full FP32).

---

## 8. Spatial RDO Skip-Box Quantization for Occluded VR Regions

In foveated stereo VR, the opaque center of each eye's foveated inset completely occludes a large interior rectangle of the lower-resolution periphery stream. Quantizing high-frequency detail inside that hidden rectangle wastes periphery bits that joint RDO can otherwise spend on visible periphery edges and foveated insets.

### API

```c
typedef struct pyrowave_skip_box_8x8
{
    int32_t min_x;
    int32_t min_y;
    int32_t max_x;
    int32_t max_y;
} pyrowave_skip_box_8x8;

// Computes the tightest zero-leakage 8x8 band-block skip box at decomposition `level` (0..2)
// whose CDF 9/7 inverse-synthesis footprint stays strictly inside [pixel_min_x, pixel_max_x)
// x [pixel_min_y, pixel_max_y). Conservative for both 4:4:4 and 4:2:0 chroma.
void pyrowave_compute_skip_box_8x8(uint32_t pixel_min_x, uint32_t pixel_min_y,
                                   uint32_t pixel_max_x, uint32_t pixel_max_y,
                                   int level, pyrowave_skip_box_8x8 *out_box);

// Sets per-level 8x8 band-block skip rectangles on `encoder`. Pass NULL / 0 to disable.
// Coarser levels (including the LL base band) are never skipped.
void pyrowave_encoder_set_skip_boxes(pyrowave_encoder encoder,
                                     const pyrowave_skip_box_8x8 *boxes,
                                     size_t count);
```

### How It Works

- `pyrowave_compute_skip_box_8x8()` (and C++ `PyroWave::compute_skip_box_8x8()`) insets the caller's occluded pixel rectangle by the exact CDF 9/7 inverse-synthesis support apron (`apron_lo = (3 << (level + 1)) - 3`, `apron_hi = (3 << (level + 1)) - 2`) across `span = 16 << level` pixels per 8×8 band block on levels `0..2`.
- When any stream has an active skip box, `Encoder` automatically compiles and binds the embedded `shaders/wavelet_quant_skip.comp` (`shaders/wavelet_quant_skip_spv.hpp`, regenerated with `python3 shaders/compile_wavelet_quant_skip.py`), emitting empty 0-word metadata/stats for blocks inside `skip_box_8x8` without sampling texture memory. Streams without skip boxes continue using the stock `wavelet_quant` shader with zero overhead.
- Coarser levels (`>= 3`, including the LL base band) stay unskipped so dark floors and low-frequency continuity remain intact. Note: disable skipping on frames that may be reprojected/warped behind the inset (e.g., optical-flow frame generation on the headset).

### Measured Impact (RTX 4090)

| Check | Baseline | With Spatial Skip-Box | Delta |
|---|---|---|---|
| Zero-leakage 4:2:0 periphery `1248×1008` (32 bpp) | `1,085,952 B` | **`988,320 B` (`maxOutsideY = 0`, `maxOutsideC = 0`)** | **−9.0% bytes**, exact zero leakage |
| Zero-leakage 4:4:4 periphery `1008×816` (32 bpp) | `1,023,596 B` | **`940,488 B` (`maxOutsideY = 0`, `maxOutsideC = 0`)** | **−8.1% bytes**, exact zero leakage |
| 4-stream 30 px/° joint RDO (`1,214,208 B` cap) — visible periphery | `25.73 / 25.67 dB` | **`26.16 / 26.12 dB`** | **+0.43 / +0.45 dB** |
| 4-stream 30 px/° joint RDO (`1,214,208 B` cap) — 4:4:4 fovea insets | `31.93 / 31.93 dB` | **`32.13 / 32.13 dB`** (+9.5 KB/inset) | **+0.20 dB** on both insets |

---

## Building & Testing

### Vulkan / C++ Encoder & Decoder

```bash
bash checkout_granite.sh
# Optional: apply patches/granite_submit_result.patch and pass -DPYROWAVE_GRANITE_SUBMIT_CHECKED=ON
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/pyrowave-joint-rdo-test
```

Regenerate and verify the embedded SPIR-V headers (requires `glslangValidator`, `spirv-opt`, `spirv-val`):

```bash
python3 shaders/compile_joint_rdo.py --check
python3 shaders/compile_wavelet_quant_skip.py --check
```

### Apple Silicon Metal Library & Tests (macOS)

```bash
cmake -S metal -B build-metal -DCMAKE_BUILD_TYPE=Release
cmake --build build-metal -j
./build-metal/pyrowave-metal-vr-test
```

> **Note for SwiftPM / Xcode integrators:** Compile `metal/pyrowave_bitstream.cpp` with `-O3` in Release builds. Xcode's default `-Os` prevents unrolling and vectorizing the SWAR coded-block validator and is ~4× slower on high-bitrate VR streams.
