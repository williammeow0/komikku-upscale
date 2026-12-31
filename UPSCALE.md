# Komikku Upscale — On-Device AI Manga Super-Resolution Fork

> Forked from [komikku-app/komikku](https://github.com/komikku-app/komikku) (`app.komikku.upscale`, can be installed side-by-side with upstream Komikku).

**Komikku Upscale** adds a complete, low-latency, storage-friendly on-device AI super-resolution pipeline tailored for high-DPI Android tablets and phones, featuring **Qualcomm Hexagon HTP NPU acceleration**, **NCNN Vulkan GPU compute**, **17-pass GLES3 Anime4K CNN**, and an **Aidoku-inspired single-page lookahead architecture**.

---

## Highlights / 核心特性

- **Universal Multi-Vendor Hardware Routing (All Android Phones & Tablets)**
  - **Qualcomm Snapdragon (`arm64-v8a`)**: Runs `Real-ESRGAN Anime 2x` directly on Snapdragon Hexagon HTP (`V68 / V69 / V73 / V75 / V79 / V81`) via ONNX Runtime QNN Execution Provider (`W8A16` / `FP16`, cached context binaries, zero-copy C++ ARM NEON tile packing).
  - **MediaTek Dimensity / Google Tensor / Samsung Exynos (`arm64-v8a`, Android 9+)**: Automatically probes **Android NNAPI NPU** (FP16, CPU disabled) with a built-in validity & latency check, seamlessly falling back to **NCNN Vulkan GPU** if the vendor NNAPI driver is slower or unsupported.
  - **All Vulkan GPUs (Adreno / Mali / Immortalis / Xclipse / Maleoon / PowerVR)**: Automatically selects safe FP16/FP32 precision and fused/staged pipelines per GPU vendor to prevent artifacts or driver crashes, with automatic **FP32 Vulkan → NCNN multi-threaded CPU** fallback.
  - **Multi-ABI & Memory Adaptation**: Builds `arm64-v8a`, `armeabi-v7a`, `x86_64`, and `universal` APKs; automatically scales tile sizes (`256 / 192 / 128`) and pixel budgets to device RAM to prevent OOM on 4–6 GB devices.
- **Multiple Built-In Engines + Custom Model Import**
  - **Real-ESRGAN Anime 2x (Hexagon NPU)** — Print-grade halftone screentone & fine ink line reconstruction at ~1 s/page on Snapdragon NPU.
  - **Real-ESRGAN Anime 2x (Vulkan GPU)** — Universal Vulkan FP16 compute fallback.
  - **Anime4K CNN 2x (GLES3)** — Genuine 17-pass `Restore_CNN_M` + `Upscale_CNN_x2_M` GLSL CNN running in **~130–200 ms** per page.
  - **Real-CUGAN Pro 2x** — Conservative / No-Denoise / Denoise3x variants with periodic halftone texture guard.
  - **External Custom NCNN Models** — Drop any `.param` + `.bin` pair into `Android/data/<package>/files/upscale_models/` and rescan directly in Reader Settings.
- **Aidoku-Inspired Single-Page Cache & Multi-Screen Lookahead**
  - Upscales individual pages and stitches double-page spreads on the fly, sharing cache seamlessly between single-page and double-page modes.
  - Ordered R2L / L2R lookahead queue pre-upscales upcoming screens (`2 / 4 / 6 / 8` screens) in the background; turning to a page already being pre-upscaled promotes the in-flight job instead of restarting from 0%.
  - Instant preemption on model switch or rapid page skipping, plus touch-aware GPU/NPU yielding for smooth 120 Hz scrolling.
- **Monochrome Guard for B&W Manga**
  - Detects neutral B&W manga scans (tolerating light JPEG chroma noise) and enforces pure neutral grayscale output with zero magenta/green tint, while preserving full RGB on color covers, panels, and accents.
- **Zero Storage Bloat Cache Policy**
  - Defaults to **session-only mode** (64 MB sliding window, automatically cleared when exiting the reader, JPEG quality 85), with optional `100 MB` / `256 MB` persistent cache caps.

---

## Real-Device Benchmarks / 真机实测数据

Measured on **Xiaomi Pad 7** (Snapdragon 7+ Gen 3 / `SM7675`, Hexagon HTP V73 + Adreno 732, `2136×3200` display), full manga page `1114×1600 → 2228×3200` (35 tiles):

| Engine / Model | Per Single Page | Double-Page Spread | Notes |
| :--- | :--- | :--- | :--- |
| **Real-ESRGAN Anime 2x (Hexagon NPU · W8A16 + C++ NEON)** | **0.87 – 0.96 s** (`htp_infer ~770 ms`) | **~1.8 s** | 100% Hexagon HTP NPU, zero CPU fallback, `246 ms` cached context cold load, print-grade neutral B&W screentones |
| **Real-ESRGAN Anime 2x (Adreno Vulkan GPU)** | ~3.5 – 3.9 s | ~7.2 s | Universal fallback for all Vulkan devices |
| **Anime4K CNN 2x (17-pass GLES3)** | **~0.13 s** | **~0.20 s** | Instant zero-wait sharpening |

---

## Building from Source / 从源码编译

### Prerequisites
- **JDK 21**
- **Android SDK** with **NDK r29+** and **CMake 3.22+**
- **NCNN Android Vulkan SDK** (download `ncnn-*-android-vulkan.zip` from [Tencent/ncnn Releases](https://github.com/Tencent/ncnn/releases))

### Configure `NCNN_SDK_DIR`
Use any of the following methods:
1. Environment variable: `NCNN_SDK_DIR=/path/to/ncnn-android-vulkan`
2. `local.properties`: `ncnn.sdk.dir=/path/to/ncnn-android-vulkan`
3. Gradle property: `-PncnnSdkDir=/path/to/ncnn-android-vulkan`

### Build APK
```bash
# Preview build (arm64-v8a + armeabi-v7a + x86_64 + universal, installs side-by-side as app.komikku.upscale.beta)
./gradlew :app:assemblePreview

# Release build (all ABIs + universal)
./gradlew :app:assembleRelease
```

### Re-Exporting QNN ONNX Models (Optional)
```bash
pip install numpy onnx onnxruntime pillow
python scripts/export_realesrgan_qnn.py --calib-dir /path/to/sample_manga_pages
```

---

## Credits & Licenses / 开源致谢

- **[Komikku](https://github.com/komikku-app/komikku)** — Apache License 2.0 (upstream base)
- **[Aidoku](https://github.com/Aidoku/Aidoku)** — Inspiration for single-page upscaling & anti-bloat caching design
- **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** — BSD 3-Clause License (`realesr-animevideov3` weights)
- **[Real-CUGAN](https://github.com/bilibili/ailab/tree/main/Real-CUGAN)** — MIT License
- **[Anime4K](https://github.com/bloc97/Anime4K)** — MIT License (GLSL CNN shaders)
- **[ncnn](https://github.com/Tencent/ncnn)** — BSD 3-Clause License
- **[ONNX Runtime](https://github.com/microsoft/onnxruntime)** — MIT License (with Qualcomm QNN Execution Provider)
