#include "anime4k.h"
#include "monochrome_guard.h"
#include "openmp_runtime.h"
#include "periodic_texture_guard.h"
#include "waifu2x.h"

#include <android/bitmap.h>
#include <android/log.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstring>
#include <jni.h>
#include <mutex>
#include <string>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define TAG "KomikkuUpscaleJNI"
#define LOGD(...) __android_log_print(ANDROID_LOG_DEBUG, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

static Waifu2x *g_waifu2x = nullptr;
static Anime4K *g_anime4k = nullptr;
static std::mutex g_lock;
static std::atomic<int> g_progress{0};
static std::atomic<int> g_ui_busy{0};
static std::atomic<bool> g_abort{false};
static bool g_realcugan_pro = false;
static std::string g_active_backend = "未初始化";

namespace {

std::string to_lower_ascii(const char *s) {
  std::string out;
  if (!s) return out;
  for (const unsigned char *p = reinterpret_cast<const unsigned char *>(s); *p; ++p) {
    out.push_back(static_cast<char>(std::tolower(*p)));
  }
  return out;
}

struct VulkanDevicePlan {
  int gpuid = -1;
  int precision_mode = 1;       // 0 = FP16, 1 = FP32
  bool fp16_arithmetic = false;
  bool allow_fused_pipeline = true;
  bool is_snapdragon = false;
  std::string device_name = "CPU";
  std::string vendor_label = "CPU";
};

bool is_software_or_virtual_gpu(const ncnn::GpuInfo &info, const std::string &lower_name) {
  const int dev_type = info.type();
  if (dev_type == 2 || dev_type == 3) return true;
  return lower_name.find("swiftshader") != std::string::npos ||
         lower_name.find("llvmpipe") != std::string::npos ||
         lower_name.find("lavapipe") != std::string::npos ||
         lower_name.find("virgl") != std::string::npos ||
         lower_name.find("emulator") != std::string::npos;
}

bool is_modern_mali_for_fp16_arith(const std::string &lower_name) {
  if (lower_name.find("immortalis") != std::string::npos) return true;
  static const char *kModernMali[] = {
      "mali-g77", "mali-g78", "mali-g510", "mali-g610", "mali-g615",
      "mali-g620", "mali-g710", "mali-g715", "mali-g720", "mali-g725",
  };
  for (const char *tag : kModernMali) {
    if (lower_name.find(tag) != std::string::npos) return true;
  }
  return false;
}

VulkanDevicePlan probe_vulkan_device_plan() {
  VulkanDevicePlan plan;
  ncnn::create_gpu_instance();
  const int gpu_count = ncnn::get_gpu_count();
  if (gpu_count <= 0) {
    return plan;
  }

  int chosen_idx = -1;
  const int default_idx = ncnn::get_default_gpu_index();
  if (default_idx >= 0 && default_idx < gpu_count) {
    const ncnn::GpuInfo &def_info = ncnn::get_gpu_info(default_idx);
    if (!is_software_or_virtual_gpu(def_info, to_lower_ascii(def_info.device_name()))) {
      chosen_idx = default_idx;
    }
  }
  if (chosen_idx < 0) {
    for (int i = 0; i < gpu_count; ++i) {
      const ncnn::GpuInfo &info = ncnn::get_gpu_info(i);
      if (!is_software_or_virtual_gpu(info, to_lower_ascii(info.device_name()))) {
        chosen_idx = i;
        break;
      }
    }
  }

  if (chosen_idx < 0) {
    LOGD("Only software/virtual Vulkan GPU detected; preferring NCNN CPU fallback");
    return plan;
  }

  const ncnn::GpuInfo &info = ncnn::get_gpu_info(chosen_idx);
  const std::string raw_name = info.device_name() ? info.device_name() : "Vulkan GPU";
  const std::string lower_name = to_lower_ascii(raw_name.c_str());
  const uint32_t vendor_id = info.vendor_id();
  const bool fp16_storage_ok = info.support_fp16_storage() && info.support_fp16_packed();
  const bool fp16_arith_ok = info.support_fp16_arithmetic();

  plan.gpuid = chosen_idx;
  plan.device_name = raw_name;

  if (vendor_id == 0x5143 || lower_name.find("adreno") != std::string::npos) {
    plan.vendor_label = "Qualcomm Adreno";
    plan.is_snapdragon = true;
    plan.precision_mode = fp16_storage_ok ? 0 : 1;
    plan.fp16_arithmetic = fp16_storage_ok && fp16_arith_ok;
    plan.allow_fused_pipeline = true;
  } else if (vendor_id == 0x13B5 || lower_name.find("mali") != std::string::npos ||
             lower_name.find("immortalis") != std::string::npos) {
    plan.vendor_label = lower_name.find("immortalis") != std::string::npos
                            ? "ARM Immortalis"
                            : "ARM Mali";
    plan.precision_mode = fp16_storage_ok ? 0 : 1;
    plan.fp16_arithmetic =
        fp16_storage_ok && fp16_arith_ok && is_modern_mali_for_fp16_arith(lower_name);
    plan.allow_fused_pipeline = true;
  } else if (vendor_id == 0x1002 || lower_name.find("xclipse") != std::string::npos ||
             lower_name.find("radeon") != std::string::npos) {
    plan.vendor_label = "Samsung Xclipse / AMD";
    plan.precision_mode = fp16_storage_ok ? 0 : 1;
    plan.fp16_arithmetic = fp16_storage_ok && fp16_arith_ok;
    plan.allow_fused_pipeline = true;
  } else if (lower_name.find("maleoon") != std::string::npos) {
    plan.vendor_label = "Huawei Maleoon";
    plan.precision_mode = fp16_storage_ok ? 0 : 1;
    // Conservative FP16 arithmetic off for Maleoon to prevent driver artifacts
    plan.fp16_arithmetic = false;
    plan.allow_fused_pipeline = true;
  } else if (vendor_id == 0x1010 || lower_name.find("powervr") != std::string::npos ||
             lower_name.find("rogue") != std::string::npos ||
             lower_name.find("bxs") != std::string::npos ||
             lower_name.find("dxt") != std::string::npos) {
    plan.vendor_label = "Imagination PowerVR";
    // PowerVR Vulkan drivers frequently miscompile FP16 compute/fused pipelines; use safe FP32
    plan.precision_mode = 1;
    plan.fp16_arithmetic = false;
    plan.allow_fused_pipeline = false;
  } else {
    plan.vendor_label = "Vulkan GPU";
    plan.precision_mode = fp16_storage_ok ? 0 : 1;
    plan.fp16_arithmetic = false;
    plan.allow_fused_pipeline = true;
  }

  return plan;
}

void force_monochrome_output(unsigned char *rgba, int width, int height,
                             int stride) {
  if (!rgba || width <= 0 || height <= 0 || stride < width * 4) return;
  for (int y = 0; y < height; ++y) {
    unsigned char *row = rgba + static_cast<size_t>(y) * stride;
    int x = 0;
#if defined(__ARM_NEON)
    for (; x + 8 <= width; x += 8) {
      uint8x8x4_t pixels = vld4_u8(row + static_cast<size_t>(x) * 4);
      uint16x8_t luma = vmull_u8(pixels.val[0], vdup_n_u8(77));
      luma = vmlal_u8(luma, pixels.val[1], vdup_n_u8(150));
      luma = vmlal_u8(luma, pixels.val[2], vdup_n_u8(29));
      luma = vaddq_u16(luma, vdupq_n_u16(128));
      const uint8x8_t gray = vshrn_n_u16(luma, 8);
      pixels.val[0] = gray;
      pixels.val[1] = gray;
      pixels.val[2] = gray;
      vst4_u8(row + static_cast<size_t>(x) * 4, pixels);
    }
#endif
    for (; x < width; ++x) {
      unsigned char *pixel = row + static_cast<size_t>(x) * 4;
      const unsigned char luma = static_cast<unsigned char>(
          (77 * pixel[0] + 150 * pixel[1] + 29 * pixel[2] + 128) >> 8);
      pixel[0] = luma;
      pixel[1] = luma;
      pixel[2] = luma;
    }
  }
}

jobject create_argb8888_bitmap(JNIEnv *env, int w, int h) {
  jclass bitmapClass = env->FindClass("android/graphics/Bitmap");
  jmethodID createBitmap = env->GetStaticMethodID(
      bitmapClass, "createBitmap",
      "(IILandroid/graphics/Bitmap$Config;)Landroid/graphics/Bitmap;");
  jclass configClass = env->FindClass("android/graphics/Bitmap$Config");
  jfieldID configField = env->GetStaticFieldID(
      configClass, "ARGB_8888", "Landroid/graphics/Bitmap$Config;");
  jobject config = env->GetStaticObjectField(configClass, configField);
  jobject out = env->CallStaticObjectMethod(bitmapClass, createBitmap, w, h, config);
  env->DeleteLocalRef(config);
  env->DeleteLocalRef(configClass);
  env->DeleteLocalRef(bitmapClass);
  return out;
}

}  // namespace

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *, void *) {
  configure_android_openmp();
  LOGD("KomikkuUpscaleJNI loaded; OpenMP affinity safe mode enabled");
  return JNI_VERSION_1_6;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_eu_kanade_tachiyomi_util_upscale_UpscaleNative_nativeInitNcnn(
    JNIEnv *env, jobject, jstring param_path, jstring bin_path, jint scale,
    jint prepadding, jboolean is_realcugan_pro, jint tile_size,
    jint tile_sleep_ms) {
  g_abort.store(true);
  std::lock_guard<std::mutex> lock(g_lock);
  g_abort.store(false);
  g_realcugan_pro = (is_realcugan_pro == JNI_TRUE);

  // Free GLES3 Anime4K context when switching to Vulkan NCNN to save GPU memory
  if (g_anime4k) {
    delete g_anime4k;
    g_anime4k = nullptr;
  }

  ncnn::create_gpu_instance();

  if (g_waifu2x) {
    delete g_waifu2x;
    g_waifu2x = nullptr;
  }

  const char *p_str = env->GetStringUTFChars(param_path, nullptr);
  const char *b_str = env->GetStringUTFChars(bin_path, nullptr);
  std::string p_path(p_str);
  std::string b_path(b_str);
  env->ReleaseStringUTFChars(param_path, p_str);
  env->ReleaseStringUTFChars(bin_path, b_str);

  const VulkanDevicePlan plan = probe_vulkan_device_plan();
  const int req_tile = tile_size > 0 ? static_cast<int>(tile_size) : 256;
  const int req_sleep = std::max(0, static_cast<int>(tile_sleep_ms));

  auto try_load = [&](int gpuid, int precision_mode, bool fp16_arith,
                      bool allow_fused, int effective_tile) -> bool {
    auto *candidate = new Waifu2x(gpuid, false, 0, precision_mode, fp16_arith);
    candidate->scale = static_cast<int>(scale);
    candidate->prepadding = static_cast<int>(prepadding);
    candidate->tilesize = effective_tile;
    candidate->tile_sleep_ms = req_sleep;
    candidate->is_snapdragon = plan.is_snapdragon;
    candidate->allow_fused_pipeline = allow_fused;
    candidate->progress_ptr = &g_progress;
    candidate->ui_busy_ptr = &g_ui_busy;
    candidate->should_abort_ptr = &g_abort;
    g_progress.store(0);
    if (candidate->load(p_path, b_path) == 0) {
      g_waifu2x = candidate;
      return true;
    }
    delete candidate;
    return false;
  };

  bool loaded = false;
  std::string mode_tag;

  if (plan.gpuid >= 0) {
    // Tier 1: Device-tuned Vulkan GPU configuration
    loaded = try_load(plan.gpuid, plan.precision_mode, plan.fp16_arithmetic,
                      plan.allow_fused_pipeline, req_tile);
    if (loaded) {
      mode_tag = g_waifu2x->is_fp16_active() ? "FP16" : "FP32";
    } else if (plan.precision_mode == 0 || plan.allow_fused_pipeline) {
      // Tier 2: Safe FP32 Vulkan without fused shader (recovers buggy GPU drivers)
      LOGD("Primary Vulkan config failed on %s; retrying safe FP32 Vulkan",
           plan.device_name.c_str());
      loaded = try_load(plan.gpuid, 1, false, false, std::min(req_tile, 192));
      if (loaded) {
        mode_tag = "FP32 安全模式";
      }
    }
  }

  if (!loaded) {
    // Tier 3: Universal NCNN CPU fallback (works on all Android phones/emulators)
    LOGD("Vulkan unavailable or failed; falling back to NCNN CPU");
    loaded = try_load(-1, 1, false, false, std::min(req_tile, 128));
    if (loaded) {
      g_active_backend = "NCNN CPU (" + std::to_string(g_waifu2x->num_threads) + " 线程)";
    }
  } else {
    g_active_backend = "Vulkan GPU · " + plan.device_name + " (" + mode_tag + ")";
  }

  if (!loaded || !g_waifu2x) {
    LOGE("Failed to load NCNN model on both Vulkan and CPU: %s / %s",
         p_path.c_str(), b_path.c_str());
    g_active_backend = "加载失败";
    return JNI_FALSE;
  }

  LOGD("Loaded NCNN model: %s (backend=%s, scale=%d, prepadding=%d, tilesize=%d, gpu_pipeline=%d)",
       p_path.c_str(), g_active_backend.c_str(), g_waifu2x->scale,
       g_waifu2x->prepadding, g_waifu2x->tilesize,
       g_waifu2x->has_gpu_pipeline() ? 1 : 0);
  return JNI_TRUE;
}

extern "C" JNIEXPORT jobject JNICALL
Java_eu_kanade_tachiyomi_util_upscale_UpscaleNative_nativeProcessNcnn(
    JNIEnv *env, jobject, jobject bitmap) {
  int ret = -1;
  jobject outBitmap = nullptr;
  {
    std::unique_lock<std::mutex> lock(g_lock);
    if (!g_waifu2x || g_abort.load()) return nullptr;

    AndroidBitmapInfo info{};
    if (AndroidBitmap_getInfo(env, bitmap, &info) < 0) return nullptr;
    if (info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) return nullptr;

    void *pixels = nullptr;
    if (AndroidBitmap_lockPixels(env, bitmap, &pixels) < 0) return nullptr;

    const int w = static_cast<int>(info.width);
    const int h = static_cast<int>(info.height);
    const int stride = static_cast<int>(info.stride);

    ncnn::Mat packed_input(w, h, static_cast<size_t>(4u), 1);
    if (packed_input.empty()) {
      AndroidBitmap_unlockPixels(env, bitmap);
      return nullptr;
    }
    for (int y = 0; y < h; ++y) {
      memcpy(static_cast<unsigned char *>(packed_input.data) + static_cast<size_t>(y) * w * 4,
             static_cast<const unsigned char *>(pixels) + static_cast<size_t>(y) * stride,
             static_cast<size_t>(w) * 4);
    }
    AndroidBitmap_unlockPixels(env, bitmap);

    const bool is_monochrome_input = monochrome_guard::is_neutral_rgba(
        static_cast<const unsigned char *>(packed_input.data), w, h);
    periodic_texture_guard::Analysis texture_analysis(
        static_cast<const unsigned char *>(packed_input.data), w, h, w * 4,
        g_realcugan_pro && is_monochrome_input);

    const int out_w = w * g_waifu2x->scale;
    const int out_h = h * g_waifu2x->scale;
    outBitmap = create_argb8888_bitmap(env, out_w, out_h);
    if (!outBitmap) return nullptr;

    void *outPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, outBitmap, &outPixels) == 0) {
      AndroidBitmapInfo outInfo{};
      AndroidBitmap_getInfo(env, outBitmap, &outInfo);

      bool input_has_alpha =
          (info.flags & ANDROID_BITMAP_FLAGS_ALPHA_MASK) != ANDROID_BITMAP_FLAGS_ALPHA_OPAQUE;
      if (input_has_alpha) {
        input_has_alpha = false;
        const unsigned char *p = static_cast<const unsigned char *>(packed_input.data);
        for (int i = 0; i < w * h; ++i) {
          if (p[i * 4 + 3] != 255) {
            input_has_alpha = true;
            break;
          }
        }
      }

      const auto t0 = std::chrono::steady_clock::now();
      g_progress.store(0);
      const auto &plan = texture_analysis.plan(g_waifu2x->tilesize);
      if (!g_abort.load() && !plan.any_risky && g_waifu2x->has_gpu_pipeline()) {
        ret = g_waifu2x->process_gpu(packed_input, outPixels, outInfo.stride,
                                     input_has_alpha, &g_progress);
      }
      if (ret != 0 && !g_abort.load()) {
        ncnn::Mat in = ncnn::Mat::from_pixels(
            static_cast<const unsigned char *>(packed_input.data),
            ncnn::Mat::PIXEL_RGBA, w, h);
        ret = g_waifu2x->process(in, outPixels, outInfo.stride,
                                 input_has_alpha, lock, plan, &g_progress);
      }
      if (ret == 0 && is_monochrome_input) {
        force_monochrome_output(static_cast<unsigned char *>(outPixels),
                                outInfo.width, outInfo.height, outInfo.stride);
      }
      const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
      LOGD("NCNN upscale %dx%d -> %dx%d ret=%d in %lld ms", w, h, out_w, out_h,
           ret, static_cast<long long>(ms));
      AndroidBitmap_unlockPixels(env, outBitmap);
    }
  }

  if (ret != 0 || !outBitmap) {
    if (outBitmap) {
      jclass cls = env->GetObjectClass(outBitmap);
      env->CallVoidMethod(outBitmap, env->GetMethodID(cls, "recycle", "()V"));
      env->DeleteLocalRef(cls);
    }
    return nullptr;
  }
  return outBitmap;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_eu_kanade_tachiyomi_util_upscale_UpscaleNative_nativeInitAnime4K(
    JNIEnv *env, jobject, jobjectArray shader_paths) {
  g_abort.store(true);
  std::lock_guard<std::mutex> lock(g_lock);
  g_abort.store(false);

  // Free NCNN model when switching to Anime4K CNN to save GPU memory
  if (g_waifu2x) {
    delete g_waifu2x;
    g_waifu2x = nullptr;
  }
  if (g_anime4k) {
    delete g_anime4k;
    g_anime4k = nullptr;
  }

  std::vector<std::string> paths;
  if (shader_paths) {
    const jsize count = env->GetArrayLength(shader_paths);
    paths.reserve(static_cast<size_t>(count));
    for (jsize i = 0; i < count; ++i) {
      auto jstr = static_cast<jstring>(env->GetObjectArrayElement(shader_paths, i));
      if (jstr) {
        const char *cstr = env->GetStringUTFChars(jstr, nullptr);
        if (cstr) {
          paths.emplace_back(cstr);
          env->ReleaseStringUTFChars(jstr, cstr);
        }
        env->DeleteLocalRef(jstr);
      }
    }
  }

  g_anime4k = new Anime4K();
  if (!g_anime4k->init(paths)) {
    delete g_anime4k;
    g_anime4k = nullptr;
    return JNI_FALSE;
  }
  g_active_backend = "GLES3 GPU · Anime4K CNN";
  return JNI_TRUE;
}

extern "C" JNIEXPORT jobject JNICALL
Java_eu_kanade_tachiyomi_util_upscale_UpscaleNative_nativeProcessAnime4K(
    JNIEnv *env, jobject, jobject bitmap) {
  std::lock_guard<std::mutex> lock(g_lock);
  if (!g_anime4k || g_abort.load()) return nullptr;

  AndroidBitmapInfo info{};
  if (AndroidBitmap_getInfo(env, bitmap, &info) < 0) return nullptr;
  if (info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) return nullptr;

  int out_w = 0, out_h = 0;
  g_anime4k->get_output_size(static_cast<int>(info.width),
                             static_cast<int>(info.height), out_w, out_h);
  if (out_w <= 0 || out_h <= 0) return nullptr;

  jobject outBitmap = create_argb8888_bitmap(env, out_w, out_h);
  if (!outBitmap) return nullptr;

  void *pixels = nullptr;
  void *outPixels = nullptr;
  if (AndroidBitmap_lockPixels(env, bitmap, &pixels) != 0) return nullptr;
  if (AndroidBitmap_lockPixels(env, outBitmap, &outPixels) != 0) {
    AndroidBitmap_unlockPixels(env, bitmap);
    return nullptr;
  }

  const auto t0 = std::chrono::steady_clock::now();
  int actual_w = 0, actual_h = 0;
  const bool ok = g_anime4k->process(
      static_cast<int>(info.width), static_cast<int>(info.height),
      static_cast<unsigned char *>(pixels), actual_w, actual_h,
      static_cast<unsigned char *>(outPixels), &g_abort);
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
  LOGD("Anime4K CNN upscale %ux%u -> %dx%d ok=%d in %lld ms", info.width, info.height,
       actual_w, actual_h, ok ? 1 : 0, static_cast<long long>(ms));

  AndroidBitmap_unlockPixels(env, bitmap);
  AndroidBitmap_unlockPixels(env, outBitmap);
  if (!ok) {
    jclass cls = env->GetObjectClass(outBitmap);
    env->CallVoidMethod(outBitmap, env->GetMethodID(cls, "recycle", "()V"));
    env->DeleteLocalRef(cls);
    return nullptr;
  }
  return outBitmap;
}

extern "C" JNIEXPORT void JNICALL
Java_eu_kanade_tachiyomi_util_upscale_UpscaleNative_nativeDestroy(JNIEnv *, jobject) {
  g_abort.store(true);
  std::lock_guard<std::mutex> lock(g_lock);
  if (g_waifu2x) {
    delete g_waifu2x;
    g_waifu2x = nullptr;
  }
  if (g_anime4k) {
    delete g_anime4k;
    g_anime4k = nullptr;
  }
  g_progress.store(0);
  g_realcugan_pro = false;
  g_abort.store(false);
}

extern "C" JNIEXPORT void JNICALL
Java_eu_kanade_tachiyomi_util_upscale_UpscaleNative_nativeAbort(JNIEnv *, jobject) {
  g_abort.store(true);
}

extern "C" JNIEXPORT void JNICALL
Java_eu_kanade_tachiyomi_util_upscale_UpscaleNative_nativeClearAbort(JNIEnv *, jobject) {
  std::lock_guard<std::mutex> lock(g_lock);
  g_abort.store(false);
}

extern "C" JNIEXPORT void JNICALL
Java_eu_kanade_tachiyomi_util_upscale_UpscaleNative_nativeSetUiBusy(
    JNIEnv *, jobject, jboolean busy) {
  g_ui_busy.store(busy == JNI_TRUE ? 1 : 0);
}

extern "C" JNIEXPORT jint JNICALL
Java_eu_kanade_tachiyomi_util_upscale_UpscaleNative_nativeGetProgress(
    JNIEnv *, jobject) {
  return g_progress.load();
}

extern "C" JNIEXPORT jstring JNICALL
Java_eu_kanade_tachiyomi_util_upscale_UpscaleNative_nativeGetGpuSummary(
    JNIEnv *env, jobject) {
  const VulkanDevicePlan plan = probe_vulkan_device_plan();
  std::string summary;
  if (plan.gpuid < 0) {
    summary = "无可用硬件 Vulkan GPU（将自动使用多线程 CPU / GLES3）";
  } else {
    const std::string mode = (plan.precision_mode == 0)
                                 ? (plan.fp16_arithmetic ? "FP16 全速" : "FP16 存储")
                                 : "FP32 安全模式";
    summary = plan.device_name + " (" + mode + ")";
  }
  return env->NewStringUTF(summary.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_eu_kanade_tachiyomi_util_upscale_UpscaleNative_nativeGetActiveBackend(
    JNIEnv *env, jobject) {
  std::lock_guard<std::mutex> lock(g_lock);
  return env->NewStringUTF(g_active_backend.c_str());
}

extern "C" JNIEXPORT jboolean JNICALL
Java_eu_kanade_tachiyomi_util_upscale_UpscaleNative_nativeIsMonochromeBitmap(
    JNIEnv *env, jobject, jobject bitmap) {
  if (!bitmap) return JNI_FALSE;
  AndroidBitmapInfo info{};
  if (AndroidBitmap_getInfo(env, bitmap, &info) < 0 ||
      info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
    return JNI_FALSE;
  }
  void *pixels = nullptr;
  if (AndroidBitmap_lockPixels(env, bitmap, &pixels) < 0) return JNI_FALSE;

  const int w = static_cast<int>(info.width);
  const int h = static_cast<int>(info.height);
  const int stride = static_cast<int>(info.stride);
  const uint8_t *base = static_cast<const uint8_t *>(pixels);

  // Sample grid across full page (step=2 keeps ~25% pixel coverage, <1ms on 1100x1600):
  // - Strong color (chroma > 28): > 0.05% rejects monochrome (preserves covers, red stamps, colored panels)
  // - Mild chroma (15..28): > 1.5% rejects monochrome (tolerates JPEG chroma noise on scanned B&W manga)
  const int step = (w * h > 400000) ? 2 : 1;
  size_t sampled = 0;
  size_t strong_color = 0;
  size_t mild_color = 0;

  for (int y = 0; y < h; y += step) {
    const uint8_t *row = base + static_cast<size_t>(y) * stride;
    for (int x = 0; x < w; x += step) {
      const uint8_t *px = row + static_cast<size_t>(x) * 4;
      if (px[3] == 0) continue;
      ++sampled;
      const int r = px[0], g = px[1], b = px[2];
      const int mx = std::max(r, std::max(g, b));
      const int mn = std::min(r, std::min(g, b));
      const int chroma = mx - mn;
      if (chroma > 28) {
        ++strong_color;
      } else if (chroma > 14) {
        ++mild_color;
      }
    }
  }

  AndroidBitmap_unlockPixels(env, bitmap);
  if (sampled == 0) return JNI_FALSE;
  const bool is_mono =
      (strong_color * 2000 <= sampled) && (mild_color * 1000 <= sampled * 15);
  return is_mono ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_eu_kanade_tachiyomi_util_upscale_UpscaleNative_nativePackNpuTile(
    JNIEnv *env, jobject, jobject srcBitmap, jint tileX, jint tileY,
    jint tileIn, jint tilePad, jobject dstDirectBuf) {
  if (!srcBitmap || !dstDirectBuf || tileIn <= 0) return JNI_FALSE;

  auto *dst = static_cast<float *>(env->GetDirectBufferAddress(dstDirectBuf));
  const jlong cap = env->GetDirectBufferCapacity(dstDirectBuf);
  const size_t plane = static_cast<size_t>(tileIn) * static_cast<size_t>(tileIn);
  if (!dst || cap < static_cast<jlong>(plane * 3 * sizeof(float))) {
    return JNI_FALSE;
  }

  AndroidBitmapInfo info{};
  if (AndroidBitmap_getInfo(env, srcBitmap, &info) < 0 ||
      info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
    return JNI_FALSE;
  }
  void *pixels = nullptr;
  if (AndroidBitmap_lockPixels(env, srcBitmap, &pixels) < 0) return JNI_FALSE;

  const int w = static_cast<int>(info.width);
  const int h = static_cast<int>(info.height);
  const size_t stride = info.stride;
  const uint8_t *src = static_cast<const uint8_t *>(pixels);

  float *dstR = dst;
  float *dstG = dst + plane;
  float *dstB = dst + plane * 2;
  constexpr float inv255 = 1.0f / 255.0f;

  const int dxStart = std::max(0, std::min(static_cast<int>(tileIn),
                                           static_cast<int>(tilePad - tileX)));
  const int dxEnd = std::max(dxStart, std::min(static_cast<int>(tileIn),
                                               w - static_cast<int>(tileX) + static_cast<int>(tilePad)));

#if defined(__ARM_NEON)
  const float32x4_t vInv255 = vdupq_n_f32(inv255);
#endif

  for (int dy = 0; dy < tileIn; ++dy) {
    const int sy = std::clamp(static_cast<int>(tileY) + dy - static_cast<int>(tilePad), 0, h - 1);
    const uint8_t *srcRow = src + static_cast<size_t>(sy) * stride;
    const size_t rowOff = static_cast<size_t>(dy) * static_cast<size_t>(tileIn);

    int dx = 0;
    for (; dx < dxStart; ++dx) {
      const uint8_t *px = srcRow; // clamped sx = 0
      dstR[rowOff + dx] = px[0] * inv255;
      dstG[rowOff + dx] = px[1] * inv255;
      dstB[rowOff + dx] = px[2] * inv255;
    }

#if defined(__ARM_NEON)
    for (; dx + 8 <= dxEnd; dx += 8) {
      const int sx = static_cast<int>(tileX) + dx - static_cast<int>(tilePad);
      const uint8x8x4_t rgba = vld4_u8(srcRow + static_cast<size_t>(sx) * 4);
      const uint16x8_t r16 = vmovl_u8(rgba.val[0]);
      const uint16x8_t g16 = vmovl_u8(rgba.val[1]);
      const uint16x8_t b16 = vmovl_u8(rgba.val[2]);
      vst1q_f32(dstR + rowOff + dx,
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16))), vInv255));
      vst1q_f32(dstR + rowOff + dx + 4,
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16))), vInv255));
      vst1q_f32(dstG + rowOff + dx,
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16))), vInv255));
      vst1q_f32(dstG + rowOff + dx + 4,
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16))), vInv255));
      vst1q_f32(dstB + rowOff + dx,
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16))), vInv255));
      vst1q_f32(dstB + rowOff + dx + 4,
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16))), vInv255));
    }
#endif

    for (; dx < dxEnd; ++dx) {
      const int sx = static_cast<int>(tileX) + dx - static_cast<int>(tilePad);
      const uint8_t *px = srcRow + static_cast<size_t>(sx) * 4;
      dstR[rowOff + dx] = px[0] * inv255;
      dstG[rowOff + dx] = px[1] * inv255;
      dstB[rowOff + dx] = px[2] * inv255;
    }

    const uint8_t *lastPx = srcRow + static_cast<size_t>(w - 1) * 4;
    const float lr = lastPx[0] * inv255;
    const float lg = lastPx[1] * inv255;
    const float lb = lastPx[2] * inv255;
    for (; dx < tileIn; ++dx) {
      dstR[rowOff + dx] = lr;
      dstG[rowOff + dx] = lg;
      dstB[rowOff + dx] = lb;
    }
  }

  AndroidBitmap_unlockPixels(env, srcBitmap);
  return JNI_TRUE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_eu_kanade_tachiyomi_util_upscale_UpscaleNative_nativeUnpackNpuTile(
    JNIEnv *env, jobject, jobject srcDirectBuf, jint tileOut, jint outPad,
    jobject dstBitmap, jint dstX0, jint dstY0, jint copyW, jint copyH,
    jboolean forceMono) {
  if (!srcDirectBuf || !dstBitmap || tileOut <= 0 || copyW <= 0 || copyH <= 0) {
    return JNI_FALSE;
  }

  const auto *src =
      static_cast<const float *>(env->GetDirectBufferAddress(srcDirectBuf));
  const jlong cap = env->GetDirectBufferCapacity(srcDirectBuf);
  const size_t plane = static_cast<size_t>(tileOut) * static_cast<size_t>(tileOut);
  if (!src || cap < static_cast<jlong>(plane * 3 * sizeof(float))) {
    return JNI_FALSE;
  }

  AndroidBitmapInfo outInfo{};
  if (AndroidBitmap_getInfo(env, dstBitmap, &outInfo) < 0 ||
      outInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
    return JNI_FALSE;
  }
  void *outPixels = nullptr;
  if (AndroidBitmap_lockPixels(env, dstBitmap, &outPixels) < 0) {
    return JNI_FALSE;
  }

  const int outW = static_cast<int>(outInfo.width);
  const int outH = static_cast<int>(outInfo.height);
  const int safeW = std::min(static_cast<int>(copyW), outW - static_cast<int>(dstX0));
  const int safeH = std::min(static_cast<int>(copyH), outH - static_cast<int>(dstY0));
  if (safeW <= 0 || safeH <= 0) {
    AndroidBitmap_unlockPixels(env, dstBitmap);
    return JNI_FALSE;
  }

  const float *srcR = src;
  const float *srcG = src + plane;
  const float *srcB = src + plane * 2;
  uint8_t *dstBase = static_cast<uint8_t *>(outPixels);
  const bool mono = (forceMono == JNI_TRUE);

#if defined(__ARM_NEON)
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  const float32x4_t vOne = vdupq_n_f32(1.0f);
  const float32x4_t v255 = vdupq_n_f32(255.0f);
  const float32x4_t vHalf = vdupq_n_f32(0.5f);
  const uint8x8_t vAlpha = vdup_n_u8(255);
  const uint8x8_t v77 = vdup_n_u8(77);
  const uint8x8_t v150 = vdup_n_u8(150);
  const uint8x8_t v29 = vdup_n_u8(29);
  const uint16x8_t v128 = vdupq_n_u16(128);

  auto quant8 = [&](const float *ptr) -> uint8x8_t {
    float32x4_t lo = vmaxq_f32(vZero, vminq_f32(vOne, vld1q_f32(ptr)));
    float32x4_t hi = vmaxq_f32(vZero, vminq_f32(vOne, vld1q_f32(ptr + 4)));
    uint16x4_t u16Lo = vmovn_u32(vcvtq_u32_f32(vmlaq_f32(vHalf, lo, v255)));
    uint16x4_t u16Hi = vmovn_u32(vcvtq_u32_f32(vmlaq_f32(vHalf, hi, v255)));
    return vmovn_u16(vcombine_u16(u16Lo, u16Hi));
  };
#endif

  auto clampByte = [](float v) -> uint8_t {
    if (v <= 0.0f) return 0;
    if (v >= 1.0f) return 255;
    return static_cast<uint8_t>(v * 255.0f + 0.5f);
  };

  for (int cy = 0; cy < safeH; ++cy) {
    const size_t sRow =
        static_cast<size_t>(outPad + cy) * static_cast<size_t>(tileOut) +
        static_cast<size_t>(outPad);
    uint8_t *dRow = dstBase + static_cast<size_t>(dstY0 + cy) * outInfo.stride +
                    static_cast<size_t>(dstX0) * 4;
    int cx = 0;

#if defined(__ARM_NEON)
    for (; cx + 8 <= safeW; cx += 8) {
      const uint8x8_t r8 = quant8(srcR + sRow + cx);
      const uint8x8_t g8 = quant8(srcG + sRow + cx);
      const uint8x8_t b8 = quant8(srcB + sRow + cx);
      uint8x8x4_t outPx;
      if (mono) {
        uint16x8_t luma = vmull_u8(r8, v77);
        luma = vmlal_u8(luma, g8, v150);
        luma = vmlal_u8(luma, b8, v29);
        luma = vaddq_u16(luma, v128);
        const uint8x8_t gray = vshrn_n_u16(luma, 8);
        outPx.val[0] = gray;
        outPx.val[1] = gray;
        outPx.val[2] = gray;
        outPx.val[3] = vAlpha;
      } else {
        outPx.val[0] = r8;
        outPx.val[1] = g8;
        outPx.val[2] = b8;
        outPx.val[3] = vAlpha;
      }
      vst4_u8(dRow + static_cast<size_t>(cx) * 4, outPx);
    }
#endif

    for (; cx < safeW; ++cx) {
      const uint8_t r = clampByte(srcR[sRow + cx]);
      const uint8_t g = clampByte(srcG[sRow + cx]);
      const uint8_t b = clampByte(srcB[sRow + cx]);
      uint8_t *px = dRow + static_cast<size_t>(cx) * 4;
      if (mono) {
        const uint8_t gray = static_cast<uint8_t>((77 * r + 150 * g + 29 * b + 128) >> 8);
        px[0] = gray;
        px[1] = gray;
        px[2] = gray;
        px[3] = 255;
      } else {
        px[0] = r;
        px[1] = g;
        px[2] = b;
        px[3] = 255;
      }
    }
  }

  AndroidBitmap_unlockPixels(env, dstBitmap);
  return JNI_TRUE;
}
