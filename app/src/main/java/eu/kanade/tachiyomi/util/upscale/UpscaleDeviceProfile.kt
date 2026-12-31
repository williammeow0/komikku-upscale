package eu.kanade.tachiyomi.util.upscale

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import java.io.File

internal enum class SocVendor(val displayName: String) {
    QUALCOMM("高通 Snapdragon"),
    MEDIATEK("联发科 MediaTek / 天玑"),
    SAMSUNG("三星 Exynos"),
    GOOGLE("Google Tensor"),
    HISILICON("华为海思 麒麟"),
    UNISOC("紫光展锐 UNISOC"),
    X86("x86 / 模拟器"),
    OTHER("通用处理器"),
}

internal data class UpscaleDeviceProfile(
    val socVendor: SocVendor,
    val socDisplayName: String,
    val primaryAbi: String,
    val totalRamMb: Int,
    val isLowRamDevice: Boolean,
    val recommendedTileSize: Int,
    val maxOutputPixels: Long,
    val hasOrtRuntime: Boolean,
    val hasQnnHtpLib: Boolean,
    val gpuSummary: String,
) {
    val isArm64: Boolean
        get() = primaryAbi.equals("arm64-v8a", ignoreCase = true)

    val supportsQnnHtp: Boolean
        get() = isArm64 && hasOrtRuntime && hasQnnHtpLib &&
            (socVendor == SocVendor.QUALCOMM || socVendor == SocVendor.OTHER)

    val supportsNnapiNpu: Boolean
        get() = isArm64 && hasOrtRuntime && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P &&
            socVendor != SocVendor.X86

    val memoryTierLabel: String
        get() = when {
            totalRamMb >= 7000 && !isLowRamDevice -> "大内存 (${totalRamMb / 1024}GB · Tile 256)"
            totalRamMb >= 5000 && !isLowRamDevice -> "中内存 (${totalRamMb / 1024}GB · Tile 192)"
            totalRamMb > 0 -> "轻量内存 (${(totalRamMb / 1024.0).let { String.format("%.1f", it) }}GB · Tile 128)"
            else -> "标准模式 (Tile $recommendedTileSize)"
        }

    companion object {
        @Volatile
        private var cached: UpscaleDeviceProfile? = null

        fun detect(context: Context): UpscaleDeviceProfile {
            cached?.let { return it }
            val appCtx = context.applicationContext
            val profile = buildProfile(appCtx)
            cached = profile
            return profile
        }

        private fun buildProfile(context: Context): UpscaleDeviceProfile {
            val socManufacturer = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                Build.SOC_MANUFACTURER.orEmpty()
            } else {
                ""
            }
            val socModel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                Build.SOC_MODEL.orEmpty()
            } else {
                ""
            }
            val hardware = Build.HARDWARE.orEmpty()
            val board = Build.BOARD.orEmpty()
            val combined = "$socManufacturer $socModel $hardware $board".lowercase()
            val primaryAbi = Build.SUPPORTED_ABIS.firstOrNull().orEmpty().ifBlank { "unknown" }

            val vendor = when {
                primaryAbi.startsWith("x86", ignoreCase = true) -> SocVendor.X86
                combined.contains("qti") || combined.contains("qualcomm") ||
                    combined.contains("qcom") || combined.contains("snapdragon") ||
                    Regex("\\b(sm|sdm|msm|apq)\\d").containsMatchIn(combined) -> SocVendor.QUALCOMM
                combined.contains("mediatek") || combined.contains("dimensity") ||
                    combined.contains("helio") || Regex("\\bmt\\d{4}").containsMatchIn(combined) -> SocVendor.MEDIATEK
                combined.contains("tensor") || combined.contains("gs101") ||
                    combined.contains("gs201") || combined.contains("zuma") ||
                    combined.contains("laguna") -> SocVendor.GOOGLE
                combined.contains("exynos") || combined.contains("s5e") ||
                    combined.contains("samsungexynos") -> SocVendor.SAMSUNG
                combined.contains("kirin") || combined.contains("hisilicon") ||
                    combined.contains("hi36") || combined.contains("hi62") -> SocVendor.HISILICON
                combined.contains("unisoc") || combined.contains("spreadtrum") ||
                    combined.contains("ums") || combined.contains("sc98") -> SocVendor.UNISOC
                else -> SocVendor.OTHER
            }

            val chipLabel = listOf(socModel, hardware)
                .map { it.trim() }
                .firstOrNull { it.isNotEmpty() && !it.equals("unknown", ignoreCase = true) }
            val socDisplayName = if (chipLabel != null) {
                "${vendor.displayName} ($chipLabel)"
            } else {
                vendor.displayName
            }

            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            val memInfo = ActivityManager.MemoryInfo()
            var totalRamMb = 0
            var isLowRam = false
            if (am != null) {
                am.getMemoryInfo(memInfo)
                totalRamMb = (memInfo.totalMem / (1024L * 1024L)).toInt()
                isLowRam = am.isLowRamDevice
            }

            val recommendedTileSize = when {
                isLowRam || (totalRamMb in 1..4999) -> 128
                totalRamMb in 5000..6999 -> 192
                else -> 256
            }
            val maxOutputPixels = when {
                isLowRam || (totalRamMb in 1..4999) -> 12_000_000L
                totalRamMb in 5000..6999 -> 18_000_000L
                else -> 24_000_000L
            }

            val nativeDir = context.applicationInfo.nativeLibraryDir
            val hasOrtRuntime = nativeDir != null && File(nativeDir, "libonnxruntime4j_jni.so").isFile
            val hasQnnHtpLib = nativeDir != null && File(nativeDir, "libQnnHtp.so").isFile

            val gpuSummary = if (UpscaleNative.isLoaded) {
                try {
                    UpscaleNative.nativeGetGpuSummary()
                } catch (_: Throwable) {
                    "Vulkan / CPU 通用引擎"
                }
            } else {
                "原生引擎未加载"
            }

            return UpscaleDeviceProfile(
                socVendor = vendor,
                socDisplayName = socDisplayName,
                primaryAbi = primaryAbi,
                totalRamMb = totalRamMb,
                isLowRamDevice = isLowRam,
                recommendedTileSize = recommendedTileSize,
                maxOutputPixels = maxOutputPixels,
                hasOrtRuntime = hasOrtRuntime,
                hasQnnHtpLib = hasQnnHtpLib,
                gpuSummary = gpuSummary,
            )
        }
    }
}
