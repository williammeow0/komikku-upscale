package eu.kanade.tachiyomi.util.upscale

import android.content.Context
import java.io.File

/**
 * Unified descriptor for both built-in models and user-imported custom NCNN models.
 */
data class UpscaleModelSpec(
    val id: String,
    val label: String,
    val subtitle: String,
    val shortName: String,
    val badgeLabel: String,
    val scale: Int = 2,
    val prepadding: Int = 8,
    val tileSize: Int = 256,
    val tileSleepMs: Int = 0,
    val isRealCuganPro: Boolean = false,
    val isAnime4K: Boolean = false,
    val isNpu: Boolean = false,
    val onnxAssetPath: String = "",
    val assetDir: String = "",
    val modelStem: String = "",
    val shaderFiles: List<String> = emptyList(),
    val customParamPath: String? = null,
    val customBinPath: String? = null,
) {
    val isCustom: Boolean
        get() = customParamPath != null && customBinPath != null
}

enum class UpscaleModel(
    val id: String,
    val label: String,
    val subtitle: String,
    val shortName: String,
    val badgeLabel: String,
    val assetDir: String,
    val modelStem: String,
    val scale: Int,
    val prepadding: Int,
    val tileSize: Int,
    val tileSleepMs: Int,
    val isRealCuganPro: Boolean,
    val isAnime4K: Boolean = false,
    val isNpu: Boolean = false,
    val onnxAssetPath: String = "",
    val shaderFiles: List<String> = emptyList(),
) {
    REAL_ESRGAN_ANIME_NPU(
        id = "realesrgan_anime_v3_2x_npu",
        label = "Real-ESRGAN Anime 2x（高通 NPU 优先·旗舰推荐）",
        subtitle = "高通 Hexagon HTP NPU 专职加速 · 非高通自动回退 Vulkan GPU / CPU",
        shortName = "ESRGAN 智能",
        badgeLabel = "ESRGAN 2x ✓",
        assetDir = "upscale/realesrgan",
        modelStem = "x2",
        scale = 2,
        prepadding = 8,
        tileSize = 256,
        tileSleepMs = 0,
        isRealCuganPro = false,
        isAnime4K = false,
        isNpu = true,
        onnxAssetPath = "upscale/realesrgan/realesrgan_anime_2x_272_w8a16.onnx",
    ),
    REAL_ESRGAN_ANIME_V3(
        id = "realesrgan_anime_v3_2x",
        label = "Real-ESRGAN Anime 2x（Vulkan GPU / 全机型通用）",
        subtitle = "兼容骁龙 / 天玑 / 麒麟 / 猎户座 / Tensor 全系 GPU，无 Vulkan 自动回退 CPU",
        shortName = "ESRGAN",
        badgeLabel = "ESRGAN 2x ✓",
        assetDir = "upscale/realesrgan",
        modelStem = "x2",
        scale = 2,
        prepadding = 8,
        tileSize = 256,
        tileSleepMs = 0,
        isRealCuganPro = false,
    ),
    ANIME4K_ULTRA(
        id = "anime4k_cnn_m_2x",
        label = "Anime4K CNN 2x（极速 GLES3 GPU·中端/通用推荐）",
        subtitle = "17 层 GLES3 轻量 CNN · 毫秒级出图最省电（不兼容机型自动回退 NCNN）",
        shortName = "Anime4K",
        badgeLabel = "Anime4K CNN ✓",
        assetDir = "upscale/anime4k",
        modelStem = "",
        scale = 2,
        prepadding = 0,
        tileSize = 0,
        tileSleepMs = 0,
        isRealCuganPro = false,
        isAnime4K = true,
        shaderFiles = listOf(
            "Anime4K_Restore_CNN_M.glsl",
            "Anime4K_Upscale_CNN_x2_M.glsl",
        ),
    ),
    REAL_CUGAN_PRO_CONSERVATIVE(
        id = "realcugan_pro_2x_conservative",
        label = "Real-CUGAN Pro 2x（精修护网点）",
        subtitle = "画质细腻且保护网点 · 适合细品老漫",
        shortName = "CUGAN 精修",
        badgeLabel = "CUGAN 精修 ✓",
        assetDir = "upscale/realcugan-pro",
        modelStem = "up2x-conservative",
        scale = 2,
        prepadding = 18,
        tileSize = 256,
        tileSleepMs = 0,
        isRealCuganPro = true,
    ),
    REAL_CUGAN_PRO_DENOISE3X(
        id = "realcugan_pro_2x_denoise3x",
        label = "Real-CUGAN Pro 2x（强力去噪）",
        subtitle = "重度压缩 / 扫图噪点救星 · 精细去伪影",
        shortName = "CUGAN 去噪",
        badgeLabel = "CUGAN 去噪 ✓",
        assetDir = "upscale/realcugan-pro",
        modelStem = "up2x-denoise3x",
        scale = 2,
        prepadding = 18,
        tileSize = 256,
        tileSleepMs = 0,
        isRealCuganPro = true,
    ),
    ;

    fun toSpec(): UpscaleModelSpec = UpscaleModelSpec(
        id = id,
        label = label,
        subtitle = subtitle,
        shortName = shortName,
        badgeLabel = badgeLabel,
        scale = scale,
        prepadding = prepadding,
        tileSize = tileSize,
        tileSleepMs = tileSleepMs,
        isRealCuganPro = isRealCuganPro,
        isAnime4K = isAnime4K,
        isNpu = isNpu,
        onnxAssetPath = onnxAssetPath,
        assetDir = assetDir,
        modelStem = modelStem,
        shaderFiles = shaderFiles,
    )

    companion object {
        fun fromId(id: String): UpscaleModel {
            if (id == "anime4k_2x") return ANIME4K_ULTRA
            return entries.firstOrNull { it.id == id } ?: REAL_ESRGAN_ANIME_V3
        }
    }
}

/**
 * Discovers both built-in models and external custom NCNN (.param + .bin) models placed in
 * Android/data/<package>/files/upscale_models/ (inspired by Aidoku's custom Models folder).
 */
object UpscaleModelRegistry {
    const val AUTO_ID = "auto"
    const val CUSTOM_PREFIX = "custom:"

    fun defaultModelForDevice(context: Context): UpscaleModel {
        val profile = UpscaleDeviceProfile.detect(context)
        return if (profile.supportsQnnHtp) {
            UpscaleModel.REAL_ESRGAN_ANIME_NPU
        } else {
            UpscaleModel.ANIME4K_ULTRA
        }
    }

    fun customModelsDir(context: Context): File {
        val base = context.getExternalFilesDir(null) ?: context.filesDir
        return File(base, "upscale_models").apply { mkdirs() }
    }

    fun getCustomModels(context: Context): List<UpscaleModelSpec> {
        val dir = customModelsDir(context)
        val params = dir.listFiles { f -> f.isFile && f.name.endsWith(".param", ignoreCase = true) }
            ?.sortedBy { it.name.lowercase() }
            ?: return emptyList()

        return params.mapNotNull { paramFile ->
            val stem = paramFile.name.removeSuffix(".param")
            val binFile = File(dir, "$stem.bin")
            if (!binFile.isFile || binFile.length() <= 0L) return@mapNotNull null

            val lower = stem.lowercase()
            val scale = when {
                lower.contains("4x") || lower.contains("x4") -> 4
                lower.contains("3x") || lower.contains("x3") -> 3
                else -> 2
            }
            val prepadding = when {
                lower.contains("cugan") -> 18
                lower.contains("upconv7") || lower.contains("waifu2x") -> 7
                else -> 8
            }
            UpscaleModelSpec(
                id = "$CUSTOM_PREFIX$stem",
                label = "自定义：$stem (${scale}x)",
                subtitle = "外部 NCNN 模型 · ${(binFile.length() / 1024)} KB",
                shortName = stem.take(10),
                badgeLabel = "${stem.take(10)} ${scale}x ✓",
                scale = scale,
                prepadding = prepadding,
                tileSize = 256,
                tileSleepMs = 0,
                isRealCuganPro = lower.contains("cugan"),
                customParamPath = paramFile.absolutePath,
                customBinPath = binFile.absolutePath,
            )
        }
    }

    fun allModels(context: Context): List<UpscaleModelSpec> {
        return UpscaleModel.entries.map { it.toSpec() } + getCustomModels(context)
    }

    fun resolve(context: Context, id: String): UpscaleModelSpec {
        if (id.isBlank() || id == AUTO_ID) {
            return defaultModelForDevice(context).toSpec()
        }
        if (id.startsWith(CUSTOM_PREFIX)) {
            getCustomModels(context).firstOrNull { it.id == id }?.let { return it }
        }
        return UpscaleModel.fromId(id).toSpec()
    }
}
