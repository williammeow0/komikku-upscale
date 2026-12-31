package eu.kanade.tachiyomi.util.upscale

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtLoggingLevel
import ai.onnxruntime.OrtProvider
import ai.onnxruntime.OrtSession
import ai.onnxruntime.providers.NNAPIFlags
import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.system.Os
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.Collections
import java.util.EnumSet
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.min

/**
 * Multi-vendor NPU upscaler powered by ONNX Runtime:
 * 1. Qualcomm Snapdragon (arm64-v8a): Hexagon HTP NPU via QNN Execution Provider (W8A16 / FP16)
 *    with cached QNN context binary (~100ms cold load after first compile).
 * 2. MediaTek Dimensity / Google Tensor / Samsung Exynos / other Android 9+ arm64-v8a SoCs:
 *    Android NNAPI Execution Provider (FP16, CPU disabled) with a single-tile benchmark & validity
 *    probe so slow or broken vendor drivers automatically fall back to NCNN Vulkan GPU.
 * 3. Non-arm64 ABIs or devices without hardware NPU: returns false cleanly with zero crash so
 *    MangaUpscaler transparently routes to NCNN Vulkan GPU or CPU.
 */
internal object QnnNpuUpscaler {
    private const val TAG = "QnnNpuUpscaler"
    private const val TILE_CORE = 256
    private const val TILE_PAD = 8
    private const val TILE_IN = TILE_CORE + TILE_PAD * 2 // 272
    private const val SCALE = 2
    private const val TILE_OUT = TILE_IN * SCALE // 544
    private const val OUT_PAD = TILE_PAD * SCALE // 16
    private const val CONTEXT_CACHE_VERSION = "v2_htp_272"
    // Reject NNAPI if a single 272x272 tile takes longer than 220ms (~7.7s/page); Vulkan GPU is faster
    private const val MAX_ACCEPTABLE_NNAPI_TILE_MS = 220L

    private val lock = Any()
    private val abortFlag = AtomicBoolean(false)
    private val uiBusyFlag = AtomicBoolean(false)
    private val progressPct = AtomicInteger(0)

    @Volatile
    private var env: OrtEnvironment? = null

    @Volatile
    private var session: OrtSession? = null

    @Volatile
    private var loadedAssetPath: String? = null

    @Volatile
    private var activeBackendLabel: String = ""

    @Volatile
    private var nnapiRejectedForDevice: Boolean = false

    private var inputDirectByteBuf: ByteBuffer? = null
    private var inputDirectBuf: FloatBuffer? = null
    private var outputFallbackDirectBuf: ByteBuffer? = null
    private var inputScratch: FloatArray? = null
    private var outputScratch: FloatArray? = null

    fun setUiBusy(busy: Boolean) {
        uiBusyFlag.set(busy)
    }

    fun abort() {
        abortFlag.set(true)
    }

    fun clearAbort() {
        abortFlag.set(false)
    }

    fun getProgress(): Int = progressPct.get()

    fun getActiveBackendLabel(): String = activeBackendLabel

    fun init(context: Context, onnxAssetPath: String): Boolean = synchronized(lock) {
        if (session != null && loadedAssetPath == onnxAssetPath) {
            return true
        }
        releaseLocked()

        val profile = UpscaleDeviceProfile.detect(context)
        if (!profile.isArm64 || !profile.hasOrtRuntime) {
            Log.d(
                TAG,
                "ONNX Runtime NPU unavailable on ABI=${profile.primaryAbi} (hasOrt=${profile.hasOrtRuntime})",
            )
            return false
        }

        val t0 = SystemClock.elapsedRealtime()
        try {
            val modelDir = File(context.cacheDir, "upscale_npu_models").apply { mkdirs() }
            val ortEnv = env ?: OrtEnvironment.getEnvironment().also { env = it }

            // Tier 1: Qualcomm Hexagon HTP NPU (QNN EP) on Snapdragon / compatible devices
            var sess: OrtSession? = null
            var backendLabel = ""
            if (profile.supportsQnnHtp) {
                val qnnResult = initQnnHtpLocked(context, ortEnv, modelDir, onnxAssetPath)
                if (qnnResult != null) {
                    sess = qnnResult.first
                    backendLabel = qnnResult.second
                }
            }

            // Tier 2: Android NNAPI NPU (only when the bundled ORT binary actually includes NNAPI EP)
            if (sess == null && profile.supportsNnapiNpu && !nnapiRejectedForDevice) {
                val hasNnapiEp = try {
                    OrtEnvironment.getAvailableProviders().contains(OrtProvider.NNAPI)
                } catch (_: Throwable) {
                    false
                }
                if (hasNnapiEp) {
                    val nnapiResult = initNnapiLocked(context, ortEnv, modelDir, onnxAssetPath, profile)
                    if (nnapiResult != null) {
                        sess = nnapiResult.first
                        backendLabel = nnapiResult.second
                    }
                } else {
                    nnapiRejectedForDevice = true
                }
            }

            if (sess == null) {
                releaseLocked()
                return false
            }

            session = sess
            loadedAssetPath = onnxAssetPath
            activeBackendLabel = backendLabel
            ensureBuffersAllocated()

            val elapsed = SystemClock.elapsedRealtime() - t0
            Log.d(
                TAG,
                "NPU session ready in ${elapsed}ms (backend=$backendLabel, inputs=${sess.inputNames}, outputs=${sess.outputNames})",
            )
            true
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to initialize NPU session", t)
            releaseLocked()
            false
        }
    }

    private fun ensureBuffersAllocated() {
        if (inputDirectBuf == null) {
            val elemCount = 3 * TILE_IN * TILE_IN
            val byteBuf = ByteBuffer.allocateDirect(elemCount * 4)
                .order(ByteOrder.nativeOrder())
            inputDirectByteBuf = byteBuf
            inputDirectBuf = byteBuf.asFloatBuffer()
            if (!UpscaleNative.isLoaded) {
                inputScratch = FloatArray(elemCount)
            }
        }
        if (!UpscaleNative.isLoaded && outputScratch == null) {
            outputScratch = FloatArray(3 * TILE_OUT * TILE_OUT)
        }
    }

    private fun extractOnnxAsset(context: Context, modelDir: File, assetPath: String): File? {
        val onnxFile = File(modelDir, File(assetPath).name)
        if (onnxFile.isFile && onnxFile.length() > 0L) return onnxFile
        return try {
            val tmp = File(modelDir, "${onnxFile.name}.tmp")
            context.assets.open(assetPath).use { input ->
                tmp.outputStream().use { output -> input.copyTo(output) }
            }
            tmp.renameTo(onnxFile)
            onnxFile
        } catch (t: Throwable) {
            Log.w(TAG, "Asset $assetPath missing or unreadable: ${t.message}")
            null
        }
    }

    private fun initQnnHtpLocked(
        context: Context,
        ortEnv: OrtEnvironment,
        modelDir: File,
        onnxAssetPath: String,
    ): Pair<OrtSession, String>? {
        val nativeLibDir = context.applicationInfo.nativeLibraryDir
        val htpBackendPath = File(nativeLibDir, "libQnnHtp.so").absolutePath
        if (!File(htpBackendPath).isFile) {
            Log.d(TAG, "libQnnHtp.so not found in $nativeLibDir")
            return null
        }

        // Critical on HyperOS/Android: system Zygote pre-sets ADSP_LIBRARY_PATH without nativeLibDir,
        // causing FastRPC to load the ROM's older /vendor/lib/rfsa/adsp/libQnnHtpV73Skel.so instead
        // of our bundled QNN Skel -> Stub/Skel mismatch (QNN_DEVICE_ERROR_INVALID_CONFIG).
        val dspPath = "$nativeLibDir;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"
        try {
            Os.setenv("ADSP_LIBRARY_PATH", dspPath, true)
            Log.d(TAG, "Set ADSP_LIBRARY_PATH=$dspPath")
        } catch (t: Throwable) {
            Log.w(TAG, "Os.setenv ADSP_LIBRARY_PATH failed", t)
        }

        data class Candidate(
            val name: String,
            val assetPath: String,
            val qnnOptions: Map<String, String>,
            val strictNpuOnly: Boolean,
        )

        val fp16AssetPath = onnxAssetPath.replace("_w8a16.onnx", "_fp16.onnx")
        val candidates = buildList {
            add(
                Candidate(
                    name = "w8a16_strict",
                    assetPath = onnxAssetPath,
                    qnnOptions = mapOf(
                        "backend_path" to htpBackendPath,
                        "htp_performance_mode" to "burst",
                        "enable_htp_fp16_precision" to "0",
                        "htp_graph_finalization_optimization_mode" to "3",
                        "qnn_context_priority" to "high",
                        "rpc_control_latency" to "10",
                    ),
                    strictNpuOnly = true,
                ),
            )
            if (fp16AssetPath != onnxAssetPath) {
                add(
                    Candidate(
                        name = "fp16_strict",
                        assetPath = fp16AssetPath,
                        qnnOptions = mapOf(
                            "backend_path" to htpBackendPath,
                            "htp_performance_mode" to "burst",
                            "enable_htp_fp16_precision" to "1",
                            "htp_graph_finalization_optimization_mode" to "3",
                            "qnn_context_priority" to "high",
                            "rpc_control_latency" to "10",
                        ),
                        strictNpuOnly = true,
                    ),
                )
            }
            add(
                Candidate(
                    name = "w8a16_hybrid",
                    assetPath = onnxAssetPath,
                    qnnOptions = mapOf(
                        "backend_path" to htpBackendPath,
                        "htp_performance_mode" to "burst",
                        "enable_htp_fp16_precision" to "0",
                        "htp_graph_finalization_optimization_mode" to "3",
                        "qnn_context_priority" to "high",
                        "rpc_control_latency" to "10",
                    ),
                    strictNpuOnly = false,
                ),
            )
        }

        for ((idx, cand) in candidates.withIndex()) {
            val onnxFile = extractOnnxAsset(context, modelDir, cand.assetPath) ?: continue
            val ctxFile = File(modelDir, "${onnxFile.nameWithoutExtension}_${cand.name}_${CONTEXT_CACHE_VERSION}_ctx.onnx")
            val useCachedCtx = ctxFile.isFile && ctxFile.length() > 0L
            val verboseLog = idx > 0
            try {
                val sess = if (useCachedCtx) {
                    try {
                        createQnnSession(
                            ortEnv,
                            ctxFile.absolutePath,
                            cand.qnnOptions,
                            generateCtxPath = null,
                            strictNpuOnly = cand.strictNpuOnly,
                            verboseLog = false,
                        )
                    } catch (t: Throwable) {
                        Log.w(TAG, "Cached QNN context failed to load for ${cand.name}, recompiling", t)
                        ctxFile.delete()
                        createQnnSession(
                            ortEnv,
                            onnxFile.absolutePath,
                            cand.qnnOptions,
                            generateCtxPath = ctxFile.absolutePath,
                            strictNpuOnly = cand.strictNpuOnly,
                            verboseLog = true,
                        )
                    }
                } else {
                    createQnnSession(
                        ortEnv,
                        onnxFile.absolutePath,
                        cand.qnnOptions,
                        generateCtxPath = ctxFile.absolutePath,
                        strictNpuOnly = cand.strictNpuOnly,
                        verboseLog = verboseLog,
                    )
                }
                val tag = if (cand.name.startsWith("fp16")) "FP16" else "W8A16"
                return sess to "Qualcomm Hexagon HTP NPU ($tag)"
            } catch (t: Throwable) {
                Log.w(TAG, "QNN candidate '${cand.name}' failed: ${t.message}")
            }
        }
        return null
    }

    private fun initNnapiLocked(
        context: Context,
        ortEnv: OrtEnvironment,
        modelDir: File,
        onnxAssetPath: String,
        profile: UpscaleDeviceProfile,
    ): Pair<OrtSession, String>? {
        val fp16AssetPath = onnxAssetPath.replace("_w8a16.onnx", "_fp16.onnx")
        val onnxFile = extractOnnxAsset(context, modelDir, fp16AssetPath)
            ?: extractOnnxAsset(context, modelDir, onnxAssetPath)
            ?: return null

        val opts = OrtSession.SessionOptions()
        var sess: OrtSession? = null
        try {
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            // Prevent NNAPI from silently falling back to slow CPU execution
            opts.addConfigEntry("session.disable_cpu_ep_fallback", "1")
            opts.addNnapi(EnumSet.of(NNAPIFlags.USE_FP16, NNAPIFlags.CPU_DISABLED))
            sess = ortEnv.createSession(onnxFile.absolutePath, opts)
        } catch (t: Throwable) {
            Log.w(TAG, "NNAPI session creation failed on ${profile.socDisplayName}: ${t.message}")
            nnapiRejectedForDevice = true
            return null
        } finally {
            opts.close()
        }

        // Probe one tile (warmup + timed run) to verify numeric validity and real NPU speed
        ensureBuffersAllocated()
        val floatBuf = inputDirectBuf ?: run {
            sess.close()
            return null
        }
        val inputShape = longArrayOf(1L, 3L, TILE_IN.toLong(), TILE_IN.toLong())
        val inputName = sess.inputNames.first()
        try {
            val elemCount = 3 * TILE_IN * TILE_IN
            floatBuf.clear()
            for (i in 0 until elemCount) {
                floatBuf.put(0.5f)
            }
            floatBuf.rewind()

            // Warmup run (compiles/caches NNAPI plan)
            OnnxTensor.createTensor(ortEnv, floatBuf, inputShape).use { inTensor ->
                sess.run(Collections.singletonMap(inputName, inTensor)).use { /* warmup */ }
            }

            // Timed probe run
            floatBuf.rewind()
            val tProbe0 = SystemClock.elapsedRealtime()
            var validOutput = false
            OnnxTensor.createTensor(ortEnv, floatBuf, inputShape).use { inTensor ->
                sess.run(Collections.singletonMap(inputName, inTensor)).use { res ->
                    val outTensor = res[0] as OnnxTensor
                    val outBuf = outTensor.floatBuffer
                    var finiteCount = 0
                    var nonZeroCount = 0
                    val sampleStep = (outBuf.remaining() / 64).coerceAtLeast(1)
                    var pos = 0
                    while (pos < outBuf.limit()) {
                        val v = outBuf.get(pos)
                        if (v.isFinite()) {
                            finiteCount++
                            if (v > 0.05f && v < 0.98f) nonZeroCount++
                        } else {
                            finiteCount = -1
                            break
                        }
                        pos += sampleStep
                    }
                    validOutput = finiteCount > 0 && nonZeroCount > 0
                }
            }
            val probeMs = SystemClock.elapsedRealtime() - tProbe0
            Log.d(
                TAG,
                "NNAPI probe on ${profile.socDisplayName}: tile=${probeMs}ms valid=$validOutput",
            )
            if (!validOutput || probeMs > MAX_ACCEPTABLE_NNAPI_TILE_MS) {
                Log.w(
                    TAG,
                    "Rejecting NNAPI on ${profile.socDisplayName} (valid=$validOutput, tile=${probeMs}ms > ${MAX_ACCEPTABLE_NNAPI_TILE_MS}ms); falling back to Vulkan GPU",
                )
                nnapiRejectedForDevice = true
                sess.close()
                return null
            }
            return sess to "NNAPI 硬件加速 · ${profile.socVendor.displayName} (FP16)"
        } catch (t: Throwable) {
            Log.w(TAG, "NNAPI probe failed on ${profile.socDisplayName}: ${t.message}")
            nnapiRejectedForDevice = true
            try {
                sess.close()
            } catch (_: Throwable) {
            }
            return null
        }
    }

    private fun createQnnSession(
        ortEnv: OrtEnvironment,
        modelPath: String,
        qnnOptions: Map<String, String>,
        generateCtxPath: String?,
        strictNpuOnly: Boolean,
        verboseLog: Boolean,
    ): OrtSession {
        val opts = OrtSession.SessionOptions()
        try {
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            if (verboseLog) {
                opts.setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_INFO)
            }
            if (strictNpuOnly) {
                // Guarantee 100% NPU execution; never silently fall back to slow CPU
                opts.addConfigEntry("session.disable_cpu_ep_fallback", "1")
            }
            if (generateCtxPath != null) {
                File(generateCtxPath).delete()
                opts.addConfigEntry("ep.context_enable", "1")
                opts.addConfigEntry("ep.context_file_path", generateCtxPath)
                opts.addConfigEntry("ep.context_embed_mode", "1")
            }
            opts.addQnn(qnnOptions)
            return ortEnv.createSession(modelPath, opts)
        } finally {
            opts.close()
        }
    }

    fun process(srcBitmap: Bitmap): Bitmap? = synchronized(lock) {
        val ortEnv = env ?: return null
        val sess = session ?: return null
        val inByteBuf = inputDirectByteBuf ?: return null
        val floatBuf = inputDirectBuf ?: return null
        if (abortFlag.get()) return null

        val w = srcBitmap.width
        val h = srcBitmap.height
        if (w <= 0 || h <= 0) return null

        val t0 = SystemClock.elapsedRealtime()
        progressPct.set(0)

        val useNativeNeon = UpscaleNative.isLoaded && srcBitmap.config == Bitmap.Config.ARGB_8888
        val outW = w * SCALE
        val outH = h * SCALE

        val srcPixels: IntArray?
        val outPixels: IntArray?
        val outBitmap: Bitmap
        val isMono: Boolean

        if (useNativeNeon) {
            srcPixels = null
            outPixels = null
            outBitmap = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
            isMono = UpscaleNative.nativeIsMonochromeBitmap(srcBitmap)
        } else {
            val sp = IntArray(w * h)
            srcBitmap.getPixels(sp, 0, w, 0, 0, w, h)
            srcPixels = sp
            outPixels = IntArray(outW * outH)
            outBitmap = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
            isMono = detectMonochrome(sp, w, h)
        }

        val xTiles = (w + TILE_CORE - 1) / TILE_CORE
        val yTiles = (h + TILE_CORE - 1) / TILE_CORE
        val totalTiles = xTiles * yTiles
        val planeIn = TILE_IN * TILE_IN
        val planeOut = TILE_OUT * TILE_OUT
        val inputShape = longArrayOf(1L, 3L, TILE_IN.toLong(), TILE_IN.toLong())
        val inputName = sess.inputNames.first()
        val inv255 = 1.0f / 255.0f

        var doneTiles = 0
        var inferTimeMs = 0L

        for (yi in 0 until yTiles) {
            val tileY = yi * TILE_CORE
            val validH = min(TILE_CORE, h - tileY)

            for (xi in 0 until xTiles) {
                while (uiBusyFlag.get()) {
                    if (abortFlag.get()) {
                        outBitmap.recycle()
                        return null
                    }
                    try {
                        Thread.sleep(6L)
                    } catch (_: InterruptedException) {
                        outBitmap.recycle()
                        return null
                    }
                }
                if (abortFlag.get()) {
                    outBitmap.recycle()
                    return null
                }

                val tileX = xi * TILE_CORE
                val validW = min(TILE_CORE, w - tileX)

                if (useNativeNeon) {
                    if (!UpscaleNative.nativePackNpuTile(srcBitmap, tileX, tileY, TILE_IN, TILE_PAD, inByteBuf)) {
                        outBitmap.recycle()
                        return null
                    }
                    floatBuf.rewind()
                } else {
                    val scratch = inputScratch ?: FloatArray(3 * planeIn).also { inputScratch = it }
                    val sp = srcPixels!!
                    var idx = 0
                    for (dy in 0 until TILE_IN) {
                        val sy = (tileY + dy - TILE_PAD).coerceIn(0, h - 1)
                        val rowOff = sy * w
                        for (dx in 0 until TILE_IN) {
                            val sx = (tileX + dx - TILE_PAD).coerceIn(0, w - 1)
                            val px = sp[rowOff + sx]
                            scratch[idx] = ((px ushr 16) and 0xFF) * inv255
                            scratch[planeIn + idx] = ((px ushr 8) and 0xFF) * inv255
                            scratch[planeIn * 2 + idx] = (px and 0xFF) * inv255
                            idx++
                        }
                    }
                    floatBuf.clear()
                    floatBuf.put(scratch, 0, scratch.size)
                    floatBuf.rewind()
                }

                val dstX0 = tileX * SCALE
                val dstY0 = tileY * SCALE
                val copyW = validW * SCALE
                val copyH = validH * SCALE

                val tInf0 = SystemClock.elapsedRealtime()
                OnnxTensor.createTensor(ortEnv, floatBuf, inputShape).use { inTensor ->
                    sess.run(Collections.singletonMap(inputName, inTensor)).use { result ->
                        inferTimeMs += (SystemClock.elapsedRealtime() - tInf0)
                        val outTensor = result[0] as OnnxTensor
                        if (useNativeNeon) {
                            val rawBuf = outTensor.byteBuffer
                            val directSrc = if (rawBuf.isDirect) {
                                rawBuf
                            } else {
                                val fb = outputFallbackDirectBuf
                                    ?: ByteBuffer.allocateDirect(3 * planeOut * 4)
                                        .order(ByteOrder.nativeOrder())
                                        .also { outputFallbackDirectBuf = it }
                                fb.clear()
                                rawBuf.rewind()
                                fb.put(rawBuf)
                                fb.rewind()
                                fb
                            }
                            if (!UpscaleNative.nativeUnpackNpuTile(
                                    directSrc,
                                    TILE_OUT,
                                    OUT_PAD,
                                    outBitmap,
                                    dstX0,
                                    dstY0,
                                    copyW,
                                    copyH,
                                    isMono,
                                )
                            ) {
                                outBitmap.recycle()
                                return null
                            }
                        } else {
                            val outTileArr = outputScratch ?: FloatArray(3 * planeOut).also { outputScratch = it }
                            outTensor.floatBuffer.get(outTileArr)
                            val op = outPixels!!
                            if (isMono) {
                                for (cy in 0 until copyH) {
                                    val srcRow = (OUT_PAD + cy) * TILE_OUT + OUT_PAD
                                    val dstRow = (dstY0 + cy) * outW + dstX0
                                    for (cx in 0 until copyW) {
                                        val sIdx = srcRow + cx
                                        val r = clampByte(outTileArr[sIdx] * 255.0f)
                                        val g = clampByte(outTileArr[planeOut + sIdx] * 255.0f)
                                        val b = clampByte(outTileArr[planeOut * 2 + sIdx] * 255.0f)
                                        val gray = (77 * r + 150 * g + 29 * b + 128) ushr 8
                                        op[dstRow + cx] = (0xFF shl 24) or (gray shl 16) or (gray shl 8) or gray
                                    }
                                }
                            } else {
                                for (cy in 0 until copyH) {
                                    val srcRow = (OUT_PAD + cy) * TILE_OUT + OUT_PAD
                                    val dstRow = (dstY0 + cy) * outW + dstX0
                                    for (cx in 0 until copyW) {
                                        val sIdx = srcRow + cx
                                        val r = clampByte(outTileArr[sIdx] * 255.0f)
                                        val g = clampByte(outTileArr[planeOut + sIdx] * 255.0f)
                                        val b = clampByte(outTileArr[planeOut * 2 + sIdx] * 255.0f)
                                        op[dstRow + cx] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                                    }
                                }
                            }
                        }
                    }
                }

                doneTiles++
                progressPct.set((doneTiles * 99) / totalTiles)
            }
        }

        if (abortFlag.get()) {
            outBitmap.recycle()
            return null
        }
        if (!useNativeNeon && outPixels != null) {
            outBitmap.setPixels(outPixels, 0, outW, 0, 0, outW, outH)
        }
        progressPct.set(100)

        val totalMs = SystemClock.elapsedRealtime() - t0
        Log.d(
            TAG,
            "Hexagon HTP NPU upscale ${w}x$h -> ${outW}x$outH tiles=$totalTiles total=${totalMs}ms (htp_infer=${inferTimeMs}ms, neon=$useNativeNeon, mono=$isMono)",
        )
        outBitmap
    }

    private fun clampByte(v: Float): Int {
        val iv = (v + 0.5f).toInt()
        return when {
            iv < 0 -> 0
            iv > 255 -> 255
            else -> iv
        }
    }

    private fun detectMonochrome(pixels: IntArray, w: Int, h: Int): Boolean {
        val step = if (w * h > 400_000) 4 else 1
        var sampled = 0
        var strongColor = 0
        var mildColor = 0
        var i = 0
        while (i < pixels.size) {
            val px = pixels[i]
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            val mx = maxOf(r, g, b)
            val mn = minOf(r, g, b)
            val chroma = mx - mn
            if (chroma > 28) {
                strongColor++
            } else if (chroma > 14) {
                mildColor++
            }
            sampled++
            i += step
        }
        return sampled > 0 && strongColor * 2000 <= sampled && mildColor * 1000 <= sampled * 15
    }

    fun release() = synchronized(lock) {
        releaseLocked()
    }

    private fun releaseLocked() {
        try {
            session?.close()
        } catch (_: Throwable) {
        }
        session = null
        loadedAssetPath = null
        activeBackendLabel = ""
        progressPct.set(0)
    }
}
