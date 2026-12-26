package eu.kanade.tachiyomi.util.upscale

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtLoggingLevel
import ai.onnxruntime.OrtSession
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
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.min

/**
 * Qualcomm Hexagon HTP (V73 / V75) NPU upscaler powered by ONNX Runtime QNN Execution Provider.
 * - Runs static 272x272 -> 544x544 FP16 inference on Hexagon HMX in burst mode.
 * - Compiles and caches the QNN HTP context binary on first run so subsequent launches load in ~100ms.
 * - Enforces pure monochrome output on neutral B&W manga inputs (no chromatic tint).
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

    fun init(context: Context, onnxAssetPath: String): Boolean = synchronized(lock) {
        if (session != null && loadedAssetPath == onnxAssetPath) {
            return true
        }
        releaseLocked()

        val t0 = SystemClock.elapsedRealtime()
        try {
            val nativeLibDir = context.applicationInfo.nativeLibraryDir
            val htpBackendPath = File(nativeLibDir, "libQnnHtp.so").absolutePath
            if (!File(htpBackendPath).isFile) {
                Log.e(TAG, "libQnnHtp.so not found in $nativeLibDir")
                return false
            }

            // Critical on HyperOS/Android: system Zygote pre-sets ADSP_LIBRARY_PATH without nativeLibDir,
            // causing FastRPC to load the ROM's older /vendor/lib/rfsa/adsp/libQnnHtpV73Skel.so instead
            // of our bundled QNN 2.42 Skel -> Stub/Skel mismatch (QNN_DEVICE_ERROR_INVALID_CONFIG).
            val dspPath = "$nativeLibDir;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"
            try {
                Os.setenv("ADSP_LIBRARY_PATH", dspPath, true)
                Log.d(TAG, "Set ADSP_LIBRARY_PATH=$dspPath")
            } catch (t: Throwable) {
                Log.w(TAG, "Os.setenv ADSP_LIBRARY_PATH failed", t)
            }

            val modelDir = File(context.cacheDir, "upscale_npu_models").apply { mkdirs() }
            val ortEnv = env ?: OrtEnvironment.getEnvironment().also { env = it }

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

            var activeProfile = ""
            var loadedCachedCtx = false
            var sess: OrtSession? = null
            var lastError: Throwable? = null

            for ((idx, cand) in candidates.withIndex()) {
                val onnxFile = File(modelDir, File(cand.assetPath).name)
                if (!onnxFile.isFile || onnxFile.length() <= 0L) {
                    try {
                        val tmp = File(modelDir, "${onnxFile.name}.tmp")
                        context.assets.open(cand.assetPath).use { input ->
                            tmp.outputStream().use { output -> input.copyTo(output) }
                        }
                        tmp.renameTo(onnxFile)
                    } catch (t: Throwable) {
                        Log.w(TAG, "Asset ${cand.assetPath} missing, skipping candidate ${cand.name}")
                        continue
                    }
                }

                val ctxFile = File(modelDir, "${onnxFile.nameWithoutExtension}_${cand.name}_${CONTEXT_CACHE_VERSION}_ctx.onnx")
                val useCachedCtx = ctxFile.isFile && ctxFile.length() > 0L
                val verboseLog = idx > 0
                try {
                    sess = if (useCachedCtx) {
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
                    activeProfile = cand.name
                    loadedCachedCtx = useCachedCtx
                    break
                } catch (t: Throwable) {
                    lastError = t
                    Log.w(TAG, "QNN candidate '${cand.name}' failed: ${t.message}")
                }
            }

            if (sess == null) {
                throw lastError ?: IllegalStateException("All QNN HTP candidates failed")
            }

            session = sess
            loadedAssetPath = onnxAssetPath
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

            val elapsed = SystemClock.elapsedRealtime() - t0
            Log.d(
                TAG,
                "Hexagon HTP NPU session ready in ${elapsed}ms (profile=$activeProfile, cachedCtx=$loadedCachedCtx, inputs=${sess.inputNames}, outputs=${sess.outputNames})",
            )
            true
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to initialize Hexagon HTP NPU session", t)
            releaseLocked()
            false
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
            "Hexagon HTP NPU upscale ${w}x${h} -> ${outW}x${outH} tiles=$totalTiles total=${totalMs}ms (htp_infer=${inferTimeMs}ms, neon=$useNativeNeon, mono=$isMono)",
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
        progressPct.set(0)
    }
}
