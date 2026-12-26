package eu.kanade.tachiyomi.util.upscale

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Handler
import android.os.Looper
import android.os.Process
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelChildren
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import okio.Buffer
import okio.BufferedSource
import java.io.ByteArrayOutputStream
import java.io.File
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.max
import kotlin.math.min

/**
 * Manga AI Super-Resolution orchestrator tuned for Snapdragon 7+ Gen 3 (Adreno 732, 8GB RAM).
 * - Uses NCNN-Vulkan (Real-ESRGAN / waifu2x UpConv7 / Real-CUGAN Pro / Custom NCNN) or GLES3 Anime4K CNN.
 * - Uses Aidoku-style single-page caching so single-page and double-page spreads share 100% of cache.
 * - Strictly prioritizes the currently visible foreground page, promoting in-flight preloads of the
 *   same page instead of aborting completed work.
 */
object MangaUpscaler {
    private const val TAG = "MangaUpscaler"
    private const val SESSION_SLIDING_CACHE_BYTES = 64L * 1024L * 1024L
    private const val MAX_OUTPUT_DIMENSION = 8192
    private const val MAX_OUTPUT_PIXELS = 24_000_000L

    @Volatile
    private var cacheLimitMbSetting: Int = 0

    @Volatile
    private var maxCacheBytes: Long = SESSION_SLIDING_CACHE_BYTES

    fun setCacheLimitMb(limitMb: Int) {
        cacheLimitMbSetting = limitMb
        maxCacheBytes = if (limitMb <= 0) {
            SESSION_SLIDING_CACHE_BYTES
        } else {
            limitMb.toLong() * 1024L * 1024L
        }
    }

    /**
     * Called when leaving the reader: if user selected session-only mode (limitMb == 0),
     * clears all upscaled files so app storage never bloats (Aidoku-style zero disk footprint).
     */
    fun onReaderExit(context: Context) {
        cancelLookahead()
        if (cacheLimitMbSetting <= 0) {
            clearCache(context)
        } else {
            trimCacheIfNeeded(context)
        }
    }

    data class LookaheadTask(
        val keyHint: String,
        val isSpread: Boolean = false,
        val bytesProvider: suspend () -> ByteArray?,
        val onCompleted: (() -> Unit)? = null,
    )

    private val mainHandler = Handler(Looper.getMainLooper())
    private val clearUiBusyRunnable = Runnable {
        if (UpscaleNative.isLoaded) {
            UpscaleNative.nativeSetUiBusy(false)
        }
        QnnNpuUpscaler.setUiBusy(false)
    }

    /**
     * Pauses Vulkan/NPU tile submission while the user is touching/scrolling so 120Hz UI stays smooth.
     */
    fun onUserTouch(touching: Boolean) {
        mainHandler.removeCallbacks(clearUiBusyRunnable)
        if (touching) {
            if (UpscaleNative.isLoaded) UpscaleNative.nativeSetUiBusy(true)
            QnnNpuUpscaler.setUiBusy(true)
        } else {
            mainHandler.postDelayed(clearUiBusyRunnable, 220L)
        }
    }

    @OptIn(ExperimentalCoroutinesApi::class)
    private val gpuDispatcher = Dispatchers.IO.limitedParallelism(1)
    private val preloadScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val uiProgressScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val engineMutex = Mutex()

    private val settingsGeneration = AtomicLong(0L)
    private val foregroundWaiting = AtomicInteger(0)
    private val foregroundCountFlow = MutableStateFlow(0)
    private val nextJobToken = AtomicLong(0L)
    private val runningJobToken = AtomicLong(0L)
    private val runningIsPreload = AtomicBoolean(false)
    private val runningCacheKey = AtomicReference<String?>(null)

    @Volatile
    private var lookaheadJob: Job? = null

    @Volatile
    private var activeModelId: String? = null

    @Volatile
    private var activeUsesNpu: Boolean = false

    private fun abortActiveInference() {
        if (UpscaleNative.isLoaded) {
            UpscaleNative.nativeAbort()
        }
        QnnNpuUpscaler.abort()
    }

    private fun currentEngineProgress(): Int =
        if (activeUsesNpu) QnnNpuUpscaler.getProgress()
        else if (UpscaleNative.isLoaded) UpscaleNative.nativeGetProgress()
        else 0

    /**
     * Immediately aborts any in-flight inference and clears queued preloads when upscale settings
     * (enabled / model / threshold) change, so the new model takes effect without waiting.
     */
    fun onSettingsChanged() {
        settingsGeneration.incrementAndGet()
        cancelLookahead()
        abortActiveInference()
    }

    /**
     * Cancels queued background lookahead without disturbing a running foreground page.
     */
    fun cancelLookahead() {
        lookaheadJob?.cancel()
        lookaheadJob = null
        preloadScope.coroutineContext.cancelChildren()
        if (runningIsPreload.get()) {
            abortActiveInference()
        }
    }

    private fun cacheDir(context: Context): File =
        File(context.cacheDir, "upscale_cache").apply { mkdirs() }

    private fun modelCacheDir(context: Context): File =
        File(context.cacheDir, "upscale_models").apply { mkdirs() }

    private fun sanitizeModelId(id: String): String =
        id.replace(Regex("[^a-zA-Z0-9._-]"), "_")

    private fun computeKey(bytes: ByteArray, model: UpscaleModelSpec): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
        val hex = StringBuilder(digest.size * 2)
        for (b in digest) {
            hex.append(String.format("%02x", b))
        }
        return "${sanitizeModelId(model.id)}_${hex.substring(0, 24)}.jpg"
    }

    fun computeCacheKey(bytes: ByteArray, model: UpscaleModelSpec): String = computeKey(bytes, model)

    /**
     * Synchronously promotes an in-flight background preload matching [cacheKey] to foreground so
     * cancelling the old lookahead queue will NOT abort work that is already in progress for the
     * newly selected visible page.
     */
    fun promoteIfRunning(cacheKey: String): Boolean {
        if (runningCacheKey.get() == cacheKey) {
            runningIsPreload.set(false)
            return true
        }
        return false
    }

    fun getCachedBytes(context: Context, imageBytes: ByteArray, model: UpscaleModelSpec): ByteArray? {
        val file = File(cacheDir(context), computeKey(imageBytes, model))
        if (!file.isFile || file.length() <= 0L) return null
        file.setLastModified(System.currentTimeMillis())
        return try {
            file.readBytes()
        } catch (_: Throwable) {
            null
        }
    }

    fun getCachedSource(context: Context, imageBytes: ByteArray, model: UpscaleModelSpec): BufferedSource? {
        val bytes = getCachedBytes(context, imageBytes, model) ?: return null
        return Buffer().write(bytes)
    }

    fun isCached(context: Context, imageBytes: ByteArray, model: UpscaleModelSpec): Boolean {
        val file = File(cacheDir(context), computeKey(imageBytes, model))
        return file.isFile && file.length() > 0L
    }

    private fun checkEligibility(
        imageBytes: ByteArray,
        maxShortSidePx: Int,
        scale: Int,
        isSpread: Boolean = false,
    ): Pair<Int, Int>? {
        val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size, opts)
        val w = opts.outWidth
        val h = opts.outHeight
        if (w <= 32 || h <= 32) return null

        val effectiveWidth = if (isSpread && w > h) w / 2 else w
        val shortSide = min(effectiveWidth, h)
        if (maxShortSidePx > 0 && shortSide >= maxShortSidePx) {
            return null
        }

        val outW = w.toLong() * scale
        val outH = h.toLong() * scale
        if (max(outW, outH) > MAX_OUTPUT_DIMENSION || outW * outH > MAX_OUTPUT_PIXELS) {
            return null
        }
        return w to h
    }

    /**
     * Upscales [imageBytes] with [model] if eligible and returns the JPEG bytes, or null if skipped /
     * cancelled / failed.
     */
    suspend fun upscaleToBytes(
        context: Context,
        imageBytes: ByteArray,
        model: UpscaleModelSpec,
        maxShortSidePx: Int,
        isSpread: Boolean = false,
        isPreload: Boolean = false,
        onProgress: ((Int) -> Unit)? = null,
    ): ByteArray? {
        if (!UpscaleNative.isLoaded) return null
        if (imageBytes.isEmpty()) return null

        val startGen = settingsGeneration.get()

        checkEligibility(imageBytes, maxShortSidePx, model.scale, isSpread) ?: return null

        val cacheKey = computeKey(imageBytes, model)
        getCachedBytes(context, imageBytes, model)?.let { return it }

        if (isPreload && foregroundWaiting.get() > 0) {
            return null
        }

        var promotedProgressPoller: Job? = null
        if (!isPreload) {
            val count = foregroundWaiting.incrementAndGet()
            foregroundCountFlow.value = count
            val inFlightKey = runningCacheKey.get()
            if (inFlightKey == cacheKey) {
                runningIsPreload.set(false)
                if (onProgress != null && !model.isAnime4K) {
                    promotedProgressPoller = uiProgressScope.launch {
                        var lastPct = -1
                        while (isActive && runningCacheKey.get() == cacheKey) {
                            val pct = currentEngineProgress()
                            if (pct in 1..99 && pct != lastPct) {
                                lastPct = pct
                                onProgress(pct)
                            }
                            delay(200L)
                        }
                    }
                }
            } else if (runningIsPreload.get()) {
                abortActiveInference()
            }
        }

        return try {
            withContext(gpuDispatcher) {
                currentCoroutineContext().ensureActive()
                if (settingsGeneration.get() != startGen) return@withContext null
                if (isPreload && foregroundWaiting.get() > 0) return@withContext null

                getCachedBytes(context, imageBytes, model)?.let { return@withContext it }

                val cacheFile = File(cacheDir(context), cacheKey)
                engineMutex.withLock {
                    promotedProgressPoller?.cancel()
                    promotedProgressPoller = null
                    currentCoroutineContext().ensureActive()
                    if (settingsGeneration.get() != startGen) return@withLock null
                    if (isPreload && foregroundWaiting.get() > 0) return@withLock null

                    getCachedBytes(context, imageBytes, model)?.let { return@withLock it }

                    try {
                        Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
                    } catch (_: Throwable) {
                    }
                    if (!ensureModelLoaded(context, model)) {
                        return@withLock null
                    }
                    if (settingsGeneration.get() != startGen) return@withLock null

                    val decodeOpts = BitmapFactory.Options().apply {
                        inPreferredConfig = Bitmap.Config.ARGB_8888
                        inMutable = false
                    }
                    val srcBitmap = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size, decodeOpts)
                        ?: return@withLock null

                    val myToken = nextJobToken.incrementAndGet()
                    runningIsPreload.set(isPreload)
                    runningCacheKey.set(cacheKey)
                    runningJobToken.set(myToken)
                    val cancelHandle = currentCoroutineContext()[Job]?.invokeOnCompletion {
                        if (runningJobToken.get() == myToken && (!isPreload || runningIsPreload.get())) {
                            abortActiveInference()
                        }
                    }

                    var progressPoller: Job? = null
                    if (!isPreload && onProgress != null && !model.isAnime4K) {
                        progressPoller = uiProgressScope.launch {
                            var lastPct = -1
                            while (isActive && runningJobToken.get() == myToken) {
                                val pct = currentEngineProgress()
                                if (pct in 1..99 && pct != lastPct) {
                                    lastPct = pct
                                    onProgress(pct)
                                }
                                delay(220L)
                            }
                        }
                    }

                    var outBitmap: Bitmap? = null
                    try {
                        if (activeUsesNpu) {
                            QnnNpuUpscaler.clearAbort()
                        } else {
                            UpscaleNative.nativeClearAbort()
                        }
                        if (settingsGeneration.get() != startGen) return@withLock null
                        if (isPreload && foregroundWaiting.get() > 0) return@withLock null

                        outBitmap = when {
                            activeUsesNpu -> QnnNpuUpscaler.process(srcBitmap)
                            model.isAnime4K -> UpscaleNative.nativeProcessAnime4K(srcBitmap)
                            else -> UpscaleNative.nativeProcessNcnn(srcBitmap)
                        }
                        if (outBitmap == null || outBitmap.isRecycled) {
                            return@withLock null
                        }

                        val outBytes = encodeBitmap(outBitmap)
                        if (outBytes.isEmpty()) return@withLock null

                        try {
                            val tmp = File(cacheFile.parentFile, "${cacheFile.name}.tmp")
                            tmp.writeBytes(outBytes)
                            tmp.renameTo(cacheFile)
                            trimCacheIfNeeded(context)
                        } catch (t: Throwable) {
                            Log.w(TAG, "Cache write failed", t)
                        }

                        outBytes
                    } catch (t: Throwable) {
                        Log.e(TAG, "Upscale failed for ${model.id}", t)
                        null
                    } finally {
                        progressPoller?.cancel()
                        cancelHandle?.dispose()
                        runningJobToken.compareAndSet(myToken, 0L)
                        runningCacheKey.compareAndSet(cacheKey, null)
                        runningIsPreload.set(false)
                        if (outBitmap != null && outBitmap !== srcBitmap && !outBitmap.isRecycled) {
                            outBitmap.recycle()
                        }
                        if (!srcBitmap.isRecycled) {
                            srcBitmap.recycle()
                        }
                    }
                }
            }
        } finally {
            promotedProgressPoller?.cancel()
            if (!isPreload) {
                val count = foregroundWaiting.decrementAndGet().coerceAtLeast(0)
                foregroundCountFlow.value = count
            }
        }
    }

    suspend fun upscale(
        context: Context,
        imageBytes: ByteArray,
        model: UpscaleModelSpec,
        maxShortSidePx: Int,
        isSpread: Boolean = false,
        isPreload: Boolean = false,
        onProgress: ((Int) -> Unit)? = null,
    ): BufferedSource? {
        val bytes = upscaleToBytes(
            context = context,
            imageBytes = imageBytes,
            model = model,
            maxShortSidePx = maxShortSidePx,
            isSpread = isSpread,
            isPreload = isPreload,
            onProgress = onProgress,
        ) ?: return null
        return Buffer().write(bytes)
    }

    /**
     * Schedules an ordered lookahead queue of upcoming single pages to pre-upscale into disk cache
     * whenever no foreground page needs the GPU.
     */
    fun scheduleLookahead(
        context: Context,
        tasks: List<LookaheadTask>,
        model: UpscaleModelSpec,
        maxShortSidePx: Int,
    ) {
        if (!UpscaleNative.isLoaded) return
        val appCtx = context.applicationContext
        val startGen = settingsGeneration.get()

        lookaheadJob?.cancel()
        if (tasks.isEmpty()) return

        lookaheadJob = preloadScope.launch {
            for (task in tasks) {
                ensureActive()
                if (settingsGeneration.get() != startGen) break

                if (foregroundCountFlow.value > 0) {
                    foregroundCountFlow.first { it == 0 }
                }
                ensureActive()
                if (settingsGeneration.get() != startGen) break

                val bytes = try {
                    task.bytesProvider()
                } catch (_: Throwable) {
                    null
                } ?: continue

                ensureActive()
                if (settingsGeneration.get() != startGen) break

                if (isCached(appCtx, bytes, model)) {
                    task.onCompleted?.invoke()
                    continue
                }

                if (foregroundCountFlow.value > 0) {
                    foregroundCountFlow.first { it == 0 }
                }
                ensureActive()
                if (settingsGeneration.get() != startGen) break

                val result = upscaleToBytes(
                    context = appCtx,
                    imageBytes = bytes,
                    model = model,
                    maxShortSidePx = maxShortSidePx,
                    isSpread = task.isSpread,
                    isPreload = true,
                )
                if (result != null) {
                    Log.d(TAG, "Lookahead cached ${task.keyHint} (${model.id})")
                    task.onCompleted?.invoke()
                } else if (foregroundCountFlow.value > 0 && settingsGeneration.get() == startGen) {
                    foregroundCountFlow.first { it == 0 }
                    ensureActive()
                    if (settingsGeneration.get() != startGen) break
                    if (!isCached(appCtx, bytes, model)) {
                        val retry = upscaleToBytes(
                            context = appCtx,
                            imageBytes = bytes,
                            model = model,
                            maxShortSidePx = maxShortSidePx,
                            isSpread = task.isSpread,
                            isPreload = true,
                        )
                        if (retry != null) {
                            Log.d(TAG, "Lookahead cached (retry) ${task.keyHint} (${model.id})")
                            task.onCompleted?.invoke()
                        }
                    } else {
                        task.onCompleted?.invoke()
                    }
                }
            }
        }
    }

    private fun ensureModelLoaded(context: Context, model: UpscaleModelSpec): Boolean {
        if (activeModelId == model.id) return true

        var usedNpu = false
        val ok = if (model.isNpu) {
            if (QnnNpuUpscaler.init(context, model.onnxAssetPath)) {
                usedNpu = true
                // Free Vulkan/GLES native engines while running on Hexagon NPU
                if (UpscaleNative.isLoaded) UpscaleNative.nativeDestroy()
                true
            } else {
                Log.w(TAG, "Hexagon NPU unavailable; automatically falling back to Vulkan GPU for ${model.id}")
                loadNcnnModel(context, model)
            }
        } else {
            QnnNpuUpscaler.release()
            if (model.isAnime4K) {
                loadAnime4K(context, model)
            } else {
                loadNcnnModel(context, model)
            }
        }

        activeUsesNpu = ok && usedNpu
        activeModelId = if (ok) model.id else null
        return ok
    }

    private fun loadAnime4K(context: Context, model: UpscaleModelSpec): Boolean {
        return try {
            val dir = File(modelCacheDir(context), sanitizeModelId(model.id)).apply { mkdirs() }
            val paths = model.shaderFiles.map { filename ->
                extractAsset(context, "${model.assetDir}/$filename", File(dir, filename)).absolutePath
            }.toTypedArray()
            UpscaleNative.nativeInitAnime4K(paths)
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to init Anime4K CNN upscaler", t)
            false
        }
    }

    private fun loadNcnnModel(context: Context, model: UpscaleModelSpec): Boolean {
        return try {
            val paramPath: String
            val binPath: String
            if (model.isCustom) {
                paramPath = model.customParamPath!!
                binPath = model.customBinPath!!
            } else {
                val dir = File(modelCacheDir(context), sanitizeModelId(model.id)).apply { mkdirs() }
                val paramFile = extractAsset(context, "${model.assetDir}/${model.modelStem}.param", File(dir, "${model.modelStem}.param"))
                val binFile = extractAsset(context, "${model.assetDir}/${model.modelStem}.bin", File(dir, "${model.modelStem}.bin"))
                paramPath = paramFile.absolutePath
                binPath = binFile.absolutePath
            }
            UpscaleNative.nativeInitNcnn(
                paramPath = paramPath,
                binPath = binPath,
                scale = model.scale,
                prepadding = model.prepadding,
                isRealCuganPro = model.isRealCuganPro,
                tileSize = model.tileSize,
                tileSleepMs = model.tileSleepMs,
            )
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to init NCNN model ${model.id}", t)
            false
        }
    }

    private fun extractAsset(context: Context, assetPath: String, target: File): File {
        if (target.isFile && target.length() > 0L) return target
        val tmp = File(target.parentFile, "${target.name}.tmp")
        context.assets.open(assetPath).use { input ->
            tmp.outputStream().use { output ->
                input.copyTo(output)
            }
        }
        tmp.renameTo(target)
        return target
    }

    private fun encodeBitmap(bitmap: Bitmap): ByteArray {
        val baos = ByteArrayOutputStream(256 * 1024)
        // JPEG 85 preserves crisp manga ink & screentones while cutting disk cache size ~45% vs Q92
        bitmap.compress(Bitmap.CompressFormat.JPEG, 85, baos)
        return baos.toByteArray()
    }

    private fun trimCacheIfNeeded(context: Context) {
        val limit = maxCacheBytes
        val dir = cacheDir(context)
        val files = dir.listFiles()?.filter { it.isFile && !it.name.endsWith(".tmp") } ?: return
        var total = files.sumOf { it.length() }
        if (total <= limit) return
        val sorted = files.sortedBy { it.lastModified() }
        for (f in sorted) {
            if (total <= limit * 8 / 10) break
            val len = f.length()
            if (f.delete()) {
                total -= len
            }
        }
    }

    fun getCacheSizeBytes(context: Context): Long {
        val dir = cacheDir(context)
        return dir.listFiles()?.filter { it.isFile }?.sumOf { it.length() } ?: 0L
    }

    fun clearCache(context: Context) {
        val dir = cacheDir(context)
        dir.listFiles()?.forEach { it.delete() }
    }

    fun release() {
        onSettingsChanged()
        QnnNpuUpscaler.release()
        if (UpscaleNative.isLoaded) {
            UpscaleNative.nativeDestroy()
        }
        activeUsesNpu = false
        activeModelId = null
    }
}
