package eu.kanade.tachiyomi.ui.reader.viewer.pager

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Rect
import android.view.LayoutInflater
import androidx.annotation.ColorInt
import androidx.core.graphics.createBitmap
import androidx.core.view.isVisible
import eu.kanade.presentation.util.formattedMessage
import eu.kanade.tachiyomi.databinding.ReaderErrorBinding
import eu.kanade.tachiyomi.source.model.Page
import eu.kanade.tachiyomi.ui.reader.model.InsertPage
import eu.kanade.tachiyomi.ui.reader.model.ReaderPage
import eu.kanade.tachiyomi.ui.reader.viewer.ReaderPageImageView
import eu.kanade.tachiyomi.ui.reader.viewer.ReaderProgressIndicator
import eu.kanade.tachiyomi.ui.webview.WebViewActivity
import eu.kanade.tachiyomi.util.upscale.MangaUpscaler
import eu.kanade.tachiyomi.util.upscale.UpscaleModelRegistry
import eu.kanade.tachiyomi.util.upscale.UpscaleModelSpec
import eu.kanade.tachiyomi.widget.ViewPagerAdapter
import java.io.ByteArrayOutputStream
import kotlinx.coroutines.Job
import kotlinx.coroutines.MainScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import kotlinx.coroutines.supervisorScope
import logcat.LogPriority
import okio.Buffer
import okio.BufferedSource
import tachiyomi.core.common.i18n.stringResource
import tachiyomi.core.common.util.lang.launchIO
import tachiyomi.core.common.util.lang.withIOContext
import tachiyomi.core.common.util.lang.withUIContext
import tachiyomi.core.common.util.system.ImageUtil
import tachiyomi.core.common.util.system.logcat
import tachiyomi.decoder.ImageDecoder
import tachiyomi.i18n.MR
import kotlin.math.max

/**
 * View of the ViewPager that contains a page of a chapter.
 */
@SuppressLint("ViewConstructor")
class PagerPageHolder(
    readerThemedContext: Context,
    val viewer: PagerViewer,
    val page: ReaderPage,
    private var extraPage: ReaderPage? = null,
    // KMK -->
    @ColorInt private val seedColor: Int? = null,
    // KMK <--
) : ReaderPageImageView(readerThemedContext), ViewPagerAdapter.PositionableView {

    /**
     * Item that identifies this view. Needed by the adapter to not recreate views.
     */
    override val item
        get() = page to extraPage

    /**
     * Loading progress bar to indicate the current progress.
     */
    private var progressIndicator: ReaderProgressIndicator? = null // = ReaderProgressIndicator(readerThemedContext)

    /**
     * Error layout to show when the image fails to load.
     */
    private var errorLayout: ReaderErrorBinding? = null

    private val scope = MainScope()

    /**
     * Job for loading the page and processing changes to the page's status.
     */
    private var loadJob: Job? = null

    /**
     * Job for loading the page.
     */
    private var extraLoadJob: Job? = null

    private var upscaleJob: Job? = null

    private var pendingPage1Bytes: ByteArray? = null
    private var pendingPage2Bytes: ByteArray? = null
    private var pendingPage1Key: String? = null
    private var pendingPage2Key: String? = null
    private var pendingUpscaleConfig: Config? = null
    private var pendingUpscaleModel: UpscaleModelSpec? = null
    private var pendingUpscaleMaxShortSide: Int = 1600

    init {
        loadJob = scope.launch { loadPageAndProcessStatus(1) }
        // SY -->
        extraLoadJob = scope.launch { loadPageAndProcessStatus(2) }
        // SY <--
    }

    /**
     * Called when this view is detached from the window. Unsubscribes any active subscription.
     */
    override fun onDetachedFromWindow() {
        super.onDetachedFromWindow()
        loadJob?.cancel()
        loadJob = null
        extraLoadJob?.cancel()
        extraLoadJob = null
        upscaleJob?.cancel()
        upscaleJob = null
        pendingPage1Bytes = null
        pendingPage2Bytes = null
        pendingPage1Key = null
        pendingPage2Key = null
        pendingUpscaleConfig = null
        pendingUpscaleModel = null
    }

    override fun onPageSelected(forward: Boolean) {
        super.onPageSelected(forward)
        if (viewer.config.upscaleEnabled && pendingPage1Bytes != null && upscaleJob?.isActive != true) {
            pendingPage1Key?.let { MangaUpscaler.promoteIfRunning(it) }
            pendingPage2Key?.let { MangaUpscaler.promoteIfRunning(it) }
            startForegroundUpscale()
        }
    }

    /**
     * Cancels an active foreground upscale when the user has flipped away to another screen so
     * skipped pages never pile up in the GPU queue.
     */
    fun cancelForegroundUpscale() {
        if (upscaleJob?.isActive == true) {
            upscaleJob?.cancel()
            upscaleJob = null
            showUpscaleStatus(null)
        }
    }

    /**
     * Called when background lookahead finishes caching this off-screen page (or both pages of a
     * double-page spread) so it upgrades in memory before the user even flips to it.
     */
    fun tryApplyCachedUpscale() {
        val bytes1 = pendingPage1Bytes ?: return
        val bytes2 = pendingPage2Bytes
        val cfg = pendingUpscaleConfig ?: return
        val model = pendingUpscaleModel ?: return
        if (!isAttachedToWindow || upscaleJob?.isActive == true) return
        scope.launch {
            val readySource = withIOContext {
                if (bytes2 == null) {
                    MangaUpscaler.getCachedSource(context.applicationContext, bytes1, model)
                } else {
                    val up1 = MangaUpscaler.getCachedBytes(context.applicationContext, bytes1, model)
                    val up2 = MangaUpscaler.getCachedBytes(context.applicationContext, bytes2, model)
                    if (up1 != null && up2 != null) {
                        mergeUpscaledJpeg(up1, up2, model.scale)
                    } else {
                        null
                    }
                }
            }
            if (readySource != null && isAttachedToWindow && pendingPage1Bytes === bytes1 && pendingPage2Bytes === bytes2) {
                pendingPage1Bytes = null
                pendingPage2Bytes = null
                pendingPage1Key = null
                pendingPage2Key = null
                setImage(readySource, false, cfg)
                markUpscaled(model.badgeLabel)
            }
        }
    }

    private fun startForegroundUpscale() {
        val bytes1 = pendingPage1Bytes ?: return
        val bytes2 = pendingPage2Bytes
        val cfg = pendingUpscaleConfig ?: return
        val model = pendingUpscaleModel ?: return
        val maxShortSide = pendingUpscaleMaxShortSide

        upscaleJob?.cancel()
        upscaleJob = scope.launch {
            if (bytes2 == null) {
                // Single-page upscale path
                val cached = withIOContext {
                    MangaUpscaler.getCachedSource(context.applicationContext, bytes1, model)
                }
                if (cached != null && isAttachedToWindow) {
                    pendingPage1Bytes = null
                    pendingPage1Key = null
                    setImage(cached, false, cfg)
                    markUpscaled(model.badgeLabel)
                    viewer.scheduleUpscaleLookahead()
                    return@launch
                }

                showUpscaleStatus("${model.shortName} 超分中…")
                val upscaled = MangaUpscaler.upscale(
                    context = context.applicationContext,
                    imageBytes = bytes1,
                    model = model,
                    maxShortSidePx = maxShortSide,
                    isSpread = false,
                    isPreload = false,
                    onProgress = { pct ->
                        if (isAttachedToWindow) {
                            showUpscaleStatus("${model.shortName} 超分中 ${pct}%")
                        }
                    },
                )
                if (upscaled != null && isAttachedToWindow) {
                    pendingPage1Bytes = null
                    pendingPage1Key = null
                    setImage(upscaled, false, cfg)
                    markUpscaled(model.badgeLabel)
                    viewer.scheduleUpscaleLookahead()
                } else if (isAttachedToWindow) {
                    showUpscaleStatus(null)
                }
            } else {
                // Aidoku-style double-page spread: upscale each individual page & share single-page cache
                showUpscaleStatus("${model.shortName} 超分中 1/2…")
                val up1 = MangaUpscaler.upscaleToBytes(
                    context = context.applicationContext,
                    imageBytes = bytes1,
                    model = model,
                    maxShortSidePx = maxShortSide,
                    isSpread = false,
                    isPreload = false,
                    onProgress = { pct ->
                        if (isAttachedToWindow) {
                            showUpscaleStatus("${model.shortName} 1/2 (${pct}%)")
                        }
                    },
                )
                if (!isAttachedToWindow) return@launch

                showUpscaleStatus("${model.shortName} 超分中 2/2…")
                val up2 = MangaUpscaler.upscaleToBytes(
                    context = context.applicationContext,
                    imageBytes = bytes2,
                    model = model,
                    maxShortSidePx = maxShortSide,
                    isSpread = false,
                    isPreload = false,
                    onProgress = { pct ->
                        if (isAttachedToWindow) {
                            showUpscaleStatus("${model.shortName} 2/2 (${pct}%)")
                        }
                    },
                )
                if (!isAttachedToWindow) return@launch

                if (up1 != null || up2 != null) {
                    val merged = withIOContext {
                        mergeUpscaledJpeg(up1 ?: bytes1, up2 ?: bytes2, model.scale)
                    }
                    if (merged != null && isAttachedToWindow) {
                        pendingPage1Bytes = null
                        pendingPage2Bytes = null
                        pendingPage1Key = null
                        pendingPage2Key = null
                        setImage(merged, false, cfg)
                        markUpscaled(model.badgeLabel)
                        viewer.scheduleUpscaleLookahead()
                        return@launch
                    }
                }
                if (isAttachedToWindow) {
                    showUpscaleStatus(null)
                }
            }
        }
    }

    private fun mergeUpscaledJpeg(
        bytes1: ByteArray,
        bytes2: ByteArray,
        scale: Int,
    ): BufferedSource? {
        val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
        val bmp1 = BitmapFactory.decodeByteArray(bytes1, 0, bytes1.size, opts) ?: return null
        val bmp2 = BitmapFactory.decodeByteArray(bytes2, 0, bytes2.size, opts)
        if (bmp2 == null) {
            bmp1.recycle()
            return null
        }

        val isLTR = (viewer !is R2LPagerViewer) xor viewer.config.invertDoublePages
        val baseMargin = calculateCenterMargin(bmp1.height / scale, bmp2.height / scale)
        val centerMargin = baseMargin * scale
        val maxHeight = max(bmp1.height, bmp2.height)
        val outWidth = bmp1.width + bmp2.width + centerMargin

        var result: Bitmap? = null
        return try {
            result = createBitmap(outWidth, maxHeight)
            val canvas = Canvas(result)
            canvas.drawColor(viewer.config.pageCanvasColor)

            val rect1 = Rect(
                if (isLTR) 0 else bmp2.width + centerMargin,
                (maxHeight - bmp1.height) / 2,
                (if (isLTR) 0 else bmp2.width + centerMargin) + bmp1.width,
                bmp1.height + (maxHeight - bmp1.height) / 2,
            )
            canvas.drawBitmap(bmp1, Rect(0, 0, bmp1.width, bmp1.height), rect1, null)

            val rect2 = Rect(
                if (!isLTR) 0 else bmp1.width + centerMargin,
                (maxHeight - bmp2.height) / 2,
                (if (!isLTR) 0 else bmp1.width + centerMargin) + bmp2.width,
                bmp2.height + (maxHeight - bmp2.height) / 2,
            )
            canvas.drawBitmap(bmp2, Rect(0, 0, bmp2.width, bmp2.height), rect2, null)

            // Recycle inputs BEFORE JPEG encode to halve peak heap usage
            bmp1.recycle()
            bmp2.recycle()

            val baos = ByteArrayOutputStream(1024 * 1024)
            result.compress(Bitmap.CompressFormat.JPEG, 92, baos)
            Buffer().write(baos.toByteArray())
        } catch (t: Throwable) {
            logcat(LogPriority.ERROR, t) { "Failed to merge upscaled spread" }
            null
        } finally {
            if (!bmp1.isRecycled) bmp1.recycle()
            if (!bmp2.isRecycled) bmp2.recycle()
            if (result != null && !result.isRecycled) result.recycle()
        }
    }

    private fun initProgressIndicator() {
        if (progressIndicator == null) {
            progressIndicator = ReaderProgressIndicator(
                context = context,
                // KMK -->
                seedColor = seedColor,
                // KMK <--
            )
            addView(progressIndicator)
        }
    }

    /**
     * Loads the page and processes changes to the page's status.
     *
     * Returns immediately if the page has no PageLoader.
     * Otherwise, this function does not return. It will continue to process status changes until
     * the Job is cancelled.
     */
    private suspend fun loadPageAndProcessStatus(pageIndex: Int) {
        // SY -->
        val page = if (pageIndex == 1) page else extraPage
        page ?: return
        // SY <--
        val loader = page.chapter.pageLoader ?: return
        supervisorScope {
            launchIO {
                loader.loadPage(page)
            }
            page.statusFlow.collectLatest { state ->
                when (state) {
                    Page.State.Queue -> setQueued()
                    Page.State.LoadPage -> setLoading()
                    Page.State.DownloadImage -> {
                        setDownloading()
                        page.progressFlow.collectLatest { value ->
                            progressIndicator?.setProgress(value)
                        }
                    }
                    Page.State.Ready -> setImage()
                    is Page.State.Error -> setError(state.error)
                }
            }
        }
    }

    /**
     * Called when the page is queued.
     */
    private fun setQueued() {
        initProgressIndicator()
        progressIndicator?.show()
        removeErrorLayout()
    }

    /**
     * Called when the page is loading.
     */
    private fun setLoading() {
        initProgressIndicator()
        progressIndicator?.show()
        removeErrorLayout()
    }

    /**
     * Called when the page is downloading.
     */
    private fun setDownloading() {
        initProgressIndicator()
        progressIndicator?.show()
        removeErrorLayout()
    }

    /**
     * Called when the page is ready.
     */
    private suspend fun setImage() {
        if (extraPage == null) {
            progressIndicator?.setProgress(0)
        } else {
            progressIndicator?.setProgress(95)
        }

        val streamFn = page.stream ?: return
        val streamFn2 = extraPage?.stream

        try {
            val upscaleEnabled = viewer.config.upscaleEnabled
            val upscaleModel = UpscaleModelRegistry.resolve(context, viewer.config.upscaleModelId)
            val upscaleMaxShortSide = viewer.config.upscaleMaxShortSide
            val imageConfig = Config(
                zoomDuration = viewer.config.doubleTapAnimDuration,
                minimumScaleType = viewer.config.imageScaleType,
                cropBorders = viewer.config.imageCropBorders,
                zoomStartPosition = viewer.config.imageZoomType,
                landscapeZoom = viewer.config.landscapeZoom,
                // KMK -->
                disableZoomIn = viewer.config.disableZoomIn,
                doubleTapZoom = viewer.config.doubleTapZoom,
                landscapeZoomScaleType = viewer.config.landscapeZoomScaleType,
                // KMK <--
            )

            var localPending1: ByteArray? = null
            var localPending2: ByteArray? = null
            var localKey1: String? = null
            var localKey2: String? = null
            var hitUpscaleCache = false
            val (source, isAnimated, background) = withIOContext {
                streamFn().buffered(16).use { source ->
                    // SY -->
                    if (extraPage != null) {
                        streamFn2?.invoke()
                            ?.buffered(16)
                    } else {
                        null
                    }.use { source2 ->
                        val rawBuf1 = Buffer().readFrom(source)
                        val rawBuf2 = source2?.let { Buffer().readFrom(it) }

                        val canSinglePageSpread = upscaleEnabled &&
                            rawBuf2 != null &&
                            !viewer.config.dualPageSplit &&
                            !page.fullPage &&
                            !ImageUtil.isAnimatedAndSupported(rawBuf1) &&
                            !ImageUtil.isAnimatedAndSupported(rawBuf2)

                        var handledAsSpread = false
                        var spreadDisplay: BufferedSource? = null
                        if (canSinglePageSpread) {
                            val b1 = rawBuf1.peek().readByteArray()
                            val b2 = rawBuf2!!.peek().readByteArray()
                            val o1 = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                            val o2 = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                            BitmapFactory.decodeByteArray(b1, 0, b1.size, o1)
                            BitmapFactory.decodeByteArray(b2, 0, b2.size, o2)
                            if (o1.outHeight >= o1.outWidth && o2.outHeight >= o2.outWidth &&
                                o1.outWidth > 0 && o2.outWidth > 0
                            ) {
                                handledAsSpread = true
                                val cached1 = MangaUpscaler.getCachedBytes(context, b1, upscaleModel)
                                val cached2 = MangaUpscaler.getCachedBytes(context, b2, upscaleModel)
                                if (cached1 != null && cached2 != null) {
                                    val mergedUp = mergeUpscaledJpeg(cached1, cached2, upscaleModel.scale)
                                    if (mergedUp != null) {
                                        hitUpscaleCache = true
                                        spreadDisplay = mergedUp
                                    }
                                }
                                if (!hitUpscaleCache) {
                                    localPending1 = b1
                                    localPending2 = b2
                                    localKey1 = MangaUpscaler.computeCacheKey(b1, upscaleModel)
                                    localKey2 = MangaUpscaler.computeCacheKey(b2, upscaleModel)
                                    spreadDisplay = mergePages(rawBuf1, rawBuf2)
                                }
                            }
                        }

                        val isAnimated: Boolean
                        val displaySource: BufferedSource
                        if (handledAsSpread && spreadDisplay != null) {
                            isAnimated = false
                            displaySource = spreadDisplay
                        } else {
                            val itemSource = if (viewer.config.dualPageSplit) {
                                process(item.first, rawBuf1)
                            } else {
                                mergePages(rawBuf1, rawBuf2)
                            }
                            isAnimated = ImageUtil.isAnimatedAndSupported(itemSource)
                            displaySource = if (!isAnimated && upscaleEnabled) {
                                val rawBytes = itemSource.peek().readByteArray()
                                val cached = MangaUpscaler.getCachedSource(context, rawBytes, upscaleModel)
                                if (cached != null) {
                                    hitUpscaleCache = true
                                    cached
                                } else {
                                    localPending1 = rawBytes
                                    localKey1 = MangaUpscaler.computeCacheKey(rawBytes, upscaleModel)
                                    itemSource
                                }
                            } else {
                                itemSource
                            }
                        }
                        // SY <--
                        val background = if (!isAnimated && viewer.config.automaticBackground) {
                            ImageUtil.chooseBackground(context, displaySource.peek())
                        } else {
                            null
                        }
                        Triple(displaySource, isAnimated, background)
                    }
                }
            }
            withUIContext {
                setImage(source, isAnimated, imageConfig)
                if (!isAnimated) {
                    pageBackground = background
                }
                if (hitUpscaleCache) {
                    pendingPage1Bytes = null
                    pendingPage2Bytes = null
                    pendingPage1Key = null
                    pendingPage2Key = null
                    markUpscaled(upscaleModel.badgeLabel)
                } else {
                    pendingPage1Bytes = localPending1
                    pendingPage2Bytes = localPending2
                    pendingPage1Key = localKey1
                    pendingPage2Key = localKey2
                    pendingUpscaleConfig = imageConfig
                    pendingUpscaleModel = upscaleModel
                    pendingUpscaleMaxShortSide = upscaleMaxShortSide
                    showUpscaleStatus(null)
                }
                removeErrorLayout()
            }

            // Only the currently visible screen claims foreground GPU priority; off-screen
            // neighbors are handled in reading order by PagerViewer.scheduleUpscaleLookahead().
            if (upscaleEnabled && viewer.isCurrentPagePair(page, extraPage)) {
                if (pendingPage1Bytes != null) {
                    pendingPage1Key?.let { MangaUpscaler.promoteIfRunning(it) }
                    pendingPage2Key?.let { MangaUpscaler.promoteIfRunning(it) }
                    startForegroundUpscale()
                } else {
                    viewer.scheduleUpscaleLookahead()
                }
            }
        } catch (e: Throwable) {
            logcat(LogPriority.ERROR, e)
            withUIContext {
                setError(e)
            }
        }
    }

    private fun process(page: ReaderPage, imageSource: BufferedSource): BufferedSource {
        if (viewer.config.dualPageRotateToFit) {
            return rotateDualPage(imageSource)
        }

        if (!viewer.config.dualPageSplit) {
            return imageSource
        }

        if (page is InsertPage) {
            return splitInHalf(imageSource)
        }

        val isDoublePage = ImageUtil.isWideImage(imageSource)
        if (!isDoublePage) {
            return imageSource
        }

        onPageSplit(page)

        return splitInHalf(imageSource)
    }

    private fun rotateDualPage(imageSource: BufferedSource): BufferedSource {
        val isDoublePage = ImageUtil.isWideImage(imageSource)
        return if (isDoublePage) {
            val rotation = if (viewer.config.dualPageRotateToFitInvert) -90f else 90f
            ImageUtil.rotateImage(imageSource, rotation)
        } else {
            imageSource
        }
    }

    private fun mergePages(imageSource: BufferedSource, imageSource2: BufferedSource?): BufferedSource {
        // Handle adding a center margin to wide images if requested
        if (imageSource2 == null) {
            return handleWideImage(imageSource)
        }

        if (page.fullPage) return imageSource
        if (ImageUtil.isAnimatedAndSupported(imageSource)) {
            page.fullPage = true
            splitDoublePages()
            return imageSource
        } else if (ImageUtil.isAnimatedAndSupported(imageSource2)) {
            page.isolatedPage = true
            extraPage?.fullPage = true
            splitDoublePages()
            return imageSource
        }

        val imageBitmap = decodeImage(imageSource)
        if (imageBitmap == null) {
            imageSource2.close()
            page.fullPage = true
            splitDoublePages()
            logcat(LogPriority.ERROR) { "Cannot combine pages" }
            return imageSource
        }

        scope.launch { progressIndicator?.setProgress(96) }
        if (imageBitmap.height < imageBitmap.width) {
            imageSource2.close()
            page.fullPage = true
            splitDoublePages()
            return imageSource
        }

        val imageBitmap2 = decodeImage(imageSource2)
        if (imageBitmap2 == null) {
            imageSource2.close()
            extraPage?.fullPage = true
            page.isolatedPage = true
            splitDoublePages()
            logcat(LogPriority.ERROR) { "Cannot combine pages" }
            return imageSource
        }

        scope.launch { progressIndicator?.setProgress(97) }
        if (imageBitmap2.height < imageBitmap2.width) {
            imageSource2.close()
            extraPage?.fullPage = true
            page.isolatedPage = true
            splitDoublePages()
            return imageSource
        }

        val isLTR = (viewer !is R2LPagerViewer) xor viewer.config.invertDoublePages
        val centerMargin = calculateCenterMargin(imageBitmap.height, imageBitmap2.height)

        imageSource.close()
        imageSource2.close()

        return ImageUtil.mergeBitmaps(imageBitmap, imageBitmap2, isLTR, centerMargin, viewer.config.pageCanvasColor) {
            updateProgress(it)
        }
    }

    private fun handleWideImage(imageSource: BufferedSource): BufferedSource {
        return if (
            !ImageUtil.isAnimatedAndSupported(imageSource) &&
            ImageUtil.isWideImage(imageSource) &&
            viewer.config.centerMarginType and PagerConfig.CenterMarginType.WIDE_PAGE_CENTER_MARGIN > 0 &&
            !viewer.config.imageCropBorders
        ) {
            ImageUtil.addHorizontalCenterMargin(imageSource, height, context)
        } else {
            imageSource
        }
    }

    private fun decodeImage(imageSource: BufferedSource): Bitmap? {
        return try {
            ImageDecoder.newInstance(imageSource.inputStream())?.decode()
        } catch (e: Exception) {
            logcat(LogPriority.ERROR, e) { "Cannot decode image" }
            null
        }
    }

    private fun calculateCenterMargin(height: Int, height2: Int): Int {
        return if (viewer.config.centerMarginType and PagerConfig.CenterMarginType.DOUBLE_PAGE_CENTER_MARGIN > 0 &&
            !viewer.config.imageCropBorders
        ) {
            96 / (this.height.coerceAtLeast(1) / max(height, height2).coerceAtLeast(1)).coerceAtLeast(1)
        } else {
            0
        }
    }

    private fun updateProgress(progress: Int) {
        scope.launch {
            if (progress == 100) {
                progressIndicator?.hide()
            } else {
                progressIndicator?.setProgress(progress)
            }
        }
    }

    private fun splitDoublePages() {
        scope.launch {
            delay(100)
            viewer.splitDoublePages(page)
            if (extraPage?.fullPage == true || page.fullPage) {
                extraPage = null
            }
        }
    }

    private fun splitInHalf(imageSource: BufferedSource): BufferedSource {
        var side = when {
            viewer is L2RPagerViewer && page is InsertPage -> ImageUtil.Side.RIGHT
            viewer !is L2RPagerViewer && page is InsertPage -> ImageUtil.Side.LEFT
            viewer is L2RPagerViewer && page !is InsertPage -> ImageUtil.Side.LEFT
            viewer !is L2RPagerViewer && page !is InsertPage -> ImageUtil.Side.RIGHT
            else -> error("We should choose a side!")
        }

        if (viewer.config.dualPageInvert) {
            side = when (side) {
                ImageUtil.Side.RIGHT -> ImageUtil.Side.LEFT
                ImageUtil.Side.LEFT -> ImageUtil.Side.RIGHT
            }
        }

        val sideMargin = if ((viewer.config.centerMarginType and PagerConfig.CenterMarginType.DOUBLE_PAGE_CENTER_MARGIN) >
            0 &&
            viewer.config.doublePages &&
            !viewer.config.imageCropBorders
        ) {
            48
        } else {
            0
        }

        return ImageUtil.splitInHalf(imageSource, side, sideMargin)
    }

    private fun onPageSplit(page: ReaderPage) {
        val newPage = InsertPage(page)
        viewer.onPageSplit(page, newPage)
    }

    /**
     * Called when the page has an error.
     */
    private fun setError(error: Throwable?) {
        progressIndicator?.hide()
        showErrorLayout(error)
    }

    override fun onImageLoaded() {
        super.onImageLoaded()
        progressIndicator?.hide()
    }

    /**
     * Called when an image fails to decode.
     */
    override fun onImageLoadError(error: Throwable?) {
        super.onImageLoadError(error)
        setError(error)
    }

    /**
     * Called when an image is zoomed in/out.
     */
    override fun onScaleChanged(newScale: Float) {
        super.onScaleChanged(newScale)
        viewer.activity.hideMenu()
    }

    private fun showErrorLayout(error: Throwable?): ReaderErrorBinding {
        if (errorLayout == null) {
            errorLayout = ReaderErrorBinding.inflate(LayoutInflater.from(context), this, true)
            errorLayout?.actionRetry?.viewer = viewer
            errorLayout?.actionRetry?.setOnClickListener {
                page.chapter.pageLoader?.retryPage(page)
            }
        }

        val imageUrl = page.imageUrl
        errorLayout?.actionOpenInWebView?.isVisible = imageUrl != null
        if (imageUrl != null) {
            if (imageUrl.startsWith("http", true)) {
                errorLayout?.actionOpenInWebView?.viewer = viewer
                errorLayout?.actionOpenInWebView?.setOnClickListener {
                    val sourceId = viewer.activity.viewModel.manga?.source

                    val intent = WebViewActivity.newIntent(context, imageUrl, sourceId)
                    context.startActivity(intent)
                }
            }
        }

        errorLayout?.errorMessage?.text = with(context) { error?.formattedMessage }
            ?: context.stringResource(MR.strings.decode_image_error)

        errorLayout?.root?.isVisible = true
        return errorLayout!!
    }

    /**
     * Removes the decode error layout from the holder, if found.
     */
    private fun removeErrorLayout() {
        errorLayout?.root?.isVisible = false
        errorLayout = null
    }
}
