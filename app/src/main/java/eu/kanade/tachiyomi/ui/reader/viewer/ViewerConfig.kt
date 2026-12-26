package eu.kanade.tachiyomi.ui.reader.viewer

import eu.kanade.tachiyomi.ui.reader.setting.ReaderPreferences
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.launchIn
import kotlinx.coroutines.flow.onEach
import tachiyomi.core.common.preference.Preference

/**
 * Common configuration for all viewers.
 */
abstract class ViewerConfig(readerPreferences: ReaderPreferences, private val scope: CoroutineScope) {

    var imagePropertyChangedListener: (() -> Unit)? = null

    var navigationModeChangedListener: (() -> Unit)? = null

    var tappingInverted = ReaderPreferences.TappingInvertMode.NONE
    var longTapEnabled = true
    var doubleTapAnimDuration = 500
    var volumeKeysEnabled = false
    var volumeKeysInverted = false
    var alwaysShowChapterTransition = true
    var navigationMode = 0
        protected set

    var forceNavigationOverlay = false

    var navigationOverlayOnStart = false

    var dualPageSplit = false
        protected set

    var dualPageInvert = false
        protected set

    var dualPageRotateToFit = false
        protected set

    var dualPageRotateToFitInvert = false
        protected set

    var upscaleEnabled = true
        protected set

    var upscaleModelId = eu.kanade.tachiyomi.util.upscale.UpscaleModel.REAL_ESRGAN_ANIME_V3.id
        protected set

    var upscaleMaxShortSide = 1600
        protected set

    var upscalePreloadNext = true
        protected set

    var upscalePreloadCount = 4
        protected set

    abstract var navigator: ViewerNavigation
        protected set

    init {
        readerPreferences.readWithLongTap
            .register({ longTapEnabled = it })

        readerPreferences.doubleTapAnimSpeed
            .register({ doubleTapAnimDuration = it })

        readerPreferences.readWithVolumeKeys
            .register({ volumeKeysEnabled = it })

        readerPreferences.readWithVolumeKeysInverted
            .register({ volumeKeysInverted = it })

        readerPreferences.alwaysShowChapterTransition
            .register({ alwaysShowChapterTransition = it })

        forceNavigationOverlay = readerPreferences.showNavigationOverlayNewUser.get()
        if (forceNavigationOverlay) {
            readerPreferences.showNavigationOverlayNewUser.set(false)
        }

        readerPreferences.showNavigationOverlayOnStart
            .register({ navigationOverlayOnStart = it })

        readerPreferences.upscaleEnabled
            .register(
                { upscaleEnabled = it },
                {
                    eu.kanade.tachiyomi.util.upscale.MangaUpscaler.onSettingsChanged()
                    imagePropertyChangedListener?.invoke()
                },
            )

        readerPreferences.upscaleModel
            .register(
                { upscaleModelId = it },
                {
                    eu.kanade.tachiyomi.util.upscale.MangaUpscaler.onSettingsChanged()
                    imagePropertyChangedListener?.invoke()
                },
            )

        readerPreferences.upscaleMaxShortSide
            .register(
                { upscaleMaxShortSide = it },
                {
                    eu.kanade.tachiyomi.util.upscale.MangaUpscaler.onSettingsChanged()
                    imagePropertyChangedListener?.invoke()
                },
            )

        readerPreferences.upscalePreloadNext
            .register({ upscalePreloadNext = it })

        readerPreferences.upscalePreloadCount
            .register({ upscalePreloadCount = it })

        readerPreferences.upscaleCacheLimitMb
            .register({ eu.kanade.tachiyomi.util.upscale.MangaUpscaler.setCacheLimitMb(it) })
    }

    protected abstract fun defaultNavigation(): ViewerNavigation

    abstract fun updateNavigation(navigationMode: Int)

    fun <T> Preference<T>.register(
        valueAssignment: (T) -> Unit,
        onChanged: (T) -> Unit = {},
    ) {
        changes()
            .onEach { valueAssignment(it) }
            .distinctUntilChanged()
            .onEach { onChanged(it) }
            .launchIn(scope)
    }
}
