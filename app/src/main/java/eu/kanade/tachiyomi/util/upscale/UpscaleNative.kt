package eu.kanade.tachiyomi.util.upscale

import android.graphics.Bitmap
import android.util.Log
import java.nio.ByteBuffer

internal object UpscaleNative {
    @Volatile
    var isLoaded: Boolean = false
        private set

    init {
        isLoaded = try {
            System.loadLibrary("komikku_upscale")
            true
        } catch (t: Throwable) {
            Log.e("UpscaleNative", "Failed to load libkomikku_upscale.so", t)
            false
        }
    }

    external fun nativeInitNcnn(
        paramPath: String,
        binPath: String,
        scale: Int,
        prepadding: Int,
        isRealCuganPro: Boolean,
        tileSize: Int,
        tileSleepMs: Int,
    ): Boolean

    external fun nativeProcessNcnn(bitmap: Bitmap): Bitmap?

    external fun nativeInitAnime4K(shaderPaths: Array<String>): Boolean

    external fun nativeProcessAnime4K(bitmap: Bitmap): Bitmap?

    external fun nativeDestroy()

    external fun nativeAbort()

    external fun nativeClearAbort()

    external fun nativeSetUiBusy(busy: Boolean)

    external fun nativeGetProgress(): Int

    external fun nativeGetGpuSummary(): String

    external fun nativeGetActiveBackend(): String

    external fun nativeIsMonochromeBitmap(bitmap: Bitmap): Boolean

    external fun nativePackNpuTile(
        srcBitmap: Bitmap,
        tileX: Int,
        tileY: Int,
        tileIn: Int,
        tilePad: Int,
        dstDirectBuf: ByteBuffer,
    ): Boolean

    external fun nativeUnpackNpuTile(
        srcDirectBuf: ByteBuffer,
        tileOut: Int,
        outPad: Int,
        dstBitmap: Bitmap,
        dstX0: Int,
        dstY0: Int,
        copyW: Int,
        copyH: Int,
        forceMono: Boolean,
    ): Boolean
}
