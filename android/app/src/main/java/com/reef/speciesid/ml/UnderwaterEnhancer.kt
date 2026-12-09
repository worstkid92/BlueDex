package com.reef.speciesid.ml

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.max
import kotlin.math.min

/**
 * Lightweight underwater color restoration (Gray-World white balance + contrast stretch)
 * to counteract blue/green water cast before visual embedding extraction.
 */
object UnderwaterEnhancer {
    fun enhance(src: Bitmap): Bitmap {
        val w = src.width
        val h = src.height
        val pixels = IntArray(w * h)
        src.getPixels(pixels, 0, w, 0, 0, w, h)

        var sumR = 0.0
        var sumG = 0.0
        var sumB = 0.0
        for (p in pixels) {
            sumR += Color.red(p)
            sumG += Color.green(p)
            sumB += Color.blue(p)
        }
        val n = max(1, pixels.size).toDouble()
        val meanR = max(1.0, sumR / n)
        val meanG = max(1.0, sumG / n)
        val meanB = max(1.0, sumB / n)
        val grayMean = (meanR + meanG + meanB) / 3.0

        val scaleR = (grayMean / meanR).coerceIn(0.7, 1.55)
        val scaleG = (grayMean / meanG).coerceIn(0.7, 1.55)
        val scaleB = (grayMean / meanB).coerceIn(0.7, 1.55)

        val out = IntArray(pixels.size)
        for (i in pixels.indices) {
            val p = pixels[i]
            val r = min(255, max(0, (Color.red(p) * scaleR).toInt()))
            val g = min(255, max(0, (Color.green(p) * scaleG).toInt()))
            val b = min(255, max(0, (Color.blue(p) * scaleB).toInt()))
            out[i] = Color.rgb(r, g, b)
        }
        return Bitmap.createBitmap(out, w, h, Bitmap.Config.ARGB_8888)
    }
}
