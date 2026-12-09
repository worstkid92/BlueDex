package com.reef.speciesid.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import com.reef.speciesid.model.NormalizedBox
import org.json.JSONObject
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

class OfflineVisionEngine(private val context: Context) : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession by lazy {
        val modelBytes = context.assets.open("models/mobileclip_s0_image.onnx").use { it.readBytes() }
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
        }
        env.createSession(modelBytes, opts)
    }

    private val promptVecs: Pair<FloatArray, FloatArray>? by lazy {
        try {
            val raw = context.assets.open("models/creature_prompt_vecs.json").bufferedReader().use { it.readText() }
            val json = JSONObject(raw)
            val fgArr = json.getJSONArray("foreground")
            val bgArr = json.getJSONArray("background")
            val fg = FloatArray(fgArr.length()) { fgArr.getDouble(it).toFloat() }
            val bg = FloatArray(bgArr.length()) { bgArr.getDouble(it).toFloat() }
            fg to bg
        } catch (_: Exception) {
            null
        }
    }

    fun encode(
        bitmap: Bitmap,
        cropBox: NormalizedBox? = null,
        enhanceUnderwater: Boolean = true,
        inputSize: Int = 256
    ): FloatArray {
        val working = if (enhanceUnderwater) UnderwaterEnhancer.enhance(bitmap) else bitmap
        val region = if (cropBox != null) cropNormalized(working, cropBox) else working
        val cropped = centerCropSquare(region)
        val resized = Bitmap.createScaledBitmap(cropped, inputSize, inputSize, true)

        val hw = inputSize * inputSize
        val floatData = FloatArray(3 * hw)
        val pixels = IntArray(hw)
        resized.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)

        for (i in 0 until hw) {
            val p = pixels[i]
            floatData[i] = Color.red(p) / 255.0f
            floatData[hw + i] = Color.green(p) / 255.0f
            floatData[2 * hw + i] = Color.blue(p) / 255.0f
        }

        val shape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(floatData), shape).use { tensor ->
            session.run(mapOf("image" to tensor)).use { result ->
                @Suppress("UNCHECKED_CAST")
                val raw = (result[0].value as Array<FloatArray>)[0]
                return l2Normalize(raw)
            }
        }
    }

    fun foregroundMargin(embedding: FloatArray): Float {
        val (fg, bg) = promptVecs ?: return 0f
        var fgDot = 0f
        var bgDot = 0f
        val n = min(embedding.size, min(fg.size, bg.size))
        for (i in 0 until n) {
            fgDot += embedding[i] * fg[i]
            bgDot += embedding[i] * bg[i]
        }
        return fgDot - bgDot
    }

    /**
     * Proposes normalized bounding boxes for off-center and multiple marine creatures
     * using fast downsampled color-contrast + edge saliency plus overlapping grid crops.
     */
    fun proposeRegions(bitmap: Bitmap): List<NormalizedBox> {
        val gw = 96
        val gh = 96
        val small = Bitmap.createScaledBitmap(bitmap, gw, gh, true)
        val pixels = IntArray(gw * gh)
        small.getPixels(pixels, 0, gw, 0, 0, gw, gh)

        var avgR = 0f
        var avgG = 0f
        var avgB = 0f
        for (p in pixels) {
            avgR += Color.red(p)
            avgG += Color.green(p)
            avgB += Color.blue(p)
        }
        avgR /= pixels.size
        avgG /= pixels.size
        avgB /= pixels.size

        val sal = FloatArray(gw * gh)
        var maxSal = 1e-5f
        for (y in 0 until gh) {
            for (x in 0 until gw) {
                val idx = y * gw + x
                val p = pixels[idx]
                val colorDist = abs(Color.red(p) - avgR) + abs(Color.green(p) - avgG) + abs(Color.blue(p) - avgB)
                val edge = if (x > 0 && y > 0) {
                    val left = pixels[idx - 1]
                    val up = pixels[idx - gw]
                    abs(Color.green(p) - Color.green(left)) + abs(Color.green(p) - Color.green(up))
                } else 0
                val s = colorDist + 0.5f * edge
                sal[idx] = s
                if (s > maxSal) maxSal = s
            }
        }

        // Connected component bounding boxes on top 28% salient pixels
        val thresh = maxSal * 0.42f
        val visited = BooleanArray(gw * gh)
        val proposals = mutableListOf<NormalizedBox>()
        val queue = IntArray(gw * gh)

        for (start in pixels.indices) {
            if (visited[start] || sal[start] < thresh) continue
            var head = 0
            var tail = 0
            queue[tail++] = start
            visited[start] = true
            var minX = start % gw
            var maxX = minX
            var minY = start / gw
            var maxY = minY
            var count = 0

            while (head < tail) {
                val cur = queue[head++]
                count++
                val cx = cur % gw
                val cy = cur / gw
                if (cx < minX) minX = cx
                if (cx > maxX) maxX = cx
                if (cy < minY) minY = cy
                if (cy > maxY) maxY = cy

                val neighbors = intArrayOf(cur - 1, cur + 1, cur - gw, cur + gw)
                for (nb in neighbors) {
                    if (nb in 0 until (gw * gh) && !visited[nb] && sal[nb] >= thresh) {
                        val nx = nb % gw
                        if (abs(nx - cx) <= 1) {
                            visited[nb] = true
                            queue[tail++] = nb
                        }
                    }
                }
            }

            val bw = (maxX - minX + 1).toFloat() / gw
            val bh = (maxY - minY + 1).toFloat() / gh
            if (count >= 18 && bw >= 0.10f && bh >= 0.10f && !(bw > 0.90f && bh > 0.90f)) {
                proposals.add(
                    NormalizedBox(
                        x0 = (minX.toFloat() / gw - bw * 0.15f).coerceIn(0f, 1f),
                        y0 = (minY.toFloat() / gh - bh * 0.15f).coerceIn(0f, 1f),
                        x1 = ((maxX + 1).toFloat() / gw + bw * 0.15f).coerceIn(0f, 1f),
                        y1 = ((maxY + 1).toFloat() / gh + bh * 0.15f).coerceIn(0f, 1f)
                    )
                )
            }
        }

        // Overlapping 2x2 quadrants + center + full frame
        proposals.addAll(
            listOf(
                NormalizedBox(0f, 0f, 0.58f, 0.58f),
                NormalizedBox(0.42f, 0f, 1f, 0.58f),
                NormalizedBox(0f, 0.42f, 0.58f, 1f),
                NormalizedBox(0.42f, 0.42f, 1f, 1f),
                NormalizedBox(0.20f, 0.20f, 0.80f, 0.80f),
                NormalizedBox(0f, 0f, 1f, 1f)
            )
        )

        val unique = mutableListOf<NormalizedBox>()
        for (box in proposals) {
            if (unique.all { boxIou(box, it) < 0.72f }) {
                unique.add(box)
            }
            if (unique.size >= 12) break
        }
        return unique
    }

    fun boxIou(a: NormalizedBox, b: NormalizedBox): Float {
        val ix0 = max(a.x0, b.x0)
        val iy0 = max(a.y0, b.y0)
        val ix1 = min(a.x1, b.x1)
        val iy1 = min(a.y1, b.y1)
        val inter = max(0f, ix1 - ix0) * max(0f, iy1 - iy0)
        if (inter <= 0f) return 0f
        val union = a.area + b.area - inter
        return if (union > 1e-6f) inter / union else 0f
    }

    private fun cropNormalized(src: Bitmap, box: NormalizedBox): Bitmap {
        val x0 = (box.x0 * src.width).toInt().coerceIn(0, src.width - 2)
        val y0 = (box.y0 * src.height).toInt().coerceIn(0, src.height - 2)
        val x1 = (box.x1 * src.width).toInt().coerceIn(x0 + 2, src.width)
        val y1 = (box.y1 * src.height).toInt().coerceIn(y0 + 2, src.height)
        return Bitmap.createBitmap(src, x0, y0, x1 - x0, y1 - y0)
    }

    private fun centerCropSquare(src: Bitmap): Bitmap {
        val m = min(src.width, src.height)
        val x = (src.width - m) / 2
        val y = (src.height - m) / 2
        return Bitmap.createBitmap(src, x, y, m, m)
    }

    private fun l2Normalize(vec: FloatArray): FloatArray {
        var norm = 0f
        for (v in vec) norm += v * v
        val denom = sqrt(norm.toDouble()).toFloat().coerceAtLeast(1e-8f)
        return FloatArray(vec.size) { i -> vec[i] / denom }
    }

    override fun close() {
        session.close()
    }
}
