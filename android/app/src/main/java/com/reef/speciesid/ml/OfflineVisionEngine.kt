package com.reef.speciesid.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.util.Log
import com.reef.speciesid.model.NormalizedBox
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

class OfflineVisionEngine(private val context: Context) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()

    /**
     * Two DINOv2 sizes, opened lazily and kept apart. Their embeddings are different
     * spaces, so the caller must pick the matching index as well (SpeciesRepository
     * stores both, 384-d and 768-d, and refuses to mix them).
     *
     *   S/14 fp16  44 MB   baseline, ~1.2 s for a 63-box tap search
     *   B/14 fp16 173 MB   opt-in "high precision": cleaner held-out top-1 (57.0% vs
     *                      50.7%) at roughly 4x the encode cost
     *
     * fp16 rather than int8: quantising DINOv2 collapses its embeddings (measured
     * 16.7% top-1 vs 49.0% for fp16), because LayerNorm and attention are extremely
     * sensitive to weight rounding.
     */
    private val sessions = HashMap<String, OrtSession>()
    private val inputNames = HashMap<String, String>()

    private fun assetFor(highPrecision: Boolean): String =
        if (highPrecision) "models/dinov2b_fp16.onnx" else "models/dinov2s_fp16.onnx"

    fun embeddingDim(highPrecision: Boolean): Int = if (highPrecision) 768 else 384

    /** True when the high-precision weights are actually packaged in this build. */
    fun hasHighPrecision(): Boolean =
        runCatching { context.assets.openFd(assetFor(true)).close() }.isSuccess

    private fun sessionFor(highPrecision: Boolean): OrtSession = synchronized(sessions) {
        val key = assetFor(highPrecision)
        sessions[key]?.let { return it }
        // Only the requested model is ever loaded: B is 173 MB of weights the fast
        // path never touches, and reading it at startup would add seconds to launch.
        //
        // It has to go to a file rather than through readBytes(): a 173 MB byte[] does
        // not fit the Java heap (the emulator's 192 MB limit throws OutOfMemoryError),
        // and even where it fits, ORT would then hold a second copy. From a path ORT
        // mmaps the weights, so the cost stays in native memory.
        val modelFile = try {
            extractAsset(key)
        } catch (e: Exception) {
            error("assets 中缺少 $key，无法切换精度模式")
        }
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
        }
        val created = env.createSession(modelFile.absolutePath, opts)
        sessions[key] = created
        inputNames[key] = created.inputNames.first()
        created
    }

    /**
     * Copies an asset to internal storage once, keyed by length so an app update with
     * a different model re-extracts it. Assets are stored uncompressed (see
     * androidResources.noCompress), so openFd() reports the real length.
     */
    private fun extractAsset(asset: String): File {
        val dir = File(context.filesDir, "models").apply { mkdirs() }
        val target = File(dir, asset.substringAfterLast('/'))
        val length = context.assets.openFd(asset).use { it.length }
        if (!target.exists() || target.length() != length) {
            context.assets.open(asset).use { input ->
                FileOutputStream(target).use { out -> input.copyTo(out, 256 * 1024) }
            }
            Log.d("BlueDex", "extracted $asset -> ${target.absolutePath} (${length / 1024 / 1024} MB)")
        }
        return target
    }

    fun encode(
        bitmap: Bitmap,
        cropBox: NormalizedBox? = null,
        enhanceUnderwater: Boolean = true,
        inputSize: Int = 224,
        highPrecision: Boolean = false
    ): FloatArray {
        // Callers that encode many crops of one frame must pre-enhance once and pass
        // enhanceUnderwater = false; the enhancer walks every pixel, so doing it 147
        // times per tap was the single largest cost in the search loop.
        val working = if (enhanceUnderwater) UnderwaterEnhancer.enhance(bitmap) else bitmap
        val region = if (cropBox != null) cropNormalized(working, cropBox) else working
        val cropped = centerCropSquare(region)
        val resized = Bitmap.createScaledBitmap(cropped, inputSize, inputSize, true)

        val hw = inputSize * inputSize
        val floatData = FloatArray(3 * hw)
        val pixels = IntArray(hw)
        resized.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)

        // DINOv2 uses the standard ImageNet normalisation, unlike MobileCLIP's plain
        // 0..1 scaling. Getting this wrong is silently catastrophic: the embeddings
        // still look normalised but the species ranking degrades to noise.
        val meanR = 0.485f; val meanG = 0.456f; val meanB = 0.406f
        val stdR = 0.229f; val stdG = 0.224f; val stdB = 0.225f
        for (i in 0 until hw) {
            val p = pixels[i]
            floatData[i] = (Color.red(p) / 255.0f - meanR) / stdR
            floatData[hw + i] = (Color.green(p) / 255.0f - meanG) / stdG
            floatData[2 * hw + i] = (Color.blue(p) / 255.0f - meanB) / stdB
        }

        val shape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        val sess = sessionFor(highPrecision)
        val name = inputNames.getValue(assetFor(highPrecision))
        OnnxTensor.createTensor(env, FloatBuffer.wrap(floatData), shape).use { tensor ->
            sess.run(mapOf(name to tensor)).use { result ->
                // Two output shapes exist: MobileCLIP emitted [batch, dim] directly,
                // DINOv2 emits last_hidden_state [batch, tokens, dim] whose token 0 is
                // the CLS embedding. Handle both so a future model swap is a one-liner.
                val value = result[0].value
                val raw: FloatArray = when (value) {
                    is Array<*> -> {
                        val head = value[0]
                        if (head is Array<*>) (head[0] as FloatArray) else (head as FloatArray)
                    }
                    else -> error("unsupported model output ${value::class.java.name}")
                }
                return l2Normalize(raw)
            }
        }
    }

    fun foregroundMargin(embedding: FloatArray): Float {
        // The old foreground/background probes were text embeddings from MobileCLIP's
        // text tower, which DINOv2 does not have. Returning 0 keeps the caller's
        // ranking intact (it is only weighted 0.1) and avoids comparing two different
        // vector spaces, which would produce a confidently wrong margin.
        return 0f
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
        synchronized(sessions) {
            sessions.values.forEach { runCatching { it.close() } }
            sessions.clear()
            inputNames.clear()
        }
    }
}
