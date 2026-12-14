package com.reef.speciesid.net

import android.graphics.Bitmap
import android.util.Base64
import com.reef.speciesid.model.IdentificationResult
import com.reef.speciesid.model.LlmConfig
import com.reef.speciesid.model.NormalizedBox
import com.reef.speciesid.model.SubjectBox
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.util.concurrent.TimeUnit

class OnlineLlmClient {
    private val client = OkHttpClient.Builder()
        .connectTimeout(25, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .build()

    suspend fun identifyWithVisionLlm(
        bitmap: Bitmap,
        depthMeters: Float?,
        location: String,
        offlineCandidates: List<IdentificationResult>,
        config: LlmConfig
    ): Result<String> = withContext(Dispatchers.IO) {
        if (config.apiKey.isBlank()) {
            return@withContext Result.failure(IllegalStateException("请先在设置中填写 API Key"))
        }

        val b64 = bitmapToBase64Jpeg(bitmap)
        val candidateText = buildString {
            offlineCandidates.forEachIndexed { idx, item ->
                val sp = item.species
                appendLine(
                    "${idx + 1}. ${sp.commonName} (${sp.scientificName}) | 科: ${sp.family} | " +
                        "图鉴特征: ${sp.description.take(140)}"
                )
            }
        }

        val prompt = """
            你是一位专业的海洋生物学家和潜水图鉴专家。用户刚刚在水下拍摄了这张照片。
            - 拍摄水深: ${depthMeters?.let { "${it} 米" } ?: "未提供"}
            - 拍摄地点/海域: ${location.ifBlank { "未提供" }}

            本地离线图鉴检索出的 Top-5 相似候选物种如下（仅供参考，若照片明显是鱼类或其他图鉴外物种，请直接指出）：
            $candidateText

            请结合照片中**每一个**可见的海洋生物（如果照片中有多条鱼或生物，或者目标不在画面正中央，请按位置如“左上/中央/右下”逐一分别识别；如果只有一个主体则重点分析），结合形态特征、水深和地点，用中文给出清晰判断：
            1. **物种清单与位置**：中文名 + 英文名 + 拉丁学名（置信度：高/中/低）
            2. **主要识别依据**：列出每个物种肉眼可见的形态特征（体色、斑纹、触角/鳃、体形）
            3. **相似物种区分**：容易混淆的物种如何区分
            4. **生态与安全提示**：常见水深、食性/宿主，以及是否有毒/需保持距离
        """.trimIndent()

        val imageUrlObj = JSONObject().put("url", "data:image/jpeg;base64,$b64")
        val contentArr = JSONArray()
            .put(JSONObject().put("type", "text").put("text", prompt))
            .put(JSONObject().put("type", "image_url").put("image_url", imageUrlObj))

        val payload = JSONObject()
            .put("model", config.model.trim())
            .put("temperature", 0.2)
            .put(
                "messages",
                JSONArray().put(
                    JSONObject()
                        .put("role", "user")
                        .put("content", contentArr)
                )
            )

        val endpoint = config.baseUrl.trimEnd('/') + "/chat/completions"
        val req = Request.Builder()
            .url(endpoint)
            .addHeader("Authorization", "Bearer ${config.apiKey.trim()}")
            .addHeader("Content-Type", "application/json")
            .post(payload.toString().toRequestBody("application/json; charset=utf-8".toMediaType()))
            .build()

        try {
            client.newCall(req).execute().use { resp ->
                val body = resp.body?.string().orEmpty()
                if (!resp.isSuccessful) {
                    return@withContext Result.failure(RuntimeException("API 请求失败 (${resp.code}): ${body.take(300)}"))
                }
                val json = JSONObject(body)
                val text = json.getJSONArray("choices")
                    .getJSONObject(0)
                    .getJSONObject("message")
                    .getString("content")
                Result.success(text)
            }
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    /**
     * Asks the vision model where the animal is, and nothing else.
     *
     * Localisation must not be left to a similarity score. Measured on 664 real dive
     * photos (bb/cam_box.py): a 16x16 DINOv2 saliency map scores 25.0-27.5% top-1
     * against a 25.8% whole-frame baseline, and the app's old 63-box similarity search
     * also landed exactly on that baseline. A model that can *see* the animal can say
     * where it is; a feature-space score cannot.
     *
     * Only coordinates travel over the wire -- the crop is still encoded and matched
     * on-device against the offline index. Returns null when the photo has no subject.
     */
    suspend fun locateSubject(bitmap: Bitmap, config: LlmConfig): Result<SubjectBox?> =
        withContext(Dispatchers.IO) {
            if (config.apiKey.isBlank()) {
                return@withContext Result.failure(
                    IllegalStateException("请先在设置中填写 API Key")
                )
            }
            val prompt = """
                你在帮一个水下物种识别 App 定位主体。只做一件事：找出照片里最值得识别的那只海洋生物，给出它的位置。
                规则：
                - 坐标按整幅画面归一化到 0~1，左上角 (0,0)，右下角 (1,1)
                - 框要包住这只动物的完整身体（含鳍、尾、触须），四周留少量余量，不要只框头部
                - 画面里有多只时，选最居中最清晰的那只；主体很小也按它真实大小给框，不要放大
                - 照片里没有任何生物时 found=false
                只输出一行 JSON，不要解释、不要 markdown：
                {"found":true,"box":[x0,y0,x1,y1],"what":"中文名或外观描述","confidence":"high|medium|low"}
            """.trimIndent()

            val contentArr = JSONArray()
                .put(JSONObject().put("type", "text").put("text", prompt))
                .put(
                    JSONObject().put("type", "image_url").put(
                        "image_url",
                        JSONObject().put("url", "data:image/jpeg;base64,${bitmapToBase64Jpeg(bitmap)}")
                    )
                )
            val payload = JSONObject()
                .put("model", config.model.trim())
                .put("temperature", 0.0)
                .put(
                    "messages",
                    JSONArray().put(
                        JSONObject().put("role", "user").put("content", contentArr)
                    )
                )
            val req = Request.Builder()
                .url(config.baseUrl.trimEnd('/') + "/chat/completions")
                .addHeader("Authorization", "Bearer ${config.apiKey.trim()}")
                .addHeader("Content-Type", "application/json")
                .post(payload.toString().toRequestBody("application/json; charset=utf-8".toMediaType()))
                .build()

            try {
                client.newCall(req).execute().use { resp ->
                    val body = resp.body?.string().orEmpty()
                    if (!resp.isSuccessful) {
                        return@withContext Result.failure(
                            RuntimeException("定位请求失败 (${resp.code}): ${body.take(200)}")
                        )
                    }
                    val text = JSONObject(body).getJSONArray("choices")
                        .getJSONObject(0).getJSONObject("message").getString("content")
                    Result.success(parseSubjectJson(text))
                }
            } catch (e: Exception) {
                Result.failure(e)
            }
        }

    /** Tolerates markdown fences and stray prose around the JSON object. */
    private fun parseSubjectJson(text: String): SubjectBox? {
        val a = text.indexOf('{')
        val b = text.lastIndexOf('}')
        if (a < 0 || b <= a) return null
        val obj = runCatching { JSONObject(text.substring(a, b + 1)) }.getOrNull() ?: return null
        if (!obj.optBoolean("found", true)) return null
        val arr = obj.optJSONArray("box") ?: return null
        if (arr.length() < 4) return null
        var x0 = arr.getDouble(0).toFloat().coerceIn(0f, 1f)
        var y0 = arr.getDouble(1).toFloat().coerceIn(0f, 1f)
        var x1 = arr.getDouble(2).toFloat().coerceIn(0f, 1f)
        var y1 = arr.getDouble(3).toFloat().coerceIn(0f, 1f)
        if (x1 < x0) { val t = x0; x0 = x1; x1 = t }
        if (y1 < y0) { val t = y0; y0 = y1; y1 = t }
        if (x1 - x0 < 0.04f || y1 - y0 < 0.04f) return null
        return SubjectBox(
            box = NormalizedBox(x0, y0, x1, y1),
            label = obj.optString("what", ""),
            confidence = obj.optString("confidence", "")
        )
    }

    private fun bitmapToBase64Jpeg(bitmap: Bitmap): String {
        val maxSide = 1024
        val scale = minOf(1f, maxSide.toFloat() / maxOf(bitmap.width, bitmap.height))
        val scaled = if (scale < 1f) {
            Bitmap.createScaledBitmap(
                bitmap,
                (bitmap.width * scale).toInt(),
                (bitmap.height * scale).toInt(),
                true
            )
        } else {
            bitmap
        }
        val baos = ByteArrayOutputStream()
        scaled.compress(Bitmap.CompressFormat.JPEG, 85, baos)
        return Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
    }
}
