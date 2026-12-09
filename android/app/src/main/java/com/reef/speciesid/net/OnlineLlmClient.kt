package com.reef.speciesid.net

import android.graphics.Bitmap
import android.util.Base64
import com.reef.speciesid.model.IdentificationResult
import com.reef.speciesid.model.LlmConfig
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
