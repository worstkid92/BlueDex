package com.reef.speciesid.model

data class SpeciesRecord(
    val id: String,
    val source: String,
    val page: Int,
    val section: String,
    val commonName: String,
    val scientificName: String,
    val family: String,
    val size: String,
    val description: String,
    val locations: List<String>,
    val depthMinM: Float?,
    val depthMaxM: Float?,
    val habitats: List<String>,
    val imageAssetPath: String,
    val embedding: FloatArray?
)

data class IdentificationResult(
    val species: SpeciesRecord,
    val totalScore: Float,
    val visualSimilarity: Float,
    val locationMatched: Boolean,
    val depthMatched: Boolean
)

data class NormalizedBox(
    val x0: Float,
    val y0: Float,
    val x1: Float,
    val y1: Float
) {
    val area: Float get() = (x1 - x0).coerceAtLeast(0f) * (y1 - y0).coerceAtLeast(0f)
}

data class DetectedCreature(
    val index: Int,
    val box: NormalizedBox,
    val foregroundMargin: Float,
    val detectionScore: Float,
    val candidates: List<IdentificationResult>
)

data class LlmConfig(
    val baseUrl: String = "https://generativelanguage.googleapis.com/v1beta/openai",
    val apiKey: String = "",
    val model: String = "gemini-2.5-flash",
    val enhanceUnderwaterPhoto: Boolean = true
)

data class LlmPreset(
    val label: String,
    val baseUrl: String,
    val defaultModel: String
)

val LLM_PRESETS = listOf(
    LlmPreset(
        label = "Google Gemini (OpenAI Compat)",
        baseUrl = "https://generativelanguage.googleapis.com/v1beta/openai",
        defaultModel = "gemini-2.5-flash"
    ),
    LlmPreset(
        label = "OpenAI",
        baseUrl = "https://api.openai.com/v1",
        defaultModel = "gpt-4o-mini"
    ),
    LlmPreset(
        label = "Qwen VL (DashScope)",
        baseUrl = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        defaultModel = "qwen-vl-max"
    )
)
