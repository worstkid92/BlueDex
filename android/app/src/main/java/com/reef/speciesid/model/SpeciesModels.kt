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
    val depthMatched: Boolean,
    /**
     * Cosine gap to the best *other* species. On 664 held-out real photos, an
     * absolute cosine of 0.93 is still only 83% precise when this gap is under
     * 0.01, and 99% precise once the gap passes 0.06 - so the gap, not the raw
     * similarity, is what tells the user whether to trust the name.
     */
    val visualMargin: Float = 1f,
    /** Common name of the runner-up, quoted in the low-confidence hint. */
    val runnerUpName: String = "",
    /** Class of the runner-up; a different class from the winner is a red flag. */
    val runnerUpClassName: String = "",
    /** GBIF class/phylum for the record's family (blank when unresolved). */
    val className: String = "",
    val phylumName: String = ""
)

/**
 * GBIF class-level answer, pooled from the same per-species scores as the named hit.
 * Used as an honest fallback when the species call is weak: class top-1 is 89.6% on
 * 664 real dive photos where species top-1 is 25.3%.
 */
data class ClassGuess(
    val className: String,
    val phylumName: String,
    val score: Float,
    val runnerUpClassName: String,
    val runnerUpScore: Float
)

data class NormalizedBox(
    val x0: Float,
    val y0: Float,
    val x1: Float,
    val y1: Float
) {
    val area: Float get() = (x1 - x0).coerceAtLeast(0f) * (y1 - y0).coerceAtLeast(0f)
}

/**
 * Where a vision model says the subject is.
 *
 * Only the coordinates cross the network; the crop is encoded and matched entirely
 * on-device. [label] is the model's own description of what it boxed, kept for the
 * log and for telling the user which animal was picked when a frame holds several.
 */
data class SubjectBox(
    val box: NormalizedBox,
    val label: String = "",
    val confidence: String = ""
)

data class DetectedCreature(
    val index: Int,
    val box: NormalizedBox,
    val foregroundMargin: Float,
    val detectionScore: Float,
    val candidates: List<IdentificationResult>,
    /** Coarse answer shown when the species call is weak (see ClassGuess). */
    val classGuess: ClassGuess? = null
)

data class LlmConfig(
    val baseUrl: String = "https://generativelanguage.googleapis.com/v1beta/openai",
    val apiKey: String = "",
    val model: String = "gemini-2.5-flash",
    val enhanceUnderwaterPhoto: Boolean = true,
    /**
     * DINOv2-B/14 instead of DINOv2-S/14: species top-1 57.0% vs 50.7% on the clean
     * held-out protocol, at roughly 4x the encode time and +173 MB of assets.
     */
    val highPrecision: Boolean = false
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
