package com.reef.speciesid.ui

import android.content.Context
import com.reef.speciesid.model.LlmConfig

class SettingsStore(context: Context) {
    private val prefs = context.getSharedPreferences("reef_species_prefs", Context.MODE_PRIVATE)

    fun load(): LlmConfig = LlmConfig(
        baseUrl = prefs.getString("base_url", "https://generativelanguage.googleapis.com/v1beta/openai")
            ?: "https://generativelanguage.googleapis.com/v1beta/openai",
        apiKey = prefs.getString("api_key", "") ?: "",
        model = prefs.getString("model", "gemini-2.5-flash") ?: "gemini-2.5-flash",
        enhanceUnderwaterPhoto = prefs.getBoolean("enhance_underwater", true),
        highPrecision = prefs.getBoolean("high_precision", false)
    )

    fun save(config: LlmConfig) {
        prefs.edit()
            .putString("base_url", config.baseUrl)
            .putString("api_key", config.apiKey)
            .putString("model", config.model)
            .putBoolean("enhance_underwater", config.enhanceUnderwaterPhoto)
            .putBoolean("high_precision", config.highPrecision)
            .apply()
    }
}
