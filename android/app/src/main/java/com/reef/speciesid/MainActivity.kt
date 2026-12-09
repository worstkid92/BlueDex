package com.reef.speciesid

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.Cloud
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import com.reef.speciesid.data.SpeciesRepository
import com.reef.speciesid.ml.OfflineVisionEngine
import com.reef.speciesid.model.DetectedCreature
import com.reef.speciesid.model.IdentificationResult
import com.reef.speciesid.model.LLM_PRESETS
import com.reef.speciesid.model.LlmConfig
import com.reef.speciesid.model.NormalizedBox
import com.reef.speciesid.net.OnlineLlmClient
import com.reef.speciesid.ui.SettingsStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = lightColorScheme()) {
                ReefSpeciesApp()
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ReefSpeciesApp() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    val settingsStore = remember { SettingsStore(context) }
    val repository = remember { SpeciesRepository(context) }
    val visionEngine = remember { OfflineVisionEngine(context) }
    val llmClient = remember { OnlineLlmClient() }

    var llmConfig by remember { mutableStateOf(settingsStore.load()) }
    var showSettings by remember { mutableStateOf(false) }

    var selectedBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var depthText by remember { mutableStateOf("15") }
    var locationText by remember { mutableStateOf("Indonesia") }

    var isOfflineBusy by remember { mutableStateOf(false) }
    var isOnlineBusy by remember { mutableStateOf(false) }
    var detectedCreatures by remember { mutableStateOf<List<DetectedCreature>>(emptyList()) }
    var selectedCreatureIdx by remember { mutableIntStateOf(0) }
    var onlineAnswer by remember { mutableStateOf<String?>(null) }
    var errorMsg by remember { mutableStateOf<String?>(null) }

    val activeCandidates = detectedCreatures.getOrNull(selectedCreatureIdx)?.candidates.orEmpty()

    val galleryLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        uri?.let {
            selectedBitmap = loadBitmapFromUri(context, it)
            detectedCreatures = emptyList()
            selectedCreatureIdx = 0
            onlineAnswer = null
            errorMsg = null
        }
    }

    val cameraLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.TakePicturePreview()
    ) { bmp: Bitmap? ->
        bmp?.let {
            selectedBitmap = it
            detectedCreatures = emptyList()
            selectedCreatureIdx = 0
            onlineAnswer = null
            errorMsg = null
        }
    }

    fun runMultiOffline(bmp: Bitmap) {
        errorMsg = null
        isOfflineBusy = true
        scope.launch {
            try {
                val depthVal = depthText.toFloatOrNull()
                val dets = withContext(Dispatchers.Default) {
                    detectMultiOffline(visionEngine, repository, bmp, depthVal, locationText, llmConfig.enhanceUnderwaterPhoto)
                }
                detectedCreatures = dets
                selectedCreatureIdx = 0
            } catch (e: Exception) {
                errorMsg = "离线识别失败: ${e.message}"
            } finally {
                isOfflineBusy = false
            }
        }
    }

    fun inspectTappedPoint(bmp: Bitmap, nx: Float, ny: Float) {
        val hitIdx = detectedCreatures.indexOfFirst { det ->
            val b = det.box
            nx in b.x0..b.x1 && ny in b.y0..b.y1 && det.box.area < 0.90f
        }
        if (hitIdx >= 0) {
            selectedCreatureIdx = hitIdx
            return
        }
        val half = 0.18f
        val box = NormalizedBox(
            x0 = (nx - half).coerceIn(0f, 0.64f),
            y0 = (ny - half).coerceIn(0f, 0.64f),
            x1 = (nx + half).coerceIn(0.36f, 1f),
            y1 = (ny + half).coerceIn(0.36f, 1f)
        )
        isOfflineBusy = true
        scope.launch {
            try {
                val depthVal = depthText.toFloatOrNull()
                val customDet = withContext(Dispatchers.Default) {
                    val emb = visionEngine.encode(bmp, cropBox = box, enhanceUnderwater = llmConfig.enhanceUnderwaterPhoto)
                    val fg = visionEngine.foregroundMargin(emb)
                    val cands = repository.identifyOffline(emb, depthVal, locationText, topK = 5)
                    DetectedCreature(
                        index = detectedCreatures.size + 1,
                        box = box,
                        foregroundMargin = fg,
                        detectionScore = fg + (cands.firstOrNull()?.visualSimilarity ?: 0f),
                        candidates = cands
                    )
                }
                detectedCreatures = detectedCreatures + customDet
                selectedCreatureIdx = detectedCreatures.lastIndex
            } finally {
                isOfflineBusy = false
            }
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("BlueDex · 深蓝图鉴") },
                actions = {
                    IconButton(onClick = { showSettings = true }) {
                        Icon(Icons.Default.Settings, contentDescription = "设置")
                    }
                }
            )
        }
    ) { padding ->
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            item {
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(
                        modifier = Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        if (selectedBitmap != null) {
                            var imgSize by remember { mutableStateOf(IntSize.Zero) }
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(230.dp)
                                    .clip(RoundedCornerShape(12.dp))
                                    .onSizeChanged { imgSize = it }
                                    .pointerInput(selectedBitmap, detectedCreatures) {
                                        detectTapGestures { offset ->
                                            if (imgSize.width > 0 && imgSize.height > 0 && !isOfflineBusy) {
                                                val nx = (offset.x / imgSize.width).coerceIn(0f, 1f)
                                                val ny = (offset.y / imgSize.height).coerceIn(0f, 1f)
                                                inspectTappedPoint(selectedBitmap!!, nx, ny)
                                            }
                                        }
                                    }
                            ) {
                                Image(
                                    bitmap = selectedBitmap!!.asImageBitmap(),
                                    contentDescription = "水下照片",
                                    modifier = Modifier.fillMaxSize(),
                                    contentScale = ContentScale.FillBounds
                                )
                                Canvas(modifier = Modifier.fillMaxSize()) {
                                    detectedCreatures.forEachIndexed { idx, det ->
                                        val isSel = idx == selectedCreatureIdx
                                        val color = if (isSel) Color(0xFF00E5FF) else Color(0xFFFFC107)
                                        val b = det.box
                                        val left = b.x0 * size.width
                                        val top = b.y0 * size.height
                                        val w = (b.x1 - b.x0) * size.width
                                        val h = (b.y1 - b.y0) * size.height
                                        drawRect(
                                            color = color,
                                            topLeft = Offset(left, top),
                                            size = Size(w, h),
                                            style = Stroke(width = if (isSel) 6f else 3f)
                                        )
                                    }
                                }
                            }
                            Text(
                                "提示：可点击照片中任意位置框选局部生物进行单独识别",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        } else {
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(140.dp),
                                contentAlignment = Alignment.Center
                            ) {
                                Text("请选择相册照片或现场拍照", color = MaterialTheme.colorScheme.onSurfaceVariant)
                            }
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            OutlinedButton(
                                onClick = { galleryLauncher.launch("image/*") },
                                modifier = Modifier.weight(1f)
                            ) {
                                Icon(Icons.Default.PhotoLibrary, contentDescription = null)
                                Spacer(Modifier.width(6.dp))
                                Text("相册选图")
                            }
                            OutlinedButton(
                                onClick = { cameraLauncher.launch(null) },
                                modifier = Modifier.weight(1f)
                            ) {
                                Icon(Icons.Default.CameraAlt, contentDescription = null)
                                Spacer(Modifier.width(6.dp))
                                Text("拍照")
                            }
                        }
                    }
                }
            }

            item {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        OutlinedTextField(
                            value = depthText,
                            onValueChange = { depthText = it },
                            label = { Text("水深 (米)") },
                            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                            singleLine = true,
                            modifier = Modifier.weight(1f)
                        )
                        OutlinedTextField(
                            value = locationText,
                            onValueChange = { locationText = it },
                            label = { Text("地点 / 海域") },
                            singleLine = true,
                            modifier = Modifier.weight(1.6f)
                        )
                    }

                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        listOf("Indonesia", "Philippines", "Palau", "Thailand", "Australia", "Japan", "Red Sea").forEach { loc ->
                            FilterChip(
                                selected = locationText.equals(loc, ignoreCase = true),
                                onClick = { locationText = loc },
                                label = { Text(loc) }
                            )
                        }
                    }
                }
            }

            item {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Button(
                        onClick = {
                            val bmp = selectedBitmap
                            if (bmp == null) {
                                errorMsg = "请先选择或拍摄一张水下照片"
                                return@Button
                            }
                            runMultiOffline(bmp)
                        },
                        enabled = !isOfflineBusy && !isOnlineBusy,
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Default.Search, contentDescription = null)
                        Spacer(Modifier.width(6.dp))
                        Text(if (isOfflineBusy) "多目标检测中..." else "离线识别")
                    }

                    FilledTonalButton(
                        onClick = {
                            val bmp = selectedBitmap
                            if (bmp == null) {
                                errorMsg = "请先选择或拍摄一张水下照片"
                                return@FilledTonalButton
                            }
                            if (llmConfig.apiKey.isBlank()) {
                                showSettings = true
                                return@FilledTonalButton
                            }
                            errorMsg = null
                            isOnlineBusy = true
                            scope.launch {
                                try {
                                    val depthVal = depthText.toFloatOrNull()
                                    val dets = if (detectedCreatures.isNotEmpty()) {
                                        detectedCreatures
                                    } else {
                                        withContext(Dispatchers.Default) {
                                            detectMultiOffline(visionEngine, repository, bmp, depthVal, locationText, llmConfig.enhanceUnderwaterPhoto)
                                        }.also {
                                            detectedCreatures = it
                                            selectedCreatureIdx = 0
                                        }
                                    }
                                    val mergedCandidates = dets.flatMap { it.candidates.take(2) }
                                        .distinctBy { it.species.id }
                                        .take(6)
                                    val res = llmClient.identifyWithVisionLlm(
                                        bitmap = bmp,
                                        depthMeters = depthVal,
                                        location = locationText,
                                        offlineCandidates = mergedCandidates,
                                        config = llmConfig
                                    )
                                    res.onSuccess { onlineAnswer = it }
                                        .onFailure { errorMsg = it.message }
                                } finally {
                                    isOnlineBusy = false
                                }
                            }
                        },
                        enabled = !isOfflineBusy && !isOnlineBusy,
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Default.Cloud, contentDescription = null)
                        Spacer(Modifier.width(6.dp))
                        Text(if (isOnlineBusy) "AI 分析中..." else "联网 AI 精排")
                    }
                }
            }

            if (errorMsg != null) {
                item {
                    Card(
                        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer)
                    ) {
                        Text(
                            text = errorMsg!!,
                            modifier = Modifier.padding(12.dp),
                            color = MaterialTheme.colorScheme.onErrorContainer
                        )
                    }
                }
            }

            if (onlineAnswer != null) {
                item {
                    Card(
                        modifier = Modifier.fillMaxWidth(),
                        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.primaryContainer)
                    ) {
                        Column(modifier = Modifier.padding(14.dp)) {
                            Text("联网大模型分析 (${llmConfig.model})", fontWeight = FontWeight.Bold)
                            Spacer(Modifier.height(6.dp))
                            Text(onlineAnswer!!)
                        }
                    }
                }
            }

            if (detectedCreatures.isNotEmpty()) {
                item {
                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text(
                            "检测到 ${detectedCreatures.size} 个目标区域（点击切换查看）",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold
                        )
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            detectedCreatures.forEachIndexed { idx, det ->
                                val topName = det.candidates.firstOrNull()?.species?.commonName ?: "区域"
                                FilterChip(
                                    selected = idx == selectedCreatureIdx,
                                    onClick = { selectedCreatureIdx = idx },
                                    label = { Text("#${idx + 1} $topName") }
                                )
                            }
                        }
                    }
                }
                items(activeCandidates, key = { "${selectedCreatureIdx}_${it.species.id}" }) { item ->
                    SpeciesResultCard(item)
                }
            }

            item { Spacer(Modifier.height(24.dp)) }
        }
    }

    if (showSettings) {
        SettingsDialog(
            initial = llmConfig,
            onDismiss = { showSettings = false },
            onSave = { updated ->
                llmConfig = updated
                settingsStore.save(updated)
                showSettings = false
            }
        )
    }
}

private fun detectMultiOffline(
    visionEngine: OfflineVisionEngine,
    repository: SpeciesRepository,
    bitmap: Bitmap,
    depthMeters: Float?,
    locationQuery: String,
    enhanceUnderwater: Boolean
): List<DetectedCreature> {
    val proposals = visionEngine.proposeRegions(bitmap)
    val scored = proposals.map { box ->
        val emb = visionEngine.encode(bitmap, cropBox = box, enhanceUnderwater = enhanceUnderwater)
        val fgMargin = visionEngine.foregroundMargin(emb)
        val cands = repository.identifyOffline(emb, depthMeters, locationQuery, topK = 5)
        val topSim = cands.firstOrNull()?.visualSimilarity ?: 0f
        val locBonus = if (box.area < 0.65f) 0.02f else 0f
        DetectedCreature(
            index = 0,
            box = box,
            foregroundMargin = fgMargin,
            detectionScore = fgMargin + 0.6f * topSim + locBonus,
            candidates = cands
        )
    }

    val fgOnly = scored.filter { it.foregroundMargin > -0.02f }
    val pool = (if (fgOnly.isNotEmpty()) fgOnly else scored).sortedByDescending { it.detectionScore }

    val kept = mutableListOf<DetectedCreature>()
    for (det in pool) {
        if (kept.all { visionEngine.boxIou(det.box, it.box) < 0.42f }) {
            kept.add(det.copy(index = kept.size + 1))
        }
        if (kept.size >= 4) break
    }
    return kept
}

@Composable
fun SpeciesResultCard(item: IdentificationResult) {
    val context = LocalContext.current
    val sp = item.species
    val refBmp = remember(sp.imageAssetPath) {
        if (sp.imageAssetPath.isBlank()) null
        else try {
            context.assets.open(sp.imageAssetPath).use { BitmapFactory.decodeStream(it) }
        } catch (_: Exception) {
            null
        }
    }

    Card(modifier = Modifier.fillMaxWidth(), shape = RoundedCornerShape(14.dp)) {
        Row(
            modifier = Modifier.padding(12.dp),
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            if (refBmp != null) {
                Image(
                    bitmap = refBmp.asImageBitmap(),
                    contentDescription = sp.commonName,
                    modifier = Modifier
                        .size(96.dp)
                        .clip(RoundedCornerShape(10.dp)),
                    contentScale = ContentScale.Crop
                )
            }
            Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(sp.commonName, fontWeight = FontWeight.Bold, style = MaterialTheme.typography.titleSmall)
                if (sp.scientificName.isNotBlank()) {
                    Text(sp.scientificName, fontStyle = FontStyle.Italic, style = MaterialTheme.typography.bodySmall)
                }
                val tags = buildList {
                    add("匹配度 ${(item.totalScore * 100).toInt()}%")
                    if (item.locationMatched) add("地点吻合")
                    if (item.depthMatched) add("水深吻合")
                    if (sp.family.isNotBlank()) add(sp.family)
                }.joinToString(" · ")
                Text(tags, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)
                if (sp.description.isNotBlank()) {
                    Text(sp.description.take(140), style = MaterialTheme.typography.bodySmall)
                }
            }
        }
    }
}

@Composable
fun SettingsDialog(
    initial: LlmConfig,
    onDismiss: () -> Unit,
    onSave: (LlmConfig) -> Unit
) {
    var baseUrl by remember { mutableStateOf(initial.baseUrl) }
    var apiKey by remember { mutableStateOf(initial.apiKey) }
    var model by remember { mutableStateOf(initial.model) }
    var enhance by remember { mutableStateOf(initial.enhanceUnderwaterPhoto) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("识别与 API 设置") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Checkbox(checked = enhance, onCheckedChange = { enhance = it })
                    Text("水下照片自动白平衡增强", style = MaterialTheme.typography.bodyMedium)
                }
                Text("快速预设 (联网大模型):", style = MaterialTheme.typography.labelMedium)
                Row(
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    LLM_PRESETS.forEach { preset ->
                        AssistChip(
                            onClick = {
                                baseUrl = preset.baseUrl
                                model = preset.defaultModel
                            },
                            label = { Text(preset.label) }
                        )
                    }
                }
                OutlinedTextField(
                    value = baseUrl,
                    onValueChange = { baseUrl = it },
                    label = { Text("Base URL") },
                    singleLine = true
                )
                OutlinedTextField(
                    value = model,
                    onValueChange = { model = it },
                    label = { Text("Model") },
                    singleLine = true
                )
                OutlinedTextField(
                    value = apiKey,
                    onValueChange = { apiKey = it },
                    label = { Text("API Key") },
                    singleLine = true
                )
            }
        },
        confirmButton = {
            Button(onClick = { onSave(LlmConfig(baseUrl, apiKey, model, enhance)) }) {
                Text("保存")
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("取消") }
        }
    )
}

private fun loadBitmapFromUri(context: android.content.Context, uri: Uri): Bitmap? {
    return try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val src = ImageDecoder.createSource(context.contentResolver, uri)
            ImageDecoder.decodeBitmap(src) { decoder, _, _ ->
                decoder.isMutableRequired = true
            }
        } else {
            @Suppress("DEPRECATION")
            MediaStore.Images.Media.getBitmap(context.contentResolver, uri)
        }
    } catch (_: Exception) {
        null
    }
}
