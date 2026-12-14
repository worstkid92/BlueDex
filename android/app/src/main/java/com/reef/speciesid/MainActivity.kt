package com.reef.speciesid

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.gestures.detectDragGesturesAfterLongPress
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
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
import androidx.compose.ui.graphics.PathEffect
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
import com.reef.speciesid.ml.UnderwaterEnhancer
import com.reef.speciesid.model.DetectedCreature
import com.reef.speciesid.model.IdentificationResult
import com.reef.speciesid.model.LLM_PRESETS
import com.reef.speciesid.model.LlmConfig
import com.reef.speciesid.model.NormalizedBox
import com.reef.speciesid.model.SubjectBox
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

    // Manual box: the user long-presses and drags a rectangle over the animal. This
    // is the only thing that reliably beats the automatic grid search on small or
    // camouflaged subjects, because the failure there is *aiming*, not the backbone.
    var dragFrom by remember { mutableStateOf<Offset?>(null) }
    var dragTo by remember { mutableStateOf<Offset?>(null) }

    val activeCandidates = detectedCreatures.getOrNull(selectedCreatureIdx)?.candidates.orEmpty()

    val galleryLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        uri?.let {
            selectedBitmap = loadBitmapFromUri(context, it)
            detectedCreatures = emptyList()
            selectedCreatureIdx = 0
            dragFrom = null
            dragTo = null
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
                    detectMultiOffline(
                        visionEngine, repository, bmp, depthVal, locationText,
                        llmConfig.enhanceUnderwaterPhoto, llmConfig.highPrecision
                    )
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

    fun inspectBox(
        bmp: Bitmap,
        box: NormalizedBox,
        source: String,
        replace: Boolean
    ) {
        // The drawn box supplies both the position and the size; neither is searched.
        //
        // Measured on 300 real dive photos with the position already correct: trying
        // several sizes and picking by similarity gets 24.3% top-1, i.e. exactly the
        // do-nothing baseline, and even picking with the true species' own score only
        // reaches 40.7%. Crop *selection* by score is not reliable, so the box is used
        // as given. One forward pass.
        val cx = (box.x0 + box.x1) / 2f
        val cy = (box.y0 + box.y1) / 2f
        val drawn = maxOf(box.x1 - box.x0, box.y1 - box.y0)
        val square = boxAt(cx, cy, maxOf(drawn, HAND_MIN_SIDE))
        isOfflineBusy = true
        scope.launch {
            try {
                val depthVal = depthText.toFloatOrNull()
                val work = withContext(Dispatchers.Default) {
                    if (llmConfig.enhanceUnderwaterPhoto) UnderwaterEnhancer.enhance(bmp) else bmp
                }
                val fastEmb = withContext(Dispatchers.Default) {
                    visionEngine.encode(work, cropBox = square, enhanceUnderwater = false)
                }
                val emb = withContext(Dispatchers.Default) {
                    // The repository picks the index by vector length, so a failed
                    // large-model load falls back to a 384-d query that is still scored
                    // against the 384-d index instead of crashing on a mismatch.
                    if (!llmConfig.highPrecision) fastEmb else runCatching {
                        visionEngine.encode(
                            work, cropBox = square, enhanceUnderwater = false,
                            highPrecision = true
                        )
                    }.getOrElse {
                        Log.e("BlueDex", "框选高精度编码失败，回退快模型", it)
                        fastEmb
                    }
                }
                val fg = withContext(Dispatchers.Default) { visionEngine.foregroundMargin(emb) }
                val cands = withContext(Dispatchers.Default) {
                    repository.identifyOffline(
                        emb, depthVal, locationText, topK = 5,
                        highPrecision = llmConfig.highPrecision
                    )
                }
                val klass = withContext(Dispatchers.Default) {
                    repository.classGuess(emb, llmConfig.highPrecision)
                }
                Log.d(
                    "BlueDex",
                    "$source drawn=[${box.x0},${box.y0},${box.x1},${box.y1}] side=$drawn " +
                        "box=[${square.x0},${square.y0},${square.x1},${square.y1}] " +
                        "dim=${emb.size} top=" + cands.joinToString(" | ") {
                            "${it.species.id} ${it.species.scientificName} " +
                                "sim=${it.visualSimilarity} margin=${it.visualMargin}"
                        }
                )
                val det = DetectedCreature(
                    index = 1,
                    box = square,
                    foregroundMargin = fg,
                    detectionScore = cands.firstOrNull()?.visualSimilarity ?: 0f,
                    candidates = cands,
                    classGuess = klass
                )
                if (replace) {
                    detectedCreatures = listOf(det)
                    selectedCreatureIdx = 0
                } else {
                    // Replace a near-identical earlier hit instead of stacking
                    // duplicates, which is what a second tap near the same animal does.
                    val dup = detectedCreatures
                        .indexOfFirst { visionEngine.boxIou(it.box, square) > 0.80f }
                    detectedCreatures = if (dup >= 0) {
                        detectedCreatures.toMutableList().also { it[dup] = det }
                            .also { selectedCreatureIdx = dup }
                    } else {
                        (detectedCreatures + det).also { selectedCreatureIdx = it.lastIndex }
                    }
                }
            } catch (e: Exception) {
                errorMsg = "框选识别失败: ${e.message}"
            } finally {
                isOfflineBusy = false
            }
        }
    }

    /**
     * Ask the vision model where the animal is, then identify exactly that crop.
     *
     * This is the only automatic-box path that is allowed to choose a position, and it
     * is deliberately not the similarity search this app used to ship: a 16x16 DINOv2
     * saliency map measured 25.0-27.5% top-1 on 664 real dive photos against a 25.8%
     * whole-frame baseline (bb/cam_box.py), i.e. feature scores carry no usable
     * "where". A model that can see the animal can say where it is; a cosine cannot.
     * Only the box travels over the network -- the crop is matched on-device.
     */
    fun autoLocateAndInspect(bmp: Bitmap) {
        if (llmConfig.apiKey.isBlank()) {
            errorMsg = "AI 自动框需要在设置里填写 API Key"
            showSettings = true
            return
        }
        if (isOfflineBusy || isOnlineBusy) return
        errorMsg = null
        isOnlineBusy = true
        scope.launch {
            try {
                llmClient.locateSubject(bmp, llmConfig)
                    .onSuccess { sb ->
                        if (sb == null) {
                            errorMsg = "AI 没在照片里找到明确主体，请长按拖一个框"
                        } else {
                            Log.d(
                                "BlueDex",
                                "ai box=[${sb.box.x0},${sb.box.y0},${sb.box.x1},${sb.box.y1}] " +
                                    "what=${sb.label} conf=${sb.confidence}"
                            )
                            inspectBox(bmp, sb.box, "ai", replace = true)
                        }
                    }
                    .onFailure { errorMsg = "AI 定位失败: ${it.message}" }
            } finally {
                isOnlineBusy = false
            }
        }
    }

    fun inspectTappedPoint(bmp: Bitmap, nx: Float, ny: Float) {
        // A tap is a *position*, so it is used literally: one 0.45-side window centred
        // on the finger, one forward pass.
        //
        // This replaces a 63-box search that chose its crop by similarity. Measured on
        // 664 real dive photos that selection is worthless: at an already-correct
        // position it scores 24.3% top-1 against 49.0% for a fixed size, and even
        // picking the crop with the true species' own score only reaches 40.7%. Size
        // barely matters (0.25-1.0 all sit at 25.8-27.0% when the window is misplaced);
        // position is everything -- moving one fixed window over 3x3 positions turns
        // 115 of 664 into a correct answer. So the human supplies the position and
        // nothing else gets searched. It is also 63x cheaper, which is what makes a tap
        // feel instant instead of taking five seconds.
        inspectBox(bmp, boxAt(nx, ny, TAP_SIDE), "tap", replace = false)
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
                                    .pointerInput(selectedBitmap, isOfflineBusy) {
                                        detectDragGesturesAfterLongPress(
                                            onDragStart = { off ->
                                                if (!isOfflineBusy) {
                                                    dragFrom = off
                                                    dragTo = off
                                                }
                                            },
                                            onDrag = { change, _ ->
                                                if (dragFrom != null) {
                                                    change.consume()
                                                    dragTo = change.position
                                                }
                                            },
                                            onDragEnd = {
                                                val a = dragFrom
                                                val b = dragTo
                                                dragFrom = null
                                                dragTo = null
                                                val bmp = selectedBitmap
                                                if (a != null && b != null && bmp != null &&
                                                    size.width > 0 && size.height > 0
                                                ) {
                                                    val rect = boxOf(
                                                        a, b, size.width.toFloat(),
                                                        size.height.toFloat()
                                                    )
                                                    // A few-pixel smear from a stray long press
                                                    // would encode an empty crop; require the
                                                    // box to be at least ~5% of a side.
                                                    if ((rect.x1 - rect.x0) > 0.05f &&
                                                        (rect.y1 - rect.y0) > 0.05f
                                                    ) {
                                                        inspectBox(bmp, rect, "manual", replace = true)
                                                    }
                                                }
                                            },
                                            onDragCancel = {
                                                dragFrom = null
                                                dragTo = null
                                            }
                                        )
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
                                    // Live rectangle while the finger is still down.
                                    val a = dragFrom
                                    val b = dragTo
                                    if (a != null && b != null) {
                                        val r = boxOf(a, b, size.width, size.height)
                                        val tl = Offset(r.x0 * size.width, r.y0 * size.height)
                                        val sz = Size(
                                            (r.x1 - r.x0) * size.width,
                                            (r.y1 - r.y0) * size.height
                                        )
                                        drawRect(Color(0xFF00E5FF).copy(alpha = 0.16f), tl, sz)
                                        drawRect(
                                            color = Color(0xFF00E5FF),
                                            topLeft = tl,
                                            size = sz,
                                            style = Stroke(
                                                width = 4f,
                                                pathEffect = PathEffect.dashPathEffect(
                                                    floatArrayOf(16f, 10f)
                                                )
                                            )
                                        )
                                    }
                                }
                                if (!isOfflineBusy && !isOnlineBusy) {
                                    Surface(
                                        onClick = {
                                            selectedBitmap?.let { autoLocateAndInspect(it) }
                                        },
                                        shape = RoundedCornerShape(50),
                                        color = Color(0xCC0D1B2A),
                                        contentColor = Color.White,
                                        modifier = Modifier
                                            .align(Alignment.TopEnd)
                                            .padding(8.dp)
                                    ) {
                                        Row(
                                            verticalAlignment = Alignment.CenterVertically,
                                            modifier = Modifier.padding(
                                                horizontal = 10.dp, vertical = 6.dp
                                            )
                                        ) {
                                            Icon(
                                                Icons.Default.Search,
                                                contentDescription = null,
                                                modifier = Modifier.size(15.dp)
                                            )
                                            Spacer(Modifier.width(4.dp))
                                            Text(
                                                "AI 自动框",
                                                style = MaterialTheme.typography.labelSmall
                                            )
                                        }
                                    }
                                }
                            }
                            Text(
                                "三种选法：点一下按你点的位置取景；长按半秒再拖动，框住主体（框多大就按多大看）；右上角「AI 自动框」让联网大模型指出主体在哪（需 API Key）。小生物、伪装物种优先用框选或 AI 自动框",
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
                                Text("请选择一张水下照片", color = MaterialTheme.colorScheme.onSurfaceVariant)
                            }
                        }

                        OutlinedButton(
                            onClick = { galleryLauncher.launch("image/*") },
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Icon(Icons.Default.PhotoLibrary, contentDescription = null)
                            Spacer(Modifier.width(6.dp))
                            Text("相册选图")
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
                item {
                    ClassFallbackBanner(detectedCreatures.getOrNull(selectedCreatureIdx))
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

/** Side of the window a tap opens, as a fraction of the short side. */
private const val TAP_SIDE = 0.45f

/**
 * Floor for a hand-drawn box, only to keep a stray smear from encoding an empty crop.
 *
 * The drawn size is otherwise used as-is: it is the only per-image signal about how big
 * the animal is, and tightening helps rather than hurts. With the position already
 * correct (300 real photos), a 0.28-0.45 side reaches 47.7-49.0% top-1 while 0.70 drops
 * to 40.7%.
 */
private const val HAND_MIN_SIDE = 0.12f

/** Chinese labels for the GBIF classes/phyla actually present in the catalogue. */
private val CN_TAXA = mapOf(
    "Mollusca" to "软体动物门", "Arthropoda" to "节肢动物门", "Chordata" to "脊索动物门",
    "Echinodermata" to "棘皮动物门", "Platyhelminthes" to "扁形动物门",
    "Annelida" to "环节动物门", "Nemertea" to "纽形动物门",
    "Gastropoda" to "腹足纲", "Malacostraca" to "软甲纲", "Actinopterygii" to "辐鳍鱼纲",
    "Elasmobranchii" to "板鳃亚纲", "Turbellaria" to "涡虫纲", "Asteroidea" to "海星纲",
    "Holothuroidea" to "海参纲", "Echinoidea" to "海胆纲", "Cephalopoda" to "头足纲",
    "Polychaeta" to "多毛纲", "Bivalvia" to "双壳纲", "Ophiuroidea" to "蛇尾纲",
    "Crinoidea" to "海百合纲", "Testudines" to "龟鳖目", "Polyplacophora" to "多板纲",
    "Scaphopoda" to "掘足纲", "Pilidiophora" to "帽翼纲", "Hoplonemertea" to "针纽纲",
    "Ascidiacea" to "海鞘纲"
)

private fun cnTaxon(latin: String): String =
    if (latin.isBlank()) "" else CN_TAXA[latin] ?: latin

/** Rectangle spanned by two drag points, in image-normalised coordinates. */
private fun boxOf(a: Offset, b: Offset, w: Float, h: Float): NormalizedBox {
    val x0 = (minOf(a.x, b.x).coerceIn(0f, w) / w)
    val x1 = (maxOf(a.x, b.x).coerceIn(0f, w) / w)
    val y0 = (minOf(a.y, b.y).coerceIn(0f, h) / h)
    val y1 = (maxOf(a.y, b.y).coerceIn(0f, h) / h)
    return NormalizedBox(x0, y0, x1, y1)
}

/**
 * Square of the given side, centred on (cx, cy), clamped into the frame.
 *
 * Square because the preprocessing centre-crops to a square anyway: an elongated box
 * would silently lose the animal's head and tail.
 */
private fun boxAt(cx: Float, cy: Float, side: Float): NormalizedBox {
    val half = side.coerceIn(0.05f, 1f) / 2f
    val x0 = (cx - half).coerceIn(0f, 1f - 2f * half)
    val y0 = (cy - half).coerceIn(0f, 1f - 2f * half)
    return NormalizedBox(x0, y0, x0 + 2f * half, y0 + 2f * half)
}

private fun detectMultiOffline(
    visionEngine: OfflineVisionEngine,
    repository: SpeciesRepository,
    bitmap: Bitmap,
    depthMeters: Float?,
    locationQuery: String,
    enhanceUnderwater: Boolean,
    highPrecision: Boolean = false
): List<DetectedCreature> {
    val proposals = (visionEngine.proposeRegions(bitmap) + tileBoxes(0.28f)).distinct()
    // Same reason as the tap search: enhance once, not once per proposal.
    val work = if (enhanceUnderwater) UnderwaterEnhancer.enhance(bitmap) else bitmap
    val scored = proposals.map { box ->
        val emb = visionEngine.encode(work, cropBox = box, enhanceUnderwater = false)
        val fgMargin = visionEngine.foregroundMargin(emb)
        val cands = repository.identifyOffline(emb, depthMeters, locationQuery, topK = 5)
        val topSim = cands.firstOrNull()?.visualSimilarity ?: 0f
        DetectedCreature(
            index = 0,
            box = box,
            foregroundMargin = fgMargin,
            // Confidence first: the old fg-margin-dominant score surfaced big bright
            // background patches (e.g. an anemone) as the top "creature".
            detectionScore = topSim + 0.1f * fgMargin,
            candidates = cands
        )
    }

    val pool = scored.sortedByDescending { it.detectionScore }

    val kept = mutableListOf<DetectedCreature>()
    for (det in pool) {
        if (kept.all { visionEngine.boxIou(det.box, it.box) < 0.42f }) {
            kept.add(det.copy(index = kept.size + 1))
        }
        if (kept.size >= 4) break
    }
    if (!highPrecision) return kept
    // Region proposals stay on the fast model; only the handful that survive get the
    // 768-d pass, so the whole auto-detect run costs ~4 extra encodes, not 4x.
    return kept.map { det ->
        val emb = runCatching {
            visionEngine.encode(work, det.box, enhanceUnderwater = false, highPrecision = true)
        }.getOrNull() ?: return@map det
        det.copy(
            candidates = repository.identifyOffline(
                emb, depthMeters, locationQuery, topK = 5, highPrecision = true
            ),
            classGuess = repository.classGuess(emb, true)
        )
    }
}

/** Horizontally/vertically overlapping square tiles of [size] (fraction of the frame). */
private fun tileBoxes(size: Float): List<NormalizedBox> {
    val steps = maxOf(1, kotlin.math.round(1f / size).toInt() - 1)
    val boxes = mutableListOf<NormalizedBox>()
    for (j in 0 until steps) {
        for (i in 0 until steps) {
            val x0 = if (steps > 1) (1f - size) * i / (steps - 1) else 0f
            val y0 = if (steps > 1) (1f - size) * j / (steps - 1) else 0f
            boxes.add(NormalizedBox(x0, y0, x0 + size, y0 + size))
        }
    }
    return boxes
}

/**
 * Coarse answer shown when the species call is weak.
 *
 * Numbers this rests on: on 664 real iNaturalist dive photos the species top-1 is
 * 25.3%, while the GBIF-class top-1 is 89.6% (top-3 98.3%). So when the name is a
 * coin flip the class usually is not, and telling the diver "a gastropod, species
 * uncertain" is far more useful than a confidently wrong species.
 */
@Composable
private fun ClassFallbackBanner(det: DetectedCreature?) {
    val guess = det?.classGuess ?: return
    val top = det.candidates.firstOrNull() ?: return
    val confident = top.visualSimilarity >= 0.80f && top.visualMargin >= 0.03f
    if (confident) return

    val lead = guess.score - guess.runnerUpScore
    val reliable = lead >= 0.03f && guess.runnerUpClassName.isNotBlank()
    val klass = cnTaxon(guess.className).ifBlank { guess.className }
    val phylum = cnTaxon(guess.phylumName).ifBlank { guess.phylumName }

    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(14.dp),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.tertiaryContainer
        )
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            Text(
                if (reliable) "大类判定：$phylum · $klass"
                else "大类不确定：$klass 与 ${cnTaxon(guess.runnerUpClassName).ifBlank { guess.runnerUpClassName }} 接近",
                fontWeight = FontWeight.Bold,
                style = MaterialTheme.typography.titleSmall
            )
            Text(
                if (reliable)
                    "具体物种这一档分不开（首选只有 ${(top.visualSimilarity * 100).toInt()}%），" +
                        "但先按「$klass」核对参考图不会错太远；再往下只能在同类里比对外形细节。"
                else
                    "连大类都拉不开差距（${(guess.score * 100).toInt()}% vs " +
                        "${(guess.runnerUpScore * 100).toInt()}%），说明取景没抓到关键特征。" +
                        "长按拖动，把主体整个框进去再识别一次（框里别留大块背景），" +
                        "或改用相册里主体更大的那张。",
                style = MaterialTheme.typography.bodySmall
            )
        }
    }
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
                    val cls = cnTaxon(item.className)
                    if (cls.isNotBlank()) add(cls)
                }.joinToString(" · ")
                Text(tags, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)

                // Fitted on 300 held-out photos with a cleaned pool: any reference
                // vector within 0.99 cosine of the query is masked out, because for 140
                // of them the catalogue page *was* the query photo (the open-data stream
                // is the source of both). On that clean pool DINOv2-S scores 50.7% top-1
                // (MobileCLIP2-S0: 34.3%), and sim>=0.80 with margin>=0.03 is 96.4%
                // precise on 9.3% of queries -- a narrow but trustworthy band. DINOv2's
                // cosines run high overall, so the absolute threshold does the work and
                // the margin only vetoes near-ties.
                val sim = item.visualSimilarity
                val confident = sim >= 0.80f && item.visualMargin >= 0.03f
                val (confText, confColor) = when {
                    confident -> "把握较高" to MaterialTheme.colorScheme.primary
                    sim >= 0.65f && item.visualMargin >= 0.02f ->
                        "把握一般，建议对照参考图确认" to MaterialTheme.colorScheme.tertiary
                    else -> {
                        val rival = if (item.runnerUpName.isNotBlank())
                            "与「${item.runnerUpName}」几乎同分" else "没有明显更优的候选"
                        "把握较低：$rival，请对照两张参考图再定" to MaterialTheme.colorScheme.error
                    }
                }
                Text(confText, style = MaterialTheme.typography.labelSmall, color = confColor)
                // Crab-vs-fish style confusions are the failures divers notice most, but
                // the note is noise on an answer the numbers already trust - only say it
                // when the two leaders are also close in score.
                if (item.className.isNotBlank() && item.runnerUpClassName.isNotBlank() &&
                    item.className != item.runnerUpClassName && !confident
                ) {
                    Text(
                        "候选跨类：${cnTaxon(item.className)} vs ${cnTaxon(item.runnerUpClassName)}，" +
                            "优先看外形大类是否对得上",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.tertiary
                    )
                }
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
    var highPrecision by remember { mutableStateOf(initial.highPrecision) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("识别与 API 设置") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Checkbox(checked = enhance, onCheckedChange = { enhance = it })
                    Text("水下照片自动白平衡增强", style = MaterialTheme.typography.bodyMedium)
                }
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Checkbox(checked = highPrecision, onCheckedChange = { highPrecision = it })
                    Column {
                        Text("高精度模式（DINOv2-B）", style = MaterialTheme.typography.bodyMedium)
                        Text(
                            "物种首选 57.0% vs 50.7%。只对最终那一次取景换用大模型" +
                                "（框选只编一次，所以大约多 1–2 秒）；首次开启要多读 173MB 权重。",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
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
            Button(onClick = { onSave(LlmConfig(baseUrl, apiKey, model, enhance, highPrecision)) }) {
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
