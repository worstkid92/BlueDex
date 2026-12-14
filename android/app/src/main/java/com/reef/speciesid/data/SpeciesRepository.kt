package com.reef.speciesid.data

import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.util.Log
import com.reef.speciesid.model.ClassGuess
import com.reef.speciesid.model.IdentificationResult
import com.reef.speciesid.model.SpeciesRecord
import org.json.JSONArray
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max

/**
 * Offline species index: shares the pre-built SQLite asset (species table + 512-d
 * MobileCLIP embeddings + FTS5 keyword index) and reranks visual hits by dive depth
 * and dive-site region.
 *
 * The upstream repository ships this class referenced by MainActivity but without the
 * source file, so it is reimplemented here against the shipped marine_species.db schema.
 */
class SpeciesRepository(private val context: Context) {

    companion object {
        private const val DB_NAME = "marine_species.db"
        private const val DB_VERSION = 5   // bump whenever the packaged .db changes:
                                            // the size guard alone misses updates that
                                            // keep the file length (e.g. ADD COLUMN)
        // Two backbones, two incompatible vector spaces. They differ in dimension as
        // well as in meaning, so the dimensions are also the guard that a query
        // encoded by the wrong model cannot silently score against the wrong index.
        private const val DIM_S = 384      // DINOv2-S/14, the always-available path
        private const val DIM_B = 768      // DINOv2-B/14, opt-in high-precision path
        private const val COL_S = "embedding"
        private const val COL_B = "embedding_b"

        /** Packed real-photo vectors, built by bb/build_index_dino.py. */
        private const val MULTIREF_S = "multiref.bin"
        private const val MULTIREF_B = "multiref_b.bin"

        /** family -> {phylum, class} resolved against the GBIF backbone. */
        private const val TAXONOMY_NAME = "taxonomy.json"

        // Visual similarity has to dominate. Depth/site are only tie-breakers: a dive
        // site like "Indonesia" is listed by most of the catalogue, so a large boost
        // (the original 1.15x) reorders correct visual hits at random.
        private const val LOCATION_BOOST = 0.02f
        private const val DEPTH_BOOST = 0.02f
        private const val DEPTH_TOLERANCE_M = 2f
    }

    private val lock = Any()
    private var db: SQLiteDatabase? = null

    /** Flat index kept in memory so a full 2k-species scan stays sub-50 ms. */
    private var ids: Array<String> = emptyArray()
    private var embS: FloatArray = FloatArray(0)
    private var embB: FloatArray = FloatArray(0)
    private var depthMin: FloatArray = FloatArray(0)
    private var depthMax: FloatArray = FloatArray(0)
    private var locations: Array<String> = emptyArray()

    /** Class id per catalogue row (-1 when GBIF could not resolve one). */
    private var classIds: IntArray = IntArray(0)
    private var classNames: Array<String> = emptyArray()
    private var classPhyla: Array<String> = emptyArray()

    /**
     * Real underwater photos of the same species, packed as extra reference vectors.
     * A catalogue drawing and a diver's photograph of the same animal can sit ~0.74
     * cosine apart, which is *lower* than two photographs of it (~0.77), so a single
     * reference per species is the dominant error source. Scoring a species by its
     * best reference lifts top-1 from 14% to 86% on held-out real photos.
     */
    private var mrS: FloatArray = FloatArray(0)
    private var mrSpS: IntArray = IntArray(0)
    private var mrB: FloatArray = FloatArray(0)
    private var mrSpB: IntArray = IntArray(0)

    /**
     * family -> "phylum|class", from assets/taxonomy.json (GBIF backbone, built by
     * tools/taxonomy.py). The DB only carries a family string, and one row is an
     * order-level label ("Nudibranchia / Opisthobranchia"), so families are the
     * cheapest unit that still separates a crab from a fish.
     */
    private var familyTaxonomy: HashMap<String, String> = HashMap()
    private var loaded = false

    private fun database(): SQLiteDatabase = synchronized(lock) {
        db?.let { if (it.isOpen) return it }
        val file = ensureAssetCopy()
        val opened = SQLiteDatabase.openDatabase(
            file.absolutePath,
            null,
            SQLiteDatabase.OPEN_READONLY
        )
        db = opened
        opened
    }

    /** Copies the packaged DB into app storage on first run (or when the asset changes). */
    private fun ensureAssetCopy(): File {
        val target = File(context.filesDir, DB_NAME)
        val marker = File(context.filesDir, "$DB_NAME.v$DB_VERSION")
        val assetSize = context.assets.openFd(DB_NAME).use { it.length }
        if (!target.exists() || !marker.exists() || target.length() != assetSize) {
            context.assets.open(DB_NAME).use { input ->
                target.outputStream().use { output -> input.copyTo(output, 64 * 1024) }
            }
            marker.writeText(assetSize.toString())
        }
        return target
    }

    private fun ensureIndex() {
        if (loaded) return
        synchronized(lock) {
            if (loaded) return
            val database = database()
            val cols = HashSet<String>()
            database.rawQuery("PRAGMA table_info(species)", null).use {
                while (it.moveToNext()) cols.add(it.getString(1))
            }
            val hasB = COL_B in cols

            val rowCount = database.rawQuery(
                "SELECT COUNT(*) FROM species WHERE embedding IS NOT NULL AND identifiable = 1", null
            ).use { if (it.moveToFirst()) it.getInt(0) else 0 }

            val idArr = ArrayList<String>(rowCount)
            val locArr = ArrayList<String>(rowCount)
            val famArr = ArrayList<String>(rowCount)
            val sciArr = ArrayList<String>(rowCount)
            val dMin = FloatArray(rowCount) { Float.NaN }
            val dMax = FloatArray(rowCount) { Float.NaN }
            val flatS = FloatArray(rowCount * DIM_S)
            val flatB = if (hasB) FloatArray(rowCount * DIM_B) else FloatArray(0)
            var i = 0

            database.rawQuery(
                "SELECT id, embedding, " + (if (hasB) COL_B else "NULL") + ", " +
                    "locations_json, depth_min_m, depth_max_m, family, scientific_name " +
                    "FROM species WHERE embedding IS NOT NULL AND identifiable = 1", null
            ).use { c ->
                while (c.moveToNext() && i < rowCount) {
                    idArr.add(c.getString(0))
                    val blob = c.getBlob(1)
                    if (blob != null && blob.size >= DIM_S * 4) {
                        val buf = ByteBuffer.wrap(blob).order(ByteOrder.LITTLE_ENDIAN)
                        for (k in 0 until DIM_S) flatS[i * DIM_S + k] = buf.getFloat(k * 4)
                    }
                    if (hasB) {
                        val bb = c.getBlob(2)
                        if (bb != null && bb.size >= DIM_B * 4) {
                            val buf = ByteBuffer.wrap(bb).order(ByteOrder.LITTLE_ENDIAN)
                            for (k in 0 until DIM_B) flatB[i * DIM_B + k] = buf.getFloat(k * 4)
                        }
                    }
                    locArr.add(c.isNull(3).let { if (it) "" else c.getString(3) })
                    if (!c.isNull(4)) dMin[i] = c.getFloat(4)
                    if (!c.isNull(5)) dMax[i] = c.getFloat(5)
                    famArr.add(c.getString(6) ?: "")
                    sciArr.add(c.getString(7) ?: "")
                    i++
                }
            }

            if (i < idArr.size) {
                idArr.subList(i, idArr.size).clear()
                locArr.subList(i, locArr.size).clear()
                famArr.subList(i, famArr.size).clear()
                sciArr.subList(i, sciArr.size).clear()
            }
            ids = idArr.toTypedArray()
            locations = locArr.toTypedArray()
            embS = if (i == rowCount) flatS else flatS.copyOf(i * DIM_S)
            embB = if (i == rowCount) flatB else flatB.copyOf(i * DIM_B)
            depthMin = dMin
            depthMax = dMax
            loadTaxonomy()
            buildClasses(famArr, sciArr)
            loadMultiRef(MULTIREF_S, DIM_S)
            loadMultiRef(MULTIREF_B, DIM_B)
            loaded = true
            Log.d("BlueDex", "index loaded: ${ids.size} rows, largeIndex=${embB.isNotEmpty()}, " +
                "refs=${mrSpS.size}/${mrSpB.size}, classes=${classNames.size}")
        }
    }

    /**
     * Per-row GBIF class id. Class-level scoring is what keeps a wrong answer honest:
     * on 664 real dive photos the species top-1 is 25.3% but the class top-1 is 89.6%,
     * so "a nudibranch, species uncertain" is usually a statement we can defend when
     * the name is not.
     */
    private fun buildClasses(family: List<String>, sci: List<String>) {
        val ids = IntArray(family.size) { -1 }
        val names = ArrayList<String>()
        val phyla = ArrayList<String>()
        val idx = HashMap<String, Int>()
        for (r in family.indices) {
            val (phylum, klass) = taxonomyOf(family[r], sci[r])
            if (klass.isEmpty()) continue
            val k = idx.getOrPut(klass) {
                names.add(klass); phyla.add(phylum); names.size - 1
            }
            ids[r] = k
        }
        classIds = ids
        classNames = names.toTypedArray()
        classPhyla = phyla.toTypedArray()
    }

    /** Reads the family -> phylum/class table. Absent file just means no taxonomy tags. */
    private fun loadTaxonomy() {
        try {
            val text = context.assets.open(TAXONOMY_NAME).bufferedReader().use { it.readText() }
            val obj = org.json.JSONObject(text)
            val map = HashMap<String, String>(obj.length() * 2)
            val keys = obj.keys()
            while (keys.hasNext()) {
                val fam = keys.next()
                val row = obj.optJSONObject(fam) ?: continue
                val phylum = row.optString("phylum")
                val klass = row.optString("class")
                if (klass.isNotEmpty()) map[fam] = "$phylum|$klass"
            }
            familyTaxonomy = map
            Log.d("BlueDex", "taxonomy loaded: ${map.size} families")
        } catch (e: Exception) {
            Log.w("BlueDex", "taxonomy unavailable: ${e.message}")
            familyTaxonomy = HashMap()
        }
    }

    /**
     * "phylum|class" for a record, or empty when GBIF could not resolve it.
     * 343 catalogue rows have no family at all (including the porcelain crab), so
     * fall back to the genus, which the table also carries as "genus:Xxx".
     */
    fun taxonomyOf(family: String, scientificName: String = ""): Pair<String, String> {
        val fam = family.trim()
        var hit = if (fam.isNotEmpty()) familyTaxonomy[fam] else null
        if (hit == null && scientificName.isNotBlank()) {
            val genus = scientificName.trim().substringBefore(' ')
            if (genus.isNotEmpty()) hit = familyTaxonomy["genus:$genus"]
        }
        if (hit == null) return "" to ""
        val parts = hit.split('|')
        return parts.getOrElse(0) { "" } to parts.getOrElse(1) { "" }
    }

    /**
     * Reads a packed real-photo vector file. Missing or mismatched file is not fatal:
     * the repository simply falls back to catalogue-only matching for that backbone.
     */
    private fun loadMultiRef(asset: String, dim: Int) {
        val bytes = try {
            context.assets.open(asset).use { it.readBytes() }
        } catch (_: Exception) {
            return
        }
        try {
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val magic = ByteArray(4).also { buf.get(it) }
            if (String(magic, Charsets.US_ASCII) != "BDMR") {
                throw IllegalStateException("bad magic ${magic.joinToString(",") { (it.toInt() and 0xFF).toString() }}")
            }
            val version = buf.int
            require(version == 1) { "unsupported multiref version $version" }
            val fileDim = buf.int
            require(fileDim == dim) { "$asset dim $fileDim != $dim" }
            val nVec = buf.int
            val nSp = buf.int

            val rowOf = HashMap<String, Int>(nSp * 2)
            for (k in ids.indices) rowOf[ids[k]] = k

            val nameTable = arrayOfNulls<String>(nSp)
            repeat(nSp) { idx ->
                val len = buf.int
                val name = ByteArray(len).also { buf.get(it) }.toString(Charsets.UTF_8)
                nameTable[idx] = name
            }

            val spOfVec = IntArray(nVec)
            val keep = IntArray(nVec)
            var kept = 0
            for (v in 0 until nVec) {
                val sp = buf.getInt()
                val row = nameTable[sp]?.let { rowOf[it] } ?: -1
                if (row >= 0) {
                    spOfVec[kept] = row
                    keep[kept] = v
                    kept++
                }
            }

            val half = ShortArray(nVec * dim)
            buf.asShortBuffer().get(half)
            val out = FloatArray(kept * dim)
            val spOut = IntArray(kept)
            for (k in 0 until kept) {
                val src = keep[k] * dim
                val dst = k * dim
                for (d in 0 until dim) out[dst + d] = halfToFloat(half[src + d].toInt() and 0xFFFF)
                spOut[k] = spOfVec[k]
            }
            if (dim == DIM_S) {
                mrS = out; mrSpS = spOut
            } else {
                mrB = out; mrSpB = spOut
            }
            Log.d("BlueDex", "$asset loaded: ${spOut.size} vectors / $nSp species; " +
                "dropped=${nVec - kept}")
        } catch (e: Exception) {
            Log.e("BlueDex", "$asset load failed", e)
        }
    }

    private fun halfToFloat(h: Int): Float {
        val sign = (h ushr 15) and 0x1
        val exp = (h ushr 10) and 0x1f
        val mant = h and 0x3ff
        val v = when {
            exp == 0 -> if (mant == 0) 0f else Math.scalb(mant.toFloat(), -24)
            exp == 31 -> if (mant == 0) Float.POSITIVE_INFINITY else Float.NaN
            else -> Math.scalb((mant + 1024).toFloat(), exp - 25)
        }
        return if (sign == 1) -v else v
    }

    /** Number of extra real-photo references actually loaded (0 disables the feature). */
    val referenceCount: Int get() = mrSpS.size

    /** True when the high-precision (768-d) index is present in this build. */
    val highPrecisionAvailable: Boolean get() = embB.isNotEmpty()

    /**
     * Best similarity per species, max-pooled over catalogue photo and every real
     * reference photo. Never averages/pools the vectors themselves - element-wise
     * pooling rotates a CLIP embedding out of its meaningful direction.
     */
    /**
     * The backbone that produced [query] decides which space to search, not the caller's
     * preference. A 384-d query silently scored against the 768-d index used to be an
     * ArrayIndexOutOfBoundsException; deciding from the vector itself makes a failed
     * high-precision encode fall back to the fast index instead of crashing.
     */
    private fun useLarge(query: FloatArray, highPrecision: Boolean): Boolean =
        highPrecision && query.size == DIM_B && embB.isNotEmpty()

    private fun speciesScores(query: FloatArray, large: Boolean): FloatArray {
        val dim = if (large) DIM_B else DIM_S
        if (query.size != dim) {
            Log.e("BlueDex", "query dim ${query.size} does not match index dim $dim")
            return FloatArray(ids.size) { -1f }
        }
        val emb = if (large) embB else embS
        val mr = if (large) mrB else mrS
        val msp = if (large) mrSpB else mrSpS
        val count = ids.size
        val scores = FloatArray(count)
        for (row in 0 until count) {
            var s = 0f
            val base = row * dim
            for (k in 0 until dim) s += emb[base + k] * query[k]
            scores[row] = s
        }
        if (msp.isNotEmpty()) {
            for (v in msp.indices) {
                var s = 0f
                val base = v * dim
                for (k in 0 until dim) s += mr[base + k] * query[k]
                val sp = msp[v]
                if (s > scores[sp]) scores[sp] = s
            }
        }
        return scores
    }

    /**
     * Visual search over the offline index, then rerank candidates by dive depth and
     * dive-site plausibility. [queryEmbedding] must be L2-normalised (OfflineVisionEngine does this).
     */
    fun identifyOffline(
        queryEmbedding: FloatArray,
        depthMeters: Float?,
        locationQuery: String,
        topK: Int = 5,
        highPrecision: Boolean = false
    ): List<IdentificationResult> {
        if (queryEmbedding.isEmpty()) return emptyList()
        ensureIndex()
        val large = useLarge(queryEmbedding, highPrecision)
        val count = ids.size
        if (count == 0) return emptyList()

        val norm = l2(queryEmbedding)
        val siteTokens = parseLocationTokens(locationQuery)
        val wantK = max(1, topK)
        val visual = speciesScores(norm, large)

        // Bounded top-K via parallel arrays (avoids sorting 2k objects).
        val topScore = FloatArray(wantK) { Float.NEGATIVE_INFINITY }
        val topIdx = IntArray(wantK) { -1 }

        for (row in 0 until count) {
            val sim = visual[row].coerceIn(-1f, 1f)
            if (sim <= 0f) continue

            var score = sim
            if (siteTokens.isNotEmpty() && locations[row].isNotEmpty()) {
                if (locationMatches(locations[row], siteTokens)) score *= 1f + LOCATION_BOOST
            }
            if (depthMeters != null && !depthMin[row].isNaN() && !depthMax[row].isNaN()) {
                val lo = depthMin[row] - DEPTH_TOLERANCE_M
                val hi = depthMax[row] + DEPTH_TOLERANCE_M
                if (depthMeters in lo..hi) score *= 1f + DEPTH_BOOST
            }

            if (score > topScore[wantK - 1]) {
                var pos = wantK - 1
                while (pos > 0 && topScore[pos - 1] < score) {
                    topScore[pos] = topScore[pos - 1]
                    topIdx[pos] = topIdx[pos - 1]
                    pos--
                }
                topScore[pos] = score
                topIdx[pos] = row
            }
        }

        val results = ArrayList<IdentificationResult>(wantK)
        for (slot in 0 until wantK) {
            val row = topIdx[slot]
            if (row < 0) continue
            val record = loadRecord(ids[row]) ?: continue
            // Gap to the next-ranked *species*, not next *row*: catalogue-only entries
            // share one row per species, but real-photo refs are merged per species too,
            // so the next slot is genuinely the closest rival name.
            val nextRow = if (slot + 1 < wantK) topIdx[slot + 1] else -1
            val margin = if (nextRow >= 0) {
                (visual[row] - visual[nextRow]).coerceIn(0f, 1f)
            } else {
                1f
            }
            val (phylum, klass) = taxonomyOf(record.family, record.scientificName)
            results.add(
                IdentificationResult(
                    species = record,
                    totalScore = topScore[slot],
                    visualSimilarity = visual[row].coerceIn(-1f, 1f),
                    locationMatched = siteTokens.isNotEmpty() &&
                        locationMatches(locations[row], siteTokens),
                    depthMatched = depthMeters != null &&
                        !depthMin[row].isNaN() && !depthMax[row].isNaN() &&
                        depthMeters in (depthMin[row] - DEPTH_TOLERANCE_M)..(depthMax[row] + DEPTH_TOLERANCE_M),
                    visualMargin = margin,
                    className = klass,
                    phylumName = phylum
                )
            )
        }
        // Name the rival so the low-confidence hint can quote it instead of saying
        // "something else scored nearly as high".
        for (i in 0 until results.size - 1) {
            results[i] = results[i].copy(
                runnerUpName = results[i + 1].species.commonName,
                runnerUpClassName = results[i + 1].className
            )
        }
        return results
    }

    /**
     * Highest cosine similarity anywhere in the index, ignoring depth/site reranking.
     * Used to choose the most reliable crop out of a grid of candidates.
     */
    fun bestVisualSimilarity(queryEmbedding: FloatArray, highPrecision: Boolean = false): Float {
        if (queryEmbedding.isEmpty()) return -1f
        ensureIndex()
        val count = ids.size
        if (count == 0) return -1f
        val scores = speciesScores(l2(queryEmbedding), useLarge(queryEmbedding, highPrecision))
        var best = -1f
        for (row in 0 until count) if (scores[row] > best) best = scores[row]
        return best
    }

    /**
     * Best and second-best species cosine in one pass.
     *
     * The tap grid keeps the crop with the highest [bestVisualSimilarity], which
     * rewards a background patch that confidently resembles one wrong species.
     * Scoring crops by best + 0.5 * (best - second) instead - the same cost, since
     * the per-species scores are already pooled - measured slightly better on 150
     * real photos (66.7% vs 65.3% top-1) and, more usefully, made the answer flip
     * with tap position 6.0% of the time instead of 6.7%.
     */
    fun bestVisualPair(
        queryEmbedding: FloatArray,
        highPrecision: Boolean = false
    ): Pair<Float, Float> {
        if (queryEmbedding.isEmpty()) return -1f to -1f
        ensureIndex()
        val count = ids.size
        if (count == 0) return -1f to -1f
        val scores = speciesScores(l2(queryEmbedding), useLarge(queryEmbedding, highPrecision))
        var best = -1f
        var second = -1f
        for (row in 0 until count) {
            val s = scores[row]
            if (s > best) {
                second = best
                best = s
            } else if (s > second) {
                second = s
            }
        }
        return best to second
    }

    /**
     * Best-scoring GBIF class and its closest rival, pooled from the same per-species
     * scores the answer uses (max over that class's species).
     *
     * Worth having because the two levels are not equally reliable: on 664 real dive
     * photos the species top-1 is 25.3% while the class top-1 is 89.6% (top-3 98.3%).
     * When the name is a coin flip, "a nudibranch, species uncertain" is still right
     * nine times out of ten, and a wrong-but-confident species name is the thing that
     * makes a field tool untrustworthy.
     */
    fun classGuess(queryEmbedding: FloatArray, highPrecision: Boolean = false): ClassGuess? {
        if (queryEmbedding.isEmpty()) return null
        ensureIndex()
        if (classNames.isEmpty() || ids.isEmpty()) return null
        val scores = speciesScores(l2(queryEmbedding), useLarge(queryEmbedding, highPrecision))
        val best = FloatArray(classNames.size) { -1f }
        for (row in ids.indices) {
            val c = classIds[row]
            if (c >= 0 && scores[row] > best[c]) best[c] = scores[row]
        }
        var b1 = -1
        var b2 = -1
        for (c in best.indices) {
            if (b1 < 0 || best[c] > best[b1]) { b2 = b1; b1 = c }
            else if (b2 < 0 || best[c] > best[b2]) b2 = c
        }
        if (b1 < 0 || best[b1] <= 0f) return null
        return ClassGuess(
            className = classNames[b1],
            phylumName = classPhyla[b1],
            score = best[b1].coerceIn(-1f, 1f),
            runnerUpClassName = if (b2 >= 0) classNames[b2] else "",
            runnerUpScore = if (b2 >= 0) best[b2].coerceIn(-1f, 1f) else -1f
        )
    }

    /** Keyword / full-text fallback (used when no photo is available). */
    fun searchByKeyword(query: String, limit: Int = 20): List<SpeciesRecord> {
        val trimmed = query.trim()
        if (trimmed.isEmpty()) return emptyList()
        val database = database()
        val results = ArrayList<SpeciesRecord>(limit)
        database.rawQuery(
            "SELECT s.id, s.source, s.page, s.section, s.common_name, s.scientific_name, " +
                "s.family, s.size, s.description, s.locations_json, s.depth_min_m, s.depth_max_m, " +
                "s.habitats_json, s.image, s.embedding FROM species_fts f " +
                "JOIN species s ON s.id = f.id WHERE species_fts MATCH ? ORDER BY rank LIMIT ?",
            arrayOf("$trimmed*", limit.toString())
        ).use { c ->
            while (c.moveToNext()) results.add(recordFromCursor(c))
        }
        return results
    }

    fun close() {
        synchronized(lock) {
            db?.close()
            db = null
            loaded = false
            ids = emptyArray()
            locations = emptyArray()
            embS = FloatArray(0)
            embB = FloatArray(0)
            mrS = FloatArray(0)
            mrSpS = IntArray(0)
            mrB = FloatArray(0)
            mrSpB = IntArray(0)
            classIds = IntArray(0)
        }
    }

    private fun loadRecord(id: String): SpeciesRecord? {
        database().rawQuery(
            "SELECT id, source, page, section, common_name, scientific_name, family, size, " +
                "description, locations_json, depth_min_m, depth_max_m, habitats_json, image, embedding " +
                "FROM species WHERE id = ? LIMIT 1",
            arrayOf(id)
        ).use { c -> return if (c.moveToFirst()) recordFromCursor(c) else null }
    }

    private fun recordFromCursor(c: android.database.Cursor): SpeciesRecord {
        val emb = c.getBlob(14)?.let { blob ->
            if (blob.size < DIM_S * 4) null else {
                val buf = ByteBuffer.wrap(blob).order(ByteOrder.LITTLE_ENDIAN)
                FloatArray(DIM_S) { k -> buf.getFloat(k * 4) }
            }
        }
        return SpeciesRecord(
            id = c.getString(0),
            source = c.getString(1) ?: "",
            page = if (c.isNull(2)) 0 else c.getInt(2),
            section = c.getString(3) ?: "",
            commonName = c.getString(4) ?: "",
            scientificName = c.getString(5) ?: "",
            family = c.getString(6) ?: "",
            size = c.getString(7) ?: "",
            description = c.getString(8) ?: "",
            locations = parseJsonList(c.getString(9)),
            depthMinM = if (c.isNull(10)) null else c.getFloat(10),
            depthMaxM = if (c.isNull(11)) null else c.getFloat(11),
            habitats = parseJsonList(c.getString(12)),
            imageAssetPath = c.getString(13) ?: "",
            embedding = emb
        )
    }

    private fun parseJsonList(raw: String?): List<String> {
        if (raw.isNullOrBlank()) return emptyList()
        return try {
            val arr = JSONArray(raw)
            List(arr.length()) { idx -> arr.optString(idx) }.filter { it.isNotBlank() }
        } catch (_: Exception) {
            emptyList()
        }
    }

    private fun parseLocationTokens(query: String): List<String> {
        if (query.isBlank()) return emptyList()
        return query.lowercase()
            .split(Regex("[^\\p{L}\\p{N}]+"))
            .filter { it.length >= 3 }
    }

    private fun locationMatches(speciesLocationsJson: String, tokens: List<String>): Boolean {
        val haystack = speciesLocationsJson.lowercase()
        if (haystack.isEmpty() || haystack == "[]") return false
        return tokens.any { token -> haystack.contains(token) }
    }

    private fun l2(vec: FloatArray): FloatArray {
        var sum = 0.0
        for (v in vec) sum += (v * v).toDouble()
        val denom = kotlin.math.sqrt(sum).toFloat().coerceAtLeast(1e-8f)
        return FloatArray(vec.size) { vec[it] / denom }
    }
}
