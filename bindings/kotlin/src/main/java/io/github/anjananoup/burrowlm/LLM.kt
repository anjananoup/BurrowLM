package io.github.anjananoup.burrowlm

import java.io.Closeable

/** Thrown by every call that fails. [code] mirrors the C `brw_status`. */
class LLMException(val code: Int, message: String) : Exception(message) {
    companion object {
        const val CANCELLED = 11
        const val OUT_OF_MEMORY = 5
        const val DECRYPT = 3
        const val CONTEXT_FULL = 7
    }
}

enum class ComputeDevice(internal val raw: Int) { AUTO(0), CPU(1), GPU(2) }

data class ModelOptions(
    val device: ComputeDevice = ComputeDevice.AUTO,
    /** null = automatic, -1 = all layers on GPU */
    val gpuLayers: Int? = null,
    /** 0 = automatic */
    val contextLength: Int = 0,
    /** 0 = automatic */
    val threads: Int = 0,
    /** 0 = automatic (80% of available RAM), -1 = do not check */
    val memoryBudgetBytes: Long = 0,
)

data class GenerationOptions(
    val maxTokens: Int = 512,
    val temperature: Float = 0.7f,
    val topP: Float = 0.95f,
    val topK: Int = 40,
    val minP: Float = 0.05f,
    val repeatPenalty: Float = 1.1f,
    val seed: Int = 0,
    /** Optional GBNF grammar constraining the output. */
    val grammar: String? = null,
)

data class ModelInfo(
    val name: String,
    val architecture: String,
    val parameterCount: Long,
    val sizeBytes: Long,
    val layers: Int,
    val gpuLayers: Int,
    val contextLength: Int,
    val contextLengthTrained: Int,
    val embeddingDimension: Int,
)

data class DeviceInfo(
    val ramTotalBytes: Long,
    val ramAvailableBytes: Long,
    val gpuCount: Int,
    val vramTotalBytes: Long,
    val vramFreeBytes: Long,
    val unifiedMemory: Boolean,
)

/** Receives streamed text. Return false to stop generation. */
fun interface TokenCallback {
    fun onToken(piece: String): Boolean
}

/**
 * A model loaded on-device. Calls block, so run them on a background
 * dispatcher (e.g. `withContext(Dispatchers.Default)`). Task calls on one
 * model are serialized internally. Call [close] to release memory.
 */
class LLM private constructor(handle: Long) : Closeable {
    @Volatile private var handle: Long = handle

    private fun h(): Long {
        val v = handle
        check(v != 0L) { "LLM is closed" }
        return v
    }

    internal fun nativeHandle(): Long = h()

    companion object {
        init {
            System.loadLibrary("burrowlm_jni")
        }

        @JvmStatic @JvmOverloads
        fun load(path: String, options: ModelOptions = ModelOptions()): LLM = LLM(
            Native.modelLoad(path, options.device.raw, options.gpuLayers ?: GPU_LAYERS_AUTO,
                options.contextLength, options.threads, options.memoryBudgetBytes)
        )

        /** Load a model encrypted with [encrypt]. Keep [key] in the Android Keystore. */
        @JvmStatic @JvmOverloads
        fun loadEncrypted(path: String, key: ByteArray, options: ModelOptions = ModelOptions()): LLM = LLM(
            Native.modelLoadEncrypted(path, key, options.device.raw, options.gpuLayers ?: GPU_LAYERS_AUTO,
                options.contextLength, options.threads, options.memoryBudgetBytes)
        )

        /** 32 random bytes from the OS CSPRNG. */
        @JvmStatic fun generateKey(): ByteArray = Native.generateKey()

        @JvmStatic fun encrypt(input: String, output: String, key: ByteArray) = Native.encryptModel(input, output, key)

        @JvmStatic fun deviceInfo(): DeviceInfo {
            val v = Native.deviceInfo()
            return DeviceInfo(v[0], v[1], v[2].toInt(), v[3], v[4], v[5] != 0L)
        }

        /** 0 = silent, 1 = errors, 2 = warnings, 3 = info (to logcat on Android). */
        @JvmStatic fun setLogLevel(level: Int) = Native.setLogLevel(level)

        private const val GPU_LAYERS_AUTO = -2
    }

    val info: ModelInfo
        get() {
            val v = Native.modelInfoInts(h())
            return ModelInfo(Native.modelInfoName(h()), Native.modelInfoArch(h()), v[0], v[1],
                v[2].toInt(), v[3].toInt(), v[4].toInt(), v[5].toInt(), v[6].toInt())
        }

    /** Stop the running task (safe from any thread). */
    fun cancel() = Native.modelCancel(h())

    @JvmOverloads
    fun complete(prompt: String, options: GenerationOptions = GenerationOptions(), onToken: TokenCallback? = null): String =
        with(options) {
            Native.complete(h(), prompt, maxTokens, temperature, topP, topK, minP, repeatPenalty, seed, grammar, onToken)
        }

    @JvmOverloads
    fun newChat(systemPrompt: String? = null): ChatSession = ChatSession(this, Native.sessionCreate(h(), systemPrompt))

    @JvmOverloads
    fun summarize(text: String, maxWords: Int = 0): String = Native.summarize(h(), text, maxWords)

    /** Returns one of [labels]; the output is grammar-constrained. */
    fun classify(text: String, labels: List<String>): String =
        labels[Native.classify(h(), text, labels.toTypedArray())]

    /** Returns a JSON object string with exactly [fields] as keys. */
    @JvmOverloads
    fun extractJson(text: String, fields: List<String> = emptyList(), instruction: String? = null): String =
        Native.extractJson(h(), text, fields.toTypedArray(), instruction)

    fun translate(text: String, targetLanguage: String): String = Native.translate(h(), text, targetLanguage)

    fun answer(question: String, context: String): String = Native.answer(h(), question, context)

    /** L2-normalised sentence embedding. */
    fun embed(text: String): FloatArray = Native.embed(h(), text)

    override fun close() {
        val v = handle
        handle = 0
        if (v != 0L) Native.modelFree(v)
    }
}

/** Multi-turn conversation with its own context. Not thread-safe. */
class ChatSession internal constructor(private val model: LLM, handle: Long) : Closeable {
    @Volatile private var handle: Long = handle

    private fun h(): Long {
        val v = handle
        check(v != 0L) { "ChatSession is closed" }
        return v
    }

    @JvmOverloads
    fun send(message: String, options: GenerationOptions = GenerationOptions(), onToken: TokenCallback? = null): String =
        with(options) {
            Native.sessionChat(h(), message, maxTokens, temperature, topP, topK, minP, repeatPenalty, seed, grammar, onToken)
        }

    fun reset() = Native.sessionReset(h())
    fun cancel() = Native.sessionCancel(h())

    override fun close() {
        val v = handle
        handle = 0
        if (v != 0L) Native.sessionFree(v)
    }
}

class SearchHit(val docId: String, val text: String, val chunkIndex: Int, val score: Float) {
    override fun toString() = "SearchHit(docId=$docId, chunk=$chunkIndex, score=$score)"
}

class Answer(val text: String, sources: Array<SearchHit>) {
    val sources: List<SearchHit> = sources.toList()
    override fun toString() = "Answer(text=$text, sources=${sources.map { it.docId }})"
}

/**
 * Semantic search and question answering over the user's own documents.
 * [embedder] can be an embedding model (e.g. bge-small) or the chat model;
 * it must stay open while the index is used. Thread-safe. Calls block.
 */
class DocumentIndex private constructor(private val embedder: LLM, handle: Long) : Closeable {
    @Volatile private var handle: Long = handle

    private fun h(): Long {
        val v = handle
        check(v != 0L) { "DocumentIndex is closed" }
        return v
    }

    companion object {
        @JvmStatic @JvmOverloads
        fun create(embedder: LLM, chunkChars: Int = 800, overlapChars: Int = 120): DocumentIndex =
            DocumentIndex(embedder, Native.indexCreate(embedder.nativeHandle(), chunkChars, overlapChars))

        /** Load an index saved with [save]; pass the key if it was encrypted. */
        @JvmStatic @JvmOverloads
        fun load(embedder: LLM, path: String, key: ByteArray? = null): DocumentIndex =
            DocumentIndex(embedder, Native.indexLoad(embedder.nativeHandle(), path, key))
    }

    val count: Int get() = Native.indexCount(h())

    /** Adds or replaces a document; returns the number of chunks. */
    fun add(docId: String, text: String): Int = Native.indexAdd(h(), docId, text)

    fun remove(docId: String): Int = Native.indexRemove(h(), docId)

    @JvmOverloads
    fun search(query: String, topK: Int = 4): List<SearchHit> = Native.indexSearch(h(), query, topK).toList()

    @JvmOverloads
    fun ask(llm: LLM, question: String, topK: Int = 4): Answer = Native.indexAsk(llm.nativeHandle(), h(), question, topK)

    /** Save to disk; with a key (from the Android Keystore) the file is encrypted. */
    @JvmOverloads
    fun save(path: String, key: ByteArray? = null) = Native.indexSave(h(), path, key)

    override fun close() {
        val v = handle
        handle = 0
        if (v != 0L) Native.indexFree(v)
    }
}

internal object Native {
    @JvmStatic external fun modelLoad(path: String, device: Int, gpuLayers: Int, nCtx: Int, threads: Int, budget: Long): Long
    @JvmStatic external fun modelLoadEncrypted(path: String, key: ByteArray, device: Int, gpuLayers: Int, nCtx: Int, threads: Int, budget: Long): Long
    @JvmStatic external fun modelFree(h: Long)
    @JvmStatic external fun modelCancel(h: Long)
    @JvmStatic external fun modelInfoInts(h: Long): LongArray
    @JvmStatic external fun modelInfoName(h: Long): String
    @JvmStatic external fun modelInfoArch(h: Long): String
    @JvmStatic external fun complete(h: Long, prompt: String, maxTokens: Int, temp: Float, topP: Float, topK: Int,
                                     minP: Float, repeat: Float, seed: Int, grammar: String?, cb: TokenCallback?): String
    @JvmStatic external fun sessionCreate(h: Long, system: String?): Long
    @JvmStatic external fun sessionFree(s: Long)
    @JvmStatic external fun sessionReset(s: Long)
    @JvmStatic external fun sessionCancel(s: Long)
    @JvmStatic external fun sessionChat(s: Long, msg: String, maxTokens: Int, temp: Float, topP: Float, topK: Int,
                                        minP: Float, repeat: Float, seed: Int, grammar: String?, cb: TokenCallback?): String
    @JvmStatic external fun summarize(h: Long, text: String, maxWords: Int): String
    @JvmStatic external fun classify(h: Long, text: String, labels: Array<String>): Int
    @JvmStatic external fun extractJson(h: Long, text: String, fields: Array<String>, instruction: String?): String
    @JvmStatic external fun translate(h: Long, text: String, lang: String): String
    @JvmStatic external fun answer(h: Long, q: String, ctx: String): String
    @JvmStatic external fun embed(h: Long, text: String): FloatArray
    @JvmStatic external fun generateKey(): ByteArray
    @JvmStatic external fun encryptModel(input: String, output: String, key: ByteArray)
    @JvmStatic external fun deviceInfo(): LongArray
    @JvmStatic external fun setLogLevel(level: Int)
    @JvmStatic external fun indexCreate(embedder: Long, chunkChars: Int, overlapChars: Int): Long
    @JvmStatic external fun indexLoad(embedder: Long, path: String, key: ByteArray?): Long
    @JvmStatic external fun indexFree(idx: Long)
    @JvmStatic external fun indexCount(idx: Long): Int
    @JvmStatic external fun indexAdd(idx: Long, docId: String, text: String): Int
    @JvmStatic external fun indexRemove(idx: Long, docId: String): Int
    @JvmStatic external fun indexSearch(idx: Long, query: String, topK: Int): Array<SearchHit>
    @JvmStatic external fun indexAsk(llm: Long, idx: Long, question: String, topK: Int): Answer
    @JvmStatic external fun indexSave(idx: Long, path: String, key: ByteArray?)
}
