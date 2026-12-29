import Foundation
import BurrowLMCore

/// Error thrown by every BurrowLM call. `code` mirrors `brw_status`.
public struct LLMError: Error, CustomStringConvertible {
    public let code: Int32
    public let message: String
    public var description: String { "BurrowLM error \(code): \(message)" }

    public static let cancelledCode = Int32(BRW_ERR_CANCELLED.rawValue)
    public static let outOfMemoryCode = Int32(BRW_ERR_OUT_OF_MEMORY.rawValue)
    public static let decryptCode = Int32(BRW_ERR_DECRYPT.rawValue)
}

@inline(__always)
private func check(_ status: brw_status) throws {
    guard status == BRW_OK else {
        throw LLMError(code: Int32(status.rawValue), message: String(cString: brw_last_error()))
    }
}

private func takeString(_ p: UnsafeMutablePointer<CChar>?) -> String {
    guard let p else { return "" }
    defer { brw_string_free(p) }
    return String(cString: p)
}

public enum ComputeDevice {
    case auto, cpu, gpu
    var raw: brw_device_pref {
        switch self {
        case .auto: return BRW_DEVICE_AUTO
        case .cpu: return BRW_DEVICE_CPU
        case .gpu: return BRW_DEVICE_GPU
        }
    }
}

public struct ModelOptions {
    public var device: ComputeDevice = .auto
    /// nil = automatic, -1 = all layers
    public var gpuLayers: Int32? = nil
    /// 0 = automatic
    public var contextLength: Int32 = 0
    /// 0 = automatic
    public var threads: Int32 = 0
    /// 0 = automatic (80% of available memory), -1 = no check
    public var memoryBudgetBytes: Int64 = 0
    public init() {}

    var raw: brw_model_params {
        var p = brw_model_default_params()
        p.device = device.raw
        p.n_gpu_layers = gpuLayers ?? Int32(BRW_GPU_LAYERS_AUTO)
        p.n_ctx = contextLength
        p.n_threads = threads
        p.memory_budget_bytes = memoryBudgetBytes
        return p
    }
}

public struct GenerationOptions {
    public var maxTokens: Int32 = 512
    public var temperature: Float = 0.7
    public var topP: Float = 0.95
    public var topK: Int32 = 40
    public var minP: Float = 0.05
    public var repeatPenalty: Float = 1.1
    public var seed: UInt32 = 0
    /// Optional GBNF grammar constraining the output.
    public var grammar: String? = nil
    public init() {}
}

public struct ModelInfo {
    public let name: String
    public let architecture: String
    public let parameterCount: Int64
    public let sizeBytes: Int64
    public let layers: Int32
    public let gpuLayers: Int32
    public let contextLength: Int32
    public let embeddingDimension: Int32
}

public struct DeviceInfo {
    public let ramTotal: Int64
    public let ramAvailable: Int64
    public let gpuCount: Int32
    public let gpuName: String
    public let vramFree: Int64
    public let unifiedMemory: Bool

    public static func current() throws -> DeviceInfo {
        var d = brw_device_info()
        try check(brw_get_device_info(&d))
        let name = withUnsafePointer(to: d.gpu_name) {
            $0.withMemoryRebound(to: CChar.self, capacity: 128) { String(cString: $0) }
        }
        return DeviceInfo(ramTotal: d.ram_total_bytes, ramAvailable: d.ram_available_bytes,
                          gpuCount: d.gpu_count, gpuName: name, vramFree: d.vram_free_bytes,
                          unifiedMemory: d.gpu_unified_memory)
    }
}

/// Boxed streaming closure passed through the C callback's user_data.
private final class TokenSink {
    let onToken: (String) -> Bool
    init(_ f: @escaping (String) -> Bool) { onToken = f }
}

private let tokenTrampoline: brw_token_callback = { piece, user in
    guard let piece, let user else { return true }
    let sink = Unmanaged<TokenSink>.fromOpaque(user).takeUnretainedValue()
    return sink.onToken(String(cString: piece))
}

/// Runs `body` with a C brw_gen_params whose grammar pointer stays valid.
private func withGenParams<T>(_ o: GenerationOptions, _ body: (UnsafePointer<brw_gen_params>) throws -> T) rethrows -> T {
    var p = brw_gen_default_params()
    p.max_tokens = o.maxTokens
    p.temperature = o.temperature
    p.top_p = o.topP
    p.top_k = o.topK
    p.min_p = o.minP
    p.repeat_penalty = o.repeatPenalty
    p.seed = o.seed
    if let g = o.grammar {
        return try g.withCString { cg in
            p.grammar = cg
            return try withUnsafePointer(to: &p) { try body($0) }
        }
    }
    return try withUnsafePointer(to: &p) { try body($0) }
}

private func withCStringArray<T>(_ strings: [String], _ body: (UnsafePointer<UnsafePointer<CChar>?>) throws -> T) rethrows -> T {
    let dup = strings.map { strdup($0) }
    defer { dup.forEach { free($0) } }
    let ptrs = dup.map { UnsafePointer<CChar>($0) }
    return try ptrs.withUnsafeBufferPointer { try body($0.baseAddress!) }
}

/// A loaded on-device model. Thread-safe: task calls are serialized internally.
/// Calls are blocking; use the `async` variants from the main thread.
public final class LLM: @unchecked Sendable {
    let handle: OpaquePointer

    /// Load a plain GGUF model file.
    public init(path: String, options: ModelOptions = ModelOptions()) throws {
        var p = options.raw
        var h: OpaquePointer?
        try check(brw_model_load(path, &p, &h))
        handle = h!
    }

    /// Load a model encrypted with `LLM.encrypt`. Keep `key` in the Keychain.
    public init(encryptedPath: String, key: Data, options: ModelOptions = ModelOptions()) throws {
        guard key.count == 32 else { throw LLMError(code: Int32(BRW_ERR_INVALID_ARG.rawValue), message: "key must be 32 bytes") }
        var p = options.raw
        var h: OpaquePointer?
        try key.withUnsafeBytes { kb in
            try check(brw_model_load_encrypted(encryptedPath, kb.bindMemory(to: UInt8.self).baseAddress, &p, &h))
        }
        handle = h!
    }

    deinit { brw_model_free(handle) }

    public var info: ModelInfo {
        var i = brw_model_info()
        _ = brw_model_get_info(handle, &i)
        func str<T>(_ t: T, _ n: Int) -> String {
            withUnsafePointer(to: t) { $0.withMemoryRebound(to: CChar.self, capacity: n) { String(cString: $0) } }
        }
        return ModelInfo(name: str(i.name, 128), architecture: str(i.architecture, 64),
                         parameterCount: i.n_params, sizeBytes: i.size_bytes, layers: i.n_layers,
                         gpuLayers: i.n_gpu_layers, contextLength: i.n_ctx, embeddingDimension: i.n_embd)
    }

    /// Stop the running task on this model (callable from any thread).
    public func cancel() { brw_model_cancel(handle) }

    // MARK: generation

    @discardableResult
    public func complete(_ prompt: String, options: GenerationOptions = GenerationOptions(),
                         onToken: ((String) -> Bool)? = nil) throws -> String {
        var out: UnsafeMutablePointer<CChar>?
        try withGenParams(options) { gp in
            if let onToken {
                let sink = Unmanaged.passRetained(TokenSink(onToken))
                defer { sink.release() }
                try check(brw_complete(handle, prompt, gp, tokenTrampoline, sink.toOpaque(), &out))
            } else {
                try check(brw_complete(handle, prompt, gp, nil, nil, &out))
            }
        }
        return takeString(out)
    }

    public func makeChat(systemPrompt: String? = nil) throws -> ChatSession {
        try ChatSession(model: self, systemPrompt: systemPrompt)
    }

    // MARK: tasks

    public func summarize(_ text: String, maxWords: Int32 = 0) throws -> String {
        var out: UnsafeMutablePointer<CChar>?
        try check(brw_summarize(handle, text, maxWords, &out))
        return takeString(out)
    }

    /// Returns one of `labels`.
    public func classify(_ text: String, labels: [String]) throws -> String {
        var idx: Int32 = -1
        try withCStringArray(labels) { try check(brw_classify(handle, text, $0, labels.count, &idx)) }
        return labels[Int(idx)]
    }

    /// Returns a JSON object string with exactly `fields` as keys.
    public func extractJSON(_ text: String, fields: [String] = [], instruction: String? = nil) throws -> String {
        var out: UnsafeMutablePointer<CChar>?
        try withCStringArray(fields.isEmpty ? [""] : fields) { arr in
            try check(brw_extract_json(handle, text, fields.isEmpty ? nil : arr, fields.count, instruction, &out))
        }
        return takeString(out)
    }

    /// Decode extracted JSON straight into a Decodable type.
    /// The model can answer `null` for a field it cannot find, so declare the fields as optionals.
    public func extract<T: Decodable>(_ type: T.Type, from text: String, fields: [String]) throws -> T {
        let json = try extractJSON(text, fields: fields)
        return try JSONDecoder().decode(T.self, from: Data(json.utf8))
    }

    public func translate(_ text: String, to language: String) throws -> String {
        var out: UnsafeMutablePointer<CChar>?
        try check(brw_translate(handle, text, language, &out))
        return takeString(out)
    }

    public func answer(_ question: String, context: String) throws -> String {
        var out: UnsafeMutablePointer<CChar>?
        try check(brw_answer(handle, question, context, &out))
        return takeString(out)
    }

    public func embed(_ text: String) throws -> [Float] {
        var dim: Int32 = 0
        try check(brw_embed(handle, text, nil, 0, &dim))
        var v = [Float](repeating: 0, count: Int(dim))
        try v.withUnsafeMutableBufferPointer { try check(brw_embed(handle, text, $0.baseAddress, dim, &dim)) }
        return v
    }

    // MARK: async wrappers (run off the calling actor)

    public func summarize(_ text: String, maxWords: Int32 = 0) async throws -> String {
        try await Task.detached { try self.summarize(text, maxWords: maxWords) }.value
    }
    public func classify(_ text: String, labels: [String]) async throws -> String {
        try await Task.detached { try self.classify(text, labels: labels) }.value
    }
    public func extractJSON(_ text: String, fields: [String] = [], instruction: String? = nil) async throws -> String {
        try await Task.detached { try self.extractJSON(text, fields: fields, instruction: instruction) }.value
    }
    public func translate(_ text: String, to language: String) async throws -> String {
        try await Task.detached { try self.translate(text, to: language) }.value
    }
    public func answer(_ question: String, context: String) async throws -> String {
        try await Task.detached { try self.answer(question, context: context) }.value
    }
    public func embed(_ text: String) async throws -> [Float] {
        try await Task.detached { try self.embed(text) }.value
    }

    /// Stream a completion as an AsyncThrowingStream of text pieces.
    public func stream(_ prompt: String, options: GenerationOptions = GenerationOptions()) -> AsyncThrowingStream<String, Error> {
        AsyncThrowingStream { continuation in
            let task = Task.detached {
                do {
                    try self.complete(prompt, options: options) { piece in
                        continuation.yield(piece)
                        return !Task.isCancelled
                    }
                    continuation.finish()
                } catch { continuation.finish(throwing: error) }
            }
            continuation.onTermination = { _ in task.cancel(); self.cancel() }
        }
    }

    // MARK: encryption

    /// 32 random bytes from the OS CSPRNG. Store them in the Keychain.
    public static func generateKey() throws -> Data {
        var k = [UInt8](repeating: 0, count: 32)
        try check(brw_generate_key(&k))
        defer { brw_secure_zero(&k, 32) }
        return Data(k)
    }

    public static func encrypt(modelAt input: String, to output: String, key: Data) throws {
        try key.withUnsafeBytes { kb in
            try check(brw_encrypt_model_file(input, output, kb.bindMemory(to: UInt8.self).baseAddress))
        }
    }
}

/// Multi-turn conversation with its own KV cache. Not thread-safe; use one
/// session per conversation.
public final class ChatSession: @unchecked Sendable {
    private let model: LLM // keeps the model alive
    private let handle: OpaquePointer

    init(model: LLM, systemPrompt: String?) throws {
        self.model = model
        var h: OpaquePointer?
        try check(brw_session_create(model.handle, systemPrompt, &h))
        handle = h!
    }

    deinit { brw_session_free(handle) }

    public func reset() { brw_session_reset(handle) }
    public func cancel() { brw_session_cancel(handle) }

    @discardableResult
    public func send(_ message: String, options: GenerationOptions = GenerationOptions(),
                     onToken: ((String) -> Bool)? = nil) throws -> String {
        var out: UnsafeMutablePointer<CChar>?
        try withGenParams(options) { gp in
            if let onToken {
                let sink = Unmanaged.passRetained(TokenSink(onToken))
                defer { sink.release() }
                try check(brw_session_chat(handle, message, gp, tokenTrampoline, sink.toOpaque(), &out))
            } else {
                try check(brw_session_chat(handle, message, gp, nil, nil, &out))
            }
        }
        return takeString(out)
    }

    public func send(_ message: String, options: GenerationOptions = GenerationOptions()) async throws -> String {
        try await Task.detached { try self.send(message, options: options) }.value
    }
}

// MARK: - Document index (local RAG)

public struct SearchHit {
    public let docId: String
    public let text: String
    public let chunkIndex: Int32
    public let score: Float
}

public struct Answer {
    public let text: String
    public let sources: [SearchHit]
}

private func readHits(_ hits: UnsafeMutablePointer<brw_search_hit>?, _ count: Int32) -> [SearchHit] {
    guard let hits else { return [] }
    defer { brw_search_hits_free(hits, count) }
    return (0..<Int(count)).map { i in
        let h = hits[i]
        return SearchHit(docId: h.doc_id.map { String(cString: $0) } ?? "",
                         text: h.text.map { String(cString: $0) } ?? "",
                         chunkIndex: h.chunk_index, score: h.score)
    }
}

/// Semantic search and question answering over the user's own documents.
/// The embedder model is kept alive by the index. Thread-safe.
public final class DocumentIndex: @unchecked Sendable {
    private let embedder: LLM
    private let handle: OpaquePointer

    /// - Parameter embedder: an embedding model (e.g. bge-small) or the chat model itself.
    public init(embedder: LLM, chunkChars: Int32 = 800, overlapChars: Int32 = 120) throws {
        self.embedder = embedder
        var p = brw_index_params(chunk_chars: chunkChars, overlap_chars: overlapChars)
        var h: OpaquePointer?
        try check(brw_index_create(embedder.handle, &p, &h))
        handle = h!
    }

    /// Load an index saved with `save(to:key:)`.
    public init(loadingFrom path: String, embedder: LLM, key: Data? = nil) throws {
        self.embedder = embedder
        var h: OpaquePointer?
        if let key {
            try key.withUnsafeBytes { kb in
                try check(brw_index_load(embedder.handle, path, kb.bindMemory(to: UInt8.self).baseAddress, &h))
            }
        } else {
            try check(brw_index_load(embedder.handle, path, nil, &h))
        }
        handle = h!
    }

    deinit { brw_index_free(handle) }

    public var count: Int32 { brw_index_count(handle) }

    /// Adds or replaces a document; returns the number of chunks.
    @discardableResult
    public func add(id: String, text: String) throws -> Int32 {
        var n: Int32 = 0
        try check(brw_index_add(handle, id, text, &n))
        return n
    }

    @discardableResult
    public func remove(id: String) throws -> Int32 {
        var n: Int32 = 0
        try check(brw_index_remove(handle, id, &n))
        return n
    }

    public func search(_ query: String, topK: Int32 = 4) throws -> [SearchHit] {
        var hits: UnsafeMutablePointer<brw_search_hit>?
        var n: Int32 = 0
        try check(brw_index_search(handle, query, topK, &hits, &n))
        return readHits(hits, n)
    }

    public func ask(_ question: String, using llm: LLM, topK: Int32 = 4) throws -> Answer {
        var ans: UnsafeMutablePointer<CChar>?
        var src: UnsafeMutablePointer<brw_search_hit>?
        var n: Int32 = 0
        try check(brw_ask(llm.handle, handle, question, topK, &ans, &src, &n))
        return Answer(text: takeString(ans), sources: readHits(src, n))
    }

    /// Save to disk; pass a key (from the Keychain) to encrypt the file.
    public func save(to path: String, key: Data? = nil) throws {
        if let key {
            try key.withUnsafeBytes { kb in
                try check(brw_index_save(handle, path, kb.bindMemory(to: UInt8.self).baseAddress))
            }
        } else {
            try check(brw_index_save(handle, path, nil))
        }
    }

    public func add(id: String, text: String) async throws -> Int32 {
        try await Task.detached { try self.add(id: id, text: text) }.value
    }
    public func search(_ query: String, topK: Int32 = 4) async throws -> [SearchHit] {
        try await Task.detached { try self.search(query, topK: topK) }.value
    }
    public func ask(_ question: String, using llm: LLM, topK: Int32 = 4) async throws -> Answer {
        try await Task.detached { try self.ask(question, using: llm, topK: topK) }.value
    }
}
