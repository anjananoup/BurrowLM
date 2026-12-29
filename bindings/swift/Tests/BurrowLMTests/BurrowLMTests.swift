import XCTest
@testable import BurrowLM

/// End-to-end tests of the Swift API.
///
/// Tests that need a model read its path from `BRW_TEST_MODEL` (a small chat GGUF such as
/// Qwen2.5-0.5B-Instruct) and are skipped when it is not set. `BRW_TEST_EMBED_MODEL` (an
/// embedding model such as bge-small) is optional: without it the chat model embeds too.
final class BurrowLMTests: XCTestCase {

    // One model for the whole run: loading it per test would dominate the run time.
    private static func env(_ name: String) -> String? {
        // Xcode passes TEST_RUNNER_<NAME> from the host to tests running in a simulator as <NAME>.
        guard let v = ProcessInfo.processInfo.environment[name], !v.isEmpty else { return nil }
        return v
    }
    private static let modelPath = env("BRW_TEST_MODEL")
    private static let embedPath = env("BRW_TEST_EMBED_MODEL")
    private static let shared: LLM? = modelPath.flatMap { try? LLM(path: $0) }
    private static let sharedEmbedder: LLM? = embedPath.flatMap { try? LLM(path: $0) } ?? shared

    private func model() throws -> LLM {
        guard let path = Self.modelPath else { throw XCTSkip("set BRW_TEST_MODEL to run model tests") }
        guard let m = Self.shared else { XCTFail("could not load \(path)"); throw XCTSkip("model failed to load") }
        return m
    }

    private func embedder() throws -> LLM {
        _ = try model()
        return try XCTUnwrap(Self.sharedEmbedder)
    }

    private var greedy: GenerationOptions {
        var o = GenerationOptions()
        o.temperature = 0
        o.maxTokens = 48
        return o
    }

    private func tempPath(_ name: String) -> String {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("burrowlm-swift-\(ProcessInfo.processInfo.processIdentifier)-\(name)").path
    }

    private func assertCode(_ code: Int32, _ body: () throws -> Void,
                            file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertThrowsError(try body(), file: file, line: line) { error in
            guard let e = error as? LLMError else { return XCTFail("not an LLMError: \(error)", file: file, line: line) }
            XCTAssertEqual(e.code, code, "\(e)", file: file, line: line)
            XCTAssertFalse(e.message.isEmpty, file: file, line: line)
        }
    }

    // MARK: no model needed

    func testDeviceInfo() throws {
        let d = try DeviceInfo.current()
        XCTAssertGreaterThan(d.ramTotal, 0)
        XCTAssertGreaterThan(d.ramAvailable, 0)
        XCTAssertGreaterThanOrEqual(d.gpuCount, 0)
    }

    func testGenerateKey() throws {
        let a = try LLM.generateKey(), b = try LLM.generateKey()
        XCTAssertEqual(a.count, 32)
        XCTAssertNotEqual(a, b)
    }

    func testLoadErrors() {
        assertCode(2 /* BRW_ERR_IO */) { _ = try LLM(path: "/nonexistent/model.gguf") }
        assertCode(1 /* BRW_ERR_INVALID_ARG */) { _ = try LLM(encryptedPath: "/nonexistent.brwm", key: Data(count: 5)) }
    }

    // MARK: model

    func testInfo() throws {
        let info = try model().info
        XCTAssertFalse(info.architecture.isEmpty)
        XCTAssertGreaterThan(info.layers, 0)
        XCTAssertGreaterThan(info.contextLength, 0)
        XCTAssertGreaterThan(info.parameterCount, 0)
        XCTAssertGreaterThan(info.embeddingDimension, 0)
        print("model \(info.name), \(info.layers) layers, gpu layers \(info.gpuLayers), ctx \(info.contextLength)")
    }

    func testCompleteStreamsTheSameText() throws {
        var pieces: [String] = []
        let text = try model().complete("The capital of France is", options: greedy) { pieces.append($0); return true }
        XCTAssertFalse(pieces.isEmpty)
        XCTAssertEqual(pieces.joined(), text)
        XCTAssertTrue(text.contains("Paris"), text)
    }

    func testCallbackCanStopEarly() throws {
        var calls = 0
        var o = greedy
        o.maxTokens = 200
        _ = try model().complete("Write a long story about a dragon.", options: o) { _ in calls += 1; return calls < 3 }
        XCTAssertEqual(calls, 3)
    }

    func testCancelFromCallback() throws {
        let m = try model()
        var o = greedy
        o.maxTokens = 200
        var calls = 0
        assertCode(LLMError.cancelledCode) {
            _ = try m.complete("Write a long story about a dragon.", options: o) { _ in
                calls += 1
                if calls == 3 { m.cancel() }
                return true
            }
        }
        // The model stays usable after a cancel.
        XCTAssertFalse(try m.complete("1, 2, 3,", options: greedy).isEmpty)
    }

    func testGrammar() throws {
        var o = greedy
        o.grammar = #"root ::= "yes" | "no""#
        let r = try model().complete("Is the sky blue? Answer yes or no:", options: o)
        XCTAssertTrue(["yes", "no"].contains(r), r)
    }

    func testClassify() throws {
        let labels = ["positive", "negative", "neutral"]
        let r = try model().classify("I absolutely love this phone, the battery lasts forever!", labels: labels)
        XCTAssertEqual(r, "positive")
    }

    func testClassifyUnicodeLabels() throws {
        let labels = ["café ☕", "pizza 🍕"]
        let r = try model().classify("I'd like a slice with extra cheese.", labels: labels)
        XCTAssertTrue(labels.contains(r), r)
    }

    // Optional fields: the model may answer null for a field it cannot find.
    private struct Person: Decodable {
        let name: String?
        let city: String?
    }

    func testExtractDecodable() throws {
        let m = try model()
        let json = try m.extractJSON("Maria is 34 years old and lives in Lisbon.", fields: ["name", "age", "city"])
        XCTAssertNoThrow(try JSONSerialization.jsonObject(with: Data(json.utf8)), json)
        let p = try m.extract(Person.self, from: "Maria is 34 years old and lives in Lisbon.", fields: ["name", "city"])
        XCTAssertTrue(p.city?.contains("Lisbon") ?? false, "\(p)")
        XCTAssertTrue(p.name.map { $0.isEmpty || $0.contains("Maria") } ?? true, "\(p)")
    }

    func testSummarizeTranslateAnswer() throws {
        let m = try model()
        let sum = try m.summarize("The meeting covered the Q3 budget. Marketing spend rises 10%. Hiring is frozen until "
                                  + "January. The new office opens in March.", maxWords: 20)
        XCTAssertFalse(sum.isEmpty)
        XCTAssertFalse(try m.translate("Good morning", to: "Spanish").isEmpty)
        let ans = try m.answer("When does the new office open?", context: "The new office opens in March 2027.")
        XCTAssertTrue(ans.contains("March"), ans)
    }

    func testEmbeddingsRankBySimilarity() throws {
        let m = try model()
        let a = try m.embed("The cat sits on the mat.")
        let b = try m.embed("A kitten is resting on the rug.")
        let c = try m.embed("Quarterly tax filing deadlines for corporations.")
        XCTAssertEqual(a.count, Int(m.info.embeddingDimension))
        XCTAssertEqual(a.count, b.count)
        func dot(_ x: [Float], _ y: [Float]) -> Float { zip(x, y).reduce(0) { $0 + $1.0 * $1.1 } }
        XCTAssertGreaterThan(dot(a, b), dot(a, c))
    }

    func testChatRemembers() throws {
        let chat = try model().makeChat(systemPrompt: "You are a helpful assistant. Keep answers short.")
        try chat.send("My name is Arun. Please remember it.", options: greedy)
        let r = try chat.send("What is my name?", options: greedy)
        XCTAssertTrue(r.contains("Arun"), r)
        chat.reset()
        XCTAssertFalse(try chat.send("Hello!", options: greedy).isEmpty)
    }

    func testAsyncAPI() async throws {
        let m = try model()
        let label = try await m.classify("The app crashes every time I open it.", labels: ["bug", "praise"])
        XCTAssertEqual(label, "bug")
        let chat = try m.makeChat()
        let reply = try await chat.send("Say hi.", options: greedy)
        XCTAssertFalse(reply.isEmpty)
        var streamed = ""
        for try await piece in m.stream("The capital of France is", options: greedy) { streamed += piece }
        XCTAssertTrue(streamed.contains("Paris"), streamed)
    }

    func testStreamStopsWhenConsumerStops() async throws {
        let m = try model()
        var o = greedy
        o.maxTokens = 200
        var n = 0
        for try await _ in m.stream("Write a long story about a dragon.", options: o) {
            n += 1
            if n == 3 { break }
        }
        XCTAssertEqual(n, 3)
        // Breaking out cancels the generation; the model must be free again afterwards.
        let after = try await m.translate("Thank you", to: "German")
        XCTAssertFalse(after.isEmpty)
    }

    // MARK: document index

    func testDocumentIndex() throws {
        let llm = try model(), emb = try embedder()
        let idx = try DocumentIndex(embedder: emb)
        XCTAssertGreaterThanOrEqual(try idx.add(id: "hr-policy", text:
            "Employees get 24 days of paid vacation per year. Unused vacation days can be carried over until "
            + "March 31 of the following year. Sick leave is unlimited with a doctor's note."), 1)
        try idx.add(id: "it-guide", text:
            "To reset your laptop password, open the self-service portal and choose Forgot password. "
            + "The IT help desk is on the second floor and opens at 8:00.")
        try idx.add(id: "cafeteria", text:
            "The cafeteria serves lunch from 12:00 to 14:00. Vegetarian and vegan options are available every day.")
        XCTAssertGreaterThanOrEqual(idx.count, 3)

        let hits = try idx.search("How do I change my password?", topK: 2)
        XCTAssertEqual(hits.count, 2)
        XCTAssertGreaterThanOrEqual(hits[0].score, hits[1].score)
        XCTAssertTrue(hits.contains { $0.docId == "it-guide" }, "\(hits.map(\.docId))")

        let answer = try idx.ask("Until when can unused vacation days be carried over?", using: llm, topK: 2)
        XCTAssertTrue(answer.text.contains("March"), answer.text)
        XCTAssertTrue(answer.sources.contains { $0.docId == "hr-policy" }, "\(answer.sources.map(\.docId))")

        XCTAssertGreaterThanOrEqual(try idx.remove(id: "cafeteria"), 1)
        let count = idx.count

        // Encrypted save/load, wrong key, plain save/load.
        let key = try LLM.generateKey()
        let enc = tempPath("index.brwm"), plain = tempPath("index.bin")
        defer { try? FileManager.default.removeItem(atPath: enc); try? FileManager.default.removeItem(atPath: plain) }
        try idx.save(to: enc, key: key)
        XCTAssertNil(try String(contentsOfFile: enc, encoding: .isoLatin1).range(of: "vacation"))
        assertCode(LLMError.decryptCode) { _ = try DocumentIndex(loadingFrom: enc, embedder: emb, key: try LLM.generateKey()) }
        let loaded = try DocumentIndex(loadingFrom: enc, embedder: emb, key: key)
        XCTAssertEqual(loaded.count, count)
        // A reloaded index must give exactly the same results as the original.
        func same(_ a: [SearchHit], _ b: [SearchHit]) {
            XCTAssertEqual(a.map(\.docId), b.map(\.docId))
            XCTAssertEqual(a.map(\.chunkIndex), b.map(\.chunkIndex))
            XCTAssertEqual(a.map(\.text), b.map(\.text))
            for (x, y) in zip(a, b) { XCTAssertEqual(x.score, y.score, accuracy: 1e-5) }
        }
        let query = "How many vacation days do I get?"
        let before = try idx.search(query, topK: 2)
        XCTAssertFalse(before.isEmpty)
        same(try loaded.search(query, topK: 2), before)
        try idx.save(to: plain)
        let loadedPlain = try DocumentIndex(loadingFrom: plain, embedder: emb)
        XCTAssertEqual(loadedPlain.count, count)
        same(try loadedPlain.search(query, topK: 2), before)
    }

    func testAsyncDocumentIndex() async throws {
        let llm = try model(), emb = try embedder()
        let idx = try DocumentIndex(embedder: emb)
        _ = try await idx.add(id: "shipping", text: "Express shipping costs 9 euros and arrives the next working day.")
        _ = try await idx.add(id: "returns", text: "Items can be returned within 30 days for a full refund.")
        let hits = try await idx.search("How much is express shipping?", topK: 1)
        XCTAssertEqual(hits.first?.docId, "shipping")
        let a = try await idx.ask("How much does express shipping cost?", using: llm, topK: 1)
        XCTAssertTrue(a.text.contains("9"), a.text)
    }

    // MARK: encrypted model

    func testEncryptedModelRoundTrip() throws {
        guard let path = Self.modelPath else { throw XCTSkip("set BRW_TEST_MODEL to run model tests") }
        let key = try LLM.generateKey()
        let enc = tempPath("model.brwm")
        defer { try? FileManager.default.removeItem(atPath: enc) }
        try LLM.encrypt(modelAt: path, to: enc, key: key)
        assertCode(LLMError.decryptCode) { _ = try LLM(encryptedPath: enc, key: try LLM.generateKey()) }
        var opts = ModelOptions()
        opts.contextLength = 512
        let m = try LLM(encryptedPath: enc, key: key, options: opts)
        XCTAssertTrue(try m.complete("The capital of France is", options: greedy).contains("Paris"))
    }
}
