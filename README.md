# BurrowLM

> Run small open LLMs inside your app, on the device. C API prefix: `brw_`.

A small C/C++ library that runs open LLMs **fully on the device**: no server and no network.
It exposes task-level APIs (summarize, classify, extract JSON, translate, answer, chat, embed).
It is built on [llama.cpp](https://github.com/ggml-org/llama.cpp) and ships bindings for
**iOS (Swift)**, **Android (Kotlin)** and **Windows (C#)**.

- **Private by design.** The model and all data stay on the device. Users can bring their own GGUF model.
- **Encrypted models.** `.brwm` files are decrypted into memory only. A wrong key or a modified file is rejected.
- **RAM or VRAM, chosen automatically.** The library uses the GPU (Metal, Vulkan, CUDA) when one is present
  and falls back to the CPU and RAM. It checks the memory budget before loading, so an oversized
  model returns a clean error instead of the app being killed.
- **Reliable task output.** Classification and JSON extraction are grammar-constrained, so results always
  parse.
- **Search your own documents.** A local document index ("RAG") lets you add files, search them by
  meaning, and answer questions from them with the sources listed. The index can be saved encrypted.
- **Plain C ABI.** Any language with an FFI can use it (Flutter, React Native and Unity bindings are possible later).

```
┌─────────────── your app ───────────────┐
│ Swift │ Kotlin (JNI) │ C# (P/Invoke)   │
├────────────────────────────────────────┤
│ burrowlm.h  (stable C API)             │
├────────────────────────────────────────┤
│ tasks · chat sessions · grammars       │
│ memory planner (RAM/VRAM, ctx size)    │
│ model decryption (XChaCha20-Poly1305)  │
├────────────────────────────────────────┤
│ llama.cpp / ggml: CPU · Metal ·        │
│ Vulkan · CUDA                          │
└────────────────────────────────────────┘
```

## Repository layout

| Path | What |
|---|---|
| `include/burrowlm/burrowlm.h` | The public C API (single header) |
| `src/` | Core: `burrowlm.cpp` (engine, tasks), `crypto.cpp`, `device.cpp`, `grammar.cpp` |
| `tools/burrowlm_cli.cpp` | `burrowlm-cli`: try every task from a terminal, generate keys, encrypt models |
| `tests/test_burrowlm.cpp` | Unit tests, plus integration tests when `BRW_TEST_MODEL` is set |
| `bindings/swift` | Swift package (`BurrowLM`) over `BurrowLMCore.xcframework` |
| `bindings/kotlin` | Android library (AAR) with JNI bridge |
| `bindings/csharp` | .NET 8 library for Windows (also runs on Linux/macOS) |
| `scripts/` | `build-apple.sh`, `build-android.sh`, `build-windows.ps1` |

## Build

Requires CMake 3.21+ and a C++17 compiler. llama.cpp (pinned to `v1.2.0`) and Monocypher are
downloaded by CMake.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/burrowlm-tests                                   # unit tests
BRW_TEST_MODEL=/path/to/model.gguf ./build/burrowlm-tests  # + integration tests
```

| Target | Command | GPU |
|---|---|---|
| iOS + macOS | `./scripts/build-apple.sh` (on a Mac) → `bindings/swift/BurrowLMCore.xcframework` | Metal |
| Android | `ANDROID_HOME=… ./scripts/build-android.sh [vulkan]` → AAR | CPU (NEON); Vulkan optional |
| Windows | `.\scripts\build-windows.ps1 [-Backend cpu\|vulkan\|cuda] [-Arch x64\|ARM64]` → `burrowlm.dll` | Vulkan or CUDA |
| Linux / macOS desktop | the CMake commands above | add `-DGGML_VULKAN=ON` / `-DGGML_CUDA=ON` |

## Try it from the terminal

```bash
burrowlm-cli device
burrowlm-cli info      -m qwen2.5-1.5b-instruct-q4_k_m.gguf
burrowlm-cli summarize -m model.gguf "long text…"
burrowlm-cli classify  -m model.gguf "The app keeps crashing" bug feature-request question
burrowlm-cli extract   -m model.gguf "Maria is 34 and lives in Lisbon" name age city
burrowlm-cli translate -m model.gguf "Good morning" Spanish
burrowlm-cli answer    -m model.gguf "When does it open?" "The office opens in March."
burrowlm-cli chat      -m model.gguf --system "You are a helpful assistant"
burrowlm-cli embed     -m model.gguf "some text"
burrowlm-cli ask       -m model.gguf --embed bge-small.gguf "How much is express shipping?" faq.txt policy.md
```

## Using the library

### C / C++
```c
#include <burrowlm/burrowlm.h>

brw_model *m;
if (brw_model_load("model.gguf", NULL, &m) != BRW_OK) {
    fprintf(stderr, "%s\n", brw_last_error());
    return 1;
}

const char *labels[] = {"positive", "negative", "neutral"};
int32_t idx;
brw_classify(m, "I love it!", labels, 3, &idx);

char *json;
const char *fields[] = {"name", "age"};
brw_extract_json(m, "Maria is 34", fields, 2, NULL, &json);   // {"name": "Maria", "age": 34}
brw_string_free(json);

brw_session *chat;
brw_session_create(m, "You are concise.", &chat);
brw_session_chat(chat, "Hi!", NULL, on_token, NULL, NULL);   // streams through on_token
brw_session_free(chat);
brw_model_free(m);
```

### Swift (iOS / macOS)
```swift
import BurrowLM

let llm = try LLM(path: Bundle.main.path(forResource: "model", ofType: "gguf")!)
let mood = try await llm.classify(review, labels: ["positive", "negative", "neutral"])
let summary = try await llm.summarize(article, maxWords: 60)

struct Contact: Decodable { let name: String?; let phone: String? }
let contact = try llm.extract(Contact.self, from: emailBody, fields: ["name", "phone"])

for try await piece in llm.stream("Write a haiku about rain") { print(piece, terminator: "") }

let chat = try llm.makeChat(systemPrompt: "You are a helpful assistant.")
let reply = try await chat.send("Hello!")
```

### Kotlin (Android)
```kotlin
import io.github.anjananoup.burrowlm.*

val llm = LLM.load(File(filesDir, "model.gguf").path)          // call off the main thread
val label = llm.classify(text, listOf("bug", "feature", "question"))
val json = llm.extractJson(invoice, listOf("vendor", "total", "date"))

llm.newChat("You are a helpful assistant.").use { chat ->
    chat.send("Hello!") { piece -> runOnUiThread { textView.append(piece) }; true }
}
llm.close()
```

### C# (Windows)
```csharp
using BurrowLM;

using var llm = await LLM.LoadAsync(@"C:\models\model.gguf");
string label = await llm.ClassifyAsync(ticket, new[] { "urgent", "normal", "low" });
string json  = llm.ExtractJson(email, new[] { "person", "date", "time" });

using var chat = llm.NewChat("You are a helpful assistant.");
chat.Send("Hello!", onToken: piece => { Console.Write(piece); return true; });
```

## Task API

| Call | What it does |
|---|---|
| `brw_complete` | Raw text completion with streaming |
| `brw_session_*` | Multi-turn chat. Each session keeps its own KV cache, so earlier turns are not re-processed. |
| `brw_summarize` | Summary, with an optional word limit |
| `brw_classify` | Picks exactly one of your labels (grammar-constrained) |
| `brw_extract_json` | JSON object with exactly your keys (grammar-constrained, always valid) |
| `brw_translate` | Translation into any language the model knows |
| `brw_answer` | Answers from supplied context only (for RAG over local documents) |
| `brw_embed` | L2-normalised sentence embedding (for semantic search and clustering) |
| `brw_index_*`, `brw_ask` | Local document index: add/remove documents, semantic search, answers with sources, encrypted save/load |
| `brw_gen_params.grammar` | Your own GBNF grammar for any custom output format |

Chat sessions handle long conversations: when the history no longer fits the context, the oldest
turns are dropped automatically (the system prompt is kept) and room is always reserved for the reply.

Every call returns an `brw_status`; `brw_last_error()` explains failures. `brw_model_cancel()` and
`brw_session_cancel()` stop a running generation from any thread.

## Searching your own documents (RAG)

```c
brw_model *llm, *embedder;                       // embedder: e.g. bge-small (36 MB), or reuse llm
brw_index *idx;
brw_index_create(embedder, NULL, &idx);
brw_index_add(idx, "returns.txt", returns_text, NULL);   // chunked + embedded on device
brw_index_add(idx, "shipping.txt", shipping_text, NULL);

char *answer; brw_search_hit *src; int32_t n;
brw_ask(llm, idx, "How much is express shipping?", 4, &answer, &src, &n);
// answer = "Express delivery costs 9 EUR."; src[0].doc_id = "shipping.txt"

brw_index_save(idx, "docs.brwm", key);           // encrypted at rest
```

The same API exists in every binding: `DocumentIndex` in Swift, Kotlin and C#. Search is brute-force
cosine similarity, which is fast for thousands of chunks (a typical app library). A small dedicated
embedding model such as `bge-small-en-v1.5` gives better search than the chat model and costs only
~40 MB of RAM. An index remembers which embedder built it and refuses to load with a different one.

## Memory: RAM vs VRAM

`brw_model_load` reads the GGUF header, measures the device (`brw_get_device_info`) and then:

1. **Discrete GPU** (Windows/Linux with Vulkan or CUDA): it puts as many layers in VRAM as fit
   (keeping 10% headroom) and the rest in RAM.
2. **Unified memory** (Apple Metal, phones): GPU and CPU share RAM, so all layers go to the GPU for speed.
3. **No GPU**: everything stays in RAM. Plain models are memory-mapped by default, so pages are loaded on demand.
4. **Context size**: defaults to `min(trained context, 4096)`. It is halved down to 512 if needed to fit
   the budget.
5. **Budget check**: if the model still does not fit 80% of available RAM, loading fails with
   `BRW_ERR_OUT_OF_MEMORY` and a message. On iOS the limit is the per-app limit
   (`os_proc_available_memory`), not physical RAM.

You can override any of this with `brw_model_params`: `device`, `n_gpu_layers`, `n_ctx`,
`memory_budget_bytes` (`-1` disables the check).

## Encrypted models

```bash
burrowlm-cli keygen > model.key                                # 32 random bytes, hex
burrowlm-cli encrypt model.gguf model.brwm --key-file model.key
```

At runtime, call `brw_model_load_encrypted(path, key, …)` (Swift: `LLM(encryptedPath:key:)`,
Kotlin: `LLM.loadEncrypted`, C#: `LLM.LoadEncrypted`).

**Format.** A 48-byte header, then 1 MiB chunks sealed with XChaCha20-Poly1305 (Monocypher's
authenticated stream, with key ratcheting). The header and a "final chunk" flag are
authenticated with every chunk. Wrong keys, bit flips, truncation, reordering and header edits all fail
with `BRW_ERR_DECRYPT`.

**Key storage.** Never hard-code the key in the app. Use the iOS Keychain, the Android Keystore
(wrap the key with a Keystore AES key) or Windows DPAPI (`ProtectedData`). Common setups:
- Your app downloads the model and a per-user key from your server after login.
- The user brings their own model, and the app encrypts it on first import with a key it generates
  (`brw_generate_key`) and keeps in the keystore.

### Security notes (read before relying on it)
- Encryption protects the model **at rest and in transit** (copied files, backups, a stolen APK or IPA).
  While the model is loaded, its weights are in process memory. Someone with root or a debugger on an
  unlocked device can dump them. No on-device scheme fully prevents that.
- Plaintext weights are never written to disk on iOS, Android, macOS or Linux (`fmemopen`).
  **Windows has no `fmemopen`.** The current fallback writes the decrypted model to a delete-on-close
  temporary file, flagged temporary so it stays in the OS file cache. The OS may still flush it to disk
  under memory pressure. A fully in-memory Windows path is on the roadmap.
- Peak RAM while loading an encrypted model is about 2× the model size. The decrypted buffer is wiped
  as soon as the engine has copied the weights.
- Prompts and outputs never leave the device. The library makes no network calls.

## Choosing a model

Any GGUF that llama.cpp supports will load. Good small instruct models, at Q4_K_M quantisation:

| Model | Approx. RAM | Notes |
|---|---|---|
| Qwen2.5 0.5B Instruct | ~0.8 GB | Fastest; fine for tests and simple extraction. Weak at reasoning. |
| Llama 3.2 1B Instruct / Gemma 3 1B | ~1.2 GB | Good minimum for phones |
| Qwen2.5 1.5B / 3B Instruct | 1.5–2.8 GB | Best balance for tasks on recent phones |
| Phi-3.5 mini / Llama 3.2 3B / Gemma 3 4B | 2.5–3.5 GB | Better quality. Needs flagship phones or a desktop. |

For best embedding quality, load a dedicated embedding model (e.g. `nomic-embed-text`, `bge-small`)
as a second `brw_model` and use it with `brw_embed`.

## Verification status

| Part | Status |
|---|---|
| Core library + `burrowlm-cli` (Linux x86-64, CPU) | ✅ 112/112 tests pass with Qwen2.5-0.5B + bge-small (all tasks, chat memory and history trimming, cancel, embeddings, document index, encrypted model/index, tamper detection) |
| Kotlin binding + JNI bridge | ✅ JNI bridge run on a desktop JVM against the real model (incl. emoji round-trip) |
| Android AAR | ✅ built with Gradle 8.14 + NDK 27.2 (arm64-v8a, x86_64, 16 KB page aligned). Not yet run on a phone or emulator. |
| C# binding | ✅ built with .NET 8 and run on Linux against `libburrowlm.so`: `bindings/csharp/BurrowLM.Smoke` passes 11/11 end-to-end checks |
| Swift binding / iOS xcframework | ✅ built on GitHub Actions (`macos-26`, Apple silicon): `BurrowLMCore.xcframework` for iOS device, iOS simulator and macOS; the Swift package compiles for macOS and iOS. 86/86 C++ end-to-end tests pass on macOS. The Swift API itself has not been run yet, and nothing has run on an iPhone. |
| Windows `burrowlm.dll` | ✅ built with Visual Studio 2022 on GitHub Actions (Windows x64, CPU). 86/86 C++ end-to-end tests and the C# check program pass there, including encrypted model loading. Not yet run on Windows on Arm or with a GPU. |
| GPU paths (Metal / Vulkan / CUDA) | ✅ Metal: the macOS end-to-end tests ran with all 24 layers on the GPU. ⚠️ Vulkan and CUDA untested (no such GPU in CI). |

## Performance tips
- **Android:** the default AAR targets baseline ARMv8 so it runs on every arm64 phone. For noticeably
  faster prompt processing on 2019+ phones, add `-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod` (or
  `armv8.6-a+dotprod+i8mm` for 2022+ flagships) to the CMake arguments in `bindings/kotlin/build.gradle.kts`.
  Phones without those CPU features will crash with that build, so ship it only if you gate by device.
- **Threads:** the default uses half the cores (4–8), which suits big.LITTLE phones. Override with `n_threads`.
- **Keep one `brw_model` per app.** Load it once, then reuse it across tasks and sessions.

## Roadmap
- Fully in-memory encrypted loading on Windows
- Jinja chat templates for models the built-in template matcher does not know (falls back to ChatML today)
- Vision models (llama.cpp `mtmd`)
- Prebuilt AAR / XCFramework / NuGet releases
- Optional Flutter and React Native bindings over the same C API

## Continuous integration (GitHub Actions)

| Workflow | When | What | Cost |
|---|---|---|---|
| `ci.yml` | every push and pull request | Linux build + all tests with real models, C# end-to-end check, Android AAR (downloadable from the run page) | free (public repo) |
| `platforms.yml` | manual only: Actions tab → **Platforms** → **Run workflow** | Windows `burrowlm.dll` and/or iOS + macOS XCFramework and Swift package, optional model tests | free (public repo) |

Standard GitHub-hosted runners are free for public repositories. (A private repo would use the monthly
allowance of free minutes, with Windows counted 2× and macOS 10×.)

## License

BurrowLM is released under the [MIT License](LICENSE).

It builds on llama.cpp / ggml (MIT) and Monocypher (BSD-2-Clause / CC0). See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for their notices, which must accompany redistributed
binaries. Model weights are not part of this project and have their own licences: check each model you use.
