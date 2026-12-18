using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace OnDeviceLLM;

public sealed class LLMException : Exception
{
    public int Code { get; }
    public LLMException(int code, string message) : base(message) => Code = code;

    public const int Cancelled = 11;
    public const int OutOfMemory = 5;
    public const int Decrypt = 3;
    public const int ContextFull = 7;
}

public enum ComputeDevice { Auto = 0, Cpu = 1, Gpu = 2 }

public sealed record ModelOptions
{
    public ComputeDevice Device { get; init; } = ComputeDevice.Auto;
    /// <summary>null = automatic, -1 = all layers on GPU.</summary>
    public int? GpuLayers { get; init; }
    /// <summary>0 = automatic.</summary>
    public int ContextLength { get; init; }
    /// <summary>0 = automatic.</summary>
    public int Threads { get; init; }
    /// <summary>0 = automatic (80% of available RAM), -1 = do not check.</summary>
    public long MemoryBudgetBytes { get; init; }
}

public sealed record GenerationOptions
{
    public int MaxTokens { get; init; } = 512;
    public float Temperature { get; init; } = 0.7f;
    public float TopP { get; init; } = 0.95f;
    public int TopK { get; init; } = 40;
    public float MinP { get; init; } = 0.05f;
    public float RepeatPenalty { get; init; } = 1.1f;
    public uint Seed { get; init; }
    /// <summary>Optional GBNF grammar constraining the output.</summary>
    public string? Grammar { get; init; }
}

public sealed record ModelInfo(string Name, string Architecture, long ParameterCount, long SizeBytes,
                               int Layers, int GpuLayers, int ContextLength, int ContextLengthTrained, int EmbeddingDimension);

public sealed record SearchHit(string DocId, string Text, int ChunkIndex, float Score);

public sealed record Answer(string Text, IReadOnlyList<SearchHit> Sources);

public sealed record DeviceInfo(long RamTotalBytes, long RamAvailableBytes, int GpuCount, string GpuName,
                                long VramTotalBytes, long VramFreeBytes, bool UnifiedMemory);

internal static class Interop
{
    internal static void Check(int status)
    {
        if (status != 0)
            throw new LLMException(status, Marshal.PtrToStringUTF8(Native.odl_last_error()) ?? "unknown error");
    }

    internal static string Take(IntPtr p)
    {
        try { return Marshal.PtrToStringUTF8(p) ?? ""; }
        finally { Native.odl_string_free(p); }
    }

    internal static unsafe string FixedString(byte* p, int max)
    {
        int n = 0;
        while (n < max && p[n] != 0) n++;
        return Encoding.UTF8.GetString(p, n);
    }

    /// <summary>Marshals a string array to native UTF-8 pointers; free with FreeUtf8Array.</summary>
    internal static IntPtr[] Utf8Array(IReadOnlyList<string> items)
    {
        var arr = new IntPtr[Math.Max(1, items.Count)];
        for (int i = 0; i < items.Count; i++) arr[i] = Marshal.StringToCoTaskMemUTF8(items[i]);
        return arr;
    }

    internal static void FreeUtf8Array(IntPtr[] arr)
    {
        foreach (var p in arr) if (p != IntPtr.Zero) Marshal.FreeCoTaskMem(p);
    }

    /// <summary>Runs a native generation call with params, grammar and an optional streaming callback.</summary>
    internal delegate int GenCall(in Native.GenParams p, Native.TokenCallback? cb, out IntPtr text);

    internal static string Generate(GenerationOptions? o, Func<string, bool>? onToken, GenCall call)
    {
        o ??= new GenerationOptions();
        var p = new Native.GenParams
        {
            MaxTokens = o.MaxTokens, Temperature = o.Temperature, TopP = o.TopP, TopK = o.TopK,
            MinP = o.MinP, RepeatPenalty = o.RepeatPenalty, Seed = o.Seed,
            Grammar = o.Grammar is null ? IntPtr.Zero : Marshal.StringToCoTaskMemUTF8(o.Grammar),
        };
        Exception? callbackError = null;
        Native.TokenCallback? cb = null;
        if (onToken is not null)
        {
            cb = (piece, _) =>
            {
                try { return onToken(Marshal.PtrToStringUTF8(piece) ?? "") ? (byte)1 : (byte)0; }
                catch (Exception e) { callbackError = e; return 0; }
            };
        }
        try
        {
            int st = call(in p, cb, out var text);
            GC.KeepAlive(cb);
            if (callbackError is not null) { Native.odl_string_free(text); throw callbackError; }
            Check(st);
            return Take(text);
        }
        finally
        {
            if (p.Grammar != IntPtr.Zero) Marshal.FreeCoTaskMem(p.Grammar);
        }
    }
}

/// <summary>
/// A model loaded on-device. Methods block; use the *Async variants from UI threads.
/// Thread-safe: task calls on one model are serialized internally.
/// </summary>
public sealed class LLM : IDisposable
{
    private IntPtr _handle;

    private LLM(IntPtr handle) => _handle = handle;

    internal IntPtr Handle => _handle != IntPtr.Zero ? _handle : throw new ObjectDisposedException(nameof(LLM));

    private static Native.ModelParams ToNative(ModelOptions? o)
    {
        o ??= new ModelOptions();
        var p = Native.odl_model_default_params();
        p.Device = (int)o.Device;
        p.NGpuLayers = o.GpuLayers ?? -2;
        p.NCtx = o.ContextLength;
        p.NThreads = o.Threads;
        p.MemoryBudgetBytes = o.MemoryBudgetBytes;
        return p;
    }

    public static string Version => Marshal.PtrToStringUTF8(Native.odl_version()) ?? "";

    /// <summary>0 = silent, 1 = errors, 2 = warnings, 3 = info (stderr).</summary>
    public static void SetLogLevel(int level) => Native.odl_set_log_level(level);

    public static unsafe DeviceInfo GetDeviceInfo()
    {
        Interop.Check(Native.odl_get_device_info(out var d));
        return new DeviceInfo(d.RamTotalBytes, d.RamAvailableBytes, d.GpuCount, Interop.FixedString(d.GpuName, 128),
                              d.VramTotalBytes, d.VramFreeBytes, d.GpuUnifiedMemory != 0);
    }

    /// <summary>Load a plain GGUF model.</summary>
    public static LLM Load(string path, ModelOptions? options = null)
    {
        var p = ToNative(options);
        Interop.Check(Native.odl_model_load(path, in p, out var h));
        return new LLM(h);
    }

    /// <summary>Load a model encrypted with <see cref="Encrypt"/>. Protect the key with DPAPI / Windows Hello.</summary>
    public static LLM LoadEncrypted(string path, byte[] key, ModelOptions? options = null)
    {
        if (key is null || key.Length != 32) throw new ArgumentException("key must be 32 bytes", nameof(key));
        var p = ToNative(options);
        Interop.Check(Native.odl_model_load_encrypted(path, key, in p, out var h));
        return new LLM(h);
    }

    public static Task<LLM> LoadAsync(string path, ModelOptions? options = null) => Task.Run(() => Load(path, options));

    public static byte[] GenerateKey()
    {
        var k = new byte[32];
        Interop.Check(Native.odl_generate_key(k));
        return k;
    }

    public static void Encrypt(string inputPath, string outputPath, byte[] key)
    {
        if (key is null || key.Length != 32) throw new ArgumentException("key must be 32 bytes", nameof(key));
        Interop.Check(Native.odl_encrypt_model_file(inputPath, outputPath, key));
    }

    public unsafe ModelInfo Info
    {
        get
        {
            Interop.Check(Native.odl_model_get_info(Handle, out var i));
            return new ModelInfo(Interop.FixedString(i.Name, 128), Interop.FixedString(i.Architecture, 64), i.NParams,
                                 i.SizeBytes, i.NLayers, i.NGpuLayers, i.NCtx, i.NCtxTrain, i.NEmbd);
        }
    }

    /// <summary>Stop the running task (safe from any thread).</summary>
    public void Cancel() => Native.odl_model_cancel(Handle);

    public string Complete(string prompt, GenerationOptions? options = null, Func<string, bool>? onToken = null)
    {
        var h = Handle;
        return Interop.Generate(options, onToken, (in Native.GenParams p, Native.TokenCallback? cb, out IntPtr t) =>
            Native.odl_complete(h, prompt, in p, cb, IntPtr.Zero, out t));
    }

    public ChatSession NewChat(string? systemPrompt = null)
    {
        Interop.Check(Native.odl_session_create(Handle, systemPrompt, out var s));
        return new ChatSession(this, s);
    }

    public string Summarize(string text, int maxWords = 0)
    {
        Interop.Check(Native.odl_summarize(Handle, text, maxWords, out var r));
        return Interop.Take(r);
    }

    /// <summary>Returns one of <paramref name="labels"/> (grammar-constrained).</summary>
    public string Classify(string text, IReadOnlyList<string> labels)
    {
        var arr = Interop.Utf8Array(labels);
        try
        {
            Interop.Check(Native.odl_classify(Handle, text, arr, (nuint)labels.Count, out int idx));
            return labels[idx];
        }
        finally { Interop.FreeUtf8Array(arr); }
    }

    /// <summary>Returns a JSON object string with exactly <paramref name="fields"/> as keys.</summary>
    public string ExtractJson(string text, IReadOnlyList<string>? fields = null, string? instruction = null)
    {
        fields ??= Array.Empty<string>();
        var arr = Interop.Utf8Array(fields);
        try
        {
            Interop.Check(Native.odl_extract_json(Handle, text, fields.Count > 0 ? arr : null, (nuint)fields.Count, instruction, out var r));
            return Interop.Take(r);
        }
        finally { Interop.FreeUtf8Array(arr); }
    }

    public string Translate(string text, string targetLanguage)
    {
        Interop.Check(Native.odl_translate(Handle, text, targetLanguage, out var r));
        return Interop.Take(r);
    }

    public string Answer(string question, string context)
    {
        Interop.Check(Native.odl_answer(Handle, question, context, out var r));
        return Interop.Take(r);
    }

    public float[] Embed(string text)
    {
        Interop.Check(Native.odl_embed(Handle, text, null, 0, out int dim));
        var v = new float[dim];
        Interop.Check(Native.odl_embed(Handle, text, v, dim, out dim));
        return v;
    }

    public Task<string> CompleteAsync(string prompt, GenerationOptions? options = null, Func<string, bool>? onToken = null,
                                      CancellationToken ct = default)
    {
        var reg = ct.Register(Cancel);
        return Task.Run(() => { using (reg) return Complete(prompt, options, onToken); }, ct);
    }
    public Task<string> SummarizeAsync(string text, int maxWords = 0) => Task.Run(() => Summarize(text, maxWords));
    public Task<string> ClassifyAsync(string text, IReadOnlyList<string> labels) => Task.Run(() => Classify(text, labels));
    public Task<string> ExtractJsonAsync(string text, IReadOnlyList<string>? fields = null, string? instruction = null) =>
        Task.Run(() => ExtractJson(text, fields, instruction));
    public Task<string> TranslateAsync(string text, string targetLanguage) => Task.Run(() => Translate(text, targetLanguage));
    public Task<string> AnswerAsync(string question, string context) => Task.Run(() => Answer(question, context));
    public Task<float[]> EmbedAsync(string text) => Task.Run(() => Embed(text));

    public void Dispose()
    {
        var h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
        if (h != IntPtr.Zero) Native.odl_model_free(h);
        GC.SuppressFinalize(this);
    }

    ~LLM() => Dispose();
}

/// <summary>Multi-turn conversation with its own context. Not thread-safe.</summary>
public sealed class ChatSession : IDisposable
{
    private readonly LLM _model; // keeps the model alive
    private IntPtr _handle;

    internal ChatSession(LLM model, IntPtr handle) { _model = model; _handle = handle; }

    private IntPtr Handle => _handle != IntPtr.Zero ? _handle : throw new ObjectDisposedException(nameof(ChatSession));

    public string Send(string message, GenerationOptions? options = null, Func<string, bool>? onToken = null)
    {
        var h = Handle;
        return Interop.Generate(options, onToken, (in Native.GenParams p, Native.TokenCallback? cb, out IntPtr t) =>
            Native.odl_session_chat(h, message, in p, cb, IntPtr.Zero, out t));
    }

    public Task<string> SendAsync(string message, GenerationOptions? options = null, Func<string, bool>? onToken = null) =>
        Task.Run(() => Send(message, options, onToken));

    public void Reset() => Native.odl_session_reset(Handle);
    public void Cancel() => Native.odl_session_cancel(Handle);

    public void Dispose()
    {
        var h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
        if (h != IntPtr.Zero) Native.odl_session_free(h);
        GC.KeepAlive(_model);
        GC.SuppressFinalize(this);
    }

    ~ChatSession() => Dispose();
}

/// <summary>
/// Local document index for semantic search and question answering over your own files.
/// The embedder model must outlive the index. Thread-safe.
/// </summary>
public sealed class DocumentIndex : IDisposable
{
    private readonly LLM _embedder;
    private IntPtr _handle;

    private DocumentIndex(LLM embedder, IntPtr handle) { _embedder = embedder; _handle = handle; }

    private IntPtr Handle => _handle != IntPtr.Zero ? _handle : throw new ObjectDisposedException(nameof(DocumentIndex));

    /// <param name="embedder">An embedding model (e.g. bge-small) or the chat model itself.</param>
    public static DocumentIndex Create(LLM embedder, int chunkChars = 800, int overlapChars = 120)
    {
        var p = new Native.IndexParams { ChunkChars = chunkChars, OverlapChars = overlapChars };
        Interop.Check(Native.odl_index_create(embedder.Handle, in p, out var h));
        return new DocumentIndex(embedder, h);
    }

    /// <summary>Load an index saved with <see cref="Save"/>. Pass the key if it was saved encrypted.</summary>
    public static DocumentIndex Load(LLM embedder, string path, byte[]? key = null)
    {
        Interop.Check(Native.odl_index_load(embedder.Handle, path, key, out var h));
        return new DocumentIndex(embedder, h);
    }

    public int Count => Native.odl_index_count(Handle);

    /// <summary>Adds or replaces a document. Returns the number of chunks.</summary>
    public int Add(string docId, string text)
    {
        Interop.Check(Native.odl_index_add(Handle, docId, text, out int n));
        return n;
    }

    public int Remove(string docId)
    {
        Interop.Check(Native.odl_index_remove(Handle, docId, out int n));
        return n;
    }

    public IReadOnlyList<SearchHit> Search(string query, int topK = 4)
    {
        Interop.Check(Native.odl_index_search(Handle, query, topK, out var hits, out int count));
        return ReadHits(hits, count);
    }

    /// <summary>Retrieve the best chunks and answer from them with <paramref name="llm"/>.</summary>
    public Answer Ask(LLM llm, string question, int topK = 4)
    {
        Interop.Check(Native.odl_ask(llm.Handle, Handle, question, topK, out var ans, out var src, out int n));
        return new Answer(Interop.Take(ans), ReadHits(src, n));
    }

    public Task<int> AddAsync(string docId, string text) => Task.Run(() => Add(docId, text));
    public Task<IReadOnlyList<SearchHit>> SearchAsync(string query, int topK = 4) => Task.Run(() => Search(query, topK));
    public Task<Answer> AskAsync(LLM llm, string question, int topK = 4) => Task.Run(() => Ask(llm, question, topK));

    /// <summary>Save to disk; with a key the file is encrypted.</summary>
    public void Save(string path, byte[]? key = null) => Interop.Check(Native.odl_index_save(Handle, path, key));

    private static unsafe IReadOnlyList<SearchHit> ReadHits(IntPtr hits, int count)
    {
        var list = new List<SearchHit>(count);
        try
        {
            var p = (Native.SearchHit*)hits;
            for (int i = 0; i < count; i++)
            {
                list.Add(new SearchHit(Marshal.PtrToStringUTF8(p[i].DocId) ?? "", Marshal.PtrToStringUTF8(p[i].Text) ?? "",
                                       p[i].ChunkIndex, p[i].Score));
            }
        }
        finally { Native.odl_search_hits_free(hits, count); }
        return list;
    }

    public void Dispose()
    {
        var h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
        if (h != IntPtr.Zero) Native.odl_index_free(h);
        GC.KeepAlive(_embedder);
        GC.SuppressFinalize(this);
    }

    ~DocumentIndex() => Dispose();
}
