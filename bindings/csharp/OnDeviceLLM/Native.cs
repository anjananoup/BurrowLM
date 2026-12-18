using System;
using System.Runtime.InteropServices;

namespace OnDeviceLLM;

/// <summary>Raw P/Invoke declarations for odl.dll / libodl.so / libodl.dylib.</summary>
internal static unsafe class Native
{
    private const string Lib = "odl";

    [StructLayout(LayoutKind.Sequential)]
    internal struct ModelParams
    {
        public int Device;
        public int NGpuLayers;
        public int NCtx;
        public int NThreads;
        public long MemoryBudgetBytes;
        public byte UseMmap;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GenParams
    {
        public int MaxTokens;
        public float Temperature;
        public float TopP;
        public int TopK;
        public float MinP;
        public float RepeatPenalty;
        public uint Seed;
        public IntPtr Grammar; // UTF-8, may be null
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct ModelInfo
    {
        public fixed byte Architecture[64];
        public fixed byte Name[128];
        public long NParams;
        public long SizeBytes;
        public int NLayers;
        public int NGpuLayers;
        public int NCtx;
        public int NCtxTrain;
        public int NEmbd;
        public byte HasChatTemplate;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct DeviceInfo
    {
        public long RamTotalBytes;
        public long RamAvailableBytes;
        public int GpuCount;
        public long VramTotalBytes;
        public long VramFreeBytes;
        public byte GpuUnifiedMemory;
        public fixed byte GpuName[128];
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct SearchHit
    {
        public IntPtr DocId;
        public IntPtr Text;
        public int ChunkIndex;
        public float Score;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct IndexParams
    {
        public int ChunkChars;
        public int OverlapChars;
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate byte TokenCallback(IntPtr piece, IntPtr userData);

    [DllImport(Lib)] internal static extern IntPtr odl_version();
    [DllImport(Lib)] internal static extern IntPtr odl_last_error();
    [DllImport(Lib)] internal static extern void odl_string_free(IntPtr s);
    [DllImport(Lib)] internal static extern void odl_set_log_level(int level);
    [DllImport(Lib)] internal static extern int odl_get_device_info(out DeviceInfo info);

    [DllImport(Lib)] internal static extern ModelParams odl_model_default_params();
    [DllImport(Lib)] internal static extern GenParams odl_gen_default_params();

    [DllImport(Lib)]
    internal static extern int odl_model_load([MarshalAs(UnmanagedType.LPUTF8Str)] string path, in ModelParams p, out IntPtr model);
    [DllImport(Lib)]
    internal static extern int odl_model_load_encrypted([MarshalAs(UnmanagedType.LPUTF8Str)] string path, byte[] key, in ModelParams p, out IntPtr model);
    [DllImport(Lib)] internal static extern void odl_model_free(IntPtr model);
    [DllImport(Lib)] internal static extern void odl_model_cancel(IntPtr model);
    [DllImport(Lib)] internal static extern int odl_model_get_info(IntPtr model, out ModelInfo info);

    [DllImport(Lib)]
    internal static extern int odl_complete(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string prompt, in GenParams p,
                                            TokenCallback? cb, IntPtr user, out IntPtr text);

    [DllImport(Lib)]
    internal static extern int odl_session_create(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string? system, out IntPtr session);
    [DllImport(Lib)] internal static extern void odl_session_free(IntPtr session);
    [DllImport(Lib)] internal static extern void odl_session_reset(IntPtr session);
    [DllImport(Lib)] internal static extern void odl_session_cancel(IntPtr session);
    [DllImport(Lib)]
    internal static extern int odl_session_chat(IntPtr session, [MarshalAs(UnmanagedType.LPUTF8Str)] string message, in GenParams p,
                                                TokenCallback? cb, IntPtr user, out IntPtr text);

    [DllImport(Lib)]
    internal static extern int odl_summarize(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string text, int maxWords, out IntPtr result);
    [DllImport(Lib)]
    internal static extern int odl_classify(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string text, IntPtr[] labels, nuint nLabels, out int index);
    [DllImport(Lib)]
    internal static extern int odl_extract_json(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string text, IntPtr[]? fields, nuint nFields,
                                                [MarshalAs(UnmanagedType.LPUTF8Str)] string? instruction, out IntPtr json);
    [DllImport(Lib)]
    internal static extern int odl_translate(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string text,
                                             [MarshalAs(UnmanagedType.LPUTF8Str)] string language, out IntPtr result);
    [DllImport(Lib)]
    internal static extern int odl_answer(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string question,
                                          [MarshalAs(UnmanagedType.LPUTF8Str)] string context, out IntPtr result);
    [DllImport(Lib)]
    internal static extern int odl_embed(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string text, float[]? vec, int capacity, out int dim);

    [DllImport(Lib)] internal static extern IndexParams odl_index_default_params();
    [DllImport(Lib)] internal static extern int odl_index_create(IntPtr embedder, in IndexParams p, out IntPtr index);
    [DllImport(Lib)] internal static extern void odl_index_free(IntPtr index);
    [DllImport(Lib)]
    internal static extern int odl_index_add(IntPtr index, [MarshalAs(UnmanagedType.LPUTF8Str)] string docId,
                                             [MarshalAs(UnmanagedType.LPUTF8Str)] string text, out int chunks);
    [DllImport(Lib)]
    internal static extern int odl_index_remove(IntPtr index, [MarshalAs(UnmanagedType.LPUTF8Str)] string docId, out int removed);
    [DllImport(Lib)] internal static extern int odl_index_count(IntPtr index);
    [DllImport(Lib)]
    internal static extern int odl_index_search(IntPtr index, [MarshalAs(UnmanagedType.LPUTF8Str)] string query, int topK,
                                                out IntPtr hits, out int count);
    [DllImport(Lib)] internal static extern void odl_search_hits_free(IntPtr hits, int count);
    [DllImport(Lib)]
    internal static extern int odl_index_save(IntPtr index, [MarshalAs(UnmanagedType.LPUTF8Str)] string path, byte[]? key);
    [DllImport(Lib)]
    internal static extern int odl_index_load(IntPtr embedder, [MarshalAs(UnmanagedType.LPUTF8Str)] string path, byte[]? key, out IntPtr index);
    [DllImport(Lib)]
    internal static extern int odl_ask(IntPtr llm, IntPtr index, [MarshalAs(UnmanagedType.LPUTF8Str)] string question, int topK,
                                       out IntPtr answer, out IntPtr sources, out int nSources);

    [DllImport(Lib)] internal static extern int odl_generate_key(byte[] key);
    [DllImport(Lib)]
    internal static extern int odl_encrypt_model_file([MarshalAs(UnmanagedType.LPUTF8Str)] string input,
                                                      [MarshalAs(UnmanagedType.LPUTF8Str)] string output, byte[] key);
    [DllImport(Lib)] internal static extern void odl_secure_zero(byte[] buf, nuint size);
}
