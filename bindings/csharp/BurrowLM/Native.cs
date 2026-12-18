using System;
using System.Runtime.InteropServices;

namespace BurrowLM;

/// <summary>Raw P/Invoke declarations for burrowlm.dll / libburrowlm.so / libburrowlm.dylib.</summary>
internal static unsafe class Native
{
    private const string Lib = "burrowlm";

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

    [DllImport(Lib)] internal static extern IntPtr brw_version();
    [DllImport(Lib)] internal static extern IntPtr brw_last_error();
    [DllImport(Lib)] internal static extern void brw_string_free(IntPtr s);
    [DllImport(Lib)] internal static extern void brw_set_log_level(int level);
    [DllImport(Lib)] internal static extern int brw_get_device_info(out DeviceInfo info);

    [DllImport(Lib)] internal static extern ModelParams brw_model_default_params();
    [DllImport(Lib)] internal static extern GenParams brw_gen_default_params();

    [DllImport(Lib)]
    internal static extern int brw_model_load([MarshalAs(UnmanagedType.LPUTF8Str)] string path, in ModelParams p, out IntPtr model);
    [DllImport(Lib)]
    internal static extern int brw_model_load_encrypted([MarshalAs(UnmanagedType.LPUTF8Str)] string path, byte[] key, in ModelParams p, out IntPtr model);
    [DllImport(Lib)] internal static extern void brw_model_free(IntPtr model);
    [DllImport(Lib)] internal static extern void brw_model_cancel(IntPtr model);
    [DllImport(Lib)] internal static extern int brw_model_get_info(IntPtr model, out ModelInfo info);

    [DllImport(Lib)]
    internal static extern int brw_complete(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string prompt, in GenParams p,
                                            TokenCallback? cb, IntPtr user, out IntPtr text);

    [DllImport(Lib)]
    internal static extern int brw_session_create(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string? system, out IntPtr session);
    [DllImport(Lib)] internal static extern void brw_session_free(IntPtr session);
    [DllImport(Lib)] internal static extern void brw_session_reset(IntPtr session);
    [DllImport(Lib)] internal static extern void brw_session_cancel(IntPtr session);
    [DllImport(Lib)]
    internal static extern int brw_session_chat(IntPtr session, [MarshalAs(UnmanagedType.LPUTF8Str)] string message, in GenParams p,
                                                TokenCallback? cb, IntPtr user, out IntPtr text);

    [DllImport(Lib)]
    internal static extern int brw_summarize(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string text, int maxWords, out IntPtr result);
    [DllImport(Lib)]
    internal static extern int brw_classify(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string text, IntPtr[] labels, nuint nLabels, out int index);
    [DllImport(Lib)]
    internal static extern int brw_extract_json(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string text, IntPtr[]? fields, nuint nFields,
                                                [MarshalAs(UnmanagedType.LPUTF8Str)] string? instruction, out IntPtr json);
    [DllImport(Lib)]
    internal static extern int brw_translate(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string text,
                                             [MarshalAs(UnmanagedType.LPUTF8Str)] string language, out IntPtr result);
    [DllImport(Lib)]
    internal static extern int brw_answer(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string question,
                                          [MarshalAs(UnmanagedType.LPUTF8Str)] string context, out IntPtr result);
    [DllImport(Lib)]
    internal static extern int brw_embed(IntPtr model, [MarshalAs(UnmanagedType.LPUTF8Str)] string text, float[]? vec, int capacity, out int dim);

    [DllImport(Lib)] internal static extern IndexParams brw_index_default_params();
    [DllImport(Lib)] internal static extern int brw_index_create(IntPtr embedder, in IndexParams p, out IntPtr index);
    [DllImport(Lib)] internal static extern void brw_index_free(IntPtr index);
    [DllImport(Lib)]
    internal static extern int brw_index_add(IntPtr index, [MarshalAs(UnmanagedType.LPUTF8Str)] string docId,
                                             [MarshalAs(UnmanagedType.LPUTF8Str)] string text, out int chunks);
    [DllImport(Lib)]
    internal static extern int brw_index_remove(IntPtr index, [MarshalAs(UnmanagedType.LPUTF8Str)] string docId, out int removed);
    [DllImport(Lib)] internal static extern int brw_index_count(IntPtr index);
    [DllImport(Lib)]
    internal static extern int brw_index_search(IntPtr index, [MarshalAs(UnmanagedType.LPUTF8Str)] string query, int topK,
                                                out IntPtr hits, out int count);
    [DllImport(Lib)] internal static extern void brw_search_hits_free(IntPtr hits, int count);
    [DllImport(Lib)]
    internal static extern int brw_index_save(IntPtr index, [MarshalAs(UnmanagedType.LPUTF8Str)] string path, byte[]? key);
    [DllImport(Lib)]
    internal static extern int brw_index_load(IntPtr embedder, [MarshalAs(UnmanagedType.LPUTF8Str)] string path, byte[]? key, out IntPtr index);
    [DllImport(Lib)]
    internal static extern int brw_ask(IntPtr llm, IntPtr index, [MarshalAs(UnmanagedType.LPUTF8Str)] string question, int topK,
                                       out IntPtr answer, out IntPtr sources, out int nSources);

    [DllImport(Lib)] internal static extern int brw_generate_key(byte[] key);
    [DllImport(Lib)]
    internal static extern int brw_encrypt_model_file([MarshalAs(UnmanagedType.LPUTF8Str)] string input,
                                                      [MarshalAs(UnmanagedType.LPUTF8Str)] string output, byte[] key);
    [DllImport(Lib)] internal static extern void brw_secure_zero(byte[] buf, nuint size);
}
