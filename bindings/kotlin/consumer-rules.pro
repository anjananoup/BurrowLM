# JNI looks these up by name.
-keep class com.ondevice.llm.Native { *; }
-keep class com.ondevice.llm.LLMException { <init>(int, java.lang.String); }
-keep interface com.ondevice.llm.TokenCallback { *; }
-keep class com.ondevice.llm.SearchHit { <init>(java.lang.String, java.lang.String, int, float); }
-keep class com.ondevice.llm.Answer { <init>(java.lang.String, com.ondevice.llm.SearchHit[]); }
