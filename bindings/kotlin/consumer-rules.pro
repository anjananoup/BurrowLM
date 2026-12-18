# JNI looks these up by name.
-keep class com.ondevice.llm.Native { *; }
-keep class com.ondevice.llm.LLMException { <init>(int, java.lang.String); }
-keep interface com.ondevice.llm.TokenCallback { *; }
