# JNI looks these up by name.
-keep class io.github.anjananoup.burrowlm.Native { *; }
-keep class io.github.anjananoup.burrowlm.LLMException { <init>(int, java.lang.String); }
-keep interface io.github.anjananoup.burrowlm.TokenCallback { *; }
-keep class io.github.anjananoup.burrowlm.SearchHit { <init>(java.lang.String, java.lang.String, int, float); }
-keep class io.github.anjananoup.burrowlm.Answer { <init>(java.lang.String, io.github.anjananoup.burrowlm.SearchHit[]); }
