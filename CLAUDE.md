# Working rules for BurrowLM

## Changes go through pull requests
- Never commit or push straight to `main`, even though the admin bypass would allow it.
- For every change: create a working branch (`claude/<topic>`), make the change, verify it
  (build + tests below), push the branch, open a pull request, review the diff properly,
  and merge only after the required checks (`Linux (core, CLI, tests, C#)`, `Android AAR`) pass.
- Delete the branch after merging.

## Verifying a change
- Core: `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBRW_BUILD_SHARED=ON && cmake --build build`
  then `./build/burrowlm-tests`; with a model: `BRW_TEST_MODEL=... BRW_TEST_EMBED_MODEL=... ./build/burrowlm-tests`.
- C#: build and run `bindings/csharp/BurrowLM.Smoke` against `libburrowlm.so`.
- Android: `./scripts/build-android.sh`.
- Windows / iOS + macOS: the manual `platforms.yml` workflow (free: the repo is public).

## Conventions
- C API prefix `brw_` / `BRW_`; header `include/burrowlm/burrowlm.h`.
- Kotlin package `io.github.anjananoup.burrowlm`; Swift module `BurrowLM`; C# namespace `BurrowLM`,
  assembly `BurrowLM.Net` (must not be `BurrowLM`: it would clash with `burrowlm.dll` on Windows).
- Only `brw_*` symbols may be exported from the shared library (`cmake/burrowlm.map`, `cmake/burrowlm.exported`).
