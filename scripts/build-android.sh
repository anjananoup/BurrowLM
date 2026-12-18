#!/usr/bin/env bash
# Build the Android AAR (arm64-v8a + x86_64) from bindings/kotlin.
# Needs ANDROID_HOME (or ANDROID_SDK_ROOT) with platform 35, NDK 27.2 and CMake 3.22.1:
#   sdkmanager "platforms;android-35" "ndk;27.2.12479018" "cmake;3.22.1"
#
#   ./scripts/build-android.sh           # CPU
#   ./scripts/build-android.sh vulkan    # + Vulkan GPU offload (experimental on many phones)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [[ -z "$SDK" && -d /opt/android-sdk ]]; then SDK=/opt/android-sdk; fi
if [[ -z "$SDK" ]]; then
  echo "Set ANDROID_HOME to your Android SDK" >&2
  exit 1
fi

cd "$ROOT/bindings/kotlin"
echo "sdk.dir=$SDK" > local.properties

extra=()
if [[ "${1:-}" == "vulkan" ]]; then
  extra+=("-Pburrowlm.vulkan=true")
fi

if [[ -x ./gradlew ]]; then G=./gradlew; else G=gradle; fi
"$G" assembleRelease "${extra[@]}"
echo "==> $(pwd)/build/outputs/aar/"
ls build/outputs/aar/
