#!/usr/bin/env bash
# Build OdlCore.xcframework (iOS device, iOS simulator, macOS) with Metal GPU
# support, for the Swift package in bindings/swift. Run on a Mac with Xcode.
#
#   ./scripts/build-apple.sh
#
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/build-apple"
XCF="$ROOT/bindings/swift/OdlCore.xcframework"
IOS_MIN=15.0
MACOS_MIN=13.0

common_flags=(
  -DCMAKE_BUILD_TYPE=Release
  -DODL_BUILD_SHARED=OFF
  -DODL_BUILD_TOOLS=OFF
  -DODL_BUILD_TESTS=OFF
  -DGGML_METAL=ON
  -DGGML_METAL_EMBED_LIBRARY=ON
  -DGGML_NATIVE=OFF
  -DGGML_OPENMP=OFF
)

build_slice() { # name, extra cmake args...
  local name=$1; shift
  echo "==> building $name"
  cmake -S "$ROOT" -B "$OUT/$name" -G Ninja "${common_flags[@]}" "$@"
  cmake --build "$OUT/$name" --config Release -j
  # Merge libodl + llama + ggml + monocypher into one static library.
  local libs
  libs=$(find "$OUT/$name" -name '*.a' -not -path '*/CMakeFiles/*' -not -name libOdlCore.a)
  libtool -static -o "$OUT/$name/libOdlCore.a" $libs
}

build_slice ios-arm64 \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=$IOS_MIN

build_slice ios-sim \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphonesimulator \
  -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64" -DCMAKE_OSX_DEPLOYMENT_TARGET=$IOS_MIN

build_slice macos \
  -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64" -DCMAKE_OSX_DEPLOYMENT_TARGET=$MACOS_MIN

# Headers + module map so Swift can `import OdlCore`.
HDR="$OUT/headers"
rm -rf "$HDR" && mkdir -p "$HDR"
cp "$ROOT/include/odl/odl.h" "$HDR/"
cat > "$HDR/module.modulemap" <<'EOF'
module OdlCore {
    header "odl.h"
    export *
}
EOF

rm -rf "$XCF"
xcodebuild -create-xcframework \
  -library "$OUT/ios-arm64/libOdlCore.a" -headers "$HDR" \
  -library "$OUT/ios-sim/libOdlCore.a"   -headers "$HDR" \
  -library "$OUT/macos/libOdlCore.a"     -headers "$HDR" \
  -output "$XCF"

echo "==> $XCF"
