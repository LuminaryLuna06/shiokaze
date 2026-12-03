#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

resolve_mlx_prefix() {
    if [[ -n "${MLX_PREFIX:-}" && -f "${MLX_PREFIX}/lib/libmlx.dylib" ]]; then
        echo "$MLX_PREFIX"
        return 0
    fi
    for cand in /opt/homebrew/opt/mlx /usr/local/opt/mlx; do
        if [[ -f "${cand}/lib/libmlx.dylib" ]]; then
            echo "$cand"
            return 0
        fi
    done
    echo "Error: Could not find Homebrew MLX. Run: brew install mlx" >&2
    exit 1
}

MLX_DIR="$(resolve_mlx_prefix)"
echo "Using MLX prefix: $MLX_DIR"

echo "--- Building Rust FFI (shiokaze-ffi) ---"
MACOSX_DEPLOYMENT_TARGET=14.0 MLX_PREFIX="$MLX_DIR" cargo build --release -p shiokaze-ffi

echo "--- Building SwiftPM macOS AppKit Shell ---"
swift build -c release --package-path apps/macos

APP_DIR="$ROOT/dist/Shiokaze.app"
CONTENTS="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS/MacOS"
FW_DIR="$CONTENTS/Frameworks"
RES_DIR="$CONTENTS/Resources"

rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$FW_DIR" "$RES_DIR/fonts"

cp apps/macos/.build/release/ShiokazeApp "$MACOS_DIR/Shiokaze"
cp target/release/libshiokaze_ffi.dylib "$FW_DIR/libshiokaze_ffi.dylib"
cp "$MLX_DIR/lib/libmlx.dylib" "$FW_DIR/libmlx.dylib"
if [[ -f "$MLX_DIR/lib/mlx.metallib" ]]; then
    cp "$MLX_DIR/lib/mlx.metallib" "$FW_DIR/mlx.metallib"
else
    METALLIB_FOUND="$(find "$MLX_DIR" -name 'mlx.metallib' -print -quit)"
    if [[ -z "$METALLIB_FOUND" ]]; then
        echo "Error: mlx.metallib not found under $MLX_DIR" >&2
        exit 1
    fi
    cp "$METALLIB_FOUND" "$FW_DIR/mlx.metallib"
fi
cp -R assets/fonts/Roboto "$RES_DIR/fonts/"

cat > "$CONTENTS/Info.plist" << 'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>Shiokaze</string>
    <key>CFBundleIdentifier</key>
    <string>com.shiokaze.app</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Shiokaze</string>
    <key>CFBundleDisplayName</key>
    <string>Shiokaze</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.6.0</string>
    <key>CFBundleVersion</key>
    <string>0.6.0</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSScreenCaptureUsageDescription</key>
    <string>Shiokaze captures the active manga reading region so Japanese speech bubbles can be detected, OCRed, and translated locally.</string>
</dict>
</plist>
PLIST

chmod -R u+w "$APP_DIR"

# Normalize install names and rpaths so zero Homebrew or .venv paths remain.
install_name_tool -id "@rpath/libmlx.dylib" "$FW_DIR/libmlx.dylib"
install_name_tool -id "@rpath/libshiokaze_ffi.dylib" "$FW_DIR/libshiokaze_ffi.dylib"

OLD_MLX_REF="$(otool -L "$FW_DIR/libshiokaze_ffi.dylib" | awk '/libmlx\.dylib/{print $1}' | head -n 1)"
if [[ -n "$OLD_MLX_REF" && "$OLD_MLX_REF" != "@rpath/libmlx.dylib" ]]; then
    install_name_tool -change "$OLD_MLX_REF" "@rpath/libmlx.dylib" "$FW_DIR/libshiokaze_ffi.dylib"
fi

# Strip dev build rpaths if present and ensure @loader_path / @executable_path/../Frameworks
for rp in "$MLX_DIR/lib" "$ROOT/.venv/lib/python3.12/site-packages/mlx/lib" "../../target/release"; do
    install_name_tool -delete_rpath "$rp" "$FW_DIR/libshiokaze_ffi.dylib" 2>/dev/null || true
    install_name_tool -delete_rpath "$rp" "$MACOS_DIR/Shiokaze" 2>/dev/null || true
done

echo "--- Ad-hoc Code Signing Bundle ---"
codesign --force --deep --sign - "$APP_DIR"

echo "--- Verification (otool -L) ---"
otool -L "$MACOS_DIR/Shiokaze"
otool -L "$FW_DIR/libshiokaze_ffi.dylib"
otool -L "$FW_DIR/libmlx.dylib"

echo "--- Bundle Ready ---"
du -sh "$APP_DIR"
ls -lh "$FW_DIR"
