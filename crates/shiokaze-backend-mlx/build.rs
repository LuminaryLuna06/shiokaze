use std::path::PathBuf;
use std::process::Command;

fn resolve_mlx_prefix(workspace_root: &std::path::Path) -> PathBuf {
    println!("cargo:rerun-if-env-changed=MLX_PREFIX");

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_prefix) = std::env::var("MLX_PREFIX") {
        candidates.push(PathBuf::from(env_prefix));
    }
    candidates.push(PathBuf::from("/opt/homebrew/opt/mlx"));
    candidates.push(PathBuf::from("/usr/local/opt/mlx"));
    candidates.push(workspace_root.join(".venv/lib/python3.12/site-packages/mlx"));

    for prefix in &candidates {
        let has_hdr = prefix.join("include/mlx/mlx.h").is_file();
        let has_lib = prefix.join("lib/libmlx.dylib").is_file();
        if has_hdr && has_lib {
            return prefix.clone();
        }
    }

    panic!(
        "Could not locate MLX C++ headers (include/mlx/mlx.h) and library (lib/libmlx.dylib). \
         Install Homebrew MLX with `brew install mlx` or set MLX_PREFIX. Checked: {:?}",
        candidates
    );
}

fn main() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let mlx_prefix = resolve_mlx_prefix(workspace_root);
    let mlx_include = mlx_prefix.join("include");
    let mlx_lib = mlx_prefix.join("lib");

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let cpp_src = manifest_dir.join("cpp/mlx_ocr_bridge.cpp");
    let obj_path = out_dir.join("mlx_ocr_bridge.o");
    let lib_path = out_dir.join("libmlx_ocr_bridge.a");

    println!("cargo:rerun-if-changed={}", cpp_src.display());

    let status = Command::new("clang++")
        .args([
            "-std=c++17",
            "-O3",
            "-arch",
            "arm64",
            "-mmacosx-version-min=14.0",
            "-I",
            mlx_include.to_str().unwrap(),
            "-c",
            cpp_src.to_str().unwrap(),
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("invoke clang++");
    assert!(status.success(), "clang++ failed compiling mlx_ocr_bridge.cpp");

    let ar_status = Command::new("ar")
        .args(["rcs", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
        .status()
        .expect("invoke ar");
    assert!(ar_status.success(), "ar failed archiving libmlx_ocr_bridge.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=mlx_ocr_bridge");
    println!("cargo:rustc-link-search=native={}", mlx_lib.display());
    println!("cargo:rustc-link-lib=dylib=mlx");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", mlx_lib.display());
    println!("cargo:rustc-link-lib=c++");
}
