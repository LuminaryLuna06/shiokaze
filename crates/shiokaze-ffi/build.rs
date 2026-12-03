use std::path::PathBuf;

fn resolve_mlx_lib(workspace_root: &std::path::Path) -> PathBuf {
    println!("cargo:rerun-if-env-changed=MLX_PREFIX");

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_prefix) = std::env::var("MLX_PREFIX") {
        candidates.push(PathBuf::from(env_prefix));
    }
    candidates.push(PathBuf::from("/opt/homebrew/opt/mlx"));
    candidates.push(PathBuf::from("/usr/local/opt/mlx"));
    candidates.push(workspace_root.join(".venv/lib/python3.12/site-packages/mlx"));

    for prefix in &candidates {
        let lib_dir = prefix.join("lib");
        if lib_dir.join("libmlx.dylib").is_file() {
            return lib_dir;
        }
    }

    panic!(
        "Could not locate libmlx.dylib. Install Homebrew MLX with `brew install mlx` or set MLX_PREFIX. Checked: {:?}",
        candidates
    );
}

fn main() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let mlx_lib = resolve_mlx_lib(workspace_root);

    println!("cargo:rustc-link-arg=-Wl,-install_name,@rpath/libshiokaze_ffi.dylib");
    println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", mlx_lib.display());
}
