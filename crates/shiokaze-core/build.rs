use std::path::PathBuf;
use std::process::Command;

fn main() {
    if cfg!(target_os = "macos") {
        // Link clang_rt.osx for ort CoreML Objective-C @available symbols.
        let rt_out = Command::new("clang")
            .arg("--print-file-name=libclang_rt.osx.a")
            .output()
            .expect("invoke clang --print-file-name=libclang_rt.osx.a");
        let rt_path = PathBuf::from(String::from_utf8_lossy(&rt_out.stdout).trim().to_string());
        if let Some(dir) = rt_path.parent() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-lib=static=clang_rt.osx");
        }
    }
}
