use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(has_ane_native)");
    println!("cargo:rerun-if-env-changed=ANE_NATIVE_DIR");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        return;
    }

    // Optional macOS `paoloanzn/ane-native` static link (non-App-Store direct MIL -> ANE).
    let ane_dir = env::var("ANE_NATIVE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("vendor/ane-native"));
    if ane_dir.join("include").exists() && ane_dir.join("build").exists() {
        println!("cargo:rustc-cfg=has_ane_native");
        println!(
            "cargo:rustc-link-search=native={}",
            ane_dir.join("build").display()
        );
        println!("cargo:rustc-link-lib=static=ane_native");
        println!("cargo:rustc-link-lib=c++");
    }
}
