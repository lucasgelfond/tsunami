use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(has_apple_coreml)");
    println!("cargo::rustc-check-cfg=cfg(has_ane_native)");
    println!("cargo:rerun-if-changed=csrc/coreml_drafter.m");
    println!("cargo:rerun-if-env-changed=ANE_NATIVE_DIR");

    let target_vendor = env::var("CARGO_CFG_TARGET_VENDOR").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    if target_vendor == "apple" {
        let obj = out_dir.join("coreml_drafter.o");
        let lib = out_dir.join("libtsunami_coreml_drafter.a");

        let mut cmd = Command::new("clang");
        cmd.args([
            "-fobjc-arc",
            "-O2",
            "-c",
            "csrc/coreml_drafter.m",
            "-o",
            obj.to_str().unwrap(),
        ]);

        // Pick matching Apple SDK for macOS / iOS / iOS simulator
        let sdk_name = match target_os.as_str() {
            "ios" => {
                if env::var("TARGET").unwrap_or_default().contains("sim") {
                    "iphonesimulator"
                } else {
                    "iphoneos"
                }
            }
            _ => "macosx",
        };
        if let Ok(out) = Command::new("xcrun")
            .args(["--sdk", sdk_name, "--show-sdk-path"])
            .output()
        {
            if out.status.success() {
                let sdk = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !sdk.is_empty() {
                    cmd.args(["-isysroot", &sdk]);
                }
            }
        }

        let status = cmd.status().expect("failed to invoke clang for coreml_drafter.m");
        assert!(status.success(), "clang failed compiling csrc/coreml_drafter.m");

        let ar_status = Command::new("ar")
            .args(["rcs", lib.to_str().unwrap(), obj.to_str().unwrap()])
            .status()
            .expect("failed to invoke ar");
        assert!(ar_status.success(), "ar failed archiving libtsunami_coreml_drafter.a");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=tsunami_coreml_drafter");
        println!("cargo:rustc-link-lib=framework=CoreML");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-cfg=has_apple_coreml");
    }

    // Optional macOS `paoloanzn/ane-native` integration (non-App-Store macOS direct ANE C/C++17 API).
    if target_os == "macos" && env::var_os("CARGO_FEATURE_MACOS_ANE_NATIVE").is_some() {
        let ane_dir = env::var("ANE_NATIVE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("vendor/ane-native"));
        if ane_dir.join("include").exists() {
            println!("cargo:rustc-cfg=has_ane_native");
            println!("cargo:rustc-link-search=native={}", ane_dir.join("build").display());
            println!("cargo:rustc-link-lib=static=ane_native");
            println!("cargo:rustc-link-lib=c++");
        } else {
            println!(
                "cargo:warning=macos-ane-native enabled but {} not found; clone https://github.com/paoloanzn/ane-native.git and set ANE_NATIVE_DIR",
                ane_dir.display()
            );
        }
    }
}
