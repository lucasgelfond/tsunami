use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(has_apple_coreml)");
    println!("cargo::rustc-check-cfg=cfg(has_ane_native)");
    println!("cargo:rerun-if-changed=csrc");
    println!("cargo:rerun-if-env-changed=ANE_NATIVE_DIR");

    let target_vendor = env::var("CARGO_CFG_TARGET_VENDOR").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let has_coreml_feature = env::var("CARGO_FEATURE_COREML").is_ok();
    let has_ane_native_feature = env::var("CARGO_FEATURE_ANE_NATIVE").is_ok();

    if target_vendor == "apple" && has_coreml_feature {
        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
        let lib = out_dir.join("libtsunami_coreml_drafter.a");

        let mut cmd = Command::new("clang");
        cmd.args([
            "-fobjc-arc",
            "-O2",
            "-c",
        ]);
        let sources = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("csrc");
        // One object a source, beside each other in the output folder.
        cmd.args(["coreml_drafter.m", "coreml_run.m"].map(|name| sources.join(name)))
            .current_dir(&out_dir);

        let rust_target = env::var("TARGET").unwrap_or_default();
        let sdk_name = match target_os.as_str() {
            "ios" => {
                if rust_target.contains("sim") {
                    cmd.args(["-target", "arm64-apple-ios18.0-simulator"]);
                    "iphonesimulator"
                } else {
                    let min_ios = env::var("IPHONEOS_DEPLOYMENT_TARGET")
                        .unwrap_or_else(|_| "18.0".to_string());
                    cmd.args(["-target", &format!("arm64-apple-ios{min_ios}")]);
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

        let status = cmd
            .status()
            .expect("failed to invoke clang for coreml_drafter.m");
        assert!(status.success(), "clang failed compiling csrc/coreml_drafter.m");

        let ar_status = Command::new("ar")
            .args(["rcs", lib.to_str().unwrap(), "coreml_drafter.o", "coreml_run.o"])
            .current_dir(&out_dir)
            .status()
            .expect("failed to invoke ar");
        assert!(
            ar_status.success(),
            "ar failed archiving libtsunami_coreml_drafter.a"
        );

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=tsunami_coreml_drafter");
        println!("cargo:rustc-link-lib=framework=CoreML");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-cfg=has_apple_coreml");
    }

    // Optional macOS-only `paoloanzn/ane-native` static link (never linked on iOS).
    if target_os == "macos" && has_ane_native_feature {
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
}
