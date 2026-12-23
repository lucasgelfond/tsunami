//! Public Apple Core ML (`MLComputeUnits.cpuAndNeuralEngine`) ANE backend.
//!
//! Links **only** public `CoreML.framework` and `Foundation.framework` so this crate is
//! 100% App Store and TestFlight safe on both macOS and iOS (unlike `tsunami-ane-native`,
//! which lives in a separate macOS-only crate).

pub use tsunami_ane::{
    AneDraftController, AneDraftEngine, CoreMlDrafterConfig, MagnitudeExternalDrafter,
    SharedAneEngine,
};

#[cfg(has_apple_coreml)]
mod coreml_ffi {
    use super::*;
    use std::ffi::{CStr, CString};
    use std::path::Path;

    #[repr(C)]
    pub struct TsunamiCoreMlHandle {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        pub fn tsunami_coreml_compile(
            mlmodel_path: *const std::ffi::c_char,
            out_mlmodelc_path: *const std::ffi::c_char,
            err_buf: *mut std::ffi::c_char,
            err_cap: usize,
        ) -> i32;

        pub fn tsunami_coreml_load(
            mlmodelc_path: *const std::ffi::c_char,
            input_tokens_name: *const std::ffi::c_char,
            input_features_name: *const std::ffi::c_char,
            output_tokens_name: *const std::ffi::c_char,
            err_buf: *mut std::ffi::c_char,
            err_cap: usize,
        ) -> *mut TsunamiCoreMlHandle;

        pub fn tsunami_coreml_free(handle: *mut TsunamiCoreMlHandle);

        pub fn tsunami_coreml_expects_features(handle: *mut TsunamiCoreMlHandle) -> i32;

        pub fn tsunami_coreml_draft(
            handle: *mut TsunamiCoreMlHandle,
            context_tokens: *const u32,
            num_tokens: usize,
            target_features: *const f32,
            feature_len: usize,
            out_draft_tokens: *mut u32,
            max_draft_k: usize,
            err_buf: *mut std::ffi::c_char,
            err_cap: usize,
        ) -> i32;
    }

    pub struct CoreMlAneDrafter {
        handle: *mut TsunamiCoreMlHandle,
    }

    // Core ML MLModel predictionFromFeatures is thread-safe on Apple platforms.
    unsafe impl Send for CoreMlAneDrafter {}
    unsafe impl Sync for CoreMlAneDrafter {}

    impl CoreMlAneDrafter {
        /// Compiles an uncompiled `.mlmodel` or `.mlpackage` into a `.mlmodelc` directory
        /// using Apple's public `+[MLModel compileModelAtURL:error:]`.
        pub fn compile_model(
            src_mlmodel: impl AsRef<Path>,
            dst_mlmodelc: impl AsRef<Path>,
        ) -> Result<(), String> {
            let src_c = CString::new(src_mlmodel.as_ref().to_string_lossy().as_ref())
                .map_err(|_| "invalid mlmodel path".to_string())?;
            let dst_c = CString::new(dst_mlmodelc.as_ref().to_string_lossy().as_ref())
                .map_err(|_| "invalid mlmodelc path".to_string())?;
            let mut err = [0i8; 256];
            let rc = unsafe {
                tsunami_coreml_compile(src_c.as_ptr(), dst_c.as_ptr(), err.as_mut_ptr(), err.len())
            };
            if rc != 0 {
                let msg = unsafe { CStr::from_ptr(err.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                return Err(format!("Core ML compile failed: {msg}"));
            }
            Ok(())
        }

        pub fn load(
            mlmodelc_path: impl AsRef<Path>,
            cfg: &CoreMlDrafterConfig,
        ) -> Result<Self, String> {
            let path_c = CString::new(mlmodelc_path.as_ref().to_string_lossy().as_ref())
                .map_err(|_| "invalid mlmodelc path".to_string())?;
            let in_tok =
                CString::new(cfg.input_tokens_name.as_str()).map_err(|e| e.to_string())?;
            let in_feat =
                CString::new(cfg.input_features_name.as_str()).map_err(|e| e.to_string())?;
            let out_tok =
                CString::new(cfg.output_tokens_name.as_str()).map_err(|e| e.to_string())?;
            let mut err = [0i8; 256];

            let handle = unsafe {
                tsunami_coreml_load(
                    path_c.as_ptr(),
                    in_tok.as_ptr(),
                    in_feat.as_ptr(),
                    out_tok.as_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if handle.is_null() {
                let msg = unsafe { CStr::from_ptr(err.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                return Err(format!("Core ML ANE load failed: {msg}"));
            }
            Ok(Self { handle })
        }

        /// Thread-safe shared draft call for concurrent multi-request serving.
        pub fn draft_shared(
            &self,
            context_tokens: &[u32],
            target_features: Option<&[f32]>,
            k: usize,
        ) -> Result<Vec<u32>, String> {
            let mut out = vec![0u32; k];
            let mut err = [0i8; 256];
            let (feat_ptr, feat_len) = match target_features {
                Some(f) if !f.is_empty() => (f.as_ptr(), f.len()),
                _ => (std::ptr::null(), 0),
            };
            let n = unsafe {
                tsunami_coreml_draft(
                    self.handle,
                    context_tokens.as_ptr(),
                    context_tokens.len(),
                    feat_ptr,
                    feat_len,
                    out.as_mut_ptr(),
                    k,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if n < 0 {
                let msg = unsafe { CStr::from_ptr(err.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                return Err(format!("Core ML ANE draft failed: {msg}"));
            }
            out.truncate(n as usize);
            Ok(out)
        }

        /// Returns true when the compiled `.mlmodelc` declares a `target_features` input.
        pub fn expects_target_features(&self) -> bool {
            unsafe { tsunami_coreml_expects_features(self.handle) != 0 }
        }
    }

    impl Drop for CoreMlAneDrafter {
        fn drop(&mut self) {
            unsafe { tsunami_coreml_free(self.handle) };
        }
    }

    impl AneDraftEngine for CoreMlAneDrafter {
        fn wants_target_features(&self) -> bool {
            self.expects_target_features()
        }

        fn draft(
            &mut self,
            context_tokens: &[u32],
            target_features: Option<&[f32]>,
            k: usize,
        ) -> Result<Vec<u32>, String> {
            self.draft_shared(context_tokens, target_features, k)
        }
    }

    impl SharedAneEngine for CoreMlAneDrafter {
        fn wants_target_features(&self) -> bool {
            self.expects_target_features()
        }

        fn draft(
            &self,
            context_tokens: &[u32],
            target_features: Option<&[f32]>,
            k: usize,
        ) -> Result<Vec<u32>, String> {
            self.draft_shared(context_tokens, target_features, k)
        }
    }
}

#[cfg(has_apple_coreml)]
pub use coreml_ffi::CoreMlAneDrafter;

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(has_apple_coreml)]
    mod pb {
        pub fn varint(out: &mut Vec<u8>, mut v: u64) {
            while v >= 0x80 {
                out.push(((v as u8) & 0x7f) | 0x80);
                v >>= 7;
            }
            out.push(v as u8);
        }

        pub fn tag(out: &mut Vec<u8>, field: u32, wire: u32) {
            varint(out, ((field as u64) << 3) | (wire as u64));
        }

        pub fn bytes_field(out: &mut Vec<u8>, field: u32, data: &[u8]) {
            tag(out, field, 2);
            varint(out, data.len() as u64);
            out.extend_from_slice(data);
        }

        pub fn string_field(out: &mut Vec<u8>, field: u32, s: &str) {
            bytes_field(out, field, s.as_bytes());
        }

        pub fn varint_field(out: &mut Vec<u8>, field: u32, v: u64) {
            tag(out, field, 0);
            varint(out, v);
        }

        fn feature_desc(name: &str, shape: &[u64]) -> Vec<u8> {
            let mut arr = Vec::new();
            for &dim in shape {
                varint_field(&mut arr, 1, dim);
            }
            // ArrayFeatureType.FLOAT32 = 65568
            varint_field(&mut arr, 2, 65568);

            let mut ftype = Vec::new();
            bytes_field(&mut ftype, 5, &arr);

            let mut desc = Vec::new();
            string_field(&mut desc, 1, name);
            bytes_field(&mut desc, 3, &ftype);
            desc
        }

        fn weight_params(vals: &[f32]) -> Vec<u8> {
            let mut raw = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let mut wp = Vec::new();
            bytes_field(&mut wp, 1, &raw);
            wp
        }

        /// Builds a valid Core ML Spec v1 NeuralNetwork `.mlmodel` computing
        /// `logits = W * x + b` (and optionally `x = input_ids + target_features`),
        /// outputting `[out_dim]` float32 logits that `tsunami_coreml_draft` argmaxes per draft slot.
        pub fn build_linear_drafter_mlmodel(
            in_dim: usize,
            out_dim: usize,
            weights: &[f32],
            bias: &[f32],
            with_features: bool,
        ) -> Vec<u8> {
            assert_eq!(weights.len(), out_dim * in_dim);
            assert_eq!(bias.len(), out_dim);

            let mut model_desc = Vec::new();
            bytes_field(&mut model_desc, 1, &feature_desc("input_ids", &[in_dim as u64]));
            if with_features {
                bytes_field(
                    &mut model_desc,
                    1,
                    &feature_desc("target_features", &[in_dim as u64]),
                );
            }
            bytes_field(
                &mut model_desc,
                10,
                &feature_desc("draft_tokens", &[out_dim as u64]),
            );

            let mut nn = Vec::new();
            let ip_input = if with_features {
                // AddLayerParams (field 230 on NeuralNetworkLayer): combines input_ids + target_features
                let mut add_layer = Vec::new();
                string_field(&mut add_layer, 1, "fuse_features");
                string_field(&mut add_layer, 2, "input_ids");
                string_field(&mut add_layer, 2, "target_features");
                string_field(&mut add_layer, 3, "fused");
                bytes_field(&mut add_layer, 230, &[]);
                bytes_field(&mut nn, 1, &add_layer);
                "fused"
            } else {
                "input_ids"
            };

            let mut ip_params = Vec::new();
            varint_field(&mut ip_params, 1, in_dim as u64);
            varint_field(&mut ip_params, 2, out_dim as u64);
            varint_field(&mut ip_params, 10, 1); // hasBias = true
            bytes_field(&mut ip_params, 20, &weight_params(weights));
            bytes_field(&mut ip_params, 21, &weight_params(bias));

            let mut ip_layer = Vec::new();
            string_field(&mut ip_layer, 1, "linear_head");
            string_field(&mut ip_layer, 2, ip_input);
            string_field(&mut ip_layer, 3, "draft_tokens");
            bytes_field(&mut ip_layer, 140, &ip_params);
            bytes_field(&mut nn, 1, &ip_layer);

            let mut model = Vec::new();
            varint_field(&mut model, 1, 1); // specificationVersion = 1
            bytes_field(&mut model, 2, &model_desc);
            bytes_field(&mut model, 500, &nn);
            model
        }
    }

    #[cfg(has_apple_coreml)]
    fn cpu_reference_draft(
        in_dim: usize,
        k: usize,
        vocab: usize,
        weights: &[f32],
        bias: &[f32],
        tokens: &[u32],
        features: Option<&[f32]>,
    ) -> Vec<u32> {
        let mut x = vec![0.0f32; in_dim];
        let copy = tokens.len().min(in_dim);
        let src_off = tokens.len() - copy;
        let dst_off = in_dim - copy;
        for i in 0..copy {
            x[dst_off + i] = tokens[src_off + i] as f32;
        }
        if let Some(f) = features {
            for i in 0..in_dim.min(f.len()) {
                x[i] += f[i];
            }
        }
        let mut out = Vec::with_capacity(k);
        for slot in 0..k {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0u32;
            for v in 0..vocab {
                let row = slot * vocab + v;
                let mut acc = bias[row];
                for c in 0..in_dim {
                    acc += weights[row * in_dim + c] * x[c];
                }
                if acc > best_v {
                    best_v = acc;
                    best_i = v as u32;
                }
            }
            out.push(best_i);
        }
        out
    }

    #[cfg(has_apple_coreml)]
    #[test]
    fn coreml_ane_bridge_links_and_reports_missing_model_cleanly() {
        let err = CoreMlAneDrafter::load(
            "/nonexistent/drafter.mlmodelc",
            &CoreMlDrafterConfig::default(),
        );
        assert!(err.is_err());
    }

    #[cfg(has_apple_coreml)]
    #[test]
    fn coreml_ane_live_compile_and_numerical_parity_against_cpu_f32() {
        // Test BOTH token-only and feature-conditioned Core ML models compiled on live macOS
        // Core ML and executed on `MLComputeUnitsCPUAndNeuralEngine`!
        let in_dim = 8usize;
        let k = 4usize;
        let vocab = 16usize;
        let out_dim = k * vocab;

        let mut weights = vec![0.0f32; out_dim * in_dim];
        let mut bias = vec![0.0f32; out_dim];
        for r in 0..out_dim {
            bias[r] = ((r as f32 * 0.37).sin()) * 0.5;
            for c in 0..in_dim {
                weights[r * in_dim + c] = (((r * 13 + c * 7) as f32) * 0.23).cos() * 0.25;
            }
        }

        let tmp = std::env::temp_dir().join(format!(
            "tsunami_coreml_parity_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp).unwrap();

        for with_features in [false, true] {
            let tag = if with_features { "with_feat" } else { "tok_only" };
            let mlmodel_path = tmp.join(format!("drafter_{tag}.mlmodel"));
            let mlmodelc_path = tmp.join(format!("drafter_{tag}.mlmodelc"));
            let bytes =
                pb::build_linear_drafter_mlmodel(in_dim, out_dim, &weights, &bias, with_features);
            std::fs::write(&mlmodel_path, &bytes).unwrap();

            CoreMlAneDrafter::compile_model(&mlmodel_path, &mlmodelc_path)
                .expect("Core ML live compile must succeed");

            let drafter = CoreMlAneDrafter::load(&mlmodelc_path, &CoreMlDrafterConfig::default())
                .expect("Core ML ANE load must succeed");
            assert_eq!(drafter.expects_target_features(), with_features);

            // Test short (right-padded), exact-length, and long (tail-truncated) token histories.
            let cases: &[(&[u32], Option<&[f32]>)] = &[
                (&[3, 1, 4], Some(&[0.5, -1.0, 2.0, 0.25, -0.5, 1.5, -0.75, 0.1])),
                (
                    &[7, 2, 9, 4, 1, 6, 3, 5],
                    Some(&[-0.3, 1.2, -0.8, 0.9, 1.1, -1.4, 0.6, -0.2]),
                ),
                (
                    &[99, 88, 1, 2, 3, 4, 5, 6, 7, 8],
                    Some(&[2.5, -2.0, 1.5, -1.0, 0.5, 0.0, -0.5, 1.0]),
                ),
            ];

            for &(toks, feats) in cases {
                let f_opt = if with_features { feats } else { None };
                let got = drafter
                    .draft_shared(toks, f_opt, k)
                    .expect("Core ML ANE prediction must succeed");
                let expected = cpu_reference_draft(in_dim, k, vocab, &weights, &bias, toks, f_opt);
                assert_eq!(
                    got, expected,
                    "Core ML ANE parity mismatch (with_features={with_features}, toks={toks:?})"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
