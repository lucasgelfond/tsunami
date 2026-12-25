//! Real Apple Neural Engine (ANE) DFlash2 speculative drafter benchmark via Core ML.
//!
//! Usage:
//!   cargo run --release -p tsunami-ane --example bench_ane_dflash -- <path/to/model.mlmodelc> [iters]

#[cfg(not(target_vendor = "apple"))]
fn main() {
    eprintln!("bench_ane_dflash requires Apple Core ML (macOS/iOS)");
}

#[cfg(target_vendor = "apple")]
fn main() {
    apple::run();
}

#[cfg(target_vendor = "apple")]
mod apple {
    use std::env;
    use std::path::PathBuf;
    use std::time::Instant;
    use tsunami_ane::{AneDraftController, AneDraftEngine, CoreMlAneDrafter, CoreMlDrafterConfig};

    fn percentile(sorted: &[f64], p: f64) -> f64 {
        let idx = ((sorted.len().saturating_sub(1)) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    pub fn run() {
        let args: Vec<String> = env::args().collect();
        if args.len() < 2 {
            eprintln!("Usage: {} <model.mlmodelc> [iters]", args[0]);
            std::process::exit(1);
        }
        let path = PathBuf::from(&args[1]);
        let iters: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(50);

        let t_load = Instant::now();
        let mut drafter = CoreMlAneDrafter::load(&path, &CoreMlDrafterConfig::default())
            .expect("failed to load Core ML ANE drafter");
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let ctx: Vec<u32> = (1..=64).collect();
        let features: Vec<f32> = (0..512).map(|i| (i as f32) * 0.001 - 0.25).collect();

        // Warmup 5 runs (compiles ANE plan on first call)
        let t_warm = Instant::now();
        let first_toks = drafter
            .draft(&ctx, Some(&features), 4)
            .expect("warmup draft failed");
        let first_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
        for _ in 0..4 {
            let _ = drafter.draft(&ctx, Some(&features), 4).expect("warmup failed");
        }

        let mut latencies = Vec::with_capacity(iters);
        let mut last_toks = Vec::new();
        for step in 0..iters {
            let mut step_ctx = ctx.clone();
            step_ctx[63] = (step as u32) + 100;
            let t0 = Instant::now();
            last_toks = drafter
                .draft(&step_ctx, Some(&features), 4)
                .expect("ANE draft failed");
            latencies.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        latencies.sort_by(|a, b| a.total_cmp(b));
        let mean_ms = latencies.iter().sum::<f64>() / latencies.len() as f64;
        let p50_ms = percentile(&latencies, 0.50);
        let p95_ms = percentile(&latencies, 0.95);
        let min_ms = latencies[0];

        println!("=== tsunami-ane Real Core ML ANE Benchmark ===");
        println!("Model:           {}", path.display());
        println!("ComputeUnits:    MLComputeUnitsCPUAndNeuralEngine (public Core ML)");
        println!("Load time:       {load_ms:.2} ms");
        println!("First-call ANE:  {first_ms:.2} ms (tokens={first_toks:?})");
        println!("Steady-state ({iters} iters, K=4 parallel block draft):");
        println!("  min  = {min_ms:.3} ms");
        println!("  p50  = {p50_ms:.3} ms ({:.0} draft blocks/s)", 1000.0 / p50_ms);
        println!("  mean = {mean_ms:.3} ms");
        println!("  p95  = {p95_ms:.3} ms");
        println!("  last = {last_toks:?}");

        println!("\n--- Simultaneous ANE + Metal Speedup Projection (using measured p50 ANE = {p50_ms:.2} ms) ---");
        let baselines = [
            ("Qwen 4 35B-A3B (iPhone 16 Pro Max, SSD MoE)", 5.0_f64, 1.12_f64, 3.2_f64),
            ("Inkling 2 Mini (iPhone 16 Pro Max, Looped MoE)", 12.0_f64, 1.15_f64, 3.3_f64),
            ("LFM 3 1.7B (iPhone 16 Pro Max, Dense)", 42.0_f64, 1.25_f64, 3.1_f64),
        ];
        let mut ctrl = AneDraftController::new(2, 6);
        for (name, base_tps, verify_overhead, tok_per_round) in baselines {
            let base_ms = 1000.0 / base_tps;
            let verify_ms = base_ms * verify_overhead;
            let overlapped_round_ms = verify_ms.max(p50_ms);
            let serial_round_ms = verify_ms + p50_ms;
            let overlapped_tps = (tok_per_round * 1000.0) / overlapped_round_ms;
            let serial_tps = (tok_per_round * 1000.0) / serial_round_ms;
            let gain_pct = ((overlapped_tps / base_tps) - 1.0) * 100.0;
            ctrl.observe_round(4, (tok_per_round - 1.0).round() as usize, p50_ms, verify_ms);
            println!(
                "  {name}:\n    baseline={base_tps:.1} tok/s ({base_ms:.1} ms/tok) | verify(B=5)={verify_ms:.1} ms ∥ ANE={p50_ms:.2} ms\n    serial={serial_tps:.1} tok/s | simultaneous={overlapped_tps:.1} tok/s (+{gain_pct:.0}%, {:.2}x) | ANE hidden={:.1}%",
                overlapped_tps / base_tps,
                (1.0 - (overlapped_round_ms - verify_ms) / p50_ms.max(0.001)).clamp(0.0, 1.0) * 100.0
            );
        }
    }
}
