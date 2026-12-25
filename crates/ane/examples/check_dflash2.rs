//! Drafts from rows of `ios/coreml/steps.py` and compares the tokens with the float32 math's.
//!
//!     cargo run --release --example check_dflash2 -- <drafter.mlmodelc> <codebooks.bin> <steps folder>

#[cfg(has_apple_coreml)]
fn main() -> Result<(), String> {
    use std::path::{Path, PathBuf};
    use tsunami_ane::dflash2::DFlash2;
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let folder = args[2].clone();
    let read = |path: &Path| std::fs::read(path).map(|b| b.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<f32>>()).map_err(|e| e.to_string());
    let words = |path: &Path| std::fs::read(path).map(|b| b.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<u32>>()).map_err(|e| e.to_string());
    let from = folder.clone();
    let embed = Box::new(move |token: u32| read(&from.join(format!("embed-{token}.f32"))));
    let drafter = DFlash2::load(&args[0], &args[1], 124893, 1e6, embed)?;
    let mut history = drafter.history();
    let (mut same, mut all, mut leading, mut took) = (0, 0, 0, Vec::new());
    for n in 0.. {
        let Ok(rows) = read(&folder.join(format!("rows-{n}.f32"))) else { break };
        let (anchor, want) = (words(&folder.join(format!("anchor-{n}.u32")))?[0], words(&folder.join(format!("tokens-{n}.u32")))?);
        let began = std::time::Instant::now();
        let got = drafter.draft(&mut history, &rows, anchor, want.len())?;
        took.push(began.elapsed().as_secs_f64() * 1000.0);
        let agree = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
        println!("{:3} rows, held to {}: {agree} of {} agree before the first difference, {:.1} ms", rows.len() / drafter.hidden, history.position, want.len(), took[n]);
        same += got.iter().zip(&want).filter(|(a, b)| a == b).count();
        all += want.len();
        leading += agree;
    }
    took.sort_by(f64::total_cmp);
    println!("{same} of {all} tokens the same, {:.1} in a row on average, median {:.1} ms", leading as f64 / took.len() as f64, took[took.len() / 2]);
    Ok(())
}

#[cfg(not(has_apple_coreml))]
fn main() {}
