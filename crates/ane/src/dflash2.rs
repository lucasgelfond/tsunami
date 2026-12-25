//! A DFlash2 drafter on the Neural Engine: the Core ML model of `ios/coreml/convert.py`, with its history and token selection kept here.

use std::ffi::{CStr, CString, c_char, c_void};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

const TOP: usize = 16;
/// `GIVEN` of convert.py: what the model takes embeddings times.
const GIVEN: f32 = 64.0;
/// Added to the score of a place that holds nothing.
const HIDDEN: f32 = -1e4;

unsafe extern "C" {
    fn tsunami_model_load(path: *const c_char, err: *mut c_char, cap: usize) -> *mut c_void;
    fn tsunami_model_free(model: *mut c_void);
    fn tsunami_model_shape(model: *mut c_void, name: *const c_char, shape: *mut usize, most: usize) -> usize;
    fn tsunami_model_run(
        model: *mut c_void,
        in_names: *const *const c_char,
        ins: *const *mut c_void,
        in_count: usize,
        out_names: *const *const c_char,
        outs: *const *mut c_void,
        out_count: usize,
        err: *mut c_char,
        cap: usize,
    ) -> i32;
}

struct Model(*mut c_void);
// An MLModel answers from any thread.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}
impl Drop for Model {
    fn drop(&mut self) {
        unsafe { tsunami_model_free(self.0) }
    }
}

fn message(err: &[c_char]) -> String {
    unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned()
}

impl Model {
    fn load(path: &Path) -> Result<Self, String> {
        let path = CString::new(path.to_string_lossy().as_ref()).map_err(|e| e.to_string())?;
        let mut err = [0; 256];
        let model = unsafe { tsunami_model_load(path.as_ptr(), err.as_mut_ptr(), err.len()) };
        if model.is_null() { Err(message(&err)) } else { Ok(Self(model)) }
    }

    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        let name = CString::new(name).ok()?;
        let mut shape = [0; 5];
        let rank = unsafe { tsunami_model_shape(self.0, name.as_ptr(), shape.as_mut_ptr(), shape.len()) };
        (rank > 0).then(|| shape[..rank].to_vec())
    }

    fn run(&self, ins: &[(&CStr, &[u16])], outs: &mut [(CString, &mut [u16])]) -> Result<(), String> {
        let in_names: Vec<_> = ins.iter().map(|(name, _)| name.as_ptr()).collect();
        let given: Vec<_> = ins.iter().map(|(_, data)| data.as_ptr() as *mut c_void).collect();
        let out_names: Vec<_> = outs.iter().map(|(name, _)| name.as_ptr()).collect();
        let answers: Vec<_> = outs.iter_mut().map(|(_, data)| data.as_mut_ptr() as *mut c_void).collect();
        let mut err = [0; 256];
        let code = unsafe {
            tsunami_model_run(
                self.0, in_names.as_ptr(), given.as_ptr(), given.len(), out_names.as_ptr(), answers.as_ptr(), answers.len(), err.as_mut_ptr(), err.len(),
            )
        };
        if code == 0 { Ok(()) } else { Err(message(&err)) }
    }
}

pub fn half(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    let exponent = (bits >> 23 & 0xff) as i32 - 112;
    let mantissa = bits & 0x7f_ffff;
    if exponent >= 31 {
        return sign | 0x7c00 | u16::from(exponent == 143 && mantissa != 0) << 9;
    }
    // One that rounds up past its mantissa carries into the exponent, as it should.
    let (value, shift) = if exponent > 0 {
        ((exponent as u32) << 23 | mantissa, 13)
    } else if exponent > -11 {
        (mantissa | 0x80_0000, (14 - exponent) as u32)
    } else {
        return sign;
    };
    let (kept, rest, middle) = (value >> shift, value & ((1 << shift) - 1), 1 << (shift - 1));
    sign | (kept + u32::from(rest > middle || rest == middle && kept & 1 == 1)) as u16
}

pub fn full(x: u16) -> f32 {
    let sign = u32::from(x & 0x8000) << 16;
    let (exponent, mantissa) = (u32::from(x >> 10 & 31), u32::from(x & 1023));
    match exponent {
        0 => f32::from_bits(sign | (mantissa as f32 / 16_777_216.0).to_bits()),
        31 => f32::from_bits(sign | 0x7f80_0000 | mantissa << 13),
        _ => f32::from_bits(sign | (exponent + 112) << 23 | mantissa << 13),
    }
}

/// A token's embedding in the target, one row.
pub type Embed = Box<dyn Fn(u32) -> Result<Vec<f32>, String> + Send + Sync>;

pub struct DFlash2 {
    model: Model,
    /// The selector's two codebooks, halves: every token's row as the one before, then as the one after.
    codebooks: File,
    embed: Embed,
    mask: Vec<f32>,
    pub hidden: usize,
    pub block: usize,
    places: usize,
    layers: usize,
    kv_heads: usize,
    head: usize,
    rank: usize,
    parts: Vec<usize>,
    vocabulary: usize,
    theta: f32,
}

/// One text's drafting: the target's rows the drafter has read, packed against the end of its window.
#[derive(Clone)]
pub struct History {
    k: Vec<u16>,
    v: Vec<u16>,
    held: usize,
    /// Rows read so far, dropped ones too: the next row's position.
    pub position: usize,
}

impl DFlash2 {
    pub fn load(model: &Path, codebooks: &Path, mask_token: u32, theta: f32, embed: Embed) -> Result<Self, String> {
        let model = Model::load(model)?;
        let shape = |name: &str| model.shape(name).ok_or_else(|| format!("the drafter has no {name}"));
        let (x, k, selector) = (shape("x")?, shape("k_in")?, shape("selector")?);
        let parts: Vec<usize> = (0..).map_while(|n| model.shape(&format!("logits_{n}"))).map(|s| s[1]).collect();
        let vocabulary = parts.iter().sum();
        let codebooks = File::open(codebooks).map_err(|e| e.to_string())?;
        let size = codebooks.metadata().map_err(|e| e.to_string())?.len();
        if vocabulary == 0 || size != (2 * vocabulary * selector[1] * 2) as u64 {
            return Err("the drafter's codebooks do not go with its model".into());
        }
        Ok(Self {
            mask: embed(mask_token)?, embed, codebooks, hidden: x[1], block: x[3], layers: k[0], kv_heads: k[1], head: k[2], places: k[3],
            rank: selector[1], parts, vocabulary, theta, model,
        })
    }

    pub fn history(&self) -> History {
        let size = self.layers * self.kv_heads * self.head * self.places;
        History { k: vec![0; size], v: vec![0; size], held: 0, position: 0 }
    }

    fn turns(&self, start: usize) -> (Vec<u16>, Vec<u16>) {
        (start..start + self.block)
            .flat_map(|at| (0..self.head / 2).map(move |i| at as f64 * f64::from(self.theta).powf(-2.0 * i as f64 / self.head as f64)))
            .map(|angle| (half(angle.cos() as f32), half(angle.sin() as f32)))
            .unzip()
    }

    fn columns(&self, rows: &[f32]) -> Vec<u16> {
        let mut out = vec![0; self.hidden * self.block];
        for (row, values) in rows.chunks_exact(self.hidden).enumerate() {
            for (i, &value) in values.iter().enumerate() {
                out[i * self.block + row] = half(value);
            }
        }
        out
    }

    /// Reads the target's rows (after `fc`) and proposes the tokens after `anchor`, the one that follows them.
    pub fn draft(&self, history: &mut History, rows: &[f32], anchor: u32, count: usize) -> Result<Vec<u32>, String> {
        // Only what the window can hold is read.
        let over = (rows.len() / self.hidden).saturating_sub(self.places - self.block);
        if over > 0 {
            history.held = 0;
            history.position += over;
        }
        let mut chunks = rows[over * self.hidden..].chunks(self.hidden * self.block).peekable();
        while let Some(chunk) = chunks.next() {
            let answer = self.step(history, chunk, anchor)?;
            if chunks.peek().is_none() {
                return self.select(anchor, count.min(self.block - 1), &answer);
            }
        }
        let answer = self.step(history, &[], anchor)?;
        self.select(anchor, count.min(self.block - 1), &answer)
    }

    fn step(&self, history: &mut History, rows: &[f32], anchor: u32) -> Result<(Vec<Vec<u16>>, Vec<u16>), String> {
        let (b, s, d) = (self.block, self.places, self.head);
        let fresh = rows.len() / self.hidden;
        let mut x = (self.embed)(anchor)?;
        for _ in 1..b {
            x.extend_from_slice(&self.mask);
        }
        let (cos_taps, sin_taps) = self.turns(history.position);
        let (cos, sin) = self.turns(history.position + fresh);
        // The model drops the window's first block and puts the new rows at its end.
        let kept = history.held.min(s - b);
        let seen = |at: usize| at >= s || at >= s - b - kept && at < s - b || at >= s - b && at < s - b + fresh;
        let line: Vec<u16> = (0..s + b).map(|at| half(if seen(at) { 0.0 } else { HIDDEN })).collect();
        let mask = line.repeat(b);
        x.iter_mut().for_each(|value| *value *= GIVEN);
        let (context, x) = (self.columns(rows), self.columns(&x));
        let mut logits: Vec<Vec<u16>> = self.parts.iter().map(|n| vec![0; (b - 1) * n]).collect();
        let mut selector = vec![0; (b - 1) * self.rank];
        let (mut k, mut v) = (vec![0; history.k.len()], vec![0; history.v.len()]);
        let mut outs: Vec<(CString, &mut [u16])> =
            logits.iter_mut().enumerate().map(|(n, part)| (CString::new(format!("logits_{n}")).unwrap(), &mut part[..])).collect();
        outs.extend([(c"selector".into(), &mut selector[..]), (c"k_out".into(), &mut k[..]), (c"v_out".into(), &mut v[..])]);
        self.model.run(
            &[(c"context", &context), (c"cos_taps", &cos_taps), (c"sin_taps", &sin_taps), (c"x", &x), (c"cos", &cos), (c"sin", &sin), (c"mask", &mask),
              (c"k_in", &history.k), (c"v_in", &history.v)],
            &mut outs,
        )?;
        // The places after the new rows are empty: everything moves up to the end.
        let empty = b - fresh;
        for line in k.chunks_exact_mut(s) {
            line.copy_within(..s - empty, empty);
        }
        for head in v.chunks_exact_mut(s * d) {
            head.copy_within(..(s - empty) * d, empty * d);
        }
        *history = History { k, v, held: kept + fresh, position: history.position + fresh };
        Ok((logits, selector))
    }

    fn codes(&self, book: usize, token: u32) -> Result<Vec<f32>, String> {
        let mut bytes = vec![0; self.rank * 2];
        let at = (book * self.vocabulary + token as usize) * bytes.len();
        self.codebooks.read_exact_at(&mut bytes, at as u64).map_err(|e| e.to_string())?;
        Ok(bytes.chunks_exact(2).map(|b| full(u16::from_le_bytes([b[0], b[1]]))).collect())
    }

    fn select(&self, anchor: u32, count: usize, (logits, selector): &(Vec<Vec<u16>>, Vec<u16>)) -> Result<Vec<u32>, String> {
        let mut chosen = Vec::with_capacity(count);
        let mut before = anchor;
        for slot in 0..count {
            let code = self.codes(0, before)?;
            let joint: Vec<f32> = code.iter().zip(&selector[slot * self.rank..]).map(|(a, &h)| a * full(h)).collect();
            let mut best = (f32::NEG_INFINITY, before);
            for (score, token) in self.top(logits, slot) {
                let after = self.codes(1, token)?;
                let score = score + joint.iter().zip(&after).map(|(a, b)| a * b).sum::<f32>();
                if score > best.0 {
                    best = (score, token);
                }
            }
            before = best.1;
            chosen.push(before);
        }
        Ok(chosen)
    }

    /// The likeliest tokens of a slot. Halves are compared as whole numbers in their own order, so few are converted.
    fn top(&self, logits: &[Vec<u16>], slot: usize) -> Vec<(f32, u32)> {
        let order = |x: u16| if x & 0x8000 == 0 { i32::from(x) } else { -i32::from(x & 0x7fff) };
        let mut best: Vec<(i32, u16, u32)> = Vec::with_capacity(TOP + 1);
        let mut least = i32::MIN;
        let mut first = 0;
        for (part, &size) in logits.iter().zip(&self.parts) {
            for (i, &x) in part[slot * size..][..size].iter().enumerate() {
                let key = order(x);
                if key > least {
                    let at = best.partition_point(|b| b.0 >= key);
                    best.insert(at, (key, x, (first + i) as u32));
                    if best.len() > TOP {
                        best.pop();
                    }
                    if best.len() == TOP {
                        least = best[TOP - 1].0;
                    }
                }
            }
            first += size;
        }
        best.into_iter().map(|(_, x, token)| (full(x), token)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_go_there_and_back() {
        for bits in (0..=u16::MAX).filter(|bits| bits & 0x7c00 != 0x7c00) {
            assert_eq!(half(full(bits)), bits);
        }
        assert_eq!(half(1e6), 0x7c00);
        assert_eq!(half(1.0 + 1.0 / 2048.0), 0x3c00, "a tie goes to the even one");
    }
}
