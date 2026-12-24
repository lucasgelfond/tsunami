//! A large file from the network, in as many tries as it takes: each goes on from what the one
//! before left on disk, also one before the app was started anew. Only a whole file that is the
//! one asked for gets its name.
//!
//! For development builds (the debug routes). Nothing here knows the engine: dev/fetching-test
//! runs this file on a Mac, against a server that cuts off, falls silent and lies.
#![cfg_attr(not(feature = "debug-api"), allow(dead_code))]
use std::path::Path;
use std::time::Duration;

pub struct Wanted {
    pub url: String,
    /// What the whole file must be, where known.
    pub bytes: Option<u64>,
    pub sha256: Option<String>,
}

const TRIES: u32 = 60;

/// Fetch `wanted` to `to`. `set` is told the bytes there, those in all, and why it ended if it
/// did not get the file; a try that failed and is followed by another is only said to `log`.
pub async fn fetch(
    client: &reqwest::Client,
    wanted: &Wanted,
    to: &Path,
    pause: Duration,
    set: &(impl Fn(u64, u64, Option<String>) + Sync),
    log: &(impl Fn(String) + Sync),
) {
    let mut part = to.as_os_str().to_owned();
    part.push(".part");
    let part = Path::new(&part);
    let has = || std::fs::metadata(part).map_or(0, |m| m.len());
    let all = wanted.bytes.unwrap_or(0);
    for attempt in 1..=TRIES {
        set(has(), all, None);
        let got = match fetch_rest(client, wanted, part, pause, set).await {
            Ok(total) => {
                let (path, bytes, sha256) = (part.to_owned(), wanted.bytes, wanted.sha256.clone());
                let checked = tokio::task::spawn_blocking(move || check_file(&path, bytes, sha256.as_deref())).await;
                checked.unwrap_or_else(|e| Err(e.to_string())).and_then(|()| std::fs::rename(part, to).map_err(|e| e.to_string())).map(|()| total)
            }
            Err(err) => Err(err),
        };
        match got {
            Ok(total) => {
                log(format!("[fetch] {} is whole: {total} bytes, sha256 {}", to.display(), if wanted.sha256.is_some() { "right" } else { "not asked" }));
                return set(total, total, None);
            }
            Err(err) => {
                log(format!("[fetch] {}: try {attempt} ended at {}: {err}", to.display(), has()));
                // Refused or not there: asking again changes nothing. Too many requests (429) passes.
                let refused = ["HTTP 401", "HTTP 403", "HTTP 404", "HTTP 410"].iter().any(|code| err.starts_with(code));
                if attempt == TRIES || refused {
                    return set(has(), all, Some(format!("try {attempt}: {err}")));
                }
                tokio::time::sleep(pause).await;
            }
        }
    }
}

/// Append what `part` lacks of the file; its whole length.
async fn fetch_rest(client: &reqwest::Client, req: &Wanted, part: &Path, silence: Duration, set: &impl Fn(u64, u64, Option<String>)) -> Result<u64, String> {
    use std::io::Write;
    let _ = std::fs::create_dir_all(part.parent().ok_or("no folder")?);
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(part).map_err(|e| e.to_string())?;
    let mut done = file.metadata().map_err(|e| e.to_string())?.len();
    if req.bytes.is_some_and(|bytes| done >= bytes) {
        return Ok(done);
    }
    let mut resp = client.get(&req.url).header("Range", format!("bytes={done}-")).send().await.map_err(|e| e.to_string())?;
    match resp.status().as_u16() {
        206 => {}
        // The whole file again: what is there does not count.
        200 => {
            file.set_len(0).map_err(|e| e.to_string())?;
            done = 0;
        }
        code => return Err(format!("HTTP {code}")),
    }
    let total = done + resp.content_length().unwrap_or(0);
    if req.bytes.is_some_and(|bytes| total != bytes) {
        return Err(format!("the server's file has {total} bytes"));
    }
    let mut said = done;
    loop {
        // A connection that says nothing for six pauses is given up, and tried again.
        let next = tokio::time::timeout(silence.max(Duration::from_secs(1)) * 6, resp.chunk()).await.map_err(|_| "silent for too long".to_owned())?;
        let Some(chunk) = next.map_err(|e| e.to_string())? else { break };
        file.write_all(&chunk).map_err(|e| e.to_string())?;
        done += chunk.len() as u64;
        if done - said > (64 << 20) {
            said = done;
            set(done, total, None);
        }
    }
    file.sync_all().map_err(|e| e.to_string())?;
    if done < total { Err(format!("ended {} bytes early", total - done)) } else { Ok(total) }
}

/// Whether the file is the one asked for; one that is not is removed, to be fetched whole.
fn check_file(path: &Path, bytes: Option<u64>, sha256: Option<&str>) -> Result<(), String> {
    use std::io::Read;
    unsafe extern "C" {
        fn CC_SHA256_Init(context: *mut std::ffi::c_void) -> i32;
        fn CC_SHA256_Update(context: *mut std::ffi::c_void, data: *const u8, length: u32) -> i32;
        fn CC_SHA256_Final(digest: *mut u8, context: *mut std::ffi::c_void) -> i32;
    }
    let length = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if let Some(wanted) = sha256 {
        let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let mut piece = vec![0u8; 4 << 20];
        // CC_SHA256_CTX is 104 bytes of words.
        let mut context = [0u64; 16];
        let mut digest = [0u8; 32];
        // SAFETY: CommonCrypto's own calls, on a context large enough and buffers of these lengths.
        unsafe { CC_SHA256_Init(context.as_mut_ptr().cast()) };
        loop {
            let n = file.read(&mut piece).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            unsafe { CC_SHA256_Update(context.as_mut_ptr().cast(), piece.as_ptr(), n as u32) };
        }
        unsafe { CC_SHA256_Final(digest.as_mut_ptr(), context.as_mut_ptr().cast()) };
        let found: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        if found != wanted.to_lowercase() {
            let _ = std::fs::remove_file(path);
            return Err(format!("not the file asked for: sha256 {found}"));
        }
    }
    if bytes.is_some_and(|bytes| bytes != length) {
        let _ = std::fs::remove_file(path);
        return Err(format!("not the file asked for: {length} bytes"));
    }
    Ok(())
}

/// The ETag an S3 store gives a file that was sent to it in parts of `part` bytes: the MD5 of
/// the parts' MD5s, and how many there were. Equal to a mirror's, the two hold the same file.
pub fn etag_in_parts(path: &Path, part: u64) -> Result<String, String> {
    use std::io::Read;
    unsafe extern "C" {
        fn CC_MD5_Init(context: *mut std::ffi::c_void) -> i32;
        fn CC_MD5_Update(context: *mut std::ffi::c_void, data: *const u8, length: u32) -> i32;
        fn CC_MD5_Final(digest: *mut u8, context: *mut std::ffi::c_void) -> i32;
    }
    let md5 = |feed: &mut dyn FnMut(&mut dyn FnMut(&[u8])) -> Result<(), String>| -> Result<[u8; 16], String> {
        // CC_MD5_CTX is 92 bytes of words.
        let (mut context, mut digest) = ([0u64; 16], [0u8; 16]);
        // SAFETY: CommonCrypto's own calls, on a context large enough and buffers of these lengths.
        unsafe { CC_MD5_Init(context.as_mut_ptr().cast()) };
        feed(&mut |bytes| unsafe {
            CC_MD5_Update(context.as_mut_ptr().cast(), bytes.as_ptr(), bytes.len() as u32);
        })?;
        unsafe { CC_MD5_Final(digest.as_mut_ptr(), context.as_mut_ptr().cast()) };
        Ok(digest)
    };
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut left = file.metadata().map_err(|e| e.to_string())?.len();
    let mut piece = vec![0u8; 4 << 20];
    let mut digests = Vec::new();
    while left > 0 {
        let mut here = left.min(part.max(1));
        left -= here;
        digests.extend(md5(&mut |add| {
            while here > 0 {
                let n = here.min(piece.len() as u64) as usize;
                file.read_exact(&mut piece[..n]).map_err(|e| e.to_string())?;
                add(&piece[..n]);
                here -= n as u64;
            }
            Ok(())
        })?);
    }
    let whole = md5(&mut |add| {
        add(&digests);
        Ok(())
    })?;
    let hex: String = whole.iter().map(|b| format!("{b:02x}")).collect();
    Ok(format!("{hex}-{}", digests.len() / 16))
}
