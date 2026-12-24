//! Whether a large file arrives whole though its server cuts off, falls silent, forgets where
//! it was asked to go on, or sends other bytes.
#[path = "../../../engine/bridge/src/fetching.rs"]
mod fetching;

use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// How the server treats each connection in turn; then it behaves.
#[derive(Clone, Copy, Debug)]
enum Way { Cut(usize), Silent(usize), Whole, Wrong, Refuse, TooMany }

async fn serve(file: Arc<Vec<u8>>, mut ways: Vec<Way>, asked: Arc<Mutex<Vec<usize>>>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}/file", listener.local_addr().unwrap());
    ways.reverse();
    tokio::spawn(async move {
        loop {
            let (mut to, _) = listener.accept().await.unwrap();
            let (way, file, asked) = (ways.pop(), file.clone(), asked.clone());
            tokio::spawn(async move {
                let mut head = vec![0u8; 4096];
                let n = to.read(&mut head).await.unwrap();
                let head = String::from_utf8_lossy(&head[..n]).to_lowercase();
                let from: usize = head.split("range: bytes=").nth(1).and_then(|r| r.split('-').next()).and_then(|r| r.parse().ok()).unwrap_or(0);
                asked.lock().unwrap().push(from);
                if let Some(Way::Refuse) = way {
                    let _ = to.write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\n\r\n").await;
                    return;
                }
                if let Some(Way::TooMany) = way {
                    let _ = to.write_all(b"HTTP/1.1 429 Too Many Requests\r\ncontent-length: 0\r\n\r\n").await;
                    return;
                }
                let from = if let Some(Way::Whole) = way { 0 } else { from };
                let mut rest = file[from..].to_vec();
                if let Some(Way::Wrong) = way { rest.iter_mut().for_each(|b| *b ^= 1) }
                let status = if let Some(Way::Whole) = way { "200 OK" } else { "206 Partial Content" };
                let _ = to.write_all(format!("HTTP/1.1 {status}\r\ncontent-length: {}\r\n\r\n", rest.len()).as_bytes()).await;
                match way {
                    Some(Way::Cut(n)) => { let _ = to.write_all(&rest[..n]).await; }
                    Some(Way::Silent(n)) => { let _ = to.write_all(&rest[..n]).await; let _ = to.flush().await; tokio::time::sleep(Duration::from_secs(60)).await; }
                    _ => { let _ = to.write_all(&rest).await; let _ = to.flush().await; tokio::time::sleep(Duration::from_millis(200)).await; }
                }
            });
        }
    });
    at
}

#[tokio::main]
async fn main() {
    let file: Arc<Vec<u8>> = Arc::new((0..5_000_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect());
    let dir = std::env::temp_dir().join(format!("fetching-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("source");
    std::fs::write(&source, &*file).unwrap();
    let sum = std::process::Command::new("shasum").args(["-a", "256"]).arg(&source).output().unwrap();
    let sum = String::from_utf8(sum.stdout).unwrap()[..64].to_owned();
    let client = reqwest::Client::new();

    for (name, ways, sha, left, starts) in [
        ("cut off twice", vec![Way::Cut(1_000_000), Way::Cut(500_000)], sum.clone(), 0, Some(vec![0, 1_000_000, 1_500_000])),
        ("falls silent", vec![Way::Silent(2_000_000)], sum.clone(), 0, Some(vec![0, 2_000_000])),
        ("goes on from an earlier start of the app", vec![], sum.clone(), 3_000_000, Some(vec![3_000_000])),
        ("the server sends the whole file again", vec![Way::Cut(1_000_000), Way::Whole], sum.clone(), 0, Some(vec![0, 1_000_000])),
        ("too many requests", vec![Way::TooMany], sum.clone(), 0, Some(vec![0, 0])),
        ("other bytes are thrown away and fetched anew", vec![Way::Wrong], sum.clone(), 0, Some(vec![0, 0])),
    ] {
        let to = dir.join("model.gguf");
        let _ = std::fs::remove_file(&to);
        std::fs::write(dir.join("model.gguf.part"), &file[..left]).unwrap();
        let asked = Arc::new(Mutex::new(Vec::new()));
        let url = serve(file.clone(), ways, asked.clone()).await;
        let said = Mutex::new(None);
        let wanted = fetching::Wanted { url, bytes: Some(file.len() as u64), sha256: Some(sha) };
        fetching::fetch(&client, &wanted, &to, Duration::from_millis(200), &|done, total, err| *said.lock().unwrap() = Some((done, total, err)), &|_| {}).await;
        assert_eq!(*said.lock().unwrap(), Some((file.len() as u64, file.len() as u64, None)), "{name}");
        assert!(std::fs::read(&to).unwrap() == **file, "{name}: the file differs");
        assert!(!dir.join("model.gguf.part").exists());
        if let Some(starts) = starts { assert_eq!(*asked.lock().unwrap(), starts, "{name}: where each try began") }
        println!("ok: {name}");
    }
    // One that is not there is said at once, and leaves no file of that name.
    let to = dir.join("gone.gguf");
    let url = serve(file.clone(), vec![Way::Refuse], Arc::default()).await;
    let said = Mutex::new(None);
    let wanted = fetching::Wanted { url, bytes: None, sha256: None };
    fetching::fetch(&client, &wanted, &to, Duration::from_millis(200), &|done, total, err| *said.lock().unwrap() = Some((done, total, err)), &|_| {}).await;
    assert_eq!(said.lock().unwrap().clone().unwrap().2.as_deref(), Some("try 1: HTTP 404"));
    assert!(!to.exists());
    println!("ok: not there");

    // The checksum a mirror gives a file sent in parts, against the system's own md5.
    let script = format!("cd {} && split -b 2000000 source piece. && cat $(ls piece.*) | cmp - source && for p in piece.*; do md5 -q $p; done | xxd -r -p | md5 -q", dir.display());
    let md5 = std::process::Command::new("sh").args(["-c", &script]).output().unwrap();
    let wanted = format!("{}-3", String::from_utf8(md5.stdout).unwrap().trim());
    assert_eq!(fetching::etag_in_parts(&source, 2_000_000).unwrap(), wanted);
    println!("ok: a mirror's checksum");
    std::fs::remove_dir_all(&dir).unwrap();
    println!("all right");
}
