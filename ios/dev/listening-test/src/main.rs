//! Whether the engine's server answers again after its listening socket is taken away, as iOS
//! does to a suspended app. The server here is empty; its listener is the app's.
#[path = "../../../engine/bridge/src/listening.rs"]
mod listening;

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

/// One request on a connection of its own.
fn ask() -> Result<(), String> {
    let port = listening::port();
    if port == 0 {
        return Err("no port".into());
    }
    let mut to = TcpStream::connect(("127.0.0.1", port)).map_err(|e| format!("connect: {e}"))?;
    to.set_read_timeout(Some(Duration::from_millis(500))).unwrap();
    to.write_all(b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").map_err(|e| format!("write: {e}"))?;
    let mut answer = String::new();
    to.read_to_string(&mut answer).map_err(|e| format!("read: {e}"))?;
    if answer.contains("well") { Ok(()) } else { Err(format!("answer: {answer:?}")) }
}

fn answered_within(limit: Duration) -> Option<Duration> {
    let began = Instant::now();
    while began.elapsed() < limit {
        if ask().is_ok() {
            return Some(began.elapsed());
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    None
}

fn serve(port: u16) {
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().worker_threads(2).build().unwrap();
        runtime.block_on(async move {
            let app = axum::Router::new().route("/", axum::routing::get(|| async { "well" }));
            axum::serve(listening::Listening::open("127.0.0.1", port).await, app).await.unwrap();
        });
    });
}

unsafe extern "C" {
    /// What iOS does to a suspended app's sockets; macOS has the same call.
    fn pid_shutdown_sockets(pid: i32, level: i32) -> i32;
}

fn main() {
    // A port that is taken: the server finds another and says which.
    let taken = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let wanted = taken.local_addr().unwrap().port();
    serve(wanted);
    let took = answered_within(Duration::from_secs(5)).expect("no answer beside a taken port");
    assert_ne!(listening::port(), wanted);
    println!("port taken: answers on another after {took:?}");

    // Asked again once the port is free: back on the one wanted.
    drop(taken);
    listening::again();
    answered_within(Duration::from_secs(5)).expect("no answer after asking again");
    assert_eq!(listening::port(), wanted);
    println!("asked again: back on the port wanted");

    // Every socket of this process, as at a suspension.
    // Level 2 is the one that nobody is told of.
    for level in [1, 2] {
        // SAFETY: this process only.
        let code = unsafe { pid_shutdown_sockets(std::process::id() as i32, level) };
        if code != 0 {
            println!("suspension, level {level}: macOS refuses it here ({})", std::io::Error::last_os_error());
            continue;
        }
        println!("suspension, level {level}: right after: {:?}", ask());
        if level == 2 {
            // What the app met on 14 December 2026, and what asking again is for. Should this
            // pass one day by itself, the test no longer tests it.
            assert!(ask().is_err(), "the server still answers without its sockets");
        }
        match answered_within(Duration::from_secs(2)) {
            Some(took) => println!("suspension, level {level}: noticed by itself, answers after {took:?}"),
            None => println!("suspension, level {level}: NOT noticed by itself"),
        }
        listening::again();
        let took = answered_within(Duration::from_secs(5)).expect("no answer after a suspension");
        println!("suspension, level {level}, asked again: answers on port {} (wanted {wanted}) after {took:?}", listening::port());
    }
    println!("all answered");
}
