//! The listener of the engine's own server, which outlives the app's suspension.
//!
//! iOS takes the sockets of a suspended app away. Whoever connects is then refused, and the
//! accept that waits is never told (seen on an iPhone on 14 December 2026, and on a Mac with
//! dev/listening-test); the old socket may keep the port too. So the app asks on its return
//! ([`again`]) instead of waiting for an error; the old listener is closed before a new one
//! is bound; and where the port stays taken another one serves, which [`port`] names.
//!
//! Nothing here knows the engine: dev/listening-test runs this file on a Mac.
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU16, Ordering::SeqCst};
use std::time::Duration;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Notify;

static PORT: AtomicU16 = AtomicU16::new(0);
static AGAIN: Notify = Notify::const_new();

/// The port the server answers on now; 0 while it has none.
pub fn port() -> u16 {
    PORT.load(SeqCst)
}

/// Listen anew. [`port`] is 0 from here until that is done.
pub fn again() {
    PORT.store(0, SeqCst);
    AGAIN.notify_one();
}

pub struct Listening {
    inner: Option<TcpListener>,
    host: &'static str,
    wanted: u16,
}

impl Listening {
    pub async fn open(host: &'static str, wanted: u16) -> Self {
        let mut this = Self { inner: None, host, wanted };
        this.bind().await;
        this
    }

    /// Bind the port wanted, for a second; then any that is free.
    async fn bind(&mut self) {
        for attempt in 0u32.. {
            let port = if attempt % 21 == 20 { 0 } else { self.wanted };
            match TcpListener::bind((self.host, port)).await {
                Ok(listener) => {
                    let bound = listener.local_addr().map_or(self.wanted, |at| at.port());
                    self.inner = Some(listener);
                    PORT.store(bound, SeqCst);
                    eprintln!("tsunami: listening on {}:{bound}", self.host);
                    return;
                }
                Err(error) if attempt % 21 == 0 || port == 0 => {
                    eprintln!("tsunami: could not listen on {}:{port}: {error}", self.host);
                }
                Err(_) => {}
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

impl axum::serve::Listener for Listening {
    type Io = TcpStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            if let Some(listener) = &self.inner {
                tokio::select! {
                    biased;
                    () = AGAIN.notified() => eprintln!("tsunami: listening again, as the app asked"),
                    accepted = listener.accept() => match accepted {
                        Ok(connection) => return connection,
                        // One caller gave up before it was let in: the socket is well.
                        Err(error) if error.kind() == std::io::ErrorKind::ConnectionAborted => {
                            tokio::time::sleep(Duration::from_millis(10)).await;
                            continue;
                        }
                        Err(error) => eprintln!("tsunami: accept failed ({error}); listening again"),
                    },
                }
                // Closed before the next is bound: the port is taken for as long as it is open.
                PORT.store(0, SeqCst);
                self.inner = None;
            }
            self.bind().await;
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        self.inner.as_ref().ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotConnected))?.local_addr()
    }
}
