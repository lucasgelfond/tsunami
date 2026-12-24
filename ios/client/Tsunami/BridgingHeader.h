#ifndef TsunamiBridgingHeader_h
#define TsunamiBridgingHeader_h

#include <stdint.h>

/// Starts the in-process Tsunami (Magnitude Rust/Metal) HTTP server on 127.0.0.1:port.
/// Serves the OpenAI/Anthropic and model control APIs.
/// Returns 0 on success, non-zero on failure.
int32_t tsunami_start_server(uint16_t port, const char *cache_dir);

/// The port the server answers on: the one asked for, or another where that is taken; 0 while
/// it has none.
uint16_t tsunami_port(void);

/// Makes the server listen anew, as iOS takes a suspended app's listening socket away and no
/// one is told. The model stays loaded.
void tsunami_listen_again(void);

/// Whether the screen moves under a finger or still glides: the engine may leave the GPU gaps
/// meanwhile, so that the system can draw.
void tsunami_screen_moves(_Bool moves);

/// This launch's word, which the server's every request must carry as X-Tsunami.
const char *tsunami_token(void);

/// Returns os_proc_available_memory() in bytes for live UI diagnostics.
uint64_t tsunami_available_memory_bytes(void);

/// Logs any Objective-C NSException (including stack trace) before unwinding into Rust.
void tsunami_install_objc_exception_logger(void);

#endif
