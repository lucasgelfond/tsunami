//! Backend-only iOS (`aarch64-apple-ios`) inference target for Tsunami.
//!
//! Combines Magnitude's iOS Metal + SSD MoE streaming engine (via Tsunami's
//! `patches/0006..0009`) with [`tsunami_ane`] (App Store-safe
//! public Core ML / ANE execution) and [`external_drafter`] (`ExternalDrafter`
//! bridge). Contains no UI or HTTP server — iOS apps link this backend
//! directly from their own bridge layer.

#[cfg(target_vendor = "apple")]
pub mod coreml_drafter;
pub mod external_drafter;

pub use magnitude_artifacts;
pub use magnitude_engine;
pub use magnitude_executor;
pub use magnitude_generation::install_external_drafter;
pub use magnitude_serving;
pub use magnitude_state;
pub use seismic;
pub use seismic_io;
pub use tsunami_ane;

/// Safe Rust wrappers over iOS jetsam headroom, Metal watchdog telemetry,
/// scheduler memory-pressure relief, and in-process worker lifecycle counters.
pub mod telemetry {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed, Ordering::SeqCst};

    #[cfg(target_os = "ios")]
    unsafe extern "C" {
        fn os_proc_available_memory() -> usize;
    }

    #[cfg(target_vendor = "apple")]
    unsafe extern "C" {
        static TSUNAMI_GPU_JOBS: AtomicU64;
        static TSUNAMI_GPU_RAN_US: AtomicU64;
        static TSUNAMI_GPU_RAN_MOST_US: AtomicU64;
        static TSUNAMI_GPU_DRIVER_US: AtomicU64;
        static TSUNAMI_GPU_DRIVER_MOST_US: AtomicU64;
        static TSUNAMI_GPU_FAILED: AtomicU64;
        static TSUNAMI_SCREEN_MOVES: AtomicBool;
        fn tsunami_gpu_waiting_ms() -> u64;
    }

    unsafe extern "C" {
        static TSUNAMI_MEMORY_SHORT: AtomicBool;
        static TSUNAMI_TOKENS: AtomicU64;
        static TSUNAMI_WORKERS: AtomicU64;
        static TSUNAMI_UNTUNED: AtomicU64;
    }

    /// Snapshot of Metal command-buffer timings collected since the last call to
    /// [`take_gpu_snapshot`].
    #[derive(Clone, Copy, Debug, Default)]
    pub struct GpuSnapshot {
        pub jobs: u64,
        pub driver_us: u64,
        pub driver_most_us: u64,
        pub ran_us: u64,
        pub ran_most_us: u64,
        pub tokens: u64,
        pub screen_moves: bool,
    }

    /// Remaining process memory before iOS jetsam termination (0 on non-iOS).
    pub fn available_memory_bytes() -> u64 {
        #[cfg(target_os = "ios")]
        {
            // SAFETY: Apple libc system call with no pointer arguments.
            unsafe { os_proc_available_memory() as u64 }
        }
        #[cfg(not(target_os = "ios"))]
        {
            0
        }
    }

    /// Milliseconds the oldest committed Metal command buffer has been in flight.
    pub fn gpu_waiting_ms() -> u64 {
        #[cfg(target_vendor = "apple")]
        {
            unsafe { tsunami_gpu_waiting_ms() }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            0
        }
    }

    /// Monotonic count of Metal command buffers that completed with `MTLCommandBufferStatus::Error`.
    pub fn gpu_failures() -> u64 {
        #[cfg(target_vendor = "apple")]
        {
            unsafe { TSUNAMI_GPU_FAILED.load(Relaxed) }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            0
        }
    }

    /// Notify the Metal commit queue whether the UI is actively scrolling so it
    /// can insert optional frame-pacing gaps (`TSUNAMI_BREATHE_US`).
    pub fn set_screen_moves(moves: bool) {
        #[cfg(target_vendor = "apple")]
        unsafe {
            TSUNAMI_SCREEN_MOVES.store(moves, Relaxed);
        }
        #[cfg(not(target_vendor = "apple"))]
        let _ = moves;
    }

    /// Atomically swap and return GPU + token counters since the previous sample.
    pub fn take_gpu_snapshot() -> GpuSnapshot {
        let tokens = unsafe { TSUNAMI_TOKENS.swap(0, Relaxed) };
        #[cfg(target_vendor = "apple")]
        unsafe {
            GpuSnapshot {
                jobs: TSUNAMI_GPU_JOBS.swap(0, Relaxed),
                driver_us: TSUNAMI_GPU_DRIVER_US.swap(0, Relaxed),
                driver_most_us: TSUNAMI_GPU_DRIVER_MOST_US.swap(0, Relaxed),
                ran_us: TSUNAMI_GPU_RAN_US.swap(0, Relaxed),
                ran_most_us: TSUNAMI_GPU_RAN_MOST_US.swap(0, Relaxed),
                tokens,
                screen_moves: TSUNAMI_SCREEN_MOVES.load(Relaxed),
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            GpuSnapshot {
                tokens,
                ..GpuSnapshot::default()
            }
        }
    }

    /// Ask the Magnitude scheduler to release spare KV slabs / evict cached
    /// prefixes before the next decode step.
    pub fn signal_memory_short() {
        unsafe { TSUNAMI_MEMORY_SHORT.store(true, Relaxed) };
    }

    /// Active in-process worker threads currently holding model weights/state.
    pub fn active_workers() -> u64 {
        unsafe { TSUNAMI_WORKERS.load(SeqCst) }
    }

    /// Count of kernels from the most recent model load running at canonical
    /// defaults without stored device tuning.
    pub fn untuned_kernels() -> u64 {
        unsafe { TSUNAMI_UNTUNED.load(Relaxed) }
    }

    /// Collect Magnitude's registered diagnostics owners' state report.
    pub fn diagnostics_report() -> String {
        magnitude_executor::diagnostics::report()
    }
}

/// C ABI: remaining bytes before iOS jetsam termination.
#[unsafe(no_mangle)]
pub extern "C" fn tsunami_ios_available_memory_bytes() -> u64 {
    telemetry::available_memory_bytes()
}

/// C ABI: inform Metal commit pacing whether the iOS UI is actively scrolling.
#[unsafe(no_mangle)]
pub extern "C" fn tsunami_ios_set_screen_moves(moves: bool) {
    telemetry::set_screen_moves(moves);
}

/// C ABI: milliseconds the oldest committed Metal command buffer has waited.
#[unsafe(no_mangle)]
pub extern "C" fn tsunami_ios_gpu_waiting_ms() -> u64 {
    telemetry::gpu_waiting_ms()
}

/// C ABI: total failed Metal command buffers observed in this process.
#[unsafe(no_mangle)]
pub extern "C" fn tsunami_ios_gpu_failures() -> u64 {
    telemetry::gpu_failures()
}
