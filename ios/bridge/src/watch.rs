//! Watches the engine at work: the phone's memory beside what the driver makes GPU jobs
//! wait, and, when the GPU is lost, whether the engine lets go of its model in time.
//!
//! iOS ends a GPU job that has not run within five seconds, and the engine loses its model
//! with it. Such jobs were seen to spend that time in the driver, not on the GPU.

use crate::{available_memory_bytes, plans, progress::log_line};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// How long the engine has to let go of a model whose GPU is lost. It took 1 to 3 s where
/// it did; where it did not, a minute later it still had not.
const LETTING_GO: Duration = Duration::from_secs(15);
/// A GPU job this long in the driver, of the five seconds iOS gives it, is worth every
/// thread's stack: it may wait for an answer of the engine's own threads.
const WAITING: Duration = Duration::from_millis(2500);

/// The failures already dealt with, by a worker that ended or a new load.
static SETTLED: AtomicU64 = AtomicU64::new(0);
static STUCK: AtomicBool = AtomicBool::new(false);

fn failures() -> u64 {
    tsunami_ios::telemetry::gpu_failures()
}

/// Whether the GPU was lost under the loaded model.
pub fn losing() -> bool {
    failures() > SETTLED.load(Relaxed)
}

/// Whether the engine did not let go of its model in time: its memory stays taken until the
/// app is closed.
pub fn stuck() -> bool {
    STUCK.load(Relaxed)
}

/// Wait until no worker of the engine is left, whose end is when its model's memory is free;
/// false where one had not ended in [`LETTING_GO`], which the status then says.
pub fn let_go() -> bool {
    let workers = tsunami_ios::telemetry::active_workers;
    let until = Instant::now() + LETTING_GO;
    while workers() > 0 {
        if Instant::now() > until {
            if !STUCK.swap(true, Relaxed) {
                report("the engine has not let go of its model");
            }
            return false;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    STUCK.store(false, Relaxed);
    true
}

/// The model is gone, or none was loaded: what failed before no longer counts.
pub fn settled() {
    SETTLED.store(failures(), Relaxed);
}

/// The screen moves under a finger or still glides, or no longer does: the app says so, and
/// the engine may leave the GPU gaps meanwhile (`TSUNAMI_BREATHE_US`).
#[unsafe(no_mangle)]
pub extern "C" fn tsunami_screen_moves(moves: bool) {
    tsunami_ios::telemetry::set_screen_moves(moves);
}

/// Run `holds` is true for as long as a model is held, in which a loss counts.
pub fn start(holds: impl Fn() -> bool + Send + 'static) {
    let _ = seismic::threads::spawn("tsunami-watch", move || {
        let mut before = Vm::read();
        // Seconds in a row that looked short, and since the last relief.
        let (mut short, mut rested) = (0, 0);
        let mut lost: Option<Instant> = None;
        // Two reports an app's life are enough, and each takes the phone's attention.
        let mut reports = 2;
        loop {
            for _ in 0..4 {
                std::thread::sleep(Duration::from_millis(250));
                let waiting = tsunami_ios::telemetry::gpu_waiting_ms();
                if reports > 0 && waiting > WAITING.as_millis() as u64 {
                    reports -= 1;
                    report(&format!("a GPU job has waited {waiting} ms"));
                }
            }
            let now = Vm::read();
            if plans::busy_for(Duration::from_secs(5)) {
                let snap = tsunami_ios::telemetry::take_gpu_snapshot();
                let (jobs, total, most) = (snap.jobs, snap.driver_us, snap.driver_most_us);
                let (ran, ran_most, tokens, moves) = (snap.ran_us, snap.ran_most_us, snap.tokens, snap.screen_moves);
                log_line(format!(
                    "[watch] free {} MB, files {}, wired {}, compressed {}; in {} out {} MB/s; app may take {} MB; {jobs} jobs, driver mean {:.1} most {:.0} ms; gpu mean {:.1} most {:.0} ms; {tokens} tokens{}",
                    Vm::mb(now.free), Vm::mb(now.files), Vm::mb(now.wired), Vm::mb(now.compressor),
                    Vm::mb(now.pageins.saturating_sub(before.pageins) + now.decompressions.saturating_sub(before.decompressions)),
                    Vm::mb(now.compressions.saturating_sub(before.compressions)),
                    available_memory_bytes() >> 20, total as f64 / 1e3 / jobs.max(1) as f64, most as f64 / 1e3,
                    ran as f64 / 1e3 / jobs.max(1) as f64, ran_most as f64 / 1e3, if moves { "; scrolling" } else { "" },
                ));
                // Seen before a loss: driver waits past a second, and the phone's free and
                // file pages, 800 MB after a load, down to 460 while it read back 170 to
                // 430 MB a second.
                let left = Vm::mb(now.free + now.files);
                let paging = Vm::mb(now.pageins.saturating_sub(before.pageins) + now.decompressions.saturating_sub(before.decompressions));
                short = if most > 700_000 || (left < 500 && paging > 100) { short + 1 } else { 0 };
                rested += 1;
                if (most > 700_000 || short >= 2) && rested > 5 {
                    rested = 0;
                    tsunami_ios::telemetry::signal_memory_short();
                }
            }
            before = now;
            // Late, but gone after all.
            if stuck() && tsunami_ios::telemetry::active_workers() == 0 {
                log_line("[watch] the engine let go of its model after all");
                STUCK.store(false, Relaxed);
                settled();
            }

            if !losing() {
                lost = None;
            } else if !holds() {
                settled();
            } else if lost.get_or_insert_with(Instant::now).elapsed() > LETTING_GO && !STUCK.swap(true, Relaxed) {
                report("the engine has not let go of its model");
            }
        }
    });
}

/// Why, every thread's stack, and what each part of the engine says it waits for.
fn report(why: &str) {
    log_line(format!("[watch] {why}; every thread's stack:"));
    for stack in stacks() {
        log_line(stack);
    }
    // After the stacks: it takes locks, though none a part holds while it waits.
    for line in tsunami_ios::telemetry::diagnostics_report().lines() {
        log_line(format!("[report] {line}"));
    }
}

/// The phone's memory, in pages and in pages since it started.
#[derive(Clone, Copy, Default)]
struct Vm {
    free: u64,
    files: u64,
    wired: u64,
    compressor: u64,
    pageins: u64,
    compressions: u64,
    decompressions: u64,
}

impl Vm {
    fn mb(pages: u64) -> u64 {
        pages * 16 / 1024
    }

    #[cfg(not(target_vendor = "apple"))]
    fn read() -> Self {
        Self::default()
    }

    #[cfg(target_vendor = "apple")]
    fn read() -> Self {
        // `struct vm_statistics64`, whose count is 38 words.
        #[repr(C)]
        #[derive(Default)]
        struct Statistics {
            free: u32, active: u32, inactive: u32, wired: u32,
            zero_fill: u64, reactivations: u64, pageins: u64, pageouts: u64, faults: u64, cow_faults: u64, lookups: u64, hits: u64, purges: u64,
            purgeable: u32, speculative: u32,
            decompressions: u64, compressions: u64, swapins: u64, swapouts: u64,
            compressor: u32, throttled: u32, external: u32, internal: u32,
            uncompressed: u64,
        }
        unsafe extern "C" {
            fn mach_host_self() -> u32;
            fn host_statistics64(host: u32, flavor: i32, info: *mut Statistics, count: *mut u32) -> i32;
        }
        let mut s = Statistics::default();
        let mut count = (size_of::<Statistics>() / 4) as u32;
        // SAFETY: HOST_VM_INFO64 (4) writes at most `count` words.
        if unsafe { host_statistics64(mach_host_self(), 4, &mut s, &mut count) } != 0 {
            return Self::default();
        }
        Self {
            free: s.free.into(), files: s.external.into(), wired: s.wired.into(), compressor: s.compressor.into(),
            pageins: s.pageins, compressions: s.compressions, decompressions: s.decompressions,
        }
    }
}

#[cfg(not(all(target_vendor = "apple", target_arch = "aarch64")))]
fn stacks() -> Vec<String> {
    Vec::new()
}

/// Where every other thread of the app is, a line each, innermost call first.
#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
fn stacks() -> Vec<String> {
    use std::ffi::{CStr, c_char, c_void};
    #[repr(C)]
    struct Info {
        file: *const c_char,
        base: *const c_void,
        symbol: *const c_char,
        address: *const c_void,
    }
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn mach_thread_self() -> u32;
        fn task_threads(task: u32, list: *mut *mut u32, count: *mut u32) -> i32;
        fn thread_suspend(thread: u32) -> i32;
        fn thread_resume(thread: u32) -> i32;
        fn thread_get_state(thread: u32, flavor: i32, state: *mut u64, count: *mut u32) -> i32;
        fn vm_read_overwrite(task: u32, address: usize, size: usize, data: usize, read: *mut usize) -> i32;
        fn pthread_from_mach_thread_np(thread: u32) -> *mut c_void;
        fn pthread_getname_np(thread: *mut c_void, name: *mut c_char, size: usize) -> i32;
        fn dladdr(address: *const c_void, info: *mut Info) -> i32;
    }
    const DEPTH: usize = 40;
    // Addresses without the signature some libraries keep in them.
    const ADDRESS: u64 = 0x7f_ffff_ffff;
    let (mut list, mut count) = (std::ptr::null_mut::<u32>(), 0u32);
    // SAFETY: the kernel gives the list, which lives for the rest of the process.
    if unsafe { task_threads(mach_task_self_, &mut list, &mut count) } != 0 {
        return vec!["no threads could be listed".into()];
    }
    let threads = unsafe { std::slice::from_raw_parts(list, count as usize) };
    let me = unsafe { mach_thread_self() };
    let mut found = Vec::with_capacity(threads.len());
    for &thread in threads.iter().filter(|&&t| t != me) {
        let mut calls = [0u64; DEPTH];
        let mut depth = 0;
        // SAFETY: nothing is allocated and no lock taken while the thread is stopped, as it
        // may hold the allocator's; its frames are read through the kernel, which refuses
        // what is not there.
        unsafe {
            if thread_suspend(thread) != 0 {
                continue;
            }
            // ARM_THREAD_STATE64: x0 to x28, fp, lr, sp, pc, flags.
            let (mut state, mut words) = ([0u64; 34], 68u32);
            if thread_get_state(thread, 6, state.as_mut_ptr(), &mut words) == 0 {
                calls[0] = state[32] & ADDRESS;
                calls[1] = state[30] & ADDRESS;
                depth = 2;
                let mut frame = state[29] as usize;
                while depth < DEPTH && frame != 0 && frame % 8 == 0 {
                    let (mut pair, mut read) = ([0u64; 2], 0usize);
                    if vm_read_overwrite(mach_task_self_, frame, 16, pair.as_mut_ptr() as usize, &mut read) != 0 || pair[0] as usize <= frame {
                        break;
                    }
                    calls[depth] = pair[1] & ADDRESS;
                    depth += 1;
                    frame = pair[0] as usize;
                }
            }
            thread_resume(thread);
        }
        found.push((thread, calls, depth));
    }
    found
        .into_iter()
        .map(|(thread, calls, depth)| {
            let mut name = [0 as c_char; 64];
            // SAFETY: the name is written within its bounds and ends in a zero.
            let name = unsafe {
                pthread_getname_np(pthread_from_mach_thread_np(thread), name.as_mut_ptr(), name.len());
                CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned()
            };
            let calls: Vec<String> = calls[..depth]
                .iter()
                .map(|&address| {
                    let mut info = Info { file: std::ptr::null(), base: std::ptr::null(), symbol: std::ptr::null(), address: std::ptr::null() };
                    // SAFETY: the names dladdr gives live as long as their image.
                    unsafe {
                        if dladdr(address as *const c_void, &mut info) == 0 || info.file.is_null() {
                            return format!("{address:#x}");
                        }
                        let image = CStr::from_ptr(info.file).to_string_lossy();
                        let image = image.rsplit('/').next().unwrap_or_default();
                        let offset = address - info.base as u64;
                        match info.symbol.is_null() {
                            true => format!("{image}+{offset:#x}"),
                            false => format!("{image}+{offset:#x} {}", CStr::from_ptr(info.symbol).to_string_lossy()),
                        }
                    }
                })
                .collect();
            format!("[stack] {thread} {name}: {}", calls.join(" < "))
        })
        .collect()
}

/// What the heap holds by block size, the largest totals first: compared between two
/// moments with nothing loaded, it names what a load leaves behind.
#[cfg(target_vendor = "apple")]
pub fn heap() -> String {
    use std::ffi::c_void;
    const SIZES: usize = 8192;
    struct Census {
        sizes: [(usize, usize); SIZES],
        missed: usize,
        /// Every Objective-C class, by address, and how many objects of it there are: an
        /// object's first word names its class.
        classes: Vec<usize>,
        objects: Vec<usize>,
    }
    type Reader = unsafe extern "C" fn(u32, usize, usize, *mut *mut c_void) -> i32;
    type Recorder = unsafe extern "C" fn(u32, *mut c_void, u32, *const [usize; 2], u32);
    #[repr(C)]
    struct Introspection {
        enumerator: Option<unsafe extern "C" fn(u32, *mut c_void, u32, usize, Reader, Recorder) -> i32>,
        good_size: *const c_void,
        check: *const c_void,
        print: *const c_void,
        log: *const c_void,
        force_lock: Option<unsafe extern "C" fn(*mut c_void)>,
        force_unlock: Option<unsafe extern "C" fn(*mut c_void)>,
    }
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn malloc_get_all_zones(task: u32, reader: Reader, zones: *mut *mut usize, count: *mut u32) -> i32;
        fn objc_getClassList(into: *mut usize, count: i32) -> i32;
        fn class_getName(class: usize) -> *const std::ffi::c_char;
    }
    unsafe extern "C" fn read(_: u32, at: usize, _: usize, local: *mut *mut c_void) -> i32 {
        unsafe { *local = at as *mut c_void };
        0
    }
    unsafe extern "C" fn record(_: u32, census: *mut c_void, _: u32, ranges: *const [usize; 2], count: u32) {
        let census = unsafe { &mut *census.cast::<Census>() };
        for [at, size] in unsafe { std::slice::from_raw_parts(ranges, count as usize) } {
            // SAFETY: the block is in use, and of 16 bytes at least.
            let class = unsafe { *(*at as *const usize) } & 0x7_ffff_fff8;
            if let Ok(i) = census.classes.binary_search(&class) {
                census.objects[i] += 1;
            }
            let mut slot_at = (size / 16).wrapping_mul(0x9E37_79B9) % SIZES;
            for step in 0.. {
                if step == 64 {
                    census.missed += size;
                    break;
                }
                let slot = &mut census.sizes[slot_at];
                if slot.0 == *size || slot.1 == 0 {
                    *slot = (*size, slot.1 + 1);
                    break;
                }
                slot_at = (slot_at + 1) % SIZES;
            }
        }
    }
    // SAFETY: asked for the count first, then for as many.
    let mut classes = unsafe {
        let count = objc_getClassList(std::ptr::null_mut(), 0).max(0);
        let mut classes = vec![0usize; count as usize];
        let got = objc_getClassList(classes.as_mut_ptr(), count).clamp(0, count);
        classes.truncate(got as usize);
        classes
    };
    classes.sort_unstable();
    let objects = vec![0; classes.len()];
    let mut census = Box::new(Census { sizes: [(0, 0); SIZES], missed: 0, classes, objects });
    let (mut zones, mut count) = (std::ptr::null_mut::<usize>(), 0u32);
    // SAFETY: the zones are this process's own; each is locked while its blocks are listed,
    // and the recorder allocates nothing.
    unsafe {
        if malloc_get_all_zones(mach_task_self_, read, &mut zones, &mut count) != 0 {
            return "no zones".into();
        }
        for &zone in std::slice::from_raw_parts(zones, count as usize) {
            // `malloc_zone_t`: twelve words before its introspection.
            let introspection = *(zone as *const *const Introspection).add(12);
            let Some(table) = introspection.as_ref() else { continue };
            let Some(enumerate) = table.enumerator else { continue };
            if let Some(lock) = table.force_lock {
                lock(zone as *mut c_void);
            }
            // MALLOC_PTR_IN_USE_RANGE_TYPE
            enumerate(mach_task_self_, (&raw mut *census).cast(), 1, zone, read, record);
            if let Some(unlock) = table.force_unlock {
                unlock(zone as *mut c_void);
            }
        }
    }
    let mut held: Vec<(usize, usize)> = census.sizes.iter().copied().filter(|s| s.1 > 0).collect();
    let (bytes, blocks) = held.iter().fold((census.missed, 0), |(b, n), s| (b + s.0 * s.1, n + s.1));
    held.sort_by_key(|s| std::cmp::Reverse(s.0 * s.1));
    let most: Vec<String> = held.iter().take(40).map(|(size, n)| format!("{size}x{n}")).collect();
    let mut named: Vec<(usize, usize)> = census.objects.iter().copied().zip(census.classes.iter().copied()).filter(|c| c.0 > 100).collect();
    named.sort_unstable_by(|a, b| b.cmp(a));
    let named: Vec<String> = named
        .iter()
        .take(25)
        // SAFETY: the address is one of the runtime's classes.
        .map(|&(n, class)| format!("{}x{n}", unsafe { std::ffi::CStr::from_ptr(class_getName(class)) }.to_string_lossy()))
        .collect();
    format!("{} MB in {blocks} blocks: {}; objects: {}", bytes >> 20, most.join(" "), named.join(" "))
}
