//! The 1-core vs all-cores switch: run a closure inside a rayon pool of `n` threads.

/// `n_threads == 0` means "all cores".
pub fn with_threads<R: Send>(n_threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads) // rayon treats 0 as "number of logical CPUs"
        .build()
        .expect("failed to build rayon thread pool")
        .install(f)
}
