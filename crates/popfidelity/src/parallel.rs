use std::num::NonZeroUsize;
use std::thread;

/// Number of worker threads when the caller asks for zero: every available core.
pub fn available_threads() -> usize {
    thread::available_parallelism()
        .map(NonZeroUsize::get)
        .unwrap_or(1)
}

/// Runs `task` for every index in `0..count` on up to `threads` threads, returning results in index order.
pub fn map_indexed<T, F>(count: usize, threads: usize, task: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    let workers = if threads == 0 {
        available_threads()
    } else {
        threads
    }
    .min(count.max(1));
    if workers <= 1 {
        return (0..count).map(&task).collect();
    }
    let chunk = count.div_ceil(workers);
    let task = &task;
    thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|worker| {
                let start = worker * chunk;
                let end = ((worker + 1) * chunk).min(count);
                scope.spawn(move || (start..end).map(task).collect::<Vec<T>>())
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("a worker thread panicked"))
            .collect()
    })
}
