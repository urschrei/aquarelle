//! Work spread over threads.
//!
//! Each task writes its own part of the output and reads nothing another
//! task writes, so results do not depend on the number of threads. Threads
//! are scoped to one call: none outlive it, and none are left behind in a
//! process forked later.

use std::num::NonZero;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::thread;

/// The most threads used when no number is given.
pub const MAX_THREADS: usize = 8;

/// Cells of noise or distances worth a task of their own: about a
/// millisecond of work, against tens of microseconds to start a thread.
pub const TASK_CELLS: usize = 1 << 14;

/// The threads to use when no number is given: as many as the process may
/// run at once, at most [`MAX_THREADS`].
#[must_use]
pub fn default_threads() -> usize {
    thread::available_parallelism()
        .map_or(1, NonZero::get)
        .min(MAX_THREADS)
}

/// The threads worth starting for `cells` cells of work: one when there is
/// too little to share.
#[must_use]
pub fn threads_for(cells: usize, threads: usize) -> usize {
    threads.clamp(1, cells.div_ceil(TASK_CELLS).max(1))
}

/// Run `work` on every task, on at most `threads` threads, the calling
/// thread among them. Each thread takes the next task as it comes free.
///
/// # Panics
///
/// If `work` panics on any thread.
pub fn run<T: Send>(tasks: Vec<T>, threads: usize, work: impl Fn(T) + Sync) {
    let threads = threads.min(tasks.len());
    if threads <= 1 {
        for task in tasks {
            work(task);
        }
        return;
    }
    let queue = Mutex::new(tasks.into_iter());
    let next = || queue.lock().unwrap_or_else(PoisonError::into_inner).next();
    let drain = || {
        while let Some(task) = next() {
            work(task);
        }
    };
    thread::scope(|s| {
        for _ in 1..threads {
            s.spawn(drain);
        }
        drain();
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    #[test]
    fn every_task_runs_once() {
        for threads in [1, 2, 3, 8] {
            let mut out = vec![0usize; 100];
            let tasks: Vec<_> = out.iter_mut().enumerate().collect();
            let calls = AtomicUsize::new(0);
            run(tasks, threads, |(i, v)| {
                *v = i + 1;
                calls.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(calls.load(Ordering::Relaxed), 100);
            assert!(out.iter().enumerate().all(|(i, &v)| v == i + 1));
        }
    }

    #[test]
    fn small_work_stays_on_one_thread() {
        assert_eq!(threads_for(10, 8), 1);
        assert_eq!(threads_for(0, 8), 1);
        assert_eq!(threads_for(TASK_CELLS * 3, 8), 3);
        assert_eq!(threads_for(TASK_CELLS * 100, 4), 4);
        assert_eq!(threads_for(TASK_CELLS * 100, 0), 1);
    }
}
