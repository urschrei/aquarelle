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

/// The longest thread name that Linux keeps: it cuts longer names to 15
/// bytes.
pub const MAX_NAME_LEN: usize = 15;

/// Run `work` on every task, on at most `threads` threads, the calling
/// thread among them. Each thread takes the next task as it comes free.
///
/// The threads that this function starts are called `name`, so that
/// profilers and debuggers show which work they do. If a thread cannot
/// start, the threads that did start do its tasks.
///
/// # Panics
///
/// If `work` panics on any thread.
pub fn run<T: Send>(name: &'static str, tasks: Vec<T>, threads: usize, work: impl Fn(T) + Sync) {
    debug_assert!(
        name.len() <= MAX_NAME_LEN,
        "thread name {name:?} is too long"
    );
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
            let started = thread::Builder::new()
                .name(name.to_owned())
                .spawn_scoped(s, drain);
            if started.is_err() {
                break;
            }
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
            run("aq-test", tasks, threads, |(i, v)| {
                *v = i + 1;
                calls.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(calls.load(Ordering::Relaxed), 100);
            assert!(out.iter().enumerate().all(|(i, &v)| v == i + 1));
        }
    }

    #[test]
    fn started_threads_carry_the_name() {
        let names = Mutex::new(Vec::new());
        let tasks: Vec<_> = (0..64).collect();
        run("aq-test", tasks, 4, |_| {
            let current = thread::current();
            names
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((current.id(), current.name().map(str::to_owned)));
            thread::sleep(std::time::Duration::from_millis(1));
        });
        let names = names.into_inner().unwrap_or_else(PoisonError::into_inner);
        let caller = thread::current().id();
        let started: Vec<_> = names.iter().filter(|(id, _)| *id != caller).collect();
        assert!(!started.is_empty());
        assert!(
            started
                .iter()
                .all(|(_, name)| name.as_deref() == Some("aq-test"))
        );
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
