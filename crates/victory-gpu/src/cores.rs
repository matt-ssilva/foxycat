//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id, its efficiency
/// class (higher is faster) and the index of its last-level cache.
fn cpu_sets() -> Vec<(u32, u8, u8)> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.EfficiencyClass, set.LastLevelCacheIndex));
        }
        at += info.Size as usize;
    }
    sets
}

/// The logical processors the process may run on, worked out once (asking Windows each time
/// costs: it reads the process's affinity).
pub(crate) fn logical() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::thread::available_parallelism().map_or(4, |n| n.get()))
}

/// Whether the processor is a small one (12 logical processors or fewer: six cores with two
/// threads each, or fewer cores): the layer's own pools are sized down on it, so the title's
/// threads, the driver's and ours do not stand in line for the same cores. Defaults chosen
/// on a 16- or 24-thread processor left a Ryzen 5 3600X with threads woken and not running
/// for up to 28 ms of a frame's chain (timeline, 2026-12-01).
pub(crate) fn small() -> bool {
    logical() <= 12
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_of(sets: &[(u32, u8, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// The sets of one last-level cache, if there are several: the one with the
/// most sets, the first of those if they tie. A Ryzen 5 3600X has two (three
/// cores and 16 MB each); handing work between threads on the two goes
/// through the fabric between them, several times slower than inside one.
fn one_cache_of(sets: &[(u32, u8, u8)]) -> Vec<u32> {
    let mut caches: Vec<u8> = sets.iter().map(|c| c.2).collect();
    caches.sort_unstable();
    caches.dedup();
    if caches.len() < 2 {
        return Vec::new();
    }
    let count = |cache: u8| sets.iter().filter(|c| c.2 == cache).count();
    let most = caches.iter().map(|&c| count(c)).max().unwrap_or(0);
    let Some(&cache) = caches.iter().find(|&&c| count(c) == most) else {
        return Vec::new();
    };
    sets.iter().filter(|c| c.2 == cache).map(|c| c.0).collect()
}

/// `VICTORY_ONE_CACHE=1` (off by default): on a processor whose cores are all
/// of one kind but share out among several last-level caches, the threads that
/// [`stage`] names are kept on the cores of one of them ([`one_cache_of`]),
/// so the thread that prepares submissions and the helpers it waits for hand
/// work over inside one cache. Not measured yet. With six cores there are
/// three in a cache: `VICTORY_FAST_CORES=1` keeps only the threads a frame
/// waits for one by one there, and their helpers anywhere.
fn one_cache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_ONE_CACHE").is_ok_and(|v| v.trim() == "1"))
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection of
/// processors is a preference the scheduler keeps unless nothing of it is
/// free.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

/// The priority our own threads that a frame waits for, and those they share
/// their work with, run at (`VICTORY_HELPER_PRIORITY=<n>`, a thread priority
/// from -2 to 2; not given: as made, normal, the submitting thread above
/// normal). A frame's timeline in the first gameplay area (run timeline,
/// 2026-11-26) had such threads woken and not running yet for 4-11 ms of its
/// chain: the listing threads up to 5.4 ms at a time, while the title's own
/// workers held every processor.
fn helper_priority() -> Option<i32> {
    static PRIORITY: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *PRIORITY.get_or_init(|| {
        std::env::var("VICTORY_HELPER_PRIORITY").ok().and_then(|v| v.trim().parse::<i32>().ok()).map(|p| p.clamp(-2, 2))
    })
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, SetThreadSelectedCpuSets};
    if let Some(priority) = helper_priority() {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::debug!(what, priority, set, "the thread's priority (VICTORY_HELPER_PRIORITY)");
    }
    if stage() < from {
        return;
    }
    static FAST: std::sync::OnceLock<(Vec<u32>, usize, bool)> = std::sync::OnceLock::new();
    let (fast, of, cache) = FAST.get_or_init(|| {
        let sets = cpu_sets();
        let fast = fast_of(&sets);
        if fast.is_empty() && one_cache() {
            let one = one_cache_of(&sets);
            tracing::info!(sets = sets.len(), kept = one.len(), "threads of ours kept on one last-level cache (VICTORY_ONE_CACHE=1)");
            return (one, sets.len(), true);
        }
        (fast, sets.len(), false)
    });
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), fast.as_ptr(), fast.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
    } else if *cache {
        tracing::info!(what, kept = fast.len(), of, "the thread is kept on one last-level cache (VICTORY_ONE_CACHE=1)");
    } else {
        tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1, 0), (257, 1, 0), (258, 0, 0)]), [256, 257]);
        assert!(fast_of(&[(256, 0, 0), (257, 0, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }

    #[test]
    fn one_cache_is_the_largest_of_several_and_none_with_one() {
        // A 3600X: two caches of six sets each; the first is kept.
        let sets: Vec<(u32, u8, u8)> = (0..12).map(|i| (256 + i, 0, (i / 6) as u8)).collect();
        assert_eq!(one_cache_of(&sets), (256..262).collect::<Vec<u32>>());
        // A larger second cache wins.
        assert_eq!(one_cache_of(&[(1, 0, 0), (2, 0, 1), (3, 0, 1)]), [2, 3]);
        assert!(one_cache_of(&[(1, 0, 0), (2, 0, 0)]).is_empty());
        assert!(one_cache_of(&[]).is_empty());
    }
}
