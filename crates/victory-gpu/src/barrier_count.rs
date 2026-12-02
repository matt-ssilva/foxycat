//! Measurement (`VICTORY_BARRIER_COUNT=1`, off by default): every resource barrier we record,
//! counted by the place in our code that records it, and the title's lists' switches between
//! drawing and computing. On this card each barrier call that waits for earlier work makes
//! the card's front end wait for its work to drain, and so does each switch between drawing
//! and computing in one queue: what the counts per frame say is where those waits come from.
//! Every `ResourceBarrier` of ours goes through [`Counted::counted_barrier`], which records it
//! as before. The title's enhanced barriers (`Barrier` with groups), each of which we record as
//! a wait for every shader write, are also told apart by what they hold.
//!
//! `VICTORY_SKIP_REPEATED_WAITS=1` leaves out a wait for every shader write that would come
//! right after another in the same list with nothing recorded between: the title's barriers
//! of both kinds and our batched clamp's first wait. A list counts what is recorded into it
//! (every title call, every command of the title's, every clamp of ours), and remembers
//! that count at its last such wait.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::host::HostList;

/// Whether barriers and switches are counted.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_BARRIER_COUNT").is_some_and(|v| v == "1");
        if on {
            tracing::info!("every barrier we record is counted by its place (VICTORY_BARRIER_COUNT)");
        }
        on
    })
}

/// Whether a wait for every shader write right after another, with nothing recorded between,
/// is left out (`VICTORY_SKIP_REPEATED_WAITS=1`).
pub(crate) fn skip_repeated() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SKIP_REPEATED_WAITS").is_some_and(|v| v == "1");
        if on {
            tracing::info!("a wait for every shader write right after another with nothing recorded between is left out (VICTORY_SKIP_REPEATED_WAITS)");
        }
        on
    })
}

/// Waits for every shader write that repeat the last with nothing recorded between (left out
/// under the switch): the title's enhanced barriers, its other barriers, our batched clamps'
/// first waits.
static SKIPPED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(crate) const SKIPPED_GROUPS: usize = 0;
pub(crate) const SKIPPED_BARRIERS: usize = 1;
pub(crate) const SKIPPED_CLAMPS: usize = 2;

impl HostList {
    /// Whether the last wait for every shader write in this recording is the last thing
    /// recorded but `own` (the title call asking, already counted).
    pub(crate) fn right_after_wait(&self, own: u64) -> bool {
        let mark = self.wait_mark.load(Ordering::Relaxed);
        mark != u64::MAX && self.recorded.load(Ordering::Relaxed) == mark.wrapping_add(own)
    }

    /// A wait for every shader write stands here (recorded, or left out as repeated).
    pub(crate) fn mark_wait(&self) {
        self.wait_mark.store(self.recorded.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    /// Whether a wait for every shader write here is left out: the switch is on and it would
    /// repeat the last; counted as `which` if so.
    pub(crate) fn skip_wait(&self, own: u64, which: usize) -> bool {
        let repeated = (on() || skip_repeated()) && self.right_after_wait(own);
        if repeated {
            SKIPPED[which].fetch_add(1, Ordering::Relaxed);
        }
        repeated && skip_repeated()
    }
}

/// What a place recorded: calls, and the barriers in them by kind.
#[derive(Default, Clone, Copy)]
struct Place {
    calls: u64,
    transitions: u64,
    /// Unordered access barriers on no resource: a wait for every earlier shader write.
    everything: u64,
    uav: u64,
    aliasing: u64,
}

static PLACES: Mutex<Option<HashMap<&'static str, Place>>> = Mutex::new(None);

/// Switches between drawing and computing in a title list: to computing, to drawing.
static SWITCHES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Our batched clamps, and those right after a wait for every shader write with no command
/// between (whose own first wait finds nothing to wait for).
static CLAMPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

thread_local! {
    /// The list whose last barrier waited for every shader write, with no command of the
    /// title's after it yet.
    static AFTER_WAIT: Cell<usize> = const { Cell::new(0) };
}

/// A `ResourceBarrier` that is counted.
pub(crate) trait Counted {
    /// Records `barriers` as `ResourceBarrier` does, counted for `place` (file:line).
    ///
    /// # Safety
    /// As `ResourceBarrier`: an open list and live resources.
    unsafe fn counted_barrier(&self, place: &'static str, barriers: &[D3D12_RESOURCE_BARRIER]);
}

impl Counted for ID3D12GraphicsCommandList {
    unsafe fn counted_barrier(&self, place: &'static str, barriers: &[D3D12_RESOURCE_BARRIER]) {
        if on() {
            note(self, place, barriers);
        }
        // SAFETY: as the caller promises.
        unsafe { self.ResourceBarrier(barriers) };
    }
}

fn note(list: &ID3D12GraphicsCommandList, place: &'static str, barriers: &[D3D12_RESOURCE_BARRIER]) {
    let mut p = Place { calls: 1, ..Place::default() };
    for b in barriers {
        match b.Type {
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => p.transitions += 1,
            D3D12_RESOURCE_BARRIER_TYPE_ALIASING => p.aliasing += 1,
            D3D12_RESOURCE_BARRIER_TYPE_UAV => {
                // SAFETY: the union's member for this type.
                let none = unsafe { b.Anonymous.UAV.pResource.is_none() };
                if none {
                    p.everything += 1;
                } else {
                    p.uav += 1;
                }
            }
            _ => {}
        }
    }
    if p.everything > 0 {
        AFTER_WAIT.set(list.as_raw() as usize);
    }
    let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
    let at = places.get_or_insert_with(HashMap::new).entry(short(place)).or_default();
    at.calls += p.calls;
    at.transitions += p.transitions;
    at.everything += p.everything;
    at.uav += p.uav;
    at.aliasing += p.aliasing;
}

/// The place without the crate's path.
fn short(place: &'static str) -> &'static str {
    let place = place.rsplit_once("victory-gpu/src/").map_or(place, |(_, rest)| rest);
    place.rsplit_once("victory-gpu\\src\\").map_or(place, |(_, rest)| rest)
}

/// One of the title's commands is recorded into `list`: drawing, or computing.
pub(crate) fn work(list: &HostList, computing: bool) {
    list.recorded.fetch_add(1, Ordering::Relaxed);
    if !on() {
        return;
    }
    let raw = list.list.as_raw() as usize;
    if AFTER_WAIT.get() == raw {
        AFTER_WAIT.set(0);
    }
    let kind = if computing { 2 } else { 1 };
    let last = list.work_kind.swap(kind, Ordering::Relaxed);
    if last != 0 && last != kind {
        SWITCHES[usize::from(!computing)].fetch_add(1, Ordering::Relaxed);
    }
}

/// Our clamp's dispatch has been recorded into `list`.
pub(crate) fn clamp_done(list: &HostList) {
    list.recorded.fetch_add(1, Ordering::Relaxed);
}

/// Our batched clamp begins in `list` (a dispatch of ours among the title's commands).
pub(crate) fn clamp(list: &HostList) {
    if !on() {
        return;
    }
    CLAMPS[0].fetch_add(1, Ordering::Relaxed);
    if AFTER_WAIT.get() == list.list.as_raw() as usize {
        CLAMPS[1].fetch_add(1, Ordering::Relaxed);
    }
    work(list, true);
}

/// The title's enhanced barrier calls by what they hold (see [`classify`]).
const CLASSES: usize = 8;
const CLASS_NAMES: [&str; CLASSES] = [
    "waiting for nothing (every barrier's sync before is none or its access before is no access)",
    "only textures changing layout, after no unordered writes",
    "only textures, after unordered writes or keeping their layout",
    "buffers or global, after unordered writes",
    "buffers or global, after copies or other writes",
    "buffers or global, after reads only",
    "mixed textures with buffers or global",
    "not readable as the PC's layout",
];
static CLASS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
/// Barriers in them, by kind: global, texture, buffer.
static KINDS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Calls whose barriers wait only on computing (sync before compute shading), and those that
/// split (begin or end a split barrier).
static COMPUTE_ONLY: AtomicU64 = AtomicU64::new(0);
static SPLIT: AtomicU64 = AtomicU64::new(0);

const SYNC_SPLIT: u32 = 0x8000_0000;
const SYNC_COMPUTE: u32 = 0x80;
const ACCESS_NO_ACCESS: u32 = 0x8000_0000;
const ACCESS_UNORDERED: u32 = 0x10;
/// Access bits that write: render target, unordered access, depth write, stream output,
/// copy destination, resolve destination, acceleration structure write.
const ACCESS_WRITES: u32 = 0x8 | 0x10 | 0x20 | 0x100 | 0x400 | 0x1000 | 0x8000;

/// One barrier of a group: sync before, access before, layouts (textures), kind.
struct One {
    kind: u32,
    sync_before: u32,
    access_before: u32,
    layouts: Option<(u32, u32)>,
}

/// Whether `[at, at + len)` is committed memory that can be read (no guard page, not
/// inaccessible): the title's groups are read only if so, whatever their layout turns out to be.
fn readable(at: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    if at == 0 || at >= 0x0000_8000_0000_0000 {
        return false;
    }
    let Some(end) = at.checked_add(len) else {
        return false;
    };
    let mut p = at;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT || info.Protect & (PAGE_GUARD | PAGE_NOACCESS) != 0 || info.Protect == 0 {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// Reads the title's `count` barrier groups at `groups`, laid out as the PC's
/// `D3D12_BARRIER_GROUP`s, if they look like them.
///
/// # Safety
/// `groups` is the title's array of `count` groups, as it passed it.
unsafe fn read_groups(count: u32, groups: *const u8) -> Option<Vec<One>> {
    if groups.is_null() || count == 0 || count > 16 || !readable(groups as usize, count as usize * 16) {
        return None;
    }
    let mut all = Vec::new();
    for g in 0..count as usize {
        // SAFETY: inside the title's array of groups (16 bytes each on the PC).
        let (kind, n, at) = unsafe {
            let base = groups.add(g * 16);
            (base.cast::<u32>().read_unaligned(), base.add(4).cast::<u32>().read_unaligned(), base.add(8).cast::<u64>().read_unaligned())
        };
        let size = match kind {
            0 => std::mem::size_of::<D3D12_GLOBAL_BARRIER>(),
            1 => std::mem::size_of::<D3D12_TEXTURE_BARRIER>(),
            2 => std::mem::size_of::<D3D12_BUFFER_BARRIER>(),
            _ => return None,
        };
        if n == 0 || n > 64 || !at.is_multiple_of(4) || !readable(at as usize, n as usize * size) {
            return None;
        }
        for b in 0..n as usize {
            // SAFETY: the group's array of `n` barriers of that kind; the first four words of
            // each are sync before and after, access before and after; a texture's layouts
            // follow.
            let words: [u32; 6] = unsafe {
                let base = (at as *const u8).add(b * size).cast::<u32>();
                std::array::from_fn(|i| if i < 4 || kind == 1 { base.add(i).read_unaligned() } else { 0 })
            };
            all.push(One {
                kind,
                sync_before: words[0],
                access_before: words[2],
                layouts: (kind == 1).then_some((words[4], words[5])),
            });
        }
    }
    Some(all)
}

/// The title's enhanced barrier call of `count` groups at `groups`, told apart by what it
/// holds (counted when barriers are counted).
///
/// # Safety
/// `groups` is the title's array of `count` groups, as it passed it.
pub(crate) unsafe fn classify(count: u32, groups: *const u8) {
    if !on() {
        return;
    }
    // SAFETY: as the caller promises.
    let Some(all) = (unsafe { read_groups(count, groups) }) else {
        CLASS[CLASSES - 1].fetch_add(1, Ordering::Relaxed);
        return;
    };
    for b in &all {
        KINDS[(b.kind as usize).min(2)].fetch_add(1, Ordering::Relaxed);
    }
    if all.iter().any(|b| b.sync_before & SYNC_SPLIT != 0) {
        SPLIT.fetch_add(1, Ordering::Relaxed);
    }
    if all.iter().all(|b| b.sync_before & !SYNC_SPLIT == SYNC_COMPUTE) {
        COMPUTE_ONLY.fetch_add(1, Ordering::Relaxed);
    }
    let nothing = |b: &One| b.sync_before & !SYNC_SPLIT == 0 || b.access_before == ACCESS_NO_ACCESS;
    let class = if all.iter().all(nothing) {
        0
    } else if all.iter().all(|b| b.kind == 1) {
        let moved = all.iter().all(|b| {
            nothing(b) || (b.layouts.is_some_and(|(before, after)| before != after) && b.access_before & ACCESS_UNORDERED == 0)
        });
        if moved { 1 } else { 2 }
    } else if all.iter().any(|b| b.kind == 1) {
        6
    } else if all.iter().any(|b| !nothing(b) && b.access_before & ACCESS_UNORDERED != 0) {
        3
    } else if all.iter().any(|b| !nothing(b) && b.access_before & ACCESS_WRITES != 0) {
        4
    } else {
        5
    };
    CLASS[class].fetch_add(1, Ordering::Relaxed);
}

/// For the frame-rate line: what was counted since the last one, per frame.
pub(crate) fn line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    if !on() {
        if skip_repeated() {
            skipped_line(frames);
        }
        return;
    }
    let places = PLACES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut sorted: Vec<(&&'static str, &Place)> = places.iter().collect();
    sorted.sort_by_key(|(_, p)| std::cmp::Reverse(p.calls));
    let total = places.values().fold(Place::default(), |mut a, p| {
        a.calls += p.calls;
        a.transitions += p.transitions;
        a.everything += p.everything;
        a.uav += p.uav;
        a.aliasing += p.aliasing;
        a
    });
    let n = |v: u64| v as f64 / frames;
    let switches = SWITCHES.each_ref().map(|s| s.swap(0, Ordering::Relaxed));
    let clamps = CLAMPS.each_ref().map(|s| s.swap(0, Ordering::Relaxed));
    let top: Vec<String> = sorted
        .iter()
        .take(24)
        .map(|(place, p)| {
            format!(
                "{place} {:.0} ({:.0} transitions, {:.0} waits for every write, {:.0} on a resource, {:.0} aliasing)",
                n(p.calls),
                n(p.transitions),
                n(p.everything),
                n(p.uav),
                n(p.aliasing)
            )
        })
        .collect();
    tracing::info!(
        "barriers we recorded per frame (VICTORY_BARRIER_COUNT): {:.0} calls holding {:.0} transitions, {:.0} waits for every shader write, {:.0} unordered access barriers on a resource, {:.0} aliasing; the title's lists switched {:.0} times to computing and {:.0} to drawing; our batched clamps {:.0}, {:.0} of them right after a wait for every shader write with no command of the title's between",
        n(total.calls),
        n(total.transitions),
        n(total.everything),
        n(total.uav),
        n(total.aliasing),
        n(switches[0]),
        n(switches[1]),
        n(clamps[0]),
        n(clamps[1]),
    );
    tracing::info!("barrier calls per frame by the place that records them: {}", top.join("; "));
    let classes = CLASS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let kinds = KINDS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let listed: Vec<String> = classes
        .iter()
        .zip(CLASS_NAMES)
        .map(|(&c, name)| format!("{name} {:.0}", n(c)))
        .collect();
    tracing::info!(
        "the title's enhanced barrier calls per frame, by what they hold: {} ({:.0} in all, holding {:.0} global, {:.0} texture and {:.0} buffer barriers; {:.0} waiting only on computing, {:.0} split)",
        listed.join(", "),
        n(classes.iter().sum()),
        n(kinds[0]),
        n(kinds[1]),
        n(kinds[2]),
        n(COMPUTE_ONLY.swap(0, Ordering::Relaxed)),
        n(SPLIT.swap(0, Ordering::Relaxed)),
    );
    skipped_line(frames);
}

/// For the frame-rate line: the waits that repeated the last since the last line, per frame.
fn skipped_line(frames: f64) {
    let n = |v: u64| v as f64 / frames;
    let skipped = SKIPPED.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    {
        tracing::info!(
            "waits for every shader write repeating the last with nothing recorded between, per frame ({} under VICTORY_SKIP_REPEATED_WAITS): {:.0} of the title's enhanced barriers, {:.0} of its other barriers, {:.0} batched clamps' first",
            if skip_repeated() { "left out" } else { "recorded; left out" },
            n(skipped[SKIPPED_GROUPS]),
            n(skipped[SKIPPED_BARRIERS]),
            n(skipped[SKIPPED_CLAMPS]),
        );
    }
}
