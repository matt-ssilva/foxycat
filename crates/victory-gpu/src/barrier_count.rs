//! Measurement (`VICTORY_BARRIER_COUNT=1`, off by default): every resource barrier we record,
//! counted by the place in our code that records it, and the title's lists' switches between
//! drawing and computing. On this card each barrier call that waits for earlier work makes
//! the card's front end wait for its work to drain, and so does each switch between drawing
//! and computing in one queue: what the counts per frame say is where those waits come from.
//! Every `ResourceBarrier` of ours goes through [`Counted::counted_barrier`], which records it
//! as before.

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

/// For the frame-rate line: what was counted since the last one, per frame.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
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
}
