//! Measurement (`VICTORY_GPU_PROBE=N`, off by default): where the card's time goes inside
//! our lists. In one frame of every N, each host list whose recording begins then is
//! stamped by the card: a timestamp before and after each of the title's draws, dispatches
//! and indirect executions, around our batched clamps of indirect arguments, and at the
//! list's end; pipeline statistics around the title's commands (how many vertices, pixels,
//! threads and mesh groups their shaders ran); and the list of our own copies in front of a
//! submission (`card_steps`) from its start to its end. What they say is read once a list
//! has run (at its reset) and summed for the frame line: the card's time by kind of
//! command and by how long each took, the time between commands (our own work for the
//! next one, or the title's other calls), what a command whose shaders run nothing costs
//! (most of it what an execution costs by itself), and the programs that took longest.
//! Nothing else changes: the lists are as they were, with the stamps among their commands.
//!
//! A stamp is written when the card reaches it: the time between two is what the card did
//! between them, and what it went on doing of the commands before (the card may wait for
//! them before it writes the stamp). Stamped frames are slower than the others; the card's
//! own stamps around submissions (`VICTORY_CARD_SPANS=1`, [`super::spans`]) say by how much.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use super::{HostList, host};

/// Timestamps in the heap every list shares; a stamped frame's lists take them in chunks.
const STAMPS: u32 = 1 << 17;
/// Pipeline statistics in theirs.
const STATS: u32 = 1 << 15;
/// The places a list takes at a time.
const CHUNK: u32 = 512;
/// No pipeline statistics.
const NONE: u32 = u32::MAX;

/// What the card did between a stamp and the next.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum What {
    /// Nothing: two stamps one after the other.
    Stamp = 0,
    /// Whatever was recorded between two of the title's commands.
    Between,
    /// Our batched clamp of indirect arguments (`crate::indirect::batch`).
    Clamp,
    Draw,
    Indexed,
    Dispatch,
    Mesh,
    IndirectDraw,
    IndirectIndexed,
    IndirectDispatch,
    IndirectMesh,
    /// The whole of our list of copies in front of a submission.
    Ours,
    /// The list's last stamp.
    End,
}

const WHATS: usize = What::End as usize + 1;

const NAMES: [&str; WHATS] = [
    "stamps",
    "between",
    "clamps",
    "draws",
    "indexed draws",
    "dispatches",
    "mesh dispatches",
    "indirect draws",
    "indirect indexed draws",
    "indirect dispatches",
    "indirect mesh dispatches",
    "our copies",
    "end",
];

impl What {
    /// An indirect execution of `kind` (PC numbering: 0 draw, 1 indexed draw, 2 dispatch,
    /// 10 mesh dispatch).
    pub(crate) fn indirect(kind: u32) -> What {
        match kind {
            0 => What::IndirectDraw,
            1 => What::IndirectIndexed,
            2 => What::IndirectDispatch,
            _ => What::IndirectMesh,
        }
    }

    /// One of the title's commands.
    fn command(self) -> bool {
        (What::Draw as u8..=What::IndirectMesh as u8).contains(&(self as u8))
    }

    fn is_indirect(self) -> bool {
        (What::IndirectDraw as u8..=What::IndirectMesh as u8).contains(&(self as u8))
    }
}

/// One frame of every this many is stamped (0: none).
pub(crate) fn every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("VICTORY_GPU_PROBE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        if n > 0 {
            tracing::info!(every = n, "the card stamps the commands of one frame's lists in every {n} (VICTORY_GPU_PROBE)");
        }
        n
    })
}

/// The heaps and the read-back every list shares.
struct Shared {
    stamps: ID3D12QueryHeap,
    /// The statistics' heap, their kind, and whether they count mesh shader threads.
    stats: Option<(ID3D12QueryHeap, D3D12_QUERY_TYPE, bool)>,
    stat_bytes: usize,
    back: ID3D12Resource,
    /// The read-back's mapping: the stamps, then the statistics.
    data: usize,
    ticks_per_us: f64,
}

// SAFETY: free-threaded objects, and a mapping written by the card and read behind locks.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

fn shared() -> Option<&'static Shared> {
    static SHARED: OnceLock<Option<Shared>> = OnceLock::new();
    SHARED
        .get_or_init(|| match make() {
            Ok(s) => Some(s),
            Err(e) => {
                tracing::warn!(error = %e, "the card's stamps inside lists are off: their heaps could not be made");
                None
            }
        })
        .as_ref()
}

fn make() -> windows::core::Result<Shared> {
    let host = host().ok_or_else(windows::core::Error::empty)?;
    let device = &host.device;
    // SAFETY: plain object creation and queries; the mapping is of the buffer's size.
    unsafe {
        let mut stamps: Option<ID3D12QueryHeap> = None;
        device.CreateQueryHeap(
            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
            &mut stamps,
        )?;
        let stamps = stamps.ok_or_else(windows::core::Error::empty)?;
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS9::default();
        let mesh = device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS9,
                std::ptr::from_mut(&mut options).cast(),
                std::mem::size_of_val(&options) as u32,
            )
            .is_ok()
            && options.MeshShaderPipelineStatsSupported.as_bool();
        let (heap_type, query, stat_bytes) = if mesh {
            (
                D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1,
                D3D12_QUERY_TYPE_PIPELINE_STATISTICS1,
                std::mem::size_of::<D3D12_QUERY_DATA_PIPELINE_STATISTICS1>(),
            )
        } else {
            (
                D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
                D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
                std::mem::size_of::<D3D12_QUERY_DATA_PIPELINE_STATISTICS>(),
            )
        };
        let mut heap: Option<ID3D12QueryHeap> = None;
        let stats = match device
            .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: heap_type, Count: STATS, NodeMask: 0 }, &mut heap)
        {
            Ok(()) => heap.map(|h| (h, query, mesh)),
            Err(e) => {
                tracing::warn!(error = %e, "no pipeline statistics for the card's stamps");
                None
            }
        };
        let bytes = u64::from(STAMPS) * 8 + u64::from(STATS) * stat_bytes as u64;
        let back = host.read_back_buffer(bytes).ok_or_else(windows::core::Error::empty)?;
        let mut data = std::ptr::null_mut();
        back.Map(0, None, Some(&mut data))?;
        std::ptr::write_bytes(data.cast::<u8>(), 0, bytes as usize);
        let ticks_per_us = host.queue.GetTimestampFrequency()? as f64 / 1e6;
        tracing::info!(
            mesh_statistics = mesh,
            statistics = stats.is_some(),
            ticks_per_us,
            "the card's stamps inside lists are ready (VICTORY_GPU_PROBE)"
        );
        Ok(Shared { stamps, stats, stat_bytes, back, data: data as usize, ticks_per_us })
    }
}

/// The places of the stamped frame being recorded: taken from the start again at each.
struct Places {
    frame: u64,
    generation: u64,
    stamps: u32,
    stats: u32,
}

static PLACES: Mutex<Places> = Mutex::new(Places { frame: u64::MAX, generation: 0, stamps: 0, stats: 0 });

/// Frames stamped since the last frame-rate line.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// Begins a stamped frame's places if `frame` is a new one; its generation.
fn generation_for(frame: u64) -> u64 {
    let mut p = PLACES.lock().unwrap_or_else(|e| e.into_inner());
    if p.frame != frame {
        p.frame = frame;
        p.generation += 1;
        (p.stamps, p.stats) = (0, 0);
        FRAMES.fetch_add(1, Ordering::Relaxed);
    }
    p.generation
}

/// A chunk of places of the stamped frame of `generation`, stamps or statistics, cleared in
/// the read-back. `None` once they are all taken, or another frame is stamped now.
fn take(s: &Shared, generation: u64, statistics: bool) -> Option<u32> {
    let mut p = PLACES.lock().unwrap_or_else(|e| e.into_inner());
    if p.generation != generation {
        return None;
    }
    let (next, most) = if statistics { (&mut p.stats, STATS) } else { (&mut p.stamps, STAMPS) };
    if *next + CHUNK > most {
        return None;
    }
    let start = *next;
    *next += CHUNK;
    drop(p);
    let (at, bytes) = if statistics {
        (STAMPS as usize * 8 + start as usize * s.stat_bytes, CHUNK as usize * s.stat_bytes)
    } else {
        (start as usize * 8, CHUNK as usize * 8)
    };
    // SAFETY: inside the mapping; no list of this frame resolved there yet, and the card
    // wrote the last frame's there long ago.
    unsafe { std::ptr::write_bytes((s.data as *mut u8).add(at), 0, bytes) };
    Some(start)
}

/// What the card did between a stamp and the next.
#[derive(Clone, Copy)]
struct Seg {
    what: What,
    pipeline: usize,
    /// An indirect execution's most records.
    records: u32,
    /// Its pipeline statistics' place, or [`NONE`].
    stat: u32,
    /// For a gap between commands: the title's calls recorded in it.
    calls: u32,
}

impl Seg {
    fn of(what: What) -> Seg {
        Seg { what, pipeline: 0, records: 0, stat: NONE, calls: 0 }
    }
}

/// One recording's stamps.
#[derive(Default)]
pub(crate) struct Probe {
    generation: u64,
    frame: u64,
    /// The first place of each chunk taken, stamps and statistics, and how many used.
    stamp_chunks: Vec<u32>,
    stamped: u32,
    stat_chunks: Vec<u32>,
    statted: u32,
    /// One for each stamp written: what the card did from it to the next.
    segs: Vec<Seg>,
    /// A command between its stamps, and its statistics' place.
    open: Option<u32>,
    /// The list's title calls at the last stamp.
    calls: u64,
    full: bool,
    closed: bool,
}

impl Probe {
    fn stamp(&mut self, list: &ID3D12GraphicsCommandList, s: &Shared, seg: Seg) -> bool {
        if self.full || self.closed {
            return false;
        }
        if self.stamped == self.stamp_chunks.len() as u32 * CHUNK {
            match take(s, self.generation, false) {
                Some(start) => self.stamp_chunks.push(start),
                None => {
                    self.full = true;
                    return false;
                }
            }
        }
        let index = self.stamp_chunks[(self.stamped / CHUNK) as usize] + self.stamped % CHUNK;
        // SAFETY: an open list; our heap, and a place of this list's.
        unsafe { list.EndQuery(&s.stamps, D3D12_QUERY_TYPE_TIMESTAMP, index) };
        self.stamped += 1;
        self.segs.push(seg);
        true
    }

    fn take_stat(&mut self, s: &Shared) -> Option<u32> {
        s.stats.as_ref()?;
        if self.statted == self.stat_chunks.len() as u32 * CHUNK {
            self.stat_chunks.push(take(s, self.generation, true)?);
        }
        let index = self.stat_chunks[(self.statted / CHUNK) as usize] + self.statted % CHUNK;
        self.statted += 1;
        Some(index)
    }

    /// The gap that ends at the next stamp had the title's calls since the last, less `own`.
    fn gap_ends(&mut self, calls: u64, own: u64) {
        let inside = calls.saturating_sub(self.calls).saturating_sub(own);
        if let Some(last) = self.segs.last_mut()
            && last.what == What::Between
        {
            last.calls = inside.min(u64::from(u32::MAX)) as u32;
        }
        self.calls = calls;
    }

    /// The command between its stamps ends.
    fn command_ends(&mut self, list: &ID3D12GraphicsCommandList, s: &Shared, calls: u64) {
        let Some(stat) = self.open.take() else {
            return;
        };
        self.stamp(list, s, Seg::of(What::Between));
        if stat != NONE
            && let Some((heap, query, _)) = &s.stats
        {
            // SAFETY: an open list; the query this list began there.
            unsafe { list.EndQuery(heap, *query, stat) };
        }
        self.calls = calls;
    }
}

impl HostList {
    /// Whether this recording of the list is stamped: decided at its first command, by the
    /// frame then.
    fn probing(&self) -> bool {
        if every() == 0 {
            return false;
        }
        match self.probe_state.load(Ordering::Relaxed) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        let on = self.probe_begin(What::Between);
        self.probe_state.store(if on { 1 } else { 2 }, Ordering::Relaxed);
        on
    }

    /// Begins this recording's stamps if the frame is stamped: two stamps one after the
    /// other, then `what` from the third.
    fn probe_begin(&self, what: What) -> bool {
        let frame = crate::frame::current();
        if !frame.is_multiple_of(every()) {
            return false;
        }
        let Some(s) = shared() else {
            return false;
        };
        let generation = generation_for(frame);
        let mut p = self.probe.lock().unwrap_or_else(|e| e.into_inner());
        *p = Probe { generation, frame, calls: self.title_calls(), ..Probe::default() };
        let began = p.stamp(&self.list, s, Seg::of(What::Stamp))
            && p.stamp(&self.list, s, Seg::of(What::Stamp))
            && p.stamp(&self.list, s, Seg::of(what));
        if !began {
            *p = Probe::default();
        }
        began
    }

    /// A title call that may record into the list: the recording's stamps begin here if
    /// the frame is stamped and they have not begun yet.
    pub(crate) fn probe_starts(&self) {
        if every() > 0 {
            self.probing();
        }
    }

    /// Our list of copies in front of a submission begins: stamped whole if the frame is.
    pub(crate) fn probe_ours(&self) {
        if every() == 0 || self.probe_state.load(Ordering::Relaxed) != 0 {
            return;
        }
        let on = self.probe_begin(What::Ours);
        self.probe_state.store(if on { 1 } else { 2 }, Ordering::Relaxed);
    }

    /// The frame this recording is stamped in, if it is.
    pub(crate) fn probed_frame(&self) -> Option<u64> {
        if self.probe_state.load(Ordering::Relaxed) != 1 {
            return None;
        }
        Some(self.probe.lock().unwrap_or_else(|e| e.into_inner()).frame)
    }

    /// Just before one of the title's commands is recorded: `what` it is, its program (by
    /// address, with its name) and, for an indirect execution, its most records.
    pub(crate) fn probe_before(&self, what: What, pipeline: usize, name: &str, records: u32) {
        if !self.probing() {
            return;
        }
        let Some(s) = shared() else {
            return;
        };
        let calls = self.title_calls();
        let mut p = self.probe.lock().unwrap_or_else(|e| e.into_inner());
        if p.closed {
            return;
        }
        p.command_ends(&self.list, s, calls);
        // A direct command was counted as a title call before it got here.
        p.gap_ends(calls, u64::from(!what.is_indirect()));
        let stat = p.take_stat(s);
        if let (Some(index), Some((heap, query, _))) = (stat, &s.stats) {
            // SAFETY: an open list; a place of this list's, ended before it closes.
            unsafe { self.list.BeginQuery(heap, *query, index) };
        }
        p.stamp(&self.list, s, Seg { what, pipeline, records, stat: stat.unwrap_or(NONE), calls: 0 });
        p.open = Some(stat.unwrap_or(NONE));
        drop(p);
        if pipeline != 0 {
            let mut names = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner());
            names.get_or_insert_with(HashMap::new).entry(pipeline).or_insert_with(|| name.chars().take(48).collect());
        }
    }

    /// Just after the command [`HostList::probe_before`] was told of.
    pub(crate) fn probe_after(&self) {
        if self.probe_state.load(Ordering::Relaxed) != 1 {
            return;
        }
        let Some(s) = shared() else {
            return;
        };
        let calls = self.title_calls();
        self.probe.lock().unwrap_or_else(|e| e.into_inner()).command_ends(&self.list, s, calls);
    }

    /// Before (`begins`) and after our batched clamp of indirect arguments.
    pub(crate) fn probe_clamp(&self, begins: bool) {
        if !self.probing() {
            return;
        }
        let Some(s) = shared() else {
            return;
        };
        let calls = self.title_calls();
        let mut p = self.probe.lock().unwrap_or_else(|e| e.into_inner());
        p.command_ends(&self.list, s, calls);
        p.gap_ends(calls, 0);
        p.stamp(&self.list, s, Seg::of(if begins { What::Clamp } else { What::Between }));
    }

    /// The list closes: its last stamp, and every place it used resolved into the read-back.
    pub(crate) fn probe_close(&self) {
        if self.probe_state.load(Ordering::Relaxed) != 1 {
            return;
        }
        let Some(s) = shared() else {
            return;
        };
        let calls = self.title_calls();
        let mut p = self.probe.lock().unwrap_or_else(|e| e.into_inner());
        if p.closed {
            return;
        }
        p.command_ends(&self.list, s, calls);
        p.gap_ends(calls, 0);
        p.stamp(&self.list, s, Seg::of(What::End));
        // SAFETY: an open list; our heaps, places of this list's (statistics begun and
        // ended in it), resolved where the read-back keeps them.
        unsafe {
            for (i, &start) in p.stamp_chunks.iter().enumerate() {
                let used = p.stamped.saturating_sub(i as u32 * CHUNK).min(CHUNK);
                if used > 0 {
                    self.list.ResolveQueryData(&s.stamps, D3D12_QUERY_TYPE_TIMESTAMP, start, used, &s.back, u64::from(start) * 8);
                }
            }
            if let Some((heap, query, _)) = &s.stats {
                for (i, &start) in p.stat_chunks.iter().enumerate() {
                    let used = p.statted.saturating_sub(i as u32 * CHUNK).min(CHUNK);
                    if used > 0 {
                        let at = u64::from(STAMPS) * 8 + u64::from(start) * s.stat_bytes as u64;
                        self.list.ResolveQueryData(heap, *query, start, used, &s.back, at);
                    }
                }
            }
        }
        p.closed = true;
    }

    /// The list is reset (every submission of it has run): what its stamps say is summed.
    pub(crate) fn probe_harvest(&self) {
        if self.probe_state.swap(0, Ordering::Relaxed) != 1 {
            return;
        }
        let p = std::mem::take(&mut *self.probe.lock().unwrap_or_else(|e| e.into_inner()));
        let Some(s) = shared() else {
            return;
        };
        let current = PLACES.lock().unwrap_or_else(|e| e.into_inner()).generation;
        let mut totals = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
        let t = totals.get_or_insert_with(Totals::default);
        if !p.closed || p.generation != current {
            t.lost += 1;
            return;
        }
        // SAFETY: inside the mapping; the card resolved these places when the list ran.
        let stamps: Vec<u64> = (0..p.stamped)
            .map(|k| {
                let index = p.stamp_chunks[(k / CHUNK) as usize] + k % CHUNK;
                unsafe { (s.data as *const u64).add(index as usize).read_volatile() }
            })
            .collect();
        if stamps.len() < 2 || stamps.contains(&0) {
            t.lost += 1;
            return;
        }
        t.add(&p, &stamps, s);
    }
}

/// The programs' names by address, as the stamped commands said them.
static PROGRAMS: Mutex<Option<HashMap<usize, String>>> = Mutex::new(None);

/// The work a command's shaders did, by its pipeline statistics.
#[derive(Default, Clone, Copy)]
struct Work {
    vertices: u64,
    pixels: u64,
    threads: u64,
    mesh: u64,
    amplification: u64,
}

impl Work {
    fn add(&mut self, w: Work) {
        self.vertices += w.vertices;
        self.pixels += w.pixels;
        self.threads += w.threads;
        self.mesh += w.mesh;
        self.amplification += w.amplification;
    }

    fn none(&self) -> bool {
        self.vertices + self.pixels + self.threads + self.mesh + self.amplification == 0
    }
}

#[derive(Default, Clone, Copy)]
struct Sum {
    count: u64,
    ticks: u64,
}

impl Sum {
    fn add(&mut self, ticks: u64) {
        self.count += 1;
        self.ticks += ticks;
    }
}

/// How long one took, in microseconds: below each of these, and the rest.
const BOUNDS: [f64; 6] = [2.0, 8.0, 32.0, 128.0, 512.0, 2048.0];

fn bucket(us: f64) -> usize {
    BOUNDS.iter().position(|&b| us < b).unwrap_or(BOUNDS.len())
}

#[derive(Default)]
struct Program {
    sum: Sum,
    work: Work,
}

#[derive(Default)]
struct Totals {
    lists: u64,
    ours: Sum,
    lost: u64,
    full: u64,
    /// First stamp to last, of the title's lists.
    list_ticks: u64,
    kinds: [Sum; WHATS],
    /// The title's commands that ran no shader, all and indirect ones.
    empty: [Sum; 2],
    work: Work,
    /// Mesh dispatches whose statistics count no mesh threads (none were counted).
    counted: u64,
    commands: [Sum; BOUNDS.len() + 1],
    gaps: [Sum; BOUNDS.len() + 1],
    /// Indirect executions of more than one record.
    multi: Sum,
    /// Gaps with title calls in them, and the calls.
    titled: Sum,
    calls: u64,
    least_stamp: u64,
    programs: HashMap<usize, Program>,
    ticks_per_us: f64,
}

impl Totals {
    fn add(&mut self, p: &Probe, stamps: &[u64], s: &Shared) {
        self.ticks_per_us = s.ticks_per_us;
        if p.full {
            self.full += 1;
        }
        let first_what = p.segs.get(2).map(|seg| seg.what);
        let whole = stamps[stamps.len() - 1].saturating_sub(stamps[2.min(stamps.len() - 1)]);
        if first_what == Some(What::Ours) {
            self.ours.add(whole);
        } else {
            self.lists += 1;
            self.list_ticks += whole;
        }
        let mesh_counted = s.stats.as_ref().is_some_and(|(_, _, mesh)| *mesh);
        for (k, seg) in p.segs.iter().enumerate().take(stamps.len() - 1) {
            let (from, to) = (stamps[k], stamps[k + 1]);
            if to < from {
                continue;
            }
            let ticks = to - from;
            let us = ticks as f64 / s.ticks_per_us;
            self.kinds[seg.what as usize].add(ticks);
            match seg.what {
                What::Stamp => {
                    if self.least_stamp == 0 || ticks < self.least_stamp {
                        self.least_stamp = ticks;
                    }
                }
                What::Between => {
                    self.gaps[bucket(us)].add(ticks);
                    if seg.calls > 0 {
                        self.titled.add(ticks);
                        self.calls += u64::from(seg.calls);
                    }
                }
                w if w.command() => {
                    self.commands[bucket(us)].add(ticks);
                    let work = (seg.stat != NONE).then(|| stat(s, seg.stat)).flatten();
                    if w.is_indirect() && seg.records > 1 {
                        self.multi.add(ticks);
                    }
                    let program = self.programs.entry(seg.pipeline).or_default();
                    program.sum.add(ticks);
                    if let Some(work) = work {
                        self.work.add(work);
                        program.work.add(work);
                        let mesh = matches!(w, What::Mesh | What::IndirectMesh);
                        if mesh && !mesh_counted {
                            self.counted += 1;
                        } else if work.none() {
                            self.empty[0].add(ticks);
                            if w.is_indirect() {
                                self.empty[1].add(ticks);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// The work in the pipeline statistics at `index`.
fn stat(s: &Shared, index: u32) -> Option<Work> {
    let at = STAMPS as usize * 8 + index as usize * s.stat_bytes;
    // SAFETY: inside the mapping; the card resolved this place when the list ran. Both kinds
    // of statistics begin with the same eleven counts.
    unsafe {
        let base = (s.data as *const u8).add(at);
        let plain = base.cast::<D3D12_QUERY_DATA_PIPELINE_STATISTICS>().read_unaligned();
        let (amplification, mesh) = if s.stat_bytes >= std::mem::size_of::<D3D12_QUERY_DATA_PIPELINE_STATISTICS1>() {
            let full = base.cast::<D3D12_QUERY_DATA_PIPELINE_STATISTICS1>().read_unaligned();
            (full.ASInvocations, full.MSInvocations)
        } else {
            (0, 0)
        };
        Some(Work {
            vertices: plain.VSInvocations,
            pixels: plain.PSInvocations,
            threads: plain.CSInvocations,
            mesh,
            amplification,
        })
    }
}

static TOTALS: Mutex<Option<Totals>> = Mutex::new(None);

/// For the frame-rate line: what the stamps read since the last one say, per stamped frame.
pub(crate) fn line() {
    if every() == 0 {
        return;
    }
    let frames = FRAMES.swap(0, Ordering::Relaxed);
    let t = TOTALS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    if t.lists == 0 || t.ticks_per_us <= 0.0 {
        if frames > 0 {
            tracing::info!("the card's stamps inside lists: {frames} frames stamped, {} lists read, {} lost", t.lists, t.lost);
        }
        return;
    }
    let per = frames.max(1) as f64;
    let ms = |ticks: u64| ticks as f64 / t.ticks_per_us / 1000.0 / per;
    let n = |count: u64| count as f64 / per;
    let each = |sum: &Sum| if sum.count == 0 { 0.0 } else { sum.ticks as f64 / t.ticks_per_us / sum.count as f64 };
    let kinds: Vec<String> = (What::Draw as usize..=What::IndirectMesh as usize)
        .filter(|&k| t.kinds[k].count > 0)
        .map(|k| {
            let sum = &t.kinds[k];
            format!("{} {:.1} ms in {:.0} ({:.1} us each)", NAMES[k], ms(sum.ticks), n(sum.count), each(sum))
        })
        .collect();
    let commands = (What::Draw as usize..=What::IndirectMesh as usize).fold(Sum::default(), |mut a, k| {
        a.count += t.kinds[k].count;
        a.ticks += t.kinds[k].ticks;
        a
    });
    let between = t.kinds[What::Between as usize];
    let alone = Sum { count: between.count - t.titled.count, ticks: between.ticks - t.titled.ticks };
    let clamps = t.kinds[What::Clamp as usize];
    let stamp = t.kinds[What::Stamp as usize];
    tracing::info!(
        "the card's time inside stamped lists (VICTORY_GPU_PROBE={}), per stamped frame ({frames} frames, {:.0} lists, {} lost, {} cut short): {:.1} ms from a list's first stamp to its last; the title's commands {:.1} ms in {:.0}: {}; of the indirect executions, those of more than one record {:.1} ms in {:.0}; between them {:.1} ms in {:.0} gaps: with nothing of the title's but its next command {:.1} ms in {:.0}, with the title's other calls {:.1} ms in {:.0} ({:.0} calls); our batched clamps {:.1} ms in {:.0}; our lists of copies in front of submissions {:.1} ms in {:.0}; two stamps one after the other {:.2} us apart (least {:.2})",
        every(),
        n(t.lists),
        t.lost,
        t.full,
        ms(t.list_ticks),
        ms(commands.ticks),
        n(commands.count),
        kinds.join(", "),
        ms(t.multi.ticks),
        n(t.multi.count),
        ms(between.ticks),
        n(between.count),
        ms(alone.ticks),
        n(alone.count),
        ms(t.titled.ticks),
        n(t.titled.count),
        n(t.calls),
        ms(clamps.ticks),
        n(clamps.count),
        ms(t.ours.ticks),
        n(t.ours.count),
        each(&stamp),
        t.least_stamp as f64 / t.ticks_per_us,
    );
    let spread = |sums: &[Sum]| -> String {
        sums.iter()
            .enumerate()
            .map(|(i, sum)| {
                let label = match i {
                    0 => format!("under {} us", BOUNDS[0]),
                    i if i == BOUNDS.len() => format!("{} us or more", BOUNDS[i - 1]),
                    i => format!("{}-{} us", BOUNDS[i - 1], BOUNDS[i]),
                };
                format!("{label} {:.0} ({:.1} ms)", n(sum.count), ms(sum.ticks))
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    tracing::info!(
        "the title's commands by how long each took on the card, per stamped frame: {}; the gaps between them likewise: {}",
        spread(&t.commands),
        spread(&t.gaps)
    );
    let mesh_note = if t.counted > 0 { format!(" ({:.0} mesh dispatches not counted: no mesh statistics)", n(t.counted)) } else { String::new() };
    tracing::info!(
        "the title's commands whose shaders ran nothing (pipeline statistics), per stamped frame: {:.0} of {:.0}, {:.1} us each, {:.1} ms in all; of them indirect executions {:.0}, {:.1} us each{mesh_note}; the shaders' work per stamped frame: {:.2} M vertices, {:.2} M pixels, {:.2} M compute threads, {:.2} M mesh threads, {:.2} M amplification threads",
        n(t.empty[0].count),
        n(commands.count),
        each(&t.empty[0]),
        ms(t.empty[0].ticks),
        n(t.empty[1].count),
        each(&t.empty[1]),
        t.work.vertices as f64 / 1e6 / per,
        t.work.pixels as f64 / 1e6 / per,
        t.work.threads as f64 / 1e6 / per,
        t.work.mesh as f64 / 1e6 / per,
        t.work.amplification as f64 / 1e6 / per,
    );
    let mut programs: Vec<(&usize, &Program)> = t.programs.iter().collect();
    programs.sort_by_key(|p| std::cmp::Reverse(p.1.sum.ticks));
    let names = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner());
    let top: Vec<String> = programs
        .iter()
        .take(15)
        .map(|(address, p)| {
            let name = names.as_ref().and_then(|m| m.get(address)).map_or("?", String::as_str);
            let w = p.work;
            format!(
                "{name} {:.2} ms in {:.0} ({:.1} us each; {:.0}k vertices, {:.0}k pixels, {:.0}k threads, {:.0}k mesh)",
                ms(p.sum.ticks),
                n(p.sum.count),
                each(&p.sum),
                w.vertices as f64 / 1e3 / per,
                w.pixels as f64 / 1e3 / per,
                w.threads as f64 / 1e3 / per,
                w.mesh as f64 / 1e3 / per,
            )
        })
        .collect();
    tracing::info!(
        "the programs that took the card longest, per stamped frame ({} programs in all): {}",
        t.programs.len(),
        top.join("; ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_fall_in_their_buckets() {
        assert_eq!(bucket(0.5), 0);
        assert_eq!(bucket(2.0), 1);
        assert_eq!(bucket(100.0), 3);
        assert_eq!(bucket(5000.0), BOUNDS.len());
    }

    #[test]
    fn kinds_are_told_apart() {
        assert_eq!(What::indirect(0), What::IndirectDraw);
        assert_eq!(What::indirect(10), What::IndirectMesh);
        assert!(What::IndirectMesh.command() && What::IndirectMesh.is_indirect());
        assert!(What::Draw.command() && !What::Draw.is_indirect());
        assert!(!What::Between.command() && !What::Ours.command() && !What::End.command());
        assert_eq!(NAMES.len(), WHATS);
    }
}
