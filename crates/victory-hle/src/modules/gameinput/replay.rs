//! Input recorded and played back, for runs that can be repeated: the same route through the
//! same place, build after build.
//!
//! `VICTORY_INPUT_RECORD=<file>` writes every change of what the host's input gives the title
//! (gamepads, keys held, the mouse as the stand-in pad's stick) with the frame it came at.
//! `VICTORY_INPUT_PLAY=<file>` gives the title what such a file says instead of the host's
//! input, frame by frame, and ends the run some frames after its last change
//! (`VICTORY_INPUT_PLAY_TAIL=<frames>`, 150 when unset).
//!
//! Frames are counted from the world's beginning (`victory_gpu::world_frame`: the first of a
//! run of frames that draw a world, not a loading screen or a menu), so a route plays the same
//! however long the loading took. What comes before it (a menu passed with a button) is
//! counted from the process's first frame.
//!
//! The title advances its world by a fixed step a frame, so the same input by frame takes
//! the same route; what the title draws from its own clock or its own random numbers may
//! still differ from run to run.

use std::io::{BufRead, Write};
use std::sync::Mutex;

use super::{KeyState, Mouse, PADS, PadState};

/// What the host's input gave the title at one poll.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Snapshot {
    pub(super) pads: [Option<PadState>; PADS],
    pub(super) keys: Vec<KeyState>,
    pub(super) mouse: Mouse,
}

/// When a recorded change came: a frame of the process before the world began, or a frame
/// since it began.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum At {
    Start(u64),
    World(u64),
}

fn now() -> At {
    match victory_gpu::world_frame() {
        Some(frame) => At::World(frame),
        None => At::Start(victory_gpu::frames_begun()),
    }
}

struct Recording {
    out: std::io::LineWriter<std::fs::File>,
    last: Option<Snapshot>,
}

struct Playing {
    changes: Vec<(At, Snapshot)>,
    tail: u64,
    ended: bool,
}

enum Mode {
    Off,
    Record(Recording),
    Play(Playing),
}

fn mode() -> &'static Mutex<Mode> {
    static MODE: std::sync::OnceLock<Mutex<Mode>> = std::sync::OnceLock::new();
    MODE.get_or_init(|| Mutex::new(start()))
}

fn start() -> Mode {
    if let Some(path) = std::env::var_os("VICTORY_INPUT_PLAY").filter(|p| !p.is_empty()) {
        match load(std::path::Path::new(&path)) {
            Ok(changes) => {
                let tail = std::env::var("VICTORY_INPUT_PLAY_TAIL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(150);
                tracing::info!(file = ?path, changes = changes.len(), tail, "input played back from a recording (VICTORY_INPUT_PLAY)");
                return Mode::Play(Playing { changes, tail, ended: false });
            }
            Err(e) => tracing::warn!(file = ?path, error = %e, "the input recording could not be read: the host's input is used"),
        }
    }
    if let Some(path) = std::env::var_os("VICTORY_INPUT_RECORD").filter(|p| !p.is_empty()) {
        match std::fs::File::create(&path) {
            Ok(file) => {
                let mut out = std::io::LineWriter::new(file);
                let _ = writeln!(out, "# foxycat input v1: <a|w> <frame> P <pad x4: - or buttons,lt,rt,lx,ly,rx,ry> K <n> <scan:char:vk:dead>... M <n> <buttons>... <x> <y>");
                tracing::info!(file = ?path, "input recorded (VICTORY_INPUT_RECORD)");
                return Mode::Record(Recording { out, last: None });
            }
            Err(e) => tracing::warn!(file = ?path, error = %e, "the input recording could not be made"),
        }
    }
    Mode::Off
}

/// What the title is given for the host's input `now`: the host's, recorded as it goes, or a
/// recording's.
pub(super) fn through(host: Snapshot) -> Snapshot {
    let mut mode = mode().lock().unwrap_or_else(|e| e.into_inner());
    match &mut *mode {
        Mode::Off => host,
        Mode::Record(r) => {
            if r.last.as_ref() != Some(&host) {
                let _ = writeln!(r.out, "{}", line(now(), &host));
                r.last = Some(host.clone());
            }
            host
        }
        Mode::Play(p) => p.at(now()),
    }
}

impl Playing {
    fn at(&mut self, now: At) -> Snapshot {
        let found = self.changes.iter().rev().find(|(at, _)| *at <= now).map(|(_, s)| s.clone()).unwrap_or_default();
        if let (At::World(frame), Some(&(At::World(last), _))) = (now, self.changes.last())
            && frame > last + self.tail
            && !self.ended
        {
            self.ended = true;
            tracing::info!(frame, last, "input playback ended: the run ends (VICTORY_INPUT_PLAY)");
            std::thread::spawn(|| {
                // A moment for the log's last lines.
                std::thread::sleep(std::time::Duration::from_millis(500));
                std::process::exit(0);
            });
        }
        found
    }
}

fn line(at: At, s: &Snapshot) -> String {
    let mut out = match at {
        At::Start(f) => format!("a {f} P"),
        At::World(f) => format!("w {f} P"),
    };
    for pad in &s.pads {
        match pad {
            None => out.push_str(" -"),
            Some(p) => out.push_str(&format!(
                " {:#x},{},{},{},{},{},{}",
                p.buttons, p.left_trigger, p.right_trigger, p.left_x, p.left_y, p.right_x, p.right_y
            )),
        }
    }
    out.push_str(&format!(" K {}", s.keys.len()));
    for k in &s.keys {
        out.push_str(&format!(" {}:{}:{}:{}", k.scan_code, k.code_point, k.virtual_key, u8::from(k.dead_key)));
    }
    out.push_str(&format!(" M {}", s.mouse.buttons.len()));
    for b in &s.mouse.buttons {
        out.push_str(&format!(" {b}"));
    }
    out.push_str(&format!(" {} {}", s.mouse.x, s.mouse.y));
    out
}

fn load(path: &std::path::Path) -> std::io::Result<Vec<(At, Snapshot)>> {
    let bad = |n: usize| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("line {n} is not an input change"));
    let mut changes = Vec::new();
    for (n, text) in std::io::BufReader::new(std::fs::File::open(path)?).lines().enumerate() {
        let text = text?;
        if text.starts_with('#') || text.trim().is_empty() {
            continue;
        }
        changes.push(parse(&text).ok_or_else(|| bad(n + 1))?);
    }
    Ok(changes)
}

fn parse(text: &str) -> Option<(At, Snapshot)> {
    let mut t = text.split_whitespace();
    let kind = t.next()?;
    let frame: u64 = t.next()?.parse().ok()?;
    let at = match kind {
        "a" => At::Start(frame),
        "w" => At::World(frame),
        _ => return None,
    };
    (t.next()? == "P").then_some(())?;
    let mut s = Snapshot::default();
    for pad in &mut s.pads {
        let field = t.next()?;
        if field == "-" {
            continue;
        }
        let mut v = field.split(',');
        let buttons = u32::from_str_radix(v.next()?.trim_start_matches("0x"), 16).ok()?;
        let mut f = || v.next().and_then(|x| x.parse::<f32>().ok());
        *pad = Some(PadState {
            buttons,
            left_trigger: f()?,
            right_trigger: f()?,
            left_x: f()?,
            left_y: f()?,
            right_x: f()?,
            right_y: f()?,
        });
    }
    (t.next()? == "K").then_some(())?;
    let keys: usize = t.next()?.parse().ok()?;
    for _ in 0..keys {
        let mut v = t.next()?.split(':');
        s.keys.push(KeyState {
            scan_code: v.next()?.parse().ok()?,
            code_point: v.next()?.parse().ok()?,
            virtual_key: v.next()?.parse().ok()?,
            dead_key: v.next()? == "1",
        });
    }
    (t.next()? == "M").then_some(())?;
    let buttons: usize = t.next()?.parse().ok()?;
    for _ in 0..buttons {
        s.mouse.buttons.push(t.next()?.parse().ok()?);
    }
    s.mouse.x = t.next()?.parse().ok()?;
    s.mouse.y = t.next()?.parse().ok()?;
    Some((at, s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_is_read_back_as_it_was_written() {
        let mut s = Snapshot::default();
        s.pads[0] = Some(PadState { buttons: 0x1010, left_trigger: 0.5, right_trigger: 1.0, left_x: -0.25, left_y: 0.75, right_x: 0.1, right_y: -1.0 });
        s.keys.push(KeyState { scan_code: 0x11, code_point: 119, virtual_key: b'W', dead_key: false });
        s.mouse = Mouse { buttons: vec![1, 2], x: 0.3, y: -0.6 };
        for at in [At::Start(12), At::World(3456)] {
            assert_eq!(parse(&line(at, &s)), Some((at, s.clone())));
        }
        assert_eq!(parse(&line(At::World(0), &Snapshot::default())), Some((At::World(0), Snapshot::default())));
        assert_eq!(parse("x 1 P - - - - K 0 M 0 0 0"), None);
    }

    #[test]
    fn playback_gives_the_last_change_at_or_before_the_frame() {
        let pad = |b: u32| {
            let mut s = Snapshot::default();
            s.pads[0] = Some(PadState { buttons: b, ..Default::default() });
            s
        };
        let mut p = Playing { changes: vec![(At::Start(5), pad(1)), (At::World(0), pad(2)), (At::World(10), pad(3))], tail: 1000, ended: false };
        assert_eq!(p.at(At::Start(1)), Snapshot::default());
        assert_eq!(p.at(At::Start(7)), pad(1));
        assert_eq!(p.at(At::World(4)), pad(2));
        assert_eq!(p.at(At::World(10)), pad(3));
        assert_eq!(p.at(At::World(500)), pad(3));
    }
}
