//! Minimal, dependency-free command-line parsing.

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

/// A command-line error (unknown flag, missing or malformed value).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArgsError(pub String);

impl fmt::Display for ArgsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ArgsError {}

/// The remaining command-line arguments, consumed flag by flag.
///
/// Flags take their value either as the next argument (`--frames 120`) or
/// inline (`--frames=120`). [`Args::finish`] rejects whatever is left.
#[derive(Clone, Debug, Default)]
pub struct Args {
    items: Vec<String>,
}

impl Args {
    /// The process arguments (without the program name).
    pub fn from_env() -> Self {
        Self::new(std::env::args().skip(1))
    }

    /// Arguments from any list of strings.
    pub fn new<I, S>(items: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            items: items.into_iter().map(Into::into).collect(),
        }
    }

    /// Removes every occurrence of the boolean flag `name`; returns whether
    /// it was present.
    pub fn flag(&mut self, name: &str) -> bool {
        let before = self.items.len();
        self.items.retain(|item| item != name);
        self.items.len() != before
    }

    /// Removes `name` and its value and parses the value. The last
    /// occurrence wins.
    pub fn value<T>(&mut self, name: &str) -> Result<Option<T>, ArgsError>
    where
        T: FromStr,
        T::Err: fmt::Display,
    {
        let mut raw = None;
        let prefix = format!("{name}=");
        let mut i = 0;
        while i < self.items.len() {
            if self.items[i] == name {
                if i + 1 >= self.items.len() {
                    return Err(ArgsError(format!("{name} needs a value")));
                }
                raw = Some(self.items.remove(i + 1));
                self.items.remove(i);
            } else if let Some(value) = self.items[i].strip_prefix(&prefix) {
                raw = Some(value.to_owned());
                self.items.remove(i);
            } else {
                i += 1;
            }
        }
        raw.map(|raw| {
            raw.parse::<T>()
                .map_err(|e| ArgsError(format!("invalid value {raw:?} for {name}: {e}")))
        })
        .transpose()
    }

    /// Fails if any argument was not consumed.
    pub fn finish(self) -> Result<(), ArgsError> {
        match self.items.first() {
            None => Ok(()),
            Some(item) => Err(ArgsError(format!("unexpected argument {item:?}"))),
        }
    }
}

/// A pixel size written as `WIDTHxHEIGHT` (e.g. `960x640`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    /// Width in pixels (> 0).
    pub width: u32,
    /// Height in pixels (> 0).
    pub height: u32,
}

impl Size {
    /// A size.
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
}

impl FromStr for Size {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (w, h) = s
            .split_once(['x', 'X'])
            .ok_or_else(|| "expected WIDTHxHEIGHT".to_owned())?;
        let parse = |v: &str| {
            v.trim()
                .parse::<u32>()
                .ok()
                .filter(|n| (1..=16_384).contains(n))
                .ok_or_else(|| format!("{v:?} is not a size in 1..=16384"))
        };
        Ok(Self::new(parse(w)?, parse(h)?))
    }
}

impl fmt::Display for Size {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}", self.width, self.height)
    }
}

/// The flags shared by every windowed example.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Options {
    /// `--frames N`: present N frames in a real window, print a summary
    /// line and exit (frames are requested every tick, whatever the
    /// render mode).
    pub frames: Option<u64>,
    /// `--screenshot PATH`: render the scene headlessly to a PNG and exit.
    pub screenshot: Option<PathBuf>,
    /// `--size WxH`: window size in logical pixels, or the screenshot size
    /// in pixels.
    pub size: Option<Size>,
    /// `--time SECONDS`: scene time used for `--screenshot`.
    pub time: Option<f32>,
    /// `--stats`: print engine statistics once per second.
    pub stats: bool,
    /// `--idle-check`: run the scripted on-demand check (see
    /// [`IdleCheck`](crate::IdleCheck)); with `--frames N`, N is the number
    /// of idle ticks per phase.
    pub idle_check: bool,
    /// `--model PATH`: a glTF model (mesh-viewer, `gltf` feature).
    pub model: Option<PathBuf>,
    /// `--help` / `-h`.
    pub help: bool,
}

impl Options {
    /// Usage text for the shared flags.
    pub const USAGE: &'static str = "\
Options:
  --frames N           present N frames in a window, print a summary line, exit
  --screenshot PATH    render headlessly to a PNG and exit (no window)
  --size WxH           window size (logical pixels) or screenshot size (pixels)
  --time SECONDS       scene time used for --screenshot
  --stats              print engine statistics once per second
  --idle-check         scripted on-demand check (on-demand-rendering)
  --model PATH         glTF model to view (mesh-viewer, `gltf` feature)
  -h, --help           show this help";

    /// Consumes the shared flags from `args`.
    pub fn parse(args: &mut Args) -> Result<Self, ArgsError> {
        Ok(Self {
            help: args.flag("--help") | args.flag("-h"),
            frames: args.value("--frames")?,
            screenshot: args.value("--screenshot")?,
            size: args.value("--size")?,
            time: args.value("--time")?,
            stats: args.flag("--stats"),
            idle_check: args.flag("--idle-check"),
            model: args.value("--model")?,
        })
    }

    /// Parses the process arguments, rejecting unknown flags.
    pub fn from_env() -> Result<Self, ArgsError> {
        let mut args = Args::from_env();
        let options = Self::parse(&mut args)?;
        args.finish()?;
        Ok(options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_flags_and_values() {
        let mut args = Args::new([
            "--frames",
            "120",
            "--size=960x640",
            "--idle-check",
            "--screenshot",
            "out/a.png",
        ]);
        let options = Options::parse(&mut args).unwrap();
        args.finish().unwrap();
        assert_eq!(options.frames, Some(120));
        assert_eq!(options.size, Some(Size::new(960, 640)));
        assert!(options.idle_check);
        assert!(!options.stats);
        assert_eq!(options.screenshot, Some(PathBuf::from("out/a.png")));
    }

    #[test]
    fn rejects_bad_input() {
        let mut args = Args::new(["--frames", "many"]);
        assert!(Options::parse(&mut args).is_err());
        let mut args = Args::new(["--frames"]);
        assert!(Options::parse(&mut args).is_err());
        let mut args = Args::new(["--bogus"]);
        Options::parse(&mut args).unwrap();
        assert!(args.finish().is_err());
        assert!("0x10".parse::<Size>().is_err());
        assert!("10".parse::<Size>().is_err());
        assert_eq!("4X3".parse::<Size>(), Ok(Size::new(4, 3)));
    }
}
