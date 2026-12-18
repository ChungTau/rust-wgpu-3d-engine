use std::{collections::HashSet, ffi::OsString, path::PathBuf};

use engine_render::streaming::manifest::TextureRole;
use engine_render::streaming::{codec::TextureFormat, ktx2};

use crate::contract::{ColorSpace, Fault, Options, Outcome, Quality, Target};
use crate::fail;

pub(crate) const HELP: &str = "texture-compiler compile INPUT --out DIR [--target apple,bc,etc2|raw] [--quality preview|balanced|high]
    [--fallback raw] [--max-edge N] [--projected-edge N] [--far] [--resident-bytes N]
    [--tail-bytes N] [--allow-vk ID,...] [--force-vk ID]
    standalone: --role ROLE [--color-space auto|srgb|display-p3|linear]
    [--cutoff F] [--alpha-factor F] [--height-scale F] [--height-error F]
texture-compiler fixture --size tiny|medium|large --out DIR
texture-compiler inspect PACK [--verify]";

pub(crate) enum Command {
    Help,
    Compile(Compile),
    Fixture { out: PathBuf, size: FixtureSize },
    Inspect { pack: PathBuf, verify: bool },
}

pub(crate) struct Compile {
    pub input: PathBuf,
    pub out: PathBuf,
    pub standalone: Option<Standalone>,
    pub options: Options,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Standalone {
    pub role: TextureRole,
    pub color: ColorSpace,
    pub cutoff: Option<f32>,
    pub alpha_factor: f32,
}

#[derive(Clone, Copy)]
pub(crate) enum FixtureSize {
    Tiny,
    Medium,
    Large,
}

impl FixtureSize {
    pub fn extent(self) -> [u32; 2] {
        match self {
            Self::Tiny => [30, 18],
            Self::Medium => [240, 120],
            Self::Large => [480, 240],
        }
    }
}

pub(crate) fn parse(args: impl IntoIterator<Item = OsString>) -> Outcome<Command> {
    let mut args = args.into_iter();
    let command = args.next().ok_or_else(|| fail(Fault::Usage, HELP))?;
    match command.to_str() {
        Some("help" | "--help" | "-h") if args.next().is_none() => Ok(Command::Help),
        Some("compile") => compile(args),
        Some("fixture") => fixture(args),
        Some("inspect") => {
            let pack = path(args.next(), "PACK")?;
            let verify = match args.next() {
                None => false,
                Some(arg) if arg == "--verify" && args.next().is_none() => true,
                _ => {
                    return Err(fail(
                        Fault::Usage,
                        "inspect accepts only PACK and optional --verify",
                    ));
                }
            };
            Ok(Command::Inspect { pack, verify })
        }
        _ => Err(fail(Fault::Usage, HELP)),
    }
}

fn compile(mut args: impl Iterator<Item = OsString>) -> Outcome<Command> {
    let input = path(args.next(), "INPUT")?;
    let ktx = ktx2::Limits::default();
    let mut options = Options {
        targets: vec![Target::Apple],
        quality: Quality::Balanced,
        allowed: None,
        force: None,
        max_edge: ktx.max_dimension,
        projected_edge: None,
        far: false,
        resident_bytes: u64::MAX,
        tail_bytes: u64::MAX,
        height_scale: 1.0,
        height_error: 0.0,
        ktx,
        work_bytes: 0,
        output_bytes: 0,
    };
    let mut out = None;
    let mut role = None;
    let mut color = ColorSpace::Auto;
    let mut cutoff = None;
    let mut alpha_factor = 1.0;
    let mut seen = HashSet::new();
    while let Some(arg) = args.next() {
        let flag = flag(&arg, &mut seen)?;
        match flag {
            "--out" => out = Some(path(args.next(), "--out")?),
            "--role" => role = Some(parse_role(&value(&mut args, flag)?)?),
            "--target" => options.targets = targets(&value(&mut args, flag)?)?,
            "--quality" => {
                options.quality = match value(&mut args, flag)?.as_str() {
                    "preview" => Quality::Preview,
                    "balanced" => Quality::Balanced,
                    "high" => Quality::High,
                    _ => {
                        return Err(fail(
                            Fault::Usage,
                            "quality must be preview, balanced or high",
                        ));
                    }
                };
            }
            "--fallback" if value(&mut args, flag)? == "raw" => {}
            "--color-space" => {
                color = match value(&mut args, flag)?.as_str() {
                    "auto" => ColorSpace::Auto,
                    "srgb" => ColorSpace::Srgb,
                    "display-p3" => ColorSpace::DisplayP3,
                    "linear" => ColorSpace::Linear,
                    _ => return Err(fail(Fault::Usage, "unknown color space")),
                };
            }
            "--cutoff" => cutoff = Some(number(&mut args, flag, |n| n >= 0.0)?),
            "--alpha-factor" => {
                alpha_factor = number(&mut args, flag, |n| (0.0..=1.0).contains(&n))?
            }
            "--height-scale" => options.height_scale = number(&mut args, flag, |n| n > 0.0)?,
            "--height-error" => options.height_error = number(&mut args, flag, |n| n >= 0.0)?,
            "--max-edge" => options.max_edge = positive(&mut args, flag)?,
            "--projected-edge" => options.projected_edge = Some(positive(&mut args, flag)?),
            "--far" => options.far = true,
            "--resident-bytes" => options.resident_bytes = positive(&mut args, flag)?,
            "--tail-bytes" => options.tail_bytes = positive(&mut args, flag)?,
            "--allow-vk" => {
                let spec = value(&mut args, flag)?;
                options.allowed = Some(unique(spec.split(',').map(format))?);
            }
            "--force-vk" => options.force = Some(format(&value(&mut args, flag)?)?),
            _ => return Err(fail(Fault::Usage, format!("invalid option {flag}"))),
        }
    }
    let out = out.ok_or_else(|| fail(Fault::Usage, "--out is required"))?;
    if options.max_edge > options.ktx.max_dimension {
        return Err(fail(Fault::Usage, "--max-edge exceeds the KTX2 limit"));
    }
    if options.targets.is_empty() && options.allowed.is_some() {
        return Err(fail(Fault::Usage, "--allow-vk requires compressed targets"));
    }
    if let Some(format) = options.force {
        if role.is_none()
            || !options.targets.contains(&format_target(format))
            || options
                .allowed
                .as_ref()
                .is_some_and(|allowed| !allowed.contains(&format))
        {
            return Err(fail(
                Fault::Usage,
                "--force-vk requires a standalone role, a matching target and device allowance",
            ));
        }
    }
    if seen.contains("--color-space")
        && !matches!(role, Some(TextureRole::BaseColor | TextureRole::Emissive))
    {
        return Err(fail(
            Fault::Usage,
            "--color-space requires a standalone color role",
        ));
    }
    if (cutoff.is_some() || seen.contains("--alpha-factor"))
        && !matches!(role, Some(TextureRole::BaseColor | TextureRole::AlphaMask))
    {
        return Err(fail(
            Fault::Usage,
            "alpha settings require base-color or alpha-mask",
        ));
    }
    if (seen.contains("--height-scale") || seen.contains("--height-error"))
        && !matches!(role, Some(TextureRole::Height | TextureRole::Displacement))
    {
        return Err(fail(
            Fault::Usage,
            "height settings require height or displacement",
        ));
    }
    Ok(Command::Compile(Compile {
        input,
        out,
        standalone: role.map(|role| Standalone {
            role,
            color,
            cutoff,
            alpha_factor,
        }),
        options,
    }))
}

fn fixture(mut args: impl Iterator<Item = OsString>) -> Outcome<Command> {
    let mut size = None;
    let mut out = None;
    let mut seen = HashSet::new();
    while let Some(arg) = args.next() {
        match flag(&arg, &mut seen)? {
            "--out" => out = Some(path(args.next(), "--out")?),
            "--size" => {
                size = Some(match value(&mut args, "--size")?.as_str() {
                    "tiny" => FixtureSize::Tiny,
                    "medium" => FixtureSize::Medium,
                    "large" => FixtureSize::Large,
                    _ => return Err(fail(Fault::Usage, "size must be tiny, medium or large")),
                });
            }
            flag => return Err(fail(Fault::Usage, format!("unknown fixture option {flag}"))),
        }
    }
    Ok(Command::Fixture {
        out: out.ok_or_else(|| fail(Fault::Usage, "--out is required"))?,
        size: size.ok_or_else(|| fail(Fault::Usage, "--size is required"))?,
    })
}

fn path(arg: Option<OsString>, field: &str) -> Outcome<PathBuf> {
    arg.filter(|s| !s.is_empty() && !s.as_encoded_bytes().starts_with(b"--"))
        .map(PathBuf::from)
        .ok_or_else(|| fail(Fault::Usage, format!("expected a path for {field}")))
}

fn value(args: &mut impl Iterator<Item = OsString>, field: &str) -> Outcome<String> {
    args.next()
        .and_then(|s| s.into_string().ok())
        .filter(|s| !s.is_empty() && !s.starts_with("--"))
        .ok_or_else(|| fail(Fault::Usage, format!("expected a value for {field}")))
}

fn flag<'a>(arg: &'a OsString, seen: &mut HashSet<String>) -> Outcome<&'a str> {
    let flag = arg
        .to_str()
        .filter(|s| s.starts_with("--") && s.len() <= 32)
        .ok_or_else(|| fail(Fault::Usage, "expected a named option"))?;
    if !seen.insert(flag.to_owned()) {
        return Err(fail(Fault::Usage, format!("duplicate option {flag}")));
    }
    Ok(flag)
}

fn number(
    args: &mut impl Iterator<Item = OsString>,
    field: &str,
    check: impl Fn(f32) -> bool,
) -> Outcome<f32> {
    value(args, field)?
        .parse::<f32>()
        .ok()
        .filter(|n| n.is_finite() && check(*n))
        .map(|n| if n == 0.0 { 0.0 } else { n })
        .ok_or_else(|| fail(Fault::Usage, format!("invalid value for {field}")))
}

fn positive<T>(args: &mut impl Iterator<Item = OsString>, field: &str) -> Outcome<T>
where
    T: std::str::FromStr + PartialOrd + From<u8>,
{
    value(args, field)?
        .parse::<T>()
        .ok()
        .filter(|n| *n > T::from(0))
        .ok_or_else(|| {
            fail(
                Fault::Usage,
                format!("expected a positive integer for {field}"),
            )
        })
}

fn targets(value: &str) -> Outcome<Vec<Target>> {
    if value == "raw" {
        return Ok(Vec::new());
    }
    unique(value.split(',').map(|name| match name {
        "apple" => Ok(Target::Apple),
        "bc" => Ok(Target::Bc),
        "etc2" => Ok(Target::Etc2),
        _ => Err(fail(
            Fault::Usage,
            "target must be raw or a list of apple,bc,etc2",
        )),
    }))
}

fn unique<T: PartialEq>(iter: impl Iterator<Item = Outcome<T>>) -> Outcome<Vec<T>> {
    let mut out = Vec::new();
    for item in iter {
        let item = item?;
        if out.contains(&item) {
            return Err(fail(Fault::Usage, "duplicate list entry"));
        }
        out.push(item);
    }
    Ok(out)
}

fn format(value: &str) -> Outcome<TextureFormat> {
    value
        .parse()
        .ok()
        .and_then(TextureFormat::from_vk_format)
        .filter(|format| format.is_compressed())
        .ok_or_else(|| {
            fail(
                Fault::Usage,
                "expected a supported compressed VkFormat number",
            )
        })
}

fn format_target(format: TextureFormat) -> Target {
    match format.vk_format() {
        139..=146 => Target::Bc,
        147..=156 => Target::Etc2,
        _ => Target::Apple,
    }
}

fn parse_role(value: &str) -> Outcome<TextureRole> {
    Ok(match value {
        "base-color" => TextureRole::BaseColor,
        "emissive" => TextureRole::Emissive,
        "normal" => TextureRole::Normal,
        "metallic-roughness" => TextureRole::MetallicRoughness,
        "orm" => TextureRole::Orm,
        "occlusion" => TextureRole::Occlusion,
        "alpha-mask" => TextureRole::AlphaMask,
        "roughness" => TextureRole::Roughness,
        "metallic" => TextureRole::Metallic,
        "height" => TextureRole::Height,
        "displacement" => TextureRole::Displacement,
        "environment-hdr" => TextureRole::EnvironmentHdr,
        _ => return Err(fail(Fault::Usage, "unknown texture role")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn command(args: &str) -> Outcome<Command> {
        parse(args.split_ascii_whitespace().map(Into::into))
    }

    #[test]
    fn parses_ordered_policy_and_mandatory_output() {
        let Ok(Command::Compile(comp)) = command(
            "compile image.png --out cooked --target etc2,apple --role base-color --cutoff 1.2 --allow-vk 166,152 --force-vk 166",
        ) else {
            panic!("expected compile command");
        };
        assert_eq!(comp.options.targets, [Target::Etc2, Target::Apple]);
        assert_eq!(comp.standalone.unwrap().cutoff, Some(1.2));
        assert!(command("compile scene.glb --target raw").is_err());
    }

    #[test]
    fn rejects_conflicting_flags_bad_numbers_and_wrong_force() {
        for invalid in [
            "compile a --out b --out c",
            "compile a --out b --target bc,bc",
            "compile a --out b --target raw,bc",
            "compile a --out b --target raw --allow-vk 146",
            "compile a --out b --fallback none",
            "compile a --out b --role base-color --target bc --force-vk 166",
            "compile a --out b --target apple --force-vk 166",
            "compile a --out b --role base-color --target apple --allow-vk 158 --force-vk 166",
            "compile a --out b --role normal --color-space srgb",
            "compile a --out b --role base-color --alpha-factor NaN",
            "compile a --out b --role height --height-scale 0",
            "compile a --out b --role height --height-error -1",
            "compile a --out b --max-edge 0",
            "inspect p --verify --verify",
            "fixture --out b --size enormous",
        ] {
            assert_eq!(command(invalid).err().expect(invalid).kind, Fault::Usage);
        }
    }
}
