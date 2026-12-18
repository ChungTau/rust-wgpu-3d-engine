use engine_core::AlphaMode;
use engine_render::streaming::{
    codec::TextureEncoding,
    ktx2,
    manifest::{CookedTexture, SourcePrecision, TextureRole, TextureVariant, Transfer},
};

use crate::contract::{
    Audit, ChildFootprint, ColorSpace, Encoder, Failure, Fault, Input, Level, Options, Outcome,
    PixelKind, Pixels, Product, Quality, Request, Target,
};

mod coverage;
mod layout;
mod metrics;
mod profile;
mod samples;
mod storage;
#[cfg(test)]
mod tests;

use coverage::Coverage;
use layout::{Encoding, Footprint, Shape};
use samples::{Extent, Source};
use storage::Trial;

const TRIAL_LIMIT: usize = 8;

#[derive(Default)]
pub(crate) struct Pressure {
    ceiling: Option<Ceiling>,
}

#[derive(Clone, Copy)]
struct Ceiling {
    edge: u32,
    failed: ChildFootprint,
    level: u32,
    vk: u32,
    quality: Quality,
}

impl Ceiling {
    fn record(
        self,
        audit: &mut dyn Audit,
        family: &str,
        proposed: Option<Extent>,
        decision: &str,
    ) -> Outcome<()> {
        audit.record(
            "pressure",
            &[
                ("strategy", "halve-on-sampled-child-footprint-v1"),
                ("cause", self.failed.stage.name()),
                ("failed", &format!("{:?}", self.failed.size)),
                ("failed_level", &self.level.to_string()),
                ("sampled_bytes", &self.failed.sampled.to_string()),
                ("allowance_bytes", &self.failed.allowance.to_string()),
                ("max_native_edge", &self.edge.to_string()),
                (
                    "proposed",
                    &proposed.map_or_else(|| "none".into(), |size| format!("{size:?}")),
                ),
                ("vk", &self.vk.to_string()),
                ("quality", &format!("{:?}", self.quality)),
                ("family", family),
                ("decision", decision),
            ],
        )
    }
}

pub(crate) fn cook(
    req: Request<'_>,
    opt: &Options,
    enc: &mut dyn Encoder,
    audit: &mut dyn Audit,
    pressure: &mut Pressure,
) -> Outcome<Product> {
    admit(req, opt)?;
    let mut audit = CheckedAudit {
        audit,
        failed: false,
    };
    let source = samples::source(req, opt, &mut audit)?;
    let mask = Coverage::new(req, &source.pixels);
    let exact = samples::height_role(req.role) && opt.height_error == 0.0;
    let mut session = Session {
        req,
        opt,
        source: &source,
        mask: mask.as_ref(),
    };
    let raw = session.raw(exact, &mut audit)?;
    let target = raw.shape.base;
    let mut preferred = reserve(opt.targets.len(), "preferred texture variants")?;
    let mut blobs = reserve(opt.targets.len() + 1, "verified KTX2 blobs")?;
    let mut retained = raw.blob.capacity() as u64;
    let mut terminal_tool_error = None;
    let mut forced_reason = None;
    let mut pressure_affected = false;
    if !exact
        && (!samples::height_role(req.role)
            || matches!(source.precision, SourcePrecision::Unorm(_)))
    {
        for &family in &opt.targets {
            if terminal_tool_error.is_some() {
                break;
            }
            let result = session.preferred(family, target, retained, pressure, enc, &mut audit)?;
            pressure_affected |= result.pressure_affected;
            if let Some(candidate) = result.accepted {
                let fallback_reason = "not_applicable";
                accept(&candidate, fallback_reason, &mut audit)?;
                let variant = variant(req, &candidate, preferred.len())?;
                retained = retained
                    .checked_add(candidate.blob.capacity() as u64)
                    .ok_or_else(|| fail(Fault::Limit, "retained texture output bytes"))?;
                preferred.push(variant);
                blobs.push(candidate.blob);
            }
            terminal_tool_error = result.disabled;
            if result.last_reason.is_some() {
                forced_reason = result.last_reason;
            }
        }
    } else if opt.force.is_some() {
        forced_reason = Some("height precision policy requires a raw encoding".into());
    }
    if let Some(format) = opt.force.filter(|_| preferred.is_empty()) {
        let reason = terminal_tool_error
            .as_ref()
            .or(forced_reason.as_ref())
            .map_or(
                "no compatible format for this role, device whitelist and target",
                String::as_str,
            );
        return Err(fail(
            Fault::RequiredFormat,
            format!(
                "role {:?}, required vk {}: {reason}",
                req.role,
                format.vk_format()
            ),
        ));
    }
    let reason = if opt.targets.is_empty() {
        "raw_only_requested"
    } else if exact {
        "exact_height"
    } else if terminal_tool_error.is_some() {
        "tool_unavailable_or_timed_out"
    } else if preferred.is_empty() && pressure_affected {
        "converter_child_footprint"
    } else if preferred.is_empty() {
        "no_preferred_chain_passed"
    } else {
        "mandatory_device_fallback"
    };
    if let Some(ceiling) = pressure.ceiling.filter(|_| pressure_affected) {
        ceiling.record(&mut audit, "raw", Some(target), reason)?;
    }
    accept(&raw, reason, &mut audit)?;
    let fallback = variant(req, &raw, preferred.len())?;
    blobs.push(raw.blob);
    let name = req
        .name
        .map(|name| {
            let mut owned = String::new();
            owned
                .try_reserve_exact(name.len())
                .map_err(|_| fail(Fault::Limit, "logical texture name"))?;
            owned.push_str(name);
            Ok(owned)
        })
        .transpose()?;
    Ok(Product {
        texture: CookedTexture {
            name,
            role: req.role,
            transfer: if samples::color_role(req.role) {
                Transfer::Srgb
            } else {
                Transfer::Linear
            },
            source_precision: source.precision,
            source_dimensions: source.size,
            target_dimensions: target,
            has_alpha: source.has_alpha,
            alpha_cutoff: mask.map(|mask| mask.cutoff),
            exact_height: exact,
            signed_hdr: source.signed_hdr,
            environment_sh: source.sh,
            preferred,
            fallback,
        },
        blobs,
    })
}

fn admit(req: Request<'_>, opt: &Options) -> Outcome<()> {
    if opt.max_edge == 0
        || opt.projected_edge == Some(0)
        || opt.ktx.max_dimension == 0
        || !opt.height_scale.is_finite()
        || opt.height_scale <= 0.0
        || !opt.height_error.is_finite()
        || opt.height_error < 0.0
        || !(0.0..=1.0).contains(&req.alpha_factor)
        || !req.normal_scale.is_finite()
        || matches!(req.alpha, AlphaMode::Mask(t) if !t.is_finite() || t < 0.0)
        || opt.targets.len() > 3
        || opt
            .targets
            .iter()
            .enumerate()
            .any(|(i, target)| opt.targets[..i].contains(target))
        || opt
            .force
            .is_some_and(|format| !format.is_compressed() || opt.targets.is_empty())
    {
        return Err(fail(Fault::Usage, "invalid texture policy options"));
    }
    if !matches!(req.role, TextureRole::BaseColor | TextureRole::AlphaMask)
        && req.alpha != AlphaMode::Opaque
        || req.role == TextureRole::AlphaMask && !matches!(req.alpha, AlphaMode::Mask(_))
    {
        return Err(fail(
            Fault::Source,
            "alpha interpretation is incompatible with texture role",
        ));
    }
    Ok(())
}

pub(super) fn fail(kind: Fault, detail: impl Into<String>) -> Failure {
    Failure {
        kind,
        detail: detail.into(),
    }
}

pub(super) fn reserve<T>(length: usize, purpose: &str) -> Outcome<Vec<T>> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(length)
        .map_err(|_| fail(Fault::Limit, format!("cannot reserve {purpose}")))?;
    Ok(output)
}

pub(super) fn count(size: Extent) -> Outcome<usize> {
    if size.contains(&0) {
        return Err(fail(Fault::Source, "zero source image extent"));
    }
    usize::try_from(u64::from(size[0]) * u64::from(size[1]))
        .map_err(|_| fail(Fault::Limit, "addressable texture samples"))
}

struct CheckedAudit<'a> {
    audit: &'a mut dyn Audit,
    failed: bool,
}

impl Audit for CheckedAudit<'_> {
    fn record(&mut self, event: &'static str, fields: &[(&str, &str)]) -> Outcome<()> {
        self.audit
            .record(event, fields)
            .inspect_err(|_| self.failed = true)
    }
}

struct Candidate {
    shape: Shape,
    encoding: Encoding,
    footprint: Footprint,
    blob: Vec<u8>,
}

#[derive(Default)]
struct Search {
    accepted: Option<Candidate>,
    disabled: Option<String>,
    last_reason: Option<String>,
    pressure_affected: bool,
}

struct PreferredSearch<'a> {
    family: &'static str,
    retained: u64,
    pressure: &'a mut Pressure,
    tried: [(u32, Extent, Quality); TRIAL_LIMIT],
    attempts: usize,
}

struct Session<'a> {
    req: Request<'a>,
    opt: &'a Options,
    source: &'a Source,
    mask: Option<&'a Coverage>,
}

impl Session<'_> {
    fn trial(&self, shape: Shape, encoding: Encoding, retained: u64) -> Outcome<Trial<'_>> {
        let work_bytes = self
            .opt
            .work_bytes
            .checked_sub(retained)
            .ok_or_else(|| fail(Fault::Limit, "retained storage exhausts work allowance"))?;
        let output_bytes = self
            .opt
            .output_bytes
            .checked_sub(retained)
            .ok_or_else(|| fail(Fault::Limit, "retained storage exhausts output allowance"))?;
        let (shape, footprint) = layout::footprint(encoding.format, shape, self.opt, output_bytes)?;
        let trial = Trial {
            req: self.req,
            source: self.source,
            options: self.opt,
            coverage: self.mask,
            shape,
            encoding,
            footprint,
            quality: self.opt.quality,
            work_bytes,
            output_bytes,
        };
        trial.fit()?;
        Ok(trial)
    }

    fn raw(&mut self, exact: bool, audit: &mut CheckedAudit<'_>) -> Outcome<Candidate> {
        let source = self.source.size;
        let edge = layout::edge(source);
        let device = self.opt.max_edge.min(self.opt.ktx.max_dimension);
        if exact && edge > device {
            return Err(fail(
                Fault::Limit,
                format!(
                    "role {:?}: exact source extent {source:?} exceeds edge limit {device}",
                    self.req.role
                ),
            ));
        }
        let cap = if exact {
            edge
        } else {
            edge.min(device)
                .min(layout::soft_cap(self.opt.quality))
                .min(self.opt.projected_edge.unwrap_or(u32::MAX))
        };
        let formats = layout::raw(self.req, self.source);
        if formats[0].is_none() && formats[1].is_none() {
            return Err(fail(
                Fault::Unsupported,
                "no compatible raw storage for texture role and source precision",
            ));
        }
        let mut failure = fail(
            Fault::Limit,
            "no mandatory raw chain fits the checked texture budgets",
        );
        let mut visited = false;
        for next in dimensions(cap) {
            if exact && next != cap {
                break;
            }
            let base = layout::scale(source, next);
            let shape = Shape {
                base,
                tail: layout::desired_tail(base),
            };
            for encoding in formats.into_iter().flatten() {
                match self.trial(shape, encoding, 0) {
                    Ok(trial) => {
                        attempt(self.req, self.opt, "raw", source, base, &trial, audit)?;
                        match finish(&trial, None, audit) {
                            Ok(candidate) => return Ok(candidate),
                            Err(error) if error.kind == Fault::Quality && !audit.failed => {
                                reject(self.req, "raw", encoding, &error, audit)?;
                                failure = error;
                                visited = true;
                            }
                            Err(error) => return Err(error),
                        }
                    }
                    Err(mut error) => {
                        error.detail = format!("raw base {base:?}: {}", error.detail);
                        reject(self.req, "raw", encoding, &error, audit)?;
                        if !visited {
                            failure = error;
                        }
                    }
                }
            }
        }
        Err(fail(
            failure.kind,
            format!(
                "role {:?}: mandatory raw chain: {}",
                self.req.role, failure.detail
            ),
        ))
    }

    fn preferred(
        &mut self,
        family: Target,
        target: Extent,
        retained: u64,
        pressure: &mut Pressure,
        encoder: &mut dyn Encoder,
        audit: &mut CheckedAudit<'_>,
    ) -> Outcome<Search> {
        let family_label = match family {
            Target::Apple => "apple",
            Target::Bc => "bc",
            Target::Etc2 => "etc2",
        };
        let formats = layout::formats(family, self.req, self.source, self.opt);
        let mut search = Search::default();
        let mut cap = layout::edge(target);
        if let Some(ceiling) = pressure.ceiling.filter(|_| self.opt.force.is_none()) {
            if ceiling.edge < cap {
                search.pressure_affected = true;
                cap = ceiling.edge;
                let proposed = (cap > 0).then(|| layout::scale(self.source.size, cap));
                let decision = if cap == 0 {
                    "skip_closed"
                } else {
                    "search_below_ceiling"
                };
                ceiling.record(audit, family_label, proposed, decision)?;
                if cap == 0 {
                    return Ok(search);
                }
            }
        }
        let mut preferred = PreferredSearch {
            family: family_label,
            retained,
            pressure,
            tried: [(0, [0; 2], Quality::Preview); TRIAL_LIMIT],
            attempts: 0,
        };
        for cap in dimensions(cap) {
            let desired = layout::scale(self.source.size, cap);
            let mut aligned = [const { None }; 4];
            for (slot, &format) in aligned.iter_mut().zip(formats) {
                let encoding = layout::compressed(format, self.req.role);
                if self.opt.force.is_some_and(|force| force != format) {
                    continue;
                }
                if self
                    .opt
                    .allowed
                    .as_ref()
                    .is_some_and(|allowed| !allowed.contains(&format))
                {
                    let error = fail(Fault::Unsupported, "excluded by device format whitelist");
                    reject(self.req, family_label, encoding, &error, audit)?;
                    search.last_reason.get_or_insert(error.detail);
                    continue;
                }
                if let Some(shape) = layout::aligned(desired, format, self.opt.quality) {
                    *slot = Some((shape, encoding, self.trial(shape, encoding, retained)));
                } else {
                    let error = fail(
                        Fault::Unsupported,
                        format!("no aligned block base within distortion budget of {desired:?}"),
                    );
                    reject(self.req, family_label, encoding, &error, audit)?;
                    search.last_reason.get_or_insert(error.detail);
                }
            }
            // For large sources try every streamable choice before a format
            // restricted to level zero as its only legal streaming base.
            let prefer_streamable = layout::desired_tail(desired) > 0;
            let order = [true, false];
            for streaming in order {
                for (shape, encoding, prepared) in aligned.iter_mut().flatten() {
                    let tail = prepared
                        .as_ref()
                        .map_or(shape.tail, |trial| trial.shape.tail);
                    if (tail != 0 || !prefer_streamable) != streaming {
                        continue;
                    }
                    let mut qualities = [
                        Some(self.opt.quality),
                        layout::higher(self.opt.quality),
                        None,
                    ];
                    if self.opt.quality == Quality::Preview {
                        qualities[2] = Some(Quality::High);
                    }
                    for (index, quality) in qualities.into_iter().flatten().enumerate() {
                        let key = (encoding.format.vk_format(), shape.base, quality);
                        if preferred.tried[..preferred.attempts].contains(&key) {
                            continue;
                        }
                        if preferred.attempts == TRIAL_LIMIT {
                            return Ok(search);
                        }
                        let trial = match prepared {
                            Ok(trial) => trial,
                            Err(error) => {
                                reject(self.req, family_label, *encoding, error, audit)?;
                                search
                                    .last_reason
                                    .get_or_insert_with(|| error.detail.clone());
                                break;
                            }
                        };
                        if let Err(error) = trial.preflight_encoder(encoder) {
                            if !matches!(error.kind, Fault::Limit | Fault::Unsupported) {
                                return Err(error);
                            }
                            reject(self.req, family_label, *encoding, &error, audit)?;
                            search.last_reason.get_or_insert(error.detail);
                            break;
                        }
                        trial.quality = quality;
                        preferred.tried[preferred.attempts] = key;
                        preferred.attempts += 1;
                        attempt(
                            self.req,
                            self.opt,
                            family_label,
                            self.source.size,
                            desired,
                            trial,
                            audit,
                        )?;
                        match finish(trial, Some(encoder), audit) {
                            Ok(candidate) => {
                                search.accepted = Some(candidate);
                                return Ok(search);
                            }
                            Err(error)
                                if !audit.failed
                                    && matches!(error.kind, Fault::ChildFootprint(_)) =>
                            {
                                return self.recover_pressure(
                                    trial,
                                    error,
                                    &mut preferred,
                                    encoder,
                                    audit,
                                );
                            }
                            Err(error) if !audit.failed && optional(error.kind) => {
                                reject(self.req, family_label, *encoding, &error, audit)?;
                                let kind = error.kind;
                                search.last_reason = Some(error.to_string());
                                if matches!(kind, Fault::MissingTool | Fault::Timeout) {
                                    search.disabled = search.last_reason.clone();
                                    return Ok(search);
                                }
                                // Only encoder distortion can improve with effort.
                                // Alignment/resize loss and structural output
                                // errors call for a different candidate.
                                if kind != Fault::Quality
                                    || index == 2
                                    || error.detail.contains(" resize ")
                                {
                                    break;
                                }
                            }
                            Err(error) => return Err(error),
                        }
                    }
                }
            }
        }
        Ok(search)
    }
    fn recover_pressure(
        &self,
        trial: &Trial<'_>,
        error: Failure,
        search: &mut PreferredSearch<'_>,
        encoder: &mut dyn Encoder,
        audit: &mut CheckedAudit<'_>,
    ) -> Outcome<Search> {
        let Some(mut ceiling) = trial_pressure(trial, error.kind) else {
            return Err(error);
        };
        if search.pressure.ceiling.is_some() && self.opt.force.is_none() {
            return self.close_pressure(
                trial,
                error,
                search,
                audit,
                "close_after_repeated_pressure",
            );
        }
        let quality = trial.quality;
        let encoding = trial.encoding;
        let vk = ceiling.vk;
        reject(self.req, search.family, encoding, &error, audit)?;
        if self.opt.force.is_some() {
            ceiling.record(audit, search.family, None, "forced_refused")?;
            return Err(fail(
                Fault::RequiredFormat,
                format!(
                    "role {:?}, required vk {vk}: {}",
                    self.req.role, error.detail
                ),
            ));
        }

        let mut result = Search {
            pressure_affected: true,
            ..Search::default()
        };
        ceiling.edge = (layout::edge(ceiling.failed.size) / 2).min(2048);
        search.pressure.ceiling = Some(ceiling);
        let desired = (ceiling.edge > 0).then(|| layout::scale(self.source.size, ceiling.edge));
        let Some(desired) = desired else {
            ceiling.record(audit, search.family, None, "skip_zero_ceiling")?;
            return Ok(result);
        };
        if ceiling.level != 0 {
            ceiling.record(audit, search.family, Some(desired), "skip_later_mip")?;
            return Ok(result);
        }
        if search.attempts == TRIAL_LIMIT {
            ceiling.record(audit, search.family, Some(desired), "skip_trial_limit")?;
            return Ok(result);
        }
        // Alignment can have changed the aspect of the failed base. Bound
        // both original-aspect retry axes before rounding to GPU blocks.
        let desired = layout::scale(
            self.source.size,
            retry_edge(self.source.size, ceiling.failed.size, ceiling.edge),
        );
        // The format and immutable whitelist were admitted for the failed
        // trial. Recheck alignment at the same effort.
        let Some(shape) = layout::aligned(desired, encoding.format, quality) else {
            ceiling.record(audit, search.family, Some(desired), "skip_alignment")?;
            return Ok(result);
        };
        let key = (vk, shape.base, quality);
        if search.tried[..search.attempts].contains(&key) {
            ceiling.record(audit, search.family, Some(shape.base), "skip_already_tried")?;
            return Ok(result);
        }
        let trial = self
            .trial(shape, encoding, search.retained)
            .and_then(|mut trial| {
                trial.quality = quality;
                trial.preflight_encoder(encoder)?;
                Ok(trial)
            });
        let trial = match trial {
            Ok(trial) => trial,
            Err(error) if matches!(error.kind, Fault::Limit | Fault::Unsupported) => {
                reject(self.req, search.family, encoding, &error, audit)?;
                ceiling.record(audit, search.family, Some(shape.base), "skip_preflight")?;
                return Ok(result);
            }
            Err(error) => return Err(error),
        };
        search.tried[search.attempts] = key;
        search.attempts += 1;
        ceiling.record(audit, search.family, Some(shape.base), "retry")?;
        attempt(
            self.req,
            self.opt,
            search.family,
            self.source.size,
            desired,
            &trial,
            audit,
        )?;
        match finish(&trial, Some(encoder), audit) {
            Ok(candidate) => {
                ceiling.record(audit, search.family, Some(shape.base), "retry_accepted")?;
                result.accepted = Some(candidate);
            }
            Err(error) if !audit.failed && optional(error.kind) => {
                reject(self.req, search.family, encoding, &error, audit)?;
                ceiling.record(audit, search.family, Some(shape.base), "retry_rejected")?;
                if matches!(error.kind, Fault::MissingTool | Fault::Timeout) {
                    result.disabled = Some(error.to_string());
                }
            }
            Err(error) if !audit.failed && matches!(error.kind, Fault::ChildFootprint(_)) => {
                return self.close_pressure(
                    &trial,
                    error,
                    search,
                    audit,
                    "close_after_retry_pressure",
                );
            }
            Err(error) => return Err(error),
        }
        Ok(result)
    }

    fn close_pressure(
        &self,
        trial: &Trial<'_>,
        error: Failure,
        search: &mut PreferredSearch<'_>,
        audit: &mut CheckedAudit<'_>,
        decision: &str,
    ) -> Outcome<Search> {
        let Some(ceiling) = trial_pressure(trial, error.kind) else {
            return Err(error);
        };
        reject(self.req, search.family, trial.encoding, &error, audit)?;
        search.pressure.ceiling = Some(ceiling);
        ceiling.record(audit, search.family, Some(trial.shape.base), decision)?;
        Ok(Search {
            pressure_affected: true,
            ..Search::default()
        })
    }
}

fn trial_pressure(trial: &Trial<'_>, fault: Fault) -> Option<Ceiling> {
    let Fault::ChildFootprint(failed) = fault else {
        return None;
    };
    if failed.sampled <= failed.allowance {
        return None;
    }
    let level = (0..layout::mip_count(trial.shape.base))
        .find(|&level| layout::mip(trial.shape.base, level) == failed.size)?;
    Some(Ceiling {
        edge: 0,
        failed,
        level,
        vk: trial.encoding.format.vk_format(),
        quality: trial.quality,
    })
}

fn retry_edge(source: Extent, failed: Extent, ceiling: u32) -> u32 {
    let source_edge = u64::from(layout::edge(source));
    let cap = source
        .into_iter()
        .zip(failed)
        .fold(u64::from(ceiling), |cap, (axis, failed)| {
            // layout::scale rounds down. This is the largest edge whose
            // proportional axis still rounds down to at most half the old axis.
            cap.min(((u64::from(failed / 2) + 1) * source_edge - 1) / u64::from(axis))
        });
    cap as u32
}

fn dimensions(cap: u32) -> impl Iterator<Item = u32> {
    // Deterministic bounded smaller candidates, with a one-texel last chance
    // for extremely constrained budgets and a single high-precision chain.
    [cap, cap - cap.div_ceil(8), cap / 2, cap / 4, cap / 8, 1]
        .into_iter()
        .scan(0, |prev, n| {
            let distinct = n != 0 && n != *prev;
            if distinct {
                *prev = n;
            }
            Some(distinct.then_some(n))
        })
        .flatten()
}

fn optional(kind: Fault) -> bool {
    matches!(
        kind,
        Fault::MissingTool
            | Fault::Unsupported
            | Fault::Timeout
            | Fault::Process
            | Fault::InvalidOutput
            | Fault::Quality
    )
}

fn finish(
    trial: &Trial<'_>,
    encoder: Option<&mut dyn Encoder>,
    audit: &mut dyn Audit,
) -> Outcome<Candidate> {
    let payloads = trial.build(encoder, audit)?;
    let mut slices = reserve(payloads.len(), "mip slice index")?;
    slices.extend(payloads.iter().map(Vec::as_slice));
    let [w, h] = trial.shape.base;
    let blob = ktx2::write(trial.encoding.format, w, h, &slices, trial.options.ktx)
        .map_err(|error| ktx_failure("write", error))?;
    trial.admit_written_blob(blob.capacity())?;
    let file = ktx2::File::parse(&blob, trial.options.ktx).map_err(|error| {
        fail(
            Fault::Verify,
            format!("canonical KTX2 verification: {error}"),
        )
    })?;
    let meta = file.metadata();
    if meta.dimensions() != (w, h)
        || meta.format() != trial.encoding.format
        || meta.blob_len() != trial.footprint.blob
        || meta.levels().len() != payloads.len()
        || (0..=trial.shape.tail as usize).any(|level| !meta.can_be_gpu_base(level))
        || payloads
            .iter()
            .enumerate()
            .any(|(index, bytes)| file.level_bytes(index) != Some(bytes))
    {
        return Err(fail(
            Fault::Verify,
            "canonical KTX2 extent, format, footprint, mip bytes or base alignment",
        ));
    }
    TextureEncoding::native(
        trial.encoding.format,
        trial.encoding.decode,
        trial.encoding.sampling,
    )
    .validate_native()
    .map_err(|error| fail(Fault::Verify, format!("native encoding: {error}")))?;
    Ok(Candidate {
        shape: trial.shape,
        encoding: trial.encoding,
        footprint: trial.footprint,
        blob,
    })
}

fn ktx_failure(operation: &str, error: ktx2::Error) -> Failure {
    let kind = match error {
        ktx2::Error::Allocation => Fault::Limit,
        _ => Fault::Verify,
    };
    fail(kind, format!("canonical KTX2 {operation}: {error}"))
}

fn variant(req: Request<'_>, candidate: &Candidate, index: usize) -> Outcome<TextureVariant> {
    let id = u32::try_from(index)
        .ok()
        .and_then(|index| req.first_variant.checked_add(index))
        .ok_or_else(|| fail(Fault::Limit, "texture variant identifier overflow"))?;
    let Encoding {
        format,
        decode,
        sampling,
    } = candidate.encoding;
    Ok(TextureVariant {
        key: req.key.variant(id),
        encoding: TextureEncoding::native(format, decode, sampling),
        base_dimensions: candidate.shape.base,
        tail_base: candidate.shape.tail,
        blob_len: candidate.footprint.blob,
    })
}

fn attempt(
    req: Request<'_>,
    opt: &Options,
    target: &str,
    source: Extent,
    wanted: Extent,
    trial: &Trial<'_>,
    audit: &mut dyn Audit,
) -> Outcome<()> {
    audit.record(
        "attempt",
        &[
            ("role", &format!("{:?}", req.role)),
            ("target", target),
            ("vk", &trial.encoding.format.vk_format().to_string()),
            ("quality", &format!("{:?}", trial.quality)),
            ("source", &format!("{source:?}")),
            ("target_extent", &format!("{wanted:?}")),
            ("base", &format!("{:?}", trial.shape.base)),
            ("tail", &trial.shape.tail.to_string()),
            ("resident_bytes", &trial.footprint.blocks.to_string()),
            ("resident_budget", &opt.resident_bytes.to_string()),
            ("tail_bytes", &trial.footprint.tail.to_string()),
            ("tail_budget", &opt.tail_bytes.to_string()),
            ("container_bytes", &trial.footprint.blob.to_string()),
        ],
    )
}

fn reject(
    req: Request<'_>,
    target: &str,
    encoding: Encoding,
    error: &Failure,
    audit: &mut dyn Audit,
) -> Outcome<()> {
    audit.record(
        "reject",
        &[
            ("role", &format!("{:?}", req.role)),
            ("target", target),
            ("vk", &encoding.format.vk_format().to_string()),
            ("fault", &format!("{:?}", error.kind)),
            ("detail", &error.detail),
        ],
    )
}

fn accept(candidate: &Candidate, reason: &str, audit: &mut dyn Audit) -> Outcome<()> {
    let format = candidate.encoding.format;
    let sizes = (0..layout::mip_count(candidate.shape.base))
        .map(|level| {
            let [w, h] = layout::mip(candidate.shape.base, level);
            format
                .block_layout(w, h)
                .expect("validated block layout")
                .bytes
                .to_string()
        })
        .collect::<Vec<_>>()
        .join(",");
    audit.record(
        "accept",
        &[
            ("vk", &format.vk_format().to_string()),
            ("level_bytes", &sizes),
            ("tail_bytes", &candidate.footprint.tail.to_string()),
            ("resident_total", &candidate.footprint.blocks.to_string()),
            ("container_total", &candidate.footprint.blob.to_string()),
            ("fallback_reason", reason),
        ],
    )
}
