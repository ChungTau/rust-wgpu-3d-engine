//! Timed owner requests and their process-scope observations.

use engine_ios::{
    CadenceAdaptation, CadencePolicy, CadencePower, CadenceProfile, CadenceThermal, CadenceTick,
    DisplayLinkTiming, Nanos,
};
#[cfg(any(target_vendor = "apple", test))]
use engine_ios::{CadenceReason, CadenceStatus};

use super::strict_bool;
use crate::guard::{Outcome, guard, invalid, ui_thread};
use crate::read::mobile_header;
#[cfg(target_vendor = "apple")]
use crate::read::write;
use crate::types::*;

pub(crate) fn cadence_from_c(input: W3DCadenceTick) -> Outcome<CadenceTick> {
    if input.reserved != 0 {
        return Err(invalid("cadence reserved field must be zero"));
    }
    let profile = match input.profile {
        W3D_CADENCE_PROFILE_QUALITY_60 => CadenceProfile::Quality60,
        W3D_CADENCE_PROFILE_BALANCED_60 => CadenceProfile::Balanced60,
        W3D_CADENCE_PROFILE_SAVER_30 => CadenceProfile::Saver30,
        W3D_CADENCE_PROFILE_ON_DEMAND => CadenceProfile::OnDemand,
        _ => return Err(invalid("unknown cadence profile")),
    };
    let adaptation = match input.adaptation {
        W3D_CADENCE_ADAPTATION_FIXED => CadenceAdaptation::Fixed,
        W3D_CADENCE_ADAPTATION_ADAPTIVE => CadenceAdaptation::Adaptive,
        _ => return Err(invalid("unknown cadence adaptation")),
    };
    let thermal = match input.thermal {
        W3D_CADENCE_THERMAL_UNKNOWN => CadenceThermal::Unknown,
        W3D_CADENCE_THERMAL_NOMINAL => CadenceThermal::Nominal,
        W3D_CADENCE_THERMAL_FAIR => CadenceThermal::Fair,
        W3D_CADENCE_THERMAL_SERIOUS => CadenceThermal::Serious,
        W3D_CADENCE_THERMAL_CRITICAL => CadenceThermal::Critical,
        _ => return Err(invalid("unknown thermal state")),
    };

    // Clock age, interval and deadline validity are judged by the host for the
    // live owner. Invalid timing remains observable in its process counters.
    Ok(CadenceTick {
        policy: CadencePolicy {
            profile,
            adaptation,
        },
        power: CadencePower {
            low_power: strict_bool(input.low_power, "low_power")?,
            thermal,
        },
        timing: DisplayLinkTiming {
            host_sample: Nanos(input.host_sample_ns),
            timestamp_offset_ns: input.timestamp_offset_ns,
            target_offset_ns: input.target_offset_ns,
            period_ns: input.period_ns,
        },
    })
}

#[cfg(any(target_vendor = "apple", test))]
fn profile_code(profile: CadenceProfile) -> u32 {
    match profile {
        CadenceProfile::Quality60 => W3D_CADENCE_PROFILE_QUALITY_60,
        CadenceProfile::Balanced60 => W3D_CADENCE_PROFILE_BALANCED_60,
        CadenceProfile::Saver30 => W3D_CADENCE_PROFILE_SAVER_30,
        CadenceProfile::OnDemand => W3D_CADENCE_PROFILE_ON_DEMAND,
    }
}

#[cfg(any(target_vendor = "apple", test))]
fn status_to_c(status: Option<CadenceStatus>) -> W3DCadenceStatus {
    let mut output = W3DCadenceStatus {
        size: size_of::<W3DCadenceStatus>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION,
        ..W3DCadenceStatus::default()
    };
    let Some(status) = status else {
        return output;
    };
    let counts = status.counts;
    output.flags = W3D_CADENCE_REPORT_AVAILABLE;
    output.surface = status.handle;
    output.timed_ticks = counts.timed_ticks;
    output.mandatory_requests = counts.mandatory_requests;
    output.cadence_requests = counts.cadence_requests;
    output.late = counts.late;
    output.coalesced = counts.coalesced;
    output.superseded = counts.superseded;
    output.rate_limited = counts.rate_limited;
    output.invalid_timing = counts.invalid_timing;
    output.lead_blocked = counts.lead_blocked;
    output.admitted = counts.admitted;
    output.submitted = counts.submitted;
    output.observed_frame_commits = counts.observed_frame_commits;
    output.completed = counts.completed;
    output.present_calls = counts.present_calls;
    if let Some(presented) = counts.actual_presentation {
        output.flags |= W3D_CADENCE_REPORT_PRESENTATION;
        output.actual_presentation = presented;
    }
    if let Some(effective) = status.effective {
        output.flags |= W3D_CADENCE_REPORT_EFFECTIVE;
        output.requested_profile = profile_code(effective.requested.profile);
        output.effective_profile = profile_code(effective.profile);
        output.adaptation = match effective.requested.adaptation {
            CadenceAdaptation::Fixed => W3D_CADENCE_ADAPTATION_FIXED,
            CadenceAdaptation::Adaptive => W3D_CADENCE_ADAPTATION_ADAPTIVE,
        };
        output.reason = match effective.reason {
            CadenceReason::Requested => W3D_CADENCE_REASON_REQUESTED,
            CadenceReason::LowPower => W3D_CADENCE_REASON_LOW_POWER,
            CadenceReason::Thermal => W3D_CADENCE_REASON_THERMAL,
            CadenceReason::Cooling => W3D_CADENCE_REASON_COOLING,
        };
        output.thermal = match effective.power.thermal {
            CadenceThermal::Unknown => W3D_CADENCE_THERMAL_UNKNOWN,
            CadenceThermal::Nominal => W3D_CADENCE_THERMAL_NOMINAL,
            CadenceThermal::Fair => W3D_CADENCE_THERMAL_FAIR,
            CadenceThermal::Serious => W3D_CADENCE_THERMAL_SERIOUS,
            CadenceThermal::Critical => W3D_CADENCE_THERMAL_CRITICAL,
        };
        output.low_power = u32::from(effective.power.low_power);
        output.target_fps = effective.profile.target_fps().unwrap_or_default();
    }
    output
}

/// Reads process-wide cadence status on the UI thread.
///
/// # Safety
///
/// `out_status` meets the size/version output contract in the C header.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_host_cadence_status(out_status: *mut W3DCadenceStatus) -> W3DStatus {
    guard(|| {
        // SAFETY: the caller provides the initialized header.
        unsafe { mobile_header(out_status, "out_status")? };
        ui_thread()?;
        #[cfg(target_vendor = "apple")]
        {
            // SAFETY: size and alignment checked; writable by contract.
            unsafe { write(out_status, status_to_c(engine_ios::cadence_status())) };
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            crate::host::no_host()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ios::CadenceCounts;

    #[test]
    fn cadence_input_validates_values_and_preserves_signed_offsets() {
        let good = W3DCadenceTick {
            profile: W3D_CADENCE_PROFILE_SAVER_30,
            adaptation: W3D_CADENCE_ADAPTATION_ADAPTIVE,
            low_power: 1,
            thermal: W3D_CADENCE_THERMAL_FAIR,
            host_sample_ns: 100_000_000,
            timestamp_offset_ns: -1_000_000,
            target_offset_ns: 32_333_333,
            period_ns: 33_333_333,
            ..W3DCadenceTick::default()
        };
        let request = cadence_from_c(good).unwrap();
        assert_eq!(request.policy.profile, CadenceProfile::Saver30);
        assert_eq!(request.timing.timestamp_offset_ns, -1_000_000);
        assert_eq!(request.timing.target_offset_ns, 32_333_333);
        for wrong in [
            W3DCadenceTick {
                low_power: 2,
                ..good
            },
            W3DCadenceTick { thermal: 5, ..good },
            W3DCadenceTick { profile: 4, ..good },
            W3DCadenceTick {
                adaptation: 2,
                ..good
            },
            W3DCadenceTick {
                reserved: 1,
                ..good
            },
        ] {
            assert_eq!(
                cadence_from_c(wrong).unwrap_err().status,
                W3D_STATUS_INVALID_ARGUMENT
            );
        }
    }

    #[test]
    fn present_calls_are_distinct_from_actual_display_evidence() {
        let status = status_to_c(Some(CadenceStatus {
            handle: 3,
            effective: None,
            counts: CadenceCounts {
                admitted: 8,
                submitted: 7,
                observed_frame_commits: 12,
                completed: 6,
                present_calls: 7,
                actual_presentation: None,
                ..CadenceCounts::default()
            },
        }));
        assert_eq!(status.flags, W3D_CADENCE_REPORT_AVAILABLE);
        assert_eq!(
            (
                status.admitted,
                status.submitted,
                status.observed_frame_commits,
                status.completed,
                status.present_calls
            ),
            (8, 7, 12, 6, 7)
        );
        assert_eq!(status.actual_presentation, 0);
    }
}
