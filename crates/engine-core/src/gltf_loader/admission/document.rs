use crate::asset::AssetError;

use super::GltfResourceLimits;

pub(super) const DEFAULT_LIMIT: u64 = 256 << 20;

// serde_json starts its remaining depth at 128 and rejects when decrementing
// it to zero. Check skipped fields as well as typed containers.
const MAX_DEPTH: usize = 127;
const FIXED_SCRATCH: u64 = 64 << 10;
// One copy for owned text and three for the reusable unescape buffer (the old
// and new capacities can briefly coexist during growth).
const TEXT_AND_SCRATCH: u64 = 4;
const DIAGNOSTIC_COPIES: u64 = 3;

// JSON sequences have no size hint in the pinned parser. Four slots per
// entry cover both the initial Vec capacity of four and the old and doubled
// buffers during growth. Struct records can be encoded as arrays or objects.
const VECTOR_GROWTH: u64 = 4;
const RECORD_SLOT: u64 = 256;
const SCALAR_SLOT: u64 = 32;
// With the locked features, object entries may become BTreeMap pairs in
// generic Value objects or mesh attributes. A Rust 1.87 tree node with up to
// 11 pairs and 12 links fits this charge, even if only one key pays for it.
const MAP_ENTRY: u64 = 1024;
const RAW_VALUE_KEY: &[u8] = b"$serde_json::private::RawValue";

pub(super) fn limit(resources: &GltfResourceLimits) -> Option<u64> {
    resources
        .max_document_bytes
        .or_else(|| (resources.max_input_bytes != u64::MAX).then_some(DEFAULT_LIMIT))
        .filter(|&limit| limit != u64::MAX)
}

/// Bounds variable-sized typed JSON allocations before invoking the decoder.
/// This structural pass uses fixed stack space and visits each byte once
/// apart from a bounded comparison for object keys. Lexical and glTF validity
/// still belong to the dependency. The input slice and later resource loads
/// are outside the charge.
pub(super) fn preflight(mut json: &[u8], limit: u64) -> Result<u64, AssetError> {
    use State::*;

    let mut budget = Charge {
        limit,
        bytes: FIXED_SCRATCH,
        diagnostic: 0,
    };
    budget.add_product(json.len() as u64, TEXT_AND_SCRATCH)?;
    let mut stack = [RootValue; MAX_DEPTH + 1];
    let mut depth = 0;

    while let Some((&byte, rest)) = json.split_first() {
        json = rest;
        if whitespace(byte) {
            continue;
        }

        match (stack[depth], byte) {
            (ArrayFirst | ArrayAfter, b']') | (ObjectFirst | ObjectAfter, b'}') => depth -= 1,
            (ArrayAfter, b',') => stack[depth] = ArrayValue,
            (ObjectAfter, b',') => stack[depth] = ObjectKey,
            (ObjectColon, b':') => {
                budget.add(MAP_ENTRY)?;
                stack[depth] = ObjectValue;
            }
            (ObjectFirst | ObjectKey, b'"') => {
                let key = quoted(&mut json, &mut budget)?;
                if raw_value_key(key) {
                    return Err(invalid("reserved serde_json object key"));
                }
                stack[depth] = ObjectColon;
            }
            (state @ (RootValue | ArrayFirst | ArrayValue | ObjectValue), _) => {
                stack[depth] = match state {
                    RootValue => RootAfter,
                    ObjectValue => ObjectAfter,
                    _ => {
                        let slot = if matches!(byte, b'{' | b'[') {
                            RECORD_SLOT
                        } else {
                            SCALAR_SLOT
                        };
                        budget.add(slot * VECTOR_GROWTH)?;
                        ArrayAfter
                    }
                };
                match byte {
                    b'{' | b'[' => {
                        if depth == MAX_DEPTH {
                            return Err(invalid("more than 127 nested JSON containers"));
                        }
                        depth += 1;
                        stack[depth] = if byte == b'{' {
                            ObjectFirst
                        } else {
                            ArrayFirst
                        };
                    }
                    b'"' => {
                        quoted(&mut json, &mut budget)?;
                    }
                    b',' | b':' | b']' | b'}' => return Err(invalid("expected a JSON value")),
                    _ => {
                        // Skip one unquoted token. Let serde_json check its grammar.
                        while let Some((&next, rest)) = json.split_first() {
                            if whitespace(next)
                                || matches!(next, b'{' | b'[' | b']' | b'}' | b'"' | b',' | b':')
                            {
                                break;
                            }
                            json = rest;
                        }
                    }
                }
            }
            _ => return Err(invalid("unexpected JSON delimiter or token")),
        }
    }

    if depth == 0 && stack[0] == RootAfter {
        Ok(budget.bytes)
    } else {
        Err(invalid("incomplete JSON document"))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    RootValue,
    RootAfter,
    ArrayFirst,
    ArrayValue,
    ArrayAfter,
    ObjectFirst,
    ObjectKey,
    ObjectColon,
    ObjectValue,
    ObjectAfter,
}

fn whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\n' | b'\r' | b'\t')
}

/// Returns the encoded contents and advances past the closing quote.
fn quoted<'a>(json: &mut &'a [u8], budget: &mut Charge) -> Result<&'a [u8], AssetError> {
    let mut bytes = json.iter().copied().enumerate();
    // This tally never exceeds the input slice length.
    let mut exceptional = 0;
    while let Some((index, byte)) = bytes.next() {
        match byte {
            b'"' => {
                let (text, rest) = json.split_at(index);
                *json = &rest[1..];
                budget.string(index as u64, exceptional)?;
                return Ok(text);
            }
            b'\\' => {
                if bytes.next().is_none() {
                    return Err(invalid("dangling JSON string escape"));
                }
                exceptional += 2;
            }
            b' '..=b'~' => {}
            _ => exceptional += 1,
        }
    }
    Err(invalid("unterminated JSON string"))
}

/// A generic serde_json Value can reparse a string as JSON under this key.
/// Match the ASCII spelling and its Unicode escape equivalents without
/// allocating or treating an ordinary string value as a key.
fn raw_value_key(mut encoded: &[u8]) -> bool {
    if !(RAW_VALUE_KEY.len()..=6 * RAW_VALUE_KEY.len()).contains(&encoded.len()) {
        return false;
    }
    for &expected in RAW_VALUE_KEY {
        if let Some(rest) = encoded.strip_prefix(&[expected]) {
            encoded = rest;
        } else if let [b'\\', b'u', b'0', b'0', high, low, rest @ ..] = encoded {
            if hex(*high) != Some(expected >> 4) || hex(*low) != Some(expected & 15) {
                return false;
            }
            encoded = rest;
        } else {
            return false;
        }
    }
    encoded.is_empty()
}

fn hex(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn invalid(reason: &str) -> AssetError {
    AssetError::Parse(format!("glTF JSON preflight: {reason}"))
}

struct Charge {
    limit: u64,
    bytes: u64,
    diagnostic: u64,
}

impl Charge {
    fn add(&mut self, bytes: u64) -> Result<(), AssetError> {
        self.bytes = self
            .bytes
            .checked_add(bytes)
            .filter(|&total| total <= self.limit && total <= isize::MAX as u64)
            .ok_or_else(|| self.exceeded())?;
        Ok(())
    }

    fn add_product(&mut self, amount: u64, count: u64) -> Result<(), AssetError> {
        self.add(amount.checked_mul(count).ok_or_else(|| self.exceeded())?)
    }

    fn string(&mut self, raw_len: u64, exceptional_bytes: u64) -> Result<(), AssetError> {
        // Ordinary ASCII contributes its own size. Each exceptional byte can
        // contribute up to ten bytes to a debug-escaped decoder diagnostic.
        // exceptional_bytes counts a subset of the original slice, once each.
        let span = exceptional_bytes
            .checked_mul(9)
            .and_then(|extra| raw_len.checked_add(extra))
            .ok_or_else(|| self.exceeded())?;
        if span > self.diagnostic {
            self.add_product(span - self.diagnostic, DIAGNOSTIC_COPIES)?;
            self.diagnostic = span;
        }
        Ok(())
    }

    fn exceeded(&self) -> AssetError {
        AssetError::Unsupported(format!(
            "glTF JSON document exceeds the limit of {} bytes or the platform's capacity (GltfResourceLimits::max_document_bytes)",
            self.limit
        ))
    }
}

// Pin the allocation envelopes for the locked parser and enabled features.
// Revisit the schedule when changing the glTF dependency or its features.
const _: () = {
    use gltf::json::{self, animation, mesh, texture, validation::Checked};
    use std::mem::size_of;

    macro_rules! assert_slots {
        ($max:expr; $($ty:ty),+ $(,)?) => {
            $(assert!(size_of::<$ty>() as u64 <= $max);)+
        };
    }

    assert_slots!(RECORD_SLOT;
        json::Accessor,
        json::Animation,
        json::Buffer,
        json::buffer::View,
        json::Camera,
        json::Image,
        json::Material,
        json::Mesh,
        json::Node,
        texture::Sampler,
        json::Scene,
        json::Skin,
        json::Texture,
        animation::Channel,
        animation::Sampler,
        mesh::Primitive,
        mesh::MorphTarget,
    );
    assert_slots!(SCALAR_SLOT; f32, String, json::Value, json::Index<json::Node>);
    assert_slots!(64;
        (String, json::Value),
        (Checked<mesh::Semantic>, json::Index<json::Accessor>),
    );
};

#[cfg(test)]
mod tests {
    use super::*;

    fn charge(json: &[u8]) -> u64 {
        preflight(json, DEFAULT_LIMIT).unwrap()
    }

    #[test]
    fn charges_all_direct_elements_and_members_at_each_depth() {
        let json = br#"{"ignored":[[1],[2],[],{},"x",null],"ignored":{"A_0":{"nested":[[],{}]}}}"#;
        let expected = FIXED_SCRATCH
            + json.len() as u64 * TEXT_AND_SCRATCH
            + 6 * RECORD_SLOT * VECTOR_GROWTH
            + 4 * SCALAR_SLOT * VECTOR_GROWTH
            + 4 * MAP_ENTRY
            + 7 * DIAGNOSTIC_COPIES;
        assert_eq!(charge(json), expected);
        assert_eq!(preflight(json, expected).unwrap(), expected);
        assert!(matches!(
            preflight(json, expected - 1),
            Err(AssetError::Unsupported(message)) if message.contains("max_document_bytes")
        ));
    }

    #[test]
    fn counts_small_arrays_struct_sequences_and_attribute_objects() {
        let record = br#"{"primitives":[[{"POSITION":0,"NORMAL":1}],[]],"weights":[0]}"#;
        let per_record =
            4 * RECORD_SLOT * VECTOR_GROWTH + SCALAR_SLOT * VECTOR_GROWTH + 4 * MAP_ENTRY;
        for count in [31, 32, 33] {
            let mut json = b"[".to_vec();
            for index in 0..count {
                if index != 0 {
                    json.push(b',');
                }
                json.extend_from_slice(record);
            }
            json.push(b']');
            assert_eq!(
                charge(&json),
                FIXED_SCRATCH
                    + json.len() as u64 * TEXT_AND_SCRATCH
                    + count * per_record
                    + 10 * DIAGNOSTIC_COPIES
            );
        }
    }

    #[test]
    fn every_escaped_spelling_of_the_reserved_key_is_recognized() {
        assert!(raw_value_key(RAW_VALUE_KEY));
        for (index, &byte) in RAW_VALUE_KEY.iter().enumerate() {
            let mut key = RAW_VALUE_KEY[..index].to_vec();
            key.extend_from_slice(format!(r"\u{byte:04X}").as_bytes());
            key.extend_from_slice(&RAW_VALUE_KEY[index + 1..]);
            assert!(raw_value_key(&key));
            key.push(b'x');
            assert!(!raw_value_key(&key));
        }
        assert!(!raw_value_key(br"\u0025serde_json::private::RawValue"));
        assert!(!raw_value_key(br"\u00zzserde_json::private::RawValue"));
    }

    #[test]
    fn malformed_structure_and_depth_are_rejected() {
        for json in [
            br#"{"a": [1}"#.as_slice(),
            br#"{"a":1,}"#,
            br#"{"a": [1,]}"#,
            br#"{"a" "b"}"#,
            br#"{"a": :1}"#,
            br#"{"a": [1 "b"]}"#,
            br#"{"a": [1] "b":2}"#,
            br#"{"a":"dangling\"#,
            br#"{"a":"unterminated}"#,
            br#"{"a":[{}]"#,
            br#"{}[] "#,
            b" \n",
        ] {
            assert!(
                matches!(preflight(json, DEFAULT_LIMIT), Err(AssetError::Parse(_))),
                "{json:?}"
            );
        }

        for depth in [MAX_DEPTH, MAX_DEPTH + 1] {
            let json = format!(
                r#"{{"ignored":{}0{}}}"#,
                "[".repeat(depth - 1),
                "]".repeat(depth - 1)
            );
            assert_eq!(
                preflight(json.as_bytes(), DEFAULT_LIMIT).is_ok(),
                depth == MAX_DEPTH
            );
        }
    }

    #[test]
    fn arithmetic_overflow_and_platform_capacity_are_limit_errors() {
        let mut charge = Charge {
            limit: u64::MAX,
            bytes: FIXED_SCRATCH,
            diagnostic: 0,
        };
        for amount in [isize::MAX as u64, u64::MAX] {
            assert!(matches!(
                charge.add(amount),
                Err(AssetError::Unsupported(_))
            ));
            assert!(matches!(
                charge.add_product(amount, 4),
                Err(AssetError::Unsupported(_))
            ));
        }
    }
}
