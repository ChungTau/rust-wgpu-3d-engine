#![cfg(test)]

use std::ops::Range;

/// Leaves production text at its original byte offsets while masking comments
/// and individual test-only items. The restricted surface also masks its
/// existing trusted regions. Strings are retained for the rules' text checks,
/// but cannot contain an attribute, comment marker or item delimiter.
pub(super) fn library_code(text: &str, exclude_trusted: bool) -> String {
    let mut code = text.as_bytes().to_vec();
    let mut syntax = code.clone();
    let mut markers = Vec::new();
    let mut at = 0;
    while at < text.len() {
        let tail = &text.as_bytes()[at..];
        let end = if tail.starts_with(b"//") {
            let end = at
                + tail
                    .iter()
                    .position(|&byte| byte == b'\n')
                    .unwrap_or(tail.len());
            let line = &text[at..end];
            if exclude_trusted
                && text[..at]
                    .rsplit('\n')
                    .next()
                    .is_some_and(|s| s.trim().is_empty())
            {
                match line.trim_end() {
                    "// trusted: begin" => markers.push((at, true)),
                    "// trusted: end" => markers.push((at, false)),
                    _ => {}
                }
            }
            mask(&mut code[at..end]);
            end
        } else if tail.starts_with(b"/*") {
            let end = at + block_comment_end(tail);
            mask(&mut code[at..end]);
            end
        } else if let Some(length) = literal_length(text, at) {
            at + length
        } else {
            at += 1;
            continue;
        };
        mask(&mut syntax[at..end]);
        at = end;
    }

    let syntax = std::str::from_utf8(&syntax).expect("mask preserves UTF-8");
    let tests = test_ranges(syntax);
    for test in &tests {
        mask(&mut code[test.clone()]);
    }
    let mut trusted = None;
    for (at, begin) in markers {
        if tests.iter().any(|test| test.contains(&at)) {
            continue;
        }
        if begin {
            trusted.get_or_insert(at);
        } else if let Some(start) = trusted.take() {
            mask(&mut code[start..at]);
        }
    }
    assert!(trusted.is_none(), "unclosed trusted region");
    String::from_utf8(code).expect("mask preserves UTF-8")
}

fn mask(bytes: &mut [u8]) {
    for byte in bytes {
        if !matches!(byte, b'\n' | b'\r') {
            *byte = b' ';
        }
    }
}

fn block_comment_end(text: &[u8]) -> usize {
    let mut depth = 1;
    let mut at = 2;
    while at + 1 < text.len() {
        match &text[at..at + 2] {
            b"/*" => depth += 1,
            b"*/" => {
                depth -= 1;
                if depth == 0 {
                    return at + 2;
                }
            }
            _ => {
                at += 1;
                continue;
            }
        }
        at += 2;
    }
    text.len()
}

fn literal_length(text: &str, at: usize) -> Option<usize> {
    let bytes = &text.as_bytes()[at..];
    match bytes[0] {
        b'r' => {
            let opener = bytes[1..].iter().take_while(|&&byte| byte == b'#').count() + 1;
            if bytes.get(opener) != Some(&b'"') {
                return None;
            }
            let closer = &bytes[1..=opener];
            // The closing delimiter reverses the opening quote and hashes.
            bytes[opener + 1..]
                .windows(closer.len())
                .position(|window| window.iter().eq(closer.iter().rev()))
                .map(|end| opener + 1 + end + closer.len())
        }
        b'"' => Some(quoted_end(bytes, b'"')),
        b'\'' if bytes.get(1) == Some(&b'\\') => Some(quoted_end(bytes, b'\'')),
        b'\'' => {
            // A character has a closing quote; a lifetime does not.
            let character = text[at + 1..].chars().next()?.len_utf8();
            (bytes.get(character + 1) == Some(&b'\'')).then_some(character + 2)
        }
        _ => None,
    }
}

fn quoted_end(bytes: &[u8], quote: u8) -> usize {
    let mut at = 1;
    while at < bytes.len() {
        match bytes[at] {
            byte if byte == quote => return at + 1,
            b'\\' => at += 2,
            _ => at += 1,
        }
    }
    bytes.len()
}

fn is_test_cfg(attribute: &str) -> bool {
    let compact: String = attribute.split_ascii_whitespace().collect();
    compact == "cfg(test)" || compact.starts_with("cfg(all(test,") && compact.ends_with("))")
}

fn test_ranges(syntax: &str) -> Vec<Range<usize>> {
    let mut head = syntax.trim_start();
    while let Some(inner) = head.strip_prefix("#!") {
        let Some(end) = group_end(inner).filter(|_| inner.starts_with('[')) else {
            break;
        };
        if is_test_cfg(&inner[1..end - 1]) {
            return std::iter::once(0..syntax.len()).collect();
        }
        head = inner[end..].trim_start();
    }

    let mut ranges: Vec<Range<usize>> = Vec::new();
    for (start, _) in syntax.match_indices("#[") {
        if ranges.last().is_some_and(|range| range.contains(&start)) {
            continue;
        }
        let Some(attribute_end) = group_end(&syntax[start + 1..]).map(|end| start + 1 + end) else {
            continue;
        };
        if is_test_cfg(&syntax[start + 2..attribute_end - 1]) {
            if let Some(end) = item_end(&syntax[attribute_end..]) {
                ranges.push(start..attribute_end + end);
            }
        }
    }
    ranges
}

/// Recognizes the declarations, fields and blocks used with a test attribute
/// in this crate. Unrecognized forms stay visible to the source rules.
/// Balanced groups keep inner commas and braces local.
fn item_end(text: &str) -> Option<usize> {
    let mut item = text.trim_start();
    while item.starts_with("#[") {
        item = item[1 + group_end(&item[1..])?..].trim_start();
    }
    if let Some(after_pub) = item.strip_prefix("pub ") {
        item = after_pub.trim_start();
    } else if item.starts_with("pub(") {
        let visibility = &item[3..];
        item = visibility[group_end(visibility)?..].trim_start();
    }
    let start = text.len() - item.len();
    if item.starts_with('{') {
        return Some(start + group_end(item)?);
    }
    let keyword = item
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .next()?;
    let after_keyword = item[keyword.len()..].trim_start();
    let delimiter = match keyword {
        "mod" | "fn" | "impl" | "struct" | "enum" | "trait" | "union" => b'{',
        "use" | "let" => b';',
        _ if after_keyword.starts_with(':') && !after_keyword.starts_with("::") => b',',
        _ => return None,
    };
    let mut at = keyword.len();
    while let Some(&byte) = item.as_bytes().get(at) {
        match byte {
            b'{' if delimiter == b'{' => return Some(start + at + group_end(&item[at..])?),
            b';' | b',' if byte == delimiter || byte == b';' && delimiter == b'{' => {
                return Some(start + at + 1);
            }
            b'}' if delimiter == b',' => return Some(start + at),
            b'(' | b'[' | b'{' => at += group_end(&item[at..])?,
            b'}' | b')' | b']' | b';' => return None,
            _ => at += 1,
        }
    }
    None
}

/// Returns the byte after a balanced group, starting at its opening token.
fn group_end(text: &str) -> Option<usize> {
    let mut closes = Vec::new();
    for (at, byte) in text.bytes().enumerate() {
        match byte {
            b'(' => closes.push(b')'),
            b'[' => closes.push(b']'),
            b'{' => closes.push(b'}'),
            b')' | b']' | b'}' if closes.pop() != Some(byte) => return None,
            _ => {}
        }
        if closes.is_empty() {
            return Some(at + 1);
        }
    }
    None
}
