//! The one place a provider's per-call size limit is turned into calls.
//!
//! Every remote guardrail kind talks to an API that caps how much text
//! one call may carry. The family-wide contract (AISIX-Cloud#1382) is:
//!
//! - **Content is never truncated to fit a limit.** Over-limit text is
//!   split and *every* piece is submitted. Truncating lets a caller hide
//!   content past the cap behind a clean verdict, which is a bypass the
//!   caller controls — and it is silent, because the call succeeds and
//!   the row reports a pass (AISIX-Cloud#1381, and #448 before it).
//! - **There is no cap on the number of pieces.** A request costs as
//!   many provider calls as its content needs. A cap would reintroduce
//!   unscanned content through the back door.
//! - **The split is lossless**, so a kind that writes masked text back
//!   can concatenate the per-chunk replacements and reproduce the
//!   caller's content exactly.
//!
//! Kinds whose provider imposes no documented limit (`bedrock`,
//! `lakera`, `presidio`, `openai_moderation`) submit whole and do not
//! use this module; their bound is the provider's own.

/// Split `text` into chunks of at most `max_chars` **characters**,
/// preferring to break after whitespace, then after a separator that never
/// sits inside an email address or phone number.
///
/// Lossless by construction: `chunks.concat() == text`, so callers that
/// mask can rebuild the original from per-chunk replacements. Character-
/// counted rather than byte-counted because the provider limits this
/// module serves are documented in characters — and byte slicing would
/// split a multi-byte character in half.
///
/// A whitespace-free run longer than `max_chars` is split mid-run rather
/// than truncated: the entire token must still be evaluated (#448).
/// Empty input yields no chunks, never `[""]`.
///
/// The chunks borrow from `text` and each is cut when it is asked for: a long
/// text is waiting on the provider while they are sent one by one.
pub(crate) fn chunk_text(text: &str, max_chars: usize) -> impl Iterator<Item = &str> + Clone {
    debug_assert!(max_chars > 0, "max_chars must be positive");
    let mut rest = if max_chars == 0 { "" } else { text };
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        // Break after the last whitespace in the window so the separator
        // stays with the chunk it followed — dropping it would make the
        // concatenation lossy. Text with no whitespace (unspaced CJK prose)
        // breaks after the last separator that never sits inside an email
        // address or phone number, so such a value is not cut across two
        // calls. Neither in range means a long token: split it at the hard
        // limit rather than overshoot.
        let end = match rest.char_indices().nth(max_chars) {
            None => rest.len(),
            Some((hard_end, _)) => {
                let window = &rest[..hard_end];
                let last = |breaks: fn(char) -> bool| {
                    let (at, c) = window.char_indices().rfind(|(_, c)| breaks(*c))?;
                    Some(at + c.len_utf8())
                };
                last(char::is_whitespace)
                    .or_else(|| last(is_separator))
                    .unwrap_or(hard_end)
            }
        };
        let (chunk, after) = rest.split_at(end);
        rest = after;
        Some(chunk)
    })
}

/// A break point for text with no whitespace: CJK sentence and clause
/// punctuation, and the ASCII separators that never appear inside an email
/// address or a phone number (unlike `.`, `@`, `-`, `_`, `+`).
fn is_separator(c: char) -> bool {
    matches!(
        c,
        '。' | '！' | '？' | '；' | '，' | '、' | '：' | ',' | ';' | '!' | '?'
    )
}

/// Whether `text` is whitespace only, so no provider call is made for it:
/// there is nothing in it to moderate, and some providers reject it as
/// blank content (Aliyun answers `Code: 400`, "content is blank"), which
/// would refuse a clean response. A chunk of [`chunk_text`] can be blank
/// even when the text is not — the remainder after a whitespace break.
pub(crate) fn is_blank(text: &str) -> bool {
    text.chars().all(char::is_whitespace)
}

/// The window a kind scans a streamed response in, `configured` chars, kept
/// short of the `cap` of one call: a window is due once it is full, so it ends
/// with the delta that filled it, and at the cap those few chars over it would
/// cost a call of their own every time.
pub(crate) fn stream_window(configured: usize, cap: usize) -> usize {
    const DELTA_CHARS: usize = 128;
    configured.min(cap - DELTA_CHARS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk_text(text: &str, max_chars: usize) -> Vec<&str> {
        crate::chunk::chunk_text(text, max_chars).collect()
    }

    #[test]
    fn empty_input_yields_no_chunks() {
        assert!(chunk_text("", 100).is_empty());
    }

    #[test]
    fn text_within_the_limit_is_one_chunk() {
        assert_eq!(chunk_text("hello world", 100), vec!["hello world"]);
    }

    #[test]
    fn exactly_the_limit_is_not_split() {
        let text: String = "a".repeat(2_000);
        assert_eq!(chunk_text(&text, 2_000).len(), 1);
    }

    #[test]
    fn every_chunk_is_within_the_limit() {
        let word: String = "a".repeat(700);
        let text = format!("{word} {word} {word} {word}");
        let chunks = chunk_text(&text, 2_000);
        assert!(chunks.len() >= 2, "expected a split, got {}", chunks.len());
        for c in &chunks {
            assert!(c.chars().count() <= 2_000, "chunk over the limit");
        }
    }

    /// The property the write-back path depends on, and the one that
    /// makes "never truncated" checkable: nothing is dropped, reordered,
    /// or rewritten.
    #[test]
    fn splitting_is_lossless() {
        for text in [
            "one two three four five",
            "line one\nline two\n\nline four",
            "  leading and trailing   ",
            "\ttabs\tand\nnewlines\t",
            "nospaceatallherejustonelongrun",
            "中文没有空格所以只能按字符切分这是一个很长的句子",
            "mixed 中英文 content with spaces 和换行\n还有更多",
        ] {
            for max in [1usize, 2, 3, 7, 16] {
                let chunks = chunk_text(text, max);
                assert_eq!(
                    chunks.concat(),
                    text,
                    "lossy split of {text:?} at max={max}"
                );
                for c in &chunks {
                    assert!(
                        c.chars().count() <= max,
                        "chunk {c:?} exceeds max={max} for {text:?}"
                    );
                    assert!(!c.is_empty(), "empty chunk for {text:?} at max={max}");
                }
            }
        }
    }

    #[test]
    fn oversized_whitespace_free_run_is_split_not_truncated() {
        // The #448 shape: a single token longer than the limit. Every
        // character must still reach the provider.
        let word: String = "x".repeat(5_000);
        let chunks = chunk_text(&word, 2_000);
        assert_eq!(chunks.len(), 3, "5k chars over a 2k limit → 3 chunks");
        assert_eq!(chunks.concat(), word, "no character may be dropped");
    }

    #[test]
    fn multibyte_characters_are_never_split_in_half() {
        // Byte-slicing this (higress's shape) would corrupt the text.
        let text: String = "你好世界".repeat(1_000);
        let chunks = chunk_text(&text, 2_000);
        assert_eq!(chunks.concat(), text);
        for c in &chunks {
            assert!(c.chars().count() <= 2_000);
        }
    }

    #[test]
    fn breaks_prefer_whitespace_over_mid_word() {
        // "aaaa bb" at max 6: breaking at the hard limit would cut "bb"
        // in half; breaking after the space keeps the word whole.
        assert_eq!(chunk_text("aaaa bb", 6), vec!["aaaa ", "bb"]);
    }

    #[test]
    fn unspaced_text_breaks_after_the_last_cjk_punctuation() {
        let text = "甲乙丙，丁戊己。庚辛壬癸";
        let chunks = chunk_text(text, 9);
        assert_eq!(chunks, vec!["甲乙丙，丁戊己。", "庚辛壬癸"]);
        assert_eq!(chunks.concat(), text);
    }

    #[test]
    fn unspaced_text_breaks_after_an_ascii_separator_but_not_inside_a_value() {
        // `.`, `@`, `-` sit inside an email or phone number: never a break.
        let text = "ab;a.b@c-d.efgh";
        let chunks = chunk_text(text, 12);
        assert_eq!(chunks, vec!["ab;", "a.b@c-d.efgh"]);
        let none = "a.b@c-d.e_f+gh";
        assert_eq!(chunk_text(none, 6), vec!["a.b@c-", "d.e_f+", "gh"]);
    }

    #[test]
    fn whitespace_still_wins_over_a_separator() {
        assert_eq!(chunk_text("a，b c，d", 6), vec!["a，b ", "c，d"]);
    }

    #[test]
    fn a_phone_number_in_unspaced_chinese_near_the_cap_is_not_split() {
        // Unspaced Chinese prose with a mobile number straddling char 2000.
        let mut text = "请联系客服，".repeat(331); // 1986 chars
        text.push_str("电话号码是13812345678，谢谢"); // number at chars 1991..2002
        assert!(text.chars().count() > 2000);
        let chunks = chunk_text(&text, 2000);
        assert_eq!(chunks.concat(), text);
        assert!(
            chunks.iter().any(|c| c.contains("13812345678")),
            "the number must sit whole in one chunk: {:?}",
            chunks
                .iter()
                .map(|c| c.chars().rev().take(20).collect::<String>())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn blank_means_whitespace_only() {
        assert!(is_blank(""));
        assert!(is_blank(" \n\n\t"));
        assert!(!is_blank(" a "));
    }
}
