//! Aligning a guardrail's rewrite of a text with the text it was given, so a
//! relay can write the rewrite back into text it still holds piece by piece
//! (see [`crate::Guardrail::moderate_output_window`]).

use std::ops::Range;

/// One rewritten span: `from` in the original text reads as `to` in the
/// rewrite. Byte ranges, on char boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RewriteSpan {
    pub from: Range<usize>,
    pub to: Range<usize>,
}

/// Equal runs shorter than this between two rewritten spans join them: a
/// placeholder that happens to share a character with the value it replaces
/// stays one span.
const MIN_ANCHOR_CHARS: usize = 3;

/// Edits a full diff may take before the rewrite is aligned as one span from
/// the first changed character to the last.
const MAX_DIFF_EDITS: usize = 1024;

/// The spans `rewritten` changes in `original`, in order. Every span replaces
/// at least one character of `original`: a rewrite that adds text replacing
/// nothing — content `original` never held, such as text from beyond it — is
/// not a rewrite of `original`, and gives `None`.
pub fn align_rewrite(original: &str, rewritten: &str) -> Option<Vec<RewriteSpan>> {
    if original == rewritten {
        return Some(Vec::new());
    }
    let a: Vec<(usize, char)> = original.char_indices().collect();
    let b: Vec<(usize, char)> = rewritten.char_indices().collect();
    let at = |v: &[(usize, char)], s: &str, i: usize| v.get(i).map_or(s.len(), |(o, _)| *o);
    // Diffed from the end: where text could align either early or late,
    // it aligns late, so text a rewrite carries ahead of the original reads
    // as added there rather than as a match borrowed from it.
    let (ra, rb): (Vec<char>, Vec<char>) = (
        a.iter().rev().map(|(_, c)| *c).collect(),
        b.iter().rev().map(|(_, c)| *c).collect(),
    );
    let runs = equal_runs(&ra, &rb)
        .map(|runs| {
            runs.into_iter()
                .rev()
                .map(|(x, y, len)| (a.len() - x - len, b.len() - y - len, len))
                .collect()
        })
        .unwrap_or_else(|| {
            // Too far apart for a full diff: one span between the common ends.
            let pre = a.iter().zip(&b).take_while(|(x, y)| x.1 == y.1).count();
            let suf = a[pre..]
                .iter()
                .rev()
                .zip(b[pre..].iter().rev())
                .take_while(|(x, y)| x.1 == y.1)
                .count();
            vec![(0, 0, pre), (a.len() - suf, b.len() - suf, suf)]
        });
    // Gaps between equal runs are the edits; short runs between two edits
    // join them.
    let mut spans: Vec<(Range<usize>, Range<usize>)> = Vec::new();
    let (mut ai, mut bi) = (0, 0);
    let last = runs.len().saturating_sub(1);
    for (n, &(ra, rb, len)) in runs.iter().enumerate() {
        if ra > ai || rb > bi {
            match spans.last_mut() {
                Some(prev) if prev.0.end == ai && prev.1.end == bi => {
                    prev.0.end = ra;
                    prev.1.end = rb;
                }
                _ => spans.push((ai..ra, bi..rb)),
            }
            let followed = n != last || ra + len < a.len() || rb + len < b.len();
            if len < MIN_ANCHOR_CHARS && followed && len > 0 {
                let prev = spans.last_mut().expect("just pushed");
                prev.0.end = ra + len;
                prev.1.end = rb + len;
            }
        }
        ai = ra + len;
        bi = rb + len;
    }
    if ai < a.len() || bi < b.len() {
        match spans.last_mut() {
            Some(prev) if prev.0.end == ai && prev.1.end == bi => {
                prev.0.end = a.len();
                prev.1.end = b.len();
            }
            _ => spans.push((ai..a.len(), bi..b.len())),
        }
    }
    // A diff keeps what a mask left in place wherever it finds it, also in the
    // characters that were masked: 184 ahead of 1184 and `****` reads as 1841
    // removed, 184 kept and `****` added. Such an addition belongs to the
    // removal beside it, if the kept text reads the same on its other side.
    let mut n = 0;
    while n + 1 < spans.len() {
        let ((xa, xb), (ya, yb)) = (spans[n].clone(), spans[n + 1].clone());
        let kept = ya.start - xa.end;
        let same = |from: usize, to: usize| (0..kept).all(|i| a[from + i].1 == a[to + i].1);
        let joined = if xb.is_empty() && ya.is_empty() && same(xa.start, xa.end) {
            Some((xa.start + kept..ya.end, xb.start + kept..yb.end))
        } else if xa.is_empty() && yb.is_empty() && same(xa.end, ya.end - kept) {
            Some((xa.start..ya.end - kept, xb.start..xb.end))
        } else {
            None
        };
        match joined {
            Some(span) => {
                spans[n] = span;
                spans.remove(n + 1);
            }
            None => n += 1,
        }
    }
    spans
        .into_iter()
        .map(|(x, y)| {
            (!x.is_empty()).then(|| RewriteSpan {
                from: at(&a, original, x.start)..at(&a, original, x.end),
                to: at(&b, rewritten, y.start)..at(&b, rewritten, y.end),
            })
        })
        .collect()
}

/// The spans `rewritten` changes in `original`, in order, compared by token
/// and not by character, for a caller that places them on words: a mask that
/// happens to share letters with the value it replaces stays whole. A span that
/// only adds has an empty `from`. A difference in whitespace alone is none.
/// `None` past [`MAX_DIFF_EDITS`].
pub fn align_tokens(original: &str, rewritten: &str) -> Option<Vec<RewriteSpan>> {
    let (a, b) = (tokens(original), tokens(rewritten));
    let bytes = |t: &[Range<usize>], len: usize, tokens: Range<usize>| {
        if tokens.is_empty() {
            let at = t.get(tokens.start).map_or(len, |r| r.start);
            at..at
        } else {
            t[tokens.start].start..t[tokens.end - 1].end
        }
    };
    // The edits between the tokens `kept` from `start` to `end`.
    let edits = |kept: &[Pair], start: Pair, end: Pair| {
        let (mut ai, mut bi) = start;
        let mut out: Vec<(Range<usize>, Range<usize>)> = Vec::new();
        for &(x, y) in kept.iter().chain([&end]) {
            if x > ai || y > bi {
                out.push((ai..x, bi..y));
            }
            (ai, bi) = (x + 1, y + 1);
        }
        out
    };
    let mut ta: Vec<&str> = a.iter().map(|r| &original[r.clone()]).collect();
    let mut tb: Vec<&str> = b.iter().map(|r| &rewritten[r.clone()]).collect();
    let early = pairs(equal_runs(&ta, &tb)?);
    ta.reverse();
    tb.reverse();
    let mut runs = equal_runs(&ta, &tb)?;
    runs.reverse();
    for (x, y, len) in &mut runs {
        *x = a.len() - *x - *len;
        *y = b.len() - *y - *len;
    }
    let late = pairs(runs);
    // A token said twice can be kept early or late. A mask replaces a value,
    // so between two tokens both readings keep, the one that adds and removes
    // the least is the right one.
    let cost = |edits: &[(Range<usize>, Range<usize>)]| {
        let added = edits.iter().filter(|(from, _)| from.is_empty()).count();
        (added, edits.len())
    };
    let mut spans = Vec::new();
    let (mut e, mut l, mut start) = (0, 0, (0, 0));
    let whole = (a.len(), b.len());
    loop {
        let both = early[e..]
            .iter()
            .find(|p| late[l..].binary_search(p).is_ok());
        let end = both.copied().unwrap_or(whole);
        let e_end = e + early[e..].partition_point(|p| *p < end);
        let l_end = l + late[l..].partition_point(|p| *p < end);
        let by_early = edits(&early[e..e_end], start, end);
        let by_late = edits(&late[l..l_end], start, end);
        let best = if cost(&by_early) <= cost(&by_late) {
            by_early
        } else {
            by_late
        };
        spans.extend(best.into_iter().map(|(from, to)| RewriteSpan {
            from: bytes(&a, original.len(), from),
            to: bytes(&b, rewritten.len(), to),
        }));
        if both.is_none() {
            return Some(spans);
        }
        (e, l, start) = (e_end + 1, l_end + 1, (end.0 + 1, end.1 + 1));
    }
}

/// The places in two texts of one token both have.
type Pair = (usize, usize);

fn pairs(runs: Vec<(usize, usize, usize)>) -> Vec<Pair> {
    let pairs = |(x, y, len)| (0..len).map(move |i| (x + i, y + i));
    runs.into_iter().flat_map(pairs).collect()
}

/// Runs of letters and digits, and every other character but whitespace on
/// its own. A script written without spaces gives a token per character.
fn tokens(text: &str) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = Vec::new();
    let mut in_run = false;
    for (at, c) in text.char_indices() {
        let spaced = matches!(c, '\0'..'\u{e00}' | '\u{1e00}'..'\u{2000}' | '\u{ac00}'..'\u{d7b0}');
        let joins = spaced && c.is_alphanumeric();
        let end = at + c.len_utf8();
        match out.last_mut() {
            Some(last) if joins && in_run => last.end = end,
            _ if !c.is_whitespace() => out.push(at..end),
            _ => {}
        }
        in_run = joins;
    }
    out
}

/// The runs `a` and `b` share, in order, as (start in `a`, start in `b`,
/// length) in elements: a shortest edit script (Myers). `None` past
/// [`MAX_DIFF_EDITS`].
fn equal_runs<T: PartialEq>(a: &[T], b: &[T]) -> Option<Vec<(usize, usize, usize)>> {
    let (n, m) = (a.len() as isize, b.len() as isize);
    let max = (n + m) as usize;
    let off = max as isize + 1;
    let mut v = vec![0isize; 2 * max + 3];
    // `trace[d]`: the furthest x per diagonal k in [-(d-1), d-1] before step d.
    let mut trace: Vec<Vec<isize>> = Vec::new();
    for d in 0..=max.min(MAX_DIFF_EDITS) as isize {
        trace.push(if d == 0 {
            Vec::new()
        } else {
            v[(off - d + 1) as usize..(off + d) as usize].to_vec()
        });
        let mut k = -d;
        while k <= d {
            let i = (off + k) as usize;
            let mut x = if k == -d || (k != d && v[i - 1] < v[i + 1]) {
                v[i + 1]
            } else {
                v[i - 1] + 1
            };
            let mut y = x - k;
            while x < n && y < m && a[x as usize] == b[y as usize] {
                x += 1;
                y += 1;
            }
            v[i] = x;
            if x >= n && y >= m {
                return Some(backtrack(&trace, d, x, y));
            }
            k += 2;
        }
    }
    None
}

fn backtrack(
    trace: &[Vec<isize>],
    d: isize,
    mut x: isize,
    mut y: isize,
) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    for d in (1..=d).rev() {
        let prev = &trace[d as usize];
        let get = |k: isize| prev[(k + d - 1) as usize];
        let k = x - y;
        let prev_k = if k == -d || (k != d && get(k - 1) < get(k + 1)) {
            k + 1
        } else {
            k - 1
        };
        let px = get(prev_k);
        let py = px - prev_k;
        let (sx, sy) = if prev_k == k + 1 {
            (px, py + 1)
        } else {
            (px + 1, py)
        };
        if x > sx {
            runs.push((sx as usize, sy as usize, (x - sx) as usize));
        }
        x = px;
        y = py;
    }
    if x > 0 {
        runs.push((0, 0, x as usize));
    }
    runs.reverse();
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(original: &str, rewritten: &str) -> String {
        let spans = align_rewrite(original, rewritten).expect("aligned");
        let mut out = String::new();
        let mut at = 0;
        for s in spans {
            out.push_str(&original[at..s.from.start]);
            out.push_str(&rewritten[s.to.clone()]);
            at = s.from.end;
        }
        out.push_str(&original[at..]);
        out
    }

    #[test]
    fn tokens_align_whole() {
        let changed = |o: &str, r: &str| -> Vec<(String, String)> {
            align_tokens(o, r)
                .unwrap()
                .into_iter()
                .map(|s| (o[s.from].to_owned(), r[s.to].to_owned()))
                .collect()
        };
        let pair = |a: &str, b: &str| (a.to_owned(), b.to_owned());
        assert_eq!(
            changed("John Smith, or Al", "[someone], or  [person]"),
            [pair("John Smith", "[someone]"), pair("Al", "[person]")]
        );
        assert_eq!(
            changed("张三和李四。", "**和**。"),
            [pair("张三", "**"), pair("李四", "**")]
        );
        assert_eq!(changed("ask Al", "ask [Al"), [pair("", "[")]);
        assert_eq!(changed("a  b", "a b"), []);
        // Of a name said twice, the one that was masked.
        let masked = [pair("Al Lee", "[P]")];
        assert_eq!(changed("Al Lee Al", "[P] Al"), masked);
        assert_eq!(changed("Al Al Lee", "Al [P]"), masked);
        let twice = [masked[0].clone(), masked[0].clone()];
        assert_eq!(
            changed("Al Al Lee and Al Lee Al", "Al [P] and [P] Al"),
            twice
        );
    }

    #[test]
    fn spans_cover_each_masked_value() {
        let o = "call 13812345678 or mail jane@x.io now";
        let r = "call 138****5678 or mail ****@x.io now";
        let spans = align_rewrite(o, r).unwrap();
        assert_eq!(spans.len(), 2);
        assert_eq!(&o[spans[0].from.clone()], "1234");
        assert_eq!(&r[spans[0].to.clone()], "****");
        assert_eq!(apply(o, r), r);
    }

    /// What was masked may repeat what was kept beside it.
    #[test]
    fn a_mask_over_repeated_characters_is_one_span() {
        for (o, r) in [
            ("call 18411845678 now", "call 184****5678 now"),
            ("call 13856785678 now", "call 138****5678 now"),
            ("id 1111111", "id 111***1"),
        ] {
            let spans = align_rewrite(o, r).unwrap_or_else(|| panic!("{o} -> {r}"));
            assert_eq!(spans.len(), 1, "{spans:?}");
            assert_eq!(apply(o, r), r);
        }
        // The same whatever the digits are.
        for n in 0..3u32.pow(7) {
            let digits: String = (0..7)
                .map(|i| char::from(b'0' + (n / 3u32.pow(i) % 3) as u8))
                .collect();
            let (o, r) = (
                format!("n {}{}", &digits, &digits[..4]),
                format!("n {}****{}", &digits[..3], &digits[..4]),
            );
            assert_eq!(apply(&o, &r), r);
        }
    }

    #[test]
    fn a_placeholder_sharing_a_character_stays_one_span() {
        let o = "n is here and john too";
        let r = "[name] is here and [name] too";
        let spans = align_rewrite(o, r).unwrap();
        assert_eq!(spans.len(), 2, "{spans:?}");
        assert_eq!(&o[spans[0].from.clone()], "n");
        assert_eq!(&o[spans[1].from.clone()], "john");
        assert_eq!(apply(o, r), r);
    }

    #[test]
    fn multibyte_text_aligns_on_char_boundaries() {
        let o = "联系张三，电话一三八";
        let r = "联系**，电话***";
        assert_eq!(apply(o, r), r);
    }

    #[test]
    fn text_added_ahead_of_the_original_is_not_a_rewrite_of_it() {
        assert_eq!(
            align_rewrite("the rest of it", "earlier text. the rest of it"),
            None
        );
        assert_eq!(align_rewrite("abc def", "abc XYZ def"), None);
    }

    #[test]
    fn removing_a_value_is_a_rewrite() {
        assert_eq!(apply("keep secret keep", "keep  keep"), "keep  keep");
    }

    #[test]
    fn a_rewrite_too_far_apart_for_a_diff_is_one_span() {
        let o: String = (0..3000)
            .map(|i| char::from(b'a' + (i % 26) as u8))
            .collect();
        let r: String = o.chars().map(|c| c.to_ascii_uppercase()).collect();
        let spans = align_rewrite(&o, &r).unwrap();
        assert_eq!(spans.len(), 1);
        assert_eq!(apply(&o, &r), r);
    }
}
