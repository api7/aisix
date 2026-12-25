//! Counting the values a service replaced, for a service that lists each
//! distinct value once and returns the text rewritten, without positions.

use std::collections::HashSet;

/// How many of each of `values`, distinct ones, `text` lost in `rewrite`.
///
/// The two are read side by side: what differs has to be one of the values,
/// and where several fit, one inside another, it is the shortest whose
/// surroundings are still there. When the difference is not made of `values`
/// alone, each is counted by how much less often it occurs.
pub(crate) fn replaced(text: &str, rewrite: &str, values: &[&str]) -> Vec<u32> {
    let mut spans: Vec<Span> = values
        .iter()
        .enumerate()
        .flat_map(|(value, v)| {
            text.match_indices(v).map(move |(start, v)| Span {
                start,
                end: start + v.len(),
                value,
            })
        })
        .collect();
    spans.sort_unstable_by_key(|s| (s.end - s.start, s.start));
    let mut reading = Reading {
        text,
        rewrite,
        spans,
        seen: HashSet::new(),
        taken: Vec::new(),
    };
    if reading.read(0, 0) {
        let mut counts = vec![0; values.len()];
        for value in reading.taken {
            counts[value] += 1;
        }
        return counts;
    }
    occurrences(text, values)
        .into_iter()
        .zip(occurrences(rewrite, values))
        .map(|(had, has)| had.saturating_sub(has))
        .collect()
}

/// How often each of `values` occurs in `text`, not counting one inside a
/// longer one.
pub(crate) fn occurrences(text: &str, values: &[&str]) -> Vec<u32> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(values[i].len()));
    let mut text = text.to_owned();
    let mut counts = vec![0; values.len()];
    for i in order {
        let n = text.matches(values[i]).count();
        if n > 0 {
            counts[i] = u32::try_from(n).unwrap_or(u32::MAX);
            text = text.replace(values[i], "\0");
        }
    }
    counts
}

/// Where one of the values is in the text.
struct Span {
    start: usize,
    end: usize,
    value: usize,
}

/// Bounds the work on a rewrite that cannot be read; a text that can takes
/// about one step per value replaced.
const MAX_STEPS: usize = 4096;

struct Reading<'a> {
    text: &'a str,
    rewrite: &'a str,
    /// Shortest first.
    spans: Vec<Span>,
    seen: HashSet<(usize, usize)>,
    /// The value of each span found replaced.
    taken: Vec<usize>,
}

impl Reading<'_> {
    /// Whether `rewrite[j..]` is `text[i..]` with some of the spans replaced.
    fn read(&mut self, i: usize, j: usize) -> bool {
        if self.seen.len() >= MAX_STEPS || !self.seen.insert((i, j)) {
            return false;
        }
        let (text, rewrite) = (self.text, self.rewrite);
        let same = common_prefix(&text[i..], &rewrite[j..]);
        let at = i + same;
        if at == text.len() && j + same == rewrite.len() {
            return true;
        }
        for s in 0..self.spans.len() {
            let Span { start, end, value } = self.spans[s];
            // It covers the first difference.
            if start < i || start > at || end < at || (end == at && at < text.len()) {
                continue;
            }
            self.taken.push(value);
            if end == text.len() {
                return true;
            }
            let from = j + (start - i);
            let next = text[end..].chars().next();
            let adjacent = self.spans.iter().any(|s| s.start == end);
            for (k, c) in rewrite[from..].char_indices() {
                if (adjacent || Some(c) == next) && self.read(end, from + k) {
                    return true;
                }
            }
            self.taken.pop();
        }
        false
    }
}

/// The length in bytes of what `a` and `b` both start with.
fn common_prefix(a: &str, b: &str) -> usize {
    a.chars()
        .zip(b.chars())
        .take_while(|(a, b)| a == b)
        .map(|(c, _)| c.len_utf8())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    const PHONE: &str = "13812345678";
    const MAIL: &str = "13812345678@163.com";

    /// Texts and rewrites as the real service answered them.
    #[test]
    fn every_replaced_value_is_counted_for_what_it_was() {
        for (text, rewrite, values, counts) in [
            // Repeated.
            ("a@x.cn or a@x.cn", "[E] or [E]", &["a@x.cn"][..], &[2][..]),
            // The number inside the address was replaced, not the address.
            (
                "13812345678@163.com then 13812345678",
                "[P]@163.com then [P]",
                &[MAIL, PHONE],
                &[0, 2],
            ),
            // The address was, and the number beside it.
            (
                "13812345678@163.com then 13812345678",
                "[E] then [P]",
                &[PHONE, MAIL],
                &[1, 1],
            ),
            // One value the start or the end of another of the same label.
            (
                "jane@163.com and mary.jane@163.com and jane@163.com.cn",
                "[E] and [E] and [E]",
                &["jane@163.com.cn", "mary.jane@163.com", "jane@163.com"],
                &[1, 1, 1],
            ),
            // Inside a longer number that was left.
            (
                "call 13812345678, order 991381234567800",
                "call [P], order 991381234567800",
                &[PHONE],
                &[1],
            ),
            // The replacement is in the text already, or starts as the value.
            ("[E] a@x.cn", "[E] [E]", &["a@x.cn"], &[1]),
            ("tel 13812345678.", "tel 138****5678.", &[PHONE], &[1]),
            // Side by side.
            (
                "张三李四张三",
                "【名】【名】【名】",
                &["张三", "李四"],
                &[2, 1],
            ),
            // Nothing replaced.
            ("a@x.cn", "a@x.cn", &["a@x.cn"], &[0]),
            // Something else was too: by how much less often each occurs.
            ("Ann a@x.cn, a@x.cn", "[N] [E], [E]", &["a@x.cn"], &[2]),
        ] {
            assert_eq!(replaced(text, rewrite, values), counts, "{text}");
        }
    }

    #[test]
    fn a_rewrite_that_cannot_be_read_takes_bounded_work() {
        let text = "7 ".repeat(1000);
        let rewrite = format!("{}?", "[N] ".repeat(1000));
        assert_eq!(replaced(&text, &rewrite, &["7"]), [1000]);
    }

    #[test]
    fn a_value_inside_a_longer_one_does_not_occur_beside_it() {
        assert_eq!(
            occurrences("13812345678@163.com 13812345678", &[PHONE, MAIL]),
            [1, 1]
        );
    }
}
