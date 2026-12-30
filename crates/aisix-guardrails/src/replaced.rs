//! Counting the values a service replaced, for a service that lists each
//! distinct value once and returns the text rewritten, without positions.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// How many of each of `values`, distinct ones, `text` lost in `rewrite`.
///
/// The two are read side by side: what differs has to be one of the values.
/// The reading that leaves the most of `text` standing is taken, so that of a
/// value and one inside it the inner one counts when its surroundings are
/// still there, and of those the one with the fewest values. When the
/// difference is not made of `values` alone, each is counted by how much less
/// often it occurs.
pub(crate) fn replaced(text: &str, rewrite: &str, values: &[&str]) -> Vec<u32> {
    if let Some(taken) = read(text, rewrite, values) {
        let mut counts = vec![0; values.len()];
        for value in taken {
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
    order.sort_by_key(|&i| Reverse(values[i].len()));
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

/// Bounds the work on a rewrite that can be read in too many ways, or in none.
const MAX_TRIES: usize = 100_000;

/// No replacement is longer than this, in characters, or has a line break.
const MAX_REPLACEMENT: usize = 64;

/// One reading up to `text[..i]` and `rewrite[..j]`.
struct Step {
    i: usize,
    j: usize,
    /// The value replaced last, and the step before it.
    last: Option<(usize, usize)>,
}

/// The value of each span of `text` that `rewrite` replaced: a shortest path
/// by the length replaced, then by the number of spans.
fn read(text: &str, rewrite: &str, values: &[&str]) -> Option<Vec<usize>> {
    let mut spans: Vec<(usize, usize, usize)> = values
        .iter()
        .enumerate()
        .flat_map(|(value, v)| {
            text.match_indices(v)
                .map(move |(start, v)| (start, start + v.len(), value))
        })
        .collect();
    spans.sort_unstable();
    // The last start of a span that a difference first seen at each place
    // can be in; one at the end of the text is in a span that ends there.
    let mut covered: Vec<Option<usize>> = vec![None; text.len() + 1];
    for &(start, end, _) in &spans {
        let to = end + usize::from(end == text.len());
        covered[start..to].fill(Some(start));
    }
    let done = |i: usize, j: usize| i == text.len() && j == rewrite.len();
    let read_on = |i: usize, j: usize| {
        let same = common_prefix(&text[i..], &rewrite[j..]);
        (i + same, j + same)
    };
    let mut steps = vec![Step {
        i: 0,
        j: 0,
        last: None,
    }];
    let mut costs = HashMap::from([((0, 0), (0, 0))]);
    let mut open = BinaryHeap::from([Reverse(((0, 0), 0))]);
    let mut settled = HashSet::new();
    let mut tries = 0;
    while let Some(Reverse(((length, count), step))) = open.pop() {
        let Step { i, j, .. } = steps[step];
        if !settled.insert((i, j)) {
            continue;
        }
        let (at, to) = read_on(i, j);
        if done(at, to) {
            let mut taken = Vec::new();
            let mut last = steps[step].last;
            while let Some((value, before)) = last {
                taken.push(value);
                last = steps[before].last;
            }
            return Some(taken);
        }
        for &(start, end, value) in &spans {
            if start < i || start > at || end < at || (end == at && at < text.len()) {
                continue;
            }
            let cost = (length + end - start, count + 1);
            let from = j + (start - i);
            let replacement = rewrite[from..]
                .chars()
                .take(MAX_REPLACEMENT)
                .take_while(|c| *c != '\n');
            let mut k = from;
            let ends = std::iter::once(from).chain(replacement.map(|c| {
                k += c.len_utf8();
                k
            }));
            // What follows is there, or is replaced as well.
            let next = text[end..].chars().next();
            let adjacent = covered[end].is_some_and(|start| start == end);
            for k in ends {
                if !adjacent && rewrite[k..].chars().next() != next {
                    continue;
                }
                tries += 1;
                if tries > MAX_TRIES {
                    return None;
                }
                let (at, to) = read_on(end, k);
                if !done(at, to) && covered[at].is_none_or(|start| start < end) {
                    continue;
                }
                let best = costs.entry((end, k)).or_insert((usize::MAX, 0));
                if cost < *best {
                    *best = cost;
                    open.push(Reverse((cost, steps.len())));
                    steps.push(Step {
                        i: end,
                        j: k,
                        last: Some((value, step)),
                    });
                }
            }
        }
    }
    None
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
            // Side by side with one that was left.
            ("张三李四", "【名】李四", &["张三", "李四"], &[1, 0]),
            (
                "张三1381234567800，13812345678",
                "【姓名】1381234567800，【手机号】",
                &["张三", PHONE],
                &[1, 1],
            ),
            // One value made of two others.
            (
                "住北京市朝阳区。",
                "住【地址】。",
                &["北京市", "朝阳区", "北京市朝阳区"],
                &[0, 0, 1],
            ),
            // Its parts, with what is between them still there.
            (
                "住北京市 朝阳区。",
                "住【地址】 【地址】。",
                &["北京市", "朝阳区", "北京市 朝阳区"],
                &[1, 1, 0],
            ),
            // The replacement has what follows the value in it.
            ("a@x.cn a@x.cn", "[E MAIL] a@x.cn", &["a@x.cn"], &[1]),
            // Nothing replaced.
            ("a@x.cn", "a@x.cn", &["a@x.cn"], &[0]),
            // Something else was too: by how much less often each occurs.
            ("Ann a@x.cn, a@x.cn", "[N] [E], [E]", &["a@x.cn"], &[2]),
        ] {
            assert_eq!(replaced(text, rewrite, values), counts, "{text}");
        }
    }

    /// A text of the largest size one call takes, dense with values.
    #[test]
    fn the_inner_value_is_told_in_a_long_text() {
        for end in ["\n", " "] {
            let (mut text, mut rewrite) = (String::new(), String::new());
            let mails: Vec<String> = (0..80).map(|i| format!("138123456{i:02}@qq.com")).collect();
            for mail in &mails {
                text += &format!("{mail}{end}");
                rewrite += &format!("【手机号（中国内地）】@qq.com{end}");
            }
            let mut values: Vec<&str> = mails.iter().map(String::as_str).collect();
            values.extend(mails.iter().map(|m| &m[..11]));
            let counts = replaced(&text, &rewrite, &values);
            assert_eq!(counts, [[0; 80], [1; 80]].concat());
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
