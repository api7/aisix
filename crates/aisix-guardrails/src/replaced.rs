//! Counting the values a service replaced, for a service that lists each
//! distinct value once and returns the text rewritten, without positions.

use std::collections::HashSet;

/// How many of each of `values`, distinct ones, `text` lost in `rewrite`.
///
/// The two are read side by side: what differs has to be one of the values.
/// The reading that replaces the fewest is taken, and of those the one with
/// the shorter value first, since a value inside another is replaced alone
/// when its surroundings are still there. When the difference is not made of
/// `values` alone, each is counted by how much less often it occurs.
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

/// Bounds the work on a rewrite that cannot be read, or in too many ways.
const MAX_STEPS: usize = 4096;

/// The value of each span of `text` that `rewrite` replaced, searched breadth
/// first by the number of them.
fn read(text: &str, rewrite: &str, values: &[&str]) -> Option<Vec<usize>> {
    // Where each value is, shortest first.
    let mut spans: Vec<(usize, usize, usize)> = values
        .iter()
        .enumerate()
        .flat_map(|(value, v)| {
            text.match_indices(v)
                .map(move |(start, v)| (start, start + v.len(), value))
        })
        .collect();
    spans.sort_unstable_by_key(|(start, end, _)| (end - start, *start));
    let starts: HashSet<usize> = spans.iter().map(|(start, ..)| *start).collect();
    // How far both are read, and the step and value that led there.
    let mut steps = vec![(0, 0, 0, None)];
    let mut seen = HashSet::from([(0, 0)]);
    let mut next = 0;
    while let Some(&(i, j, _, _)) = steps.get(next) {
        let same = common_prefix(&text[i..], &rewrite[j..]);
        let at = i + same;
        if at == text.len() && j + same == rewrite.len() {
            let mut taken = Vec::new();
            while let (_, _, from, Some(value)) = steps[next] {
                taken.push(value);
                next = from;
            }
            return Some(taken);
        }
        for &(start, end, value) in &spans {
            // It covers the first difference.
            if start < i || start > at || end < at || (end == at && at < text.len()) {
                continue;
            }
            let from = j + (start - i);
            let after = text[end..].chars().next();
            let ends = rewrite[from..]
                .char_indices()
                .filter(|(_, c)| after == Some(*c) || (after.is_some() && starts.contains(&end)))
                .map(|(k, _)| from + k)
                .chain(after.is_none().then_some(rewrite.len()));
            for k in ends {
                if seen.insert((end, k)) {
                    if seen.len() > MAX_STEPS {
                        return None;
                    }
                    steps.push((end, k, next, Some(value)));
                }
            }
        }
        next += 1;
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
