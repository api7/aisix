//! Several texts checked as one: joined by line breaks for one provider call,
//! and what the answer says about the whole read back per text.

/// The non-empty ones of several texts, one per line.
pub(crate) struct Joined {
    pub(crate) text: String,
    /// Per text joined: its index and its `start..end` in `text`, in chars.
    spans: Vec<(usize, usize, usize)>,
}

impl Joined {
    pub(crate) fn of(texts: &[String]) -> Self {
        let mut text = String::new();
        let mut spans = Vec::new();
        let mut at = 0;
        for (i, t) in texts.iter().enumerate().filter(|(_, t)| !t.is_empty()) {
            if !spans.is_empty() {
                text.push('\n');
                at += 1;
            }
            let end = at + t.chars().count();
            text.push_str(t);
            spans.push((i, at, end));
            at = end;
        }
        Self { text, spans }
    }

    /// The part of each text that chars `start..end` of the whole cover: the
    /// text's index and the range in it. Nothing for a range on a line break
    /// or past the end.
    pub(crate) fn parts(
        &self,
        start: usize,
        end: usize,
    ) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let first = self.spans.partition_point(|(_, _, e)| *e <= start);
        self.spans[first..]
            .iter()
            .take_while(move |(_, s, _)| *s < end)
            .map(move |&(i, s, e)| (i, start.max(s) - s, end.min(e) - s))
            .filter(|(_, s, e)| s < e)
    }
}

pub(crate) fn line_breaks(text: &str) -> usize {
    text.matches('\n').count()
}

/// Each text's rewrite, read off `rewritten`, the rewrite of `texts` joined by
/// line breaks. `None` when it has other line breaks than they had, so its
/// lines do not say whose they are.
pub(crate) fn by_lines(texts: &[String], rewritten: &str) -> Option<Vec<String>> {
    if let [_] = texts {
        return Some(vec![rewritten.to_owned()]);
    }
    let lines = texts.iter().map(|t| line_breaks(t) + 1).sum::<usize>();
    if line_breaks(rewritten) + 1 != lines {
        return None;
    }
    let mut lines = rewritten.split('\n');
    Some(
        texts
            .iter()
            .map(|text| {
                let own: Vec<&str> = lines.by_ref().take(line_breaks(text) + 1).collect();
                own.join("\n")
            })
            .collect(),
    )
}

/// The groups `texts` are checked in when an answer about all of them does not
/// say which one a mask is on: each on its own up to
/// [`crate::MAX_CONCURRENT_CALLS`] texts, that many groups above it. Only a
/// group with a mask that cannot be told apart either is divided again, so
/// the calls grow with the texts a mask is on.
pub(crate) fn groups(texts: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    let size = texts.div_ceil(crate::MAX_CONCURRENT_CALLS).max(1);
    (0..texts)
        .step_by(size)
        .map(move |from| from..(from + size).min(texts))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(all: &[&str]) -> Vec<String> {
        all.iter().map(|t| (*t).to_owned()).collect()
    }

    #[test]
    fn a_range_of_the_whole_is_read_per_text() {
        let all = texts(&["", "añb", "", "cd\ne", "f"]);
        let joined = Joined::of(&all);
        assert_eq!(joined.text, "añb\ncd\ne\nf");
        let parts = |s, e| joined.parts(s, e).collect::<Vec<_>>();
        assert_eq!(parts(1, 2), [(1, 1, 2)]);
        // Across the break between two texts, and one inside a text.
        assert_eq!(parts(2, 5), [(1, 2, 3), (3, 0, 1)]);
        assert_eq!(parts(4, 8), [(3, 0, 4)]);
        assert_eq!(parts(3, 4), []);
        assert_eq!(parts(9, 10), [(4, 0, 1)]);
        assert_eq!(parts(10, 12), []);
    }

    #[test]
    fn a_rewrite_is_read_by_line() {
        let all = texts(&["a", "b\nc", ""]);
        assert_eq!(by_lines(&all, "A\nb\nC\n"), Some(texts(&["A", "b\nC", ""])));
        assert_eq!(by_lines(&all, "A\nb C\n"), None);
        assert_eq!(by_lines(&all[..1], "A\nB"), Some(texts(&["A\nB"])));
    }

    #[test]
    fn groups_cover_every_text_once() {
        for n in [0, 1, 7, 8, 9, 100, 2048] {
            let all: Vec<usize> = groups(n).flatten().collect();
            assert_eq!(all, (0..n).collect::<Vec<_>>());
            assert!(groups(n).count() <= crate::MAX_CONCURRENT_CALLS);
            assert!(n > 8 || groups(n).all(|g| g.len() == 1));
        }
    }
}
