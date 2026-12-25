//! Carrying a masked transcript onto the fields of a `verbose_json` answer that
//! repeat it: `words[].word`, a segment's `tokens`, and the segments a value
//! spans.
//!
//! Only `text` and `segments[].text` are checked. The rest is made to follow
//! them, and what cannot be made to follow is emptied: nothing goes out that
//! the text beside it no longer says.

use aisix_guardrails::{align_tokens, RewriteSpan};
use serde_json::Value;

/// The transcript texts of an answer.
pub(crate) struct Texts {
    text: Option<String>,
    segments: Vec<String>,
}

impl Texts {
    pub(crate) fn of(json: &Value) -> Self {
        Self {
            text: json.get("text").and_then(Value::as_str).map(str::to_owned),
            segments: segments(json)
                .iter()
                .map(|s| str_at(s, "text").to_owned())
                .collect(),
        }
    }
}

fn segments(json: &Value) -> &[Value] {
    json.get("segments")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

fn str_at<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or_default()
}

/// Make every field of `json` that repeats the transcript say what its
/// rewritten texts say. `before` is what they said. An entry stays only when
/// it says exactly what the masked text says: whatever cannot be told to do so
/// is emptied, and no attempt is made to reconcile fields that disagree.
pub(crate) fn follow(json: &mut Value, before: &Texts) {
    let own = Texts::of(json);
    let text = before.text.as_deref().zip(own.text.as_deref());
    if let Some((old, new)) = text.filter(|(old, new)| old != new) {
        // A value may start in one segment and end in the next, where only
        // the whole text shows it.
        match carry(old, new, &before.segments) {
            // Each segment's own check already says it.
            _ if same_but_spacing(new, &own.segments.concat()) => {}
            Some(carried) => {
                let segments = json.get_mut("segments").and_then(Value::as_array_mut);
                for (i, segment) in segments.into_iter().flatten().enumerate() {
                    if own.segments[i] == carried[i] {
                        continue;
                    }
                    let unmasked = own.segments[i] == before.segments[i];
                    let text = if unmasked { carried[i].as_str() } else { "" };
                    segment["text"] = Value::from(text);
                }
            }
            None => empty(json, "segments"),
        }
    }
    let after = Texts::of(json);
    if let Some(Value::Array(segments)) = json.get_mut("segments") {
        for (segment, (old, new)) in segments
            .iter_mut()
            .zip(before.segments.iter().zip(&after.segments))
        {
            if old != new {
                empty(segment, "tokens");
                empty(segment, "logprobs");
                follow_words(segment, old, new, None);
            }
        }
    }
    let joined = after.segments.join("\n");
    match text {
        Some((old, new)) if old != new || before.segments != after.segments => {
            let segments = (!after.segments.is_empty()).then_some(joined.as_str());
            follow_words(json, old, new, segments);
        }
        None if before.segments != after.segments => {
            follow_words(json, &before.segments.join("\n"), &joined, None);
        }
        _ => {}
    }
}

fn same_but_spacing(a: &str, b: &str) -> bool {
    let said = |s: &'_ str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
    said(a) == said(b)
}

fn empty(at: &mut Value, key: &str) {
    if let Some(v) = at.get_mut(key).filter(|v| !v.is_null()) {
        *v = Value::Array(Vec::new());
    }
}

/// Rewrite `at.words`, which say `old`, as `new`. The list is emptied when it
/// does not, or when what comes out is not what `beside` says as well.
fn follow_words(at: &mut Value, old: &str, new: &str, beside: Option<&str>) {
    let Some(list) = at.get("words").filter(|v| !v.is_null()) else {
        return;
    };
    let carried = (|| {
        let words: Vec<String> = list
            .as_array()?
            .iter()
            .map(|w| Some(w.get("word")?.as_str()?.to_owned()))
            .collect::<Option<_>>()?;
        let carried = carry(old, new, &words)?;
        if let Some(beside) = beside {
            locate(beside, &carried)?;
        }
        Some(carried)
    })();
    match (carried, at.get_mut("words").and_then(Value::as_array_mut)) {
        (Some(carried), Some(list)) => {
            for (entry, word) in list.iter_mut().zip(carried) {
                entry["word"] = Value::String(word);
            }
        }
        _ => empty(at, "words"),
    }
}

/// `parts`, which say `old` one after the other, as they say `new`: what
/// replaces several parts goes on the first of them and leaves the others
/// empty, unless it has a piece for each. `None` unless the parts say all of
/// `old`, and what is returned all of `new`, punctuation and spacing aside.
fn carry(old: &str, new: &str, parts: &[String]) -> Option<Vec<String>> {
    let places = locate(old, parts)?;
    let spans = align_tokens(old, new)?;
    let within = |s: &RewriteSpan, at: usize| s.from.contains(&at);
    // What goes into each part, and before which place of `old`.
    let mut added: Vec<Vec<(usize, String)>> = vec![Vec::new(); parts.len()];
    // The part that took what replaced a part, where that is another one.
    let mut taken_by: Vec<Option<usize>> = vec![None; parts.len()];
    for span in &spans {
        let piece = &new[span.to.clone()];
        let said = |i: &usize| places[*i].iter().flatten().any(|at| within(span, *at));
        let over: Vec<usize> = (0..parts.len()).filter(said).collect();
        let Some(&first) = over.first() else {
            if !span.from.is_empty() && !piece.contains(char::is_alphanumeric) {
                // Punctuation the parts do not have.
                continue;
            }
            let next = (0..parts.len())
                .find(|i| places[*i].iter().flatten().any(|at| *at >= span.from.end));
            let last = (0..parts.len())
                .rfind(|i| places[*i].iter().flatten().any(|at| *at < span.from.start));
            let after = new[span.to.end..].starts_with(char::is_whitespace);
            let before = new[..span.to.start].ends_with(char::is_whitespace);
            let gap = |spaced: bool| if spaced { " " } else { "" };
            let (to, piece) = match (last, next) {
                (_, Some(next)) if !after || last.is_none() => {
                    (next, format!("{piece}{}", gap(after)))
                }
                (last, _) => (last?, format!("{}{piece}", gap(before))),
            };
            added[to].push((span.from.start, piece));
            continue;
        };
        let units: Vec<&str> = piece.split_whitespace().collect();
        if units.len() == over.len() && units.iter().all(|u| is_closed(u)) {
            for (i, unit) in over.into_iter().zip(units) {
                added[i].push((span.from.start, unit.to_owned()));
            }
        } else {
            added[first].push((span.from.start, piece.to_owned()));
            for i in &over[1..] {
                taken_by[*i] = Some(first);
            }
        }
    }
    let mut out: Vec<String> = Vec::with_capacity(parts.len());
    for (i, part) in parts.iter().enumerate() {
        let masked = |at: usize| spans.iter().position(|s| within(s, at));
        let mut text = String::new();
        let mut pending = added[i].iter().peekable();
        let mut space = String::new();
        let mut previous = None;
        for (c, place) in part.chars().zip(&places[i]) {
            let Some(at) = *place else {
                space.push(c);
                continue;
            };
            let span = masked(at);
            // Spaces inside a masked value go with it.
            if previous.is_none() || span.is_none() || previous != Some(span) {
                text.push_str(&space);
            }
            space.clear();
            while let Some((_, piece)) = pending.next_if(|(before, _)| *before <= at) {
                text.push_str(piece);
            }
            if span.is_none() {
                text.push(c);
            }
            previous = Some(span);
        }
        pending.for_each(|(_, piece)| text.push_str(piece));
        text.push_str(&space);
        if text != *part && text.trim().is_empty() {
            text.clear();
        }
        // The mark after a value belongs after what replaced it.
        if let Some(first) = taken_by[i].filter(|_| added[i].is_empty()) {
            if !text.contains(char::is_alphanumeric) {
                out[first].push_str(text.trim());
                text.clear();
            }
        }
        out.push(text);
    }
    locate(new, &out)?;
    Some(out)
}

/// Whether every bracket of `unit` is closed in it, so that it is no part of
/// a longer placeholder.
fn is_closed(unit: &str) -> bool {
    ["[]", "<>", "{}", "()", "［］", "【】", "（）", "《》"]
        .iter()
        .all(|pair| {
            let count = |n: usize| {
                unit.chars()
                    .filter(|c| pair.chars().nth(n) == Some(*c))
                    .count()
            };
            count(0) == count(1)
        })
}

/// Where in `text` each character of `parts` is, `None` for whitespace.
/// `None` unless the parts say the text from start to end: a part may lack a
/// mark the text has, and nothing else may differ.
fn locate(text: &str, parts: &[String]) -> Option<Vec<Vec<Option<usize>>>> {
    let mut rest = text
        .char_indices()
        .filter(|(_, c)| !c.is_whitespace())
        .peekable();
    let mut places = Vec::with_capacity(parts.len());
    for part in parts {
        let mut of_part = Vec::with_capacity(part.len());
        for c in part.chars() {
            if c.is_whitespace() {
                of_part.push(None);
                continue;
            }
            loop {
                let (at, found) = rest.next()?;
                if found == c {
                    of_part.push(Some(at));
                    break;
                }
                if found.is_alphanumeric() {
                    return None;
                }
            }
        }
        places.push(of_part);
    }
    (!rest.any(|(_, c)| c.is_alphanumeric())).then_some(places)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn carried(old: &str, new: &str, words: &[&str]) -> Option<Vec<String>> {
        let words: Vec<String> = words.iter().map(|w| (*w).to_owned()).collect();
        carry(old, new, &words)
    }

    #[test]
    fn a_mask_goes_on_the_words_it_covers() {
        for (old, new, words, want) in [
            (
                "Hi, this is Dana Whitfield, and I called.",
                "Hi, this is [PERSON], and I called.",
                vec![
                    "Hi,",
                    "this",
                    "is",
                    "Dana",
                    "Whitfield,",
                    "and",
                    "I",
                    "called.",
                ],
                vec!["Hi,", "this", "is", "[PERSON],", "", "and", "I", "called."],
            ),
            // The same without the marks, and with the space a word starts with.
            (
                "Call 555-0100, John Smith.",
                "Call [PHONE NUMBER], [PERSON].",
                vec![" Call", " 555", "0100", " John", " Smith"],
                vec![" Call", " [PHONE NUMBER]", "", " [PERSON]", ""],
            ),
            // A piece for each word, and a mask of part of a word.
            (
                "John Smith, 13812345678",
                "J*** S****, 138****5678",
                vec!["John", "Smith,", "13812345678"],
                vec!["J***", "S****,", "138****5678"],
            ),
            // The value that is said again elsewhere stays there.
            (
                "John Smith John",
                "[PERSON] John",
                vec!["John", "Smith", "John"],
                vec!["[PERSON]", "", "John"],
            ),
            (
                "John John Smith",
                "John [PERSON]",
                vec!["John", "John", "Smith"],
                vec!["John", "[PERSON]", ""],
            ),
            // A removed value, and one put in brackets.
            (
                "ask Al now",
                "ask now",
                vec!["ask", "Al", "now"],
                vec!["ask", "", "now"],
            ),
            (
                "ask Al now",
                "ask [Al] now",
                vec!["ask", "Al", "now"],
                vec!["ask", "[Al]", "now"],
            ),
            // No spaces between the words.
            (
                "联系张三和李四，电话13812345678。",
                "联系**和**，电话[电话]。",
                vec!["联系", "张", "三", "和", "李四", "电话", "138", "12345678"],
                vec!["联系", "**", "", "和", "**", "电话", "[电话]", ""],
            ),
            (
                "田中さんです",
                "[氏名]さんです",
                vec!["田中", "さん", "です"],
                vec!["[氏名]", "さん", "です"],
            ),
        ] {
            assert_eq!(carried(old, new, &words).unwrap(), want, "{new}");
        }
    }

    #[test]
    fn words_that_do_not_say_the_text_are_not_carried() {
        let (old, new) = ("mail zoe@example.com now", "mail [EMAIL] now");
        // Said another way, more, less, and in another order.
        for words in [
            vec!["mail", "zoe", "at", "example", "dot", "com", "now"],
            vec!["mail", "zoe@example.com", "now", "zoe@example.com"],
            vec!["mail", "zoe@example.com"],
            vec!["now", "zoe@example.com", "mail"],
            vec!["mail", "zoe@example.com", "€", "now"],
            vec![],
        ] {
            assert_eq!(carried(old, new, &words), None, "{words:?}");
        }
        // The rewrite is of something the words do not have.
        assert_eq!(carried("pay €", "pay [CURRENCY] now", &[]), None);
    }

    /// Whatever is masked, a word list that is returned says what the text
    /// says.
    #[test]
    fn carried_words_never_say_more_than_the_text() {
        let words = [
            "Ann", "Lee,", "(Bo)", "1-2", "Ann", "a.b@c.io", "李四", "end.",
        ];
        let old = words.join(" ");
        for from in 0..words.len() {
            for to in from + 1..=words.len() {
                for mask in ["", "[X]", "[A B]", "***", "Ann", "* *", "李"] {
                    let mut masked = words.to_vec();
                    masked.splice(from..to, [mask]);
                    let new = masked.join(" ");
                    let out = carried(&old, &new, &words).unwrap_or_else(|| panic!("{new}"));
                    assert_eq!(out.len(), words.len());
                    let letters =
                        |s: &str| -> String { s.chars().filter(|c| c.is_alphanumeric()).collect() };
                    assert_eq!(letters(&out.concat()), letters(&new), "{out:?}");
                }
            }
        }
    }

    #[test]
    fn every_field_that_repeats_the_text_follows_it() {
        let words = |words: &[&str]| -> Value {
            words
                .iter()
                .enumerate()
                .map(|(i, w)| json!({"word": w, "start": i, "end": i + 1, "p": 0.5}))
                .collect()
        };
        let mut body = json!({
            "text": "I am John Smith. Bye",
            "segments": [
                {"text": " I am John", "tokens": [1, 2], "words": words(&["I", "am", "John"])},
                {"text": " Smith.", "tokens": [3]},
                {"text": " Bye", "tokens": [4]}
            ],
            "words": words(&["I", "am", "John", "Smith", "Bye"])
        });
        let before = Texts::of(&body);
        body["text"] = json!("I am [NAME]. Bye");
        follow(&mut body, &before);
        assert_eq!(
            body,
            json!({
                "text": "I am [NAME]. Bye",
                "segments": [
                    {"text": " I am [NAME].", "tokens": [], "words": words(&["I", "am", "[NAME].", ])},
                    {"text": "", "tokens": []},
                    {"text": " Bye", "tokens": [4]}
                ],
                "words": words(&["I", "am", "[NAME]", "", "Bye"])
            })
        );
    }

    #[test]
    fn words_that_cannot_follow_are_emptied() {
        let masked = |segment: &str, words: Value| {
            let mut body = json!({
                "text": "Al is in Rome",
                "segments": [{"text": "Al is in Rome"}],
                "words": words
            });
            let before = Texts::of(&body);
            body["text"] = json!("[P] is in Rome");
            body["segments"][0]["text"] = json!(segment);
            follow(&mut body, &before);
            body["words"].take()
        };
        let words = json!([{"word": "Al"}, {"word": "is"}, {"word": "in"}, {"word": "Rome"}]);
        assert_eq!(
            masked("[P] is in Rome", words.clone()),
            json!([{"word": "[P]"}, {"word": "is"}, {"word": "in"}, {"word": "Rome"}])
        );
        // An entry that cannot be read.
        assert_eq!(
            masked("[P] is in Rome", json!(["Al", "is", "in", "Rome"])),
            json!([])
        );
        assert_eq!(masked("[P] is in Rome", json!({"0": "Al"})), json!([]));
        assert_eq!(masked("[P] is in Rome", Value::Null), Value::Null);
    }

    /// The segments of `texts`, after a check that rewrote the text and the
    /// segments to `text` and `own`.
    fn segments_of(old: &str, texts: &[&str], text: &str, own: &[&str]) -> Value {
        let list = |texts: &[&str]| -> Value {
            texts
                .iter()
                .map(|t| json!({"text": t, "tokens": [1]}))
                .collect()
        };
        let mut body = json!({"text": old, "segments": list(texts)});
        let before = Texts::of(&body);
        body["text"] = json!(text);
        body["segments"] = list(own);
        follow(&mut body, &before);
        let segments = body["segments"].as_array().unwrap();
        segments.iter().map(|s| s["text"].clone()).collect()
    }

    /// Segments that do not say the text are not reconciled with it.
    #[test]
    fn segments_that_cannot_follow_are_emptied() {
        let old = "card 4111 1111 1111 1111 ok bye";
        let texts = ["card 4111 1111", "1111 1111 okay", "bye"];
        let segments = |text: &str, own: &[&str]| segments_of(old, &texts, text, own);
        assert_eq!(segments("card [CARD] ok bye", &texts), json!([]));
        assert_eq!(
            segments(
                "card 4111 1111 1111 1111 ok [X]",
                &[texts[0], texts[1], "[X]"]
            ),
            json!([])
        );
        // A value of marks alone.
        let marks = ["pw !@", "#$ okay"];
        assert_eq!(
            segments_of("pw !@#$ ok", &marks, "pw [X] ok", &marks),
            json!([])
        );
        // Other values lost, though the same letters.
        assert_eq!(
            segments_of(
                "a-b, ab x",
                &["a-b, ab", "y"],
                "[X], ab x",
                &["a-b, [X]", "y"]
            ),
            json!([])
        );
    }

    /// Values side by side, where the text alone does not tell which segment
    /// has which placeholder.
    #[test]
    fn segments_masked_as_the_text_was_stay() {
        for (texts, own) in [
            (
                [" Call 5550100", " Ann now."],
                [" Call [PHONE NUMBER]", " [PERSON] now."],
            ),
            (["我是张三", "李四在这里"], ["我是[姓名]", "[姓名]在这里"]),
            ([" ask Al now.", " Bye."], [" ask [Al] now.", " Bye."]),
            ([" ask Al now.", " Bye."], [" ask now.", " Bye."]),
        ] {
            let kept = segments_of(&texts.concat(), &texts, &own.concat(), &own);
            assert_eq!(kept, json!(own));
        }
    }

    /// The text and a segment each masked something else in it.
    #[test]
    fn a_segment_masked_another_way_is_emptied() {
        let old = "Ask Ann or Bob Lee now. Bye";
        let one = |text: &str, own: &str| {
            segments_of(
                old,
                &["Ask Ann or Bob Lee now.", "Bye"],
                text,
                &[own, "Bye"],
            )
        };
        let text = "Ask Ann or [P] now. Bye";
        assert_eq!(
            one(text, "Ask Ann or [P] now."),
            json!(["Ask Ann or [P] now.", "Bye"])
        );
        assert_eq!(one(text, "Ask [P] or Bob Lee now."), json!(["", "Bye"]));
        assert_eq!(one(text, "Ask [P] or [P] now."), json!(["", "Bye"]));
        // Masked in the segment alone, it stays so.
        assert_eq!(
            one(old, "Ask [P] or Bob Lee now."),
            json!(["Ask [P] or Bob Lee now.", "Bye"])
        );
    }

    /// Too many changes to compare: segments that say the masked text exactly
    /// stay, the words are emptied.
    #[test]
    fn a_text_with_too_many_masks_keeps_segments_that_say_it() {
        let texts = |name: &str| -> Vec<String> {
            (0..400)
                .map(|i| format!(" line {i} by {name} Lee."))
                .collect()
        };
        let list =
            |texts: &[String]| -> Value { texts.iter().map(|t| json!({ "text": t })).collect() };
        let (old, new) = (texts("Ann"), texts("[A] [B]"));
        let said = |own: &[String]| {
            let words: Vec<Value> = old
                .concat()
                .split(' ')
                .map(|w| json!({ "word": w }))
                .collect();
            let mut body = json!({"text": old.concat(), "segments": list(&old), "words": words});
            let before = Texts::of(&body);
            body["text"] = json!(new.concat());
            body["segments"] = list(own);
            follow(&mut body, &before);
            assert_eq!(body["words"], json!([]));
            body["segments"].take()
        };
        assert_eq!(said(&new), list(&new));
        let mut one_left = new.clone();
        one_left[7] = old[7].clone();
        assert_eq!(said(&one_left), json!([]));
    }

    /// The words that say the text follow it, whatever became of the segments.
    #[test]
    fn words_follow_the_text_when_the_segments_cannot() {
        let mut body = json!({
            "text": "card 4111 1111 ok",
            "segments": [{"text": "card 4111"}, {"text": "1111 okay"}],
            "words": [{"word": "card"}, {"word": "4111"}, {"word": "1111"}, {"word": "ok"}]
        });
        let before = Texts::of(&body);
        body["text"] = json!("card [C] ok");
        follow(&mut body, &before);
        assert_eq!(
            body,
            json!({
                "text": "card [C] ok",
                "segments": [],
                "words": [{"word": "card"}, {"word": "[C]"}, {"word": ""}, {"word": "ok"}]
            })
        );
    }

    /// Without a whole text, the segments are what the words repeat.
    #[test]
    fn words_follow_the_segments_alone() {
        let mut body = json!({
            "segments": [{"text": "Al is"}, {"text": "in Rome"}],
            "words": [{"word": "Al"}, {"word": "is"}, {"word": "in"}, {"word": "Rome"}]
        });
        let before = Texts::of(&body);
        body["segments"][1]["text"] = json!("in [CITY]");
        follow(&mut body, &before);
        assert_eq!(
            body["words"],
            json!([{"word": "Al"}, {"word": "is"}, {"word": "in"}, {"word": "[CITY]"}])
        );
    }

    /// What is masked in a segment and not in the text is not left in the
    /// words.
    #[test]
    fn a_value_only_a_segment_masks_empties_the_words() {
        let mut body = json!({
            "text": "Al is in Rome",
            "segments": [{"text": "Al is in Rome"}],
            "words": [{"word": "Al"}, {"word": "is"}, {"word": "in"}, {"word": "Rome"}]
        });
        let before = Texts::of(&body);
        body["segments"][0]["text"] = json!("Al is in [CITY]");
        follow(&mut body, &before);
        assert_eq!(body["words"], json!([]));
    }
}
