//! The log line of a gateway whose stderr is no terminal, which is every
//! real deployment.
//!
//! It writes the same bytes as `tracing_subscriber`'s default format. That
//! one sends each field's name, its `=` and its value through `core::fmt`
//! and an empty colour style, which for the access log's two dozen fields
//! was the largest single cost of a short request that is not I/O. Here the
//! common values are copied into the line directly, and everything else is
//! still handed to the default format: a string that needs escaping, a
//! float, an error, a record of the `log` crate.

use std::fmt::{self, Write as _};

use chrono::{DateTime, Datelike as _, Timelike as _, Utc};
use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::field::VisitOutput as _;
use tracing_subscriber::fmt::format::{DefaultFields, DefaultVisitor, Format, Full, Writer};
use tracing_subscriber::fmt::{self as tracing_fmt, FmtContext, FormatEvent, FormatFields};
use tracing_subscriber::fmt::{FormattedFields, MakeWriter};
use tracing_subscriber::registry::LookupSpan;

/// The layer that writes such lines to `writer`.
///
/// The fields of a span are left to the default format. Its text is stored
/// in the span under the formatter's type, as `FormattedFields<DefaultFields>`,
/// where another layer may read it.
pub(crate) fn plain_layer<S, W>(writer: W) -> tracing_fmt::Layer<S, DefaultFields, PlainLine, W>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    W: for<'a> MakeWriter<'a> + 'static,
{
    tracing_fmt::layer()
        .with_ansi(false)
        .event_format(PlainLine::default())
        .with_writer(writer)
}

/// Writes the fields of an event. Never writes colours.
struct PlainVisitor<'w> {
    writer: Writer<'w>,
    is_empty: bool,
    result: fmt::Result,
}

impl PlainVisitor<'_> {
    /// Writes ` name=` and then what `value` writes.
    fn field(&mut self, field: &Field, value: impl FnOnce(&mut Writer<'_>) -> fmt::Result) {
        if self.result.is_err() {
            return;
        }
        let name = field.name();
        // The `log` crate's metadata, which the line's prefix already shows.
        if name.starts_with("log.") {
            return;
        }
        let pad = !std::mem::take(&mut self.is_empty);
        let writer = &mut self.writer;
        self.result = (|| {
            if pad {
                writer.write_char(' ')?;
            }
            if name != "message" {
                writer.write_str(name.strip_prefix("r#").unwrap_or(name))?;
                writer.write_char('=')?;
            }
            value(writer)
        })();
    }
}

impl Visit for PlainVisitor<'_> {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.record_debug(field, &format_args!("{value}"));
        } else if needs_no_escape(value) {
            self.field(field, |w| {
                w.write_char('"')?;
                w.write_str(value)?;
                w.write_char('"')
            });
        } else {
            self.record_debug(field, &value);
        }
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.field(field, |w| w.write_str(itoa::Buffer::new().format(value)));
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.field(field, |w| w.write_str(itoa::Buffer::new().format(value)));
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.field(field, |w| w.write_str(if value { "true" } else { "false" }));
    }

    fn record_error(&mut self, field: &Field, value: &(dyn std::error::Error + 'static)) {
        if self.result.is_err() || field.name().starts_with("log.") {
            return;
        }
        let mut visitor = DefaultVisitor::new(self.writer.by_ref(), self.is_empty);
        visitor.record_error(field, value);
        self.result = visitor.finish();
        self.is_empty = false;
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        if field.name() != "message" {
            self.field(field, |w| write!(w, "{value:?}"));
            return;
        }
        if self.result.is_err() {
            return;
        }
        let pad = !std::mem::take(&mut self.is_empty);
        self.result = (|| {
            if pad {
                self.writer.write_char(' ')?;
            }
            write!(
                Message {
                    field,
                    writer: self.writer.by_ref(),
                },
                "{value:?}"
            )
        })();
    }
}

/// Whether `{:?}` writes `value` as it is between its quotes.
fn needs_no_escape(value: &str) -> bool {
    // Without an early return, so that it compiles to vector instructions.
    value.bytes().fold(true, |plain, b| {
        plain & (0x20..0x7f).contains(&b) & (b != b'"') & (b != b'\\')
    })
}

/// Writes an event's message. The default format takes control characters
/// that a terminal would act on out of it, so a piece of the message that
/// may hold one is written by that format.
struct Message<'a, 'w> {
    field: &'a Field,
    writer: Writer<'w>,
}

impl fmt::Write for Message<'_, '_> {
    fn write_str(&mut self, piece: &str) -> fmt::Result {
        let harmless = piece.bytes().fold(true, |harmless, b| {
            harmless & ((0x20..0x7f).contains(&b) | (b == b'\n') | (b == b'\t'))
        });
        if harmless {
            return self.writer.write_str(piece);
        }
        let mut visitor = DefaultVisitor::new(self.writer.by_ref(), true);
        visitor.record_debug(self.field, &format_args!("{piece}"));
        visitor.finish()
    }
}

/// Formats an event: time, level, the spans it is in, target, fields.
#[derive(Debug, Default)]
pub(crate) struct PlainLine {
    default: Format<Full>,
}

impl<S, N> FormatEvent<S, N> for PlainLine
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
{
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        let meta = event.metadata();
        // A record of the `log` crate carries its real target in its fields.
        if meta.target() == "log" {
            return self.default.format_event(ctx, writer, event);
        }
        writer.write_str(std::str::from_utf8(&timestamp(Utc::now())).map_err(|_| fmt::Error)?)?;
        writer.write_str(match *meta.level() {
            Level::ERROR => " ERROR ",
            Level::WARN => "  WARN ",
            Level::INFO => "  INFO ",
            Level::DEBUG => " DEBUG ",
            Level::TRACE => " TRACE ",
        })?;
        if let Some(scope) = ctx.event_scope() {
            let mut in_span = false;
            for span in scope.from_root() {
                in_span = true;
                writer.write_str(span.metadata().name())?;
                let extensions = span.extensions();
                if let Some(fields) = extensions.get::<FormattedFields<N>>() {
                    if !fields.is_empty() {
                        writer.write_char('{')?;
                        writer.write_str(fields)?;
                        writer.write_char('}')?;
                    }
                }
                writer.write_char(':')?;
            }
            if in_span {
                writer.write_char(' ')?;
            }
        }
        writer.write_str(meta.target())?;
        writer.write_str(": ")?;
        let mut fields = PlainVisitor {
            writer: writer.by_ref(),
            is_empty: true,
            result: Ok(()),
        };
        event.record(&mut fields);
        fields.result?;
        writer.write_char('\n')
    }
}

/// `2026-12-29T15:19:45.123456Z`, for a year of four digits.
fn timestamp(at: DateTime<Utc>) -> [u8; 27] {
    fn digits(out: &mut [u8], mut value: u32) {
        for digit in out.iter_mut().rev() {
            *digit = b'0' + (value % 10) as u8;
            value /= 10;
        }
    }
    let mut out = *b"0000-00-00T00:00:00.000000Z";
    digits(&mut out[0..4], at.year().unsigned_abs());
    digits(&mut out[5..7], at.month());
    digits(&mut out[8..10], at.day());
    digits(&mut out[11..13], at.hour());
    digits(&mut out[14..16], at.minute());
    digits(&mut out[17..19], at.second());
    digits(&mut out[20..26], at.timestamp_subsec_micros());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;
    use tracing_subscriber::prelude::*;
    use tracing_subscriber::Registry;

    #[derive(Clone, Default)]
    struct Lines(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for Lines {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl<'a> MakeWriter<'a> for Lines {
        type Writer = Self;
        fn make_writer(&'a self) -> Self {
            self.clone()
        }
    }

    /// What `log` writes in the default format, and in the one of this file.
    fn both(log: impl Fn()) -> (String, String) {
        let written = |plain: bool| {
            let lines = Lines::default();
            let layer = if plain {
                plain_layer(lines.clone()).boxed()
            } else {
                tracing_fmt::layer()
                    .with_ansi(false)
                    .with_writer(lines.clone())
                    .boxed()
            };
            tracing::subscriber::with_default(tracing_subscriber::registry().with(layer), &log);
            let bytes = lines.0.lock().unwrap().clone();
            String::from_utf8(bytes).unwrap()
        };
        (written(false), written(true))
    }

    /// The time stamps differ, so they are compared by their form.
    #[track_caller]
    fn assert_same(log: impl Fn()) {
        let form = |text: String| {
            text.split_inclusive('\n')
                .map(|line| match line.get(..27) {
                    Some(time) if time.ends_with('Z') && time.as_bytes()[10] == b'T' => {
                        let time: String = time
                            .chars()
                            .map(|c| if c.is_ascii_digit() { '0' } else { c })
                            .collect();
                        time + &line[27..]
                    }
                    _ => line.to_owned(),
                })
                .collect::<String>()
        };
        let (default, plain) = both(log);
        assert!(!default.is_empty(), "nothing was logged");
        assert_eq!(form(plain), form(default));
    }

    const STRINGS: &[&str] = &[
        "",
        "plain",
        "with space",
        "it's",
        "a \"quote\"",
        "back\\slash",
        "line\nbreak\r\ttab",
        "esc \x1b[31m bel \x07 bs \x08 ff \x0c del \x7f nul \0",
        "c1 \u{85}\u{9b}",
        "模型 🙂 é e\u{301} \u{200b}\u{feff}",
        "{braces} %s {:?}",
    ];

    #[test]
    fn every_kind_of_value_is_written_as_the_default_format_does() {
        for text in STRINGS {
            assert_same(|| tracing::info!(text, "{}", text));
            assert_same(|| tracing::info!(message = *text));
            assert_same(|| tracing::warn!(text = %text, other = ?text, "a {text} b"));
            assert_same(|| tracing::error!(some = Some(*text), none = None::<&str>));
        }
        assert_same(|| {
            tracing::info!(
                a = 0u64,
                b = u64::MAX,
                c = i64::MIN,
                d = -1i32,
                e = u128::MAX,
                f = i128::MIN,
                g = 1.5f64,
                h = f64::NAN,
                i = 3.0f32,
                j = true,
                k = false,
                l = &b"ab\xff"[..],
                r#type = "raw",
                m.n = 7u16,
                "every type"
            )
        });
        assert_same(|| {
            tracing::info!(message = 5u64, after = 1u64);
            tracing::info!(before = 1u64, message = true);
            tracing::info!(message = -5i64);
            tracing::info!(message = 1.5f64);
        });
    }

    #[test]
    fn an_access_log_line_is_written_as_the_default_format_does() {
        for (path, error) in [
            ("/v1/chat/completions", None),
            ("/v1/\u{1b}[31m\"模型\"", Some("upstream said \"no\"\n")),
        ] {
            assert_same(|| {
                crate::AccessLog {
                    method: "POST",
                    path,
                    status: 502,
                    latency: Duration::from_millis(12),
                    duration: Duration::from_millis(3),
                    provider: Some("openai"),
                    model: Some("gpt-4o"),
                    upstream_model: None,
                    provider_key_id: Some("pk-1"),
                    api_key_id: None,
                    prompt_tokens: Some(9),
                    completion_tokens: None,
                    total_tokens: Some(u64::MAX),
                    request_id: "r-1",
                    provider_request_id: Some("up 1"),
                    served_by_model: None,
                    routing_attempt_count: Some(2),
                    routing_fallback_count: None,
                    error_kind: Some("upstream_error"),
                    error,
                    mcp: None,
                    cache: None,
                    request_body_bytes: Some(1),
                    response_body_bytes: None,
                }
                .emit()
            });
        }
    }

    #[test]
    fn errors_are_written_as_the_default_format_does() {
        #[derive(Debug, thiserror::Error)]
        #[error("outer \x1b[0m")]
        struct Outer(#[source] std::io::Error);
        let outer = Outer(std::io::Error::other("inner \"quoted\""));
        let inner = std::io::Error::other("alone");
        let as_dyn = |e| -> &(dyn std::error::Error + 'static) { e };
        assert_same(|| {
            tracing::error!(error = as_dyn(&outer), after = 1u64, "failed");
            tracing::error!(error = as_dyn(&inner), "failed");
            tracing::error!(message = as_dyn(&outer));
            tracing::error!(log.err = as_dyn(&inner), after = 1u64);
        });
    }

    #[test]
    fn prefix_and_spans_are_written_as_the_default_format_does() {
        assert_same(|| {
            tracing::trace!("trace");
            tracing::debug!("debug");
            tracing::info!("info");
            tracing::warn!("warn");
            tracing::error!("error");
            tracing::info!(target: "some::where", "target");
            tracing::info!("");
            tracing::info!(only = "a field");
        });
        assert_same(|| {
            let outer = tracing::info_span!("outer", id = %"r-1", late = tracing::field::Empty);
            let _outer = outer.enter();
            tracing::info!("in one");
            outer.record("late", "a \"value\"");
            tracing::info!("recorded");
            outer.record("late", 5u64);
            let _bare = tracing::info_span!("bare").entered();
            let _late = tracing::info_span!("none_yet", later = tracing::field::Empty).entered();
            tracing::info!(x = 1u64, "in three");
        });
    }

    #[test]
    fn a_record_of_the_log_crate_is_written_as_the_default_format_does() {
        let record = || {
            tracing_log::format_trace(
                &log::Record::builder()
                    .args(format_args!("a record"))
                    .level(log::Level::Warn)
                    .target("lofty::mpeg")
                    .module_path(Some("lofty"))
                    .file(Some("a.rs"))
                    .line(Some(3))
                    .build(),
            )
            .unwrap()
        };
        let (default, _) = both(record);
        assert!(default.contains(" lofty::mpeg: a record"), "{default}");
        assert_same(record);
    }

    /// Both leave the event out rather than write half a line.
    #[test]
    fn a_value_that_fails_to_format_drops_the_event_as_in_the_default_format() {
        struct Fails;
        impl std::fmt::Debug for Fails {
            fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                Err(std::fmt::Error)
            }
        }
        let (default, plain) = both(|| tracing::info!(before = 1u64, bad = ?Fails, after = "x"));
        assert_eq!((default.as_str(), plain.as_str()), ("", ""));
    }

    #[test]
    fn another_layer_can_read_the_text_of_a_spans_fields() {
        let subscriber = tracing_subscriber::registry().with(plain_layer(Lines::default()));
        tracing::subscriber::with_default(subscriber, || {
            let span = tracing::info_span!("request", request_id = "r-1");
            let text = span.with_subscriber(|(id, subscriber)| {
                let registry = subscriber.downcast_ref::<Registry>().unwrap();
                let span = registry.span(id).unwrap();
                let extensions = span.extensions();
                let fields = extensions.get::<FormattedFields<DefaultFields>>();
                fields.map(|fields| fields.fields.clone())
            });
            assert_eq!(text.flatten().as_deref(), Some("request_id=\"r-1\""));
        });
    }

    #[test]
    fn a_time_stamp_has_the_form_of_the_default_format() {
        for (seconds, nanos, expected) in [
            (0, 0, "1970-01-01T00:00:00.000000Z"),
            (951_782_399, 999_999_999, "2000-02-28T23:59:59.999999Z"),
            (951_782_400, 1_000, "2000-02-29T00:00:00.000001Z"),
            (1_798_557_585, 123_456_789, "2026-12-29T15:19:45.123456Z"),
            (253_402_300_799, 0, "9999-12-31T23:59:59.000000Z"),
        ] {
            let at = DateTime::from_timestamp(seconds, nanos).unwrap();
            assert_eq!(std::str::from_utf8(&timestamp(at)).unwrap(), expected);
        }
    }
}
