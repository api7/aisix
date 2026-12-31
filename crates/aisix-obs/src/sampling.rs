//! Which exporters record a request, decided when it arrives, and which of
//! them get it, decided then or when it ends.

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use aisix_core::models::{ExporterKind, ObservabilityExporter, OtlpHttpConfig};
use aisix_core::{ResourceEntry, Rows};
use parking_lot::Mutex;

use crate::otlp_http_sink::{rate_draws, sample_bucket, OtlpRecord};

/// The sampling decision of one request.
///
/// An `otlp_http` exporter gets the requests its `sample_rate` draws, and
/// those that end with a status or after a time it selects. The rate is
/// drawn when the request arrives. What only the exporter would read of a
/// request it cannot get any more (stream diagnostics, captured content, the
/// request parameters of the span) is not collected in the first place. One
/// it may still get is collected, and the records that leave before the last
/// one wait here for its end. Every other kind of exporter has neither and
/// records every request.
///
/// The rate, the statuses and the time are the ones that held when the
/// request arrived, so an edit meanwhile cannot ask for something nobody
/// collected.
#[derive(Debug)]
pub struct RequestSampling {
    request_id: String,
    bucket: OnceLock<u64>,
    /// The exporters as the request found them.
    exporters: Rows<ObservabilityExporter>,
    sse_debug: bool,
    progress: Mutex<Progress>,
}

#[derive(Debug, Default)]
struct Progress {
    /// The status the request ended with, and how long it took.
    ended: Option<(u16, Duration)>,
    /// Released with the request when its end is never told.
    held: Vec<HeldRecord>,
}

/// A record that some exporters get only if the request ends in a way they
/// select.
#[derive(Debug)]
pub(crate) struct HeldRecord {
    pub(crate) record: OtlpRecord,
    /// The ids of those exporters. Any other got the record already, or
    /// never will.
    pub(crate) waiting: Vec<String>,
}

/// What an exporter gets of a request.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Export,
    /// The end of the request decides.
    Wait,
    Drop,
}

impl RequestSampling {
    /// `None` when no exporter is enabled.
    pub fn at_arrival(request_id: &str, exporters: Rows<ObservabilityExporter>) -> Option<Self> {
        let enabled = || exporters.iter().filter(|e| e.value.enabled);
        enabled().next()?;
        // What an SSE debug rule matches on, such as the model, is not known
        // yet, and what it matches is exported whatever the rate says.
        let mut rules = enabled().filter_map(|e| e.value.sse_debug.as_ref());
        let sse_debug = rules.next().is_some_and(|first| {
            let now = chrono::Utc::now();
            first.expires_at > now || rules.any(|rule| rule.expires_at > now)
        });
        Some(Self {
            request_id: request_id.to_owned(),
            bucket: OnceLock::new(),
            exporters,
            sse_debug,
            progress: Mutex::default(),
        })
    }

    /// The sampling settings of `exporter` for this request, `None` for a kind
    /// that has none. One that was added or enabled meanwhile brings its own.
    fn settings<'a>(
        &'a self,
        exporter: &'a ResourceEntry<ObservabilityExporter>,
    ) -> Option<&'a OtlpHttpConfig> {
        let ExporterKind::OtlpHttp(now) = &exporter.value.kind else {
            return None;
        };
        let at_arrival = self
            .exporters
            .iter()
            .find(|e| e.id == exporter.id && e.value.enabled);
        match at_arrival.map(|e| &e.value.kind) {
            Some(ExporterKind::OtlpHttp(then)) => Some(then),
            _ => Some(now),
        }
    }

    fn drawn(&self, settings: &OtlpHttpConfig) -> bool {
        rate_draws(settings.sample_rate, || {
            *self.bucket.get_or_init(|| sample_bucket(&self.request_id))
        })
    }

    /// What `exporter` gets of the request, as far as it is known by now.
    pub(crate) fn verdict(&self, exporter: &ResourceEntry<ObservabilityExporter>) -> Verdict {
        let Some(settings) = self.settings(exporter) else {
            return Verdict::Export;
        };
        if self.drawn(settings) {
            return Verdict::Export;
        }
        if !settings.samples_at_end() {
            return Verdict::Drop;
        }
        match self.progress.lock().ended {
            None => Verdict::Wait,
            Some((status, took)) if settings.samples_ended(status, took) => Verdict::Export,
            Some(_) => Verdict::Drop,
        }
    }

    /// Keep `record` until the request ends, or hand it back when it has.
    pub(crate) fn hold(&self, record: HeldRecord) -> Option<HeldRecord> {
        let mut progress = self.progress.lock();
        if progress.ended.is_some() {
            return Some(record);
        }
        progress.held.push(record);
        None
    }

    /// The request ended, which settles every verdict. Returns what was held
    /// until now. A request has one SERVER span, so it ends once.
    pub(crate) fn end(&self, status: u16, took: Duration) -> Vec<HeldRecord> {
        let mut progress = self.progress.lock();
        progress.ended = Some((status, took));
        std::mem::take(&mut progress.held)
    }

    /// Whether the request is recorded for `exporter`: its rate draws it, its
    /// end may still select it, or an SSE debug rule may ask for it.
    pub fn records(&self, exporter: &ResourceEntry<ObservabilityExporter>) -> bool {
        self.settings(exporter)
            .is_none_or(|settings| self.drawn(settings) || settings.samples_at_end())
            || (self.sse_debug && exporter.value.sse_debug.is_some())
    }

    /// The enabled exporters that record the request, as it found them.
    pub fn recording(&self) -> impl Iterator<Item = &Arc<ResourceEntry<ObservabilityExporter>>> {
        self.exporters
            .iter()
            .filter(|e| e.value.enabled && self.records(e))
    }

    /// Whether any `otlp_http` exporter records the request, so that span
    /// attributes have a reader.
    pub fn records_spans(&self) -> bool {
        self.recording()
            .any(|e| matches!(e.value.kind, ExporterKind::OtlpHttp(_)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_core::ResourceTable;
    use serde_json::{json, Value};

    fn exporter(id: &str, more: Value) -> ResourceEntry<ObservabilityExporter> {
        let mut row = json!({"name": id, "kind": "otlp_http", "endpoint": "http://127.0.0.1:9"});
        for (key, value) in more.as_object().unwrap() {
            row[key] = value.clone();
        }
        ResourceEntry::new(id, serde_json::from_value(row).unwrap(), 1)
    }

    fn arrived(id: &str, exporters: &[ResourceEntry<ObservabilityExporter>]) -> RequestSampling {
        let table = ResourceTable::default();
        for exporter in exporters {
            table.insert(exporter.clone());
        }
        RequestSampling::at_arrival(id, table.rows()).unwrap()
    }

    fn exports(
        sampling: &RequestSampling,
        exporter: &ResourceEntry<ObservabilityExporter>,
    ) -> bool {
        sampling.verdict(exporter) == Verdict::Export
    }

    fn debug_rule(expires_at: chrono::DateTime<chrono::Utc>) -> Value {
        json!({"sample_rate": 0, "sse_debug": {
            "expires_at": expires_at, "conditions": [], "sample_rate": 1,
            "max_requests": 1, "max_bytes": 1024,
        }})
    }

    #[test]
    fn the_rate_draws_the_same_requests_as_it_does_without_a_decision() {
        let half = exporter("half", json!({"sample_rate": 0.5}));
        let mut drawn = 0;
        for id in (0..1000).map(|i| format!("req-{i}")) {
            let sampling = arrived(&id, std::slice::from_ref(&half));
            let expected = crate::otlp_http_sink::otlp_should_sample(Some(0.5), &id);
            assert_eq!(exports(&sampling, &half), expected, "{id}");
            assert_eq!(sampling.records(&half), expected, "{id}");
            assert_eq!(sampling.records_spans(), expected, "{id}");
            drawn += u32::from(expected);
        }
        assert!((400..600).contains(&drawn), "{drawn} of 1000");
    }

    #[test]
    fn each_exporter_has_its_own_rate_and_only_otlp_has_one() {
        let none = exporter("none", json!({"sample_rate": 0}));
        let all = exporter("all", json!({}));
        let store = ResourceEntry::<ObservabilityExporter>::new(
            "store",
            serde_json::from_value(json!({
                "name": "store", "kind": "object_store", "provider": "s3", "bucket": "b",
                "prefix": "p", "region": "r", "credential_ref": "c", "sample_rate": 0,
            }))
            .unwrap(),
            1,
        );
        let sampling = arrived("req", &[none.clone(), all.clone(), store.clone()]);
        assert!(!sampling.records(&none));
        assert!(sampling.records(&all));
        assert!(sampling.records(&store));
        assert!(sampling.records_spans());

        let off = exporter("off", json!({"enabled": false}));
        let sampling = arrived("req", &[none, off, store.clone()]);
        assert!(sampling.records(&store));
        assert!(!sampling.records_spans());
    }

    #[test]
    fn a_rate_edited_later_does_not_change_the_decision() {
        let at = |rate: f64| exporter("edited", json!({"sample_rate": rate}));
        assert!(!exports(&arrived("req", &[at(0.0)]), &at(1.0)));
        assert!(exports(&arrived("req", &[at(1.0)]), &at(0.0)));
        // An exporter added or enabled meanwhile has only its own rate to go by.
        let other = exporter("other", json!({}));
        let off = |rate: f64| exporter("edited", json!({"sample_rate": rate, "enabled": false}));
        for found in [vec![other.clone()], vec![other, off(1.0)]] {
            assert!(!exports(&arrived("req", &found), &at(0.0)));
        }
        let other = exporter("other", json!({}));
        for found in [vec![other.clone()], vec![other, off(0.0)]] {
            assert!(exports(&arrived("req", &found), &at(1.0)));
        }
    }

    #[test]
    fn a_live_sse_debug_rule_records_what_the_rate_leaves_out() {
        let live = exporter(
            "e",
            debug_rule(chrono::Utc::now() + chrono::TimeDelta::hours(1)),
        );
        let sampling = arrived("req", std::slice::from_ref(&live));
        assert!(sampling.records(&live));
        assert!(sampling.records_spans());
        assert!(!exports(&sampling, &live));

        let over = exporter(
            "e",
            debug_rule(chrono::Utc::now() - chrono::TimeDelta::hours(1)),
        );
        assert!(!arrived("req", std::slice::from_ref(&over)).records(&over));
    }

    #[test]
    fn there_is_nothing_to_decide_without_an_enabled_exporter() {
        assert!(RequestSampling::at_arrival("req", Rows::default()).is_none());
        let table = ResourceTable::default();
        table.insert(exporter("off", json!({"enabled": false})));
        assert!(RequestSampling::at_arrival("req", table.rows()).is_none());
    }
}
