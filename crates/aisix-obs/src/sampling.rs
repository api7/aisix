//! Which exporters record a request, decided once, when it arrives.

use std::sync::{Arc, OnceLock};

use aisix_core::models::{ExporterKind, ObservabilityExporter};
use aisix_core::{ResourceEntry, Rows};
use chrono::{DateTime, Utc};

use crate::otlp_http_sink::{rate_draws, sample_bucket};

/// The sampling decision of one request.
///
/// An `otlp_http` exporter gets the requests its `sample_rate` draws. What
/// only it would read of another one (stream diagnostics, captured content,
/// the request parameters of the span) is not collected in the first place.
/// Every other kind of exporter has no rate and records every request.
///
/// The rates are the ones that held when the request arrived, so a rate that
/// is edited meanwhile cannot ask for something nobody collected.
#[derive(Debug)]
pub struct RequestSampling {
    request_id: String,
    bucket: OnceLock<u64>,
    /// The exporters as the request found them.
    exporters: Rows<ObservabilityExporter>,
    /// When the request arrived, if any of them has an SSE debug rule.
    debug_at: Option<DateTime<Utc>>,
}

impl RequestSampling {
    /// `None` when no exporter is enabled.
    pub fn at_arrival(request_id: &str, exporters: Rows<ObservabilityExporter>) -> Option<Self> {
        let enabled = || exporters.iter().filter(|e| e.value.enabled);
        enabled().next()?;
        let debug_at = enabled()
            .any(|e| e.value.sse_debug.is_some())
            .then(Utc::now);
        Some(Self {
            request_id: request_id.to_owned(),
            bucket: OnceLock::new(),
            exporters,
            debug_at,
        })
    }

    /// Whether `exporter` gets the request by its rate.
    pub fn draws(&self, exporter: &ResourceEntry<ObservabilityExporter>) -> bool {
        let ExporterKind::OtlpHttp(now) = &exporter.value.kind else {
            return true;
        };
        let at_arrival = self
            .exporters
            .get_by_id(&exporter.id)
            .filter(|e| e.value.enabled);
        self.rate_draws(match at_arrival.map(|e| &e.value.kind) {
            Some(ExporterKind::OtlpHttp(then)) => then.sample_rate,
            _ => now.sample_rate,
        })
    }

    fn rate_draws(&self, rate: Option<f64>) -> bool {
        rate_draws(rate, || {
            *self.bucket.get_or_init(|| sample_bucket(&self.request_id))
        })
    }

    /// Whether the request is recorded for `exporter`: its rate draws it, or
    /// its SSE debug rule had not expired. What a rule matches on, such as the
    /// model, is not known when the request arrives, and what it matches is
    /// exported whatever the rate says.
    pub fn records(&self, exporter: &ResourceEntry<ObservabilityExporter>) -> bool {
        self.draws(exporter) || self.may_debug(exporter)
    }

    fn may_debug(&self, exporter: &ResourceEntry<ObservabilityExporter>) -> bool {
        self.debug_at
            .zip(exporter.value.sse_debug.as_ref())
            .is_some_and(|(arrived, rule)| rule.expires_at > arrived)
    }

    /// The enabled exporters that record the request, as it found them.
    pub fn recording(&self) -> impl Iterator<Item = &Arc<ResourceEntry<ObservabilityExporter>>> {
        self.exporters.iter().filter(|e| {
            let drawn = match &e.value.kind {
                ExporterKind::OtlpHttp(cfg) => self.rate_draws(cfg.sample_rate),
                _ => true,
            };
            e.value.enabled && (drawn || self.may_debug(e))
        })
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
            assert_eq!(sampling.draws(&half), expected, "{id}");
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
        assert!(!arrived("req", &[at(0.0)]).draws(&at(1.0)));
        assert!(arrived("req", &[at(1.0)]).draws(&at(0.0)));
        // An exporter added or enabled meanwhile has only its own rate to go by.
        let other = exporter("other", json!({}));
        let off = |rate: f64| exporter("edited", json!({"sample_rate": rate, "enabled": false}));
        for found in [vec![other.clone()], vec![other, off(1.0)]] {
            assert!(!arrived("req", &found).draws(&at(0.0)));
        }
        let other = exporter("other", json!({}));
        for found in [vec![other.clone()], vec![other, off(0.0)]] {
            assert!(arrived("req", &found).draws(&at(1.0)));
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
        assert!(!sampling.draws(&live));

        let over = exporter(
            "e",
            debug_rule(chrono::Utc::now() - chrono::TimeDelta::hours(1)),
        );
        assert!(!arrived("req", std::slice::from_ref(&over)).records(&over));

        // The live rule of another exporter does not revive it.
        let other = ResourceEntry::new("other", live.value.clone(), 1);
        let sampling = arrived("req", &[over.clone(), other.clone()]);
        assert!(sampling.records(&other));
        assert!(!sampling.records(&over));
    }

    #[test]
    fn the_work_grows_with_the_exporters_and_not_with_their_square() {
        let fastest = |count: usize| {
            let exporters: Vec<_> = (0..count)
                .map(|i| exporter(&format!("exporter-{i}"), json!({"sample_rate": 0})))
                .collect();
            let sampling = arrived("req", &exporters);
            let run = || {
                let started = std::time::Instant::now();
                assert_eq!(sampling.recording().count(), 0);
                assert!(!exporters.iter().any(|e| sampling.records(e)));
                started.elapsed()
            };
            (0..5).map(|_| run()).min().unwrap()
        };
        // 64 times the exporters take 64 times as long, or 4,096 times if each
        // one is searched for among all the others.
        let (few, many) = (fastest(128), fastest(128 * 64));
        assert!(many < few * 512, "128: {few:?}, 8192: {many:?}");
    }

    #[test]
    fn there_is_nothing_to_decide_without_an_enabled_exporter() {
        assert!(RequestSampling::at_arrival("req", Rows::default()).is_none());
        let table = ResourceTable::default();
        table.insert(exporter("off", json!({"enabled": false})));
        assert!(RequestSampling::at_arrival("req", table.rows()).is_none());
    }
}
