//! The answer to a request on a connection that its worker has no place for
//! (`proxy.max_connections_per_worker`). The listener decides that, and says
//! so by adding [`OverConnectionLimit`] to the request.

use std::sync::Arc;
use std::time::Instant;

use aisix_obs::connections::WorkerConnections;
use axum::extract::Request;
use axum::http::header;
use axum::response::Response;

use crate::error::ProxyError;
use crate::state::ProxyState;

/// In the extensions of a request on a connection without a place.
#[derive(Clone)]
pub struct OverConnectionLimit {
    /// Where the worker counts what it refused.
    pub numbers: Arc<WorkerConnections>,
}

impl OverConnectionLimit {
    /// The refusal `request` is due. None for a probe, which is answered
    /// all the same: a gateway that is busy is alive, and a platform that
    /// gets no answer restarts it.
    pub(crate) fn of(request: &Request) -> Option<Self> {
        let over = request.extensions().get::<Self>()?;
        let probe = matches!(crate::request_endpoint_label(request), "/livez" | "/readyz");
        (!probe).then(|| over.clone())
    }

    /// Answer `request` with 503.
    ///
    /// Its body is read first, and thrown away piece by piece: a client that
    /// is still sending when the answer comes and the connection closes sees
    /// only a broken connection. The request metrics count it. It gets no
    /// access-log line, because a client in a loop would write one for every
    /// attempt; the listener's own log line says how many there were.
    pub(crate) async fn refuse(self, state: &ProxyState, request: Request) -> Response {
        let started = Instant::now();
        let endpoint = crate::request_endpoint_label(&request);
        let envelope = crate::rejection_envelope(&request);
        // A client waiting for `100 Continue` has sent nothing yet, and
        // reading is what would tell it to start.
        if !request.headers().contains_key(header::EXPECT) {
            crate::drain_body(request.into_body()).await;
        }
        let error = ProxyError::ConnectionLimitReached;
        self.numbers.count_refused();
        crate::reject::count_rejection(state, endpoint, None, started, &error);
        envelope.render(error)
    }
}
