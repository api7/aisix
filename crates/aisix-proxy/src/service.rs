//! What every request on the proxy listener passes through, as one service
//! with one future.
//!
//! Outermost first: the request id and its span (`request_id`), the
//! configured URL rewrites (`rewrite`), the host dispatch
//! (`passthrough_route`), and then the layers every route shares
//! ([`shared_layers`]). They are plain functions that take what runs next as
//! a closure, so the compiler joins them into one state machine. As router
//! layers each would box its service and its future, and clone what is
//! below it, for every request.

use std::convert::Infallible;
use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Request};
use axum::handler::Handler;
use axum::http::{header, HeaderValue, Method};
use axum::response::Response;
use axum::Router;
use futures::future::BoxFuture;
use tower::{Layer, Service};

use crate::state::ProxyState;

/// The proxy listener's service, built by [`crate::build_service`].
#[derive(Clone)]
pub struct ProxyService(Arc<Inner>);

struct Inner {
    state: ProxyState,
    /// Every route, each behind [`shared_layers`].
    routes: Router,
    /// Where a request goes that the host dispatch claims.
    host_entry: Router,
}

impl ProxyService {
    pub(crate) fn new(state: ProxyState, routes: Router, host_entry: Router) -> Self {
        Self(Arc::new(Inner {
            state,
            routes,
            host_entry,
        }))
    }
}

impl<B> Service<axum::http::Request<B>> for ProxyService
where
    B: http_body::Body<Data = axum::body::Bytes> + Send + 'static,
    B::Error: Into<axum::BoxError>,
{
    type Response = Response;
    type Error = Infallible;
    type Future = BoxFuture<'static, Result<Response, Infallible>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Infallible>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: axum::http::Request<B>) -> Self::Future {
        let inner = Arc::clone(&self.0);
        let request = request.map(Body::new);
        Box::pin(async move {
            // Outermost, before any handler or extractor: the request id is
            // on every response and equals the telemetry `request_id`.
            let next = |request| inner.dispatch(request);
            let mut response =
                crate::request_id::ensure_request_id(&inner.state, request, next).await;
            // As a router does for the service it falls back to. Only a
            // `HEAD` response arrives here with a known size: its body is
            // gone.
            if let Some(size) = http_body::Body::size_hint(response.body()).exact() {
                let headers = response.headers_mut();
                if !headers.contains_key(header::CONTENT_LENGTH) {
                    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(size));
                }
            }
            Ok(response)
        })
    }
}

impl Inner {
    async fn dispatch(&self, mut request: Request) -> Response {
        let state = &self.state;
        // Before anything looks at the path, so that both host and path
        // routes see the rewritten one.
        if !state.url_rewrites.is_empty() {
            crate::rewrite::rewrite_request_uri(state, &mut request);
        }
        // A request whose `Host` matches an enabled route's `hosts` was never
        // addressed to this gateway's own API (forward-proxy traffic
        // delivered with the original host), so it must not fall into a
        // typed route that happens to share the path.
        if crate::passthrough_route::host_dispatch(state, &mut request) {
            route(&self.host_entry, request).await
        } else if let Some(handler) = direct_handler(&request) {
            let next = |request| handler(request, state.clone());
            through_shared_layers(state, request, next).await
        } else {
            route(&self.routes, request).await
        }
    }
}

async fn route(router: &Router, request: Request) -> Response {
    match router.clone().call(request).await {
        Ok(response) => response,
        Err(never) => match never {},
    }
}

type DirectHandler = fn(Request, ProxyState) -> BoxFuture<'static, Response>;

/// The handler of the endpoints that take nearly all requests, which the
/// router would find for the same method and path after matching the path
/// twice and copying the route.
fn direct_handler(request: &Request) -> Option<DirectHandler> {
    if request.method() != Method::POST {
        return None;
    }
    match request.uri().path() {
        "/v1/chat/completions" => Some(|r, s| Handler::call(crate::chat::chat_completions, r, s)),
        "/v1/messages" => Some(|r, s| Handler::call(crate::messages::messages, r, s)),
        "/v1/responses" => Some(|r, s| Handler::call(crate::responses::responses, r, s)),
        _ => None,
    }
}

/// The per-request layers every proxy-listener path shares, applied to the
/// main routes, the direct handlers AND the host-dispatch entry stack so they
/// cannot drift (a layer added to one but not the other silently exempts
/// foreign-host traffic from it). Innermost→outermost:
///
/// - `DefaultBodyLimit`: wire the configured cap into axum's request-body
///   extractor chain (`Json<T>` defers to `Bytes`, which honors this
///   layer). Without it, axum 0.7 falls back to its built-in 2 MiB
///   default, which silently rejects bodies in the 2 MiB-to-cap band with
///   a stock `BytesRejection` (NOT the OpenAI envelope). `0` = no cap —
///   `disable()` rather than omitting the layer, because omitting it
///   would fall back to axum's 2 MiB, not to "unlimited".
/// - `enforce_request_body_limit`: short-circuits the Content-Length-known
///   oversize case ahead of the extractors; the extractor-chain layer
///   above catches chunked / size-mismatched bodies.
/// - `record_request_telemetry`: one layer for both per-request telemetry
///   guards — the in-flight gauge and the client-cancel recorder. Sits
///   outside the body-limit layers so a hang-up during body upload is
///   captured too, and inside `ensure_request_id` so the emitted line
///   carries the same request id the caller was handed.
/// - the `Server` header: identify the data plane on every
///   response, including error envelopes and short-circuited responses.
///   Overriding ensures the gateway's identity is
///   authoritative — any Server header set by inner handlers or proxied
///   from an upstream is replaced, so client-visible Server never leaks
///   provider identity.
async fn through_shared_layers<F: Future<Output = Response>>(
    state: &ProxyState,
    request: Request,
    next: impl FnOnce(Request) -> F,
) -> Response {
    let mut response = crate::record_request_telemetry(state, request, |request| {
        crate::enforce_request_body_limit(state, request, |request| {
            next(with_body_limit(request, state.request_body_limit_bytes))
        })
    })
    .await;
    response
        .headers_mut()
        .insert(header::SERVER, crate::SERVER_HEADER_VALUE.clone());
    response
}

/// `request` as [`DefaultBodyLimit`] hands it on: the extension it sets has no
/// public name.
fn with_body_limit(request: Request, limit: usize) -> Request {
    let limit = if limit > 0 {
        DefaultBodyLimit::max(limit)
    } else {
        DefaultBodyLimit::disable()
    };
    let limited = limit
        .layer(tower::service_fn(
            futures::future::ok::<Request, Infallible>,
        ))
        .call(request)
        .into_inner();
    match limited {
        Ok(request) => request,
        Err(never) => match never {},
    }
}

/// [`through_shared_layers`] around each route of a router, in one box.
pub(crate) fn shared_layers<S>(
    state: ProxyState,
) -> impl Layer<S, Service = SharedLayers<S>> + Clone + Send + Sync + 'static {
    tower::layer::layer_fn(move |inner| SharedLayers {
        state: state.clone(),
        inner,
    })
}

#[derive(Clone)]
pub(crate) struct SharedLayers<S> {
    state: ProxyState,
    inner: S,
}

impl<S> Service<Request> for SharedLayers<S>
where
    S: Service<Request, Response = Response, Error = Infallible> + Clone + Send + 'static,
    S::Future: Send,
{
    type Response = Response;
    type Error = Infallible;
    type Future = BoxFuture<'static, Result<Response, Infallible>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Infallible>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: Request) -> Self::Future {
        let Self { state, mut inner } = self.clone();
        Box::pin(async move {
            let next = |request| async move {
                match inner.call(request).await {
                    Ok(response) => response,
                    Err(never) => match never {},
                }
            };
            Ok(through_shared_layers(&state, request, next).await)
        })
    }
}
