//! What every request on the proxy listener passes on its way to its
//! handler, as two services: [`BeforeRouting`] around the router, and
//! [`RequestLayers`] around each of its routes. Each one runs its steps in
//! one future. As a middleware of its own, every step would add a copy of
//! the services behind it and two boxes to every request.

use std::convert::Infallible;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::extract::Request;
use axum::response::Response;
use axum::Router;
use futures::future::BoxFuture;
use tower::{Layer, Service};

use crate::state::ProxyState;

/// The steps before a route is matched, outermost first:
///
/// - the request id (`request_id::ensure_request_id`) is in the request
///   extensions before any handler or extractor runs, and on every response,
///   the short-circuited 4xx of the later steps included. The log lines of
///   the URL rewriting carry the request span.
/// - URL rewriting (`proxy.url_rewrites`), so that routes match on the
///   rewritten path. See rewrite.rs.
/// - host-based dispatch (`passthrough_route::host_dispatch`): routes arrive
///   dynamically via the snapshot, and the per-request probe is one arc-swap
///   load plus a scan of the (typically tiny) route table.
#[derive(Clone)]
pub(crate) struct BeforeRouting(Arc<Routers>);

struct Routers {
    state: ProxyState,
    routes: Router,
    /// Where a request goes that an enabled route's `hosts` claims.
    host_entry: Router,
}

impl BeforeRouting {
    pub(crate) fn new(state: ProxyState, routes: Router, host_entry: Router) -> Self {
        // An answer to HEAD gets its `content-length` from the router around
        // the one that dropped the body. With rewrites that has always been
        // before the request id was added, and without them after it: one
        // more router keeps the order of the two headers.
        let around = |router: Router| {
            if state.url_rewrites.is_empty() {
                router
            } else {
                Router::new().fallback_service(router)
            }
        };
        let (routes, host_entry) = (around(routes), around(host_entry));
        Self(Arc::new(Routers {
            state,
            routes,
            host_entry,
        }))
    }
}

impl Routers {
    async fn route(&self, mut request: Request) -> Response {
        if !self.state.url_rewrites.is_empty() {
            crate::rewrite::rewrite_request_uri(&self.state, &mut request);
        }
        let router = if crate::passthrough_route::host_dispatch(&self.state, &mut request) {
            &self.host_entry
        } else {
            &self.routes
        };
        let Ok(response) = router.clone().call(request).await;
        response
    }
}

impl Service<Request> for BeforeRouting {
    type Response = Response;
    type Error = Infallible;
    type Future = BoxFuture<'static, Result<Response, Infallible>>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Infallible>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: Request) -> Self::Future {
        let routers = Arc::clone(&self.0);
        Box::pin(async move {
            let next = |request| routers.route(request);
            Ok(crate::request_id::ensure_request_id(&routers.state, request, next).await)
        })
    }
}

/// `record_request_telemetry` around `enforce_request_body_limit`, for a
/// request whose connection has a place (see `over_limit`). See
/// `apply_shared_proxy_layers`.
#[derive(Clone)]
pub(crate) struct RequestLayers<S> {
    state: ProxyState,
    inner: S,
}

impl<S> RequestLayers<S> {
    pub(crate) fn layer(state: ProxyState) -> impl Layer<S, Service = Self> + Clone {
        tower::layer::layer_fn(move |inner| Self {
            state: state.clone(),
            inner,
        })
    }
}

impl<S> Service<Request> for RequestLayers<S>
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
        // What `poll_ready` made ready is the service itself, not its copy.
        let ready = self.clone();
        let Self { state, mut inner } = std::mem::replace(self, ready);
        Box::pin(async move {
            if let Some(over) = crate::OverConnectionLimit::of(&request) {
                return Ok(over.refuse(&state, request).await);
            }
            let handler = |request| async move {
                let Ok(response) = inner.call(request).await;
                response
            };
            let limited = |request| crate::enforce_request_body_limit(&state, request, handler);
            Ok(crate::record_request_telemetry(&state, request, limited).await)
        })
    }
}
