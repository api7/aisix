//! Inbound authority shared by URL rewriting and passthrough routing.

use std::net::Ipv6Addr;

use axum::extract::Request;
use axum::http::header;

/// The URI authority takes precedence over `Host` for absolute-form requests
/// (RFC 9112 section 3.2.2). Origin-form requests use `Host`.
/// Lowercased, `:port` stripped. `None` unless the host is a dot-separated
/// name of letters, digits and hyphens, or a bracketed IPv6 literal.
pub(crate) fn inbound_host(req: &Request) -> Option<String> {
    let raw = req.uri().authority().map(|a| a.as_str()).or_else(|| {
        req.headers()
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
    })?;
    normalize_host(raw)
}

fn normalize_host(raw: &str) -> Option<String> {
    let is_port = |s: &str| s.bytes().all(|b| b.is_ascii_digit());

    if let Some(rest) = raw.strip_prefix('[') {
        let (addr, tail) = rest.split_once(']')?;
        if !tail.is_empty() && !tail.strip_prefix(':').is_some_and(is_port) {
            return None;
        }
        let addr: Ipv6Addr = addr.parse().ok()?;
        return Some(format!("[{addr}]"));
    }

    let name = match raw.rsplit_once(':') {
        Some((head, port)) if is_port(port) => head,
        Some(_) => return None,
        None => raw,
    };
    let name = name.strip_suffix('.').unwrap_or(name);
    let valid = name.split('.').all(|label| {
        !label.is_empty()
            && label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    });
    valid.then(|| name.to_ascii_lowercase())
}

#[cfg(test)]
mod tests {
    use super::normalize_host;

    #[test]
    fn accepts_names_and_ipv6_literals() {
        assert_eq!(
            normalize_host("proxy.example.com").as_deref(),
            Some("proxy.example.com")
        );
        assert_eq!(
            normalize_host("PROXY.example.com:443").as_deref(),
            Some("proxy.example.com")
        );
        assert_eq!(
            normalize_host("proxy.example.com.").as_deref(),
            Some("proxy.example.com")
        );
        assert_eq!(normalize_host("localhost").as_deref(), Some("localhost"));
        assert_eq!(normalize_host("[::1]").as_deref(), Some("[::1]"));
        assert_eq!(
            normalize_host("[2001:DB8::1]:8443").as_deref(),
            Some("[2001:db8::1]")
        );
    }

    #[test]
    fn rejects_hosts_outside_the_name_charset() {
        for raw in [
            "",
            ".",
            "a..example.com",
            ".example.com",
            "a%2eexample.com",
            "a%2fb.example.com",
            "a/b.example.com",
            "a\\b.example.com",
            "a?b.example.com",
            "a#b.example.com",
            "user@a.example.com",
            "a:b@c.example.com",
            "a b.example.com",
            "a\tb.example.com",
            "a\u{0}b.example.com",
            "a_b.example.com",
            "a.example.com:443x",
            "a.example.com:44:3",
            "a\\.example.com:443",
            "::1",
            "[::1",
            "[::1]x",
            "[::1]:x",
            "[not-an-ip]",
            "[127.0.0.1]",
        ] {
            assert_eq!(normalize_host(raw), None, "{raw:?} must be rejected");
        }
    }
}
