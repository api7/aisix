//! Redaction of known credentials from diagnostics.

/// Credential parameter names, including vendor-prefixed and punctuation
/// variants such as `api-key`, `client_secret` and `X-Amz-Signature`.
const SENSITIVE_PARAM_SUFFIXES: &[&str] = &[
    "key",
    "token",
    "secret",
    "password",
    "credential",
    "sig",
    "signature",
];

/// Credential parameter names too common as an ending to match by suffix.
const SENSITIVE_PARAM_NAMES: &[&str] = &[
    "ak",
    "sk",
    "code",
    "auth",
    "authorization",
    "pwd",
    "passwd",
    "pass",
    "credentials",
    "jwt",
];

/// Mask credential query values while preserving the rest of the URL verbatim.
pub fn redact_url_query(url: &str) -> String {
    replace_credential_query_values(url, |_, _| Some("REDACTED".to_owned()))
}

/// Replace each credential query value of `url` with what `replace` returns
/// for its name and value; `None` keeps the pair. The rest of the URL stays
/// verbatim.
pub fn replace_credential_query_values(
    url: &str,
    mut replace: impl FnMut(&str, &str) -> Option<String>,
) -> String {
    let Some((base, query, fragment)) = split_url_query(url) else {
        return url.to_owned();
    };
    let mut result = format!("{base}?");
    for (index, pair) in query.split('&').enumerate() {
        if index != 0 {
            result.push('&');
        }
        match credential_query_pair(pair)
            .and_then(|(key, value)| replace(key, value).map(|new| (key, new)))
        {
            Some((key, new)) => {
                result.push_str(key);
                result.push('=');
                result.push_str(&new);
            }
            None => result.push_str(pair),
        }
    }
    result.push_str(fragment);
    result
}

fn split_url_query(url: &str) -> Option<(&str, &str, &str)> {
    let (target, fragment) = url.split_at(url.find('#').unwrap_or(url.len()));
    let (base, query) = target.split_once('?')?;
    Some((base, query, fragment))
}

fn credential_query_pair(pair: &str) -> Option<(&str, &str)> {
    let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
    let (decoded, _) = url::form_urlencoded::parse(key.as_bytes()).next()?;
    let normalized: String = decoded
        .chars()
        .filter(|c| *c != '-' && *c != '_')
        .flat_map(char::to_lowercase)
        .collect();
    let sensitive = SENSITIVE_PARAM_NAMES.contains(&normalized.as_str())
        || SENSITIVE_PARAM_SUFFIXES
            .iter()
            .any(|suffix| normalized.ends_with(suffix));
    sensitive.then_some((key, value))
}

/// Shortest trailing fragment of a secret [`ErrorRedactor::redact`] treats
/// as that secret cut off by a cap.
const MIN_CUT_PREFIX: usize = 4;

/// Values that must stay out of a diagnostic even if the remote end echoes them.
///
/// Matching is exact, on the configured value: text the receiver wrote is
/// otherwise kept as-is. A value too short to be a likely credential matches
/// only as a word of its own, so a tenant `1` leaves an `HTTP 401` readable.
#[derive(Clone, Default)]
pub struct ErrorRedactor {
    /// `(needle, replacement)`, longest needle first so a secret that
    /// contains another is replaced whole.
    rules: Vec<(String, &'static str)>,
}

/// A shorter value is no likely credential, and replacing it wherever it
/// appears would blank ordinary words.
const MIN_LIKELY_CREDENTIAL: usize = 8;

/// Where `text` has `needle`, by the rule [`ErrorRedactor`] states.
fn occurrences<'t>(text: &'t str, needle: &'t str) -> impl Iterator<Item = usize> + 't {
    let anywhere = needle.len() >= MIN_LIKELY_CREDENTIAL;
    text.match_indices(needle).filter_map(move |(at, _)| {
        let alone = || {
            !text[..at].ends_with(char::is_alphanumeric)
                && !text[at + needle.len()..].starts_with(char::is_alphanumeric)
        };
        (anywhere || alone()).then_some(at)
    })
}

impl ErrorRedactor {
    /// Redact one cookie's value, when it is long enough to be a credential.
    pub fn cookie_value(self, value: &str) -> Self {
        if value.len() < MIN_LIKELY_CREDENTIAL {
            return self;
        }
        self.secret(value)
    }

    /// Redact a configured secret value (a key, a token, a header value)
    /// wherever it appears.
    pub fn secret(mut self, value: &str) -> Self {
        self.push(value.to_string(), "***");
        self
    }

    /// Redact a header value and a likely credential in a scheme-prefixed value.
    pub fn header_value(self, value: &str) -> Self {
        let credential = value.trim().rsplit_once(' ').map_or("", |(_, c)| c).trim();
        // A value such as `team a` must not make every `a` a secret.
        let credential = if credential.len() >= MIN_LIKELY_CREDENTIAL {
            credential
        } else {
            ""
        };
        self.secret(value).secret(credential)
    }

    /// Redact credential query values as encoded in the URL and decoded by the peer.
    pub fn url_query(mut self, url: &str) -> Self {
        if let Some((_, query, _)) = split_url_query(url) {
            for pair in query.split('&') {
                if let Some((_, value)) = credential_query_pair(pair) {
                    self.push(value.to_owned(), "***");
                    if let Some((_, decoded)) = url::form_urlencoded::parse(pair.as_bytes()).next()
                    {
                        self.push(decoded.into_owned(), "***");
                    }
                }
            }
        }
        self
    }

    fn push(&mut self, needle: String, replacement: &'static str) {
        if needle.is_empty() || self.rules.iter().any(|(n, _)| *n == needle) {
            return;
        }
        let at = self
            .rules
            .iter()
            .position(|(n, _)| n.len() < needle.len())
            .unwrap_or(self.rules.len());
        self.rules.insert(at, (needle, replacement));
    }

    /// Whether any registered literal would need redaction in the text.
    pub fn contains_secret(&self, text: &str) -> bool {
        self.rules
            .iter()
            .any(|(secret, _)| occurrences(text, secret).next().is_some())
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// `text` with every configured secret replaced.
    ///
    /// A caller that caps detail before redaction can leave a prefix of a
    /// credential at the end of `text`. Replace that tail once it is long
    /// enough to distinguish from ordinary text.
    pub fn redact(&self, text: &str) -> String {
        let mut out = text.to_string();
        for (needle, replacement) in &self.rules {
            let found: Vec<usize> = occurrences(&out, needle).collect();
            for at in found.into_iter().rev() {
                out.replace_range(at..at + needle.len(), replacement);
            }
        }
        let cut = self
            .rules
            .iter()
            .filter_map(|(needle, replacement)| {
                let longest = needle
                    .char_indices()
                    .map(|(i, _)| &needle[..i])
                    .rfind(|p| p.len() >= MIN_CUT_PREFIX && out.ends_with(p))?;
                Some((longest.len(), *replacement))
            })
            .max_by_key(|(len, _)| *len);
        if let Some((len, replacement)) = cut {
            out.truncate(out.len() - len);
            out.push_str(replacement);
        }
        out
    }
}

impl std::fmt::Debug for ErrorRedactor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ErrorRedactor").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::{redact_url_query, ErrorRedactor};

    #[test]
    fn query_redaction_preserves_the_address_and_ordinary_values() {
        let url = "https://opaque-user:opaque-pass@example.invalid/path?api-version=v%201&%4bEY=dummy%2Btoken&tenant=abc#anchor";
        assert_eq!(
            redact_url_query(url),
            "https://opaque-user:opaque-pass@example.invalid/path?api-version=v%201&%4bEY=REDACTED&tenant=abc#anchor"
        );
        let redactor = ErrorRedactor::default().url_query(url);
        assert_eq!(
            redactor.redact("HTTP 401: dummy%2Btoken or dummy+token (tenant abc)"),
            "HTTP 401: *** or *** (tenant abc)"
        );
    }

    #[test]
    fn a_secret_cut_off_at_the_end_of_the_text_is_replaced() {
        let r = ErrorRedactor::default().secret("otlp-header-token");
        assert_eq!(
            r.redact("HTTP 401: rejected otlp-hea"),
            "HTTP 401: rejected ***"
        );
        assert_eq!(r.redact("HTTP 401: rejected"), "HTTP 401: rejected");
        assert_eq!(r.redact("HTTP 401: invalid o"), "HTTP 401: invalid o");
    }

    #[test]
    fn a_short_cookie_value_is_not_a_secret() {
        let r = ErrorRedactor::default()
            .cookie_value("en")
            .cookie_value("session-value");
        assert_eq!(
            r.redact(r#"{"content":"session-value"}"#),
            r#"{"content":"***"}"#
        );
    }

    #[test]
    fn a_short_value_is_replaced_only_as_a_word() {
        let r = ErrorRedactor::default().header_value("1");
        assert_eq!(
            r.redact(r#"HTTP 401: {"tenant":"1"}, 10 left"#),
            r#"HTTP 401: {"tenant":"***"}, 10 left"#
        );
        assert!(!r.contains_secret("HTTP 401"));
        assert!(r.contains_secret("tenant 1"));
    }

    #[test]
    fn a_credential_named_by_a_whole_word_is_masked() {
        let url = "https://example.invalid/mcp?ak=baidu-map-ak&code=function-code&zipcode=100101&break=tea";
        assert_eq!(
            redact_url_query(url),
            "https://example.invalid/mcp?ak=REDACTED&code=REDACTED&zipcode=100101&break=tea"
        );
        assert_eq!(
            ErrorRedactor::default()
                .url_query(url)
                .redact("no such code function-code (tea)"),
            "no such code *** (tea)"
        );
    }

    #[test]
    fn a_secret_containing_another_is_replaced_whole() {
        let r = ErrorRedactor::default()
            .secret("tok")
            .secret("Bearer tok-long");
        assert_eq!(r.redact("echo: Bearer tok-long / tok"), "echo: *** / ***");
    }
}
