//! AWS Signature Version 4 over a request the gateway sends, or hands on,
//! itself rather than through an AWS SDK client.

use crate::BridgeError;

/// The headers that sign `method url` with `headers` and `body` for AWS
/// `service` in `region`: `authorization`, `x-amz-date`, and
/// `x-amz-security-token` when the credentials carry a session token.
pub fn sign_headers(
    credentials: &aws_credential_types::Credentials,
    service: &str,
    region: &str,
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body: &[u8],
) -> Result<Vec<(String, String)>, BridgeError> {
    let identity = credentials.clone().into();
    let params = aws_sigv4::sign::v4::SigningParams::builder()
        .identity(&identity)
        .region(region)
        .name(service)
        .time(std::time::SystemTime::now())
        .settings(aws_sigv4::http_request::SigningSettings::default())
        .build()
        .map_err(|e| BridgeError::Config(format!("{service}: build signing params: {e}")))?
        .into();
    let signable = aws_sigv4::http_request::SignableRequest::new(
        method,
        url,
        headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
        aws_sigv4::http_request::SignableBody::Bytes(body),
    )
    .map_err(|e| {
        BridgeError::invalid_upstream_endpoint(
            &format!("{service} endpoint URL is invalid"),
            url,
            Some(&e.to_string()),
        )
    })?;
    let (instructions, _) = aws_sigv4::http_request::sign(signable, &params)
        .map_err(|e| BridgeError::Config(format!("{service}: sign request: {e}")))?
        .into_parts();
    Ok(instructions
        .headers()
        .map(|(name, value)| (name.to_string(), value.to_string()))
        .collect())
}
