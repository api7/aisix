//! Workload identity federation (`type: external_account` credential
//! files): read a subject token from the configured credential source,
//! exchange it at Google's Security Token Service, and optionally
//! impersonate a service account with the result.
//!
//! Credential sources, as Google's auth libraries read them:
//!
//! - `file` / `url`: the token as text, or a field of a JSON document
//!   (`format.type: json`, `format.subject_token_field_name`).
//! - `executable`: a command printing the executable-response JSON. It runs
//!   only when the gateway's environment sets
//!   `GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES=1`; an unexpired response
//!   cached in `output_file` is used without running it.
//! - `environment_id: aws1`: a SigV4-signed `GetCallerIdentity` request,
//!   with the AWS region and credentials from the environment variables or
//!   else the EC2 metadata endpoints the source names (IMDSv2 when it
//!   names a session-token URL).
//! - `certificate`: the workload's X.509 certificate chain; the token
//!   exchange then runs over mutual TLS with that certificate.
//!
//! # References
//!
//! - Credential configuration (AIP-4117): <https://google.aip.dev/auth/4117>
//! - Executable-sourced credentials:
//!   <https://cloud.google.com/iam/docs/workload-identity-federation-with-other-providers#executable-sourced-credentials>
//! - AWS: <https://cloud.google.com/iam/docs/workload-identity-federation-with-other-clouds#rest>
//! - X.509: <https://cloud.google.com/iam/docs/workload-identity-federation-with-x509-certificates>
//! - STS token exchange: <https://cloud.google.com/iam/docs/reference/sts/rest/v1/TopLevel/token>

use std::collections::BTreeMap;
use std::time::Duration;

use aisix_gateway::BridgeError;
use base64::Engine as _;
use serde::Deserialize;

use crate::adc::{
    credential_error, impersonate, parse_file, token_exchange, Minted,
    DEFAULT_IMPERSONATION_LIFETIME_SECS, ISSUER, PHASE,
};
use crate::token_mint::{TokenMinter, VERTEX_SCOPE};

const EXECUTABLE_TIMEOUT_DEFAULT_MS: u64 = 30_000;
pub(crate) const EXECUTABLE_TIMEOUT_RANGE_MS: std::ops::RangeInclusive<u64> = 5_000..=120_000;
const IMDSV2_TOKEN_TTL_SECS: &str = "300";

#[derive(Deserialize)]
struct ExternalAccount {
    audience: String,
    subject_token_type: String,
    token_url: String,
    credential_source: CredentialSource,
    #[serde(default)]
    service_account_impersonation_url: Option<String>,
    #[serde(default)]
    service_account_impersonation: Option<ImpersonationOptions>,
    #[serde(default)]
    client_id: Option<String>,
    #[serde(default)]
    client_secret: Option<String>,
    #[serde(default)]
    workforce_pool_user_project: Option<String>,
}

#[derive(Deserialize)]
struct ImpersonationOptions {
    #[serde(default)]
    token_lifetime_seconds: Option<u64>,
}

#[derive(Deserialize)]
struct CredentialSource {
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    #[serde(default)]
    format: Option<SubjectTokenFormat>,
    #[serde(default)]
    executable: Option<Executable>,
    #[serde(default)]
    environment_id: Option<String>,
    #[serde(default)]
    region_url: Option<String>,
    #[serde(default)]
    regional_cred_verification_url: Option<String>,
    #[serde(default)]
    imdsv2_session_token_url: Option<String>,
    #[serde(default)]
    certificate: Option<CertificateSource>,
}

#[derive(Deserialize)]
struct SubjectTokenFormat {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    subject_token_field_name: Option<String>,
}

#[derive(Deserialize)]
struct Executable {
    command: String,
    #[serde(default)]
    timeout_millis: Option<u64>,
    #[serde(default)]
    output_file: Option<String>,
}

#[derive(Deserialize)]
struct ExecutableResponse {
    version: u64,
    success: bool,
    #[serde(default)]
    token_type: Option<String>,
    #[serde(default)]
    id_token: Option<String>,
    #[serde(default)]
    saml_response: Option<String>,
    #[serde(default)]
    expiration_time: Option<i64>,
}

#[derive(Deserialize)]
struct CertificateSource {
    #[serde(default)]
    use_default_certificate_config: Option<bool>,
    #[serde(default)]
    certificate_config_location: Option<String>,
    #[serde(default)]
    trust_chain_path: Option<String>,
}

#[derive(Deserialize)]
struct CertificateConfig {
    cert_configs: CertConfigs,
}

#[derive(Deserialize)]
struct CertConfigs {
    workload: WorkloadCert,
}

#[derive(Deserialize)]
struct WorkloadCert {
    cert_path: String,
    key_path: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct AwsRoleCredentials {
    access_key_id: String,
    secret_access_key: String,
    #[serde(default)]
    token: Option<String>,
}

impl TokenMinter {
    pub(crate) async fn mint_external_account(&self, value: serde_json::Value) -> Minted {
        let account: ExternalAccount = parse_file(
            value,
            "external_account",
            "audience, subject_token_type, token_url and credential_source",
        )?;
        let source = &account.credential_source;
        let (subject_token, client) = if let Some(cert) = &source.certificate {
            let (token, client) = self.x509_subject_token(cert).await?;
            (token, client)
        } else {
            let token = match (
                &source.file,
                &source.url,
                &source.executable,
                &source.environment_id,
            ) {
                (Some(path), None, None, None) => {
                    let raw = tokio::fs::read_to_string(path).await.map_err(|e| {
                        credential_error(format_args!(
                            "cannot read the credential_source file: {}",
                            e.kind()
                        ))
                    })?;
                    formatted_token(&raw, source.format.as_ref())?
                }
                (None, Some(url), None, None) => {
                    // A link-local metadata endpoint is never behind the
                    // outbound proxy.
                    let link_local = reqwest::Url::parse(url).ok().is_some_and(|u| {
                        let host = u.host_str().unwrap_or_default();
                        match host.trim_matches(['[', ']']).parse::<std::net::IpAddr>() {
                            Ok(std::net::IpAddr::V4(ip)) => ip.is_link_local(),
                            Ok(std::net::IpAddr::V6(ip)) => ip.is_unicast_link_local(),
                            Err(_) => host == "metadata.google.internal",
                        }
                    });
                    let client = if link_local {
                        &self.direct_client
                    } else {
                        &self.client
                    };
                    let mut req = client.get(url);
                    for (name, value) in &source.headers {
                        req = req.header(name, value);
                    }
                    formatted_token(&fetch_text(req).await?, source.format.as_ref())?
                }
                (None, None, Some(exe), None) => {
                    self.executable_subject_token(exe, &account).await?
                }
                // An aws source names its metadata endpoint in `url` too.
                (None, _, None, Some(id)) => self.aws_subject_token(id, source, &account).await?,
                _ => {
                    return Err(credential_error(
                        "credential_source must set exactly one of file, url, executable, \
                         environment_id or certificate",
                    ))
                }
            };
            (token, self.client.clone())
        };
        if subject_token.is_empty() {
            return Err(credential_error("the subject token is empty"));
        }
        let mut form = vec![
            (
                "grant_type",
                "urn:ietf:params:oauth:grant-type:token-exchange".to_owned(),
            ),
            ("audience", account.audience.clone()),
            (
                "requested_token_type",
                "urn:ietf:params:oauth:token-type:access_token".to_owned(),
            ),
            ("scope", VERTEX_SCOPE.to_owned()),
            ("subject_token_type", account.subject_token_type.clone()),
            ("subject_token", subject_token.clone()),
        ];
        // A workforce pool bills the exchange to its user project unless a
        // client id already identifies it.
        if let (Some(project), None, true) = (
            &account.workforce_pool_user_project,
            &account.client_id,
            account.audience.contains("/workforcePools/"),
        ) {
            form.push((
                "options",
                serde_json::json!({ "userProject": project }).to_string(),
            ));
        }
        let mut sts = client.post(&account.token_url).form(&form);
        if let Some(client_id) = &account.client_id {
            sts = sts.basic_auth(client_id, account.client_secret.as_deref());
        }
        let federated = token_exchange(sts).await?;
        let Some(url) = &account.service_account_impersonation_url else {
            return Ok(federated);
        };
        let lifetime = account
            .service_account_impersonation
            .as_ref()
            .and_then(|o| o.token_lifetime_seconds)
            .unwrap_or(DEFAULT_IMPERSONATION_LIFETIME_SECS);
        impersonate(&client, url, &federated.0, &[], lifetime).await
    }

    async fn executable_subject_token(
        &self,
        exe: &Executable,
        account: &ExternalAccount,
    ) -> Result<String, BridgeError> {
        if (self.env)("GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES").as_deref() != Some("1") {
            return Err(credential_error(
                "executable-sourced credentials run only when the gateway's environment \
                 sets GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES=1",
            ));
        }
        let timeout_ms = exe.timeout_millis.unwrap_or(EXECUTABLE_TIMEOUT_DEFAULT_MS);
        if !EXECUTABLE_TIMEOUT_RANGE_MS.contains(&timeout_ms) {
            return Err(credential_error(
                "credential_source.executable.timeout_millis must be between 5000 and 120000",
            ));
        }
        if let Some(path) = &exe.output_file {
            if let Ok(raw) = tokio::fs::read_to_string(path).await {
                if let Ok(cached) = serde_json::from_str::<ExecutableResponse>(&raw) {
                    // A cached response without an expiry counts as expired.
                    if cached.success && cached.expiration_time.is_some() {
                        if let Ok(token) = executable_token(cached, true) {
                            return Ok(token);
                        }
                    }
                }
            }
        }
        let argv = shlex::split(&exe.command)
            .filter(|argv| !argv.is_empty())
            .ok_or_else(|| credential_error("credential_source.executable.command is invalid"))?;
        let mut command = tokio::process::Command::new(&argv[0]);
        command
            .args(&argv[1..])
            .env("GOOGLE_EXTERNAL_ACCOUNT_AUDIENCE", &account.audience)
            .env(
                "GOOGLE_EXTERNAL_ACCOUNT_TOKEN_TYPE",
                &account.subject_token_type,
            )
            .env("GOOGLE_EXTERNAL_ACCOUNT_INTERACTIVE", "0")
            .env("GOOGLE_EXTERNAL_ACCOUNT_REVOKE", "0")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true);
        if let Some(email) = account
            .service_account_impersonation_url
            .as_deref()
            .and_then(impersonated_email)
        {
            command.env("GOOGLE_EXTERNAL_ACCOUNT_IMPERSONATED_EMAIL", email);
        }
        if let Some(path) = &exe.output_file {
            command.env("GOOGLE_EXTERNAL_ACCOUNT_OUTPUT_FILE", path);
        }
        #[cfg(unix)]
        // SAFETY: the closure runs in the child between `fork` and `exec`,
        // where it makes one system call and neither allocates nor locks.
        #[allow(unsafe_code)]
        unsafe {
            command.pre_exec(aisix_core::fd_limit::restore_inherited);
        }
        let output = tokio::time::timeout(Duration::from_millis(timeout_ms), command.output())
            .await
            .map_err(|_| credential_error("the credential executable timed out"))?
            .map_err(|e| {
                credential_error(format_args!(
                    "cannot run the credential executable: {}",
                    e.kind()
                ))
            })?;
        if !output.status.success() {
            return Err(credential_error(format_args!(
                "the credential executable exited with {}",
                output.status
            )));
        }
        let mut raw = String::from_utf8_lossy(&output.stdout).into_owned();
        if raw.trim().is_empty() {
            if let Some(path) = &exe.output_file {
                raw = tokio::fs::read_to_string(path).await.unwrap_or_default();
            }
        }
        let response: ExecutableResponse = serde_json::from_str(&raw).map_err(|_e| {
            credential_error("the credential executable did not print an executable response")
        })?;
        executable_token(response, exe.output_file.is_some())
    }

    async fn aws_subject_token(
        &self,
        environment_id: &str,
        source: &CredentialSource,
        account: &ExternalAccount,
    ) -> Result<String, BridgeError> {
        if environment_id != "aws1" {
            return Err(credential_error(format_args!(
                "credential_source.environment_id {environment_id:?} is not supported; \
                 expected \"aws1\""
            )));
        }
        let verification_url = source
            .regional_cred_verification_url
            .as_deref()
            .ok_or_else(|| {
                credential_error("an aws credential_source needs regional_cred_verification_url")
            })?;
        let env_region = (self.env)("AWS_REGION").or_else(|| (self.env)("AWS_DEFAULT_REGION"));
        let env_credentials = match (
            (self.env)("AWS_ACCESS_KEY_ID"),
            (self.env)("AWS_SECRET_ACCESS_KEY"),
        ) {
            (Some(id), Some(secret)) => Some(aws_credential_types::Credentials::new(
                id,
                secret,
                (self.env)("AWS_SESSION_TOKEN"),
                None,
                "aisix-vertex-aws-env",
            )),
            _ => None,
        };
        let needs_metadata = env_region.is_none() || env_credentials.is_none();
        let session = match (&source.imdsv2_session_token_url, needs_metadata) {
            (Some(url), true) => Some(
                fetch_text(self.direct_client.put(url).header(
                    "X-aws-ec2-metadata-token-ttl-seconds",
                    IMDSV2_TOKEN_TTL_SECS,
                ))
                .await?,
            ),
            _ => None,
        };
        let metadata_get = |url: &str| {
            let req = self.direct_client.get(url);
            match &session {
                Some(token) => req.header("X-aws-ec2-metadata-token", token),
                None => req,
            }
        };
        let region = match env_region {
            Some(region) => region,
            None => {
                let url = source.region_url.as_deref().ok_or_else(|| {
                    credential_error("no AWS region in the environment and no region_url")
                })?;
                let zone = fetch_text(metadata_get(url)).await?;
                let zone = zone.trim();
                // The availability zone is the region plus one letter.
                zone[..zone.len().saturating_sub(1)].to_string()
            }
        };
        let credentials = match env_credentials {
            Some(credentials) => credentials,
            None => {
                let url = source.url.as_deref().ok_or_else(|| {
                    credential_error("no AWS credentials in the environment and no url")
                })?;
                let role = fetch_text(metadata_get(url)).await?;
                let role_url = format!("{}/{}", url.trim_end_matches('/'), role.trim());
                let raw = fetch_text(metadata_get(&role_url)).await?;
                let role: AwsRoleCredentials = serde_json::from_str(&raw).map_err(|_e| {
                    credential_error("the AWS role credentials are not the expected JSON")
                })?;
                aws_credential_types::Credentials::new(
                    role.access_key_id,
                    role.secret_access_key,
                    role.token,
                    None,
                    "aisix-vertex-aws-metadata",
                )
            }
        };
        let url = verification_url.replace("{region}", &region);
        let host = reqwest::Url::parse(&url)
            .ok()
            .and_then(|u| u.host_str().map(str::to_owned))
            .ok_or_else(|| credential_error("regional_cred_verification_url is not a URL"))?;
        let mut headers = vec![
            ("host".to_string(), host),
            (
                "x-goog-cloud-target-resource".to_string(),
                account.audience.clone(),
            ),
        ];
        let signed = aisix_gateway::sigv4::sign_headers(
            &credentials,
            "sts",
            &region,
            "POST",
            &url,
            &headers,
            b"",
        )?;
        headers.extend(signed);
        let request = serde_json::json!({
            "url": url,
            "method": "POST",
            "headers": headers
                .iter()
                .map(|(k, v)| serde_json::json!({"key": k, "value": v}))
                .collect::<Vec<_>>(),
        });
        Ok(percent_encode(&request.to_string()))
    }

    /// The certificate chain as the subject token, and a client that
    /// presents the certificate for the exchange.
    async fn x509_subject_token(
        &self,
        source: &CertificateSource,
    ) -> Result<(String, reqwest::Client), BridgeError> {
        let config_path = match (
            source.use_default_certificate_config.unwrap_or(false),
            &source.certificate_config_location,
        ) {
            (false, Some(path)) => path.clone(),
            (true, None) => match (self.env)("GOOGLE_API_CERTIFICATE_CONFIG") {
                Some(path) => path,
                None => {
                    let home = (self.env)("HOME").unwrap_or_default();
                    format!("{home}/.config/gcloud/certificate_config.json")
                }
            },
            _ => {
                return Err(credential_error(
                    "credential_source.certificate must set exactly one of \
                     use_default_certificate_config or certificate_config_location",
                ))
            }
        };
        let read = |path: String, what: &'static str| async move {
            tokio::fs::read(&path)
                .await
                .map_err(|e| credential_error(format_args!("cannot read the {what}: {}", e.kind())))
        };
        let config: CertificateConfig =
            serde_json::from_slice(&read(config_path, "certificate configuration").await?)
                .map_err(|_e| {
                    credential_error(
                "the certificate configuration needs cert_configs.workload.cert_path and key_path",
            )
                })?;
        let cert_pem = read(
            config.cert_configs.workload.cert_path,
            "workload certificate",
        )
        .await?;
        let key_pem = read(config.cert_configs.workload.key_path, "workload key").await?;
        let der = |pem: &[u8]| -> Result<Vec<String>, BridgeError> {
            rustls_pemfile::certs(&mut &*pem)
                .map(|c| {
                    c.map(|c| base64::engine::general_purpose::STANDARD.encode(c.as_ref()))
                        .map_err(|_e| credential_error("a certificate is not valid PEM"))
                })
                .collect()
        };
        let leaf = der(&cert_pem)?
            .into_iter()
            .next()
            .ok_or_else(|| credential_error("the workload certificate file has no certificate"))?;
        let mut chain = vec![leaf];
        if let Some(path) = source.trust_chain_path.clone().filter(|p| !p.is_empty()) {
            let trust = der(&read(path, "trust chain").await?)?;
            for (i, cert) in trust.into_iter().enumerate() {
                if cert == chain[0] {
                    if i == 0 {
                        continue;
                    }
                    return Err(credential_error(
                        "the leaf certificate must be at the top of the trust chain file",
                    ));
                }
                chain.push(cert);
            }
        }
        let client = aisix_gateway::upstream_tls::client_builder_with_mtls_override(
            &[],
            &cert_pem,
            &key_pem,
            Vec::new(),
        )
        .and_then(|b| b.build().map_err(|e| e.to_string()))
        .map_err(|e| credential_error(format_args!("cannot use the workload certificate: {e}")))?;
        Ok((serde_json::json!(chain).to_string(), client))
    }
}

fn formatted_token(raw: &str, format: Option<&SubjectTokenFormat>) -> Result<String, BridgeError> {
    match format.and_then(|f| f.kind.as_deref()).unwrap_or("text") {
        "text" => Ok(raw.trim().to_string()),
        "json" => {
            let field = format
                .and_then(|f| f.subject_token_field_name.as_deref())
                .ok_or_else(|| {
                    credential_error(
                        "credential_source.format of type json needs subject_token_field_name",
                    )
                })?;
            serde_json::from_str::<serde_json::Value>(raw)
                .ok()
                .and_then(|v| v.get(field)?.as_str().map(str::to_owned))
                .ok_or_else(|| {
                    credential_error(format_args!(
                        "the subject token has no string field {field:?}"
                    ))
                })
        }
        other => Err(credential_error(format_args!(
            "credential_source.format type {other:?} is not text or json"
        ))),
    }
}

fn executable_token(
    response: ExecutableResponse,
    expiry_required: bool,
) -> Result<String, BridgeError> {
    if response.version > 1 {
        return Err(credential_error(format_args!(
            "executable response version {} is not supported",
            response.version
        )));
    }
    if !response.success {
        // The executable's own code and message are not echoed: they are
        // free text that may carry credential material.
        return Err(credential_error(
            "the credential executable reported a failure",
        ));
    }
    match response.expiration_time {
        Some(at) if at < chrono::Utc::now().timestamp() => {
            return Err(credential_error("the executable's token is expired"))
        }
        None if expiry_required => {
            return Err(credential_error(
                "the executable response needs expiration_time when output_file is set",
            ))
        }
        _ => {}
    }
    let token = match response.token_type.as_deref() {
        Some(
            "urn:ietf:params:oauth:token-type:jwt" | "urn:ietf:params:oauth:token-type:id_token",
        ) => response.id_token,
        Some("urn:ietf:params:oauth:token-type:saml2") => response.saml_response,
        _ => {
            return Err(credential_error(
                "the executable response has no supported token_type",
            ))
        }
    };
    token.ok_or_else(|| credential_error("the executable response carries no token"))
}

/// `name@project.iam.gserviceaccount.com` out of an impersonation URL.
fn impersonated_email(url: &str) -> Option<&str> {
    let rest = &url[url.rfind("serviceAccounts/")? + "serviceAccounts/".len()..];
    rest.split(':').next().filter(|s| !s.is_empty())
}

async fn fetch_text(req: reqwest::RequestBuilder) -> Result<String, BridgeError> {
    let resp = BridgeError::send_token_exchange(PHASE, req).await?;
    if !resp.status().is_success() {
        return Err(BridgeError::token_exchange_rejected(ISSUER, resp).await);
    }
    resp.text()
        .await
        .map_err(|e| BridgeError::token_exchange_transport(PHASE, &e))
}

/// Percent-encode everything but RFC 3986 unreserved characters and `/`,
/// the encoding Google's STS expects of a serialized AWS request.
fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 3);
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b'/') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adc::tests::{minter, token_reply};
    use wiremock::matchers::{body_string_contains, header, method, path};
    use wiremock::{Mock, MockServer, Request, ResponseTemplate};

    fn write_config(dir: &std::path::Path, config: serde_json::Value) -> String {
        let file = dir.join("adc.json");
        std::fs::write(&file, config.to_string()).unwrap();
        file.to_str().unwrap().to_string()
    }

    fn sts_form(req: &Request) -> std::collections::HashMap<String, String> {
        url::form_urlencoded::parse(&req.body)
            .into_owned()
            .collect()
    }

    #[tokio::test]
    async fn a_file_source_exchanges_its_json_field_then_impersonates() {
        let server = MockServer::builder().start().await;
        let dir = tempfile::tempdir().unwrap();
        let subject = dir.path().join("oidc");
        std::fs::write(&subject, r#"{"id_token":"oidc-subject"}"#).unwrap();
        let config = write_config(
            dir.path(),
            serde_json::json!({
                "type": "external_account",
                "audience": "//iam.googleapis.com/projects/1/locations/global/workloadIdentityPools/p/providers/q",
                "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
                "token_url": format!("{}/v1/token", server.uri()),
                "service_account_impersonation_url": format!(
                    "{}/v1/projects/-/serviceAccounts/sa@p.iam.gserviceaccount.com:generateAccessToken",
                    server.uri()
                ),
                "credential_source": {
                    "file": subject,
                    "format": {"type": "json", "subject_token_field_name": "id_token"}
                }
            }),
        );
        Mock::given(method("POST"))
            .and(path("/v1/token"))
            .and(body_string_contains("subject_token=oidc-subject"))
            .and(body_string_contains(
                "grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Atoken-exchange",
            ))
            .respond_with(token_reply("federated"))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path(
                "/v1/projects/-/serviceAccounts/sa@p.iam.gserviceaccount.com:generateAccessToken",
            ))
            .and(header("authorization", "Bearer federated"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "accessToken": "impersonated",
                "expireTime": (chrono::Utc::now() + chrono::Duration::hours(1)).to_rfc3339()
            })))
            .expect(1)
            .mount(&server)
            .await;
        let m = minter(&[("GOOGLE_APPLICATION_CREDENTIALS", &config)]);
        assert_eq!(m.get_default_chain_token().await.unwrap(), "impersonated");
    }

    #[tokio::test]
    async fn a_workforce_pool_exchange_names_its_user_project() {
        let server = MockServer::builder().start().await;
        let dir = tempfile::tempdir().unwrap();
        let subject = dir.path().join("oidc");
        std::fs::write(&subject, "workforce-subject").unwrap();
        let config = write_config(
            dir.path(),
            serde_json::json!({
                "type": "external_account",
                "audience": "//iam.googleapis.com/locations/global/workforcePools/wf/providers/p",
                "subject_token_type": "urn:ietf:params:oauth:token-type:id_token",
                "token_url": format!("{}/v1/token", server.uri()),
                "workforce_pool_user_project": "billing-project",
                "credential_source": {"file": subject}
            }),
        );
        Mock::given(method("POST"))
            .and(path("/v1/token"))
            .and(body_string_contains(
                "options=%7B%22userProject%22%3A%22billing-project%22%7D",
            ))
            .respond_with(token_reply("workforce"))
            .expect(1)
            .mount(&server)
            .await;
        let m = minter(&[("GOOGLE_APPLICATION_CREDENTIALS", &config)]);
        assert_eq!(m.get_default_chain_token().await.unwrap(), "workforce");
    }

    #[tokio::test]
    async fn only_a_workforce_audience_names_a_user_project() {
        let server = MockServer::builder().start().await;
        let dir = tempfile::tempdir().unwrap();
        let subject = dir.path().join("oidc");
        std::fs::write(&subject, "workload-subject").unwrap();
        let config = write_config(
            dir.path(),
            serde_json::json!({
                "type": "external_account",
                "audience": "//iam.googleapis.com/projects/1/locations/global/workloadIdentityPools/p/providers/x",
                "subject_token_type": "urn:ietf:params:oauth:token-type:id_token",
                "token_url": format!("{}/v1/token", server.uri()),
                "workforce_pool_user_project": "billing-project",
                "credential_source": {"file": subject}
            }),
        );
        Mock::given(method("POST"))
            .and(path("/v1/token"))
            .and(body_string_contains("options="))
            .respond_with(ResponseTemplate::new(400))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/token"))
            .respond_with(token_reply("workload"))
            .mount(&server)
            .await;
        let m = minter(&[("GOOGLE_APPLICATION_CREDENTIALS", &config)]);
        assert_eq!(m.get_default_chain_token().await.unwrap(), "workload");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn an_executable_source_runs_only_when_allowed() {
        let server = MockServer::builder().start().await;
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("issue-token.sh");
        std::fs::write(
            &script,
            "#!/bin/sh\nprintf '{\"version\":1,\"success\":true,\"token_type\":\"urn:ietf:params:oauth:token-type:jwt\",\"id_token\":\"exe-%s\",\"expiration_time\":%s}' \"$GOOGLE_EXTERNAL_ACCOUNT_INTERACTIVE\" \"$(($(date +%s)+600))\"\n",
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let config = write_config(
            dir.path(),
            serde_json::json!({
                "type": "external_account",
                "audience": "aud",
                "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
                "token_url": format!("{}/v1/token", server.uri()),
                "credential_source": {"executable": {"command": script, "timeout_millis": 5000}}
            }),
        );
        Mock::given(method("POST"))
            .and(path("/v1/token"))
            .and(body_string_contains("subject_token=exe-0"))
            .respond_with(token_reply("from-executable"))
            .expect(1)
            .mount(&server)
            .await;
        let denied = minter(&[("GOOGLE_APPLICATION_CREDENTIALS", &config)]);
        match denied.get_default_chain_token().await.unwrap_err() {
            BridgeError::InvalidUpstreamCredentials(msg) => {
                assert!(
                    msg.contains("GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES=1"),
                    "{msg}"
                )
            }
            other => panic!("{other:?}"),
        }
        let allowed = minter(&[
            ("GOOGLE_APPLICATION_CREDENTIALS", &config),
            ("GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES", "1"),
        ]);
        assert_eq!(
            allowed.get_default_chain_token().await.unwrap(),
            "from-executable"
        );
    }

    /// The gateway raises its own open-file limit; the program it runs starts
    /// under the one the gateway was given.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_executable_runs_under_the_inherited_open_file_limit() {
        use rustix::process::{getrlimit, setrlimit, Resource, Rlimit};
        let hard = getrlimit(Resource::Nofile).maximum;
        let given = Rlimit {
            current: Some(512),
            maximum: hard,
        };
        setrlimit(Resource::Nofile, given).unwrap();
        aisix_core::fd_limit::raise().unwrap();
        assert_eq!(aisix_core::fd_limit::soft(), hard);

        let server = MockServer::builder().start().await;
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("issue-token.sh");
        std::fs::write(
            &script,
            "#!/bin/sh\nprintf '{\"version\":1,\"success\":true,\"token_type\":\"urn:ietf:params:oauth:token-type:jwt\",\"id_token\":\"limit-%s-\",\"expiration_time\":%s}' \"$(ulimit -Sn)\" \"$(($(date +%s)+600))\"\n",
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let config = write_config(
            dir.path(),
            serde_json::json!({
                "type": "external_account",
                "audience": "aud",
                "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
                "token_url": format!("{}/v1/token", server.uri()),
                "credential_source": {"executable": {"command": script, "timeout_millis": 5000}}
            }),
        );
        Mock::given(method("POST"))
            .and(path("/v1/token"))
            .and(body_string_contains("subject_token=limit-512-"))
            .respond_with(token_reply("from-executable"))
            .expect(1)
            .mount(&server)
            .await;
        let minter = minter(&[
            ("GOOGLE_APPLICATION_CREDENTIALS", &config),
            ("GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES", "1"),
        ]);
        assert_eq!(
            minter.get_default_chain_token().await.unwrap(),
            "from-executable"
        );
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn an_executable_runs_for_its_own_timeout_not_the_mint_budget() {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("slow.sh");
        std::fs::write(&script, "#!/bin/sh\nsleep 5\n").unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let config = write_config(
            dir.path(),
            serde_json::json!({
                "type": "external_account",
                "audience": "aud",
                "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
                "token_url": "http://127.0.0.1:9/v1/token",
                "credential_source": {"executable": {"command": script, "timeout_millis": 120000}}
            }),
        );
        let m = minter(&[
            ("GOOGLE_APPLICATION_CREDENTIALS", &config),
            ("GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES", "1"),
        ]);
        // The paused clock jumps to the first deadline while the script runs.
        let err = m.get_default_chain_token().await.unwrap_err().to_string();
        assert!(err.contains("credential executable timed out"), "{err}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn an_executable_failure_does_not_echo_its_message() {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("fail.sh");
        std::fs::write(
            &script,
            "#!/bin/sh\nprintf '{\"version\":1,\"success\":false,\"code\":\"E1\",\"message\":\"refresh failed for Bearer leaked-secret\"}'\n",
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let config = write_config(
            dir.path(),
            serde_json::json!({
                "type": "external_account",
                "audience": "aud",
                "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
                "token_url": "http://127.0.0.1:9/v1/token",
                "credential_source": {"executable": {"command": script, "timeout_millis": 5000}}
            }),
        );
        let m = minter(&[
            ("GOOGLE_APPLICATION_CREDENTIALS", &config),
            ("GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES", "1"),
        ]);
        let err = m.get_default_chain_token().await.unwrap_err().to_string();
        assert!(err.contains("reported a failure"), "{err}");
        assert!(!err.contains("leaked-secret"), "{err}");
    }

    #[tokio::test]
    async fn an_aws_source_signs_get_caller_identity_with_metadata_credentials() {
        let server = MockServer::builder().start().await;
        let dir = tempfile::tempdir().unwrap();
        let audience = "//iam.googleapis.com/projects/1/locations/global/workloadIdentityPools/p/providers/aws";
        let config = write_config(
            dir.path(),
            serde_json::json!({
                "type": "external_account",
                "audience": audience,
                "subject_token_type": "urn:ietf:params:aws:token-type:aws4_request",
                "token_url": format!("{}/v1/token", server.uri()),
                "credential_source": {
                    "environment_id": "aws1",
                    "region_url": format!("{}/latest/meta-data/placement/availability-zone", server.uri()),
                    "url": format!("{}/latest/meta-data/iam/security-credentials", server.uri()),
                    "regional_cred_verification_url": "https://sts.{region}.amazonaws.com?Action=GetCallerIdentity&Version=2011-06-15",
                    "imdsv2_session_token_url": format!("{}/latest/api/token", server.uri())
                }
            }),
        );
        Mock::given(method("PUT"))
            .and(path("/latest/api/token"))
            .and(header("X-aws-ec2-metadata-token-ttl-seconds", "300"))
            .respond_with(ResponseTemplate::new(200).set_body_string("imds-session"))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/latest/meta-data/placement/availability-zone"))
            .and(header("X-aws-ec2-metadata-token", "imds-session"))
            .respond_with(ResponseTemplate::new(200).set_body_string("eu-west-3b"))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/latest/meta-data/iam/security-credentials"))
            .and(header("X-aws-ec2-metadata-token", "imds-session"))
            .respond_with(ResponseTemplate::new(200).set_body_string("gateway-role"))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path(
                "/latest/meta-data/iam/security-credentials/gateway-role",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "AccessKeyId": "ASIAEXAMPLE0000ROLE", "SecretAccessKey": "s", "Token": "session-tok"
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/token"))
            .respond_with(token_reply("from-aws"))
            .expect(1)
            .mount(&server)
            .await;
        let m = minter(&[("GOOGLE_APPLICATION_CREDENTIALS", &config)]);
        assert_eq!(m.get_default_chain_token().await.unwrap(), "from-aws");

        let sts = server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .find(|r| r.url.path() == "/v1/token")
            .unwrap();
        let form = sts_form(&sts);
        let decoded: String = url::form_urlencoded::parse(
            format!("x={}", form["subject_token"].replace('+', "%2B")).as_bytes(),
        )
        .next()
        .unwrap()
        .1
        .into_owned();
        let request: serde_json::Value = serde_json::from_str(&decoded).unwrap();
        assert_eq!(
            request["url"],
            "https://sts.eu-west-3.amazonaws.com?Action=GetCallerIdentity&Version=2011-06-15"
        );
        assert_eq!(request["method"], "POST");
        let header = |name: &str| {
            request["headers"]
                .as_array()
                .unwrap()
                .iter()
                .find(|h| h["key"].as_str().unwrap().eq_ignore_ascii_case(name))
                .map(|h| h["value"].as_str().unwrap().to_string())
        };
        assert_eq!(
            header("x-goog-cloud-target-resource").as_deref(),
            Some(audience)
        );
        assert_eq!(
            header("x-amz-security-token").as_deref(),
            Some("session-tok")
        );
        assert_eq!(
            header("host").as_deref(),
            Some("sts.eu-west-3.amazonaws.com")
        );
        let auth = header("authorization").unwrap();
        assert!(
            auth.starts_with("AWS4-HMAC-SHA256 Credential=ASIAEXAMPLE0000ROLE/")
                && auth.contains("/eu-west-3/sts/aws4_request")
                && auth.contains("x-goog-cloud-target-resource"),
            "{auth}"
        );
    }

    #[test]
    fn percent_encoding_matches_the_serialized_request_form() {
        assert_eq!(
            percent_encode(r#"{"a":"b c/d"}"#),
            "%7B%22a%22%3A%22b%20c/d%22%7D"
        );
        assert_eq!(
            impersonated_email("https://x/v1/projects/-/serviceAccounts/sa@p.iam.gserviceaccount.com:generateAccessToken"),
            Some("sa@p.iam.gserviceaccount.com")
        );
    }
}
