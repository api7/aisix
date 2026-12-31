//! AWS Secrets Manager.

use std::sync::Arc;
use std::time::Duration;

use aisix_core::models::{AwsStoreAuth, AwsStoreConfig, SecretErrorClass};
use aisix_gateway::aws_auth::{self, AssumeRole, AwsAuthMode, AwsAuthSpec};
use async_trait::async_trait;
use aws_credential_types::provider::error::CredentialsError;
use aws_credential_types::Credentials;
use reqwest::StatusCode;
use serde::Deserialize;
use serde_json::json;
use tokio::time::Instant;

use super::login::{Login, Service, SignedIn};
use super::{denied, http_client, read_body, unexpected, SecretError, SecretFetcher, SecretValue};

/// Credentials without an expiry, from the environment or a credentials
/// file, are taken again after this long, so that a rotated file is noticed.
const UNEXPIRING_REFRESH: Duration = Duration::from_secs(300);

struct Aws {
    http: reqwest::Client,
    login: AwsAuthSpec,
    endpoint: String,
}

pub(super) fn connect(config: &AwsStoreConfig) -> Result<Arc<dyn SecretFetcher>, SecretError> {
    Ok(Arc::new(SignedIn::new(Aws::new(config)?)))
}

fn error(class: SecretErrorClass, message: impl Into<String>) -> SecretError {
    SecretError::new(class, message)
}

/// The region's public endpoint.
fn endpoint(region: &str) -> String {
    // The SDK's table of partitions is private to it.
    let domain = match region.split_once('-').map_or(region, |(area, _)| area) {
        "cn" => "amazonaws.com.cn",
        "eusc" => "amazonaws.eu",
        _ if region.starts_with("us-iso-") => "c2s.ic.gov",
        _ if region.starts_with("us-isob-") => "sc2s.sgov.gov",
        _ if region.starts_with("us-isof-") => "csp.hci.ic.gov",
        _ if region.starts_with("eu-isoe-") => "cloud.adc-e.uk",
        _ => "amazonaws.com",
    };
    format!("https://secretsmanager.{region}.{domain}/")
}

/// The answer of `GetSecretValue`, or an error's. The error's `Message` is
/// not among the fields: nothing here is shown but known text.
#[derive(Default, Deserialize)]
struct Answer {
    #[serde(rename = "SecretString")]
    text: Option<String>,
    #[serde(rename = "__type")]
    error: Option<String>,
}

impl Aws {
    fn new(config: &AwsStoreConfig) -> Result<Self, SecretError> {
        let not_configured = |message: &str| error(SecretErrorClass::NotConfigured, message);
        let region = config.region.trim();
        // It becomes part of a host name.
        let in_region = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-';
        if region.is_empty() || !region.bytes().all(in_region) {
            return Err(not_configured("`aws.region` is not an AWS region"));
        }
        let endpoint = match &config.endpoint_url {
            Some(url) => {
                let url = url.trim();
                if aws_auth::unusable_endpoint(url).is_some() {
                    return Err(not_configured("`aws.endpoint_url` is not an HTTP(S) URL"));
                }
                url.to_owned()
            }
            None => endpoint(region),
        };
        let (mode, role_arn, external_id) = match &config.auth {
            AwsStoreAuth::DefaultChain {
                role_arn,
                external_id,
            } => (AwsAuthMode::DefaultChain, role_arn, external_id),
            AwsStoreAuth::Static {
                access_key_id,
                secret_access_key,
                session_token,
                role_arn,
                external_id,
            } => (
                AwsAuthMode::AccessKey {
                    access_key_id: access_key_id.clone(),
                    secret_access_key: secret_access_key.clone(),
                    session_token: session_token.clone(),
                },
                role_arn,
                external_id,
            ),
        };
        let login = AwsAuthSpec {
            mode,
            assume_role: role_arn.clone().map(|role_arn| AssumeRole {
                role_arn,
                external_id: external_id.clone(),
                role_session_name: None,
            }),
            region: region.to_owned(),
        };
        if let Some(field) = login.unsendable_credential() {
            return Err(not_configured(&format!(
                "`aws.auth.{field}` contains characters an HTTP header cannot carry"
            )));
        }
        Ok(Self {
            http: http_client()?,
            login,
            endpoint,
        })
    }
}

fn login_error(failure: &CredentialsError) -> SecretError {
    match failure {
        // The chain ends with the instance metadata service, and does not say
        // whether that has no credentials or gave no answer.
        CredentialsError::CredentialsNotLoaded(_) => error(
            SecretErrorClass::AuthFailed,
            "there are no AWS credentials in the gateway's environment, and none came from an \
             instance metadata service",
        )
        .that_may_arrive(),
        CredentialsError::ProviderTimedOut(_) => error(
            SecretErrorClass::Timeout,
            "the AWS login did not finish in time",
        ),
        _ if aws_auth::login_refused(failure) => error(
            SecretErrorClass::AuthFailed,
            "AWS refused the login; check the credentials, the role's trust policy and its \
             external ID",
        ),
        CredentialsError::InvalidConfiguration(_) => error(
            SecretErrorClass::NotConfigured,
            "the AWS configuration in the gateway's environment is not usable",
        ),
        _ => error(
            SecretErrorClass::Unreachable,
            "the AWS login could not be reached or failed",
        ),
    }
}

#[async_trait]
impl Service for Aws {
    type Session = Credentials;

    fn can_log_in_again(&self) -> bool {
        self.login.assume_role.is_some() || self.login.mode == AwsAuthMode::DefaultChain
    }

    async fn sign_in(&self) -> Result<Login<Credentials>, SecretError> {
        if let (
            AwsAuthMode::AccessKey {
                access_key_id,
                secret_access_key,
                session_token,
            },
            None,
        ) = (&self.login.mode, &self.login.assume_role)
        {
            return Ok(Login {
                session: Credentials::new(
                    access_key_id,
                    secret_access_key,
                    session_token.clone(),
                    None,
                    "aisix-secrets",
                ),
                expires_at: None,
                replace_at: None,
            });
        }
        let credentials = aws_auth::sign_in(&self.login)
            .await
            .map_err(|failure| login_error(&failure))?;
        Ok(match credentials.expiry() {
            Some(at) => {
                let lifetime = at
                    .duration_since(std::time::SystemTime::now())
                    .unwrap_or_default();
                Login::lasting(credentials, lifetime)
            }
            None => Login {
                session: credentials,
                expires_at: None,
                replace_at: Some(Instant::now() + UNEXPIRING_REFRESH),
            },
        })
    }

    async fn read(&self, name: &str, session: &Credentials) -> Result<SecretValue, SecretError> {
        let headers = [
            ("content-type", "application/x-amz-json-1.1"),
            ("x-amz-target", "secretsmanager.GetSecretValue"),
        ]
        .map(|(name, value)| (name.to_owned(), value.to_owned()));
        let body = json!({ "SecretId": name }).to_string();
        let signature = aisix_gateway::sigv4::sign_headers(
            session,
            "secretsmanager",
            &self.login.region,
            "POST",
            &self.endpoint,
            &headers,
            body.as_bytes(),
        )
        .map_err(|_| {
            error(
                SecretErrorClass::NotConfigured,
                "the request could not be signed; check `aws.endpoint_url`",
            )
        })?;
        let mut request = self.http.post(&self.endpoint).body(body);
        for (name, value) in headers.iter().chain(&signature) {
            request = request.header(name, value);
        }
        let response = request.send().await.map_err(SecretError::no_response)?;
        let status = response.status();
        let answer: Option<Answer> = serde_json::from_slice(&read_body(response).await?).ok();
        if !status.is_success() {
            let kind = answer.and_then(|answer| answer.error).unwrap_or_default();
            return Err(refusal(status, &kind));
        }
        match answer {
            Some(Answer {
                text: Some(text), ..
            }) => Ok(SecretValue::Text(text)),
            Some(_) => Err(error(
                SecretErrorClass::InvalidValue,
                "the secret is binary; only `SecretString` can be read",
            )),
            None => Err(error(
                SecretErrorClass::NotConfigured,
                "the answer is not one of AWS Secrets Manager's; check `aws.endpoint_url`",
            )),
        }
    }
}

/// What an error is, by its type: nearly all of them are HTTP 400.
fn refusal(status: StatusCode, kind: &str) -> SecretError {
    // `com.amazonaws.secretsmanager#ResourceNotFoundException`
    match kind.rsplit('#').next().unwrap_or(kind) {
        "ResourceNotFoundException" => error(
            SecretErrorClass::NotFound,
            "AWS Secrets Manager has no such secret, or no current version of it",
        ),
        "InvalidRequestException" => error(
            SecretErrorClass::NotFound,
            "the secret cannot be read in its state, as when it is scheduled for deletion",
        ),
        "AccessDeniedException" => denied("AWS Secrets Manager", status),
        "InvalidParameterException" | "ValidationException" => error(
            SecretErrorClass::InvalidReference,
            "AWS Secrets Manager does not accept the secret's name",
        ),
        "DecryptionFailure" => error(
            SecretErrorClass::PermissionDenied,
            "AWS Secrets Manager cannot decrypt the secret with its KMS key",
        ),
        "UnrecognizedClientException"
        | "InvalidClientTokenId"
        | "InvalidSignatureException"
        | "SignatureDoesNotMatch"
        | "IncompleteSignatureException"
        | "MissingAuthenticationTokenException"
        | "NotAuthorized"
        | "ExpiredTokenException"
        | "RequestExpired" => error(
            SecretErrorClass::AuthFailed,
            "AWS Secrets Manager does not accept the gateway's AWS credentials",
        ),
        "ThrottlingException" | "TooManyRequestsException" => error(
            SecretErrorClass::Throttled,
            "AWS Secrets Manager limits the requests",
        ),
        _ => unexpected("AWS Secrets Manager", status),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use wiremock::matchers::{body_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn store(endpoint: &str) -> SignedIn<Aws> {
        let config = serde_json::from_value(json!({
            "region": "us-west-2", "endpoint_url": endpoint,
            "auth": {"type": "static", "access_key_id": "AKID", "secret_access_key": "s3cret",
                     "session_token": "session"}
        }))
        .unwrap();
        SignedIn::new(Aws::new(&config).unwrap())
    }

    async fn read(endpoint: &str, name: &str) -> Result<String, &'static str> {
        match store(endpoint).fetch(name).await {
            Ok(value) => Ok(value.select(None).unwrap()),
            Err(e) => {
                assert!(!e.message.contains("canary"), "{e:?}");
                Err(e.class.as_str())
            }
        }
    }

    #[tokio::test]
    async fn a_read_is_a_signed_get_secret_value() {
        let name = "arn:aws:secretsmanager:us-west-2:1:secret:/team//openai-AbCdEf";
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/"))
            .and(header("x-amz-target", "secretsmanager.GetSecretValue"))
            .and(header("content-type", "application/x-amz-json-1.1"))
            .and(header("x-amz-security-token", "session"))
            .and(body_json(json!({ "SecretId": name })))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"SecretString": "v", "Name": "n"})),
            )
            .expect(1)
            .mount(&server)
            .await;
        assert_eq!(read(&server.uri(), name).await.unwrap(), "v");
        let request = &server.received_requests().await.unwrap()[0];
        let signature = request.headers["authorization"].to_str().unwrap();
        assert!(
            signature.starts_with("AWS4-HMAC-SHA256 Credential=AKID/")
                && signature.contains("/us-west-2/secretsmanager/aws4_request")
                && signature.contains("x-amz-target"),
            "{signature}"
        );
    }

    #[tokio::test]
    async fn answers_are_classified_by_their_type() {
        let failure =
            |kind: &str| json!({"__type": kind, "Message": "canary", "message": "canary"});
        let cases: [(u16, Value, &str); 13] = [
            (400, failure("AccessDeniedException"), "permission_denied"),
            (400, failure("ResourceNotFoundException"), "not_found"),
            (
                400,
                failure("com.amazonaws.secretsmanager#InvalidRequestException"),
                "not_found",
            ),
            (400, failure("UnrecognizedClientException"), "auth_failed"),
            (400, failure("ExpiredTokenException"), "auth_failed"),
            (400, failure("DecryptionFailure"), "permission_denied"),
            (400, failure("ValidationException"), "invalid_reference"),
            (400, failure("ThrottlingException"), "throttled"),
            (400, failure("SomethingNew"), "not_configured"),
            (500, failure("InternalServiceError"), "unreachable"),
            (403, failure("OptInRequired"), "permission_denied"),
            (200, json!({"SecretBinary": "Y2FuYXJ5"}), "invalid_value"),
            (200, json!("canary"), "not_configured"),
        ];
        for (status, body, expected) in cases {
            let server = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(status).set_body_json(&body))
                // A fixed key pair is not worth another login.
                .expect(1)
                .mount(&server)
                .await;
            assert_eq!(read(&server.uri(), "n").await, Err(expected), "{body}");
        }
        assert_eq!(read("http://127.0.0.1:1", "n").await, Err("unreachable"));
    }

    #[test]
    fn missing_credentials_are_a_login_failure_that_start_up_waits_out() {
        let missing = login_error(&CredentialsError::not_loaded("canary"));
        assert_eq!(missing.class, SecretErrorClass::AuthFailed);
        assert!(missing.message.starts_with("there are no AWS credentials"));
        assert!(!missing.is_answer());
        assert!(error(SecretErrorClass::AuthFailed, "refused").is_answer());
    }

    #[test]
    fn the_endpoint_follows_the_region() {
        for (region, expected) in [
            (
                "eu-west-1",
                "https://secretsmanager.eu-west-1.amazonaws.com/",
            ),
            (
                "us-gov-west-1",
                "https://secretsmanager.us-gov-west-1.amazonaws.com/",
            ),
            (
                "cn-north-1",
                "https://secretsmanager.cn-north-1.amazonaws.com.cn/",
            ),
            (
                "eusc-de-east-1",
                "https://secretsmanager.eusc-de-east-1.amazonaws.eu/",
            ),
            (
                "us-iso-east-1",
                "https://secretsmanager.us-iso-east-1.c2s.ic.gov/",
            ),
        ] {
            assert_eq!(endpoint(region), expected);
        }
        for (field, value) in [
            ("region", "x.example/"),
            ("region", " "),
            ("endpoint_url", "vpce.example"),
        ] {
            let mut config = json!({"region": "r-1", "auth": {"type": "default_chain"}});
            config[field] = json!(value);
            let Err(refused) = Aws::new(&serde_json::from_value(config).unwrap()) else {
                panic!("{field} {value:?} was accepted")
            };
            assert_eq!(refused.class, SecretErrorClass::NotConfigured);
        }
    }
}
