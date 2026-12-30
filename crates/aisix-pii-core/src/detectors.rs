//! The built-in detector ids of `kind: "pii"` guardrails, and the
//! credential formats behind `api_key` and the `secret_*` detectors.
//!
//! This is the one list the resource schema's detector enum, the
//! `api_key` detector and the per-service `secret_*` detectors are all
//! built from, so a credential format added here is matched by `api_key`
//! and selectable on its own in the same change. The patterns follow each
//! vendor's published token format. They were cross-checked against the
//! rule set of gitleaks (<https://github.com/gitleaks/gitleaks>,
//! Copyright (c) 2019 Zachary Rice, MIT License); only rules whose token
//! has a fixed prefix or structure are carried, not the ones that need a
//! nearby keyword or an entropy score to tell a token from random text.

/// The detector that matches every credential format in
/// [`SECRET_DETECTORS`], under one name.
pub const API_KEY_DETECTOR: &str = "api_key";

/// Built-in detector ids other than `api_key` and the `secret_*` ids, in
/// the order the resource schema lists them.
pub const PII_DETECTOR_IDS: &[&str] = &[
    "email",
    "china_mobile",
    "china_id_card",
    "bank_card",
    "us_ssn",
    "ip_address",
    "jwt",
    "private_key",
    "iban",
    "us_itin",
    "us_ssn_no_dash",
    "uk_nino",
    "eu_vat_id",
    "de_tax_id",
    "phone_number",
    "india_pan",
    "india_aadhaar",
    "nl_bsn",
    "br_cpf",
    "br_cnpj",
    "br_rg",
    "au_tfn",
    "au_abn",
    "au_medicare",
    "fr_nir",
    "uae_emirates_id",
    "sg_nric",
    "ca_sin",
    "ca_ohip",
    "ca_on_drivers_licence",
    "passport_number",
    "sg_bank_account",
    "ca_bank_account",
    "ca_immigration_doc",
    "fr_postal_code",
    "sg_postal_code",
    "ca_postal_code",
];

/// One credential format.
pub struct SecretDetector {
    /// The `secret_<service>_<credential>` detector id; `None` for a format
    /// only `api_key` matches because it names no single service.
    pub id: Option<&'static str>,
    pub display_name: &'static str,
    pub description: &'static str,
    /// A regular expression without capture groups. Its matches are masked
    /// whole.
    pub pattern: &'static str,
    /// The format starts with characters that also occur inside base64
    /// data, so a match counts only on its own: not after `/` or `+`, and
    /// not followed by a base64 character.
    pub standalone: bool,
}

const fn secret(
    id: &'static str,
    display_name: &'static str,
    description: &'static str,
    pattern: &'static str,
) -> SecretDetector {
    SecretDetector {
        id: Some(id),
        display_name,
        description,
        pattern,
        standalone: false,
    }
}

impl SecretDetector {
    const fn standalone(mut self) -> Self {
        self.standalone = true;
        self
    }
}

/// Every credential format `api_key` matches. A `secret_*` id is listed
/// once; format variants of one credential share it.
pub const SECRET_DETECTORS: &[SecretDetector] = &[
    secret(
        "secret_1password_secret_key",
        "1Password secret key",
        "1Password account secret key (A3-…).",
        r"(?-u:\b)A3-[A-Z0-9]{6}-(?:[A-Z0-9]{11}|[A-Z0-9]{6}-[A-Z0-9]{5})-[A-Z0-9]{5}-[A-Z0-9]{5}-[A-Z0-9]{5}(?-u:\b)",
    ),
    secret(
        "secret_1password_service_account_token",
        "1Password service account token",
        "1Password service account token (ops_eyJ…).",
        r"(?-u:\b)ops_eyJ[A-Za-z0-9+/]{250,}={0,3}",
    ),
    secret(
        "secret_adobe_client_secret",
        "Adobe client secret",
        "Adobe Developer Console OAuth client secret (p8e-…).",
        r"(?-u:\b)p8e-[A-Za-z0-9]{32}(?-u:\b)",
    ),
    secret(
        "secret_age_secret_key",
        "age secret key",
        "Private key of the age file-encryption tool (AGE-SECRET-KEY-1…).",
        r"AGE-SECRET-KEY-1[QPZRY9X8GF2TVDW0S3JN54KHCE6MUA7L]{58}",
    ),
    secret(
        "secret_airtable_token",
        "Airtable personal access token",
        "Airtable personal access token (pat….…).",
        r"(?-u:\b)pat[A-Za-z0-9]{14}\.[a-f0-9]{64}(?-u:\b)",
    ),
    secret(
        "secret_alibaba_access_key_id",
        "Alibaba Cloud AccessKey ID",
        "Alibaba Cloud AccessKey ID (LTAI…).",
        r"(?-u:\b)LTAI[A-Za-z0-9]{20}(?-u:\b)",
    ),
    secret(
        "secret_anthropic_api_key",
        "Anthropic API key",
        "Anthropic API or Admin API key (sk-ant-…).",
        r"(?-u:\b)sk-ant-[A-Za-z0-9_-]{20,}",
    ),
    secret(
        "secret_artifactory_token",
        "JFrog Artifactory token",
        "JFrog Artifactory API key (AKCp…) or reference token (cmVmd…).",
        r"(?-u:\b)(?:AKCp[A-Za-z0-9]{69}|cmVmd[A-Za-z0-9]{59})(?-u:\b)",
    )
    .standalone(),
    secret(
        "secret_atlassian_api_token",
        "Atlassian API token",
        "Atlassian (Jira, Confluence) API token (ATATT3…).",
        r"(?-u:\b)ATATT3[A-Za-z0-9_=-]{20,}",
    ),
    secret(
        "secret_authress_access_key",
        "Authress access key",
        "Authress service client access key.",
        r"(?-u:\b)(?:sc|ext|scauth|authress)_[A-Za-z0-9]{5,30}\.[A-Za-z0-9]{4,6}\.acc[_-][A-Za-z0-9-]{10,32}\.[A-Za-z0-9+/_=-]{30,120}",
    ),
    secret(
        "secret_aws_access_key_id",
        "AWS access key ID",
        "AWS access key ID (AKIA…, ASIA…, ABIA…, ACCA…, A3T…).",
        r"(?-u:\b)(?:A3T[A-Z0-9]|AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}(?-u:\b)",
    ),
    secret(
        "secret_aws_bedrock_api_key",
        "Amazon Bedrock API key",
        "Amazon Bedrock long-term (ABSK…) or short-term (bedrock-api-key-…) API key.",
        r"(?-u:\b)(?:ABSK[A-Za-z0-9+/]{109,269}={0,2}|bedrock-api-key-YmVkcm9jay5hbWF6b25hd3MuY29t[A-Za-z0-9+/=]*)",
    )
    .standalone(),
    secret(
        "secret_azure_ad_client_secret",
        "Microsoft Entra client secret",
        "Microsoft Entra ID (Azure AD) application client secret (…Q~…).",
        r"(?-u:\b)[A-Za-z0-9_~.]{3}\dQ~[A-Za-z0-9_~.-]{31,34}",
    ),
    secret(
        "secret_brevo_api_key",
        "Brevo API key",
        "Brevo (formerly Sendinblue) API key (xkeysib-…).",
        r"(?-u:\b)xkeysib-[a-f0-9]{64}-[A-Za-z0-9]{16}(?-u:\b)",
    ),
    secret(
        "secret_clickhouse_api_secret",
        "ClickHouse Cloud API secret",
        "ClickHouse Cloud API key secret (4b1d…).",
        r"(?-u:\b)4b1d[A-Za-z0-9]{38}(?-u:\b)",
    )
    .standalone(),
    secret(
        "secret_clojars_token",
        "Clojars deploy token",
        "Clojars deploy token (CLOJARS_…).",
        r"(?-u:\b)CLOJARS_[A-Za-z0-9]{60}(?-u:\b)",
    ),
    secret(
        "secret_cloudflare_origin_ca_key",
        "Cloudflare Origin CA key",
        "Cloudflare Origin CA key (v1.0-…).",
        r"(?-u:\b)v1\.0-[a-f0-9]{24}-[a-f0-9]{146}(?-u:\b)",
    ),
    secret(
        "secret_database_connection_string",
        "Database connection string",
        "PostgreSQL, MySQL, MongoDB, Redis or AMQP connection URL that carries a password.",
        r#"(?-u:\b)(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|rediss?|amqps?)(?:\+[A-Za-z0-9_]+)?://[^\s/:@"'<>]*:[^\s/@"'<>]+@(?:[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*|\[[0-9A-Fa-f:]+\])(?::\d{1,5})?(?:/(?:[A-Za-z0-9._~/%?&+=:@-]*[A-Za-z0-9_~/%?&+=:@-])?)?"#,
    ),
    secret(
        "secret_databricks_token",
        "Databricks access token",
        "Databricks personal access token (dapi…).",
        r"(?-u:\b)dapi[a-f0-9]{32}(?:-\d)?(?-u:\b)",
    ),
    secret(
        "secret_defined_networking_token",
        "Defined Networking API token",
        "Defined Networking (Nebula) API token (dnkey-…).",
        r"(?-u:\b)dnkey-[A-Za-z0-9=_-]{26}-[A-Za-z0-9=_-]{52}",
    ),
    secret(
        "secret_digitalocean_token",
        "DigitalOcean token",
        "DigitalOcean personal access, OAuth or refresh token (dop_v1_…, doo_v1_…, dor_v1_…).",
        r"(?-u:\b)do[oprs]_v1_[a-f0-9]{64}(?-u:\b)",
    ),
    secret(
        "secret_doppler_token",
        "Doppler token",
        "Doppler personal, service, service account, CLI, SCIM or audit token (dp.pt.…, dp.st.…).",
        r"(?-u:\b)dp\.(?:pt|st|sa|ct|scim|audit)\.(?:[A-Za-z0-9_-]{1,40}\.)?[A-Za-z0-9]{40,44}(?-u:\b)",
    ),
    secret(
        "secret_duffel_token",
        "Duffel access token",
        "Duffel API access token (duffel_live_…, duffel_test_…).",
        r"(?-u:\b)duffel_(?:test|live)_[A-Za-z0-9_=-]{43}",
    ),
    secret(
        "secret_dynatrace_token",
        "Dynatrace API token",
        "Dynatrace API token (dt0c01.…).",
        r"(?-u:\b)dt0c01\.[A-Za-z0-9]{24}\.[A-Za-z0-9]{64}(?-u:\b)",
    ),
    secret(
        "secret_easypost_api_key",
        "EasyPost API key",
        "EasyPost production (EZAK…) or test (EZTK…) API key.",
        r"(?-u:\b)EZ[AT]K[A-Za-z0-9]{54}(?-u:\b)",
    ),
    secret(
        "secret_facebook_access_token",
        "Facebook access token",
        "Meta (Facebook) page or user access token (EAAM…, EAAC…).",
        r"(?-u:\b)EAA[MC][A-Za-z0-9]{100,}",
    )
    .standalone(),
    secret(
        "secret_flutterwave_key",
        "Flutterwave key",
        "Flutterwave secret, public or encryption key (FLWSECK…, FLWPUBK…).",
        r"(?-u:\b)FLW(?:SECK|PUBK)(?:_TEST)?-(?:[A-Ha-h0-9]{32}-X|[A-Ha-h0-9]{12})(?-u:\b)",
    ),
    secret(
        "secret_flyio_token",
        "Fly.io access token",
        "Fly.io access token (fo1_…, fm1a_…, fm1r_…, fm2_…).",
        r"(?-u:\b)(?:fo1_[A-Za-z0-9_-]{43}|fm1[ar]_[A-Za-z0-9+/]{100,}={0,3}|fm2_[A-Za-z0-9+/]{100,}={0,3})",
    ),
    secret(
        "secret_frameio_token",
        "Frame.io API token",
        "Frame.io developer token (fio-u-…).",
        r"(?-u:\b)fio-u-[A-Za-z0-9_=-]{64}",
    ),
    secret(
        "secret_github_token",
        "GitHub token",
        "GitHub personal access token (classic or fine-grained), OAuth, app or refresh token (ghp_…, github_pat_…, gho_…, ghu_…, ghs_…, ghr_…).",
        r"(?-u:\b)(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})(?-u:\b)",
    ),
    secret(
        "secret_gitlab_token",
        "GitLab token",
        "GitLab personal, project, deploy, runner, CI/CD job, feed, mail, agent, OAuth, trigger, SCIM or feature-flag token (glpat-…, gldt-…, glrt-…).",
        r"(?-u:\b)(?:glpat-[A-Za-z0-9_-]{20,}(?:\.[A-Za-z0-9_-]+)*|glcbt-[A-Za-z0-9]{1,5}_[A-Za-z0-9_-]{20}|gldt-[A-Za-z0-9_-]{20}|glffct-[A-Za-z0-9_-]{20}|glft-[A-Za-z0-9_-]{20}|glimt-[A-Za-z0-9_-]{25}|glagent-[A-Za-z0-9_-]{50}|gloas-[A-Za-z0-9_-]{64}|glptt-[a-f0-9]{40}|glrt-[A-Za-z0-9_.-]{20,}|glsoat-[A-Za-z0-9_-]{20}|GR1348941[A-Za-z0-9_-]{20})",
    ),
    secret(
        "secret_google_api_key",
        "Google API key",
        "Google Cloud or Gemini API key (AIza…).",
        r"(?-u:\b)AIza[0-9A-Za-z_-]{35}(?-u:\b)",
    ),
    secret(
        "secret_google_oauth_client_secret",
        "Google OAuth client secret",
        "Google OAuth 2.0 client secret (GOCSPX-…).",
        r"(?-u:\b)GOCSPX-[A-Za-z0-9_-]{20,}",
    ),
    secret(
        "secret_grafana_token",
        "Grafana token",
        "Grafana API key (eyJrIjoi…), Grafana Cloud access policy token (glc_…) or service account token (glsa_…).",
        r"(?-u:\b)(?:eyJrIjoi[A-Za-z0-9]{70,400}={0,3}|glc_[A-Za-z0-9+/]{32,400}={0,3}|glsa_[A-Za-z0-9]{32}_[A-Fa-f0-9]{8}(?-u:\b))",
    )
    .standalone(),
    secret(
        "secret_harness_token",
        "Harness access token",
        "Harness personal or service account token (pat.…, sat.…).",
        r"(?-u:\b)(?:pat|sat)\.[A-Za-z0-9_-]{22}\.[A-Za-z0-9]{24}\.[A-Za-z0-9]{20}(?-u:\b)",
    ),
    secret(
        "secret_hashicorp_terraform_token",
        "HCP Terraform API token",
        "HCP Terraform (Terraform Cloud) API token (….atlasv1.…).",
        r"(?-u:\b)[A-Za-z0-9]{14}\.atlasv1\.[A-Za-z0-9_=-]{60,70}",
    ),
    secret(
        "secret_hashicorp_vault_token",
        "HashiCorp Vault token",
        "HashiCorp Vault service or batch token (hvs.…, hvb.…).",
        r"(?-u:\b)(?:hvs\.[A-Za-z0-9_-]{90,120}|hvb\.[A-Za-z0-9_-]{138,300})",
    ),
    secret(
        "secret_heroku_api_key",
        "Heroku API key",
        "Heroku platform API key (HRKU-AA…).",
        r"(?-u:\b)HRKU-AA[A-Za-z0-9_-]{58}",
    ),
    secret(
        "secret_huggingface_token",
        "Hugging Face token",
        "Hugging Face user access token (hf_…) or organization API token (api_org_…).",
        r"(?-u:\b)(?:hf_[A-Za-z0-9]{30,}|api_org_[A-Za-z]{34})(?-u:\b)",
    ),
    secret(
        "secret_infracost_token",
        "Infracost API token",
        "Infracost API token (ico-…).",
        r"(?-u:\b)ico-[A-Za-z0-9]{32}(?-u:\b)",
    ),
    secret(
        "secret_intra42_client_secret",
        "42 Intra client secret",
        "42 school Intra API client secret (s-s4t2ud-…, s-s4t2af-…).",
        r"(?-u:\b)s-s4t2(?:ud|af)-[a-fA-F0-9]{64}(?-u:\b)",
    ),
    secret(
        "secret_langfuse_api_key",
        "Langfuse API key",
        "Langfuse secret or public API key (sk-lf-…, pk-lf-…).",
        r"(?-u:\b)(?:sk|pk)-lf-[A-Za-z0-9_-]{16,}",
    ),
    secret(
        "secret_linear_api_key",
        "Linear API key",
        "Linear personal API key (lin_api_…).",
        r"(?-u:\b)lin_api_[A-Za-z0-9]{32,}(?-u:\b)",
    ),
    secret(
        "secret_mapbox_token",
        "Mapbox access token",
        "Mapbox public, secret or temporary access token (pk.eyJ…, sk.eyJ…, tk.eyJ…).",
        r"(?-u:\b)[pst]k\.eyJ[A-Za-z0-9_-]{50,}\.[A-Za-z0-9_-]{22}(?-u:\b)",
    ),
    secret(
        "secret_maxmind_license_key",
        "MaxMind license key",
        "MaxMind GeoIP license key (…_mmk).",
        r"(?-u:\b)[A-Za-z0-9]{6}_[A-Za-z0-9]{29}_mmk(?-u:\b)",
    ),
    secret(
        "secret_microsoft_teams_webhook_url",
        "Microsoft Teams webhook URL",
        "Microsoft Teams incoming webhook URL (….webhook.office.com/webhookb2/…).",
        r"https://[a-z0-9]+\.webhook\.office\.com/webhookb2/[a-z0-9]{8}-(?:[a-z0-9]{4}-){3}[a-z0-9]{12}@[a-z0-9]{8}-(?:[a-z0-9]{4}-){3}[a-z0-9]{12}/IncomingWebhook/[a-z0-9]{32}/[a-z0-9]{8}-(?:[a-z0-9]{4}-){3}[a-z0-9]{12}",
    ),
    secret(
        "secret_new_relic_api_key",
        "New Relic API key",
        "New Relic user API key (NRAK-…), insert key (NRII-…) or browser key (NRJS-…).",
        r"(?-u:\b)(?:NRAK-[A-Za-z0-9]{27}|NRII-[A-Za-z0-9-]{32}|NRJS-[a-f0-9]{19})(?-u:\b)",
    ),
    secret(
        "secret_notion_token",
        "Notion integration token",
        "Notion integration token (ntn_…).",
        r"(?-u:\b)ntn_[0-9]{11}[A-Za-z0-9]{35}(?-u:\b)",
    ),
    secret(
        "secret_npm_token",
        "npm access token",
        "npm access token (npm_…).",
        r"(?-u:\b)npm_[A-Za-z0-9]{36}(?-u:\b)",
    ),
    secret(
        "secret_octopus_deploy_api_key",
        "Octopus Deploy API key",
        "Octopus Deploy API key (API-…).",
        r"(?-u:\b)API-[A-Z0-9]{26}(?-u:\b)",
    ),
    secret(
        "secret_openai_api_key",
        "OpenAI API key",
        "OpenAI project, service account, admin or user API key (sk-proj-…, sk-svcacct-…, sk-admin-…, sk-…T3BlbkFJ…).",
        r"(?-u:\b)(?:sk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{20}T3BlbkFJ[A-Za-z0-9]{20}(?-u:\b))",
    ),
    secret(
        "secret_openrouter_api_key",
        "OpenRouter API key",
        "OpenRouter API key (sk-or-v1-…).",
        r"(?-u:\b)sk-or-v1-[0-9a-f]{64}(?-u:\b)",
    ),
    secret(
        "secret_openshift_token",
        "OpenShift user token",
        "Red Hat OpenShift user token (sha256~…).",
        r"(?-u:\b)sha256~[A-Za-z0-9_-]{43}(?-u:\b)",
    ),
    secret(
        "secret_perplexity_api_key",
        "Perplexity API key",
        "Perplexity API key (pplx-…).",
        r"(?-u:\b)pplx-[A-Za-z0-9]{48}(?-u:\b)",
    ),
    secret(
        "secret_planetscale_token",
        "PlanetScale token",
        "PlanetScale service token, OAuth token or database password (pscale_tkn_…, pscale_oauth_…, pscale_pw_…).",
        r"(?-u:\b)pscale_(?:tkn|oauth|pw)_[A-Za-z0-9_=.-]{32,64}",
    ),
    secret(
        "secret_plaid_access_token",
        "Plaid access token",
        "Plaid item access token (access-sandbox-…, access-development-…, access-production-…).",
        r"(?-u:\b)access-(?:sandbox|development|production)-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?-u:\b)",
    ),
    secret(
        "secret_postman_api_key",
        "Postman API key",
        "Postman API key (PMAK-…).",
        r"(?-u:\b)PMAK-[A-Fa-f0-9]{24}-[A-Fa-f0-9]{34}(?-u:\b)",
    ),
    secret(
        "secret_prefect_token",
        "Prefect API key",
        "Prefect Cloud API key (pnu_…).",
        r"(?-u:\b)pnu_[A-Za-z0-9]{36}(?-u:\b)",
    ),
    secret(
        "secret_pulumi_token",
        "Pulumi access token",
        "Pulumi Cloud access token (pul-…).",
        r"(?-u:\b)pul-[a-f0-9]{40}(?-u:\b)",
    ),
    secret(
        "secret_pypi_token",
        "PyPI API token",
        "PyPI or TestPyPI upload token (pypi-AgE…).",
        r"(?-u:\b)pypi-AgE(?:IcHlwaS5vcmc|NdGVzdC5weXBpLm9yZw)[A-Za-z0-9_-]{40,}",
    ),
    secret(
        "secret_readme_api_key",
        "ReadMe API key",
        "ReadMe API key (rdme_…).",
        r"(?-u:\b)rdme_[a-z0-9]{70}(?-u:\b)",
    ),
    secret(
        "secret_rubygems_token",
        "RubyGems API key",
        "RubyGems API key (rubygems_…).",
        r"(?-u:\b)rubygems_[a-f0-9]{48}(?-u:\b)",
    ),
    secret(
        "secret_scalingo_token",
        "Scalingo API token",
        "Scalingo API token (tk-us-…).",
        r"(?-u:\b)tk-us-[A-Za-z0-9_-]{48}",
    ),
    secret(
        "secret_sendgrid_api_key",
        "SendGrid API key",
        "Twilio SendGrid API key (SG.….…).",
        r"(?-u:\b)SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{32,}",
    ),
    secret(
        "secret_sentry_token",
        "Sentry token",
        "Sentry user auth token (sntryu_…) or organization token (sntrys_…).",
        r"(?-u:\b)(?:sntryu_[a-f0-9]{64}(?-u:\b)|sntrys_eyJpYXQiO[A-Za-z0-9+/]{10,200}(?:LCJyZWdpb25fdXJs|InJlZ2lvbl91cmwi|cmVnaW9uX3VybCI6)[A-Za-z0-9+/]{10,200}={0,2}_[A-Za-z0-9+/]{43})",
    ),
    secret(
        "secret_settlemint_token",
        "SettleMint access token",
        "SettleMint application, personal or service access token (sm_aat_…, sm_pat_…, sm_sat_…).",
        r"(?-u:\b)sm_(?:aat|pat|sat)_[A-Za-z0-9]{16}(?-u:\b)",
    ),
    secret(
        "secret_shippo_token",
        "Shippo API token",
        "Shippo live or test API token (shippo_live_…, shippo_test_…).",
        r"(?-u:\b)shippo_(?:live|test)_[a-fA-F0-9]{40}(?-u:\b)",
    ),
    secret(
        "secret_shopify_token",
        "Shopify token",
        "Shopify access token or shared secret (shpat_…, shpca_…, shppa_…, shpss_…).",
        r"(?-u:\b)shp(?:at|ca|pa|ss)_[a-fA-F0-9]{32}(?-u:\b)",
    ),
    secret(
        "secret_sidekiq_credential_url",
        "Sidekiq Enterprise credential URL",
        "Sidekiq Pro/Enterprise gem source URL carrying its credentials.",
        r"(?i:https?://[a-f0-9]{8}:[a-f0-9]{8}@(?:gems|enterprise)\.contribsys\.com)",
    ),
    secret(
        "secret_slack_token",
        "Slack token",
        "Slack bot, user, app, configuration or legacy token (xoxb-…, xoxp-…, xapp-…, xoxe-…).",
        r"(?-u:\b)(?:xox[abeoprs]-[A-Za-z0-9-]{10,}|xoxe\.xox[bp]-\d-[A-Za-z0-9]{163,166}|xapp-\d-[A-Za-z0-9]+-\d+-[A-Za-z0-9]+)",
    ),
    secret(
        "secret_slack_webhook_url",
        "Slack webhook URL",
        "Slack incoming webhook or workflow trigger URL (hooks.slack.com/…).",
        r"(?:https?://)?hooks\.slack(?:-gov)?\.com/(?:services|workflows|triggers)/[A-Za-z0-9+/_-]{20,}",
    ),
    secret(
        "secret_sonarqube_token",
        "SonarQube token",
        "SonarQube user, project analysis or global analysis token (squ_…, sqp_…, sqa_…).",
        r"(?-u:\b)sq[upa]_[a-f0-9]{40}(?-u:\b)",
    ),
    secret(
        "secret_sourcegraph_token",
        "Sourcegraph access token",
        "Sourcegraph access token (sgp_…).",
        r"(?-u:\b)sgp_(?:[a-fA-F0-9]{16}_|local_)?[a-fA-F0-9]{40}(?-u:\b)",
    ),
    secret(
        "secret_square_token",
        "Square token",
        "Square access token or application secret (EAAA…, sq0atp-…, sq0csp-…).",
        r"(?-u:\b)(?:EAAA[A-Za-z0-9_-]{22,60}|sq0(?:atp|csp)-[A-Za-z0-9_-]{22,60})",
    )
    .standalone(),
    secret(
        "secret_stripe_api_key",
        "Stripe API key",
        "Stripe secret or restricted API key, live or test (sk_live_…, rk_live_…, sk_test_…, rk_test_…).",
        r"(?-u:\b)(?:sk|rk)_(?:test|live|prod)_[A-Za-z0-9]{10,}(?-u:\b)",
    ),
    secret(
        "secret_twilio_api_key",
        "Twilio API key",
        "Twilio API key SID (SK…).",
        r"(?-u:\b)SK[0-9a-fA-F]{32}(?-u:\b)",
    ),
    secret(
        "secret_twitter_bearer_token",
        "X (Twitter) bearer token",
        "X (Twitter) API app-only bearer token (AAAAAAAAAAAAAAAAAAAAA…).",
        r"(?-u:\b)A{22}[A-Za-z0-9%]{80,100}",
    )
    .standalone(),
    secret(
        "secret_typeform_token",
        "Typeform API token",
        "Typeform personal access token (tfp_…).",
        r"(?-u:\b)tfp_[A-Za-z0-9_.=-]{59}",
    ),
    secret(
        "secret_yandex_api_key",
        "Yandex Cloud API key",
        "Yandex Cloud API key (AQVN…).",
        r"(?-u:\b)AQVN[A-Za-z0-9_-]{35,38}",
    )
    .standalone(),
    secret(
        "secret_yandex_iam_token",
        "Yandex Cloud IAM token",
        "Yandex Cloud IAM token (t1.….…).",
        r"(?-u:\b)t1\.[A-Za-z0-9_-]+=*\.[A-Za-z0-9_-]{86}",
    ),
    // Many model providers issue `sk-` keys with no further marker, so this
    // format names no single service; `api_key` matched it before the
    // per-service ids existed.
    SecretDetector {
        id: None,
        display_name: "Other sk- API key",
        description: "API key with an sk- prefix and no service-specific marker.",
        pattern: r"(?-u:\b)sk-[A-Za-z0-9_-]{20,}",
        standalone: false,
    },
];

/// Every built-in detector id, in the order the resource schema lists them.
pub fn builtin_detector_ids() -> impl Iterator<Item = &'static str> {
    PII_DETECTOR_IDS
        .iter()
        .copied()
        .chain(std::iter::once(API_KEY_DETECTOR))
        .chain(SECRET_DETECTORS.iter().filter_map(|s| s.id))
}
