# Security Policy

## Reporting a Vulnerability

Please report undisclosed security vulnerabilities in AISIX OSS (`api7/aisix`), AISIX Enterprise, or AISIX Cloud privately to **[security@api7.ai](mailto:security@api7.ai)** before disclosing them in any public forum, including GitHub issues, pull requests, or Discord.

Include the following details in your report:

- Affected AISIX version (`aisix --version` or container image tag and SHA-256 digest)
- Deployment configuration (`config.yaml` and `resources.yaml` shape with secrets redacted)
- Steps or a minimal request sequence to reproduce the issue
- Description of the security impact

The API7 security team will acknowledge receipt, assess the report, and coordinate remediation and disclosure with you.

## Supported Versions and Dependency Advisories

- **Supported Releases**: Security fixes for AISIX OSS are delivered in new `vX.Y.Z` releases cut from `main`. Pull an updated release tag (pinned by digest in production) rather than re-pulling an existing version tag.
- **Dependency Scanning**: Rust crate dependencies in `Cargo.lock` are continuously checked in CI against the RustSec Advisory Database via `cargo deny` (`deny.toml`).

## Verifying Official Release Images

Official `api7/aisix` release container images on Docker Hub are signed keyless in GitHub Actions using [Sigstore Cosign](https://www.sigstore.dev/) and GitHub's OIDC provider, with signatures published to `api7/notary`.

Verify a release image before deployment (replace `1.13.0` and the SHA-256 digest with the release you are deploying):

```bash
export COSIGN_REPOSITORY=api7/notary

cosign verify \
  'api7/aisix:1.13.0@sha256:64b902c85fed0d1e592f8f567ae4009ac68bfd646bc66399a4790a09f0b50465' \
  --certificate-oidc-issuer='https://token.actions.githubusercontent.com' \
  --certificate-identity-regexp='^https://github\.com/api7/aisix/\.github/workflows/docker-image\.yml@refs/tags/v'
```

Do not deploy images that fail signature verification.
