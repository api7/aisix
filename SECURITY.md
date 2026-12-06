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

- **Supported Releases**: Security fixes for AISIX OSS are delivered in new `vX.Y.Z` releases (published as `:X.Y.Z` container image tags). Pull an updated release tag—pinned by SHA-256 digest in production—rather than re-pulling an existing version tag.
- **Dependency Scanning**: Root workspace Rust crate dependencies in `Cargo.lock` are checked on every pull request and `main` push in CI against the RustSec Advisory Database via `cargo deny` (`deny.toml`).

## Verifying Official Release Images

Official AISIX release container images are published to GitHub Container Registry (`ghcr.io/api7/aisix`) and mirrored on release tags to Docker Hub (`docker.io/api7/aisix`). Both registries' multi-arch manifest lists are signed keyless in GitHub Actions using [Sigstore Cosign](https://www.sigstore.dev/) and GitHub's OIDC provider, with signatures stored in the matching `<registry>/api7/notary` repository:

- **Docker Hub release mirror (`docker.io/api7/aisix`)**: Publicly verifiable without registry credentials using `COSIGN_REPOSITORY=docker.io/api7/notary`.
- **GitHub Container Registry (`ghcr.io/api7/aisix`)**: Signed into `ghcr.io/api7/notary` (requires GHCR credentials with read access to `ghcr.io/api7/notary`).

Resolve the manifest-list digest and verify a release image before deployment (replace `1.13.0` with the release you are deploying):

```bash
VERSION=1.13.0
IMAGE="docker.io/api7/aisix"
export COSIGN_REPOSITORY=docker.io/api7/notary

# For GHCR when authenticated with read access to ghcr.io/api7/notary:
# IMAGE="ghcr.io/api7/aisix"
# export COSIGN_REPOSITORY=ghcr.io/api7/notary

DIGEST="$(docker buildx imagetools inspect "${IMAGE}:${VERSION}" --format '{{.Manifest.Digest}}')"

cosign verify \
  "${IMAGE}@${DIGEST}" \
  --certificate-oidc-issuer='https://token.actions.githubusercontent.com' \
  --certificate-identity="https://github.com/api7/aisix/.github/workflows/docker-image.yml@refs/tags/v${VERSION}"
```

For cluster-wide Kubernetes admission policies (such as Kyverno or Sigstore Policy Controller) that match any stable release rather than a single version, use `--certificate-identity-regexp='^https://github\.com/api7/aisix/\.github/workflows/docker-image\.yml@refs/tags/v[0-9]+\.[0-9]+\.[0-9]+$'`.

Do not deploy images that fail signature verification.
