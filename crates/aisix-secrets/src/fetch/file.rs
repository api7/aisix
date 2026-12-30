//! Files below the gateway's `secrets.file_dir`.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use aisix_core::models::SecretErrorClass;
use async_trait::async_trait;

use super::{SecretError, SecretFetcher, SecretValue, MAX_BYTES};

pub(crate) struct FileFetcher {
    dir: PathBuf,
}

impl FileFetcher {
    pub(crate) fn new(dir: &Path) -> Self {
        Self { dir: dir.into() }
    }
}

#[async_trait]
impl SecretFetcher for FileFetcher {
    async fn fetch(&self, name: &str) -> Result<SecretValue, SecretError> {
        let (dir, name) = (self.dir.clone(), name.to_owned());
        tokio::task::spawn_blocking(move || read(&dir, &name))
            .await
            .unwrap_or_else(|_| {
                Err(SecretError::new(
                    SecretErrorClass::Unreachable,
                    "reading the file did not finish",
                ))
            })
    }
}

fn read(dir: &Path, name: &str) -> Result<SecretValue, SecretError> {
    let dir = dir.canonicalize().map_err(|_| {
        SecretError::new(
            SecretErrorClass::NotConfigured,
            "the gateway's `secrets.file_dir` cannot be opened",
        )
    })?;
    // A mounted Kubernetes Secret is symlinks within the mount, so what has
    // to stay inside is where the path leads.
    let path = dir.join(name).canonicalize().map_err(io_error)?;
    if !path.starts_with(&dir) {
        return Err(SecretError::new(
            SecretErrorClass::PermissionDenied,
            "the file is outside the gateway's `secrets.file_dir`",
        ));
    }
    let metadata = path.metadata().map_err(io_error)?;
    if !metadata.is_file() {
        return Err(SecretError::new(
            SecretErrorClass::InvalidValue,
            "the path is not a file",
        ));
    }
    if metadata.len() > MAX_BYTES as u64 {
        return Err(SecretError::new(
            SecretErrorClass::InvalidValue,
            "the file is larger than 1 MiB",
        ));
    }
    let bytes = std::fs::read(&path).map_err(io_error)?;
    let text = String::from_utf8(bytes).map_err(|_| {
        SecretError::new(SecretErrorClass::InvalidValue, "the file is not UTF-8 text")
    })?;
    Ok(SecretValue::Text(text))
}

fn io_error(error: std::io::Error) -> SecretError {
    let (class, message) = match error.kind() {
        ErrorKind::NotFound | ErrorKind::NotADirectory => {
            (SecretErrorClass::NotFound, "the file does not exist")
        }
        ErrorKind::PermissionDenied => (
            SecretErrorClass::PermissionDenied,
            "the gateway may not read the file",
        ),
        _ => (SecretErrorClass::Unreachable, "the file could not be read"),
    };
    SecretError::new(class, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn text(dir: &Path, name: &str) -> String {
        read(dir, name).unwrap().select(None).unwrap()
    }

    fn class(dir: &Path, name: &str) -> &'static str {
        read(dir, name).unwrap_err().class.as_str()
    }

    /// How the kubelet updates a mounted Secret.
    #[test]
    fn a_mounted_kubernetes_secret_is_read_across_an_update() {
        let mount = tempfile::tempdir().unwrap();
        let dir = mount.path();
        for (version, value) in [("..v1", "one\n"), ("..v2", "two\n")] {
            std::fs::create_dir(dir.join(version)).unwrap();
            std::fs::write(dir.join(version).join("key"), value).unwrap();
        }
        symlink("..v1", dir.join("..data")).unwrap();
        symlink("..data/key", dir.join("key")).unwrap();
        assert_eq!(text(dir, "key"), "one");
        symlink("..v2", dir.join("..data_tmp")).unwrap();
        std::fs::rename(dir.join("..data_tmp"), dir.join("..data")).unwrap();
        assert_eq!(text(dir, "key"), "two");
    }

    #[test]
    fn nothing_outside_the_directory_is_read() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("secrets");
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(root.path().join("outside"), "canary").unwrap();
        std::fs::create_dir(root.path().join("secrets-too")).unwrap();
        std::fs::write(root.path().join("secrets-too/key"), "canary").unwrap();
        symlink(root.path().join("outside"), dir.join("link")).unwrap();
        symlink("../secrets-too", dir.join("sibling")).unwrap();
        assert_eq!(class(&dir, "link"), "permission_denied");
        assert_eq!(class(&dir, "sibling/key"), "permission_denied");
        assert_eq!(class(&dir, "../outside"), "permission_denied");
    }

    #[test]
    fn what_is_not_a_readable_text_file_is_classified() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        std::fs::create_dir(dir.join("directory")).unwrap();
        std::fs::write(dir.join("binary"), [0xff, 0xfe]).unwrap();
        std::fs::write(dir.join("large"), vec![b'a'; MAX_BYTES + 1]).unwrap();
        assert_eq!(class(dir, "absent"), "not_found");
        assert_eq!(class(dir, "binary/below"), "not_found");
        assert_eq!(class(dir, "directory"), "invalid_value");
        assert_eq!(class(dir, "binary"), "invalid_value");
        assert_eq!(class(dir, "large"), "invalid_value");
        assert_eq!(class(&dir.join("no-such-dir"), "a"), "not_configured");
    }
}
