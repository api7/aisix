//! Files below the gateway's `secrets.file_dir`.

use std::collections::HashSet;
use std::io::{ErrorKind, Read as _};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use aisix_core::models::SecretErrorClass;
use async_trait::async_trait;

use super::{SecretError, SecretFetcher, SecretValue, MAX_BYTES};

pub(crate) struct FileFetcher {
    dir: PathBuf,
    /// The files being read. A read of a mount that hangs cannot be given up:
    /// it keeps its thread, so there is never a second one of the same file.
    reading: Arc<Mutex<HashSet<String>>>,
}

/// Takes a file out of [`FileFetcher::reading`] when its read returns.
struct Reading(Arc<Mutex<HashSet<String>>>, String);

impl Reading {
    /// `None` while another read of the file has not returned.
    fn start(files: &Arc<Mutex<HashSet<String>>>, name: &str) -> Option<Self> {
        let started = files
            .lock()
            .expect("files being read")
            .insert(name.to_owned());
        started.then(|| Self(Arc::clone(files), name.to_owned()))
    }
}

impl Drop for Reading {
    fn drop(&mut self) {
        self.0.lock().expect("files being read").remove(&self.1);
    }
}

impl FileFetcher {
    pub(crate) fn new(dir: &Path) -> Self {
        Self {
            dir: dir.into(),
            reading: Arc::default(),
        }
    }

    async fn fetch_with(
        &self,
        name: &str,
        read: impl FnOnce(&str) -> Result<SecretValue, SecretError> + Send + 'static,
    ) -> Result<SecretValue, SecretError> {
        let reading = Reading::start(&self.reading, name).ok_or_else(|| {
            SecretError::new(
                SecretErrorClass::Timeout,
                "an earlier read of the file has not returned",
            )
        })?;
        tokio::task::spawn_blocking(move || read(&reading.1))
            .await
            .unwrap_or_else(|_| {
                Err(SecretError::new(
                    SecretErrorClass::Unreachable,
                    "reading the file did not finish",
                ))
            })
    }
}

#[async_trait]
impl SecretFetcher for FileFetcher {
    async fn fetch(&self, name: &str) -> Result<SecretValue, SecretError> {
        let dir = self.dir.clone();
        self.fetch_with(name, move |name| read(&dir, name)).await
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
    if !path.metadata().map_err(io_error)?.is_file() {
        return Err(SecretError::new(
            SecretErrorClass::InvalidValue,
            "the path is not a file",
        ));
    }
    let mut bytes = Vec::new();
    std::fs::File::open(&path)
        .and_then(|file| file.take(MAX_BYTES as u64 + 1).read_to_end(&mut bytes))
        .map_err(io_error)?;
    if bytes.len() > MAX_BYTES {
        return Err(SecretError::new(
            SecretErrorClass::InvalidValue,
            "the file is larger than 1 MiB",
        ));
    }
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

    #[tokio::test]
    async fn a_read_that_hangs_is_not_joined_by_another_of_the_same_file() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("a"), "one").unwrap();
        std::fs::write(root.path().join("b"), "two").unwrap();
        let files = FileFetcher::new(root.path());
        let (answer, mount) = std::sync::mpsc::channel::<()>();
        let hung = files.fetch_with("a", move |_| {
            let _ = mount.recv();
            Ok(SecretValue::Text("late".into()))
        });
        let limit = std::time::Duration::from_millis(50);
        assert!(tokio::time::timeout(limit, hung).await.is_err());
        for _ in 0..3 {
            let error = files.fetch("a").await.unwrap_err();
            assert_eq!(error.class.as_str(), "timeout", "{error:?}");
        }
        assert_eq!(files.fetch("b").await.unwrap().select(None).unwrap(), "two");
        // The mount is back.
        drop(answer);
        let value = loop {
            match files.fetch("a").await {
                Ok(value) => break value,
                Err(_) => tokio::time::sleep(std::time::Duration::from_millis(5)).await,
            }
        };
        assert_eq!(value.select(None).unwrap(), "one");
        // One that breaks off is over, too.
        let broken = files.fetch_with("a", |_| panic!("a read that panics, on purpose"));
        assert_eq!(broken.await.unwrap_err().class.as_str(), "unreachable");
        assert!(files.fetch("a").await.is_ok());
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

    /// The size a file states is not where a read of it has to end.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_file_larger_than_it_says_is_refused() {
        let (proc, name) = (Path::new("/proc"), "kallsyms");
        assert_eq!(proc.join(name).metadata().unwrap().len(), 0);
        assert_eq!(class(proc, name), "invalid_value");
    }
}
