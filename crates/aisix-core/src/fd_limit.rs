//! The limit on open file descriptors (`RLIMIT_NOFILE`).
//!
//! Every connection takes one, and a process usually starts with a soft
//! limit far below the hard one it may raise itself to: Docker gives a
//! container 1024 of 524288.

use std::io;
use std::sync::OnceLock;

use rustix::process::{getrlimit, setrlimit, Resource, Rlimit};

/// The limits [`raise`] replaced.
static INHERITED: OnceLock<Rlimit> = OnceLock::new();

/// The soft limit; `None` when there is none.
pub fn soft() -> Option<u64> {
    getrlimit(Resource::Nofile).current
}

/// Raise the soft limit to the hard limit for this process.
pub fn raise() -> io::Result<()> {
    let inherited = getrlimit(Resource::Nofile);
    if inherited.current == inherited.maximum {
        return Ok(());
    }
    setrlimit(
        Resource::Nofile,
        Rlimit {
            current: inherited.maximum,
            maximum: inherited.maximum,
        },
    )?;
    let _ = INHERITED.set(inherited);
    Ok(())
}

/// Put the limits [`raise`] replaced back. For a child process between
/// `fork` and `exec`: a program that uses `select()` or walks every possible
/// descriptor misbehaves under a high limit it did not ask for. Makes one
/// system call and neither allocates nor locks.
pub fn restore_inherited() -> io::Result<()> {
    match INHERITED.get() {
        Some(inherited) => Ok(setrlimit(Resource::Nofile, *inherited)?),
        None => Ok(()),
    }
}
