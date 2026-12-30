//! Random ids for the request path: request, usage event, trace and span
//! ids.
//!
//! `Uuid::new_v4` asks the kernel for each id, and a request takes several.
//! Here each thread fetches a block of bytes from the same source and hands
//! out every byte once.
//!
//! For identifiers only. What authenticates somebody or keeps something
//! secret (a token, a key, a nonce) comes from `aws_lc_rs::rand`.

use std::cell::RefCell;

use uuid::Uuid;

const BLOCK_BYTES: usize = 1024;

thread_local! {
    /// The block, and how many bytes at its end are unused.
    static BLOCK: RefCell<([u8; BLOCK_BYTES], usize)> =
        const { RefCell::new(([0; BLOCK_BYTES], 0)) };
}

pub(crate) fn random_bytes<const N: usize>() -> [u8; N] {
    const { assert!(N <= BLOCK_BYTES) };
    BLOCK.with_borrow_mut(|(block, unused)| {
        if *unused < N {
            getrandom::fill(block).expect("the system's random source");
            *unused = BLOCK_BYTES;
        }
        let at = BLOCK_BYTES - *unused;
        *unused -= N;
        let mut bytes = [0; N];
        bytes.copy_from_slice(&block[at..at + N]);
        bytes
    })
}

/// A UUIDv4, as `Uuid::new_v4` makes it, for an id that is no secret.
pub fn random_uuid() -> Uuid {
    uuid::Builder::from_random_bytes(random_bytes()).into_uuid()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn ids_are_version_4_and_never_repeat_across_blocks_and_threads() {
        let threads: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| {
                    // The 8 bytes make blocks end in the middle of an id.
                    let first = random_bytes::<8>();
                    let ids: Vec<Uuid> = (0..1000).map(|_| random_uuid()).collect();
                    (first, ids)
                })
            })
            .collect();
        let mut halves = HashSet::new();
        for thread in threads {
            let (first, ids) = thread.join().unwrap();
            assert!(halves.insert(first));
            for id in ids {
                assert_eq!(id.get_version(), Some(uuid::Version::Random));
                assert_eq!(id.get_variant(), uuid::Variant::RFC4122);
                let bytes = id.as_bytes();
                assert!(halves.insert(bytes[..8].try_into().unwrap()));
                assert!(halves.insert(bytes[8..].try_into().unwrap()));
            }
        }
    }
}
