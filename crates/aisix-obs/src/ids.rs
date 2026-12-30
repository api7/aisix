//! Random ids for the request path: request, usage event, trace and span
//! ids.
//!
//! `Uuid::new_v4` asks the kernel for the 16 bytes of each id, and a request
//! needs several. Here each thread asks for the bytes of many ids at once,
//! from the same source, and uses every byte once.
//!
//! For ids only. What authenticates somebody or keeps something secret (a
//! token, a key, a nonce) comes from `aws_lc_rs::rand`.

use std::cell::RefCell;

use uuid::Uuid;

/// Bytes of one id.
const ID: usize = 16;

/// Bytes of 64 ids, which last for about 13 requests. A larger block costs
/// as much for each byte.
const BLOCK: usize = 64 * ID;

thread_local! {
    /// Random bytes, and how many of them, from the start, are unused.
    static UNUSED: RefCell<([u8; BLOCK], usize)> = const { RefCell::new(([0; BLOCK], 0)) };
}

/// A UUIDv4 like that of `Uuid::new_v4`, for an id that is no secret.
pub fn random_uuid() -> Uuid {
    let bytes = UNUSED.with_borrow_mut(|(block, unused)| {
        if *unused == 0 {
            getrandom::fill(block).expect("the system's source of random bytes");
            *unused = BLOCK;
        }
        *unused -= ID;
        *block[*unused..].first_chunk::<ID>().expect("a whole id")
    });
    uuid::Builder::from_random_bytes(bytes).into_uuid()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn ids_are_version_4_and_no_byte_is_used_twice() {
        // Several blocks in each of several threads.
        let threads: Vec<_> = (0..8)
            .map(|_| std::thread::spawn(|| std::array::from_fn::<_, 1000, _>(|_| random_uuid())))
            .collect();
        // The halves, so that ids which overlap are found too.
        let mut halves = HashSet::new();
        for id in threads.into_iter().flat_map(|t| t.join().unwrap()) {
            assert_eq!(id.get_version(), Some(uuid::Version::Random));
            assert_eq!(id.get_variant(), uuid::Variant::RFC4122);
            let (high, low) = id.as_u64_pair();
            assert!(halves.insert(high) && halves.insert(low), "{id}");
        }
    }

    #[test]
    fn every_random_bit_of_an_id_varies() {
        let (mut ones, mut zeros) = (0, 0);
        for _ in 0..1000 {
            let id = random_uuid().as_u128();
            ones |= id;
            zeros |= !id;
        }
        let fixed = Uuid::from_u128(!(ones & zeros));
        assert_eq!(fixed.to_string(), "00000000-0000-f000-c000-000000000000");
    }
}
