//! Credentials read from external secret stores.
//!
//! A credential field of a resource may hold a
//! [`SecretRef`](aisix_core::models::SecretRef) instead of the credential.
//! [`SecretResolver`] sits between the configuration source and everything
//! that reads the configuration: it takes the snapshot the source published,
//! puts the values it read from the stores in place of the references, and
//! publishes the result. A changed value is therefore a changed row to every
//! consumer, and no consumer knows about secret stores. The source's own
//! snapshot, which the on-disk cache and the resource reads use, keeps the
//! references.
//!
//! [`fetch`] is how one store is read; [`rows`] is what a row does while its
//! secrets are read, fail or change; [`resolver`] is when they are read.

mod fetch;
mod resolver;
mod rows;

pub use fetch::{SecretError, SecretFetcher, SecretValue};
pub use resolver::{
    FailingReference, SecretObserver, SecretResolver, SecretStatus, StoreError, StoreStatus,
};
