#![cfg(test)]

use std::cell::RefCell;

use super::DispatchOrigin;
use crate::streaming::{RequestId, ResourceKey};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Dispatch {
    pub(crate) request: RequestId,
    pub(crate) origin: DispatchOrigin,
}

struct Audit {
    key: ResourceKey,
    records: Vec<Dispatch>,
}

thread_local! {
    static AUDIT: RefCell<Option<Audit>> = const { RefCell::new(None) };
}

pub(crate) struct DispatchAudit;

impl DispatchAudit {
    pub(crate) fn new(key: ResourceKey) -> Self {
        AUDIT.with_borrow_mut(|audit| {
            assert!(audit.is_none(), "one dispatch audit per test thread");
            *audit = Some(Audit {
                key,
                records: Vec::new(),
            });
        });
        Self
    }

    pub(crate) fn records(&self) -> Vec<Dispatch> {
        AUDIT.with_borrow(|audit| audit.as_ref().unwrap().records.clone())
    }
}

impl Drop for DispatchAudit {
    fn drop(&mut self) {
        AUDIT.take();
    }
}

pub(crate) fn record_dispatch(key: ResourceKey, request: RequestId, origin: DispatchOrigin) {
    AUDIT.with_borrow_mut(|audit| {
        if let Some(audit) = audit
            && audit.key == key
        {
            audit.records.push(Dispatch { request, origin });
        }
    });
}
