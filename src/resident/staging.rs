//! Atomic staged reservations, connection session cleanup scopes, and quota checks for
//! [`super::ResidentBufferStore`].

use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
};

use oms_contracts::SessionId;
use oms_sdk::sanitize_terminal_text;

use super::{MAX_BUFFER_LABEL_CHARS, ResidentBufferStore, ResidentEntry, StoreState};
use crate::{
    error::GpuError,
    limits::{ComputeLimits, HARD_MAX_RESIDENT_BYTES_PER_SESSION, HARD_MAX_TOTAL_RESIDENT_BYTES},
    types::{ResidentBufferInfo, ResidentBufferKind},
};

/// Uncommitted resident buffer reservation that releases its reserved quota and zeroizes its
/// buffer automatically on [`Drop`] unless [`Self::commit`] or [`commit_staged_pair`] succeeds.
///
/// Guarantees that `store_as` or overflow buffers are NEVER committed or visible if response
/// framing validation fails.
pub(crate) struct StagedResidentBuffer {
    pub(super) store: Arc<ResidentBufferStore>,
    pub(super) entry: Option<ResidentEntry>,
    pub(super) committed: bool,
}

impl StagedResidentBuffer {
    pub(crate) fn info(&self) -> ResidentBufferInfo {
        match self.entry.as_ref() {
            Some(entry) => entry.info(),
            None => ResidentBufferInfo {
                buffer_id: String::new(),
                label: None,
                kind: ResidentBufferKind::F32,
                elements: 0,
                byte_size: 0,
                created_seq: 0,
            },
        }
    }

    pub(crate) fn commit(mut self) -> Result<ResidentBufferInfo, GpuError> {
        let Some(mut entry) = self.entry.take() else {
            return Err(GpuError::InvalidArgument(
                "staged resident buffer already consumed".to_owned(),
            ));
        };
        let owner = entry.owner;
        let byte_size = entry.byte_size;

        let mut guard = self.store.lock_state();
        release_reservation_locked(&mut guard, owner, byte_size);
        if guard.revoked_sessions.contains(&owner) {
            entry.zeroize();
            self.committed = true;
            return Err(GpuError::CapabilityDenied(format!(
                "session {owner} has been revoked"
            )));
        }

        let info = entry.info();
        guard.total_bytes = guard.total_bytes.saturating_add(byte_size);
        let usage = guard.per_session.entry(owner).or_default();
        usage.bytes = usage.bytes.saturating_add(byte_size);
        usage.count = usage.count.saturating_add(1);
        guard.entries.insert(entry.buffer_id.clone(), entry);
        self.committed = true;
        Ok(info)
    }
}

/// Atomically commit up to two [`StagedResidentBuffer`] reservations from the same store under a
/// single lock acquisition, zeroizing and rejecting all of them if the owning session was revoked.
pub(crate) fn commit_staged_pair(
    primary: Option<StagedResidentBuffer>,
    secondary: Option<StagedResidentBuffer>,
) -> Result<(), GpuError> {
    let mut staged_list: Vec<StagedResidentBuffer> = Vec::with_capacity(2);
    if let Some(first) = primary {
        staged_list.push(first);
    }
    if let Some(second) = secondary {
        staged_list.push(second);
    }
    let Some(store) = staged_list.first().map(|item| Arc::clone(&item.store)) else {
        return Ok(());
    };

    let mut entries: Vec<ResidentEntry> = Vec::with_capacity(staged_list.len());
    for staged in &mut staged_list {
        if !Arc::ptr_eq(&staged.store, &store) {
            return Err(GpuError::InvalidArgument(
                "staged resident buffers belong to different stores".to_owned(),
            ));
        }
        let Some(entry) = staged.entry.take() else {
            return Err(GpuError::InvalidArgument(
                "staged resident buffer already consumed".to_owned(),
            ));
        };
        staged.committed = true;
        entries.push(entry);
    }

    let mut guard = store.lock_state();
    for entry in &entries {
        release_reservation_locked(&mut guard, entry.owner, entry.byte_size);
    }
    if let Some(revoked_owner) = entries
        .iter()
        .find(|entry| guard.revoked_sessions.contains(&entry.owner))
        .map(|entry| entry.owner)
    {
        for entry in &mut entries {
            entry.zeroize();
        }
        return Err(GpuError::CapabilityDenied(format!(
            "session {revoked_owner} has been revoked"
        )));
    }

    for entry in entries {
        let owner = entry.owner;
        let byte_size = entry.byte_size;
        guard.total_bytes = guard.total_bytes.saturating_add(byte_size);
        let usage = guard.per_session.entry(owner).or_default();
        usage.bytes = usage.bytes.saturating_add(byte_size);
        usage.count = usage.count.saturating_add(1);
        guard.entries.insert(entry.buffer_id.clone(), entry);
    }
    Ok(())
}

impl Drop for StagedResidentBuffer {
    fn drop(&mut self) {
        if !self.committed {
            if let Some(mut entry) = self.entry.take() {
                let owner = entry.owner;
                let byte_size = entry.byte_size;
                entry.zeroize();
                let mut guard = self.store.lock_state();
                release_reservation_locked(&mut guard, owner, byte_size);
            }
        }
    }
}

/// Per-connection lifecycle scope tracking every [`SessionId`] served on one RPC connection and
/// releasing all of their resident buffers via [`ResidentBufferStore::release_session`] when the
/// connection disconnects or is dropped.
pub(crate) struct ConnectionSessionScope {
    store: Arc<ResidentBufferStore>,
    sessions: Mutex<HashSet<SessionId>>,
}

impl ConnectionSessionScope {
    pub(crate) fn new(store: Arc<ResidentBufferStore>) -> Self {
        Self {
            store,
            sessions: Mutex::new(HashSet::new()),
        }
    }

    pub(crate) fn track(&self, session_id: SessionId) {
        let mut guard = self
            .sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(session_id);
    }

    pub(crate) fn release_all(&self) -> usize {
        let tracked: Vec<SessionId> = {
            let mut guard = self
                .sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.drain().collect()
        };
        let mut released_total: usize = 0;
        for session_id in tracked {
            released_total = released_total.saturating_add(self.store.release_session(session_id));
        }
        released_total
    }
}

impl Drop for ConnectionSessionScope {
    fn drop(&mut self) {
        let _released = self.release_all();
    }
}

pub(super) fn release_reservation_locked(guard: &mut StoreState, owner: SessionId, byte_size: u64) {
    guard.reserved_bytes = guard.reserved_bytes.saturating_sub(byte_size);
    if let Some(usage) = guard.reserved_per_session.get_mut(&owner) {
        usage.bytes = usage.bytes.saturating_sub(byte_size);
        usage.count = usage.count.saturating_sub(1);
        if usage.count == 0 {
            guard.reserved_per_session.remove(&owner);
        }
    }
}

pub(super) fn check_batch_quota_locked(
    guard: &StoreState,
    owner: SessionId,
    add_bytes: u64,
    add_count: usize,
    limits: &ComputeLimits,
) -> Result<(u64, usize, u64), GpuError> {
    if guard.revoked_sessions.contains(&owner) {
        return Err(GpuError::CapabilityDenied(format!(
            "session {owner} has been revoked"
        )));
    }

    let session_byte_cap = limits
        .max_resident_bytes_per_session
        .min(HARD_MAX_RESIDENT_BYTES_PER_SESSION);
    let global_byte_cap = limits
        .max_total_resident_bytes
        .min(HARD_MAX_TOTAL_RESIDENT_BYTES);

    let committed = guard.per_session.get(&owner).copied().unwrap_or_default();
    let reserved = guard
        .reserved_per_session
        .get(&owner)
        .copied()
        .unwrap_or_default();

    let current_session_count = committed.count.checked_add(reserved.count).ok_or_else(|| {
        GpuError::LimitExceeded("session resident buffer count overflows usize".to_owned())
    })?;
    let next_session_count = current_session_count
        .checked_add(add_count)
        .ok_or_else(|| {
            GpuError::LimitExceeded("session resident buffer count overflows usize".to_owned())
        })?;
    if next_session_count > limits.max_resident_buffers_per_session {
        return Err(GpuError::LimitExceeded(format!(
            "session resident buffer count would exceed max_resident_buffers_per_session ({})",
            limits.max_resident_buffers_per_session
        )));
    }

    let current_session_bytes = committed
        .bytes
        .checked_add(reserved.bytes)
        .ok_or_else(|| GpuError::LimitExceeded("session resident bytes overflow u64".to_owned()))?;
    let next_session_bytes = current_session_bytes
        .checked_add(add_bytes)
        .ok_or_else(|| GpuError::LimitExceeded("session resident bytes overflow u64".to_owned()))?;
    if next_session_bytes > session_byte_cap {
        return Err(GpuError::LimitExceeded(format!(
            "session resident allocation ({next_session_bytes} bytes) exceeds max_resident_bytes_per_session ({session_byte_cap} bytes)"
        )));
    }

    let current_total_bytes = guard
        .total_bytes
        .checked_add(guard.reserved_bytes)
        .ok_or_else(|| GpuError::LimitExceeded("global resident bytes overflow u64".to_owned()))?;
    let next_total_bytes = current_total_bytes
        .checked_add(add_bytes)
        .ok_or_else(|| GpuError::LimitExceeded("global resident bytes overflow u64".to_owned()))?;
    if next_total_bytes > global_byte_cap {
        return Err(GpuError::LimitExceeded(format!(
            "global resident allocation ({next_total_bytes} bytes) exceeds max_total_resident_bytes ({global_byte_cap} bytes)"
        )));
    }

    Ok((next_session_bytes, next_session_count, next_total_bytes))
}

pub(super) fn check_quota_locked(
    guard: &StoreState,
    owner: SessionId,
    byte_size: u64,
    limits: &ComputeLimits,
) -> Result<(u64, usize, u64), GpuError> {
    check_batch_quota_locked(guard, owner, byte_size, 1, limits)
}

/// Derive a bounded complex-spectrum resident buffer label from an optional base label without
/// exceeding [`MAX_BUFFER_LABEL_CHARS`].
pub(crate) fn derive_complex_label(base_label: Option<&str>, op_name: &str) -> String {
    const SUFFIX: &str = ":complex";
    let fallback = format!("overflow:{op_name}");
    let raw = base_label
        .map(sanitize_terminal_text)
        .and_then(|cleaned| {
            let trimmed = cleaned.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        })
        .unwrap_or(fallback);
    let max_prefix = MAX_BUFFER_LABEL_CHARS.saturating_sub(SUFFIX.len());
    let prefix: String = raw.chars().take(max_prefix).collect();
    format!("{prefix}{SUFFIX}")
}

pub(super) fn sanitize_optional_label(raw: Option<&str>) -> Result<Option<String>, GpuError> {
    let Some(text) = raw else {
        return Ok(None);
    };
    let cleaned = sanitize_terminal_text(text);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let char_count = trimmed.chars().count();
    if char_count > MAX_BUFFER_LABEL_CHARS {
        return Err(GpuError::LimitExceeded(format!(
            "buffer label length ({char_count} chars) exceeds limit ({MAX_BUFFER_LABEL_CHARS})"
        )));
    }
    Ok(Some(trimmed.to_owned()))
}
