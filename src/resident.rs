//! Session-fenced resident compute buffer store with strict per-session and global byte quotas,
//! atomic staged reservations, zeroization on release, and authoritative session revocation and
//! fencing-epoch enforcement.
//!
//! Every resident buffer is bound to the OMS [`SessionId`] that allocated it. Foreign sessions
//! cannot read, compute over, list, or free another session's buffers (`ForeignOwnerConflict` ->
//! `SdkError::CapabilityDenied`). Disconnected or revoked sessions have all buffers zeroed and
//! released immediately via [`ResidentBufferStore::release_session`].

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::{Arc, Mutex},
};

use oms_contracts::{AuthorizationBinding, CapabilityEpoch, LeaseEpoch, PolicyEpoch, SessionId};
use oms_sdk::sanitize_terminal_text;

use crate::{
    error::GpuError,
    limits::{
        ComputeLimits, HARD_MAX_RESIDENT_BYTES_PER_SESSION, HARD_MAX_TOTAL_RESIDENT_BYTES,
        assert_all_finite,
    },
    types::ResidentBufferInfo,
};

/// Maximum UTF-8 character count preserved for an optional resident buffer label.
pub const MAX_BUFFER_LABEL_CHARS: usize = 128;

#[derive(Debug, Clone)]
struct ResidentEntry {
    buffer_id: String,
    owner: SessionId,
    label: Option<String>,
    data: Vec<f32>,
    byte_size: u64,
    created_seq: u64,
}

impl ResidentEntry {
    fn info(&self) -> ResidentBufferInfo {
        ResidentBufferInfo {
            buffer_id: self.buffer_id.clone(),
            label: self.label.clone(),
            elements: self.data.len(),
            byte_size: self.byte_size,
            created_seq: self.created_seq,
        }
    }

    fn zeroize(&mut self) {
        self.data.fill(0.0);
        self.data.clear();
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct SessionUsage {
    bytes: u64,
    count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SessionEpochs {
    lease: LeaseEpoch,
    policy: PolicyEpoch,
    capability: CapabilityEpoch,
}

#[derive(Debug, Default)]
struct StoreState {
    next_seq: u64,
    total_bytes: u64,
    reserved_bytes: u64,
    entries: BTreeMap<String, ResidentEntry>,
    per_session: HashMap<SessionId, SessionUsage>,
    reserved_per_session: HashMap<SessionId, SessionUsage>,
    revoked_sessions: HashSet<SessionId>,
    session_epochs: HashMap<SessionId, SessionEpochs>,
}

/// Thread-safe, session-fenced in-memory store for resident `f32` compute buffers.
#[derive(Debug, Default)]
pub struct ResidentBufferStore {
    state: Mutex<StoreState>,
}

/// Uncommitted resident buffer reservation that releases its reserved quota and zeroizes its
/// buffer automatically on [`Drop`] unless [`Self::commit`] succeeds.
///
/// Guarantees that `store_as` or overflow buffers are NEVER committed or visible if response
/// framing validation fails.
pub(crate) struct StagedResidentBuffer {
    store: Arc<ResidentBufferStore>,
    entry: Option<ResidentEntry>,
    committed: bool,
}

impl StagedResidentBuffer {
    pub(crate) fn info(&self) -> ResidentBufferInfo {
        match self.entry.as_ref() {
            Some(entry) => entry.info(),
            None => ResidentBufferInfo {
                buffer_id: String::new(),
                label: None,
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

fn release_reservation_locked(guard: &mut StoreState, owner: SessionId, byte_size: u64) {
    guard.reserved_bytes = guard.reserved_bytes.saturating_sub(byte_size);
    if let Some(usage) = guard.reserved_per_session.get_mut(&owner) {
        usage.bytes = usage.bytes.saturating_sub(byte_size);
        usage.count = usage.count.saturating_sub(1);
        if usage.count == 0 {
            guard.reserved_per_session.remove(&owner);
        }
    }
}

fn check_quota_locked(
    guard: &StoreState,
    owner: SessionId,
    byte_size: u64,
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
    let next_session_count = current_session_count.checked_add(1).ok_or_else(|| {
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
        .checked_add(byte_size)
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
        .checked_add(byte_size)
        .ok_or_else(|| GpuError::LimitExceeded("global resident bytes overflow u64".to_owned()))?;
    if next_total_bytes > global_byte_cap {
        return Err(GpuError::LimitExceeded(format!(
            "global resident allocation ({next_total_bytes} bytes) exceeds max_total_resident_bytes ({global_byte_cap} bytes)"
        )));
    }

    Ok((next_session_bytes, next_session_count, next_total_bytes))
}

fn sanitize_optional_label(raw: Option<&str>) -> Result<Option<String>, GpuError> {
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

impl ResidentBufferStore {
    /// Construct an empty resident buffer store.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, StoreState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Pre-flight check that `owner` can allocate `elements` under `limits` (including any
    /// currently staged reservations) without mutating store state.
    pub fn check_alloc_capacity(
        &self,
        owner: SessionId,
        elements: usize,
        label: Option<&str>,
        limits: &ComputeLimits,
    ) -> Result<u64, GpuError> {
        let byte_size = limits.checked_element_bytes(elements)?;
        let _sanitized_label = sanitize_optional_label(label)?;
        let guard = self.lock_state();
        let _checked = check_quota_locked(&guard, owner, byte_size, limits)?;
        Ok(byte_size)
    }

    /// Reserve quota and allocate an uncommitted [`StagedResidentBuffer`] that only becomes
    /// visible once [`StagedResidentBuffer::commit`] is called after response wire-framing
    /// validation succeeds.
    pub(crate) fn stage_alloc(
        self: &Arc<Self>,
        owner: SessionId,
        data: Vec<f32>,
        label: Option<&str>,
        limits: &ComputeLimits,
    ) -> Result<StagedResidentBuffer, GpuError> {
        let byte_size = limits.checked_element_bytes(data.len())?;
        assert_all_finite(&data, "resident_buffer")?;
        let sanitized_label = sanitize_optional_label(label)?;

        let mut guard = self.lock_state();
        let _checked = check_quota_locked(&guard, owner, byte_size, limits)?;
        let next_seq = guard.next_seq.checked_add(1).ok_or_else(|| {
            GpuError::LimitExceeded("resident buffer sequence counter overflowed u64".to_owned())
        })?;
        guard.next_seq = next_seq;
        guard.reserved_bytes = guard.reserved_bytes.saturating_add(byte_size);
        let reserved = guard.reserved_per_session.entry(owner).or_default();
        reserved.bytes = reserved.bytes.saturating_add(byte_size);
        reserved.count = reserved.count.saturating_add(1);

        let entry = ResidentEntry {
            buffer_id: format!("res_buf_{next_seq}"),
            owner,
            label: sanitized_label,
            data,
            byte_size,
            created_seq: next_seq,
        };
        Ok(StagedResidentBuffer {
            store: Arc::clone(self),
            entry: Some(entry),
            committed: false,
        })
    }

    /// Allocate a new resident buffer owned exclusively by `owner`, enforcing element limits,
    /// finiteness, per-session byte and buffer count caps, and the global total byte cap BEFORE
    /// storing the buffer.
    pub fn alloc(
        &self,
        owner: SessionId,
        data: Vec<f32>,
        label: Option<&str>,
        limits: &ComputeLimits,
    ) -> Result<ResidentBufferInfo, GpuError> {
        let byte_size = limits.checked_element_bytes(data.len())?;
        assert_all_finite(&data, "resident_buffer")?;
        let sanitized_label = sanitize_optional_label(label)?;

        let mut guard = self.lock_state();
        let _checked = check_quota_locked(&guard, owner, byte_size, limits)?;

        let next_seq = guard.next_seq.checked_add(1).ok_or_else(|| {
            GpuError::LimitExceeded("resident buffer sequence counter overflowed u64".to_owned())
        })?;
        guard.next_seq = next_seq;
        guard.total_bytes = guard.total_bytes.saturating_add(byte_size);

        let buffer_id = format!("res_buf_{next_seq}");
        let entry = ResidentEntry {
            buffer_id: buffer_id.clone(),
            owner,
            label: sanitized_label,
            data,
            byte_size,
            created_seq: next_seq,
        };
        let info = entry.info();
        guard.entries.insert(buffer_id, entry);
        let usage = guard.per_session.entry(owner).or_default();
        usage.bytes = usage.bytes.saturating_add(byte_size);
        usage.count = usage.count.saturating_add(1);
        Ok(info)
    }

    /// Read back a copy of a resident buffer owned by `caller`.
    ///
    /// Fails closed with [`GpuError::ForeignOwnerConflict`] if `buffer_id` belongs to a different
    /// OMS session, or [`GpuError::CapabilityDenied`] if `caller` has been revoked.
    pub fn read(
        &self,
        caller: SessionId,
        buffer_id: &str,
    ) -> Result<(ResidentBufferInfo, Vec<f32>), GpuError> {
        let trimmed = buffer_id.trim();
        if trimmed.is_empty() {
            return Err(GpuError::InvalidArgument(
                "buffer_id must not be empty".to_owned(),
            ));
        }
        let guard = self.lock_state();
        if guard.revoked_sessions.contains(&caller) {
            return Err(GpuError::CapabilityDenied(format!(
                "session {caller} has been revoked"
            )));
        }
        let entry = guard
            .entries
            .get(trimmed)
            .ok_or_else(|| GpuError::NotFound(format!("resident buffer `{trimmed}` not found")))?;
        if entry.owner != caller {
            return Err(GpuError::ForeignOwnerConflict {
                buffer_id: entry.buffer_id.clone(),
                owner: entry.owner,
                attempted: caller,
            });
        }
        Ok((entry.info(), entry.data.clone()))
    }

    /// Read a bounded slice (`offset..offset+max_elements`) of a resident buffer owned by `caller`
    /// without cloning the entire underlying buffer.
    pub fn read_slice(
        &self,
        caller: SessionId,
        buffer_id: &str,
        offset: usize,
        max_elements: usize,
    ) -> Result<(ResidentBufferInfo, Vec<f32>), GpuError> {
        let trimmed = buffer_id.trim();
        if trimmed.is_empty() {
            return Err(GpuError::InvalidArgument(
                "buffer_id must not be empty".to_owned(),
            ));
        }
        let guard = self.lock_state();
        if guard.revoked_sessions.contains(&caller) {
            return Err(GpuError::CapabilityDenied(format!(
                "session {caller} has been revoked"
            )));
        }
        let entry = guard
            .entries
            .get(trimmed)
            .ok_or_else(|| GpuError::NotFound(format!("resident buffer `{trimmed}` not found")))?;
        if entry.owner != caller {
            return Err(GpuError::ForeignOwnerConflict {
                buffer_id: entry.buffer_id.clone(),
                owner: entry.owner,
                attempted: caller,
            });
        }
        if offset > entry.data.len() {
            return Err(GpuError::InvalidArgument(format!(
                "resident_read offset ({offset}) exceeds buffer length ({})",
                entry.data.len()
            )));
        }
        let end = offset.saturating_add(max_elements).min(entry.data.len());
        let slice = entry.data.get(offset..end).unwrap_or(&[]).to_vec();
        Ok((entry.info(), slice))
    }

    /// Free and zeroize a resident buffer owned by `caller`.
    ///
    /// Fails closed with [`GpuError::ForeignOwnerConflict`] if `buffer_id` belongs to another
    /// session.
    pub fn free(&self, caller: SessionId, buffer_id: &str) -> Result<ResidentBufferInfo, GpuError> {
        let trimmed = buffer_id.trim();
        if trimmed.is_empty() {
            return Err(GpuError::InvalidArgument(
                "buffer_id must not be empty".to_owned(),
            ));
        }
        let mut guard = self.lock_state();
        if guard.revoked_sessions.contains(&caller) {
            return Err(GpuError::CapabilityDenied(format!(
                "session {caller} has been revoked"
            )));
        }
        {
            let existing = guard.entries.get(trimmed).ok_or_else(|| {
                GpuError::NotFound(format!("resident buffer `{trimmed}` not found"))
            })?;
            if existing.owner != caller {
                return Err(GpuError::ForeignOwnerConflict {
                    buffer_id: existing.buffer_id.clone(),
                    owner: existing.owner,
                    attempted: caller,
                });
            }
        }

        let mut removed = guard
            .entries
            .remove(trimmed)
            .ok_or_else(|| GpuError::NotFound(format!("resident buffer `{trimmed}` not found")))?;
        let info = removed.info();
        let byte_size = removed.byte_size;
        removed.zeroize();
        guard.total_bytes = guard.total_bytes.saturating_sub(byte_size);
        if let Some(usage) = guard.per_session.get_mut(&caller) {
            usage.bytes = usage.bytes.saturating_sub(byte_size);
            usage.count = usage.count.saturating_sub(1);
            if usage.count == 0 {
                guard.per_session.remove(&caller);
            }
        }
        Ok(info)
    }

    /// List ONLY the resident buffers owned by `caller`, ordered by creation sequence.
    pub fn list(&self, caller: SessionId) -> Vec<ResidentBufferInfo> {
        let guard = self.lock_state();
        let mut owned: Vec<ResidentBufferInfo> = guard
            .entries
            .values()
            .filter(|entry| entry.owner == caller)
            .map(ResidentEntry::info)
            .collect();
        owned.sort_by_key(|info| info.created_seq);
        owned
    }

    /// Release and zeroize all resident buffers owned by `owner`, returning the number of buffers
    /// freed.
    pub fn release_session(&self, owner: SessionId) -> usize {
        let mut guard = self.lock_state();
        let ids: Vec<String> = guard
            .entries
            .values()
            .filter(|entry| entry.owner == owner)
            .map(|entry| entry.buffer_id.clone())
            .collect();
        let mut freed_bytes: u64 = 0;
        for buf_id in &ids {
            if let Some(mut entry) = guard.entries.remove(buf_id) {
                freed_bytes = freed_bytes.saturating_add(entry.byte_size);
                entry.zeroize();
            }
        }
        guard.total_bytes = guard.total_bytes.saturating_sub(freed_bytes);
        guard.per_session.remove(&owner);
        ids.len()
    }

    /// Authoritatively revoke `owner`: reject all future tool invocations for `owner` fail-closed
    /// and immediately release and zeroize all resident buffers owned by `owner` via
    /// [`Self::release_session`].
    pub fn revoke_session(&self, owner: SessionId) -> usize {
        {
            let mut guard = self.lock_state();
            guard.revoked_sessions.insert(owner);
            guard.session_epochs.remove(&owner);
        }
        self.release_session(owner)
    }

    /// Returns `true` iff `owner` has been authoritatively revoked via [`Self::revoke_session`].
    pub fn is_session_revoked(&self, owner: SessionId) -> bool {
        let guard = self.lock_state();
        guard.revoked_sessions.contains(&owner)
    }

    /// Enforce that `caller` is active (not revoked) and validate any authoritative
    /// [`AuthorizationBinding`] fencing epochs.
    ///
    /// - Rejects revoked sessions, mismatched `binding.session_id`, and regressed
    ///   `lease_epoch` / `policy_epoch` / `capability_epoch` fail-closed.
    /// - When a session's authoritative fencing epoch advances (lease takeover or policy /
    ///   capability revocation & re-issuance), releases all buffers from the superseded epoch via
    ///   [`Self::release_session`] and returns the count released.
    pub fn enforce_session_active(
        &self,
        caller: SessionId,
        binding: Option<&AuthorizationBinding>,
    ) -> Result<usize, GpuError> {
        let superseded = {
            let mut guard = self.lock_state();
            if guard.revoked_sessions.contains(&caller) {
                return Err(GpuError::CapabilityDenied(format!(
                    "session {caller} has been revoked"
                )));
            }
            if let Some(auth) = binding {
                if auth.session_id != caller {
                    return Err(GpuError::CapabilityDenied(format!(
                        "authorization binding session ({}) does not match invocation session ({caller})",
                        auth.session_id
                    )));
                }
                let incoming = SessionEpochs {
                    lease: auth.lease_epoch,
                    policy: auth.policy_epoch,
                    capability: auth.capability_epoch,
                };
                if let Some(&prev) = guard.session_epochs.get(&caller) {
                    if incoming.lease < prev.lease
                        || incoming.policy < prev.policy
                        || incoming.capability < prev.capability
                    {
                        return Err(GpuError::CapabilityDenied(format!(
                            "stale authorization binding epoch for session {caller}"
                        )));
                    }
                    if incoming == prev {
                        false
                    } else {
                        guard.session_epochs.insert(caller, incoming);
                        true
                    }
                } else {
                    guard.session_epochs.insert(caller, incoming);
                    false
                }
            } else {
                false
            }
        };

        if superseded {
            Ok(self.release_session(caller))
        } else {
            Ok(0)
        }
    }

    /// Return `(total_bytes_in_use, total_buffer_count)` across all sessions.
    pub fn global_stats(&self) -> (u64, usize) {
        let guard = self.lock_state();
        (guard.total_bytes, guard.entries.len())
    }
}
