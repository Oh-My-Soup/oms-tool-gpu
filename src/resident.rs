//! Session-fenced resident compute buffer store with strict per-session and global byte quotas,
//! atomic staged reservations, zeroization on release, and authoritative session revocation and
//! fencing-epoch enforcement.
//!
//! Every resident buffer is bound to the OMS [`SessionId`] that allocated it. Foreign sessions
//! cannot read, compute over, list, or free another session's buffers (`ForeignOwnerConflict` ->
//! `SdkError::CapabilityDenied`). Disconnected or revoked sessions have all buffers zeroed and
//! released immediately via [`ResidentBufferStore::release_session`].

mod staging;

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::{Arc, Mutex},
};

use oms_contracts::{AuthorizationBinding, CapabilityEpoch, LeaseEpoch, PolicyEpoch, SessionId};

pub(crate) use self::staging::{
    ConnectionSessionScope, StagedResidentBuffer, commit_staged_pair, derive_complex_label,
};
use self::staging::{check_batch_quota_locked, check_quota_locked, sanitize_optional_label};
use crate::{
    error::GpuError,
    limits::{ComputeLimits, assert_all_complex_finite, assert_all_finite},
    types::{ComplexF32, ResidentBufferInfo, ResidentBufferKind},
};

/// Maximum UTF-8 character count preserved for an optional resident buffer label.
pub const MAX_BUFFER_LABEL_CHARS: usize = 128;

#[derive(Debug, Clone)]
pub(in crate::resident) enum ResidentData {
    F32(Vec<f32>),
    ComplexF32(Vec<ComplexF32>),
}

impl ResidentData {
    fn kind(&self) -> ResidentBufferKind {
        match self {
            Self::F32(_) => ResidentBufferKind::F32,
            Self::ComplexF32(_) => ResidentBufferKind::ComplexF32,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::ComplexF32(bins) => bins.len(),
        }
    }

    fn zeroize(&mut self) {
        match self {
            Self::F32(values) => {
                values.fill(0.0);
                values.clear();
            }
            Self::ComplexF32(bins) => {
                bins.fill(ComplexF32 { re: 0.0, im: 0.0 });
                bins.clear();
            }
        }
    }
}

/// Typed resident buffer contents returned by crate-internal typed reads.
pub(crate) enum ResidentTypedBuffer {
    F32(Vec<f32>),
    ComplexF32(Vec<ComplexF32>),
}

/// Typed resident slice returned by crate-internal paginated `resident_read`.
pub(crate) enum ResidentSliceData {
    F32(Vec<f32>),
    ComplexF32(Vec<ComplexF32>),
}

/// Wire-frame pagination limits checked inside [`ResidentBufferStore::read_typed_slice`] BEFORE
/// cloning any slice out of resident storage.
pub(crate) struct TypedSliceLimit {
    pub(crate) explicit_limit: Option<usize>,
    pub(crate) max_f32_elements: usize,
    pub(crate) max_complex_elements: usize,
    pub(crate) budget_bytes: usize,
}

#[derive(Debug, Clone)]
pub(in crate::resident) struct ResidentEntry {
    pub(in crate::resident) buffer_id: String,
    pub(in crate::resident) owner: SessionId,
    pub(in crate::resident) label: Option<String>,
    pub(in crate::resident) data: ResidentData,
    pub(in crate::resident) byte_size: u64,
    pub(in crate::resident) created_seq: u64,
}

impl ResidentEntry {
    pub(in crate::resident) fn info(&self) -> ResidentBufferInfo {
        ResidentBufferInfo {
            buffer_id: self.buffer_id.clone(),
            label: self.label.clone(),
            kind: self.data.kind(),
            elements: self.data.len(),
            byte_size: self.byte_size,
            created_seq: self.created_seq,
        }
    }

    pub(in crate::resident) fn zeroize(&mut self) {
        self.data.zeroize();
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub(in crate::resident) struct SessionUsage {
    pub(in crate::resident) bytes: u64,
    pub(in crate::resident) count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SessionEpochs {
    lease: LeaseEpoch,
    policy: PolicyEpoch,
    capability: CapabilityEpoch,
}

#[derive(Debug, Default)]
pub(in crate::resident) struct StoreState {
    pub(in crate::resident) next_seq: u64,
    pub(in crate::resident) total_bytes: u64,
    pub(in crate::resident) reserved_bytes: u64,
    pub(in crate::resident) entries: BTreeMap<String, ResidentEntry>,
    pub(in crate::resident) per_session: HashMap<SessionId, SessionUsage>,
    pub(in crate::resident) reserved_per_session: HashMap<SessionId, SessionUsage>,
    pub(in crate::resident) revoked_sessions: HashSet<SessionId>,
    session_epochs: HashMap<SessionId, SessionEpochs>,
}

/// Thread-safe, session-fenced in-memory store for typed resident `f32` and [`ComplexF32`]
/// compute buffers.
#[derive(Debug, Default)]
pub struct ResidentBufferStore {
    state: Mutex<StoreState>,
}

impl ResidentBufferStore {
    /// Construct an empty resident buffer store.
    pub fn new() -> Self {
        Self::default()
    }

    pub(in crate::resident) fn lock_state(&self) -> std::sync::MutexGuard<'_, StoreState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Pre-flight check that `owner` can allocate `elements` `f32` values under `limits`
    /// (including any currently staged reservations) without mutating store state.
    pub fn check_alloc_capacity(
        &self,
        owner: SessionId,
        elements: usize,
        label: Option<&str>,
        limits: &ComputeLimits,
    ) -> Result<u64, GpuError> {
        self.check_batch_alloc_capacity(
            owner,
            &[(ResidentBufferKind::F32, elements, label)],
            limits,
        )
    }

    /// Pre-flight check that `owner` can allocate `elements` [`ComplexF32`] bins under `limits`
    /// (including any currently staged reservations) without mutating store state.
    pub fn check_complex_alloc_capacity(
        &self,
        owner: SessionId,
        elements: usize,
        label: Option<&str>,
        limits: &ComputeLimits,
    ) -> Result<u64, GpuError> {
        self.check_batch_alloc_capacity(
            owner,
            &[(ResidentBufferKind::ComplexF32, elements, label)],
            limits,
        )
    }

    /// Pre-flight check that `owner` can allocate all `(kind, elements, label)` buffers in
    /// `specs` together under `limits` without mutating store state.
    pub(crate) fn check_batch_alloc_capacity(
        &self,
        owner: SessionId,
        specs: &[(ResidentBufferKind, usize, Option<&str>)],
        limits: &ComputeLimits,
    ) -> Result<u64, GpuError> {
        let mut total_bytes: u64 = 0;
        for &(kind, elements, label) in specs {
            let entry_bytes = limits.checked_buffer_bytes(kind, elements)?;
            let _sanitized_label = sanitize_optional_label(label)?;
            total_bytes = total_bytes.checked_add(entry_bytes).ok_or_else(|| {
                GpuError::LimitExceeded("batch resident allocation bytes overflow u64".to_owned())
            })?;
        }
        let guard = self.lock_state();
        let _checked = check_batch_quota_locked(&guard, owner, total_bytes, specs.len(), limits)?;
        Ok(total_bytes)
    }

    fn stage_alloc_data(
        self: &Arc<Self>,
        owner: SessionId,
        data: ResidentData,
        byte_size: u64,
        label: Option<&str>,
        limits: &ComputeLimits,
    ) -> Result<StagedResidentBuffer, GpuError> {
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

    /// Reserve quota and allocate an uncommitted `f32` [`StagedResidentBuffer`] that only becomes
    /// visible once [`StagedResidentBuffer::commit`] or [`commit_staged_pair`] succeeds.
    pub(crate) fn stage_alloc(
        self: &Arc<Self>,
        owner: SessionId,
        data: Vec<f32>,
        label: Option<&str>,
        limits: &ComputeLimits,
    ) -> Result<StagedResidentBuffer, GpuError> {
        let byte_size = limits.checked_element_bytes(data.len())?;
        assert_all_finite(&data, "resident_buffer")?;
        self.stage_alloc_data(owner, ResidentData::F32(data), byte_size, label, limits)
    }

    /// Reserve quota and allocate an uncommitted [`ComplexF32`] [`StagedResidentBuffer`] that only
    /// becomes visible once [`StagedResidentBuffer::commit`] or [`commit_staged_pair`] succeeds.
    pub(crate) fn stage_alloc_complex(
        self: &Arc<Self>,
        owner: SessionId,
        data: Vec<ComplexF32>,
        label: Option<&str>,
        limits: &ComputeLimits,
    ) -> Result<StagedResidentBuffer, GpuError> {
        let byte_size = limits.checked_complex_element_bytes(data.len())?;
        assert_all_complex_finite(&data, "resident_buffer")?;
        self.stage_alloc_data(
            owner,
            ResidentData::ComplexF32(data),
            byte_size,
            label,
            limits,
        )
    }

    fn alloc_data(
        &self,
        owner: SessionId,
        data: ResidentData,
        byte_size: u64,
        label: Option<&str>,
        limits: &ComputeLimits,
    ) -> Result<ResidentBufferInfo, GpuError> {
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

    /// Allocate a new `f32` resident buffer owned exclusively by `owner`, enforcing element
    /// limits, finiteness, per-session byte and buffer count caps, and the global total byte cap
    /// BEFORE storing the buffer.
    pub fn alloc(
        &self,
        owner: SessionId,
        data: Vec<f32>,
        label: Option<&str>,
        limits: &ComputeLimits,
    ) -> Result<ResidentBufferInfo, GpuError> {
        let byte_size = limits.checked_element_bytes(data.len())?;
        assert_all_finite(&data, "resident_buffer")?;
        self.alloc_data(owner, ResidentData::F32(data), byte_size, label, limits)
    }

    /// Allocate a new typed [`ComplexF32`] resident buffer owned exclusively by `owner`, enforcing
    /// element limits, finiteness, per-session byte (`elements * 8`) and buffer count caps, and
    /// the global total byte cap BEFORE storing the buffer.
    pub fn alloc_complex(
        &self,
        owner: SessionId,
        data: Vec<ComplexF32>,
        label: Option<&str>,
        limits: &ComputeLimits,
    ) -> Result<ResidentBufferInfo, GpuError> {
        let byte_size = limits.checked_complex_element_bytes(data.len())?;
        assert_all_complex_finite(&data, "resident_buffer")?;
        self.alloc_data(
            owner,
            ResidentData::ComplexF32(data),
            byte_size,
            label,
            limits,
        )
    }

    fn append_data_with_check<T, F>(
        &self,
        caller: SessionId,
        buffer_id: &str,
        chunk: ResidentData,
        limits: &ComputeLimits,
        validate_info: F,
    ) -> Result<(ResidentBufferInfo, T), GpuError>
    where
        F: FnOnce(&ResidentBufferInfo) -> Result<T, GpuError>,
    {
        let chunk_kind = chunk.kind();
        let chunk_len = chunk.len();
        let _chunk_bytes = limits.checked_buffer_bytes(chunk_kind, chunk_len)?;

        let mut guard = self.lock_state();
        let (target_id, new_byte_size, delta_bytes, projected_info) = {
            let entry = Self::lookup_owned_entry(&guard, caller, buffer_id)?;
            let entry_kind = entry.data.kind();
            if entry_kind != chunk_kind {
                let (expected_str, got_str) = match entry_kind {
                    ResidentBufferKind::F32 => ("f32", "complex_f32"),
                    ResidentBufferKind::ComplexF32 => ("complex_f32", "f32"),
                };
                return Err(GpuError::InvalidArgument(format!(
                    "cannot append `{got_str}` chunk to resident buffer `{}` of kind `{expected_str}`",
                    entry.buffer_id
                )));
            }
            let new_len = entry.data.len().checked_add(chunk_len).ok_or_else(|| {
                GpuError::LimitExceeded("resident buffer element count overflows usize".to_owned())
            })?;
            let new_byte_size = limits.checked_buffer_bytes(entry_kind, new_len)?;
            let delta_bytes = new_byte_size.checked_sub(entry.byte_size).ok_or_else(|| {
                GpuError::LimitExceeded("resident buffer byte delta underflow".to_owned())
            })?;
            let _checked = check_batch_quota_locked(&guard, caller, delta_bytes, 0, limits)?;
            let projected = ResidentBufferInfo {
                buffer_id: entry.buffer_id.clone(),
                label: entry.label.clone(),
                kind: entry_kind,
                elements: new_len,
                byte_size: new_byte_size,
                created_seq: entry.created_seq,
            };
            (
                entry.buffer_id.clone(),
                new_byte_size,
                delta_bytes,
                projected,
            )
        };

        // Run caller validation (e.g. wire-frame response budgeting) BEFORE mutating any state.
        let validated = validate_info(&projected_info)?;

        let entry = guard.entries.get_mut(&target_id).ok_or_else(|| {
            GpuError::NotFound(format!("resident buffer `{target_id}` not found"))
        })?;
        match (&mut entry.data, chunk) {
            (ResidentData::F32(existing), ResidentData::F32(extra)) => {
                existing.extend_from_slice(&extra);
            }
            (ResidentData::ComplexF32(existing), ResidentData::ComplexF32(extra)) => {
                existing.extend_from_slice(&extra);
            }
            _ => {
                return Err(GpuError::InvalidArgument(format!(
                    "resident buffer `{target_id}` kind mismatch during append"
                )));
            }
        }
        entry.byte_size = new_byte_size;
        guard.total_bytes = guard.total_bytes.saturating_add(delta_bytes);
        let usage = guard.per_session.entry(caller).or_default();
        usage.bytes = usage.bytes.saturating_add(delta_bytes);
        Ok((projected_info, validated))
    }

    /// Append a finite `f32` chunk onto an existing session-owned `f32` resident buffer,
    /// enforcing element limits, finiteness, ownership, kind matching, and byte quotas BEFORE
    /// mutating the buffer.
    pub fn append(
        &self,
        caller: SessionId,
        buffer_id: &str,
        chunk: Vec<f32>,
        limits: &ComputeLimits,
    ) -> Result<ResidentBufferInfo, GpuError> {
        let _chunk_bytes = limits.checked_element_bytes(chunk.len())?;
        assert_all_finite(&chunk, "resident_append")?;
        let (info, ()) = self.append_data_with_check(
            caller,
            buffer_id,
            ResidentData::F32(chunk),
            limits,
            |_| Ok(()),
        )?;
        Ok(info)
    }

    /// Append a finite [`ComplexF32`] chunk onto an existing session-owned `complex_f32` resident
    /// buffer, enforcing element limits, finiteness, ownership, kind matching, and byte quotas
    /// BEFORE mutating the buffer.
    pub fn append_complex(
        &self,
        caller: SessionId,
        buffer_id: &str,
        chunk: Vec<ComplexF32>,
        limits: &ComputeLimits,
    ) -> Result<ResidentBufferInfo, GpuError> {
        let _chunk_bytes = limits.checked_complex_element_bytes(chunk.len())?;
        assert_all_complex_finite(&chunk, "resident_append")?;
        let (info, ()) = self.append_data_with_check(
            caller,
            buffer_id,
            ResidentData::ComplexF32(chunk),
            limits,
            |_| Ok(()),
        )?;
        Ok(info)
    }

    /// Append a finite `f32` chunk only if `validate_info` succeeds on the projected buffer
    /// metadata (e.g. wire-frame response validation), leaving the buffer untouched on error.
    pub(crate) fn append_f32_checked<T, F>(
        &self,
        caller: SessionId,
        buffer_id: &str,
        chunk: Vec<f32>,
        limits: &ComputeLimits,
        validate_info: F,
    ) -> Result<(ResidentBufferInfo, T), GpuError>
    where
        F: FnOnce(&ResidentBufferInfo) -> Result<T, GpuError>,
    {
        let _chunk_bytes = limits.checked_element_bytes(chunk.len())?;
        assert_all_finite(&chunk, "resident_append")?;
        self.append_data_with_check(
            caller,
            buffer_id,
            ResidentData::F32(chunk),
            limits,
            validate_info,
        )
    }

    /// Append a finite [`ComplexF32`] chunk only if `validate_info` succeeds on the projected
    /// buffer metadata (e.g. wire-frame response validation), leaving the buffer untouched on error.
    pub(crate) fn append_complex_checked<T, F>(
        &self,
        caller: SessionId,
        buffer_id: &str,
        chunk: Vec<ComplexF32>,
        limits: &ComputeLimits,
        validate_info: F,
    ) -> Result<(ResidentBufferInfo, T), GpuError>
    where
        F: FnOnce(&ResidentBufferInfo) -> Result<T, GpuError>,
    {
        let _chunk_bytes = limits.checked_complex_element_bytes(chunk.len())?;
        assert_all_complex_finite(&chunk, "resident_append")?;
        self.append_data_with_check(
            caller,
            buffer_id,
            ResidentData::ComplexF32(chunk),
            limits,
            validate_info,
        )
    }

    fn lookup_owned_entry<'state>(
        guard: &'state StoreState,
        caller: SessionId,
        buffer_id: &str,
    ) -> Result<&'state ResidentEntry, GpuError> {
        let trimmed = buffer_id.trim();
        if trimmed.is_empty() {
            return Err(GpuError::InvalidArgument(
                "buffer_id must not be empty".to_owned(),
            ));
        }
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
        Ok(entry)
    }

    /// Read back a copy of an `f32` resident buffer owned by `caller`.
    ///
    /// Fails closed with [`GpuError::ForeignOwnerConflict`] if `buffer_id` belongs to a different
    /// OMS session, [`GpuError::CapabilityDenied`] if `caller` has been revoked, or
    /// [`GpuError::InvalidArgument`] if the buffer stores [`ComplexF32`] bins rather than `f32`.
    pub fn read(
        &self,
        caller: SessionId,
        buffer_id: &str,
    ) -> Result<(ResidentBufferInfo, Vec<f32>), GpuError> {
        let guard = self.lock_state();
        let entry = Self::lookup_owned_entry(&guard, caller, buffer_id)?;
        match &entry.data {
            ResidentData::F32(values) => Ok((entry.info(), values.clone())),
            ResidentData::ComplexF32(_) => Err(GpuError::InvalidArgument(format!(
                "resident buffer `{}` has kind `complex_f32`, expected `f32`",
                entry.buffer_id
            ))),
        }
    }

    /// Read back a copy of a typed [`ComplexF32`] resident buffer owned by `caller`.
    ///
    /// Fails closed with [`GpuError::ForeignOwnerConflict`] if `buffer_id` belongs to a different
    /// OMS session, [`GpuError::CapabilityDenied`] if `caller` has been revoked, or
    /// [`GpuError::InvalidArgument`] if the buffer stores `f32` scalars rather than `complex_f32`.
    pub fn read_complex(
        &self,
        caller: SessionId,
        buffer_id: &str,
    ) -> Result<(ResidentBufferInfo, Vec<ComplexF32>), GpuError> {
        let guard = self.lock_state();
        let entry = Self::lookup_owned_entry(&guard, caller, buffer_id)?;
        match &entry.data {
            ResidentData::ComplexF32(bins) => Ok((entry.info(), bins.clone())),
            ResidentData::F32(_) => Err(GpuError::InvalidArgument(format!(
                "resident buffer `{}` has kind `f32`, expected `complex_f32`",
                entry.buffer_id
            ))),
        }
    }

    /// Read a typed copy (`f32` or [`ComplexF32`]) of a resident buffer owned by `caller`.
    pub(crate) fn read_typed(
        &self,
        caller: SessionId,
        buffer_id: &str,
    ) -> Result<(ResidentBufferInfo, ResidentTypedBuffer), GpuError> {
        let guard = self.lock_state();
        let entry = Self::lookup_owned_entry(&guard, caller, buffer_id)?;
        let typed = match &entry.data {
            ResidentData::F32(values) => ResidentTypedBuffer::F32(values.clone()),
            ResidentData::ComplexF32(bins) => ResidentTypedBuffer::ComplexF32(bins.clone()),
        };
        Ok((entry.info(), typed))
    }

    /// Read a bounded slice (`offset..offset+max_elements`) of an `f32` resident buffer owned by
    /// `caller` without cloning the entire underlying buffer.
    pub fn read_slice(
        &self,
        caller: SessionId,
        buffer_id: &str,
        offset: usize,
        max_elements: usize,
    ) -> Result<(ResidentBufferInfo, Vec<f32>), GpuError> {
        let guard = self.lock_state();
        let entry = Self::lookup_owned_entry(&guard, caller, buffer_id)?;
        let ResidentData::F32(ref values) = entry.data else {
            return Err(GpuError::InvalidArgument(format!(
                "resident buffer `{}` has kind `complex_f32`, expected `f32`",
                entry.buffer_id
            )));
        };
        if offset > values.len() {
            return Err(GpuError::InvalidArgument(format!(
                "resident_read offset ({offset}) exceeds buffer length ({})",
                values.len()
            )));
        }
        let end = offset.saturating_add(max_elements).min(values.len());
        let slice = values.get(offset..end).unwrap_or(&[]).to_vec();
        Ok((entry.info(), slice))
    }

    /// Read a bounded slice (`offset..offset+max_elements`) of a typed [`ComplexF32`] resident
    /// buffer owned by `caller` without cloning the entire underlying buffer.
    pub fn read_complex_slice(
        &self,
        caller: SessionId,
        buffer_id: &str,
        offset: usize,
        max_elements: usize,
    ) -> Result<(ResidentBufferInfo, Vec<ComplexF32>), GpuError> {
        let guard = self.lock_state();
        let entry = Self::lookup_owned_entry(&guard, caller, buffer_id)?;
        let ResidentData::ComplexF32(ref bins) = entry.data else {
            return Err(GpuError::InvalidArgument(format!(
                "resident buffer `{}` has kind `f32`, expected `complex_f32`",
                entry.buffer_id
            )));
        };
        if offset > bins.len() {
            return Err(GpuError::InvalidArgument(format!(
                "resident_read offset ({offset}) exceeds buffer length ({})",
                bins.len()
            )));
        }
        let end = offset.saturating_add(max_elements).min(bins.len());
        let slice = bins.get(offset..end).unwrap_or(&[]).to_vec();
        Ok((entry.info(), slice))
    }

    /// Read a wire-budget-bounded typed slice (`f32` or [`ComplexF32`]) in one lock acquisition,
    /// enforcing kind-specific explicit-limit bounds BEFORE cloning any data.
    pub(crate) fn read_typed_slice(
        &self,
        caller: SessionId,
        buffer_id: &str,
        offset: usize,
        limit: &TypedSliceLimit,
    ) -> Result<(ResidentBufferInfo, ResidentSliceData), GpuError> {
        let guard = self.lock_state();
        let entry = Self::lookup_owned_entry(&guard, caller, buffer_id)?;
        let len = entry.data.len();
        if offset > len {
            return Err(GpuError::InvalidArgument(format!(
                "resident_read offset ({offset}) exceeds buffer length ({len})"
            )));
        }
        let usable_budget = limit.budget_bytes.saturating_sub(1_024);
        match &entry.data {
            ResidentData::F32(values) => {
                let take_max = match limit.explicit_limit {
                    Some(req_limit) => {
                        if req_limit > limit.max_f32_elements
                            || req_limit.saturating_mul(2) > usable_budget
                        {
                            return Err(GpuError::LimitExceeded(format!(
                                "`resident_read` `limit` ({req_limit}) exceeds single wire-frame response budget ({} bytes)",
                                limit.budget_bytes
                            )));
                        }
                        req_limit
                    }
                    None => limit.max_f32_elements,
                };
                let end = offset.saturating_add(take_max).min(values.len());
                let slice = values.get(offset..end).unwrap_or(&[]).to_vec();
                Ok((entry.info(), ResidentSliceData::F32(slice)))
            }
            ResidentData::ComplexF32(bins) => {
                let take_max = match limit.explicit_limit {
                    Some(req_limit) => {
                        if req_limit > limit.max_complex_elements
                            || req_limit.saturating_mul(16) > usable_budget
                        {
                            return Err(GpuError::LimitExceeded(format!(
                                "`resident_read` `limit` ({req_limit}) for `complex_f32` exceeds single wire-frame response budget ({} bytes)",
                                limit.budget_bytes
                            )));
                        }
                        req_limit
                    }
                    None => limit.max_complex_elements,
                };
                let end = offset.saturating_add(take_max).min(bins.len());
                let slice = bins.get(offset..end).unwrap_or(&[]).to_vec();
                Ok((entry.info(), ResidentSliceData::ComplexF32(slice)))
            }
        }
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
