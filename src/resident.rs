//! Session-fenced resident compute buffer store with strict per-session and global byte quotas.
//!
//! Every resident buffer is bound to the OMS [`SessionId`] that allocated it. Foreign sessions
//! cannot read, compute over, list, or free another session's buffers (`ForeignOwnerConflict` ->
//! `SdkError::CapabilityDenied`).

use std::{
    collections::{BTreeMap, HashMap},
    sync::Mutex,
};

use oms_contracts::SessionId;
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
}

#[derive(Debug, Default)]
struct SessionUsage {
    bytes: u64,
    count: usize,
}

#[derive(Debug, Default)]
struct StoreState {
    next_seq: u64,
    total_bytes: u64,
    entries: BTreeMap<String, ResidentEntry>,
    per_session: HashMap<SessionId, SessionUsage>,
}

/// Thread-safe, session-fenced in-memory store for resident `f32` compute buffers.
#[derive(Debug, Default)]
pub struct ResidentBufferStore {
    state: Mutex<StoreState>,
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

        let session_byte_cap = limits
            .max_resident_bytes_per_session
            .min(HARD_MAX_RESIDENT_BYTES_PER_SESSION);
        let global_byte_cap = limits
            .max_total_resident_bytes
            .min(HARD_MAX_TOTAL_RESIDENT_BYTES);

        let mut guard = self.lock_state();

        let current_usage = guard.per_session.get(&owner);
        let session_bytes = current_usage.map_or(0, |usage| usage.bytes);
        let session_count = current_usage.map_or(0, |usage| usage.count);

        let next_session_count = session_count.checked_add(1).ok_or_else(|| {
            GpuError::LimitExceeded("session resident buffer count overflows usize".to_owned())
        })?;
        if next_session_count > limits.max_resident_buffers_per_session {
            return Err(GpuError::LimitExceeded(format!(
                "session resident buffer count would exceed max_resident_buffers_per_session ({})",
                limits.max_resident_buffers_per_session
            )));
        }

        let next_session_bytes = session_bytes.checked_add(byte_size).ok_or_else(|| {
            GpuError::LimitExceeded("session resident bytes overflow u64".to_owned())
        })?;
        if next_session_bytes > session_byte_cap {
            return Err(GpuError::LimitExceeded(format!(
                "session resident allocation ({next_session_bytes} bytes) exceeds max_resident_bytes_per_session ({session_byte_cap} bytes)"
            )));
        }

        let next_total_bytes = guard.total_bytes.checked_add(byte_size).ok_or_else(|| {
            GpuError::LimitExceeded("global resident bytes overflow u64".to_owned())
        })?;
        if next_total_bytes > global_byte_cap {
            return Err(GpuError::LimitExceeded(format!(
                "global resident allocation ({next_total_bytes} bytes) exceeds max_total_resident_bytes ({global_byte_cap} bytes)"
            )));
        }

        let next_seq = guard.next_seq.checked_add(1).ok_or_else(|| {
            GpuError::LimitExceeded("resident buffer sequence counter overflowed u64".to_owned())
        })?;
        guard.next_seq = next_seq;
        guard.total_bytes = next_total_bytes;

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
        guard.per_session.insert(
            owner,
            SessionUsage {
                bytes: next_session_bytes,
                count: next_session_count,
            },
        );
        Ok(info)
    }

    /// Read back a copy of a resident buffer owned by `caller`.
    ///
    /// Fails closed with [`GpuError::ForeignOwnerConflict`] if `buffer_id` belongs to a different
    /// OMS session.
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

    /// Free a resident buffer owned by `caller`.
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

        let removed = guard
            .entries
            .remove(trimmed)
            .ok_or_else(|| GpuError::NotFound(format!("resident buffer `{trimmed}` not found")))?;
        guard.total_bytes = guard.total_bytes.saturating_sub(removed.byte_size);
        if let Some(usage) = guard.per_session.get_mut(&caller) {
            usage.bytes = usage.bytes.saturating_sub(removed.byte_size);
            usage.count = usage.count.saturating_sub(1);
            if usage.count == 0 {
                guard.per_session.remove(&caller);
            }
        }
        Ok(removed.info())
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

    /// Release all resident buffers owned by `owner`, returning the number of buffers freed.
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
            if let Some(entry) = guard.entries.remove(buf_id) {
                freed_bytes = freed_bytes.saturating_add(entry.byte_size);
            }
        }
        guard.total_bytes = guard.total_bytes.saturating_sub(freed_bytes);
        guard.per_session.remove(&owner);
        ids.len()
    }

    /// Return `(total_bytes_in_use, total_buffer_count)` across all sessions.
    pub fn global_stats(&self) -> (u64, usize) {
        let guard = self.lock_state();
        (guard.total_bytes, guard.entries.len())
    }
}
