//! Sentinel Core — the kernel-independent half of the system.
//!
//! Everything in this crate is deterministic, allocation-bounded per event and
//! testable without a kernel: the taint vocabulary shared with the eBPF side,
//! the policy schema, the anytime-valid change detectors, the signed Golden
//! Pool and the fusion gate that turns observations into actions.

pub mod cred;
pub mod detector;
pub mod gate;
pub mod keys;
pub mod policy;
pub mod pool;
pub mod taint;
