//! Progress reporting abstraction without stdout/stderr side effects.

/// Observer interface for long-running training or mining loops.
///
/// Core `rusket` algorithms never print directly to stdout or stderr; callers
/// who want progress bars or logging can pass an implementation of this trait.
pub trait ProgressObserver: Sync {
    /// Called once when an operation finishes a step (e.g., an epoch or config).
    fn on_step(&self, current: usize, total: usize, message: &str);
}

/// No-op progress observer.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopProgress;

impl ProgressObserver for NoopProgress {
    #[inline]
    fn on_step(&self, _current: usize, _total: usize, _message: &str) {}
}
