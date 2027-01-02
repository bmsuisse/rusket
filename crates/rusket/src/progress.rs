pub trait ProgressObserver: Sync {
    fn on_step(&self, current: usize, total: usize, message: &str);
}

#[derive(Debug, Default, Clone, Copy)]
pub struct NoopProgress;

impl ProgressObserver for NoopProgress {
    #[inline]
    fn on_step(&self, _current: usize, _total: usize, _message: &str) {}
}
