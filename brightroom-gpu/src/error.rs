use thiserror::Error;

/// Errors originating in the `wgpu` GPU compute & rendering crate.
#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no suitable GPU adapter found")]
    NoAdapter,
    #[error("failed to request GPU device: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),
    #[error("GPU buffer map failed: {0}")]
    BufferMap(String),
    #[error("GPU device lost or out of memory: {0}")]
    DeviceError(String),
    #[error("invalid texture dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },
}
