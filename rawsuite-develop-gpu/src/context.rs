use crate::error::GpuError;

/// Manages the `wgpu` device, queue, and adapter metadata.
///
/// Can be constructed headlessly (`GpuContext::new()`) for CLI/tests or shared directly
/// with `eframe`'s `egui_wgpu::RenderState` via `GpuContext::from_parts(...)`.
#[derive(Clone)]
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
}

impl GpuContext {
    /// Initializes a headless `wgpu` device/queue, prioritizing high-performance hardware
    /// and falling back to software/fallback adapters (useful in CI).
    pub async fn new() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = match instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                ..Default::default()
            })
            .await
        {
            Ok(a) => a,
            Err(_) => instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    force_fallback_adapter: true,
                    compatible_surface: None,
                    ..Default::default()
                })
                .await
                .map_err(|_| GpuError::NoAdapter)?,
        };

        let adapter_info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("RawSuite: Develop GPU"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await?;

        Ok(Self {
            device,
            queue,
            adapter_info,
        })
    }

    /// Blocking wrapper around `GpuContext::new()`.
    pub fn new_blocking() -> Result<Self, GpuError> {
        pollster::block_on(Self::new())
    }

    /// Wraps an existing `wgpu::Device` and `wgpu::Queue` (e.g. from `egui_wgpu::RenderState`).
    pub fn from_parts(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_info: wgpu::AdapterInfo,
    ) -> Self {
        Self {
            device,
            queue,
            adapter_info,
        }
    }

    /// Blocks until all previously submitted GPU work finishes.
    pub fn wait_idle(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Returns `true` when the adapter is a discrete or integrated hardware GPU
    /// (rather than a CPU/software fallback such as Microsoft Basic Render Driver).
    pub fn has_hardware_gpu(&self) -> bool {
        matches!(
            self.adapter_info.device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
        )
    }

    /// Human-readable adapter summary.
    pub fn summary(&self) -> String {
        format!(
            "{} ({:?}, max texture {} px)",
            self.adapter_info.name,
            self.adapter_info.backend,
            self.device.limits().max_texture_dimension_2d
        )
    }
}
