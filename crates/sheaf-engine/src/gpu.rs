//! Headless GPU adapter discovery and device creation on `wgpu 30`.

use anyhow::{Context, Result, bail};
use serde::Serialize;

/// Graphics backend selection for headless adapter discovery.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub enum Backend {
    #[default]
    Vulkan,
    Gl,
    All,
}

impl Backend {
    pub fn flags(self) -> wgpu::Backends {
        match self {
            Self::Vulkan => wgpu::Backends::VULKAN,
            Self::Gl => wgpu::Backends::GL,
            Self::All => wgpu::Backends::all(),
        }
    }
}

/// Options controlling GPU adapter selection.
#[derive(Debug, Clone, Default)]
pub struct GpuOptions {
    /// Case-insensitive adapter-name substring. Explicit mismatches fail instead of falling back.
    pub adapter: Option<String>,
    pub backend: Backend,
    pub allow_software: bool,
}

/// Summary metadata for a discovered GPU adapter.
#[derive(Debug, Clone, Serialize)]
pub struct AdapterReport {
    pub index: usize,
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub driver_info: String,
    pub vendor: u32,
    pub device: u32,
    pub software: bool,
    pub max_texture_dimension_2d: u32,
}

/// Enumerates all available headless adapters for the requested backend filter.
pub async fn enumerate_adapters(options: &GpuOptions) -> Vec<AdapterReport> {
    let instance = headless_instance(options);
    instance
        .enumerate_adapters(options.backend.flags())
        .await
        .iter()
        .enumerate()
        .map(|(index, adapter)| adapter_report(index, adapter))
        .collect()
}

/// Selects a headless GPU adapter and creates a `(wgpu::Device, wgpu::Queue)` pair.
pub async fn create_headless(
    options: &GpuOptions,
) -> Result<(wgpu::Device, wgpu::Queue, AdapterReport)> {
    let instance = headless_instance(options);
    let adapters = instance.enumerate_adapters(options.backend.flags()).await;

    let mut candidates = Vec::new();
    for (index, adapter) in adapters.into_iter().enumerate() {
        let info = adapter.get_info();
        let software = info.device_type == wgpu::DeviceType::Cpu;
        if let Some(needle) = &options.adapter
            && !info.name.to_lowercase().contains(&needle.to_lowercase())
        {
            continue;
        }
        if software && !options.allow_software {
            continue;
        }
        let rank = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        };
        candidates.push((rank, index, adapter));
    }
    candidates.sort_by_key(|(rank, _, _)| *rank);

    let Some((_, index, adapter)) = candidates.into_iter().next() else {
        bail!(
            "no eligible {:?} adapter{}. Run `sheaf-cli adapters` to inspect devices; pass --allow-software for CPU/lavapipe",
            options.backend,
            options
                .adapter
                .as_ref()
                .map(|s| format!(" matching {s:?}"))
                .unwrap_or_default()
        );
    };

    let report = adapter_report(index, &adapter);
    let mut limits = wgpu::Limits::default();
    limits.max_texture_dimension_2d = adapter.limits().max_texture_dimension_2d.min(8192);

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("sheaf headless device"),
            required_limits: limits,
            ..Default::default()
        })
        .await
        .context("create headless wgpu device")?;

    Ok((device, queue, report))
}

fn headless_instance(options: &GpuOptions) -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = options.backend.flags();
    wgpu::Instance::new(desc)
}

fn adapter_report(index: usize, adapter: &wgpu::Adapter) -> AdapterReport {
    let info = adapter.get_info();
    let limits = adapter.limits();
    AdapterReport {
        index,
        name: info.name,
        backend: format!("{:?}", info.backend),
        device_type: format!("{:?}", info.device_type),
        driver: info.driver,
        driver_info: info.driver_info,
        vendor: info.vendor,
        device: info.device,
        software: matches!(info.device_type, wgpu::DeviceType::Cpu),
        max_texture_dimension_2d: limits.max_texture_dimension_2d,
    }
}
