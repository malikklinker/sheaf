//! Explicit GPU-to-CPU RGBA8 readback and sRGB PNG encoding.

use anyhow::{Context, Result, ensure};
use std::io::BufWriter;
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

/// Reusable padded staging buffer for multi-frame readback during MP4 export.
#[derive(Default)]
pub struct CaptureSlot {
    staging: Option<wgpu::Buffer>,
    capacity: u64,
}

impl CaptureSlot {
    /// Copies `texture` (`Rgba8UnormSrgb`) into the reusable staging buffer, waits for GPU
    /// completion, strips row padding, and returns tightly packed `width * height * 4` RGBA bytes.
    pub fn read_rgba8(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        size: [u32; 2],
    ) -> Result<Vec<u8>> {
        let [width, height] = size;
        ensure!(width > 0 && height > 0, "capture size must be positive");

        let row_bytes = width * 4;
        let padded_row = row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let total_bytes = u64::from(padded_row) * u64::from(height);

        if total_bytes > self.capacity {
            self.staging = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sheaf capture staging"),
                size: total_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            self.capacity = total_bytes;
        }
        let staging = self.staging.as_ref().expect("staging allocated above");

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sheaf texture readback"),
        });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            texture.size(),
        );

        let submission = queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::sync_channel(1);
        staging
            .slice(..total_bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });

        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(30)),
            })
            .context("wait for GPU readback")?;

        rx.recv_timeout(Duration::from_secs(2))
            .context("receive staging buffer mapping callback")?
            .context("map staging buffer for readback")?;

        let mapped = staging.slice(..total_bytes).get_mapped_range()?;
        let mut pixels = Vec::with_capacity(row_bytes as usize * height as usize);
        for row in mapped.chunks_exact(padded_row as usize) {
            pixels.extend_from_slice(&row[..row_bytes as usize]);
        }
        drop(mapped);
        staging.unmap();

        Ok(pixels)
    }
}

/// Copies `texture` (`Rgba8UnormSrgb`) into a staging buffer, waits for GPU completion,
/// strips row padding, and returns tightly packed `width * height * 4` RGBA bytes.
pub fn read_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    size: [u32; 2],
) -> Result<Vec<u8>> {
    CaptureSlot::default().read_rgba8(device, queue, texture, size)
}

/// Writes tightly packed RGBA8 pixels as an sRGB PNG, creating parent directories if needed.
pub fn write_png(path: &Path, size: [u32; 2], pixels: &[u8]) -> Result<()> {
    ensure!(
        pixels.len() as u64 == u64::from(size[0]) * u64::from(size[1]) * 4,
        "RGBA byte length does not match image dimensions"
    );
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create parent directory {}", parent.display()))?;
    }

    let file = BufWriter::new(
        std::fs::File::create(path).with_context(|| format!("create PNG {}", path.display()))?,
    );
    let mut encoder = png::Encoder::new(file, size[0], size[1]);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(pixels)?;
    writer.finish()?;
    Ok(())
}
