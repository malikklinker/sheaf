//! Lifetime-aliased transient `wgpu::Texture` pool for intermediate render passes.
//!
//! Because [`sheaf_graph::validate::compile`] computes `last_use_pass` for every
//! pass in the topological schedule, [`TexturePool`] can return an intermediate
//! `Rgba16Float` texture to the free list as soon as its last consumer finishes
//! recording, allowing subsequent passes to alias the exact same GPU allocation.

use serde::Serialize;
use std::collections::HashMap;

/// Key describing a pooled GPU render target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureSpec {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
}

/// Opaque handle to a currently checked-out slot in [`TexturePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PoolHandle(pub usize);

/// Allocation and reuse metrics recorded during a frame.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PoolStats {
    pub allocated: usize,
    pub peak_live: usize,
    pub reuses: usize,
}

/// Pure CPU slot-reuse planner (unit-testable without a GPU device).
#[derive(Debug)]
pub struct SlotAllocator<K: Eq + std::hash::Hash + Copy> {
    specs: Vec<K>,
    in_use: Vec<bool>,
    free_by_spec: HashMap<K, Vec<usize>>,
    live_count: usize,
    pub stats: PoolStats,
}

impl<K: Eq + std::hash::Hash + Copy> Default for SlotAllocator<K> {
    fn default() -> Self {
        Self {
            specs: Vec::new(),
            in_use: Vec::new(),
            free_by_spec: HashMap::new(),
            live_count: 0,
            stats: PoolStats::default(),
        }
    }
}

impl<K: Eq + std::hash::Hash + Copy> SlotAllocator<K> {
    /// Acquires a free slot matching `spec` or allocates a new slot index.
    /// Returns `(slot_index, is_newly_allocated)`.
    pub fn acquire(&mut self, spec: K) -> (usize, bool) {
        let (slot, is_new) = if let Some(slot) = self.free_by_spec.get_mut(&spec).and_then(Vec::pop)
        {
            self.stats.reuses += 1;
            (slot, false)
        } else {
            let slot = self.specs.len();
            self.specs.push(spec);
            self.in_use.push(false);
            self.stats.allocated += 1;
            (slot, true)
        };

        self.in_use[slot] = true;
        self.live_count += 1;
        self.stats.peak_live = self.stats.peak_live.max(self.live_count);
        (slot, is_new)
    }

    /// Returns `slot` to the free list for future passes with the same spec.
    pub fn release(&mut self, slot: usize) {
        if let Some(active) = self.in_use.get_mut(slot)
            && *active
        {
            *active = false;
            self.live_count = self.live_count.saturating_sub(1);
            let spec = self.specs[slot];
            self.free_by_spec.entry(spec).or_default().push(slot);
        }
    }

    /// Resets reuse/peak counters for the next frame while retaining allocated GPU textures.
    pub fn begin_frame(&mut self) {
        self.stats.reuses = 0;
        self.stats.peak_live = self.live_count;
    }
}

struct PooledTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// GPU texture pool backed by [`SlotAllocator`].
pub struct TexturePool {
    allocator: SlotAllocator<TextureSpec>,
    slots: Vec<PooledTexture>,
}

impl Default for TexturePool {
    fn default() -> Self {
        Self::new()
    }
}

impl TexturePool {
    pub fn new() -> Self {
        Self {
            allocator: SlotAllocator::default(),
            slots: Vec::new(),
        }
    }

    pub fn begin_frame(&mut self) {
        self.allocator.begin_frame();
    }

    pub fn stats(&self) -> PoolStats {
        self.allocator.stats
    }

    pub fn acquire(&mut self, device: &wgpu::Device, spec: TextureSpec, label: &str) -> PoolHandle {
        let (slot, is_new) = self.allocator.acquire(spec);
        if is_new {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: spec.width,
                    height: spec.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: spec.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.slots.push(PooledTexture { texture, view });
        }
        PoolHandle(slot)
    }

    pub fn release(&mut self, handle: PoolHandle) {
        self.allocator.release(handle.0);
    }

    pub fn view(&self, handle: PoolHandle) -> &wgpu::TextureView {
        &self.slots[handle.0].view
    }

    pub fn texture(&self, handle: PoolHandle) -> &wgpu::Texture {
        &self.slots[handle.0].texture
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequential_chain_aliases_two_slots_across_four_passes() {
        let mut alloc = SlotAllocator::default();
        let spec = (1280u32, 720u32);

        // Pass 0 produces t0
        let (t0, _) = alloc.acquire(spec);
        // Pass 1 reads t0, produces t1, then releases t0
        let (t1, _) = alloc.acquire(spec);
        alloc.release(t0);
        // Pass 2 reads t1, produces t2 (reuses t0!), then releases t1
        let (t2, _) = alloc.acquire(spec);
        assert_eq!(t2, t0);
        alloc.release(t1);
        // Pass 3 reads t2, produces t3 (reuses t1!), then releases t2 & t3
        let (t3, _) = alloc.acquire(spec);
        assert_eq!(t3, t1);
        alloc.release(t2);
        alloc.release(t3);

        assert_eq!(alloc.stats.allocated, 2);
        assert_eq!(alloc.stats.peak_live, 2);
        assert_eq!(alloc.stats.reuses, 2);
    }

    #[test]
    fn diamond_graph_keeps_shared_dependency_alive_until_last_consumer() {
        let mut alloc = SlotAllocator::default();
        let spec = (1280u32, 720u32);

        // Pass 0: `field` (last_use_pass = 2)
        let (field, _) = alloc.acquire(spec);
        // Pass 1: `glow` reads `field` (cannot release `field` yet!)
        let (glow, _) = alloc.acquire(spec);
        // Pass 2: `out` reads `field` and `glow` -> needs a 3rd slot while both inputs are live
        let (out, _) = alloc.acquire(spec);
        alloc.release(field);
        alloc.release(glow);
        alloc.release(out);

        assert_eq!(alloc.stats.allocated, 3);
        assert_eq!(alloc.stats.peak_live, 3);
        assert_eq!(alloc.stats.reuses, 0);

        // Next frame reuses all 3 slots without allocating any new ones.
        alloc.begin_frame();
        let (f2, _) = alloc.acquire(spec);
        let (g2, _) = alloc.acquire(spec);
        let (o2, _) = alloc.acquire(spec);
        alloc.release(f2);
        alloc.release(g2);
        alloc.release(o2);
        assert_eq!(alloc.stats.allocated, 3);
        assert_eq!(alloc.stats.reuses, 3);
    }
}
