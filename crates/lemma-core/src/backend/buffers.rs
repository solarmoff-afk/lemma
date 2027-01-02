use bytemuck::Pod;

/// GPU-буфер с автоматическим ростом (степенями двойки) для lights и instances.
pub(super) struct DynamicBuffer {
    buffer: wgpu::Buffer,
    capacity: usize,
    elem_size: usize,
    usage: wgpu::BufferUsages,
    label: &'static str,
}

impl DynamicBuffer {
    pub(super) fn new(
        device: &wgpu::Device,
        label: &'static str,
        initial_capacity: usize,
        elem_size: usize,
        usage: wgpu::BufferUsages,
    ) -> Self {
        let capacity = initial_capacity.max(1);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (capacity * elem_size) as wgpu::BufferAddress,
            usage,
            mapped_at_creation: false,
        });

        Self {
            buffer,
            capacity,
            elem_size,
            usage,
            label,
        }
    }

    /// Возвращает `true`, если буфер был пересоздан (требуется обновить bind group).
    pub(super) fn ensure_capacity(&mut self, device: &wgpu::Device, needed: usize) -> bool {
        if needed <= self.capacity {
            return false;
        }

        let new_capacity = needed.next_power_of_two();
        self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(self.label),
            size: (new_capacity * self.elem_size) as wgpu::BufferAddress,
            usage: self.usage,
            mapped_at_creation: false,
        });
        self.capacity = new_capacity;
        tracing::debug!(label = self.label, new_capacity, "resized dynamic GPU buffer");
        true
    }

    pub(super) fn write<T: Pod>(&self, queue: &wgpu::Queue, data: &[T]) {
        if !data.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(data));
        }
    }

    pub(super) fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    pub(super) fn slice(&self) -> wgpu::BufferSlice<'_> {
        self.buffer.slice(..)
    }
}
