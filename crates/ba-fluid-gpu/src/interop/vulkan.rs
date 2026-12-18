use super::GpuContext;
use ash::{khr, vk};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use wgpu::hal::api::Vulkan;

pub(crate) fn open(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Option<(wgpu::Device, wgpu::Queue)> {
    // SAFETY: negotiate both extensions on the same physical device. The
    // callback only adds the supported extension wgpu doesn't request itself.
    let opened = unsafe {
        let hal = adapter.as_hal::<Vulkan>()?;
        let caps = hal.physical_device_capabilities();
        if !caps.supports_extension(khr::external_memory_fd::NAME)
            || !caps.supports_extension(khr::external_semaphore_fd::NAME)
        {
            return None;
        }
        hal.open_with_callback(
            desc.required_features,
            &desc.required_limits,
            &desc.memory_hints,
            Some(Box::new(|args| {
                if !args.extensions.contains(&khr::external_semaphore_fd::NAME) {
                    args.extensions.push(khr::external_semaphore_fd::NAME);
                }
            })),
        )
        .ok()?
    };
    // SAFETY: opened on this adapter with exactly the requested feature set.
    unsafe { adapter.create_device_from_hal::<Vulkan>(opened, desc).ok() }
}

struct Allocation {
    #[cfg(feature = "test-hooks")]
    _lifetime: super::Lifetime,
    device: ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}
impl Drop for Allocation {
    fn drop(&mut self) {
        // SAFETY: either a partial allocation, or HAL's last-use drop callback.
        // Vulkan explicitly allows null handles for both destroy operations.
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

pub(super) struct Slab {
    memory: OwnedFd,
    device_id: [u8; 16],
    bytes: u64,
    buffer: vk::Buffer,
    semaphore: Option<OwnedFd>,
}

const MEMORY: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
const SEMAPHORE: vk::ExternalSemaphoreHandleTypeFlags =
    vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD;
impl Slab {
    pub fn allocate(
        ctx: &GpuContext,
        desc: &wgpu::BufferDescriptor<'_>,
    ) -> Option<(Self, wgpu::Buffer)> {
        // SAFETY: raw objects are built on the exact HAL device. The allocation
        // guard unwinds in dependency order on every error. No pool suballocation
        // or unrelated data is exported. The shared BAR is never read by the CPU.
        let (slab, allocation) = unsafe {
            let hal = ctx.device.as_hal::<Vulkan>()?;
            let extensions = hal.enabled_device_extensions();
            if !extensions.contains(&khr::external_memory_fd::NAME)
                || !extensions.contains(&khr::external_semaphore_fd::NAME)
            {
                return None;
            }
            let instance = hal.shared_instance().raw_instance();
            let device = hal.raw_device();
            let physical = hal.raw_physical_device();
            let mut id = vk::PhysicalDeviceIDProperties::default();
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
            instance.get_physical_device_properties2(physical, &mut properties);
            if properties.properties.api_version < vk::API_VERSION_1_2 {
                return None;
            }
            let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
            instance.get_physical_device_features2(
                physical,
                &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut timeline),
            );
            if timeline.timeline_semaphore != vk::TRUE {
                return None;
            }
            let mut kind =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let mut caps = vk::ExternalSemaphoreProperties::default();
            instance.get_physical_device_external_semaphore_properties(
                physical,
                &vk::PhysicalDeviceExternalSemaphoreInfo::default()
                    .handle_type(SEMAPHORE)
                    .push_next(&mut kind),
                &mut caps,
            );
            if !caps
                .external_semaphore_features
                .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
            {
                return None;
            }
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
            let mut props = vk::ExternalBufferProperties::default();
            instance.get_physical_device_external_buffer_properties(
                physical,
                &vk::PhysicalDeviceExternalBufferInfo::default()
                    .usage(usage)
                    .handle_type(MEMORY),
                &mut props,
            );
            let features = props.external_memory_properties.external_memory_features;
            if !features.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
                || features.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY)
            {
                return None;
            }
            let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(MEMORY);
            let buffer = device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(desc.size)
                        .usage(usage)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE)
                        .push_next(&mut external),
                    None,
                )
                .ok()?;
            let mut owner = Allocation {
                #[cfg(feature = "test-hooks")]
                _lifetime: super::Lifetime::begin(),
                device: device.clone(),
                buffer,
                memory: vk::DeviceMemory::null(),
            };
            let req = device.get_buffer_memory_requirements(buffer);
            let types = instance.get_physical_device_memory_properties(physical);
            let flags = vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT;
            let index = (0..types.memory_type_count).find(|&i| {
                req.memory_type_bits & (1 << i) != 0
                    && types.memory_types[i as usize]
                        .property_flags
                        .contains(flags)
            })?;
            let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(MEMORY);
            owner.memory = device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(index)
                        .push_next(&mut export),
                    None,
                )
                .ok()?;
            device.bind_buffer_memory(buffer, owner.memory, 0).ok()?;
            // create_buffer_from_hal requires initialized memory, including padding.
            let ptr = device
                .map_memory(owner.memory, 0, req.size, vk::MemoryMapFlags::empty())
                .ok()?;
            ptr.cast::<u8>().write_bytes(0, req.size as usize);
            device.unmap_memory(owner.memory);
            let fd = khr::external_memory_fd::Device::new(instance, device)
                .get_memory_fd(
                    &vk::MemoryGetFdInfoKHR::default()
                        .handle_type(MEMORY)
                        .memory(owner.memory),
                )
                .ok()?;
            (
                Self {
                    memory: OwnedFd::from_raw_fd(fd),
                    device_id: id.device_uuid,
                    bytes: req.size,
                    buffer,
                    semaphore: None,
                },
                owner,
            )
        };
        // SAFETY: all submitted work keeps the HAL resource alive. The callback
        // owns both handles and runs before the device is destroyed.
        let output = unsafe {
            let raw = wgpu::hal::vulkan::Buffer::from_raw_externally_owned(
                slab.buffer,
                Box::new(move || drop(allocation)),
            );
            ctx.device.create_buffer_from_hal::<Vulkan>(raw, desc)
        };
        Some((slab, output))
    }
    pub fn release(&mut self, ctx: &GpuContext, encoder: &mut wgpu::CommandEncoder) -> Option<()> {
        // SAFETY: final use on this queue. No later wgpu access is permitted,
        // including after ownership transfers to the external queue family.
        unsafe {
            let hal = ctx.device.as_hal::<Vulkan>()?;
            let barrier = vk::BufferMemoryBarrier::default()
                .buffer(self.buffer)
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                .src_queue_family_index(hal.queue_family_index())
                .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            encoder.as_hal_mut::<Vulkan, _, _>(|enc| {
                hal.raw_device().cmd_pipeline_barrier(
                    enc?.raw_handle(),
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[barrier],
                    &[],
                );
                Some(())
            })
        }
    }

    pub fn fence(&mut self, ctx: &GpuContext) -> Option<()> {
        // The preceding bounded poll joins compute + ownership release. Publish
        // value one from the host, without touching wgpu's shared signal list.
        // The timeline payload survives vkDestroySemaphore in its exported FD.
        // SAFETY: Vulkan 1.2 timeline support was checked before allocation.
        // No queue ever references this semaphore, even on failure/timeout.
        unsafe {
            let hal = ctx.device.as_hal::<Vulkan>()?;
            let device = hal.raw_device();
            let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(SEMAPHORE);
            let mut timeline =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let sem = device
                .create_semaphore(
                    &vk::SemaphoreCreateInfo::default()
                        .push_next(&mut export)
                        .push_next(&mut timeline),
                    None,
                )
                .ok()?;
            let result = device
                .signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(sem).value(1))
                .and_then(|()| {
                    khr::external_semaphore_fd::Device::new(
                        hal.shared_instance().raw_instance(),
                        device,
                    )
                    .get_semaphore_fd(
                        &vk::SemaphoreGetFdInfoKHR::default()
                            .semaphore(sem)
                            .handle_type(SEMAPHORE),
                    )
                });
            device.destroy_semaphore(sem, None);
            self.semaphore = Some(OwnedFd::from_raw_fd(result.ok()?));
        }
        Some(())
    }
    pub fn handle(&self) -> (u32, i64, u64) {
        (2, i64::from(self.memory.as_raw_fd()), self.bytes)
    }
    pub fn descriptors(&self) -> Vec<BorrowedFd<'_>> {
        std::iter::once(self.memory.as_fd())
            .chain(self.semaphore.as_ref().map(AsFd::as_fd))
            .collect()
    }
    pub fn device_id(&self) -> [u8; 16] {
        self.device_id
    }
    pub fn receive(bytes: u64, device_id: [u8; 16], fds: Vec<OwnedFd>) -> Option<Self> {
        let [memory, fence] = fds.try_into().ok()?;
        Some(Self {
            buffer: vk::Buffer::null(),
            device_id,
            bytes,
            memory,
            semaphore: Some(fence),
        })
    }
    pub fn fence_fd(&self) -> Option<i32> {
        self.semaphore.as_ref().map(AsRawFd::as_raw_fd)
    }
}
