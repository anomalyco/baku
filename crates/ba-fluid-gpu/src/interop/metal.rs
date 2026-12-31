use super::GpuContext;
use block2::RcBlock;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue, MTLDevice, MTLResource,
    MTLResourceOptions, MTLSharedEvent,
};
use std::{
    ffi::CString,
    os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd},
    ptr::NonNull,
};
use wgpu::hal::api::Metal;

pub(super) struct Slab {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    length: usize,
    file: OwnedFd,
}
impl Slab {
    pub fn allocate(
        ctx: &GpuContext,
        desc: &wgpu::BufferDescriptor<'_>,
    ) -> Option<(Self, wgpu::Buffer)> {
        objc2::rc::autoreleasepool(|_| Self::allocate_in_pool(ctx, desc))
    }
    fn allocate_in_pool(
        ctx: &GpuContext,
        desc: &wgpu::BufferDescriptor<'_>,
    ) -> Option<(Self, wgpu::Buffer)> {
        let length = usize::try_from(desc.size)
            .ok()?
            .checked_next_multiple_of(16384)?;
        let mut random = 0u64;
        // SAFETY: arc4random_buf fills the entire local u64.
        unsafe { libc::arc4random_buf((&raw mut random).cast(), 8) };
        let name = CString::new(format!("/ba-{random:016x}")).ok()?;
        // SAFETY: O_EXCL guarantees a new private slab, unlinked before use.
        let raw = unsafe {
            libc::shm_open(
                name.as_ptr(),
                libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
                0o600,
            )
        };
        if raw < 0 {
            return None;
        }
        // SAFETY: raw is a fresh descriptor. No mapping survives its last Metal owner.
        let file = unsafe { OwnedFd::from_raw_fd(raw) };
        if unsafe {
            libc::shm_unlink(name.as_ptr()) != 0 || libc::ftruncate(raw, length as i64) != 0
        } {
            return None;
        }
        // SAFETY: borrow the native device only long enough to create the buffer.
        let buffer = Self::map(
            unsafe { ctx.device.as_hal::<Metal>()? }.raw_device(),
            raw,
            length,
        )?;
        // SAFETY: this initialized shared buffer came from this exact device,
        // its native allocation covers the descriptor and HAL retains its own reference.
        let output = unsafe {
            let raw = wgpu::hal::metal::Device::buffer_from_raw(buffer.clone(), desc.size);
            ctx.device.create_buffer_from_hal::<Metal>(raw, desc)
        };
        Some((
            Self {
                buffer,
                length,
                file,
            },
            output,
        ))
    }

    fn map(
        device: &ProtocolObject<dyn MTLDevice>,
        raw: i32,
        length: usize,
    ) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
        let address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                raw,
                0,
            )
        };
        if address == libc::MAP_FAILED {
            return None;
        }
        let unmapped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let released = unmapped.clone();
        #[cfg(feature = "test-hooks")]
        let lifetime = super::Lifetime::begin();
        let free = RcBlock::new(move |ptr: NonNull<std::ffi::c_void>, len: usize| {
            #[cfg(feature = "test-hooks")]
            let _keep_alive = &lifetime;
            // SAFETY: Metal calls this once for the exact mapping on last release.
            if !released.swap(true, std::sync::atomic::Ordering::AcqRel) {
                unsafe {
                    libc::munmap(ptr.as_ptr(), len);
                }
            }
        });
        let native = {
            // SAFETY: the newly truncated shared file is zeroed. On success Metal
            // retains the deallocator as long as any HAL or command buffer refers to it.
            unsafe {
                NonNull::new(address).and_then(|pointer| {
                    device.newBufferWithBytesNoCopy_length_options_deallocator(
                        pointer,
                        length,
                        MTLResourceOptions::StorageModeShared,
                        Some(&free),
                    )
                })
            }
        };
        let Some(buffer) = native else {
            // SAFETY: no buffer was created; the mapping is still ours.
            if !unmapped.swap(true, std::sync::atomic::Ordering::AcqRel) {
                unsafe {
                    libc::munmap(address, length);
                }
            }
            return None;
        };
        Some(buffer)
    }
    pub fn descriptors(&self) -> Vec<BorrowedFd<'_>> {
        vec![self.file.as_fd()]
    }
    fn id(device: &ProtocolObject<dyn MTLDevice>) -> [u8; 16] {
        let mut id = [0u8; 16];
        id[..8].copy_from_slice(&device.registryID().to_ne_bytes());
        id
    }
    pub fn device_id(&self) -> [u8; 16] {
        Self::id(&self.buffer.device())
    }
    pub fn receive(bytes: u64, device_id: [u8; 16], fds: Vec<OwnedFd>) -> Option<Self> {
        objc2::rc::autoreleasepool(|_| Self::receive_in_pool(bytes, device_id, fds))
    }
    fn receive_in_pool(bytes: u64, device_id: [u8; 16], fds: Vec<OwnedFd>) -> Option<Self> {
        let [file]: [OwnedFd; 1] = fds.try_into().ok()?;
        let length = usize::try_from(bytes).ok()?;
        if length == 0 || !length.is_multiple_of(16384) {
            return None;
        }
        let device = objc2_metal::MTLCreateSystemDefaultDevice()?;
        if Self::id(&device) != device_id
            || std::fs::File::from(file.try_clone().ok()?)
                .metadata()
                .ok()?
                .len()
                != bytes
        {
            return None;
        }
        let buffer = Self::map(&device, file.as_raw_fd(), length)?;
        Some(Self {
            buffer,
            length,
            file,
        })
    }
    pub fn fence(&mut self, ctx: &GpuContext) -> Option<()> {
        objc2::rc::autoreleasepool(|_| Self::publish(ctx))
    }
    fn publish(ctx: &GpuContext) -> Option<()> {
        // SAFETY: the submit has completed; borrow the queue to publish a
        // shared event after the final write, without modifying wgpu objects.
        let event = unsafe { ctx.device.as_hal::<Metal>()? }
            .raw_device()
            .newSharedEvent()?;
        let handle = event.newSharedEventHandle();
        let consumer = unsafe { ctx.device.as_hal::<Metal>()? }
            .raw_device()
            .newSharedEventWithHandle(&handle)?;
        let cmd = unsafe { ctx.queue.as_hal::<Metal>()? }
            .as_raw()
            .commandBuffer()?;
        cmd.encodeSignalEvent_value(ProtocolObject::from_ref(&*event), 1);
        cmd.commit();
        while !consumer.waitUntilSignaledValue_timeoutMS(1, 60_000) {
            if cmd.status() == MTLCommandBufferStatus::Error {
                return None;
            }
        }
        Some(())
    }
    pub fn handle(&self) -> (u32, i64, u64) {
        (1, Retained::as_ptr(&self.buffer) as i64, self.length as u64)
    }
}
