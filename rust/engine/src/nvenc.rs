//! One pitched Vulkan allocation shared with CUDA. Only Annex B bytes come back.
//! Submission completion and a blocking bitstream lock serialize reuse of this surface.
use crate::mp4::{Audio, Mp4};
use ash::vk;
use std::{
    ffi::{CStr, c_void},
    os::windows::io::{FromRawHandle, OwnedHandle},
    time::Instant,
};
use wgpu::hal::api::Vulkan;

unsafe extern "C" {
    fn gx_open(
        uuid: *const u8,
        handle: isize,
        size: u64,
        w: u32,
        h: u32,
        pitch: u32,
        fps: u32,
        error: *mut i8,
    ) -> *mut c_void;
    fn gx_encode(
        session: *mut c_void,
        key: bool,
        data: *mut *const u8,
        size: *mut u32,
        error: *mut i8,
    ) -> bool;
    fn gx_close(session: *mut c_void);
}

pub(crate) struct Direct {
    session: *mut c_void,
    device: ash::Device,
    raw: vk::Buffer,
    family: u32,
    pub pitch: u32,
    width: u32,
    height: u32,
    fps: u32,
    path: String,
    movie: Option<Mp4>,
    pts: i64,
    busy: f64,
}

// Player access is exclusive. The bridge binds its context on each calling thread.
unsafe impl Send for Direct {}
unsafe impl Sync for Direct {}

impl Drop for Direct {
    fn drop(&mut self) {
        // Export drops this field before the wgpu buffer owning the memory.
        unsafe { gx_close(self.session) }
    }
}

impl Direct {
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        fps: u32,
        path: &str,
    ) -> Result<(Self, wgpu::Buffer), String> {
        if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 || fps == 0 {
            return Err("NV12 needs positive even dimensions and a frame rate".into());
        }
        let pitch = width.next_multiple_of(256);
        let size = u64::from(pitch) * u64::from(height) * 3 / 2;
        let flags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32;
        // All native objects belong to the exact wgpu device. Transfer ownership
        // of the buffer and allocation together only after a successful bind.
        unsafe {
            let hal = device
                .as_hal::<Vulkan>()
                .ok_or("NVENC requires a Vulkan adapter")?;
            if !hal
                .enabled_device_extensions()
                .contains(&ash::khr::external_memory_win32::NAME)
            {
                return Err("missing Vulkan Win32 external memory".into());
            }
            let vk = hal.raw_device();
            let instance = hal.shared_instance().raw_instance();
            let physical = hal.raw_physical_device();
            let mut id = vk::PhysicalDeviceIDProperties::default();
            instance.get_physical_device_properties2(
                physical,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut id),
            );
            let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(flags);
            let info = vk::BufferCreateInfo::default()
                .push_next(&mut ext)
                .size(size)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST);
            let raw = vk.create_buffer(&info, None).map_err(|e| e.to_string())?;
            let req = vk.get_buffer_memory_requirements(raw);
            let types = instance.get_physical_device_memory_properties(physical);
            let Some(index) = (0..types.memory_type_count).find(|&i| {
                req.memory_type_bits & (1 << i) != 0
                    && types.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            }) else {
                vk.destroy_buffer(raw, None);
                return Err("no local NVENC memory".into());
            };
            let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(flags);
            let alloc = vk::MemoryAllocateInfo::default()
                .push_next(&mut export)
                .allocation_size(req.size)
                .memory_type_index(index);
            let memory = vk.allocate_memory(&alloc, None).map_err(|e| {
                vk.destroy_buffer(raw, None);
                e.to_string()
            })?;
            vk.bind_buffer_memory(raw, memory, 0).map_err(|e| {
                vk.destroy_buffer(raw, None);
                vk.free_memory(memory, None);
                e.to_string()
            })?;
            let native = wgpu::hal::vulkan::Buffer::from_raw_managed(raw, memory, 0, req.size);
            let win = ash::khr::external_memory_win32::Device::new(instance, vk);
            let handle = win.get_memory_win32_handle(
                &vk::MemoryGetWin32HandleInfoKHR::default()
                    .memory(memory)
                    .handle_type(flags),
            );
            let family = hal.queue_family_index();
            let vk = vk.clone();
            drop(hal);
            let buffer = device.create_buffer_from_hal::<Vulkan>(
                native,
                &wgpu::BufferDescriptor {
                    label: Some("NVENC shared NV12"),
                    size,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                },
            );
            let handle = handle.map_err(|e| e.to_string())?;
            let _owned = OwnedHandle::from_raw_handle(handle as _);
            let mut error = [0; 256];
            let session = gx_open(
                id.device_uuid.as_ptr(),
                handle,
                req.size,
                width,
                height,
                pitch,
                fps,
                error.as_mut_ptr(),
            );
            if session.is_null() {
                return Err(format!(
                    "NVENC initialization: {}",
                    CStr::from_ptr(error.as_ptr()).to_string_lossy()
                ));
            }
            Ok((
                Self {
                    session,
                    device: vk,
                    raw,
                    family,
                    pitch,
                    width,
                    height,
                    fps,
                    path: path.into(),
                    movie: None,
                    pts: 0,
                    busy: 0.0,
                },
                buffer,
            ))
        }
    }

    /// Pair the Vulkan queue ownership transfer with the external encoder access.
    pub fn barrier(&self, device: &wgpu::Device, release: bool) -> wgpu::CommandBuffer {
        let mut command = device.create_command_encoder(&Default::default());
        let (mut src, mut dst) = (self.family, vk::QUEUE_FAMILY_EXTERNAL);
        if !release {
            std::mem::swap(&mut src, &mut dst)
        }
        let mut barrier = vk::BufferMemoryBarrier::default()
            .buffer(self.raw)
            .size(vk::WHOLE_SIZE)
            .src_queue_family_index(src)
            .dst_queue_family_index(dst);
        if release {
            barrier.src_access_mask = vk::AccessFlags::SHADER_WRITE
        } else {
            barrier.dst_access_mask = vk::AccessFlags::SHADER_WRITE
        }
        unsafe {
            command.as_hal_mut::<Vulkan, _, _>(|cmd| {
                self.device.cmd_pipeline_barrier(
                    cmd.unwrap().raw_handle(),
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[barrier],
                    &[],
                )
            })
        };
        command.finish()
    }

    pub fn encode(&mut self, repeat: u32, key: bool) -> Result<(), String> {
        let key = key || self.pts == 0;
        let start = Instant::now();
        let mut data = std::ptr::null();
        let mut size = 0;
        let mut error = [0; 256];
        // Locked compressed output is valid until the next gx_encode or gx_close.
        let annex = unsafe {
            if !gx_encode(self.session, key, &mut data, &mut size, error.as_mut_ptr()) {
                return Err(format!(
                    "NVENC: {}",
                    CStr::from_ptr(error.as_ptr()).to_string_lossy()
                ));
            }
            if data.is_null() || size == 0 {
                return Err("NVENC returned an empty sample".into());
            }
            std::slice::from_raw_parts(data, size as usize)
        };
        let mut sample = Vec::with_capacity(annex.len());
        let (mut sps, mut pps, mut idr) = (vec![], vec![], false);
        for nal in units(annex) {
            match nal[0] & 31 {
                7 => {
                    sps.extend(nal);
                    continue;
                }
                8 => {
                    pps.extend(nal);
                    continue;
                }
                5 => idr = true,
                _ => {}
            }
            sample.extend((nal.len() as u32).to_be_bytes());
            sample.extend(nal);
        }
        if sample.is_empty() || (key && !idr) {
            return Err("missing NVENC picture or IDR".into());
        }
        if self.movie.is_none() {
            self.movie = Some(
                Mp4::new(&self.path, self.width, self.height, self.fps, sps, pps)
                    .map_err(|e| e.to_string())?,
            );
        }
        self.movie
            .as_mut()
            .unwrap()
            .sample(&sample, self.pts, idr)
            .map_err(|e| e.to_string())?;
        self.pts += i64::from(repeat);
        self.busy += start.elapsed().as_secs_f64();
        Ok(())
    }

    pub fn finish(&mut self, audio: Option<&Audio>) -> Result<(u64, f64), String> {
        let bytes = self
            .movie
            .take()
            .ok_or("empty NVENC export")?
            .finish(self.pts, audio)
            .map_err(|e| e.to_string())?;
        Ok((bytes, self.busy))
    }
}

/// Parse both Annex B start codes without including a zero byte in the previous NAL.
fn units(bytes: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut start = None;
    bytes
        .windows(3)
        .enumerate()
        .filter_map(|(i, w)| (w == [0, 0, 1]).then_some(i))
        .chain(std::iter::once(bytes.len()))
        .filter_map(move |end| {
            let begin = start.replace(end + 3)?;
            let mut last = end;
            while last > begin && bytes[last - 1] == 0 {
                last -= 1
            }
            (last > begin).then(|| &bytes[begin..last])
        })
}

#[test]
fn annex_b_to_mp4() {
    assert_eq!(
        units(&[
            0, 0, 0, 1, 103, 1, 0, 0, 1, 104, 0, 0, 0, 1, 101, 0, 0, 3, 1
        ])
        .collect::<Vec<_>>(),
        [&[103, 1][..], &[104], &[101, 0, 0, 3, 1]]
    );
}
