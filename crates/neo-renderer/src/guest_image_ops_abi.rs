use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_lut_abi::read_range;
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestReadRange, NeoRenderer, call,
};
use neo_amd::hw::{guest_image_clear, guest_image_copy, guest_resources::GuestSpan};
use std::ffi::c_char;
use std::ptr;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestImageOpRequest {
    pub struct_size: u32,
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub user_data: [u32; 12],
}

impl From<NeoGuestImageOpRequest> for guest_image_clear::Request {
    fn from(request: NeoGuestImageOpRequest) -> Self {
        Self {
            dimensions: request.groups,
            threads: request.threads,
            initiator: request.initiator,
            rsrc1: request.rsrc1,
            rsrc2: request.rsrc2,
            rsrc3: request.rsrc3,
            user_data: request.user_data,
        }
    }
}

impl From<NeoGuestImageOpRequest> for guest_image_copy::Request {
    fn from(request: NeoGuestImageOpRequest) -> Self {
        Self {
            dimensions: request.groups,
            threads: request.threads,
            initiator: request.initiator,
            rsrc1: request.rsrc1,
            rsrc2: request.rsrc2,
            rsrc3: request.rsrc3,
            user_data: std::array::from_fn(|i| request.user_data[i]),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestImageCopyView {
    pub allocation: NeoGuestBufferRange,
    pub mip: NeoGuestBufferRange,
    pub metadata: NeoGuestBufferRange,
    pub mip_metadata: NeoGuestBufferRange,
}

impl From<guest_image_copy::View> for NeoGuestImageCopyView {
    fn from(view: guest_image_copy::View) -> Self {
        Self {
            allocation: view.allocation.into(),
            mip: view.mip.into(),
            metadata: view.metadata.into(),
            mip_metadata: view.mip_metadata.into(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestImageCopyRanges {
    pub source: NeoGuestImageCopyView,
    pub destination: NeoGuestImageCopyView,
}

pub(super) unsafe fn read_arguments<const SHADER_BYTES: usize>(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
) -> Result<(NeoGuestImageOpRequest, [u8; SHADER_BYTES]), Failure> {
    if request.is_null() || !request.is_aligned() || code.is_null() || !code.is_aligned() {
        return Err((
            INVALID_ARGUMENT,
            "invalid guest image request or code pointer".into(),
        ));
    }
    let struct_size = unsafe { ptr::addr_of!((*request).struct_size).read() } as usize;
    if struct_size < size_of::<NeoGuestImageOpRequest>() || code_dwords != SHADER_BYTES / 4 {
        return Err((
            INVALID_ARGUMENT,
            "invalid guest image request or code size".into(),
        ));
    }
    Ok(unsafe { (request.read(), code.cast::<[u8; SHADER_BYTES]>().read()) })
}

pub(super) unsafe fn read_span<'a>(
    range: *const NeoGuestReadRange,
    bytes: usize,
) -> Result<GuestSpan<'a>, Failure> {
    if range.is_null() || !range.is_aligned() {
        return Err((INVALID_ARGUMENT, "invalid guest image span pointer".into()));
    }
    let range = unsafe { &*range };
    if range.size != bytes {
        return Err((INVALID_ARGUMENT, "invalid guest image span length".into()));
    }
    unsafe { read_range(range, bytes) }
}

pub(super) fn overlaps_output(input: &[u8], output: *mut u8, bytes: usize) -> bool {
    let start = output.addr();
    start.checked_add(bytes).is_none_or(|end| {
        let input_start = input.as_ptr().addr();
        start < input_start + input.len() && input_start < end
    })
}

/// # Safety
/// The request and code must stay readable. The output and error buffers must
/// be writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_image_clear(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    output: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err((
                INVALID_ARGUMENT,
                "invalid guest image clear range output".into(),
            ));
        }
        let (request, code) = unsafe {
            read_arguments::<{ guest_image_clear::SHADER_BYTES }>(request, code, code_dwords)?
        };
        let output_range = guest_image_clear::validate(&request.into(), &code)
            .map_err(|message| (INVALID_ARGUMENT, message))?;
        unsafe { output.write(output_range.into()) };
        Ok(())
    })
}

/// # Safety
/// The handle must be valid and calls serialized. The request and code must be
/// readable. Storage and error must be valid and disjoint from all other arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_image_clear(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    storage: *mut u8,
    storage_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || storage.is_null()
            || storage_bytes != guest_image_clear::GUEST_TAIL_BYTES
        {
            return Err((
                INVALID_ARGUMENT,
                "invalid renderer or guest image clear storage".into(),
            ));
        }
        let (request, code) = unsafe {
            read_arguments::<{ guest_image_clear::SHADER_BYTES }>(request, code, code_dwords)?
        };
        let request = request.into();
        let range = guest_image_clear::validate(&request, &code)
            .map_err(|message| (INVALID_ARGUMENT, message))?;
        let device = unsafe { &*renderer }.platform.device();
        let previous = unsafe { std::slice::from_raw_parts(storage, storage_bytes) };
        let result = guest_image_clear::execute(device, &request, &code, previous)
            .map_err(|message| (GPU_ERROR, message))?;
        if result.guest_va != range.start || result.guest_bytes.len() != storage_bytes {
            return Err((
                INTERNAL_ERROR,
                "guest image clear output layout mismatch".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(result.guest_bytes.as_ptr(), storage, storage_bytes) };
        Ok(())
    })
}

/// # Safety
/// The request, code and SRT must stay readable. The output and error buffers
/// must be writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_image_copy(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    output: *mut NeoGuestImageCopyRanges,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err((
                INVALID_ARGUMENT,
                "invalid guest image copy ranges output".into(),
            ));
        }
        let (request, code) = unsafe {
            read_arguments::<{ guest_image_copy::SHADER_BYTES }>(request, code, code_dwords)?
        };
        let root = unsafe { read_span(srt, guest_image_copy::SRT_BYTES)? };
        let views = guest_image_copy::validate(&request.into(), &code, root)
            .map_err(|message| (INVALID_ARGUMENT, message))?;
        unsafe {
            output.write(NeoGuestImageCopyRanges {
                source: views.source.into(),
                destination: views.destination.into(),
            })
        };
        Ok(())
    })
}

unsafe fn read_copy_source<'a>(
    views: &guest_image_copy::Views,
    root: GuestSpan<'_>,
    source_pixels: *const NeoGuestReadRange,
    output_pixels: *mut u8,
    output_bytes: usize,
) -> Result<GuestSpan<'a>, Failure> {
    if output_bytes != views.pixel_bytes {
        return Err((
            INVALID_ARGUMENT,
            "invalid guest image copy output length".into(),
        ));
    }
    let source = unsafe { read_span(source_pixels, views.pixel_bytes)? };
    if source.guest_va != views.source.mip.start
        || overlaps_output(source.bytes, output_pixels, output_bytes)
        || overlaps_output(root.bytes, output_pixels, output_bytes)
    {
        return Err((
            INVALID_ARGUMENT,
            "invalid source address or overlapping image copy buffers".into(),
        ));
    }
    Ok(source)
}

/// # Safety
/// The handle must be valid and calls serialized. The request, code, SRT and
/// source must be readable and stable throughout the call. The error and output
/// buffers must be writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_image_copy(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    source_pixels: *const NeoGuestReadRange,
    output_pixels: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || output_pixels.is_null() {
            return Err((
                INVALID_ARGUMENT,
                "invalid renderer or guest image copy output".into(),
            ));
        }
        let (request, code) = unsafe {
            read_arguments::<{ guest_image_copy::SHADER_BYTES }>(request, code, code_dwords)?
        };
        let request = request.into();
        let root = unsafe { read_span(srt, guest_image_copy::SRT_BYTES)? };
        let views = guest_image_copy::validate(&request, &code, root)
            .map_err(|message| (INVALID_ARGUMENT, message))?;
        let source =
            unsafe { read_copy_source(&views, root, source_pixels, output_pixels, output_bytes)? };
        let device = unsafe { &*renderer }.platform.device();
        let result = guest_image_copy::execute(device, &request, &code, root, source)
            .map_err(|message| (GPU_ERROR, message))?;
        if result.destination != views.destination || result.rgba8.len() != output_bytes {
            return Err((
                INTERNAL_ERROR,
                "guest image copy output layout mismatch".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(result.rgba8.as_ptr(), output_pixels, output_bytes) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the two local linear format-60 dispatch captures"]
    fn captured_linear_image_copies_validate_exact_raw_backing() {
        let base =
            std::path::PathBuf::from(std::env::var_os("NEO_RAW_IMAGE_COPY_CAPTURE").unwrap());
        for (draw, height, srt_address, source_address, destination_address) in [
            (
                "compute-18-00104bbc00d0-0387",
                128,
                0x104bbdb958,
                0x101a950000,
                0x107ba28000,
            ),
            (
                "compute-19-00104bbc00d0-03b9",
                150,
                0x104bbdb918,
                0x1019b18d00,
                0x107bbf1a00,
            ),
        ] {
            let path = base.join(draw);
            let shader = std::fs::read(path.join("CS_16fb2540e1b92776.bin")).unwrap();
            let code: Vec<_> = shader
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect();
            let srt = std::fs::read(path.join("cs-srt.bin")).unwrap();
            let mut user_data = [0; 12];
            user_data[..2].copy_from_slice(&[srt_address as u32, (srt_address >> 32) as u32]);
            let request = NeoGuestImageOpRequest {
                struct_size: size_of::<NeoGuestImageOpRequest>() as u32,
                groups: [64, height, 1],
                threads: guest_image_copy::THREADS,
                initiator: guest_image_copy::INITIATOR,
                rsrc1: guest_image_copy::RSRC1,
                rsrc2: guest_image_copy::RSRC2,
                rsrc3: guest_image_copy::RSRC3,
                user_data,
            };
            let srt_range = NeoGuestReadRange {
                address: srt_address,
                bytes: srt.as_ptr(),
                size: srt.len(),
            };
            let mut ranges = NeoGuestImageCopyRanges::default();
            let status = unsafe {
                neo_renderer_validate_guest_image_copy(
                    &request,
                    code.as_ptr(),
                    code.len(),
                    &srt_range,
                    &mut ranges,
                    ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(status, crate::OK, "{draw}");
            let raw_bytes = 64 * height as usize * 4;
            for (view, address) in [
                (ranges.source, source_address),
                (ranges.destination, destination_address),
            ] {
                assert_eq!(
                    view.mip,
                    NeoGuestBufferRange {
                        address,
                        bytes: raw_bytes as u64
                    }
                );
                assert_eq!(view.allocation, view.mip);
                assert_eq!(view.metadata, NeoGuestBufferRange::default());
                assert_eq!(view.mip_metadata, NeoGuestBufferRange::default());
            }

            let root = unsafe { read_span(&srt_range, guest_image_copy::SRT_BYTES) }.unwrap();
            let views = guest_image_copy::validate(&request.into(), &shader, root).unwrap();
            // The actual queue captured descriptors only. Use authored bytes to test host buffer guards.
            let mut source = vec![0x89; raw_bytes];
            let mut output = vec![0xd6; raw_bytes];
            let source_range = NeoGuestReadRange {
                address: source_address,
                bytes: source.as_ptr(),
                size: source.len(),
            };
            let check = |source, output, length| unsafe {
                read_copy_source(&views, root, source, output, length)
            };
            assert_eq!(
                check(&source_range, output.as_mut_ptr(), raw_bytes)
                    .unwrap()
                    .bytes,
                &source
            );
            assert!(check(&source_range, output.as_mut_ptr(), raw_bytes - 1).is_err());
            assert!(check(&source_range, source.as_mut_ptr(), raw_bytes).is_err());
            let mut invalid_source = source_range;
            invalid_source.address += 256;
            assert!(check(&invalid_source, output.as_mut_ptr(), raw_bytes).is_err());
            invalid_source.address = source_address;
            invalid_source.size -= 1;
            assert!(check(&invalid_source, output.as_mut_ptr(), raw_bytes).is_err());
            assert!(output.iter().all(|&byte| byte == 0xd6));
        }
    }
}
