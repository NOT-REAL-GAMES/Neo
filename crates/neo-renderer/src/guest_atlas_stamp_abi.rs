use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments, read_span};
use crate::guest_rectangle::invalid;
use crate::{Failure, GPU_ERROR, INVALID_ARGUMENT, NeoGuestReadRange, NeoRenderer, call};
use neo_amd::hw::{
    guest_atlas_stamp::{self, COPY_COUNT, Copy, Views},
    guest_image_copy::{SHADER_BYTES, SRT_BYTES},
    guest_resources::{Access, GuestSpan},
};
use std::{ffi::c_char, ptr, slice};

#[repr(C)]
pub struct NeoGuestAtlasStampCopy {
    request: NeoGuestImageOpRequest,
    srt: NeoGuestReadRange,
}

#[repr(C)]
pub struct NeoGuestAtlasStampViews {
    source: NeoGuestBufferRange,
    destination: NeoGuestBufferRange,
}

const _: () = assert!(size_of::<NeoGuestAtlasStampCopy>() == 120);
const _: () = assert!(size_of::<NeoGuestAtlasStampViews>() == 32);

struct Stamp<'a> {
    shader: [u8; SHADER_BYTES],
    copies: Vec<Copy<'a>>,
    views: Views,
}

unsafe fn read_stamp(
    copies: &[NeoGuestAtlasStampCopy],
    code: *const u32,
    code_dwords: usize,
) -> Result<Stamp<'_>, Failure> {
    let (_, shader) =
        unsafe { read_arguments::<SHADER_BYTES>(&copies[0].request, code, code_dwords) }?;
    let copies = copies
        .iter()
        .map(|copy| {
            if copy.request.struct_size as usize != size_of::<NeoGuestImageOpRequest>() {
                return Err(invalid("BC1 atlas has an invalid dispatch request size"));
            }
            Ok(Copy {
                request: copy.request.into(),
                srt: unsafe { read_span(&copy.srt, SRT_BYTES) }?,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let views = guest_atlas_stamp::validate(&shader, &copies).map_err(invalid)?;
    Ok(Stamp {
        shader,
        copies,
        views,
    })
}

unsafe fn read_copies<'a>(
    copies: *const NeoGuestAtlasStampCopy,
    count: usize,
) -> Result<&'a [NeoGuestAtlasStampCopy], Failure> {
    if count != COPY_COUNT || copies.is_null() || !copies.is_aligned() {
        return Err(invalid("BC1 atlas needs exactly 484 checked dispatches"));
    }
    Ok(unsafe { slice::from_raw_parts(copies, count) })
}

/// # Safety
/// All input structs and the shader and SRT spans must remain readable during
/// the call. Views and error storage must be writable and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_atlas_stamp(
    copies: *const NeoGuestAtlasStampCopy,
    copy_count: usize,
    code: *const u32,
    code_dwords: usize,
    views: *mut NeoGuestAtlasStampViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if views.is_null() || !views.is_aligned() {
            return Err(invalid("BC1 atlas needs a writable views output"));
        }
        let copies = unsafe { read_copies(copies, copy_count) }?;
        let stamp = unsafe { read_stamp(copies, code, code_dwords) }?;
        unsafe {
            views.write(NeoGuestAtlasStampViews {
                source: stamp.views.source.into(),
                destination: stamp.views.destination.into(),
            })
        };
        Ok(())
    })
}

/// # Safety
/// The live renderer is serialized. All input structs and ranges must remain
/// readable. The error and initialized destination storage are writable and
/// disjoint from each other, the renderer, and all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_atlas_stamp(
    renderer: *mut NeoRenderer,
    copies: *const NeoGuestAtlasStampCopy,
    copy_count: usize,
    code: *const u32,
    code_dwords: usize,
    source_tiled: *const NeoGuestReadRange,
    destination_tiled: *mut u8,
    destination_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(
        destination_tiled,
        destination_bytes,
        error.cast(),
        error_cap,
    ) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || destination_tiled.is_null() {
            return Err(invalid(
                "BC1 atlas needs a renderer and writable destination",
            ));
        }
        let copies = unsafe { read_copies(copies, copy_count) }?;
        let stamp = unsafe { read_stamp(copies, code, code_dwords) }?;
        let ranges = &stamp.views;
        let size = (ranges.source.end - ranges.source.start) as usize;
        let source = unsafe { read_span(source_tiled, size) }?;
        if source.guest_va != ranges.source.start
            || destination_bytes as u64 != ranges.destination.end - ranges.destination.start
        {
            return Err(invalid("BC1 atlas storage differs from its checked layout"));
        }
        let spans = [
            (renderer.cast_const().cast(), size_of::<NeoRenderer>()),
            (copies.as_ptr().cast(), size_of_val(copies)),
            (code.cast(), SHADER_BYTES),
            (source_tiled.cast(), size_of::<NeoGuestReadRange>()),
            (source.bytes.as_ptr(), source.bytes.len()),
        ];
        if spans
            .into_iter()
            .chain(
                stamp
                    .copies
                    .iter()
                    .map(|copy| (copy.srt.bytes.as_ptr(), copy.srt.bytes.len())),
            )
            .any(|(input, size)| host_overlap(destination_tiled, destination_bytes, input, size))
        {
            return Err(invalid("BC1 atlas destination overlaps an input"));
        }
        let initialized = GuestSpan {
            guest_va: ranges.destination.start,
            bytes: unsafe { slice::from_raw_parts(destination_tiled, destination_bytes) },
            access: Access::ReadOnly,
        };
        let device = unsafe { &*renderer }.platform.device();
        let result =
            guest_atlas_stamp::execute(device, &stamp.shader, &stamp.copies, source, initialized)
                .map_err(|message| (GPU_ERROR, message))?;
        if result.len() != destination_bytes {
            return Err((
                GPU_ERROR,
                "native BC1 atlas returned an incomplete result".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(result.as_ptr(), destination_tiled, destination_bytes) };
        Ok(())
    })
}
