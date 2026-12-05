use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_rectangle::Snapshot;
use crate::platform::Renderer;
use crate::{
    Failure, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestMrtRequest, NeoGuestMrtTexture,
    NeoGuestReadRange, NeoRenderer, borrow_guest_ranges, call, guest_mrt,
};
use neo_amd::hw::guest_mrt_shader::{GS_DWORDS, PS_AD33_DWORDS, PS_DWORDS};
use std::ffi::c_char;
use std::ptr;

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct NeoGuestMrtView {
    pub slot: u32,
    pub reserved: u32,
    pub descriptor_address: u64,
    pub source: NeoGuestBufferRange,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct NeoGuestMrtViews {
    pub count: u32,
    pub reserved: u32,
    pub views: [NeoGuestMrtView; 8],
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestMrtViewsExtended {
    pub count: u32,
    pub reserved: u32,
    pub views: [NeoGuestMrtView; guest_mrt::MAX_TEXTURES],
}

impl Default for NeoGuestMrtViewsExtended {
    fn default() -> Self {
        Self {
            count: 0,
            reserved: 0,
            views: [NeoGuestMrtView::default(); guest_mrt::MAX_TEXTURES],
        }
    }
}

pub(super) struct Arguments<'a> {
    pub request: NeoGuestMrtRequest,
    pub gs: &'a [u32],
    pub ps: &'a [u32],
    pub snapshots: Vec<Snapshot<'a>>,
}

unsafe fn native_renderer<'a>(renderer: *mut NeoRenderer) -> Result<&'a Renderer, Failure> {
    if !renderer.is_aligned() {
        return Err((INVALID_ARGUMENT, "misaligned guest MRT renderer".into()));
    }
    unsafe { renderer.as_ref() }
        .map(|renderer| &renderer.platform)
        .ok_or_else(|| (INVALID_ARGUMENT, "missing guest MRT renderer".into()))
}

pub(super) unsafe fn arguments<'a>(
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    pixel_lengths: &[usize],
) -> Result<Arguments<'a>, Failure> {
    let invalid = |message: &str| (INVALID_ARGUMENT, message.into());
    if request.is_null() || !request.is_aligned() {
        return Err(invalid("invalid guest MRT request"));
    }
    let size = unsafe { ptr::addr_of!((*request).struct_size).read() };
    if (size as usize) < size_of::<NeoGuestMrtRequest>() {
        return Err(invalid("guest MRT request is too small"));
    }
    let request = unsafe { request.read() };
    if request.reserved != 0
        || gs.is_null()
        || !gs.is_aligned()
        || gs_dwords != GS_DWORDS
        || ps.is_null()
        || !ps.is_aligned()
        || !pixel_lengths.contains(&ps_dwords)
        || ranges.is_null()
        || !ranges.is_aligned()
        || !(1..=64).contains(&range_count)
    {
        return Err(invalid("invalid guest MRT shader or resource inputs"));
    }
    Ok(Arguments {
        request,
        gs: unsafe { std::slice::from_raw_parts(gs, gs_dwords) },
        ps: unsafe { std::slice::from_raw_parts(ps, ps_dwords) },
        snapshots: unsafe { borrow_guest_ranges(std::slice::from_raw_parts(ranges, range_count))? },
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn prepare<'a>(
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMrtTexture,
    texture_count: usize,
    renderer: Option<&Renderer>,
) -> Result<guest_mrt::Draw<'a>, Failure> {
    let invalid = |message: &str| (INVALID_ARGUMENT, message.into());
    let args = unsafe {
        arguments(
            request,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            &[PS_DWORDS, PS_AD33_DWORDS],
        )?
    };
    if textures.is_null()
        || !textures.is_aligned()
        || !(1..=guest_mrt::MAX_TEXTURES).contains(&texture_count)
    {
        return Err(invalid("invalid guest MRT texture inputs"));
    }
    let mut sources = Vec::with_capacity(texture_count);
    let mut texture_bytes = 0;
    for input in unsafe { std::slice::from_raw_parts(textures, texture_count) } {
        let source = &input.source;
        if input.reserved != 0
            || source.bytes.is_null()
            || !(1..=guest_mrt::MAX_TEXTURE_BYTES - texture_bytes).contains(&source.size)
        {
            return Err(invalid("invalid guest MRT texture source or byte budget"));
        }
        texture_bytes += source.size;
        sources.push(guest_mrt::Source {
            slot: input.slot,
            guest_base: source.address,
            bytes: unsafe { std::slice::from_raw_parts(source.bytes, source.size) },
        });
    }
    guest_mrt::validate(
        &args.request,
        args.gs,
        args.ps,
        &args.snapshots,
        &sources,
        renderer,
    )
}

/// # Safety
/// The request, shader and ranges must be readable. Output pointers must be
/// writable and disjoint from all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_describe_guest_mrt(
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    output: *mut NeoGuestMrtViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err((INVALID_ARGUMENT, "invalid guest MRT views output".into()));
        }
        let args = unsafe {
            arguments(
                request,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                ranges,
                range_count,
                &[PS_DWORDS, PS_AD33_DWORDS],
            )?
        };
        let views = guest_mrt::describe(&args.request, args.gs, args.ps, &args.snapshots, None)?;
        let mut legacy = NeoGuestMrtViews::default();
        let count = views.count as usize;
        let Some(legacy_views) = legacy.views.get_mut(..count) else {
            return Err((
                INVALID_ARGUMENT,
                "guest MRT texture set requires the extended views API".into(),
            ));
        };
        legacy.count = views.count;
        legacy_views.copy_from_slice(&views.views[..count]);
        unsafe { output.write(legacy) };
        Ok(())
    })
}

/// # Safety
/// The request, shader and ranges must be readable. Output pointers must be
/// writable and disjoint from all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_describe_guest_mrt_extended(
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    output: *mut NeoGuestMrtViewsExtended,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        describe_extended(
            None,
            request,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            output,
            error,
            error_cap,
        )
    }
}

/// # Safety
/// The renderer must be live and serialized. Other pointer requirements match
/// the offline extended describe function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_describe_guest_mrt_extended_native(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    output: *mut NeoGuestMrtViewsExtended,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        describe_extended(
            Some(renderer),
            request,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            output,
            error,
            error_cap,
        )
    }
}

unsafe fn describe_extended(
    renderer: Option<*mut NeoRenderer>,
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    output: *mut NeoGuestMrtViewsExtended,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err((
                INVALID_ARGUMENT,
                "invalid extended guest MRT views output".into(),
            ));
        }
        let args = unsafe {
            arguments(
                request,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                ranges,
                range_count,
                &[PS_DWORDS, PS_AD33_DWORDS],
            )?
        };
        let renderer = renderer
            .map(|renderer| unsafe { native_renderer(renderer) })
            .transpose()?;
        let views =
            guest_mrt::describe(&args.request, args.gs, args.ps, &args.snapshots, renderer)?;
        unsafe { output.write(views) };
        Ok(())
    })
}

/// # Safety
/// The shader, request, ranges and texture inputs must be initialized and readable.
/// Any error buffer must be separately writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_mrt(
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMrtTexture,
    texture_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        unsafe {
            prepare(
                request,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                ranges,
                range_count,
                textures,
                texture_count,
                None,
            )
        }
        .map(|_| ())
    })
}

/// # Safety
/// The renderer must be live and serialized. Other pointer requirements match
/// the offline guest MRT validation function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_mrt_native(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMrtTexture,
    texture_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let renderer = unsafe { native_renderer(renderer)? };
        unsafe {
            prepare(
                request,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                ranges,
                range_count,
                textures,
                texture_count,
                Some(renderer),
            )
        }
        .map(|_| ())
    })
}

/// # Safety
/// The renderer must be live and serialized. All inputs and buffers must meet
/// the validation contract. RGBA8 must be initialized, writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_mrt(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMrtTexture,
    texture_count: usize,
    rgba8: *mut u8,
    rgba8_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || rgba8.is_null()
            || rgba8_size != guest_mrt::OUTPUT_BYTES
        {
            return Err((
                INVALID_ARGUMENT,
                "invalid guest MRT renderer or RGBA8 planes".into(),
            ));
        }
        let renderer = unsafe { native_renderer(renderer)? };
        let draw = unsafe {
            prepare(
                request,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                ranges,
                range_count,
                textures,
                texture_count,
                Some(renderer),
            )?
        };
        let device = renderer.device();
        let previous = unsafe { std::slice::from_raw_parts(rgba8, rgba8_size) };
        let output = draw.execute(device, previous)?;
        if output.len() != rgba8_size {
            return Err((INTERNAL_ERROR, "incomplete guest MRT readback".into()));
        }
        unsafe { ptr::copy_nonoverlapping(output.as_ptr(), rgba8, rgba8_size) };
        Ok(())
    })
}
