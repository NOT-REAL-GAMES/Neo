use crate::guest_downsample_abi::NeoGuestMipView;
use crate::guest_material::{self, MAX_TEXTURES, MIP_ZERO_PLANE_BYTES, MaterialSource};
use crate::guest_mrt::{Draw, MATERIAL_MRT2_BYTES, MAX_TEXTURE_BYTES, PLANE_BYTES};
use crate::guest_mrt_abi::{Arguments, arguments};
use crate::guest_rectangle::invalid;
use crate::platform::Renderer;
use crate::{Failure, INTERNAL_ERROR, NeoGuestMrtRequest, NeoGuestReadRange, NeoRenderer, call};
use neo_amd::hw::guest_material_shader::{PS_80CF_DWORDS, PS_DWORDS, PS_E9EC_DWORDS};
use std::ffi::c_char;
use std::ptr;

pub(super) const RAW: u32 = 1;
pub(super) const ORDERED_RGBA8: u32 = 2;

#[derive(Clone, Copy)]
enum MaterialPipeline {
    Single,
    TwoTargets,
}

impl MaterialPipeline {
    const fn dword_counts(self) -> &'static [usize] {
        match self {
            Self::Single => &[PS_DWORDS],
            Self::TwoTargets => &[PS_E9EC_DWORDS, PS_80CF_DWORDS],
        }
    }

    fn accepts_size(self, bytes: usize) -> bool {
        match self {
            Self::Single => matches!(bytes, PLANE_BYTES | MIP_ZERO_PLANE_BYTES),
            Self::TwoTargets => bytes == MATERIAL_MRT2_BYTES,
        }
    }

    fn output_bytes(self, draw: &Draw<'_>) -> usize {
        match self {
            Self::Single => draw.plane_bytes(),
            Self::TwoTargets => 2 * draw.plane_bytes(),
        }
    }
}

#[repr(C)]
pub struct NeoGuestMaterialTexture {
    pub slot: u32,
    pub kind: u32,
    pub source: NeoGuestReadRange,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestMaterialView {
    pub slot: u32,
    pub kind: u32,
    pub descriptor_address: u64,
    pub color_allocation: u64,
    pub metadata_allocation: u64,
    pub mip: NeoGuestMipView,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct NeoGuestMaterialViews {
    pub count: u32,
    pub reserved: u32,
    pub views: [NeoGuestMaterialView; MAX_TEXTURES],
}

unsafe fn native_renderer<'a>(renderer: *mut NeoRenderer) -> Result<&'a Renderer, Failure> {
    if !renderer.is_aligned() {
        return Err(invalid("misaligned guest material renderer"));
    }
    unsafe { renderer.as_ref() }
        .map(|renderer| &renderer.platform)
        .ok_or_else(|| invalid("missing guest material renderer"))
}

unsafe fn prepare<'a>(
    args: &Arguments<'a>,
    textures: *const NeoGuestMaterialTexture,
    texture_count: usize,
    allow_deferred: bool,
    renderer: Option<&Renderer>,
) -> Result<Option<Draw<'a>>, Failure> {
    if textures.is_null() || !textures.is_aligned() || !(1..=MAX_TEXTURES).contains(&texture_count)
    {
        return Err(invalid("invalid guest material texture inputs"));
    }
    let mut sources = Vec::with_capacity(texture_count);
    let mut texture_bytes = 0;
    for texture in unsafe { std::slice::from_raw_parts(textures, texture_count) } {
        let source = &texture.source;
        if !(1..=MAX_TEXTURE_BYTES - texture_bytes).contains(&source.size)
            || !matches!(texture.kind, RAW | ORDERED_RGBA8)
            || (source.bytes.is_null() && !(allow_deferred && texture.kind == ORDERED_RGBA8))
        {
            return Err(invalid(
                "invalid guest material texture payload or read budget",
            ));
        }
        texture_bytes += source.size;
        let bytes = (!source.bytes.is_null())
            .then(|| unsafe { std::slice::from_raw_parts(source.bytes, source.size) });
        sources.push(MaterialSource {
            slot: texture.slot,
            kind: texture.kind,
            address: source.address,
            size: source.size,
            bytes,
        });
    }
    guest_material::validate(
        &args.request,
        args.gs,
        args.ps,
        &args.snapshots,
        &sources,
        renderer,
    )
}

/// # Safety
/// All inputs must be readable throughout the call. The output and error buffers
/// must be writable and disjoint from the inputs and each other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_describe_guest_material(
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    output: *mut NeoGuestMaterialViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        describe(
            MaterialPipeline::Single,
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
/// the offline singleton describe function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_describe_guest_material_native(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    output: *mut NeoGuestMaterialViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        describe(
            MaterialPipeline::Single,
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

/// # Safety
/// Input and output requirements of the singleton describe function apply.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_describe_guest_material_mrt2(
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    output: *mut NeoGuestMaterialViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        describe(
            MaterialPipeline::TwoTargets,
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
/// the offline material MRT2 describe function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_describe_guest_material_mrt2_native(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    output: *mut NeoGuestMaterialViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        describe(
            MaterialPipeline::TwoTargets,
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

unsafe fn describe(
    pipeline: MaterialPipeline,
    renderer: Option<*mut NeoRenderer>,
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    output: *mut NeoGuestMaterialViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err(invalid("invalid guest material views output"));
        }
        let renderer = renderer
            .map(|renderer| unsafe { native_renderer(renderer) })
            .transpose()?;
        let args = unsafe {
            arguments(
                request,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                ranges,
                range_count,
                pipeline.dword_counts(),
            )?
        };
        let views =
            guest_material::describe(&args.request, args.gs, args.ps, &args.snapshots, renderer)?;
        unsafe { output.write(views) };
        Ok(())
    })
}

/// # Safety
/// The request, shaders, ranges and texture inputs must be valid and immutable.
/// Ordered RGBA8 sources may omit data while their address and extent are checked.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_material(
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMaterialTexture,
    texture_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        validate(
            MaterialPipeline::Single,
            None,
            request,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            textures,
            texture_count,
            error,
            error_cap,
        )
    }
}

/// # Safety
/// The renderer must be live and serialized. Other pointer requirements match
/// the offline singleton preflight function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_material_native(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMaterialTexture,
    texture_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        validate(
            MaterialPipeline::Single,
            Some(renderer),
            request,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            textures,
            texture_count,
            error,
            error_cap,
        )
    }
}

/// # Safety
/// Pointer and texture requirements of the singleton preflight function apply.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_material_mrt2(
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMaterialTexture,
    texture_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        validate(
            MaterialPipeline::TwoTargets,
            None,
            request,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            textures,
            texture_count,
            error,
            error_cap,
        )
    }
}

/// # Safety
/// The renderer must be live and serialized. Other pointer requirements match
/// the offline material MRT2 preflight function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_material_mrt2_native(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMaterialTexture,
    texture_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        validate(
            MaterialPipeline::TwoTargets,
            Some(renderer),
            request,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            textures,
            texture_count,
            error,
            error_cap,
        )
    }
}

unsafe fn validate(
    pipeline: MaterialPipeline,
    renderer: Option<*mut NeoRenderer>,
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMaterialTexture,
    texture_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let renderer = renderer
            .map(|renderer| unsafe { native_renderer(renderer) })
            .transpose()?;
        let args = unsafe {
            arguments(
                request,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                ranges,
                range_count,
                pipeline.dword_counts(),
            )?
        };
        unsafe { prepare(&args, textures, texture_count, true, renderer)? };
        Ok(())
    })
}

/// # Safety
/// The renderer must be live and serialized. Immutable inputs must meet the
/// validation contract and all selected textures must supply bytes. RGBA8 must
/// be initialized, writable and disjoint from all inputs and the error buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_material(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMaterialTexture,
    texture_count: usize,
    rgba8: *mut u8,
    rgba8_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        execute(
            MaterialPipeline::Single,
            renderer,
            request,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            textures,
            texture_count,
            rgba8,
            rgba8_size,
            error,
            error_cap,
        )
    }
}

/// # Safety
/// Renderer and texture requirements of the singleton execution function apply.
/// The output must hold initialized sRGB and UNORM 256-square planes in that order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_material_mrt2(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMaterialTexture,
    texture_count: usize,
    rgba8: *mut u8,
    rgba8_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        execute(
            MaterialPipeline::TwoTargets,
            renderer,
            request,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            textures,
            texture_count,
            rgba8,
            rgba8_size,
            error,
            error_cap,
        )
    }
}

unsafe fn execute(
    pipeline: MaterialPipeline,
    renderer: *mut NeoRenderer,
    request: *const NeoGuestMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMaterialTexture,
    texture_count: usize,
    rgba8: *mut u8,
    rgba8_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let renderer = unsafe { native_renderer(renderer) }?;
        if rgba8.is_null() || !pipeline.accepts_size(rgba8_size) {
            return Err(invalid("invalid guest material RGBA8 plane"));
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
                pipeline.dword_counts(),
            )?
        };
        let draw = unsafe { prepare(&args, textures, texture_count, false, Some(renderer))? }
            .ok_or_else(|| {
                invalid("guest material execution requires the ordered RGBA8 payload")
            })?;
        if rgba8_size != pipeline.output_bytes(&draw) {
            return Err(invalid(
                "guest material RGBA8 plane does not match the checked frame",
            ));
        }
        let device = renderer.device();
        let previous = unsafe { std::slice::from_raw_parts(rgba8, rgba8_size) };
        let output = match pipeline {
            MaterialPipeline::Single => draw.execute_material(device, previous),
            MaterialPipeline::TwoTargets => draw.execute_material_mrt2(device, previous),
        }?;
        if output.len() != rgba8_size {
            return Err((INTERNAL_ERROR, "incomplete guest material readback".into()));
        }
        unsafe { ptr::copy_nonoverlapping(output.as_ptr(), rgba8, rgba8_size) };
        Ok(())
    })
}
