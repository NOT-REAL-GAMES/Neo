use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_downsample_abi::NeoGuestMipWriteRange;
use crate::guest_image_ops_abi::{
    NeoGuestImageOpRequest, overlaps_output, read_arguments, read_span,
};
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestReadRange, NeoRenderer, call,
};
use neo_amd::hw::{
    guest_depth_pyramid::{self, Inputs, MipOutput, PROJECTION_SHADER_BYTES, Request, Views},
    guest_resources::GuestSpan,
};
use std::{ffi::c_char, mem::size_of, ptr, slice};

const SHADER_BYTES: usize = 452 * size_of::<u32>();
const PROJECTION_LOCAL_BYTES: usize = 0xb0;
const LOGICAL_DEPTH_BYTES: usize = 2560 * 1440 * 4;
const MIPS: usize = 4;

#[repr(C)]
pub struct NeoGuestDepthPyramidInputs {
    struct_size: u32,
    reserved: u32,
    global_srt: NeoGuestReadRange,
    local_srt: NeoGuestReadRange,
    global_constants: NeoGuestReadRange,
    local_constants: NeoGuestReadRange,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestDepthPyramidViews {
    global_image: NeoGuestBufferRange,
    global_mip: NeoGuestBufferRange,
    depth: NeoGuestBufferRange,
    depth_metadata: NeoGuestBufferRange,
    output: NeoGuestBufferRange,
    mips: [NeoGuestBufferRange; MIPS],
}

impl From<Views> for NeoGuestDepthPyramidViews {
    fn from(views: Views) -> Self {
        Self {
            global_image: views.global_image.into(),
            global_mip: views.global_mip.into(),
            depth: views.depth.into(),
            depth_metadata: views.depth_metadata.into(),
            output: views.output.into(),
            mips: views.mips.map(|mip| mip.data.into()),
        }
    }
}

fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

unsafe fn read_inputs<'a>(input: *const NeoGuestDepthPyramidInputs) -> Result<Inputs<'a>, Failure> {
    if input.is_null() || !input.is_aligned() {
        return Err(invalid("missing depth-pyramid resource bindings"));
    }
    let input = unsafe { &*input };
    if input.struct_size as usize != size_of::<NeoGuestDepthPyramidInputs>() || input.reserved != 0
    {
        return Err(invalid("unknown depth-pyramid resource layout"));
    }
    unsafe {
        Ok(Inputs {
            global_srt: read_span(&input.global_srt, 0x30)?,
            local_srt: read_span(&input.local_srt, 0xb0)?,
            global_constants: read_span(&input.global_constants, 20)?,
            local_constants: read_span(&input.local_constants, 16)?,
        })
    }
}

/// # Safety
/// The input spans must remain readable. Both outputs must be writable and disjoint from
/// each other and all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_depth_pyramid(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    inputs: *const NeoGuestDepthPyramidInputs,
    output: *mut NeoGuestDepthPyramidViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err(invalid("missing output depth-pyramid views"));
        }
        let (request, shader) =
            unsafe { read_arguments::<SHADER_BYTES>(request, code, code_dwords) }?;
        let inputs = unsafe { read_inputs(inputs) }?;
        let views =
            guest_depth_pyramid::validate(&request.into(), &shader, inputs).map_err(invalid)?;
        unsafe { output.write(views.into()) };
        Ok(())
    })
}

/// # Safety
/// The renderer must remain valid and the call serialized. The resource spans must remain
/// readable. Four distinct writable mip ranges and the error buffer must be disjoint from
/// the other arguments and payloads throughout the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_depth_pyramid(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    inputs: *const NeoGuestDepthPyramidInputs,
    global_mip: *const NeoGuestReadRange,
    logical_depth: *const NeoGuestReadRange,
    outputs: *const NeoGuestMipWriteRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || outputs.is_null()
            || !outputs.is_aligned()
        {
            return Err(invalid(
                "invalid depth-pyramid renderer or mip output array",
            ));
        }
        let (request, shader) =
            unsafe { read_arguments::<SHADER_BYTES>(request, code, code_dwords) }?;
        let request = request.into();
        let inputs = unsafe { read_inputs(inputs) }?;
        let views: NeoGuestDepthPyramidViews =
            guest_depth_pyramid::validate(&request, &shader, inputs)
                .map_err(invalid)?
                .into();
        let global = unsafe { read_span(global_mip, views.global_mip.bytes as usize) }?;
        let depth = unsafe { read_span(logical_depth, LOGICAL_DEPTH_BYTES) }?;
        let outputs = unsafe { slice::from_raw_parts(outputs, MIPS) };
        check_outputs(
            views
                .mips
                .into_iter()
                .enumerate()
                .map(|(level, mip)| (level as u32, mip)),
            outputs,
            &[
                global.bytes,
                depth.bytes,
                inputs.global_srt.bytes,
                inputs.local_srt.bytes,
                inputs.global_constants.bytes,
                inputs.local_constants.bytes,
            ],
        )?;
        let device = unsafe { &*renderer }.platform.device();
        let rendered =
            guest_depth_pyramid::execute(device, &request, &shader, inputs, global, depth)
                .map_err(|message| (GPU_ERROR, message))?;
        unsafe { publish_mips(&rendered, outputs) }
    })
}

struct ProjectionArguments<'a> {
    request: Request,
    shader: [u8; PROJECTION_SHADER_BYTES],
    local_srt: GuestSpan<'a>,
    views: NeoGuestDepthPyramidViews,
}

unsafe fn read_projection<'a>(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    local_srt: *const NeoGuestReadRange,
) -> Result<ProjectionArguments<'a>, Failure> {
    let (request, shader) =
        unsafe { read_arguments::<PROJECTION_SHADER_BYTES>(request, code, code_dwords) }?;
    let request = request.into();
    let local_srt = unsafe { read_span(local_srt, PROJECTION_LOCAL_BYTES) }?;
    let views =
        guest_depth_pyramid::validate_projection(&request, &shader, local_srt).map_err(invalid)?;
    Ok(ProjectionArguments {
        request,
        shader,
        local_srt,
        views: views.into(),
    })
}

/// # Safety
/// The request, shader and SRT must stay readable. Views and error storage must
/// stay writable and disjoint from each other and all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_depth_projection(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    local_srt: *const NeoGuestReadRange,
    output: *mut NeoGuestDepthPyramidViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err(invalid("missing output depth-projection views"));
        }
        let args = unsafe { read_projection(request, code, code_dwords, local_srt) }?;
        unsafe { output.write(args.views) };
        Ok(())
    })
}

/// # Safety
/// The renderer must remain valid and its use serialized. Inputs remain
/// readable. Four writable mip payloads and error storage must stay disjoint
/// from each other and the inputs, including the output descriptor array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_depth_projection(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    local_srt: *const NeoGuestReadRange,
    logical_depth: *const NeoGuestReadRange,
    outputs: *const NeoGuestMipWriteRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || outputs.is_null()
            || !outputs.is_aligned()
        {
            return Err(invalid(
                "invalid depth-projection renderer or mip output array",
            ));
        }
        let args = unsafe { read_projection(request, code, code_dwords, local_srt) }?;
        let depth = unsafe { read_span(logical_depth, LOGICAL_DEPTH_BYTES) }?;
        if depth.guest_va != args.views.depth.address {
            return Err(invalid(
                "logical D32 does not match the projected depth surface",
            ));
        }
        let outputs = unsafe { slice::from_raw_parts(outputs, MIPS) };
        check_outputs(
            args.views
                .mips
                .into_iter()
                .enumerate()
                .map(|(level, mip)| (level as u32, mip)),
            outputs,
            &[args.local_srt.bytes, depth.bytes],
        )?;
        let device = unsafe { &*renderer }.platform.device();
        let rendered = guest_depth_pyramid::execute_projection(
            device,
            &args.request,
            &args.shader,
            args.local_srt,
            depth,
        )
        .map_err(|message| (GPU_ERROR, message))?;
        unsafe { publish_mips(&rendered, outputs) }
    })
}

/// The output spans must already be validated and disjoint.
pub(super) unsafe fn publish_mips(
    rendered: &[MipOutput],
    outputs: &[NeoGuestMipWriteRange],
) -> Result<(), Failure> {
    if rendered.len() != outputs.len()
        || rendered.iter().zip(outputs).any(|(mip, output)| {
            mip.view.data.start != output.address
                || mip.view.level != output.level
                || mip.tiled_bytes.len() != output.size
        })
    {
        return Err((
            INTERNAL_ERROR,
            "depth-pyramid readback ranges changed".into(),
        ));
    }
    for (mip, output) in rendered.iter().zip(outputs) {
        unsafe { ptr::copy_nonoverlapping(mip.tiled_bytes.as_ptr(), output.bytes, output.size) };
    }
    Ok(())
}

pub(super) fn check_outputs(
    views: impl IntoIterator<Item = (u32, NeoGuestBufferRange)>,
    outputs: &[NeoGuestMipWriteRange],
    inputs: &[&[u8]],
) -> Result<(), Failure> {
    let mut host_ranges = Vec::with_capacity(MIPS);
    for ((level, mip), output) in views.into_iter().zip(outputs) {
        let start = output.bytes.addr();
        let end = start
            .checked_add(output.size)
            .ok_or_else(|| invalid("mip output overflows"))?;
        if output.reserved != 0
            || output.level != level
            || output.address != mip.address
            || output.size as u64 != mip.bytes
            || output.bytes.is_null()
            || inputs
                .iter()
                .any(|input| overlaps_output(input, output.bytes, output.size))
            || host_ranges.iter().any(|&(a, b)| start < b && a < end)
        {
            return Err(invalid(
                "depth-pyramid mip output does not match a disjoint prepared range",
            ));
        }
        host_ranges.push((start, end));
    }
    Ok(())
}

impl From<NeoGuestImageOpRequest> for Request {
    fn from(request: NeoGuestImageOpRequest) -> Self {
        Self {
            groups: request.groups,
            threads: request.threads,
            initiator: request.initiator,
            rsrc1: request.rsrc1,
            rsrc2: request.rsrc2,
            rsrc3: request.rsrc3,
            user_data: request.user_data[..8].try_into().unwrap(),
        }
    }
}
