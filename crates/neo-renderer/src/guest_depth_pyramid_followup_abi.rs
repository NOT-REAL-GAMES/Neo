use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_depth_pyramid_abi::{check_outputs, publish_mips};
use crate::guest_downsample_abi::NeoGuestMipWriteRange;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments, read_span};
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestReadRange, NeoRenderer, call,
};
use neo_amd::hw::{
    guest_depth_pyramid::{self, FollowupViews, MipView, Request},
    guest_resources::{Access, GuestSpan},
};
use std::{ffi::c_char, slice};

const OUTPUTS: usize = 4;

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct NeoGuestDepthPyramidMip {
    level: u32,
    reserved: u32,
    data: NeoGuestBufferRange,
}

impl From<MipView> for NeoGuestDepthPyramidMip {
    fn from(mip: MipView) -> Self {
        Self {
            level: mip.level,
            reserved: 0,
            data: mip.data.into(),
        }
    }
}

#[repr(C)]
pub struct NeoGuestDepthPyramidFollowupViews {
    allocation: NeoGuestBufferRange,
    source: NeoGuestDepthPyramidMip,
    output_count: u32,
    reserved: u32,
    outputs: [NeoGuestDepthPyramidMip; OUTPUTS],
}

impl TryFrom<FollowupViews> for NeoGuestDepthPyramidFollowupViews {
    type Error = Failure;

    fn try_from(views: FollowupViews) -> Result<Self, Self::Error> {
        let count = views.mips.len();
        if count == 0 || count > OUTPUTS {
            return Err((
                INTERNAL_ERROR,
                "invalid depth-pyramid follow-up mip count".into(),
            ));
        }
        let mut outputs = [NeoGuestDepthPyramidMip::default(); OUTPUTS];
        for (output, mip) in outputs.iter_mut().zip(views.mips) {
            *output = mip.into();
        }
        Ok(Self {
            allocation: views.allocation.into(),
            source: views.source.into(),
            output_count: count as u32,
            reserved: 0,
            outputs,
        })
    }
}

fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

unsafe fn read_program(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
) -> Result<(Request, Vec<u8>), Failure> {
    unsafe {
        match code_dwords {
            100 => read_arguments::<400>(request, code, code_dwords)
                .map(|(request, words)| (request.into(), words.to_vec())),
            68 => read_arguments::<272>(request, code, code_dwords)
                .map(|(request, words)| (request.into(), words.to_vec())),
            _ => Err(invalid("unknown depth-pyramid follow-up shader length")),
        }
    }
}

/// # Safety
/// The request, shader and SRT must remain readable. Views and error storage must be
/// writable and disjoint from each other and all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_depth_pyramid_followup(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    local_srt: *const NeoGuestReadRange,
    output: *mut NeoGuestDepthPyramidFollowupViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err(invalid("missing depth-pyramid follow-up views"));
        }
        let (request, shader) = unsafe { read_program(request, code, code_dwords) }?;
        let local_srt = unsafe { read_span(local_srt, 0xb0) }?;
        let views = guest_depth_pyramid::validate_followup(&request, &shader, local_srt)
            .map_err(invalid)?
            .try_into()?;
        unsafe { output.write(views) };
        Ok(())
    })
}

/// # Safety
/// The renderer is valid and use serialized. Inputs remain readable. Outputs must be
/// initialized, writable and disjoint from each other, inputs and error storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_depth_pyramid_followup(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    local_srt: *const NeoGuestReadRange,
    source_tiled: *const NeoGuestReadRange,
    outputs: *const NeoGuestMipWriteRange,
    output_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || outputs.is_null()
            || !outputs.is_aligned()
            || !(1..=OUTPUTS).contains(&output_count)
        {
            return Err(invalid("invalid depth-pyramid follow-up output array"));
        }
        let (request, shader) = unsafe { read_program(request, code, code_dwords) }?;
        let local_srt = unsafe { read_span(local_srt, 0xb0) }?;
        let views: NeoGuestDepthPyramidFollowupViews =
            guest_depth_pyramid::validate_followup(&request, &shader, local_srt)
                .map_err(invalid)?
                .try_into()?;
        if output_count != views.output_count as usize {
            return Err(invalid(
                "depth-pyramid follow-up mip count differs from preflight",
            ));
        }
        let source = unsafe { read_span(source_tiled, views.source.data.bytes as usize) }?;
        let outputs = unsafe { slice::from_raw_parts(outputs, output_count) };
        check_outputs(
            views.outputs[..output_count]
                .iter()
                .map(|mip| (mip.level, mip.data)),
            outputs,
            &[source.bytes, local_srt.bytes],
        )?;
        let before = outputs
            .iter()
            .map(|output| GuestSpan {
                guest_va: output.address,
                bytes: unsafe { slice::from_raw_parts(output.bytes.cast_const(), output.size) },
                access: Access::ReadOnly,
            })
            .collect::<Vec<_>>();
        let device = unsafe { &*renderer }.platform.device();
        let rendered = guest_depth_pyramid::execute_followup(
            device, &request, &shader, local_srt, source, &before,
        )
        .map_err(|error| (GPU_ERROR, error))?;
        drop(before);
        unsafe { publish_mips(&rendered, outputs) }
    })
}
