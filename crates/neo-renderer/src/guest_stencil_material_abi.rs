use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_cull_abi::NeoGuestCullRead;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments};
use crate::{Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::{
    guest_stencil::StencilLayout,
    guest_stencil_material::{self, COLOR_BYTES, DEPTH_BYTES, HEIGHT, Plan, SHADER_DWORDS, WIDTH},
    guest_volume::Request,
};
use std::{
    ffi::{c_char, c_void},
    ptr, slice,
};

const SHADER_BYTES: usize = SHADER_DWORDS * size_of::<u32>();

#[repr(C)]
pub struct NeoGuestStencilMaterialViews {
    depth: NeoGuestBufferRange,
    htile: NeoGuestBufferRange,
    stencil: NeoGuestBufferRange,
    colors: [NeoGuestBufferRange; 4],
    dcc: [NeoGuestBufferRange; 4],
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestStencilMaterialPlanes {
    linear_z: *const u8,
    linear_z_bytes: usize,
    tiled_stencil: *const u8,
    tiled_stencil_bytes: usize,
    colors: [*mut u8; 4],
    color_bytes: usize,
}

unsafe fn prepare(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
) -> Result<Plan, Failure> {
    let read = read.ok_or_else(|| (INVALID_ARGUMENT, "missing material guest reader".into()))?;
    let (request, code) = unsafe { read_arguments::<SHADER_BYTES>(request, code, code_dwords)? };
    let request = Request {
        groups: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        user_data: std::array::from_fn(|index| request.user_data[index]),
    };
    guest_stencil_material::prepare(&request, &code, |address, bytes| {
        if unsafe { read(user, address, bytes.as_mut_ptr(), bytes.len()) } == 1 {
            Ok(())
        } else {
            Err(format!(
                "cannot read material input {address:#x}+{:#x}",
                bytes.len()
            ))
        }
    })
    .map_err(|message| (INVALID_ARGUMENT, message))
}

/// # Safety
/// Inputs must remain readable during the call. The output and error buffers
/// must be writable and disjoint from all inputs and one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_stencil_material(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    output: *mut NeoGuestStencilMaterialViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let overlaps = |pointer, bytes| {
        host_overlap(
            output.cast(),
            size_of::<NeoGuestStencilMaterialViews>(),
            pointer,
            bytes,
        )
    };
    if output.is_null()
        || !output.is_aligned()
        || overlaps(request.cast(), size_of::<NeoGuestImageOpRequest>())
        || overlaps(code.cast(), SHADER_BYTES)
        || overlaps(error.cast(), error_cap)
        || host_overlap(
            request.cast(),
            size_of::<NeoGuestImageOpRequest>(),
            error.cast(),
            error_cap,
        )
        || host_overlap(code.cast(), SHADER_BYTES, error.cast(), error_cap)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let plan = unsafe { prepare(request, code, code_dwords, read, user)? };
        let views = plan.views();
        let ranges = NeoGuestStencilMaterialViews {
            depth: views.depth.data.clone().into(),
            htile: views.depth.metadata.clone().unwrap_or_default().into(),
            stencil: views.stencil.data.clone().into(),
            colors: std::array::from_fn(|index| views.colors[index].data.clone().into()),
            dcc: std::array::from_fn(|index| {
                views.colors[index]
                    .metadata
                    .clone()
                    .unwrap_or_default()
                    .into()
            }),
        };
        unsafe { output.write(ranges) };
        Ok(())
    })
}

/// # Safety
/// The renderer must be live and calls serialized. Request, shader and input
/// planes stay readable. The four initialized color buffers are writable and
/// disjoint from one another, the error buffer and every input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_stencil_material(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    planes: *const NeoGuestStencilMaterialPlanes,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if renderer.is_null() || !renderer.is_aligned() || planes.is_null() || !planes.is_aligned() {
        return INVALID_ARGUMENT;
    }
    let args = unsafe { planes.read() };
    let shader = (code.cast(), SHADER_BYTES);
    let inputs = [
        (renderer.cast_const().cast(), size_of::<NeoRenderer>()),
        (request.cast(), size_of::<NeoGuestImageOpRequest>()),
        shader,
        (planes.cast(), size_of::<NeoGuestStencilMaterialPlanes>()),
        (args.linear_z, args.linear_z_bytes),
        (args.tiled_stencil, args.tiled_stencil_bytes),
    ];
    if inputs
        .iter()
        .any(|&(ptr, size)| host_overlap(ptr, size, error.cast(), error_cap))
        || args.colors.iter().enumerate().any(|(index, &color)| {
            color.is_null()
                || host_overlap(color, args.color_bytes, error.cast(), error_cap)
                || inputs
                    .iter()
                    .any(|&(ptr, size)| host_overlap(color, args.color_bytes, ptr, size))
                || args.colors[..index]
                    .iter()
                    .any(|&other| host_overlap(color, args.color_bytes, other, args.color_bytes))
        })
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let layout =
            StencilLayout::new(WIDTH, HEIGHT).map_err(|message| (INTERNAL_ERROR, message))?;
        if args.linear_z.is_null()
            || args.linear_z_bytes != DEPTH_BYTES
            || args.tiled_stencil.is_null()
            || args.tiled_stencil_bytes != layout.storage_bytes()
            || args.color_bytes != COLOR_BYTES
        {
            return Err((
                INVALID_ARGUMENT,
                "invalid material resolve plane backing".into(),
            ));
        }
        let plan = unsafe { prepare(request, code, code_dwords, read, user)? };
        let depth = unsafe { slice::from_raw_parts(args.linear_z, DEPTH_BYTES) };
        let stencil =
            unsafe { slice::from_raw_parts(args.tiled_stencil, args.tiled_stencil_bytes) };
        let stencil = layout
            .read_guest(stencil)
            .map_err(|message| (INVALID_ARGUMENT, message))?;
        let colors = args
            .colors
            .map(|color| unsafe { slice::from_raw_parts(color, COLOR_BYTES) });
        let device = unsafe { &*renderer }.platform.device();
        let result = guest_stencil_material::execute(device, &plan, depth, &stencil, colors)
            .map_err(|message| (GPU_ERROR, message))?;
        if result.iter().any(|color| color.len() != COLOR_BYTES) {
            return Err((
                INTERNAL_ERROR,
                "unexpected material writeback extent".into(),
            ));
        }
        for (bytes, destination) in result.iter().zip(args.colors) {
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), destination, COLOR_BYTES) };
        }
        Ok(())
    })
}
