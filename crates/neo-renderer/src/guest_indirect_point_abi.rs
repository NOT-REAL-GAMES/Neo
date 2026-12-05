use crate::guest_cull_abi::NeoGuestCullRead;
use crate::{Failure, GPU_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::{gfx, guest_indirect_point, guest_stencil::StencilLayout};
use std::{
    ffi::{c_char, c_void},
    mem::size_of,
    ptr, slice,
};

#[repr(C)]
pub struct NeoGuestIndirectPointRequest {
    struct_size: u32,
    reserved: u32,
    arguments_guest_va: u64,
    list_guest_va: u64,
    list_bytes: u64,
    gs_user_data: [u32; 11],
    ps_user_data: [u32; 2],
}

fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

#[repr(C)]
pub struct NeoGuestIndirectPointDraw {
    request: *const NeoGuestIndirectPointRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
}

impl NeoGuestIndirectPointDraw {
    unsafe fn plan(&self) -> Result<guest_indirect_point::Plan, Failure> {
        if self.request.is_null()
            || !self.request.is_aligned()
            || self.gs.is_null()
            || !self.gs.is_aligned()
            || !(1..=1024).contains(&self.gs_dwords)
            || self.ps.is_null()
            || !self.ps.is_aligned()
            || !(1..=1024).contains(&self.ps_dwords)
        {
            return Err(invalid("invalid indirect point request or shaders"));
        }
        let request = unsafe { &*self.request };
        if request.struct_size as usize != size_of::<NeoGuestIndirectPointRequest>() {
            return Err(invalid("unrecognized indirect point request layout"));
        }
        let stencil_reference = u8::try_from(request.reserved)
            .map_err(|_| invalid("indirect point stencil reference exceeds one byte"))?;
        let read = self
            .read
            .ok_or_else(|| invalid("indirect point draw needs an ordered reader"))?;
        let list_end = request
            .list_guest_va
            .checked_add(request.list_bytes)
            .ok_or_else(|| invalid("indirect point published list range overflows"))?;
        let request = guest_indirect_point::Request {
            arguments_guest_va: request.arguments_guest_va,
            published_list: request.list_guest_va..list_end,
            gs_user_data: request.gs_user_data,
            ps_user_data: request.ps_user_data,
        };
        let gs = unsafe { slice::from_raw_parts(self.gs, self.gs_dwords) };
        let ps = unsafe { slice::from_raw_parts(self.ps, self.ps_dwords) };
        guest_indirect_point::plan_with_stencil_reference(
            &request,
            gs,
            ps,
            stencil_reference,
            |address, output| {
                let status =
                    unsafe { read(self.userdata, address, output.as_mut_ptr(), output.len()) };
                if status == 1 {
                    Ok(())
                } else {
                    Err("ordered guest read was rejected".into())
                }
            },
        )
        .map_err(invalid)
    }
}

/// # Safety
/// The renderer and request must be valid and the shader arrays readable. The callback must
/// synchronously fill complete ranges from one ordered guest state and must not unwind. Both
/// attachments must be valid, writable spans disjoint from each other, the inputs and `error`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_indirect_point(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestIndirectPointRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    linear_z: *mut u8,
    linear_z_bytes: usize,
    tiled_stencil: *mut u8,
    tiled_stencil_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let draws = [NeoGuestIndirectPointDraw {
            request,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            read,
            userdata,
        }];
        let mut failed = 0;
        unsafe {
            execute_batch(
                renderer,
                &draws,
                linear_z,
                linear_z_bytes,
                tiled_stencil,
                tiled_stencil_bytes,
                &mut failed,
            )
        }
    })
}

/// # Safety
/// Draws are consecutive and reference disjoint immutable guest data. Both
/// attachments and the failure index must be writable, disjoint from the array,
/// its inputs and `error`. Callbacks are synchronous and must not unwind.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_indirect_point_batch(
    renderer: *mut NeoRenderer,
    draws: *const NeoGuestIndirectPointDraw,
    draw_count: usize,
    linear_z: *mut u8,
    linear_z_bytes: usize,
    tiled_stencil: *mut u8,
    tiled_stencil_bytes: usize,
    failed_draw: *mut usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if draws.is_null()
            || !draws.is_aligned()
            || !(1..=4096).contains(&draw_count)
            || failed_draw.is_null()
            || !failed_draw.is_aligned()
        {
            return Err(invalid("invalid batch of indirect point draws"));
        }
        let draws = unsafe { slice::from_raw_parts(draws, draw_count) };
        unsafe {
            execute_batch(
                renderer,
                draws,
                linear_z,
                linear_z_bytes,
                tiled_stencil,
                tiled_stencil_bytes,
                &mut *failed_draw,
            )
        }
    })
}

unsafe fn execute_batch(
    renderer: *mut NeoRenderer,
    draws: &[NeoGuestIndirectPointDraw],
    linear_z: *mut u8,
    linear_z_bytes: usize,
    tiled_stencil: *mut u8,
    tiled_stencil_bytes: usize,
    failed_draw: &mut usize,
) -> Result<(), Failure> {
    *failed_draw = 0;
    if renderer.is_null() || !renderer.is_aligned() {
        return Err(invalid("invalid renderer for indirect point draws"));
    }
    let [width, height] = gfx::DEPTH_STENCIL_EXTENT;
    let stencil_layout = StencilLayout::new(width, height).map_err(invalid)?;
    let z_end = linear_z.addr().checked_add(linear_z_bytes);
    let s8_end = tiled_stencil.addr().checked_add(tiled_stencil_bytes);
    if linear_z.is_null()
        || tiled_stencil.is_null()
        || linear_z_bytes != gfx::DEPTH_STENCIL_PIXELS * size_of::<u32>()
        || tiled_stencil_bytes != stencil_layout.storage_bytes()
        || !matches!((z_end, s8_end), (Some(z), Some(s8)) if z <= tiled_stencil.addr() || s8 <= linear_z.addr())
    {
        return Err(invalid(
            "indirect point needs complete disjoint depth and stencil planes",
        ));
    }

    let first_plan = unsafe { draws[0].plan() }?;
    let depth = unsafe { slice::from_raw_parts(linear_z, linear_z_bytes) };
    let mut stencil = unsafe { slice::from_raw_parts(tiled_stencil, tiled_stencil_bytes) }.to_vec();
    let logical_stencil = stencil_layout.read_guest(&stencil).map_err(invalid)?;
    let device = unsafe { &*renderer }.platform.device();
    let gpu_error = |message| (GPU_ERROR, message);
    let context = device.context().map_err(gpu_error)?;
    let mut attachments =
        gfx::NativeDepthStencil::upload(device, depth, &logical_stencil).map_err(gpu_error)?;
    guest_indirect_point::execute(device, &context, &first_plan, &attachments)
        .map_err(gpu_error)?;
    for (index, draw) in draws.iter().enumerate().skip(1) {
        *failed_draw = index;
        let plan = unsafe { draw.plan() }?;
        guest_indirect_point::execute(device, &context, &plan, &attachments).map_err(gpu_error)?;
    }
    let output = attachments.readback().map_err(gpu_error)?;
    stencil_layout
        .write_guest(&output.s8, &mut stencil)
        .map_err(gpu_error)?;
    unsafe {
        ptr::copy_nonoverlapping(output.z32.as_ptr(), linear_z, linear_z_bytes);
        ptr::copy_nonoverlapping(stencil.as_ptr(), tiled_stencil, tiled_stencil_bytes);
    }
    Ok(())
}
