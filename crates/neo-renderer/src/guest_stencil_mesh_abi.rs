#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
use crate::UNAVAILABLE;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::guest_stencil_mesh;
use crate::{
    Failure, INVALID_ARGUMENT, NeoGuestReadRange, NeoGuestStencilMeshRequest, NeoRenderer,
    borrow_guest_ranges, call,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use neo_amd::hw::gfx::{MeshStencilWriteMask, mesh_stencil_extent};
use std::ffi::c_char;
use std::ptr;

struct Inputs<'a> {
    request: NeoGuestStencilMeshRequest,
    gs: &'a [u32],
    ps: &'a [u32],
    snapshots: Vec<(u64, &'a [u8])>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl<'a> Inputs<'a> {
    fn validate(
        &self,
        side: Option<u32>,
        write_mask: u32,
    ) -> Result<(guest_stencil_mesh::ValidatedDraw<'a>, MeshStencilWriteMask), Failure> {
        let mask = MeshStencilWriteMask::for_point_count(self.request.point_count, write_mask)
            .map_err(|error| (INVALID_ARGUMENT, error))?;
        let draw = match side {
            Some(side) => {
                mesh_stencil_extent(self.request.point_count, mask, side)
                    .map_err(|error| (INVALID_ARGUMENT, error))?;
                guest_stencil_mesh::validate_for_side(
                    &self.request,
                    side,
                    self.gs,
                    self.ps,
                    &self.snapshots,
                )
            }
            None => guest_stencil_mesh::validate(&self.request, self.gs, self.ps, &self.snapshots),
        }?;
        Ok((draw, mask))
    }
}

unsafe fn input<'a>(
    request: *const NeoGuestStencilMeshRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
) -> Result<Inputs<'a>, Failure> {
    let invalid = |message: &str| (INVALID_ARGUMENT, message.into());
    if request.is_null() || !request.is_aligned() {
        return Err(invalid("invalid stencil mesh request"));
    }
    let size = unsafe { ptr::addr_of!((*request).struct_size).read() };
    if (size as usize) < size_of::<NeoGuestStencilMeshRequest>() {
        return Err(invalid("stencil mesh request is too small"));
    }
    if gs.is_null()
        || !gs.is_aligned()
        || gs_dwords != 536
        || ps.is_null()
        || !ps.is_aligned()
        || ps_dwords != 772
        || ranges.is_null()
        || !ranges.is_aligned()
        || !(1..=64).contains(&range_count)
    {
        return Err(invalid("invalid stencil mesh shader or resource inputs"));
    }
    Ok(Inputs {
        request: unsafe { request.read() },
        gs: unsafe { std::slice::from_raw_parts(gs, gs_dwords) },
        ps: unsafe { std::slice::from_raw_parts(ps, ps_dwords) },
        snapshots: unsafe { borrow_guest_ranges(std::slice::from_raw_parts(ranges, range_count))? },
    })
}

/// # Safety
/// All input pointers and captured ranges must be initialized and readable.
/// If supplied, the error buffer must be disjoint and writable. Uses stencil write mask 2.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_stencil_mesh(
    request: *const NeoGuestStencilMeshRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        neo_renderer_validate_guest_stencil_mesh_with_mask(
            request,
            2,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            error,
            error_cap,
        )
    }
}

/// # Safety
/// The pointer and resource requirements of the legacy stencil mesh preflight apply.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_stencil_mesh_with_mask(
    request: *const NeoGuestStencilMeshRequest,
    stencil_write_mask: u32,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        validate_stencil_mesh(
            request,
            None,
            stencil_write_mask,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            error,
            error_cap,
        )
    }
}

/// # Safety
/// The pointer and resource requirements of the legacy stencil mesh preflight apply.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_stencil_mesh_for_side(
    request: *const NeoGuestStencilMeshRequest,
    side: u32,
    stencil_write_mask: u32,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        validate_stencil_mesh(
            request,
            Some(side),
            stencil_write_mask,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            error,
            error_cap,
        )
    }
}

unsafe fn validate_stencil_mesh(
    request: *const NeoGuestStencilMeshRequest,
    side: Option<u32>,
    stencil_write_mask: u32,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let inputs = unsafe { input(request, gs, gs_dwords, ps, ps_dwords, ranges, range_count)? };
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            inputs.validate(side, stencil_write_mask).map(|_| ())
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            let _ = (inputs, side, stencil_write_mask);
            Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
        }
    })
}

/// # Safety
/// The renderer must be valid and serialized. Shader and resource pointers must be
/// readable, and the stencil and error buffers must be disjoint and writable. Uses mask 2.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_stencil_mesh(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestStencilMeshRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    guest_tiled_stencil: *mut u8,
    size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        neo_renderer_execute_guest_stencil_mesh_with_mask(
            renderer,
            request,
            2,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            guest_tiled_stencil,
            size,
            error,
            error_cap,
        )
    }
}

/// # Safety
/// The pointer, renderer, and buffer requirements of the legacy stencil mesh draw apply.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_stencil_mesh_with_mask(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestStencilMeshRequest,
    stencil_write_mask: u32,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    guest_tiled_stencil: *mut u8,
    size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        execute_stencil_mesh(
            renderer,
            request,
            None,
            stencil_write_mask,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            guest_tiled_stencil,
            size,
            error,
            error_cap,
        )
    }
}

/// # Safety
/// The pointer, renderer, and buffer requirements of the legacy stencil mesh draw apply.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_stencil_mesh_for_side(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestStencilMeshRequest,
    side: u32,
    stencil_write_mask: u32,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    guest_tiled_stencil: *mut u8,
    size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        execute_stencil_mesh(
            renderer,
            request,
            Some(side),
            stencil_write_mask,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            guest_tiled_stencil,
            size,
            error,
            error_cap,
        )
    }
}

unsafe fn execute_stencil_mesh(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestStencilMeshRequest,
    side: Option<u32>,
    stencil_write_mask: u32,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    guest_tiled_stencil: *mut u8,
    size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let inputs = unsafe { input(request, gs, gs_dwords, ps, ps_dwords, ranges, range_count)? };
        if renderer.is_null() || !renderer.is_aligned() || guest_tiled_stencil.is_null() {
            return Err((
                INVALID_ARGUMENT,
                "invalid stencil mesh renderer or S8 backing".into(),
            ));
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let (draw, mask) = inputs.validate(side, stencil_write_mask)?;
            if size != draw.profile.stencil_bytes() {
                return Err((
                    INVALID_ARGUMENT,
                    "invalid stencil mesh S8 backing size".into(),
                ));
            }
            let device = unsafe { &*renderer }.platform.device();
            let previous = unsafe { std::slice::from_raw_parts(guest_tiled_stencil, size) };
            let updated =
                guest_stencil_mesh::execute(device, &inputs.request, draw, previous, mask)?;
            if updated.len() != size {
                return Err((
                    crate::INTERNAL_ERROR,
                    "incomplete stencil mesh readback".into(),
                ));
            }
            unsafe { ptr::copy_nonoverlapping(updated.as_ptr(), guest_tiled_stencil, size) };
            Ok(())
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            let _ = (inputs, side, stencil_write_mask, size);
            Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
        }
    })
}
