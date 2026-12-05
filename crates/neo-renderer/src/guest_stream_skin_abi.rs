//! Checked native wave32 stream skinning.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_cull_abi::NeoGuestCullRead;
use crate::guest_image_ops_abi::NeoGuestImageOpRequest;
use crate::guest_rectangle::invalid;
use crate::{GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::{
    guest_ed26,
    guest_resources::{Access, GuestSpan},
    guest_skin::{self, Request},
    guest_terrain_skin,
};
use std::{
    ffi::{c_char, c_void},
    ptr, slice,
};

pub enum NeoGuestStreamSkinPlan {
    Stream(guest_skin::Plan),
    Ed26(guest_ed26::Plan),
    Terrain(guest_terrain_skin::Plan),
}

impl NeoGuestStreamSkinPlan {
    fn output(&self) -> std::ops::Range<u64> {
        match self {
            Self::Stream(plan) => plan.output(),
            Self::Ed26(plan) => plan.output(),
            Self::Terrain(plan) => plan.output(),
        }
    }

    fn retained_bytes(&self) -> usize {
        size_of::<Self>()
            + match self {
                Self::Stream(plan) => plan.retained_heap_bytes(),
                Self::Ed26(plan) => plan.retained_heap_bytes(),
                Self::Terrain(plan) => plan.retained_heap_bytes(),
            }
    }
}

/// # Safety
/// Inputs and checked callback remain readable. Both output slots and the error
/// storage must be independently writable. On success, the caller owns the plan.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_stream_skin(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    output_plan: *mut *mut NeoGuestStreamSkinPlan,
    output_range: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output_plan.is_null()
            || !output_plan.is_aligned()
            || output_range.is_null()
            || !output_range.is_aligned()
        {
            return Err(invalid("native stream skinning requires two output slots"));
        }
        unsafe { output_plan.write(ptr::null_mut()) };
        if request.is_null()
            || !request.is_aligned()
            || shader.is_null()
            || !shader.is_aligned()
            || !(1..=8192).contains(&shader_dwords)
        {
            return Err(invalid("invalid stream skinning launch or shader span"));
        }
        let request = unsafe { &*request };
        if request.struct_size as usize != size_of::<NeoGuestImageOpRequest>() {
            return Err(invalid("invalid stream skinning request size"));
        }
        let read = read.ok_or_else(|| invalid("native stream skinning needs a checked reader"))?;
        let launch = Request {
            groups: request.groups,
            threads: request.threads,
            initiator: request.initiator,
            rsrc: [request.rsrc1, request.rsrc2, request.rsrc3],
            user_data: request.user_data[..6].try_into().unwrap(),
        };
        let code = unsafe { slice::from_raw_parts(shader.cast::<u8>(), shader_dwords * 4) };
        let checked_read = |address, target: &mut [u8]| {
            let bytes = target.len();
            if unsafe { read(user, address, target.as_mut_ptr(), bytes) } == 1 {
                Ok(())
            } else {
                Err(format!(
                    "stream skinning lost checked guest range {address:#x}+{bytes:#x}"
                ))
            }
        };
        // The packed register profile belongs to the terrain planner, which authenticates the shader.
        let terrain = launch.rsrc == guest_terrain_skin::PACKED_RSRC
            || (launch.rsrc == guest_terrain_skin::RSRC
                && matches!(
                    code.len(),
                    guest_terrain_skin::SHADER_BYTES | guest_terrain_skin::A6CE_SHADER_BYTES
                ));
        let plan = if terrain {
            guest_terrain_skin::prepare(&launch, code, checked_read)
                .map(NeoGuestStreamSkinPlan::Terrain)
        } else if launch.rsrc == guest_ed26::RSRC {
            guest_ed26::plan(&launch, code, checked_read).map(NeoGuestStreamSkinPlan::Ed26)
        } else {
            guest_skin::plan(&launch, code, checked_read).map(NeoGuestStreamSkinPlan::Stream)
        }
        .map_err(invalid)?;
        let range = plan.output().into();
        unsafe {
            output_range.write(range);
            output_plan.write(Box::into_raw(Box::new(plan)));
        }
        Ok(())
    })
}

/// # Safety
/// A non-null plan must be live and remain owned by the caller.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_guest_stream_skin_retained_bytes(
    plan: *const NeoGuestStreamSkinPlan,
) -> usize {
    if plan.is_null() || !plan.is_aligned() {
        return 0;
    }
    unsafe { &*plan }.retained_bytes()
}

/// # Safety
/// A non-null plan must be live and exclusively owned by this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_stream_skin(plan: *mut NeoGuestStreamSkinPlan) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}

#[repr(C)]
pub struct NeoGuestTerrainSkinTextures {
    ranges: [NeoGuestBufferRange; 7],
}

#[repr(C)]
pub struct NeoGuestTerrainSkinBindings {
    count: u32,
    reserved: u32,
    textures: NeoGuestTerrainSkinTextures,
}

unsafe fn terrain_bindings(
    plan: *const NeoGuestStreamSkinPlan,
    output: *mut u8,
    output_bytes: usize,
) -> Result<NeoGuestTerrainSkinBindings, i32> {
    if plan.is_null()
        || !plan.is_aligned()
        || host_overlap(
            output,
            output_bytes,
            plan.cast(),
            size_of::<NeoGuestStreamSkinPlan>(),
        )
    {
        return Err(INVALID_ARGUMENT);
    }
    let NeoGuestStreamSkinPlan::Terrain(plan) = (unsafe { &*plan }) else {
        return Err(INVALID_ARGUMENT);
    };
    let mut bindings = plan.textures();
    let count = bindings.len();
    if count > 7 {
        return Err(INTERNAL_ERROR);
    }
    let ranges = std::array::from_fn(|_| {
        bindings
            .next()
            .map(Into::into)
            .unwrap_or(NeoGuestBufferRange {
                address: 0,
                bytes: 0,
            })
    });
    Ok(NeoGuestTerrainSkinBindings {
        count: count as u32,
        reserved: 0,
        textures: NeoGuestTerrainSkinTextures { ranges },
    })
}

/// # Safety
/// The plan must be live and the output must be separately writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_describe_guest_terrain_skin(
    plan: *const NeoGuestStreamSkinPlan,
    output: *mut NeoGuestTerrainSkinTextures,
) -> i32 {
    if output.is_null() || !output.is_aligned() {
        return INVALID_ARGUMENT;
    }
    let bindings = match unsafe {
        terrain_bindings(
            plan,
            output.cast(),
            size_of::<NeoGuestTerrainSkinTextures>(),
        )
    } {
        Ok(bindings) => bindings,
        Err(status) => return status,
    };
    if bindings.count != 7 {
        return INTERNAL_ERROR;
    }
    unsafe { output.write(bindings.textures) };
    crate::OK
}

/// # Safety
/// The plan must be live and the output must be separately writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_describe_guest_terrain_skin_bindings(
    plan: *const NeoGuestStreamSkinPlan,
    output: *mut NeoGuestTerrainSkinBindings,
) -> i32 {
    if output.is_null() || !output.is_aligned() {
        return INVALID_ARGUMENT;
    }
    match unsafe {
        terrain_bindings(
            plan,
            output.cast(),
            size_of::<NeoGuestTerrainSkinBindings>(),
        )
    } {
        Ok(bindings) => unsafe { output.write(bindings) },
        Err(status) => return status,
    }
    crate::OK
}

/// # Safety
/// The renderer is serialized and the plan is live. The initialized output
/// span and error storage are writable and disjoint from every other argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_stream_skin(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestStreamSkinPlan,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe { execute_skin(renderer, plan, None, output, output_bytes, error, error_cap) }
}

/// # Safety
/// The renderer is serialized, the plan and checked callback stay live, and
/// the initialized output and error storage are writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_terrain_skin(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestStreamSkinPlan,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let Some(read) = read else {
        return if host_overlap(output, output_bytes, error.cast(), error_cap) {
            INVALID_ARGUMENT
        } else {
            call(error, error_cap, || {
                Err(invalid(
                    "terrain skinning requires an ordered texture reader",
                ))
            })
        };
    };
    unsafe {
        execute_skin(
            renderer,
            plan,
            Some((read, user)),
            output,
            output_bytes,
            error,
            error_cap,
        )
    }
}

unsafe fn execute_skin(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestStreamSkinPlan,
    read_texture: Option<(NeoGuestCullRead, *mut c_void)>,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(output, output_bytes, error.cast(), error_cap) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || plan.is_null()
            || !plan.is_aligned()
            || output.is_null()
            || host_overlap(
                output,
                output_bytes,
                plan.cast(),
                size_of::<NeoGuestStreamSkinPlan>(),
            )
            || host_overlap(
                output,
                output_bytes,
                renderer.cast_const().cast(),
                size_of::<NeoRenderer>(),
            )
        {
            return Err(invalid("invalid stream skinning renderer, plan or output"));
        }
        let plan = unsafe { &*plan };
        let expected = plan.output();
        if output_bytes as u64 != expected.end - expected.start {
            return Err(invalid(
                "stream skinning needs its exact initialized write span",
            ));
        }
        let storage = GuestSpan {
            guest_va: expected.start,
            bytes: unsafe { slice::from_raw_parts(output, output_bytes) },
            access: Access::ReadOnly,
        };
        let device = unsafe { &*renderer }.platform.device();
        let result = match (plan, read_texture) {
            (NeoGuestStreamSkinPlan::Stream(plan), None) => {
                guest_skin::execute(device, plan, storage)
            }
            (NeoGuestStreamSkinPlan::Ed26(plan), None) => {
                guest_ed26::execute(device, plan, storage)
            }
            (NeoGuestStreamSkinPlan::Terrain(plan), Some((read, user))) => {
                guest_terrain_skin::execute(
                    device,
                    plan,
                    |address, target| {
                        let bytes = target.len();
                        if unsafe { read(user, address, target.as_mut_ptr(), bytes) } == 1 {
                            Ok(())
                        } else {
                            Err(format!(
                                "terrain skinning lost ordered texture {address:#x}+{bytes:#x}"
                            ))
                        }
                    },
                    storage.bytes,
                )
            }
            _ => {
                return Err(invalid(
                    "stream skinning execution requires the prepared binding type",
                ));
            }
        }
        .map_err(|message| (GPU_ERROR, message))?;
        if result.len() != output_bytes {
            return Err((
                INTERNAL_ERROR,
                "native stream skinning returned an incomplete span".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(result.as_ptr(), output, output_bytes) };
        Ok(())
    })
}
