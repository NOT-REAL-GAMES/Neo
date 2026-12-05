use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments};
use crate::{Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::{
    guest_cull,
    guest_cull_plan::{self, Capture, CullPlan, Request},
};
use std::{
    ffi::{c_char, c_void},
    ptr,
};

pub type NeoGuestCullRead =
    unsafe extern "C" fn(userdata: *mut c_void, address: u64, output: *mut u8, size: usize) -> i32;

pub struct NeoGuestCullPlan(CullPlan);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestCullViews {
    pub counts: NeoGuestBufferRange,
    pub list: NeoGuestBufferRange,
}

fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

fn captured_range(capture: &Capture) -> NeoGuestBufferRange {
    NeoGuestBufferRange {
        address: capture.guest_va(),
        bytes: capture.bytes().len() as u64,
    }
}

impl NeoGuestCullPlan {
    fn views(&self) -> NeoGuestCullViews {
        NeoGuestCullViews {
            counts: captured_range(self.0.counts().before()),
            list: captured_range(self.0.list().before()),
        }
    }
}

/// # Safety
/// The request and code must be readable. The callback must synchronously fill each complete
/// range from ordered guest memory and must not unwind. Output handles, views and error storage
/// are valid writable and disjoint spans for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_cull(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    out_plan: *mut *mut NeoGuestCullPlan,
    out_views: *mut NeoGuestCullViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if out_plan.is_null()
            || !out_plan.is_aligned()
            || out_views.is_null()
            || !out_views.is_aligned()
        {
            return Err(invalid("invalid cull plan or views output"));
        }
        let read = read.ok_or_else(|| invalid("cull requires an ordered guest reader"))?;
        let clustered = code_dwords == guest_cull_plan::C5B4_SHADER_BYTES / size_of::<u32>();
        let cluster_planes =
            code_dwords == guest_cull_plan::CLUSTER_PLANE_SHADER_BYTES / size_of::<u32>();
        let static_planes =
            code_dwords == guest_cull_plan::STATIC_PLANE_SHADER_BYTES / size_of::<u32>();
        let (request, shader) = if clustered {
            unsafe {
                read_arguments::<{ guest_cull_plan::C5B4_SHADER_BYTES }>(request, code, code_dwords)
            }
            .map(|(request, shader)| (request, shader.to_vec()))?
        } else if cluster_planes {
            unsafe {
                read_arguments::<{ guest_cull_plan::CLUSTER_PLANE_SHADER_BYTES }>(
                    request,
                    code,
                    code_dwords,
                )
            }
            .map(|(request, shader)| (request, shader.to_vec()))?
        } else if static_planes {
            unsafe {
                read_arguments::<{ guest_cull_plan::STATIC_PLANE_SHADER_BYTES }>(
                    request,
                    code,
                    code_dwords,
                )
            }
            .map(|(request, shader)| (request, shader.to_vec()))?
        } else {
            unsafe {
                read_arguments::<{ guest_cull_plan::SHADER_BYTES }>(request, code, code_dwords)
            }
            .map(|(request, shader)| (request, shader.to_vec()))?
        };
        let extra_user_data = [request.user_data[6], request.user_data[7]];
        let request = Request {
            groups: request.groups,
            threads: request.threads,
            initiator: request.initiator,
            rsrc: [request.rsrc1, request.rsrc2, request.rsrc3],
            user_data: request.user_data[..6].try_into().unwrap(),
        };
        let capture = |address, output: &mut [u8]| {
            let status = unsafe { read(userdata, address, output.as_mut_ptr(), output.len()) };
            if status == 1 {
                Ok(())
            } else {
                Err("ordered guest read was rejected".into())
            }
        };
        let plan = if clustered {
            guest_cull_plan::plan_c5b4(&request, extra_user_data, &shader, capture)
        } else if cluster_planes {
            guest_cull_plan::plan_cluster_planes(&request, extra_user_data, &shader, capture)
        } else if static_planes {
            guest_cull_plan::plan_static_planes(&request, &shader, capture)
        } else {
            guest_cull_plan::plan_b266(&request, &shader, capture)
        }
        .map_err(invalid)?;
        let plan = Box::new(NeoGuestCullPlan(plan));
        unsafe {
            out_views.write(plan.views());
            out_plan.write(Box::into_raw(plan));
        }
        Ok(())
    })
}

fn valid_outputs(
    counts: *mut u8,
    counts_size: usize,
    list: *mut u8,
    list_size: usize,
    views: NeoGuestCullViews,
) -> bool {
    let Some(counts_end) = counts.addr().checked_add(counts_size) else {
        return false;
    };
    let Some(list_end) = list.addr().checked_add(list_size) else {
        return false;
    };
    !counts.is_null()
        && counts_size as u64 == views.counts.bytes
        && !list.is_null()
        && list_size as u64 == views.list.bytes
        && (counts_end <= list.addr() || list_end <= counts.addr())
}

/// # Safety
/// The renderer and plan handles must be valid throughout the call and use must be serialized.
/// Output planes must be writable for their exact prepared sizes and disjoint from each other,
/// both handles and the error buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_cull(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestCullPlan,
    counts: *mut u8,
    counts_size: usize,
    list: *mut u8,
    list_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || plan.is_null() || !plan.is_aligned() {
            return Err(invalid("invalid cull renderer or prepared plan handle"));
        }
        let plan = unsafe { &*plan };
        let views = plan.views();
        if !valid_outputs(counts, counts_size, list, list_size, views) {
            return Err(invalid("cull outputs need exact disjoint prepared buffers"));
        }
        let device = unsafe { &*renderer }.platform.device();
        let context = device.context().map_err(|message| (GPU_ERROR, message))?;
        let output = guest_cull::execute(device, &context, &plan.0)
            .map_err(|message| (GPU_ERROR, message))?;
        if output.counts.guest_va != views.counts.address
            || output.counts.bytes.len() != counts_size
            || output.list.guest_va != views.list.address
            || output.list.bytes.len() != list_size
        {
            return Err((
                INTERNAL_ERROR,
                "cull readback differs from its prepared ranges".into(),
            ));
        }
        unsafe {
            ptr::copy_nonoverlapping(output.counts.bytes.as_ptr(), counts, counts_size);
            ptr::copy_nonoverlapping(output.list.bytes.as_ptr(), list, list_size);
        }
        Ok(())
    })
}

/// # Safety
/// A nonnull handle must have been returned by prepare and must be freed exactly once after
/// all execution calls using it have returned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_free_guest_cull(plan: *mut NeoGuestCullPlan) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn count_read(userdata: *mut c_void, _: u64, _: *mut u8, _: usize) -> i32 {
        unsafe { *userdata.cast::<usize>() += 1 };
        0
    }

    #[test]
    fn unknown_code_never_reads_or_exports_a_plan() {
        let code = [0u32; guest_cull_plan::SHADER_BYTES / 4];
        let request = NeoGuestImageOpRequest {
            struct_size: size_of::<NeoGuestImageOpRequest>() as u32,
            groups: [1, 1, 1],
            threads: guest_cull_plan::THREADS,
            initiator: guest_cull_plan::INITIATOR,
            rsrc1: guest_cull_plan::RSRC[0],
            rsrc2: guest_cull_plan::RSRC[1],
            rsrc3: guest_cull_plan::RSRC[2],
            user_data: [0; 12],
        };
        let mut plan = ptr::null_mut();
        let mut views = NeoGuestCullViews::default();
        let mut calls = 0usize;
        let result = unsafe {
            neo_renderer_prepare_guest_cull(
                &request,
                code.as_ptr(),
                code.len(),
                Some(count_read),
                (&raw mut calls).cast(),
                &mut plan,
                &mut views,
                ptr::null_mut(),
                0,
            )
        };
        assert_eq!(result, INVALID_ARGUMENT);
        assert_eq!(calls, 0);
        assert!(plan.is_null());
        assert_eq!(views, NeoGuestCullViews::default());
    }

    #[test]
    fn output_views_require_complete_disjoint_host_buffers() {
        let views = NeoGuestCullViews {
            counts: NeoGuestBufferRange {
                address: 0x2000,
                bytes: 32,
            },
            list: NeoGuestBufferRange {
                address: 0x3000,
                bytes: 16,
            },
        };
        let mut host = [0u8; 48];
        let counts = host.as_mut_ptr();
        assert!(valid_outputs(
            counts,
            32,
            counts.wrapping_add(32),
            16,
            views
        ));
        assert!(!valid_outputs(
            counts,
            31,
            counts.wrapping_add(32),
            16,
            views
        ));
        assert!(!valid_outputs(
            counts,
            32,
            counts.wrapping_add(31),
            16,
            views
        ));
    }
}
