//! Versioned C ABI for the experimental native AMD renderer.

use std::ffi::{CStr, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

const ABI_VERSION: u32 = 3;
const WIDTH: u32 = 64;
const HEIGHT: u32 = 64;
const FRAME_BYTES: usize = (WIDTH * HEIGHT * 4) as usize;
const GUEST_COMPUTE_CODE_DWORDS: usize = 14;
const GUEST_DRAW_GS_DWORDS: usize = 100;
const GUEST_DRAW_PS_DWORDS: usize = 12;
const GUEST_DRAW_VERTEX_BYTES: usize = 112;
const GUEST_DRAW_MAX_DIMENSION: u32 = 4096;
const GUEST_RECTANGLE_DISABLE_BACKFACE_CULL: u32 = 1;

const OK: i32 = 0;
const INVALID_ARGUMENT: i32 = 1;
const UNAVAILABLE: i32 = 2;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const GPU_ERROR: i32 = 3;
const INTERNAL_ERROR: i32 = 4;

type Failure = (i32, String);

#[repr(C)]
pub struct NeoRendererConfig {
    pub struct_size: u32,
    pub abi_version: u32,
    pub render_node: *const c_char,
}

#[repr(C)]
pub struct NeoGuestComputeRequest {
    pub struct_size: u32,
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub output_guest_va: u64,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestDrawRequest {
    pub struct_size: u32,
    pub width: u32,
    pub height: u32,
    pub gs_rsrc1: u32,
    pub gs_rsrc2: u32,
    pub ps_rsrc1: u32,
    pub ps_rsrc2: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestRectangleRequest {
    pub struct_size: u32,
    pub width: u32,
    pub height: u32,
    pub gs_rsrc1: u32,
    pub gs_rsrc2: u32,
    pub ps_rsrc1: u32,
    pub ps_rsrc2: u32,
    pub reserved: u32,
    pub gs_descriptors: u64,
    pub gs_metadata: u64,
    pub ps_root: u64,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestCompositeRequest {
    pub struct_size: u32,
    pub width: u32,
    pub height: u32,
    pub gs_rsrc1: u32,
    pub gs_rsrc2: u32,
    pub ps_rsrc1: u32,
    pub ps_rsrc2: u32,
    pub reserved: u32,
    pub gs_descriptors: u64,
    pub gs_metadata: u64,
    pub gs_root: u64,
    pub ps_root: u64,
    pub texture_guest_va: u64,
    pub texture_width: u32,
    pub texture_height: u32,
}

#[repr(C)]
pub struct NeoGuestReadRange {
    pub address: u64,
    pub bytes: *const u8,
    pub size: usize,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestIndexedRequest {
    pub struct_size: u32,
    pub width: u32,
    pub height: u32,
    pub index_count: u32,
    pub max_index_count: u32,
    pub gs_rsrc1: u32,
    pub gs_rsrc2: u32,
    pub ps_rsrc1: u32,
    pub ps_rsrc2: u32,
    pub reserved: u32,
    pub indices: u64,
    pub gs_constants_root: u64,
    pub gs_descriptors: u64,
    pub gs_metadata: u64,
}

#[repr(C)]
pub struct NeoGuestIndexedTextureInputs {
    pub struct_size: u32,
    pub sampler_index: u32,
    pub ps_global: u64,
    pub texture: NeoGuestReadRange,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestStencilMeshRequest {
    pub struct_size: u32,
    pub point_count: u32,
    pub gs_rsrc1: u32,
    pub gs_rsrc2: u32,
    pub ps_rsrc1: u32,
    pub ps_rsrc2: u32,
    pub srt: u64,
    pub packed_vertex_stream: u64,
    pub packed_vertex_bytes: u64,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestMeshColorRequest {
    pub mesh: NeoGuestStencilMeshRequest,
    pub ps_global: u64,
}

#[repr(C)]
pub struct NeoGuestMeshColorTexture {
    pub slot: u32,
    pub kind: u32,
    pub source: NeoGuestReadRange,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestMrtRequest {
    pub struct_size: u32,
    pub reserved: u32,
    pub ps_global: u64,
    pub ps_srt: u64,
}

#[repr(C)]
pub struct NeoGuestMrtTexture {
    pub slot: u32,
    pub reserved: u32,
    pub source: NeoGuestReadRange,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestStripRequest {
    pub struct_size: u32,
    pub width: u32,
    pub height: u32,
    pub gs_rsrc1: u32,
    pub gs_rsrc2: u32,
    pub ps_rsrc1: u32,
    pub ps_rsrc2: u32,
    pub reserved: u32,
    pub srt: u64,
    pub gs_descriptors: u64,
    pub gs_metadata: u64,
}

#[repr(C)]
pub struct NeoGuestStripTexture {
    pub kind: u32,
    pub width: u32,
    pub height: u32,
    pub reserved: u32,
    pub address: u64,
    pub bytes: *const u8,
    pub size: usize,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestLutRequest {
    pub struct_size: u32,
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub user_data: [u32; 4],
}

#[repr(C)]
pub struct NeoGuestLutInputs {
    pub struct_size: u32,
    pub input_packed: u32,
    pub srt: NeoGuestReadRange,
    pub constants: [NeoGuestReadRange; 2],
    pub input_image: NeoGuestReadRange,
    pub output_before: NeoGuestReadRange,
}

#[repr(C)]
pub struct NeoGuestCurveInputs {
    pub struct_size: u32,
    pub reserved: u32,
    pub srt: NeoGuestReadRange,
    pub coefficients: NeoGuestReadRange,
    pub constants: NeoGuestReadRange,
    pub output_before: NeoGuestReadRange,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestDccInitRequest {
    pub struct_size: u32,
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub user_data: [u32; 8],
}

pub struct NeoRenderer {
    platform: platform::Renderer,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_alpha8_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_navigation_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_alpha_rectangle_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_atlas_copy_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_atlas_stamp_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_worklist_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_tile_list_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_tile_list_clear_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_tile_list_color_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_tile_list_setup_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_visibility_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_block_copy_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_block_encode_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_blur;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_blur_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_buffer_ops_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_composite;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_curve_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_cull_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_bvh_bounds_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_indirect_point_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_world_mrt_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_direct_skin_point_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_depth_atlas_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_depth_atlas_table_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_offscreen_fp16_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_fp16_reduce_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_scene_light_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_scene_volume_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_scene_indirect_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_mesh_prepare_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_stream_skin_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_color_atlas_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_dcc_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_depth_rectangle_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_depth_pyramid_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_depth_pyramid_followup_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_projected_visibility_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_downsample_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_draw;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_image_ops_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_multi_image_clear_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_volume_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_reciprocal_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_indexed;
mod guest_indexed_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(
    dead_code,
    reason = "native image bindings await the live descriptor capture"
)]
mod guest_indexed_image_load;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_indexed_textured;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_indexed_textured_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_indexed_vanity_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_lut_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_material;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_material_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_mesh_color;
mod guest_mesh_color_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_mrt;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_mrt_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_procedural_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_raw_color_clear_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_rgb10_clear_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_rectangle;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_stencil_filter_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_stencil_material_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_stencil_mesh;
mod guest_stencil_mesh_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod guest_strip;
mod guest_strip_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "linux.rs"]
mod platform;

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
mod platform {
    use super::{Failure, NeoGuestComputeRequest, NeoGuestDrawRequest, UNAVAILABLE};

    pub struct Renderer;

    impl Renderer {
        pub fn open(_: Option<&str>) -> Result<Self, Failure> {
            Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
        }

        pub fn smoke(&self) -> Result<Vec<u8>, Failure> {
            Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
        }

        pub fn execute_guest_compute(
            &self,
            _: &NeoGuestComputeRequest,
            _: &[u32],
            _: usize,
        ) -> Result<Vec<u32>, Failure> {
            Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
        }

        pub fn execute_guest_draw(
            &self,
            _: &NeoGuestDrawRequest,
            _: &[u32],
            _: &[u32],
            _: &[u8],
            _: &mut [u8],
        ) -> Result<Option<Vec<u8>>, Failure> {
            Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
        }
    }
}

fn call(
    error: *mut c_char,
    error_cap: usize,
    operation: impl FnOnce() -> Result<(), Failure>,
) -> i32 {
    if error.is_null() && error_cap != 0 {
        return INVALID_ARGUMENT;
    }
    if error_cap != 0 {
        // The caller owns this writable region for the duration of the call.
        unsafe { error.write(0) };
    }
    let (code, message) = match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(Ok(())) => return OK,
        Ok(Err(failure)) => failure,
        Err(_) => (INTERNAL_ERROR, "Neo renderer panicked".into()),
    };
    if error_cap != 0 {
        let size = message.len().min(error_cap - 1);
        // The owned message cannot overlap the caller's error buffer.
        unsafe {
            ptr::copy_nonoverlapping(message.as_ptr(), error.cast(), size);
            error.add(size).write(0);
        }
    }
    code
}

#[unsafe(no_mangle)]
pub extern "C" fn neo_renderer_abi_version() -> u32 {
    ABI_VERSION
}

/// Lets draws into caller images that are whole pages return while the GPU still runs them, so
/// the caller can prepare its next draw meanwhile. A caller that enables this must call
/// `neo_renderer_settle` before its own code reads, writes, frees or reuses any image or
/// sampled image it passed to a draw; calls into this library settle by themselves where they
/// need to. Off by default.
///
/// # Safety
/// `renderer` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_set_deferred_draws(
    renderer: *const NeoRenderer,
    enabled: u32,
) -> i32 {
    if renderer.is_null() || !renderer.is_aligned() {
        return INVALID_ARGUMENT;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let platform = &unsafe { &*renderer }.platform;
        if enabled == 0 {
            // Later draws wait for themselves; the ones in flight still need a settle.
            platform.set_deferred_draws(false);
        } else {
            platform.set_deferred_draws(true);
        }
    }
    OK
}

/// Waits for every draw that returned early and reports the first failure among them since
/// the previous call. After it returns, the caller's images hold what the draws produced.
///
/// # Safety
/// `renderer` must be a live handle. If supplied, the error buffer must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_settle(
    renderer: *const NeoRenderer,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() {
            return Err((INVALID_ARGUMENT, "invalid renderer".into()));
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            unsafe { &*renderer }.platform.settle()
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
    })
}

/// Sets the frame ID attached to subsequent native trace events. Zero means no frame.
/// This is diagnostic metadata only; it does not affect scheduling or submission.
#[unsafe(no_mangle)]
pub extern "C" fn neo_renderer_set_trace_frame(frame_id: u64) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        neo_amd::hw::trace::set_frame(frame_id);
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = frame_id;
    }
}

/// # Safety
///
/// `config` must be readable for the size it advertises. Any render node string it supplies must
/// be readable up to its NUL terminator. `out` and `error` must be writable through the call and
/// must not overlap the inputs or each other. A zero-capacity error buffer may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_open(
    config: *const NeoRendererConfig,
    out: *mut *mut NeoRenderer,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let writable_out = !out.is_null() && out.is_aligned();
    if writable_out {
        unsafe { out.write(ptr::null_mut()) };
    }
    call(error, error_cap, || {
        if !writable_out || config.is_null() || !config.is_aligned() {
            return Err((
                INVALID_ARGUMENT,
                "invalid renderer config or output pointer".into(),
            ));
        }
        let struct_size = unsafe { ptr::addr_of!((*config).struct_size).read() };
        if (struct_size as usize) < size_of::<NeoRendererConfig>() {
            return Err((INVALID_ARGUMENT, "renderer config is too small".into()));
        }
        let config = unsafe { &*config };
        if config.abi_version != ABI_VERSION {
            return Err((
                INVALID_ARGUMENT,
                format!(
                    "renderer ABI {} requested, expected {ABI_VERSION}",
                    config.abi_version
                ),
            ));
        }
        let requested = if config.render_node.is_null() {
            None
        } else {
            let path = unsafe { CStr::from_ptr(config.render_node) };
            let path = path
                .to_str()
                .map_err(|_| (INVALID_ARGUMENT, "render node path must be UTF-8".into()))?;
            (!path.is_empty()).then_some(path)
        };
        let platform = platform::Renderer::open(requested)?;
        unsafe { out.write(Box::into_raw(Box::new(NeoRenderer { platform }))) };
        Ok(())
    })
}

/// # Safety
///
/// A non-null renderer must be a live handle from `neo_renderer_open`. No other call may use
/// that handle concurrently or after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_close(renderer: *mut NeoRenderer) {
    if !renderer.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(renderer));
        }));
    }
}

/// # Safety
///
/// `renderer` must be a live handle from `neo_renderer_open`, with calls serialized. The frame
/// and error buffers must be writable for their capacities and disjoint from the handle and each
/// other. A zero-capacity error buffer may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_smoke(
    renderer: *mut NeoRenderer,
    rgba8: *mut u8,
    rgba8_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() {
            return Err((INVALID_ARGUMENT, "invalid renderer handle".into()));
        }
        if rgba8.is_null() || rgba8_size < FRAME_BYTES {
            return Err((
                INVALID_ARGUMENT,
                format!("diagnostic frame needs {FRAME_BYTES} writable RGBA8 bytes"),
            ));
        }
        let renderer = unsafe { &*renderer };
        let frame = renderer.platform.smoke()?;
        // Limit the write to exactly one frame, even if the caller supplied more space.
        let destination = unsafe { std::slice::from_raw_parts_mut(rgba8, FRAME_BYTES) };
        destination.copy_from_slice(&frame);
        Ok(())
    })
}

/// # Safety
///
/// `renderer` must be a live handle from `neo_renderer_open`, with calls serialized. The request
/// must be readable for the size it advertises, and `code` must be initialized for `code_dwords`
/// words. Both inputs must remain stable while read. `output` and `error` must be writable for
/// their capacities. All buffers must be disjoint from one another and from the handle.
/// The error buffer may be null at zero capacity.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_compute(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestComputeRequest,
    code: *const u32,
    code_dwords: usize,
    output: *mut u32,
    output_dwords: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if request.is_null() || !request.is_aligned() {
            return Err((
                INVALID_ARGUMENT,
                "invalid guest compute request pointer".into(),
            ));
        }
        let struct_size = unsafe { ptr::addr_of!((*request).struct_size).read() };
        if (struct_size as usize) < size_of::<NeoGuestComputeRequest>() {
            return Err((
                INVALID_ARGUMENT,
                "guest compute request is too small".into(),
            ));
        }
        if code.is_null() || !code.is_aligned() || code_dwords != GUEST_COMPUTE_CODE_DWORDS {
            return Err((
                INVALID_ARGUMENT,
                format!("guest compute requires {GUEST_COMPUTE_CODE_DWORDS} aligned shader words"),
            ));
        }
        if output.is_null() || !output.is_aligned() || output_dwords == 0 {
            return Err((
                INVALID_ARGUMENT,
                "invalid guest compute output buffer".into(),
            ));
        }
        if renderer.is_null() || !renderer.is_aligned() {
            return Err((INVALID_ARGUMENT, "invalid renderer handle".into()));
        }

        let renderer = unsafe { &*renderer };
        // Validation and execution use the same snapshot of the submitted packet and shader.
        let request = unsafe { request.read() };
        let code = unsafe { code.cast::<[u32; GUEST_COMPUTE_CODE_DWORDS]>().read() };
        let words = renderer
            .platform
            .execute_guest_compute(&request, &code, output_dwords)?;
        if words.len() > output_dwords {
            return Err((
                INTERNAL_ERROR,
                "guest compute result exceeds its output buffer".into(),
            ));
        }
        // The caller's output may be uninitialized. Write only the validated result words.
        unsafe { ptr::copy_nonoverlapping(words.as_ptr(), output, words.len()) };
        Ok(())
    })
}

/// # Safety
///
/// The handle must be live and calls serialized. Input buffers must be readable and
/// stable for their declared sizes. The image and error buffers must be writable,
/// and all buffers and the handle must be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_draw(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestDrawRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    vertex: *const u8,
    vertex_bytes: usize,
    rgba8: *mut u8,
    rgba8_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if request.is_null() || !request.is_aligned() {
            return Err((INVALID_ARGUMENT, "invalid guest draw request".into()));
        }
        let struct_size = unsafe { ptr::addr_of!((*request).struct_size).read() };
        if (struct_size as usize) < size_of::<NeoGuestDrawRequest>() {
            return Err((INVALID_ARGUMENT, "guest draw request is too small".into()));
        }
        let request = unsafe { request.read() };
        if !(1..=GUEST_DRAW_MAX_DIMENSION).contains(&request.width)
            || !(1..=GUEST_DRAW_MAX_DIMENSION).contains(&request.height)
        {
            return Err((INVALID_ARGUMENT, "invalid guest draw extent".into()));
        }
        let rgba_bytes = request.width as usize * request.height as usize * 4;
        if rgba8.is_null() || rgba8_size < rgba_bytes {
            return Err((
                INVALID_ARGUMENT,
                format!("guest draw target needs {rgba_bytes} writable RGBA8 bytes"),
            ));
        }
        if gs.is_null()
            || !gs.is_aligned()
            || gs_dwords != GUEST_DRAW_GS_DWORDS
            || ps.is_null()
            || !ps.is_aligned()
            || ps_dwords != GUEST_DRAW_PS_DWORDS
        {
            return Err((
                INVALID_ARGUMENT,
                "unsupported guest draw shader sizes".into(),
            ));
        }
        if vertex.is_null() || vertex_bytes != GUEST_DRAW_VERTEX_BYTES {
            return Err((INVALID_ARGUMENT, "invalid guest draw vertex range".into()));
        }
        if renderer.is_null() || !renderer.is_aligned() {
            return Err((INVALID_ARGUMENT, "invalid renderer handle".into()));
        }
        let renderer = unsafe { &*renderer };
        let gs = unsafe { gs.cast::<[u32; GUEST_DRAW_GS_DWORDS]>().read() };
        let ps = unsafe { ps.cast::<[u32; GUEST_DRAW_PS_DWORDS]>().read() };
        let vertex = unsafe { std::slice::from_raw_parts(vertex, vertex_bytes) }.to_vec();
        let image = unsafe { std::slice::from_raw_parts_mut(rgba8, rgba_bytes) };
        let frame = renderer
            .platform
            .execute_guest_draw(&request, &gs, &ps, &vertex, image)?;
        // `None`: the draw rendered into the caller's pixels directly.
        if let Some(frame) = frame {
            if frame.len() != rgba_bytes {
                return Err((
                    INTERNAL_ERROR,
                    "guest draw returned an invalid image".into(),
                ));
            }
            image.copy_from_slice(&frame);
        }
        Ok(())
    })
}

fn guest_rgba8_layout(
    width: u32,
    height: u32,
    pipe_bank_xor: u32,
) -> Result<(usize, usize), Failure> {
    if !(1..=GUEST_DRAW_MAX_DIMENSION).contains(&width)
        || !(1..=GUEST_DRAW_MAX_DIMENSION).contains(&height)
        || pipe_bank_xor > 0xff
    {
        return Err((INVALID_ARGUMENT, "invalid guest RGBA8 layout".into()));
    }
    let logical = width as usize * height as usize * 4;
    let storage = width.next_multiple_of(128) as usize * height.next_multiple_of(128) as usize * 4;
    Ok((logical, storage))
}

/// # Safety
///
/// The inputs must be initialized for their stated sizes, the input and output
/// must be disjoint, and the destination and error buffer must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_tile_guest_rgba8(
    width: u32,
    height: u32,
    pipe_bank_xor: u32,
    rgba8: *const u8,
    rgba8_size: usize,
    tiled: *mut u8,
    tiled_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let (logical, storage) = guest_rgba8_layout(width, height, pipe_bank_xor)?;
        if rgba8.is_null() || tiled.is_null() || rgba8_size != logical || tiled_size != storage {
            return Err((
                INVALID_ARGUMENT,
                "tiled writeback buffers do not match their dimensions".into(),
            ));
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let rgba = unsafe { std::slice::from_raw_parts(rgba8, rgba8_size) };
            let tiled = unsafe { std::slice::from_raw_parts_mut(tiled, tiled_size) };
            guest_draw::tile_rgba8(width, height, pipe_bank_xor, rgba, tiled)
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
    })
}

/// # Safety
/// The tiled input must be initialized. The output and optional error buffer
/// must be writable and disjoint from all inputs and each other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_detile_guest_rgba8(
    width: u32,
    height: u32,
    pipe_bank_xor: u32,
    tiled: *const u8,
    tiled_size: usize,
    rgba8: *mut u8,
    rgba8_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let (logical, storage) = guest_rgba8_layout(width, height, pipe_bank_xor)?;
        if rgba8.is_null() || tiled.is_null() || rgba8_size != logical || tiled_size != storage {
            return Err((
                INVALID_ARGUMENT,
                "detiling buffers do not match their dimensions".into(),
            ));
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let tiled = unsafe { std::slice::from_raw_parts(tiled, tiled_size) };
            let rgba = unsafe {
                std::slice::from_raw_parts_mut(rgba8.cast::<std::mem::MaybeUninit<u8>>(), rgba8_size)
            };
            guest_draw::detile_rgba8(width, height, pipe_bank_xor, tiled, rgba)
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
    })
}

/// # Safety
///
/// The handle must be valid and calls serialized. Inputs, ranges, and the initial RGBA8
/// must stay readable throughout the call and be disjoint from the other outputs.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_rectangle(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestRectangleRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    rgba8: *mut u8,
    rgba8_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        const GS_DWORDS: usize = 148;
        const PS_DWORDS: usize = 28;
        if request.is_null() || !request.is_aligned() {
            return Err((INVALID_ARGUMENT, "invalid rectangle request".into()));
        }
        let struct_size = unsafe { ptr::addr_of!((*request).struct_size).read() };
        if (struct_size as usize) < size_of::<NeoGuestRectangleRequest>() {
            return Err((INVALID_ARGUMENT, "rectangle request is too small".into()));
        }
        let request = unsafe { request.read() };
        if request.reserved & !GUEST_RECTANGLE_DISABLE_BACKFACE_CULL != 0 {
            return Err((INVALID_ARGUMENT, "unsupported rectangle cull flags".into()));
        }
        if !(1..=GUEST_DRAW_MAX_DIMENSION).contains(&request.width)
            || !(1..=GUEST_DRAW_MAX_DIMENSION).contains(&request.height)
        {
            return Err((INVALID_ARGUMENT, "invalid rectangle target size".into()));
        }
        let pixels = request.width as usize * request.height as usize * 4;
        if rgba8.is_null() || rgba8_size < pixels {
            return Err((INVALID_ARGUMENT, "rectangle image is too small".into()));
        }
        if renderer.is_null()
            || !renderer.is_aligned()
            || gs.is_null()
            || !gs.is_aligned()
            || gs_dwords != GS_DWORDS
            || ps.is_null()
            || !ps.is_aligned()
            || ps_dwords != PS_DWORDS
            || ranges.is_null()
            || !ranges.is_aligned()
            || !(1..=64).contains(&range_count)
        {
            return Err((
                INVALID_ARGUMENT,
                "invalid rectangle shader or resource inputs".into(),
            ));
        }
        let ranges = unsafe { std::slice::from_raw_parts(ranges, range_count) };
        let resources = unsafe { borrow_guest_ranges(ranges)? };
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let gs = unsafe { gs.cast::<[u32; GS_DWORDS]>().read() };
            let ps = unsafe { ps.cast::<[u32; PS_DWORDS]>().read() };
            // Reads guest snapshots only, so it may follow unfinished draws.
            unsafe { &*renderer }.platform.deferring_draw(false, |device| {
                let image = unsafe { std::slice::from_raw_parts_mut(rgba8, pixels) };
                guest_rectangle::execute(device, &request, &gs, &ps, &resources, image)
            })
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
    })
}

unsafe fn borrow_guest_ranges(ranges: &[NeoGuestReadRange]) -> Result<Vec<(u64, &[u8])>, Failure> {
    const MAX_RANGE_BYTES: usize = 4 * 1024 * 1024;
    let mut total = 0usize;
    let mut resources = Vec::with_capacity(ranges.len());
    for range in ranges {
        if range.bytes.is_null() || range.size == 0 || range.size > MAX_RANGE_BYTES - total {
            return Err((
                INVALID_ARGUMENT,
                "guest draw resource budget exceeded".into(),
            ));
        }
        total += range.size;
        resources.push((range.address, unsafe {
            std::slice::from_raw_parts(range.bytes, range.size)
        }));
    }
    Ok(resources)
}

/// # Safety
///
/// The handle must be valid and calls serialized. Resource, shader and image buffers
/// must remain valid, initialized and disjoint throughout the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_composite(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestCompositeRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    sampled_rgba: *const u8,
    sampled_bytes: usize,
    rgba8: *mut u8,
    rgba8_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        const GS_DWORDS: usize = 168;
        const PS_DWORDS: usize = 48;
        if request.is_null() || !request.is_aligned() {
            return Err((INVALID_ARGUMENT, "invalid composite request".into()));
        }
        let struct_size = unsafe { ptr::addr_of!((*request).struct_size).read() };
        if (struct_size as usize) < size_of::<NeoGuestCompositeRequest>() {
            return Err((INVALID_ARGUMENT, "composite request is too small".into()));
        }
        let request = unsafe { request.read() };
        if [
            request.width,
            request.height,
            request.texture_width,
            request.texture_height,
        ]
        .iter()
        .any(|extent| !(1..=GUEST_DRAW_MAX_DIMENSION).contains(extent))
            || request.reserved != 0
        {
            return Err((
                INVALID_ARGUMENT,
                "invalid composite extents or request".into(),
            ));
        }
        let pixels = request.width as usize * request.height as usize * 4;
        let texture = request.texture_width as usize * request.texture_height as usize * 4;
        if rgba8.is_null()
            || rgba8_size < pixels
            || sampled_rgba.is_null()
            || sampled_bytes != texture
        {
            return Err((INVALID_ARGUMENT, "invalid composite image buffers".into()));
        }
        if renderer.is_null()
            || !renderer.is_aligned()
            || gs.is_null()
            || !gs.is_aligned()
            || gs_dwords != GS_DWORDS
            || ps.is_null()
            || !ps.is_aligned()
            || ps_dwords != PS_DWORDS
            || ranges.is_null()
            || !ranges.is_aligned()
            || !(1..=64).contains(&range_count)
        {
            return Err((
                INVALID_ARGUMENT,
                "invalid composite shader or resource inputs".into(),
            ));
        }
        let ranges = unsafe { std::slice::from_raw_parts(ranges, range_count) };
        let resources = unsafe { borrow_guest_ranges(ranges)? };
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let gs = unsafe { gs.cast::<[u32; GS_DWORDS]>().read() };
            let ps = unsafe { ps.cast::<[u32; PS_DWORDS]>().read() };
            let previous = unsafe { std::slice::from_raw_parts(rgba8, pixels) };
            let sampled = unsafe { std::slice::from_raw_parts(sampled_rgba, texture) };
            let platform = &unsafe { &*renderer }.platform;
            platform.settle_before_reading(&[sampled]);
            let image = platform.deferring_draw(false, |device| {
                guest_composite::execute(device, &request, &gs, &ps, &resources, sampled, previous)
            })?;
            // `None`: the draw rendered into the caller's pixels directly.
            if let Some(image) = image {
                if image.len() != pixels {
                    return Err((INTERNAL_ERROR, "incomplete composite readback".into()));
                }
                unsafe { ptr::copy_nonoverlapping(image.as_ptr(), rgba8, pixels) };
            }
            Ok(())
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_an_incompatible_abi_and_terminates_the_error() {
        let mut config = NeoRendererConfig {
            struct_size: size_of::<NeoRendererConfig>() as u32 - 1,
            abi_version: neo_renderer_abi_version() + 1,
            render_node: ptr::null(),
        };
        let mut renderer = ptr::dangling_mut();
        let mut error = [1 as c_char; 12];
        let result =
            unsafe { neo_renderer_open(&config, &mut renderer, error.as_mut_ptr(), error.len()) };
        assert_eq!(result, INVALID_ARGUMENT);
        assert!(renderer.is_null());
        assert_eq!(error[11], 0);
        config.struct_size += 1;
        let result = unsafe { neo_renderer_open(&config, &mut renderer, ptr::null_mut(), 0) };
        assert_eq!(result, INVALID_ARGUMENT);
        assert!(renderer.is_null());
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn rejects_a_missing_render_node_without_an_output_handle() {
        let config = NeoRendererConfig {
            struct_size: size_of::<NeoRendererConfig>() as u32,
            abi_version: ABI_VERSION,
            render_node: c"/dev/dri/neo-renderer-test-missing-node".as_ptr(),
        };
        let mut renderer = ptr::dangling_mut();
        let result = unsafe { neo_renderer_open(&config, &mut renderer, ptr::null_mut(), 0) };
        assert_eq!(result, UNAVAILABLE);
        assert!(renderer.is_null());
    }

    #[test]
    fn rejects_a_null_handle_without_writing_the_frame() {
        let mut frame = [7; FRAME_BYTES];
        let result = unsafe {
            neo_renderer_smoke(
                ptr::null_mut(),
                frame.as_mut_ptr(),
                frame.len(),
                ptr::null_mut(),
                0,
            )
        };
        assert_eq!(result, INVALID_ARGUMENT);
        assert!(frame.iter().all(|&b| b == 7));
        unsafe { neo_renderer_close(ptr::null_mut()) };
    }

    #[test]
    fn rejects_invalid_guest_compute_sizes_without_writing_output() {
        let mut request = NeoGuestComputeRequest {
            struct_size: size_of::<NeoGuestComputeRequest>() as u32 - 1,
            groups: [1, 1, 1],
            threads: [64, 1, 1],
            initiator: 0,
            rsrc1: 0,
            rsrc2: 0,
            rsrc3: 0,
            output_guest_va: 0,
        };
        let code = [0; GUEST_COMPUTE_CODE_DWORDS + 1];
        let mut output = [73; 64];
        let mut error = [0; 128];
        let mut execute = |request: &NeoGuestComputeRequest, code_dwords, output_dwords| {
            let result = unsafe {
                neo_renderer_execute_guest_compute(
                    ptr::null_mut(),
                    request,
                    code.as_ptr(),
                    code_dwords,
                    output.as_mut_ptr(),
                    output_dwords,
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            assert_eq!(result, INVALID_ARGUMENT);
            assert_eq!(output, [73; 64]);
            unsafe { CStr::from_ptr(error.as_ptr()) }
                .to_str()
                .unwrap()
                .to_owned()
        };
        assert!(execute(&request, GUEST_COMPUTE_CODE_DWORDS, 64).contains("request is too small"));
        request.struct_size += 1;
        assert!(execute(&request, GUEST_COMPUTE_CODE_DWORDS + 1, 64).contains("shader words"));
        assert!(execute(&request, GUEST_COMPUTE_CODE_DWORDS, 0).contains("output buffer"));
        assert!(execute(&request, GUEST_COMPUTE_CODE_DWORDS, 64).contains("renderer handle"));
    }

    #[test]
    fn rectangle_cull_flag_retains_legacy_layout_and_rejects_other_bits() {
        assert_eq!(size_of::<NeoGuestRectangleRequest>(), 56);
        assert_eq!(std::mem::offset_of!(NeoGuestRectangleRequest, reserved), 28);
        let mut request = NeoGuestRectangleRequest {
            struct_size: size_of::<NeoGuestRectangleRequest>() as u32,
            width: 1,
            height: 1,
            gs_rsrc1: 0,
            gs_rsrc2: 0,
            ps_rsrc1: 0,
            ps_rsrc2: 0,
            reserved: 0,
            gs_descriptors: 0,
            gs_metadata: 0,
            ps_root: 0,
        };
        for (flags, expected) in [
            (0, "rectangle image is too small"),
            (
                GUEST_RECTANGLE_DISABLE_BACKFACE_CULL,
                "rectangle image is too small",
            ),
            (2, "unsupported rectangle cull flags"),
            (
                2 | GUEST_RECTANGLE_DISABLE_BACKFACE_CULL,
                "unsupported rectangle cull flags",
            ),
        ] {
            request.reserved = flags;
            let mut error = [0; 64];
            let result = unsafe {
                neo_renderer_execute_guest_rectangle(
                    ptr::null_mut(),
                    &request,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            assert_eq!(result, INVALID_ARGUMENT);
            assert_eq!(
                unsafe { CStr::from_ptr(error.as_ptr()) }.to_bytes(),
                expected.as_bytes()
            );
        }
    }

    #[test]
    fn rejects_invalid_guest_draw_buffers_before_using_a_renderer() {
        let mut request = NeoGuestDrawRequest {
            struct_size: size_of::<NeoGuestDrawRequest>() as u32,
            width: 2,
            height: 2,
            gs_rsrc1: 0,
            gs_rsrc2: 0,
            ps_rsrc1: 0,
            ps_rsrc2: 0,
        };
        let gs = [0; GUEST_DRAW_GS_DWORDS];
        let ps = [0; GUEST_DRAW_PS_DWORDS];
        let vertex = [0; GUEST_DRAW_VERTEX_BYTES];
        let mut pixels = [123; 16];
        let mut error = [0 as c_char; 80];
        let mut draw = |request, vertex_size, image_size| unsafe {
            let result = neo_renderer_execute_guest_draw(
                ptr::null_mut(),
                request,
                gs.as_ptr(),
                gs.len(),
                ps.as_ptr(),
                ps.len(),
                vertex.as_ptr(),
                vertex_size,
                pixels.as_mut_ptr(),
                image_size,
                error.as_mut_ptr(),
                error.len(),
            );
            assert_eq!(result, INVALID_ARGUMENT);
            assert_eq!(pixels, [123; 16]);
            CStr::from_ptr(error.as_ptr())
                .to_string_lossy()
                .into_owned()
        };
        assert!(draw(&request, vertex.len(), 15).contains("writable RGBA8"));
        assert!(draw(&request, vertex.len() - 1, 16).contains("vertex range"));
        request.width = GUEST_DRAW_MAX_DIMENSION + 1;
        assert!(draw(&request, vertex.len(), 16).contains("extent"));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn tiles_pixels_and_preserves_existing_padding() {
        let rgba = vec![0x42; 129 * 3 * 4];
        let mut tiled = vec![0x75; 2 * 65536];
        let result = unsafe {
            neo_renderer_tile_guest_rgba8(
                129,
                3,
                0,
                rgba.as_ptr(),
                rgba.len(),
                tiled.as_mut_ptr(),
                tiled.len(),
                ptr::null_mut(),
                0,
            )
        };
        assert_eq!(result, OK);
        assert_eq!(
            tiled.iter().filter(|&&byte| byte == 0x42).count(),
            rgba.len()
        );
        assert_eq!(
            tiled.iter().filter(|&&byte| byte == 0x75).count(),
            tiled.len() - rgba.len()
        );
        let mut recovered = vec![0; rgba.len()];
        let result = unsafe {
            neo_renderer_detile_guest_rgba8(
                129,
                3,
                0,
                tiled.as_ptr(),
                tiled.len(),
                recovered.as_mut_ptr(),
                recovered.len(),
                ptr::null_mut(),
                0,
            )
        };
        assert_eq!(result, OK);
        assert_eq!(recovered, rgba);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "requires an available gfx1036 render node"]
    fn renders_the_diagnostic_through_the_abi() {
        let config = NeoRendererConfig {
            struct_size: size_of::<NeoRendererConfig>() as u32,
            abi_version: ABI_VERSION,
            render_node: ptr::null(),
        };
        let mut renderer = ptr::null_mut();
        let mut error = [0; 256];
        let mut frame = [7; FRAME_BYTES + 1];
        let result =
            unsafe { neo_renderer_open(&config, &mut renderer, error.as_mut_ptr(), error.len()) };
        assert_eq!(result, OK, "{:?}", unsafe {
            CStr::from_ptr(error.as_ptr())
        });
        let result = unsafe {
            neo_renderer_smoke(
                renderer,
                frame.as_mut_ptr(),
                frame.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        unsafe { neo_renderer_close(renderer) };
        assert_eq!(result, OK, "{:?}", unsafe {
            CStr::from_ptr(error.as_ptr())
        });
        assert_eq!(&frame[..4], &[0, 0, 3, 255]);
        assert_eq!(&frame[FRAME_BYTES - 4..], &[252, 252, 3, 255, 7]);
    }
}
