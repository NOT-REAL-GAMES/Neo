//! Checked native replay of ordered BVH passes.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_cull_abi::NeoGuestCullRead;
use crate::{Failure, GPU_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::guest_bvh_bounds::{self as bounds, leaf, morton};
use neo_amd::hw::guest_bvh_histogram as histogram;
use neo_amd::hw::guest_bvh_histogram_clear as histogram_clear;
use neo_amd::hw::guest_bvh_histogram_scan as histogram_scan;
use neo_amd::hw::guest_bvh_radix_pass as radix;
use neo_amd::hw::guest_bvh_sort as sort;
use neo_amd::hw::guest_bvh_topology as topology;
use std::ffi::{c_char, c_void};
use std::ptr;

const SHADER_BYTES: usize = bounds::SHADER_DWORDS * size_of::<u32>();
const MORTON_SHADER_BYTES: usize = morton::SHADER_DWORDS * size_of::<u32>();
const SORT_SHADER_BYTES: usize = sort::SHADER_DWORDS * size_of::<u32>();
const HISTOGRAM_SHADER_BYTES: usize = histogram::SHADER_DWORDS * size_of::<u32>();
const HISTOGRAM_SCAN_SHADER_BYTES: usize = histogram_scan::SHADER_DWORDS * size_of::<u32>();
const RADIX_SHADER_BYTES: usize = radix::SHADER_DWORDS * size_of::<u32>();
const TOPOLOGY_SHADER_BYTES: usize = topology::SHADER_DWORDS * size_of::<u32>();
const LEAF_SHADER_BYTES: usize = leaf::SHADER_DWORDS * size_of::<u32>();

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestBvhDispatchRequest {
    struct_size: u32,
    groups: [u32; 3],
    threads: [u32; 3],
    initiator: u32,
    rsrc1: u32,
    rsrc2: u32,
    rsrc3: u32,
    user_data: [u32; 15],
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestBvhHistogramViews {
    descriptor_block: NeoGuestBufferRange,
    morton_records: NeoGuestBufferRange,
    outputs: [NeoGuestBufferRange; 3],
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestBvhHistogramScanViews {
    descriptor_block: NeoGuestBufferRange,
    histogram: NeoGuestBufferRange,
}

pub type NeoGuestBvhRadixRead = unsafe extern "C" fn(*mut c_void, u32, u64, *mut u8, usize) -> i32;

pub struct NeoGuestBvhRadixPlan(radix::Plan);

#[repr(C)]
pub struct NeoGuestBvhRadixViews {
    descriptor_block: NeoGuestBufferRange,
    source: NeoGuestBufferRange,
    destination: NeoGuestBufferRange,
    prefix_row: NeoGuestBufferRange,
    scratch: NeoGuestBufferRange,
    counter: NeoGuestBufferRange,
    digit: u32,
    reserved: u32,
}

impl From<&radix::Views> for NeoGuestBvhRadixViews {
    fn from(views: &radix::Views) -> Self {
        Self {
            descriptor_block: views.descriptor_block.clone().into(),
            source: views.source.clone().into(),
            destination: views.destination.clone().into(),
            prefix_row: views.prefix_row.clone().into(),
            scratch: views.scratch.clone().into(),
            counter: views.counter.clone().into(),
            digit: views.digit,
            reserved: 0,
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestBvhRadixOutput {
    range: NeoGuestBufferRange,
    data: *mut u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestBvhTopologyViews {
    work: NeoGuestBufferRange,
    lookup: NeoGuestBufferRange,
    morton: NeoGuestBufferRange,
    parent_root: NeoGuestBufferRange,
    outputs: [NeoGuestBufferRange; 3],
}

impl From<topology::Views> for NeoGuestBvhTopologyViews {
    fn from(views: topology::Views) -> Self {
        let range = |span: topology::Span| NeoGuestBufferRange {
            address: span.address,
            bytes: span.bytes,
        };
        Self {
            work: range(views.work),
            lookup: range(views.lookup),
            morton: range(views.morton),
            parent_root: range(views.parent_root),
            outputs: views.writes.map(range),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestBvhLeafViews {
    work: NeoGuestBufferRange,
    geometry_flags: NeoGuestBufferRange,
    positions: NeoGuestBufferRange,
    object_ids: NeoGuestBufferRange,
    remap: NeoGuestBufferRange,
    link_storage: NeoGuestBufferRange,
}

fn leaf_range(span: leaf::Span) -> NeoGuestBufferRange {
    NeoGuestBufferRange {
        address: span.address,
        bytes: span.bytes,
    }
}

impl From<&leaf::Views> for NeoGuestBvhLeafViews {
    fn from(views: &leaf::Views) -> Self {
        let optional = |span: Option<leaf::Span>| {
            span.map(leaf_range).unwrap_or(NeoGuestBufferRange {
                address: 0,
                bytes: 0,
            })
        };
        Self {
            work: leaf_range(views.work),
            geometry_flags: leaf_range(views.geometry_flags),
            positions: leaf_range(views.positions),
            object_ids: leaf_range(views.object_ids),
            remap: optional(views.remap),
            link_storage: optional(views.link_storage),
        }
    }
}

pub type NeoGuestBvhLeafRead = unsafe extern "C" fn(*mut c_void, u32, u64, *mut u8, usize) -> i32;

pub struct NeoGuestBvhLeafPlan {
    plan: leaf::Plan,
    bytes: usize,
}

#[repr(C)]
pub struct NeoGuestBvhLeafPrepared {
    plan: *mut NeoGuestBvhLeafPlan,
    range_count: usize,
    output_bytes: usize,
}

fn input_ranges(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    shader_bytes: usize,
) -> [(*const u8, usize); 3] {
    [
        (renderer.cast_const().cast(), size_of::<NeoRenderer>()),
        (request.cast(), size_of::<NeoGuestBvhDispatchRequest>()),
        (code.cast(), shader_bytes),
    ]
}

fn overlaps(address: *const u8, bytes: usize, ranges: &[(*const u8, usize)]) -> bool {
    ranges
        .iter()
        .any(|&(other, size)| host_overlap(address, bytes, other, size))
}

unsafe fn read_dispatch_bytes<const BYTES: usize>(
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
) -> Result<(NeoGuestBvhDispatchRequest, [u8; BYTES]), Failure> {
    let invalid = |message: &str| (INVALID_ARGUMENT, message.to_owned());
    if request.is_null() || !request.is_aligned() || code.is_null() || !code.is_aligned() {
        return Err(invalid("invalid BVH dispatch request or shader pointer"));
    }
    let struct_size = unsafe { ptr::addr_of!((*request).struct_size).read() } as usize;
    if struct_size < size_of::<NeoGuestBvhDispatchRequest>()
        || code_dwords != BYTES / size_of::<u32>()
    {
        return Err(invalid("invalid BVH dispatch request or shader size"));
    }
    Ok(unsafe { (request.read(), code.cast::<[u8; BYTES]>().read()) })
}

unsafe fn read_dispatch<const BYTES: usize, const DWORDS: usize>(
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
) -> Result<(bounds::Request, [u32; DWORDS]), Failure> {
    let (request, code) = unsafe { read_dispatch_bytes::<BYTES>(request, code, code_dwords) }?;
    let shader = std::array::from_fn(|index| {
        let at = index * size_of::<u32>();
        u32::from_le_bytes(code[at..at + size_of::<u32>()].try_into().unwrap())
    });
    let request = bounds::Request {
        groups: request.groups,
        threads: request.threads,
        rsrc: [request.rsrc1, request.rsrc2, request.rsrc3],
        initiator: request.initiator,
        user_data: request.user_data,
    };
    Ok((request, shader))
}

unsafe fn read_histogram_dispatch(
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
) -> Result<
    (
        histogram_clear::Request,
        [u8; histogram_clear::SHADER_BYTES],
    ),
    Failure,
> {
    let (request, shader) = unsafe {
        read_dispatch_bytes::<{ histogram_clear::SHADER_BYTES }>(request, code, code_dwords)
    }?;
    let request = histogram_clear::Request {
        dimensions: request.groups,
        threads: request.threads,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        initiator: request.initiator,
        user_data: request.user_data[..9].try_into().unwrap(),
    };
    Ok((request, shader))
}

fn ordered_reader(
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
) -> Result<impl FnMut(u64, &mut [u8]) -> Result<(), String>, Failure> {
    let read = read.ok_or((
        INVALID_ARGUMENT,
        "BVH dispatch needs an ordered reader".into(),
    ))?;
    Ok(move |address, destination: &mut [u8]| {
        if unsafe {
            read(
                userdata,
                address,
                destination.as_mut_ptr(),
                destination.len(),
            )
        } == 1
        {
            Ok(())
        } else {
            Err("ordered guest read was rejected".into())
        }
    })
}

/// # Safety
/// The renderer is live and serialized. The request and shader cover readable
/// storage for the duration of the call. The reader supplies immutable copies
/// of ordered guest bytes. The output and error buffers are disjoint from all
/// inputs and each other, and writable for their given lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_bvh_bounds(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    expected_output_guest_va: u64,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let inputs = input_ranges(renderer, request, code, SHADER_BYTES);
    if host_overlap(output, output_bytes, error.cast(), error_cap)
        || overlaps(error.cast(), error_cap, &inputs)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let invalid = |message: String| (INVALID_ARGUMENT, message);
        if renderer.is_null()
            || !renderer.is_aligned()
            || output.is_null()
            || output_bytes != bounds::OUTPUT_BYTES
            || overlaps(output, output_bytes, &inputs)
        {
            return Err(invalid(
                "BVH bounds needs a live renderer and disjoint output".into(),
            ));
        }
        let read = ordered_reader(read, userdata)?;
        let (request, shader) = unsafe {
            read_dispatch::<SHADER_BYTES, { bounds::SHADER_DWORDS }>(request, code, code_dwords)
        }?;
        let plan = bounds::prepare(&request, &shader, read).map_err(invalid)?;
        if plan.output_guest_va() != expected_output_guest_va {
            return Err(invalid(
                "BVH bounds output differs from its reserved range".into(),
            ));
        }
        let device = unsafe { &*renderer }.platform.device();
        let gpu_error = |message: String| (GPU_ERROR, message);
        let context = device.context().map_err(gpu_error)?;
        let result = bounds::execute(device, &context, &plan).map_err(gpu_error)?;
        unsafe { ptr::copy_nonoverlapping(result.as_ptr(), output, bounds::OUTPUT_BYTES) };
        Ok(())
    })
}

/// # Safety
/// The renderer is live and serialized. The request and shader cover readable
/// storage for the duration of the call. The reader supplies immutable copies
/// of ordered guest bytes, including the completed bounds. The output and error
/// buffers are disjoint from all inputs and each other, and writable for their
/// given lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_bvh_morton(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    expected_output_guest_va: u64,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let inputs = input_ranges(renderer, request, code, MORTON_SHADER_BYTES);
    if host_overlap(output, output_bytes, error.cast(), error_cap)
        || overlaps(error.cast(), error_cap, &inputs)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let invalid = |message: String| (INVALID_ARGUMENT, message);
        if renderer.is_null()
            || !renderer.is_aligned()
            || output.is_null()
            || output_bytes == 0
            || output_bytes > bounds::MAX_TRIANGLES as usize * morton::RECORD_BYTES
            || !output_bytes.is_multiple_of(morton::RECORD_BYTES)
            || overlaps(output, output_bytes, &inputs)
        {
            return Err(invalid(
                "BVH Morton pass needs a live renderer and a disjoint whole-record output".into(),
            ));
        }
        let read = ordered_reader(read, userdata)?;
        let (request, shader) = unsafe {
            read_dispatch::<MORTON_SHADER_BYTES, { morton::SHADER_DWORDS }>(
                request,
                code,
                code_dwords,
            )
        }?;
        if output_bytes != request.user_data[13] as usize * morton::RECORD_BYTES {
            return Err(invalid(
                "BVH Morton output size differs from its launch".into(),
            ));
        }
        let plan = morton::prepare(&request, &shader, read).map_err(invalid)?;
        if plan.output_guest_va() != expected_output_guest_va || plan.output_bytes() != output_bytes
        {
            return Err(invalid(
                "BVH Morton output differs from its reserved range".into(),
            ));
        }
        let device = unsafe { &*renderer }.platform.device();
        let gpu_error = |message: String| (GPU_ERROR, message);
        let context = device.context().map_err(gpu_error)?;
        let result = morton::execute(device, &context, &plan).map_err(gpu_error)?;
        if result.len() != output_bytes {
            return Err(gpu_error(
                "BVH Morton pass returned the wrong extent".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(result.as_ptr(), output, output_bytes) };
        Ok(())
    })
}

/// # Safety
/// The request and shader are readable for the duration of the call. Output and
/// error storage are writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_bvh_histogram_clear(
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
    output: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let inputs = input_ranges(
        ptr::null_mut(),
        request,
        code,
        histogram_clear::SHADER_BYTES,
    );
    let bytes = size_of::<NeoGuestBufferRange>();
    if host_overlap(output.cast(), bytes, error.cast(), error_cap)
        || overlaps(error.cast(), error_cap, &inputs)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() || overlaps(output.cast(), bytes, &inputs) {
            return Err((
                INVALID_ARGUMENT,
                "invalid BVH histogram range output".into(),
            ));
        }
        let (request, shader) = unsafe { read_histogram_dispatch(request, code, code_dwords) }?;
        let range = histogram_clear::validate(&request, &shader)
            .map_err(|message| (INVALID_ARGUMENT, message))?;
        unsafe { output.write(range.into()) };
        Ok(())
    })
}

/// # Safety
/// The renderer is live and serialized. The request and shader are readable for
/// the duration of the call. Output and error storage are writable and disjoint
/// from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_bvh_histogram_clear(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
    expected_output_guest_va: u64,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let inputs = input_ranges(renderer, request, code, histogram_clear::SHADER_BYTES);
    if host_overlap(output, output_bytes, error.cast(), error_cap)
        || overlaps(error.cast(), error_cap, &inputs)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let invalid = |message: String| (INVALID_ARGUMENT, message);
        if renderer.is_null()
            || !renderer.is_aligned()
            || output.is_null()
            || overlaps(output, output_bytes, &inputs)
        {
            return Err(invalid("invalid renderer or BVH histogram output".into()));
        }
        let (request, shader) = unsafe { read_histogram_dispatch(request, code, code_dwords) }?;
        let range = histogram_clear::validate(&request, &shader).map_err(invalid)?;
        if range.start != expected_output_guest_va || range.end - range.start != output_bytes as u64
        {
            return Err(invalid(
                "BVH histogram output differs from its reserved range".into(),
            ));
        }
        let device = unsafe { &*renderer }.platform.device();
        let gpu_error = |message| (GPU_ERROR, message);
        let result = histogram_clear::execute(device, &request, &shader).map_err(gpu_error)?;
        if result.guest_va != range.start || result.guest_bytes.len() != output_bytes {
            return Err(gpu_error(
                "BVH histogram result differs from its reserved range".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(result.guest_bytes.as_ptr(), output, output_bytes) };
        Ok(())
    })
}

/// # Safety
/// The request and shader stay readable through the call. Output and error
/// storage are writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_bvh_histogram(
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
    output: *mut NeoGuestBvhHistogramViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let inputs = input_ranges(ptr::null_mut(), request, code, HISTOGRAM_SHADER_BYTES);
    let bytes = size_of::<NeoGuestBvhHistogramViews>();
    if host_overlap(output.cast(), bytes, error.cast(), error_cap)
        || overlaps(error.cast(), error_cap, &inputs)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() || overlaps(output.cast(), bytes, &inputs) {
            return Err((
                INVALID_ARGUMENT,
                "invalid BVH histogram views output".into(),
            ));
        }
        let (request, shader) = unsafe {
            read_dispatch::<HISTOGRAM_SHADER_BYTES, { histogram::SHADER_DWORDS }>(
                request,
                code,
                code_dwords,
            )
        }?;
        let views = histogram::validate(&request, &shader)
            .map_err(|message| (INVALID_ARGUMENT, message))?;
        unsafe {
            output.write(NeoGuestBvhHistogramViews {
                descriptor_block: views.descriptor_block.into(),
                morton_records: views.morton_records.into(),
                outputs: views.outputs.map(NeoGuestBufferRange::from),
            });
        }
        Ok(())
    })
}

/// # Safety
/// The renderer is live and serialized. The request and shader stay readable.
/// The reader supplies the retired descriptor block, Morton records and cleared
/// histogram. Output and error storage are writable and disjoint from each other
/// and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_bvh_histogram(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    expected_output_guest_va: u64,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let inputs = input_ranges(renderer, request, code, HISTOGRAM_SHADER_BYTES);
    if host_overlap(output, output_bytes, error.cast(), error_cap)
        || overlaps(error.cast(), error_cap, &inputs)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let invalid = |message: String| (INVALID_ARGUMENT, message);
        if renderer.is_null()
            || !renderer.is_aligned()
            || output.is_null()
            || output_bytes == 0
            || overlaps(output, output_bytes, &inputs)
        {
            return Err(invalid("invalid renderer or BVH histogram output".into()));
        }
        let mut read = ordered_reader(read, userdata)?;
        let (request, shader) = unsafe {
            read_dispatch::<HISTOGRAM_SHADER_BYTES, { histogram::SHADER_DWORDS }>(
                request,
                code,
                code_dwords,
            )
        }?;
        let views = histogram::validate(&request, &shader).map_err(invalid)?;
        let [bins, scratch, counters] = &views.outputs;
        if bins.start != expected_output_guest_va
            || bins.end != scratch.start
            || scratch.end != counters.start
            || counters.end - bins.start != output_bytes as u64
        {
            return Err(invalid(
                "BVH histogram outputs differ from their reserved range".into(),
            ));
        }
        let plan = histogram::prepare(&request, &shader, |_, address, destination| {
            read(address, destination)
        })
        .map_err(invalid)?;
        if plan.views() != &views {
            return Err(invalid(
                "BVH histogram plan differs from its reserved views".into(),
            ));
        }
        let device = unsafe { &*renderer }.platform.device();
        let gpu_error = |message| (GPU_ERROR, message);
        let context = device.context().map_err(gpu_error)?;
        let completed = histogram::execute(device, &context, &plan).map_err(gpu_error)?;
        for (result, range) in completed.iter().zip(&views.outputs) {
            if result.guest_va != range.start
                || result.guest_bytes.len() as u64 != range.end - range.start
            {
                return Err(gpu_error(
                    "BVH histogram output differs from its reserved extent".into(),
                ));
            }
        }
        for result in completed {
            let offset = (result.guest_va - expected_output_guest_va) as usize;
            unsafe {
                ptr::copy_nonoverlapping(
                    result.guest_bytes.as_ptr(),
                    output.add(offset),
                    result.guest_bytes.len(),
                )
            };
        }
        Ok(())
    })
}

/// # Safety
/// The request and shader stay readable through the call. Output and error
/// storage are writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_bvh_histogram_scan(
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
    output: *mut NeoGuestBvhHistogramScanViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let inputs = input_ranges(ptr::null_mut(), request, code, HISTOGRAM_SCAN_SHADER_BYTES);
    let bytes = size_of::<NeoGuestBvhHistogramScanViews>();
    if host_overlap(output.cast(), bytes, error.cast(), error_cap)
        || overlaps(error.cast(), error_cap, &inputs)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let invalid = |message: String| (INVALID_ARGUMENT, message);
        if output.is_null() || !output.is_aligned() || overlaps(output.cast(), bytes, &inputs) {
            return Err(invalid("invalid BVH histogram scan views output".into()));
        }
        let (request, shader) = unsafe {
            read_dispatch::<HISTOGRAM_SCAN_SHADER_BYTES, { histogram_scan::SHADER_DWORDS }>(
                request,
                code,
                code_dwords,
            )
        }?;
        let views = histogram_scan::validate(&request, &shader).map_err(invalid)?;
        unsafe {
            output.write(NeoGuestBvhHistogramScanViews {
                descriptor_block: views.descriptor_block.into(),
                histogram: views.histogram.into(),
            });
        }
        Ok(())
    })
}

/// # Safety
/// The renderer is live and serialized. The request and shader stay readable.
/// The reader supplies the ordered descriptor and matching, retired FC30 histogram.
/// The caller obtains producer_groups from that FC30 dispatch. Output and error
/// storage are writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_bvh_histogram_scan(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
    producer_groups: u32,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    expected_output_guest_va: u64,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let inputs = input_ranges(renderer, request, code, HISTOGRAM_SCAN_SHADER_BYTES);
    if host_overlap(output, output_bytes, error.cast(), error_cap)
        || overlaps(error.cast(), error_cap, &inputs)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let invalid = |message: String| (INVALID_ARGUMENT, message);
        if renderer.is_null()
            || !renderer.is_aligned()
            || output.is_null()
            || output_bytes == 0
            || overlaps(output, output_bytes, &inputs)
        {
            return Err(invalid(
                "invalid renderer or BVH histogram scan output".into(),
            ));
        }
        let mut read = ordered_reader(read, userdata)?;
        let (request, shader) = unsafe {
            read_dispatch::<HISTOGRAM_SCAN_SHADER_BYTES, { histogram_scan::SHADER_DWORDS }>(
                request,
                code,
                code_dwords,
            )
        }?;
        let views = histogram_scan::validate(&request, &shader).map_err(invalid)?;
        let histogram = &views.histogram;
        if histogram.start != expected_output_guest_va
            || histogram.end - histogram.start != output_bytes as u64
        {
            return Err(invalid(
                "BVH histogram scan output differs from its reserved range".into(),
            ));
        }
        let plan = histogram_scan::prepare(
            &request,
            &shader,
            producer_groups,
            |_, address, destination| read(address, destination),
        )
        .map_err(invalid)?;
        if plan.views() != &views {
            return Err(invalid(
                "BVH histogram scan plan differs from its reserved views".into(),
            ));
        }
        let gpu_error = |message| (GPU_ERROR, message);
        let device = unsafe { &*renderer }.platform.device();
        let context = device.context().map_err(gpu_error)?;
        let completed = histogram_scan::execute(device, &context, &plan).map_err(gpu_error)?;
        if completed.guest_va != histogram.start || completed.guest_bytes.len() != output_bytes {
            return Err(gpu_error(
                "BVH histogram scan output differs from its reserved extent".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(completed.guest_bytes.as_ptr(), output, output_bytes) };
        Ok(())
    })
}

/// # Safety
/// The input request and shader are readable. The views and error storage are
/// writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_inspect_guest_bvh_radix_pass(
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
    views: *mut NeoGuestBvhRadixViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let inputs = input_ranges(ptr::null_mut(), request, code, RADIX_SHADER_BYTES);
    let view_bytes = size_of::<NeoGuestBvhRadixViews>();
    if host_overlap(views.cast(), view_bytes, error.cast(), error_cap)
        || overlaps(error.cast(), error_cap, &inputs)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let invalid = |message: String| (INVALID_ARGUMENT, message);
        if views.is_null() || !views.is_aligned() || overlaps(views.cast(), view_bytes, &inputs) {
            return Err(invalid("invalid BVH radix pass views output".into()));
        }
        let (request, shader) = unsafe {
            read_dispatch::<RADIX_SHADER_BYTES, { radix::SHADER_DWORDS }>(
                request,
                code,
                code_dwords,
            )
        }?;
        let decoded = radix::validate(&request, &shader).map_err(invalid)?;
        unsafe { views.write((&decoded).into()) };
        Ok(())
    })
}

/// # Safety
/// Request and shader remain readable. The callback supplies the five exact
/// ordered input ranges and does not modify the arguments or output storage.
/// The plan slot, views and error storage are writable and mutually disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_bvh_radix_pass(
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestBvhRadixRead>,
    userdata: *mut c_void,
    plan: *mut *mut NeoGuestBvhRadixPlan,
    views: *mut NeoGuestBvhRadixViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let inputs = input_ranges(ptr::null_mut(), request, code, RADIX_SHADER_BYTES);
    let view_bytes = size_of::<NeoGuestBvhRadixViews>();
    let slot_bytes = size_of::<*mut NeoGuestBvhRadixPlan>();
    let outputs = [
        (views.cast::<u8>().cast_const(), view_bytes),
        (plan.cast::<u8>().cast_const(), slot_bytes),
    ];
    if host_overlap(views.cast(), view_bytes, plan.cast(), slot_bytes)
        || overlaps(error.cast(), error_cap, &inputs)
        || overlaps(error.cast(), error_cap, &outputs)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let invalid = |message: String| (INVALID_ARGUMENT, message);
        if views.is_null()
            || !views.is_aligned()
            || plan.is_null()
            || !plan.is_aligned()
            || outputs
                .iter()
                .any(|&(ptr, bytes)| overlaps(ptr, bytes, &inputs))
        {
            return Err(invalid(
                "invalid BVH radix pass plan or views output".into(),
            ));
        }
        unsafe { plan.write(ptr::null_mut()) };
        let read =
            read.ok_or_else(|| invalid("BVH radix pass requires a typed ordered reader".into()))?;
        let (request, shader) = unsafe {
            read_dispatch::<RADIX_SHADER_BYTES, { radix::SHADER_DWORDS }>(
                request,
                code,
                code_dwords,
            )
        }?;
        let checked = radix::prepare(&request, &shader, |role, address, output| {
            if unsafe {
                read(
                    userdata,
                    role as u32,
                    address,
                    output.as_mut_ptr(),
                    output.len(),
                )
            } == 1
            {
                Ok(())
            } else {
                Err(format!(
                    "missing ordered span {address:#x}+{:#x}",
                    output.len()
                ))
            }
        })
        .map_err(invalid)?;
        unsafe {
            views.write(checked.views().into());
            plan.write(Box::into_raw(Box::new(NeoGuestBvhRadixPlan(checked))));
        }
        Ok(())
    })
}

/// # Safety
/// Renderer and plan are live and serialized. Outputs describe three writable
/// disjoint buffers. The descriptor array and error storage are disjoint from
/// each output buffer and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_bvh_radix_pass(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestBvhRadixPlan,
    outputs: *const NeoGuestBvhRadixOutput,
    output_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    const OUTPUTS: usize = 3;
    let inputs = [
        (renderer.cast_const().cast::<u8>(), size_of::<NeoRenderer>()),
        (plan.cast::<u8>(), size_of::<NeoGuestBvhRadixPlan>()),
        (
            outputs.cast::<u8>(),
            size_of::<[NeoGuestBvhRadixOutput; OUTPUTS]>(),
        ),
    ];
    if overlaps(error.cast(), error_cap, &inputs) {
        return INVALID_ARGUMENT;
    }
    if outputs.is_null() || !outputs.is_aligned() || output_count != OUTPUTS {
        return call(error, error_cap, || {
            Err((
                INVALID_ARGUMENT,
                "BVH radix pass requires three typed outputs".into(),
            ))
        });
    }
    let outputs = unsafe { outputs.cast::<[NeoGuestBvhRadixOutput; OUTPUTS]>().read() };
    if outputs.iter().any(|output| {
        usize::try_from(output.range.bytes)
            .is_ok_and(|bytes| host_overlap(output.data, bytes, error.cast(), error_cap))
    }) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let invalid = |message: String| (INVALID_ARGUMENT, message);
        if renderer.is_null() || !renderer.is_aligned() || plan.is_null() || !plan.is_aligned() {
            return Err(invalid("invalid renderer or BVH radix pass plan".into()));
        }
        let plan = &unsafe { &*plan }.0;
        let views = plan.views();
        let ranges = [&views.destination, &views.scratch, &views.counter];
        for (index, (output, range)) in outputs.iter().zip(ranges).enumerate() {
            if output.data.is_null()
                || output.range.address != range.start
                || output.range.bytes != range.end - range.start
                || overlaps(output.data, output.range.bytes as usize, &inputs)
                || outputs[..index].iter().any(|previous| {
                    host_overlap(
                        output.data,
                        output.range.bytes as usize,
                        previous.data,
                        previous.range.bytes as usize,
                    )
                })
            {
                return Err(invalid(
                    "BVH radix pass outputs differ from their disjoint typed ranges".into(),
                ));
            }
        }

        let gpu_error = |message| (GPU_ERROR, message);
        let device = unsafe { &*renderer }.platform.device();
        let context = device.context().map_err(gpu_error)?;
        let completed = radix::execute(device, &context, plan).map_err(gpu_error)?;
        if completed.iter().zip(outputs).any(|(result, output)| {
            result.guest_va != output.range.address
                || result.guest_bytes.len() as u64 != output.range.bytes
        }) {
            return Err(gpu_error(
                "BVH radix pass output differs from its reserved extent".into(),
            ));
        }
        for (result, output) in completed.iter().zip(outputs) {
            unsafe {
                ptr::copy_nonoverlapping(
                    result.guest_bytes.as_ptr(),
                    output.data,
                    result.guest_bytes.len(),
                )
            };
        }
        Ok(())
    })
}

/// # Safety
/// The pointer is null or an owned plan returned by the validator. It is
/// released exactly once and has no concurrent users.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_bvh_radix_pass(
    plan: *mut NeoGuestBvhRadixPlan,
) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}

/// # Safety
/// The request and shader are readable through the call. Output and error
/// storage are writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_bvh_sort(
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
    output: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let inputs = input_ranges(ptr::null_mut(), request, code, SORT_SHADER_BYTES);
    let bytes = size_of::<NeoGuestBufferRange>();
    if host_overlap(output.cast(), bytes, error.cast(), error_cap)
        || overlaps(error.cast(), error_cap, &inputs)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() || overlaps(output.cast(), bytes, &inputs) {
            return Err((INVALID_ARGUMENT, "invalid BVH sort range output".into()));
        }
        let (request, shader) = unsafe {
            read_dispatch::<SORT_SHADER_BYTES, { sort::SHADER_DWORDS }>(request, code, code_dwords)
        }?;
        let range =
            sort::validate(&request, &shader).map_err(|message| (INVALID_ARGUMENT, message))?;
        unsafe { output.write(range.into()) };
        Ok(())
    })
}

/// # Safety
/// The renderer is live and serialized. The request and shader stay readable.
/// The reader supplies the complete retired Morton or sort records. Output and
/// error storage are writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_bvh_sort(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    expected_output_guest_va: u64,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let inputs = input_ranges(renderer, request, code, SORT_SHADER_BYTES);
    if host_overlap(output, output_bytes, error.cast(), error_cap)
        || overlaps(error.cast(), error_cap, &inputs)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let invalid = |message: String| (INVALID_ARGUMENT, message);
        if renderer.is_null()
            || !renderer.is_aligned()
            || output.is_null()
            || output_bytes == 0
            || output_bytes > sort::MAX_RECORDS as usize * sort::RECORD_BYTES
            || !output_bytes.is_multiple_of(sort::RECORD_BYTES)
            || overlaps(output, output_bytes, &inputs)
        {
            return Err(invalid("invalid renderer or BVH sort output".into()));
        }
        let read = ordered_reader(read, userdata)?;
        let (request, shader) = unsafe {
            read_dispatch::<SORT_SHADER_BYTES, { sort::SHADER_DWORDS }>(request, code, code_dwords)
        }?;
        let reserved = sort::validate(&request, &shader).map_err(invalid)?;
        if reserved.start != expected_output_guest_va
            || reserved.end - reserved.start != output_bytes as u64
        {
            return Err(invalid(
                "BVH sort output differs from its reserved range".into(),
            ));
        }
        let plan = sort::prepare(&request, &shader, read).map_err(invalid)?;
        if plan.output_guest_va() != reserved.start || plan.output_bytes() != output_bytes {
            return Err(invalid(
                "BVH sort plan differs from its reserved range".into(),
            ));
        }
        let device = unsafe { &*renderer }.platform.device();
        let gpu_error = |message| (GPU_ERROR, message);
        let context = device.context().map_err(gpu_error)?;
        let result = sort::execute(device, &context, &plan).map_err(gpu_error)?;
        if result.len() != output_bytes {
            return Err(gpu_error("BVH sort returned the wrong extent".into()));
        }
        unsafe { ptr::copy_nonoverlapping(result.as_ptr(), output, output_bytes) };
        Ok(())
    })
}

fn topology_storage_valid(
    inputs: &[(*const u8, usize)],
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> bool {
    inputs
        .iter()
        .copied()
        .chain([
            (output.cast_const(), output_bytes),
            (error.cast(), error_cap),
        ])
        .all(|(address, bytes)| {
            bytes <= isize::MAX as usize && address.addr().checked_add(bytes).is_some()
        })
        && !overlaps(output, output_bytes, inputs)
        && !overlaps(error.cast(), error_cap, inputs)
        && !host_overlap(output, output_bytes, error.cast(), error_cap)
}

/// # Safety
/// The request, shader and original work upload are readable for their specified
/// extents. Output and error storage are writable and disjoint from the inputs
/// and each other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_bvh_topology(
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
    work_upload: *const u8,
    work_bytes: usize,
    output: *mut NeoGuestBvhTopologyViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let [_, request_range, code_range] =
        input_ranges(ptr::null_mut(), request, code, TOPOLOGY_SHADER_BYTES);
    let inputs = [
        request_range,
        code_range,
        (work_upload, topology::WORK_BYTES),
    ];
    if !topology_storage_valid(
        &inputs,
        output.cast(),
        size_of::<NeoGuestBvhTopologyViews>(),
        error,
        error_cap,
    ) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let invalid = |message: String| (INVALID_ARGUMENT, message);
        if work_upload.is_null()
            || work_bytes != topology::WORK_BYTES
            || output.is_null()
            || !output.is_aligned()
        {
            return Err(invalid(
                "invalid BVH topology upload or view storage".into(),
            ));
        }
        let (request, shader) = unsafe {
            read_dispatch::<TOPOLOGY_SHADER_BYTES, { topology::SHADER_DWORDS }>(
                request,
                code,
                code_dwords,
            )
        }?;
        let work = unsafe { work_upload.cast::<[u8; topology::WORK_BYTES]>().read() };
        let views = topology::validate(&request, &shader, &work).map_err(invalid)?;
        unsafe { output.write(views.into()) };
        Ok(())
    })
}

fn prepare_topology(
    request: &bounds::Request,
    shader: &[u32],
    expected: &NeoGuestBvhTopologyViews,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<topology::Plan, String> {
    let mut work_checked = false;
    let plan = topology::prepare(request, shader, |address, destination| {
        let range = NeoGuestBufferRange {
            address,
            bytes: destination.len() as u64,
        };
        if !work_checked {
            if range != expected.work {
                return Err("BVH topology work differs from its reserved range".into());
            }
            read(address, destination)?;
            if NeoGuestBvhTopologyViews::from(topology::validate(request, shader, destination)?)
                != *expected
            {
                return Err("BVH topology ordered work differs from its reserved views".into());
            }
            work_checked = true;
            return Ok(());
        }
        if ![expected.lookup, expected.morton, expected.parent_root].contains(&range)
            && !expected.outputs.contains(&range)
        {
            return Err("BVH topology read is outside its reserved views".into());
        }
        read(address, destination)
    })?;
    if !work_checked || NeoGuestBvhTopologyViews::from(*plan.views()) != *expected {
        return Err("BVH topology plan differs from its reserved views".into());
    }
    Ok(plan)
}

/// # Safety
/// The renderer is live and serialized. The request, shader and expected views
/// stay readable. The reader supplies ordered bytes for the reserved views.
/// Output and error storage are writable and disjoint from each other and all
/// inputs. The reader must preserve those storage guarantees until return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_bvh_topology(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestBvhDispatchRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    expected_views: *const NeoGuestBvhTopologyViews,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let [renderer_range, request_range, code_range] =
        input_ranges(renderer, request, code, TOPOLOGY_SHADER_BYTES);
    let inputs = [
        renderer_range,
        request_range,
        code_range,
        (expected_views.cast(), size_of::<NeoGuestBvhTopologyViews>()),
    ];
    if !topology_storage_valid(&inputs, output, output_bytes, error, error_cap) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let invalid = |message: String| (INVALID_ARGUMENT, message);
        if renderer.is_null()
            || !renderer.is_aligned()
            || expected_views.is_null()
            || !expected_views.is_aligned()
            || output.is_null()
        {
            return Err(invalid("invalid renderer or BVH topology storage".into()));
        }
        let read = ordered_reader(read, userdata)?;
        let (request, shader) = unsafe {
            read_dispatch::<TOPOLOGY_SHADER_BYTES, { topology::SHADER_DWORDS }>(
                request,
                code,
                code_dwords,
            )
        }?;
        let leaves = u64::from(request.groups[0]);
        let expected = unsafe { expected_views.read() };
        // Check the host capacity before invoking the ordered reader.
        if !(2..=u64::from(topology::MAX_LEAVES)).contains(&leaves)
            || expected.outputs.map(|range| range.bytes)
                != [leaves * 4, (leaves - 1) * 12, (leaves - 1) * 8]
            || expected
                .outputs
                .iter()
                .map(|range| range.bytes)
                .sum::<u64>()
                != output_bytes as u64
        {
            return Err(invalid(
                "BVH topology output differs from its reserved extents".into(),
            ));
        }
        let plan = prepare_topology(&request, &shader, &expected, read).map_err(invalid)?;
        let device = unsafe { &*renderer }.platform.device();
        let gpu_error = |message: String| (GPU_ERROR, message);
        let context = device.context().map_err(gpu_error)?;
        let completed = topology::execute(device, &context, &plan).map_err(gpu_error)?;
        if completed
            .iter()
            .zip(expected.outputs)
            .any(|(result, range)| {
                result.address != range.address || result.bytes.len() as u64 != range.bytes
            })
        {
            return Err(gpu_error(
                "BVH topology result differs from its reserved spans".into(),
            ));
        }
        let mut offset = 0;
        for result in completed {
            unsafe {
                ptr::copy_nonoverlapping(
                    result.bytes.as_ptr(),
                    output.add(offset),
                    result.bytes.len(),
                );
            }
            offset += result.bytes.len();
        }
        Ok(())
    })
}

/// # Safety
/// The request, code and work upload are readable. Output and error storage
/// are writable and disjoint from each other and all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_bvh_leaf(
    request: *const NeoGuestBvhDispatchRequest,
    flags: u32,
    code: *const u32,
    code_dwords: usize,
    work_upload: *const u8,
    work_bytes: usize,
    output: *mut NeoGuestBvhLeafViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let [_, request_range, code_range] =
        input_ranges(ptr::null_mut(), request, code, LEAF_SHADER_BYTES);
    let inputs = [request_range, code_range, (work_upload, leaf::WORK_BYTES)];
    if !topology_storage_valid(
        &inputs,
        output.cast(),
        size_of::<NeoGuestBvhLeafViews>(),
        error,
        error_cap,
    ) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if work_upload.is_null()
            || work_bytes != leaf::WORK_BYTES
            || output.is_null()
            || !output.is_aligned()
        {
            return Err((
                INVALID_ARGUMENT,
                "invalid BVH leaf upload or view storage".into(),
            ));
        }
        let (launch, shader) = unsafe {
            read_dispatch::<LEAF_SHADER_BYTES, { leaf::SHADER_DWORDS }>(request, code, code_dwords)
        }?;
        let work = unsafe { work_upload.cast::<[u8; leaf::WORK_BYTES]>().read() };
        let views = leaf::describe(&leaf::Request { launch, flags }, &shader, &work)
            .map_err(|message| (INVALID_ARGUMENT, message))?;
        unsafe { output.write((&views).into()) };
        Ok(())
    })
}

fn prepare_leaf(
    request: &leaf::Request,
    shader: &[u32],
    expected: NeoGuestBvhLeafViews,
    mut read: impl FnMut(leaf::ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<leaf::Plan, String> {
    let mut work_checked = false;
    let plan = leaf::prepare(request, shader, |kind, address, output| {
        let range = NeoGuestBufferRange {
            address,
            bytes: output.len() as u64,
        };
        match kind {
            leaf::ReadKind::Work if !work_checked && range == expected.work => {
                read(kind, address, output)?;
                let checked = leaf::describe(request, shader, output)?;
                if NeoGuestBvhLeafViews::from(&checked) != expected {
                    return Err("BVH leaf ordered work differs from its reserved views".into());
                }
                work_checked = true;
                Ok(())
            }
            leaf::ReadKind::Geometry if work_checked => read(kind, address, output),
            leaf::ReadKind::F961Remap if work_checked && range == expected.remap => {
                read(kind, address, output)
            }
            leaf::ReadKind::PositionPreimage if work_checked && range == expected.positions => {
                read(kind, address, output)
            }
            leaf::ReadKind::ObjectPreimage if work_checked && range == expected.object_ids => {
                read(kind, address, output)
            }
            leaf::ReadKind::LinkPreimage
                if work_checked
                    && range.address >= expected.link_storage.address
                    && range.address.checked_add(range.bytes).is_some_and(|end| {
                        expected
                            .link_storage
                            .address
                            .checked_add(expected.link_storage.bytes)
                            .is_some_and(|limit| end <= limit)
                    }) =>
            {
                read(kind, address, output)
            }
            _ => Err("BVH leaf read is outside its reserved views".into()),
        }
    })?;
    if !work_checked || NeoGuestBvhLeafViews::from(plan.views()) != expected {
        return Err("BVH leaf plan differs from its reserved views".into());
    }
    Ok(plan)
}

/// # Safety
/// The shader, request and reserved views remain readable. The ordered reader
/// supplies the real bytes for its typed reads and preserves all storage during
/// the call. The returned plan must be freed with the matching destroy function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_bvh_leaf(
    request: *const NeoGuestBvhDispatchRequest,
    flags: u32,
    code: *const u32,
    code_dwords: usize,
    expected: *const NeoGuestBvhLeafViews,
    read: Option<NeoGuestBvhLeafRead>,
    userdata: *mut c_void,
    output: *mut NeoGuestBvhLeafPrepared,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let [_, request_range, code_range] =
        input_ranges(ptr::null_mut(), request, code, LEAF_SHADER_BYTES);
    let inputs = [
        request_range,
        code_range,
        (expected.cast(), size_of::<NeoGuestBvhLeafViews>()),
    ];
    if !topology_storage_valid(
        &inputs,
        output.cast(),
        size_of::<NeoGuestBvhLeafPrepared>(),
        error,
        error_cap,
    ) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let invalid = |message: String| (INVALID_ARGUMENT, message);
        if expected.is_null() || !expected.is_aligned() || output.is_null() || !output.is_aligned()
        {
            return Err(invalid(
                "invalid BVH leaf reserved view or plan storage".into(),
            ));
        }
        let read = read.ok_or_else(|| invalid("BVH leaf needs a typed ordered reader".into()))?;
        let (launch, shader) = unsafe {
            read_dispatch::<LEAF_SHADER_BYTES, { leaf::SHADER_DWORDS }>(request, code, code_dwords)
        }?;
        let expected = unsafe { expected.read() };
        let plan = prepare_leaf(
            &leaf::Request { launch, flags },
            &shader,
            expected,
            |kind, address, destination| {
                if unsafe {
                    read(
                        userdata,
                        kind as u32,
                        address,
                        destination.as_mut_ptr(),
                        destination.len(),
                    )
                } == 1
                {
                    Ok(())
                } else {
                    Err("typed ordered guest read was rejected".into())
                }
            },
        )
        .map_err(invalid)?;
        let range_count = plan.writes().len();
        let output_bytes = plan.writes().iter().map(|range| range.bytes as usize).sum();
        let plan = Box::into_raw(Box::new(NeoGuestBvhLeafPlan {
            plan,
            bytes: output_bytes,
        }));
        unsafe {
            output.write(NeoGuestBvhLeafPrepared {
                plan,
                range_count,
                output_bytes,
            })
        };
        Ok(())
    })
}

/// # Safety
/// The plan is live. Output and error storage are writable and disjoint from
/// the plan and each other. Output holds exactly range_count entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_guest_bvh_leaf_write_ranges(
    plan: *const NeoGuestBvhLeafPlan,
    output: *mut NeoGuestBufferRange,
    range_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let Some(bytes) = range_count.checked_mul(size_of::<NeoGuestBufferRange>()) else {
        return INVALID_ARGUMENT;
    };
    let inputs = [(plan.cast(), size_of::<NeoGuestBvhLeafPlan>())];
    if !topology_storage_valid(&inputs, output.cast(), bytes, error, error_cap) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if plan.is_null() || !plan.is_aligned() || output.is_null() || !output.is_aligned() {
            return Err((
                INVALID_ARGUMENT,
                "invalid BVH leaf plan or range output".into(),
            ));
        }
        let writes = unsafe { &*plan }.plan.writes();
        if range_count != writes.len() {
            return Err((
                INVALID_ARGUMENT,
                "BVH leaf span array differs from the sealed count".into(),
            ));
        }
        for (index, &range) in writes.iter().enumerate() {
            unsafe { output.add(index).write(leaf_range(range)) };
        }
        Ok(())
    })
}

/// # Safety
/// The renderer and plan are live and the renderer is serialized. Output and
/// error storage are writable and disjoint from each other and both inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_bvh_leaf(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestBvhLeafPlan,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let inputs = [
        (renderer.cast_const().cast(), size_of::<NeoRenderer>()),
        (plan.cast(), size_of::<NeoGuestBvhLeafPlan>()),
    ];
    if !topology_storage_valid(&inputs, output, output_bytes, error, error_cap) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || plan.is_null()
            || !plan.is_aligned()
            || output.is_null()
        {
            return Err((
                INVALID_ARGUMENT,
                "invalid renderer, BVH leaf plan or output".into(),
            ));
        }
        let plan = unsafe { &*plan };
        if plan.bytes != output_bytes {
            return Err((
                INVALID_ARGUMENT,
                "BVH leaf output differs from its sealed extents".into(),
            ));
        }
        let device = unsafe { &*renderer }.platform.device();
        let gpu_error = |message: String| (GPU_ERROR, message);
        let context = device.context().map_err(gpu_error)?;
        let completed = leaf::execute(device, &context, &plan.plan).map_err(gpu_error)?;
        let expected = plan.plan.writes();
        if completed.len() != expected.len()
            || completed.iter().zip(expected).any(|(result, range)| {
                result.address != range.address || result.bytes.len() as u64 != range.bytes
            })
        {
            return Err(gpu_error(
                "BVH leaf result differs from its sealed spans".into(),
            ));
        }
        let mut offset = 0;
        for result in completed {
            unsafe {
                ptr::copy_nonoverlapping(
                    result.bytes.as_ptr(),
                    output.add(offset),
                    result.bytes.len(),
                )
            };
            offset += result.bytes.len();
        }
        Ok(())
    })
}

/// # Safety
/// The plan was returned by prepare and has not yet been destroyed. The caller
/// must finish all uses of the plan before releasing it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_bvh_leaf_plan(plan: *mut NeoGuestBvhLeafPlan) {
    if !plan.is_null() && plan.is_aligned() {
        unsafe { drop(Box::from_raw(plan)) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bvh_dispatch_preserves_registers_beyond_the_image_request() {
        let mut request = NeoGuestBvhDispatchRequest {
            struct_size: size_of::<NeoGuestBvhDispatchRequest>() as u32,
            groups: [271, 1, 1],
            threads: [64, 1, 1],
            initiator: 0x41,
            rsrc1: 0x402c_0288,
            rsrc2: 0x9c,
            rsrc3: 0,
            user_data: std::array::from_fn(|index| 0x3000 + index as u32),
        };
        let code = [0xbf81_0000_u32];
        let (dispatch, shader) =
            unsafe { read_dispatch::<4, 1>(&request, code.as_ptr(), 1) }.unwrap();
        assert_eq!(dispatch.user_data, request.user_data);
        assert_eq!(shader, code);

        request.struct_size -= 3 * size_of::<u32>() as u32;
        let failure = unsafe { read_dispatch::<4, 1>(&request, code.as_ptr(), 1) }
            .err()
            .unwrap();
        assert_eq!(failure.0, INVALID_ARGUMENT);
    }
}
