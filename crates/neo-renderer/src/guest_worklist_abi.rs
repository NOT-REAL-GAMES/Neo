use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_image_ops_abi::{
    NeoGuestImageOpRequest, overlaps_output, read_arguments, read_span,
};
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestReadRange, NeoRenderer, call,
};
use neo_amd::hw::{
    guest_packed_grid_concat as concat, guest_packed_grid_d16_accumulate as d16_accumulate,
    guest_packed_grid_d16_copy as d16_copy, guest_packed_grid_followup as followup,
    guest_packed_grid_gather as gather, guest_packed_grid_half_dot as half_dot,
    guest_packed_grid_initializer as initializer, guest_packed_grid_permutation as permutation,
    guest_packed_grid_pointwise as pointwise, guest_packed_grid_project as project,
    guest_packed_grid_reduce as reduce, guest_packed_grid_scalar_project as scalar_project,
    guest_packed_grid_scatter as scatter, guest_packed_grid_small_project as small_project,
    guest_resources::{Access, GuestSpan},
    guest_worklist::{self, ARGS_BYTES, Request},
};
use std::{ffi::c_char, ops::Range, ptr};

const MAX_RANGES: usize = 4;
const REDUCE_DWORDS: usize = reduce::SHADER_BYTES / size_of::<u32>();
const PROJECT_DWORDS: usize = project::SHADER_BYTES / size_of::<u32>();
const GATHER_DWORDS: usize = gather::SHADER_BYTES / size_of::<u32>();
const POINTWISE_DWORDS: usize = pointwise::SHADER_BYTES / size_of::<u32>();
const SMALL_PROJECT_DWORDS: usize = small_project::SHADER_BYTES / size_of::<u32>();
const SCALAR_PROJECT_DWORDS: usize = scalar_project::SHADER_BYTES / size_of::<u32>();

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestWorklistViews {
    pub range_count: u32,
    pub reserved: u32,
    pub ranges: [NeoGuestBufferRange; MAX_RANGES],
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestWorklistBuffer {
    pub address: u64,
    pub bytes: *mut u8,
    pub size: usize,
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
            user_data: request.user_data[..6].try_into().unwrap(),
        }
    }
}

struct Arguments<'a> {
    request: Request,
    shader: Vec<u8>,
    srt: GuestSpan<'a>,
    constants: Option<GuestSpan<'a>>,
}

fn invalid(reason: &str) -> Failure {
    (INVALID_ARGUMENT, reason.into())
}

unsafe fn arguments<'a, const SHADER: usize>(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    srt_bytes: usize,
    constants: *const NeoGuestReadRange,
    constants_bytes: usize,
) -> Result<Arguments<'a>, Failure> {
    let (request, shader) = unsafe { read_arguments::<SHADER>(request, code, code_dwords)? };
    let srt = unsafe { read_span(srt, srt_bytes)? };
    let constants = match constants_bytes {
        0 if constants.is_null() => None,
        0 => return Err(invalid("initial work-list requires a null scalar span")),
        bytes => Some(unsafe { read_span(constants, bytes)? }),
    };
    Ok(Arguments {
        request: request.into(),
        shader: shader.to_vec(),
        srt,
        constants,
    })
}

unsafe fn direct_arguments<'a>(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
) -> Result<Arguments<'a>, Failure> {
    unsafe {
        match code_dwords {
            8 => arguments::<32>(request, code, code_dwords, srt, 16, constants, 0),
            12 => arguments::<48>(request, code, code_dwords, srt, 16, constants, 0),
            16 => {
                if srt.is_null() || !srt.is_aligned() {
                    return Err(invalid("missing or unaligned work-list SRT"));
                }
                let size = (*srt).size;
                if !matches!(size, 16 | 32) {
                    return Err(invalid("unsupported 16-DWORD work-list SRT extent"));
                }
                arguments::<64>(request, code, code_dwords, srt, size, constants, 0)
            }
            20 => arguments::<80>(request, code, code_dwords, srt, 16, constants, 0),
            24 => arguments::<96>(request, code, code_dwords, srt, 32, constants, 0),
            d16_copy::SHADER_DWORDS if !constants.is_null() => {
                arguments::<{ d16_copy::SHADER_DWORDS * size_of::<u32>() }>(
                    request,
                    code,
                    code_dwords,
                    srt,
                    d16_copy::SRT_BYTES,
                    constants,
                    d16_copy::SCALAR_BYTES,
                )
            }
            32 => arguments::<128>(request, code, code_dwords, srt, 32, constants, 0),
            POINTWISE_DWORDS => arguments::<{ pointwise::SHADER_BYTES }>(
                request,
                code,
                code_dwords,
                srt,
                pointwise::SRT_BYTES,
                constants,
                0,
            ),
            scatter::COPY_SHADER_DWORDS if !constants.is_null() => {
                arguments::<{ scatter::COPY_SHADER_DWORDS * size_of::<u32>() }>(
                    request,
                    code,
                    code_dwords,
                    srt,
                    scatter::COPY_SRT_BYTES,
                    constants,
                    scatter::COPY_SCALAR_BYTES,
                )
            }
            scatter::SCALAR_COPY_SHADER_DWORDS => {
                arguments::<{ scatter::SCALAR_COPY_SHADER_DWORDS * size_of::<u32>() }>(
                    request,
                    code,
                    code_dwords,
                    srt,
                    scatter::COPY_SRT_BYTES,
                    constants,
                    scatter::SCALAR_COPY_SCALAR_BYTES,
                )
            }
            d16_accumulate::SHADER_DWORDS
                if !constants.is_null()
                    && constants.is_aligned()
                    && (*constants).size == d16_accumulate::SCALAR_BYTES =>
            {
                arguments::<{ d16_accumulate::SHADER_DWORDS * size_of::<u32>() }>(
                    request,
                    code,
                    code_dwords,
                    srt,
                    d16_accumulate::SRT_BYTES,
                    constants,
                    d16_accumulate::SCALAR_BYTES,
                )
            }
            scatter::ROW_COPY_SHADER_DWORDS => {
                arguments::<{ scatter::ROW_COPY_SHADER_DWORDS * size_of::<u32>() }>(
                    request,
                    code,
                    code_dwords,
                    srt,
                    scatter::COPY_SRT_BYTES,
                    constants,
                    scatter::COPY_SCALAR_BYTES,
                )
            }
            44 => arguments::<176>(request, code, code_dwords, srt, 48, constants, 0),
            scatter::SCATTER_SHADER_DWORDS => {
                arguments::<{ scatter::SCATTER_SHADER_DWORDS * size_of::<u32>() }>(
                    request,
                    code,
                    code_dwords,
                    srt,
                    scatter::SCATTER_SRT_BYTES,
                    constants,
                    scatter::SCATTER_SCALAR_BYTES,
                )
            }
            GATHER_DWORDS => arguments::<{ gather::SHADER_BYTES }>(
                request,
                code,
                code_dwords,
                srt,
                gather::SRT_BYTES,
                constants,
                gather::SCALAR_BYTES,
            ),
            half_dot::SHADER_DWORDS => arguments::<{ half_dot::SHADER_DWORDS * size_of::<u32>() }>(
                request,
                code,
                code_dwords,
                srt,
                half_dot::SRT_BYTES,
                constants,
                half_dot::SCALAR_BYTES,
            ),
            REDUCE_DWORDS => arguments::<{ reduce::SHADER_BYTES }>(
                request,
                code,
                code_dwords,
                srt,
                reduce::SRT_BYTES,
                constants,
                reduce::SCALAR_BYTES,
            ),
            PROJECT_DWORDS => arguments::<{ project::SHADER_BYTES }>(
                request,
                code,
                code_dwords,
                srt,
                project::SRT_BYTES,
                constants,
                project::SCALAR_BYTES,
            ),
            SMALL_PROJECT_DWORDS => arguments::<{ small_project::SHADER_BYTES }>(
                request,
                code,
                code_dwords,
                srt,
                small_project::SRT_BYTES,
                constants,
                small_project::SCALAR_BYTES,
            ),
            SCALAR_PROJECT_DWORDS => arguments::<{ scalar_project::SHADER_BYTES }>(
                request,
                code,
                code_dwords,
                srt,
                scalar_project::SRT_BYTES,
                constants,
                scalar_project::SCALAR_BYTES,
            ),
            initializer::SHADER_DWORDS => {
                arguments::<{ initializer::SHADER_DWORDS * size_of::<u32>() }>(
                    request,
                    code,
                    code_dwords,
                    srt,
                    initializer::SRT_BYTES,
                    constants,
                    initializer::SCALAR_BYTES,
                )
            }
            followup::ADD_SHADER_DWORDS => {
                arguments::<{ followup::ADD_SHADER_DWORDS * size_of::<u32>() }>(
                    request,
                    code,
                    code_dwords,
                    srt,
                    followup::ADD_SRT_BYTES,
                    constants,
                    followup::ADD_SCALAR_BYTES,
                )
            }
            followup::ACTIVATION_SHADER_DWORDS => {
                arguments::<{ followup::ACTIVATION_SHADER_DWORDS * size_of::<u32>() }>(
                    request,
                    code,
                    code_dwords,
                    srt,
                    followup::ACTIVATION_SRT_BYTES,
                    constants,
                    followup::ACTIVATION_SCALAR_BYTES,
                )
            }
            followup::TAIL_ADD_SHADER_DWORDS => {
                arguments::<{ followup::TAIL_ADD_SHADER_DWORDS * size_of::<u32>() }>(
                    request,
                    code,
                    code_dwords,
                    srt,
                    followup::TAIL_ADD_SRT_BYTES,
                    constants,
                    followup::TAIL_ADD_SCALAR_BYTES,
                )
            }
            permutation::SHADER_DWORDS => arguments::<{ permutation::SHADER_BYTES }>(
                request,
                code,
                code_dwords,
                srt,
                permutation::SRT_BYTES,
                constants,
                permutation::SCALAR_BYTES,
            ),
            concat::VECTOR_SHADER_DWORDS => {
                arguments::<{ concat::VECTOR_SHADER_DWORDS * size_of::<u32>() }>(
                    request,
                    code,
                    code_dwords,
                    srt,
                    concat::SRT_BYTES,
                    constants,
                    concat::SCALAR_BYTES,
                )
            }
            // Work-list Build has the same code length and a different scalar span.
            concat::SHADER_DWORDS
                if !constants.is_null()
                    && constants.is_aligned()
                    && (*constants).size == concat::SCALAR_BYTES =>
            {
                arguments::<{ concat::SHADER_BYTES }>(
                    request,
                    code,
                    code_dwords,
                    srt,
                    concat::SRT_BYTES,
                    constants,
                    concat::SCALAR_BYTES,
                )
            }
            340 => arguments::<1360>(request, code, code_dwords, srt, 40, constants, 44),
            512 => arguments::<2048>(request, code, code_dwords, srt, 56, constants, 48),
            _ => Err(invalid("unsupported direct work-list shader size")),
        }
    }
}

struct PackedGridStore {
    input_count: usize,
    output_slot: usize,
}

struct DirectLayout {
    ranges: Vec<Range<u64>>,
    packed: Option<PackedGridStore>,
}

fn packed_layout(mut inputs: Vec<Range<u64>>, output: Range<u64>) -> DirectLayout {
    let input_count = inputs.len();
    let output_slot = match inputs.iter().position(|range| *range == output) {
        Some(slot) => slot,
        None => {
            inputs.push(output);
            input_count
        }
    };
    DirectLayout {
        ranges: inputs,
        packed: Some(PackedGridStore {
            input_count,
            output_slot,
        }),
    }
}

fn direct_layout(args: &Arguments<'_>) -> Result<DirectLayout, Failure> {
    let dwords = args.shader.len() / size_of::<u32>();
    let gpu_input = |message| (INVALID_ARGUMENT, message);
    if let Some(scalar) = args.constants
        && dwords == d16_accumulate::SHADER_DWORDS
        && scalar.bytes.len() == d16_accumulate::SCALAR_BYTES
    {
        let layout = d16_accumulate::validate(&args.request, &args.shader, args.srt, scalar)
            .map_err(gpu_input)?;
        return Ok(packed_layout(
            vec![layout.source, layout.output.clone()],
            layout.output,
        ));
    }
    if dwords == POINTWISE_DWORDS {
        let layout =
            pointwise::validate(&args.request, &args.shader, args.srt).map_err(gpu_input)?;
        return Ok(packed_layout(layout.inputs, layout.output));
    }
    if let Some(scalar) = args.constants
        && matches!(
            dwords,
            scatter::COPY_SHADER_DWORDS
                | scatter::SCATTER_SHADER_DWORDS
                | scatter::ROW_COPY_SHADER_DWORDS
                | scatter::SCALAR_COPY_SHADER_DWORDS
        )
    {
        let layout =
            scatter::validate(&args.request, &args.shader, args.srt, scalar).map_err(gpu_input)?;
        return Ok(packed_layout(layout.inputs, layout.output));
    }
    if let Some(scalar) = args.constants {
        if dwords == d16_copy::SHADER_DWORDS {
            let layout = d16_copy::validate(&args.request, &args.shader, args.srt, scalar)
                .map_err(gpu_input)?;
            return Ok(packed_layout(vec![layout.source], layout.output));
        }
        if dwords == half_dot::SHADER_DWORDS {
            let layout = half_dot::validate(&args.request, &args.shader, args.srt, scalar)
                .map_err(gpu_input)?;
            return Ok(packed_layout(
                vec![layout.vector, layout.matrix],
                layout.output,
            ));
        }
        if dwords == initializer::SHADER_DWORDS {
            let layout = initializer::describe(&args.request, &args.shader, args.srt, scalar)
                .map_err(gpu_input)?;
            return Ok(DirectLayout {
                ranges: vec![layout.asset, layout.seed, layout.work, layout.output],
                packed: None,
            });
        }
        if dwords == permutation::SHADER_DWORDS {
            let layout = permutation::validate(&args.request, &args.shader, args.srt, scalar)
                .map_err(gpu_input)?;
            return Ok(packed_layout(layout.inputs, layout.output));
        }
        if matches!(dwords, concat::SHADER_DWORDS | concat::VECTOR_SHADER_DWORDS)
            && scalar.bytes.len() == concat::SCALAR_BYTES
        {
            let layout = concat::validate(&args.request, &args.shader, args.srt, scalar)
                .map_err(gpu_input)?;
            return Ok(packed_layout(layout.inputs, layout.output));
        }
    }
    if matches!(
        dwords,
        REDUCE_DWORDS
            | PROJECT_DWORDS
            | SMALL_PROJECT_DWORDS
            | SCALAR_PROJECT_DWORDS
            | GATHER_DWORDS
            | followup::ADD_SHADER_DWORDS
            | followup::ACTIVATION_SHADER_DWORDS
            | followup::TAIL_ADD_SHADER_DWORDS
    ) {
        let scalar = args
            .constants
            .ok_or_else(|| invalid("packed grid needs a scalar snapshot"))?;
        if dwords == REDUCE_DWORDS {
            let layout = reduce::validate(&args.request, &args.shader, args.srt, scalar)
                .map_err(gpu_input)?;
            return Ok(packed_layout(layout.inputs, layout.output));
        }
        if dwords == PROJECT_DWORDS {
            let layout = project::validate(&args.request, &args.shader, args.srt, scalar)
                .map_err(gpu_input)?;
            return Ok(packed_layout(layout.inputs, layout.output));
        }
        if dwords == GATHER_DWORDS {
            let layout = gather::validate(&args.request, &args.shader, args.srt, scalar)
                .map_err(gpu_input)?;
            return Ok(packed_layout(layout.inputs, layout.output));
        }
        if dwords == SMALL_PROJECT_DWORDS {
            let layout = small_project::validate(&args.request, &args.shader, args.srt, scalar)
                .map_err(gpu_input)?;
            return Ok(packed_layout(layout.inputs, layout.output));
        }
        if dwords == SCALAR_PROJECT_DWORDS {
            let layout = scalar_project::validate(&args.request, &args.shader, args.srt, scalar)
                .map_err(gpu_input)?;
            return Ok(packed_layout(layout.inputs, layout.output));
        }
        let layout =
            followup::validate(&args.request, &args.shader, args.srt, scalar).map_err(gpu_input)?;
        return Ok(packed_layout(layout.inputs, layout.output));
    }
    let ranges = guest_worklist::validate(&args.request, &args.shader, args.srt, args.constants)
        .map_err(gpu_input)?;
    Ok(DirectLayout {
        ranges,
        packed: None,
    })
}

fn views(ranges: Vec<Range<u64>>) -> Result<NeoGuestWorklistViews, Failure> {
    let mut result = NeoGuestWorklistViews {
        range_count: ranges.len() as u32,
        ..Default::default()
    };
    if ranges.len() > result.ranges.len() {
        return Err((INTERNAL_ERROR, "work-list returned too many ranges".into()));
    }
    for (slot, range) in result.ranges.iter_mut().zip(ranges) {
        *slot = range.into();
    }
    Ok(result)
}

/// # Safety
/// Inputs must be readable and stable. Output and error buffers must be
/// writable and disjoint from every input and each other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_worklist(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
    output: *mut NeoGuestWorklistViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err(invalid("invalid direct work-list views output"));
        }
        let args = unsafe { direct_arguments(request, code, code_dwords, srt, constants)? };
        let ranges = direct_layout(&args)?.ranges;
        unsafe { output.write(views(ranges)?) };
        Ok(())
    })
}

/// # Safety
/// Inputs must be readable and stable. Storage must be initialized, writable
/// and disjoint from every input, all other storage, and the error buffer.
/// The renderer must be valid and calls serialized. Storage changes on success.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_worklist(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
    storage: *const NeoGuestWorklistBuffer,
    storage_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || storage.is_null()
            || !storage.is_aligned()
        {
            return Err(invalid("invalid renderer or work-list storage pointer"));
        }
        let args = unsafe { direct_arguments(request, code, code_dwords, srt, constants)? };
        let DirectLayout { ranges, packed } = direct_layout(&args)?;
        if storage_count != ranges.len() {
            return Err(invalid(
                "work-list storage count differs from the validated ranges",
            ));
        }
        let storage = unsafe { std::slice::from_raw_parts(storage, storage_count) };
        let mut before: Vec<GuestSpan<'_>> = Vec::with_capacity(storage_count);
        for (slot, range) in storage.iter().zip(&ranges) {
            if slot.bytes.is_null()
                || slot.address != range.start
                || slot.size as u64 != range.end - range.start
            {
                return Err(invalid(
                    "work-list storage does not match its validated range",
                ));
            }
            let overlaps = |span: GuestSpan<'_>| overlaps_output(span.bytes, slot.bytes, slot.size);
            if overlaps(args.srt)
                || args.constants.is_some_and(overlaps)
                || before.iter().copied().any(overlaps)
            {
                return Err(invalid("work-list storage and inputs overlap"));
            }
            before.push(GuestSpan {
                guest_va: slot.address,
                bytes: unsafe { std::slice::from_raw_parts(slot.bytes, slot.size) },
                access: Access::ReadOnly,
            });
        }
        let device = unsafe { &*renderer }.platform.device();
        if let Some(packed) = packed {
            let inputs = &before[..packed.input_count];
            let output = if code_dwords == POINTWISE_DWORDS {
                pointwise::execute(device, &args.request, &args.shader, args.srt, inputs)
            } else {
                let scalar = args
                    .constants
                    .ok_or_else(|| invalid("packed grid needs a scalar snapshot"))?;
                let execute = match code_dwords {
                    REDUCE_DWORDS => reduce::execute,
                    PROJECT_DWORDS => project::execute,
                    SMALL_PROJECT_DWORDS => small_project::execute,
                    SCALAR_PROJECT_DWORDS => scalar_project::execute,
                    GATHER_DWORDS => gather::execute,
                    half_dot::SHADER_DWORDS => half_dot::execute,
                    d16_copy::SHADER_DWORDS => d16_copy::execute,
                    permutation::SHADER_DWORDS => permutation::execute,
                    concat::SHADER_DWORDS | concat::VECTOR_SHADER_DWORDS => concat::execute,
                    d16_accumulate::SHADER_DWORDS
                        if scalar.bytes.len() == d16_accumulate::SCALAR_BYTES =>
                    {
                        d16_accumulate::execute
                    }
                    scatter::COPY_SHADER_DWORDS
                    | scatter::SCATTER_SHADER_DWORDS
                    | scatter::ROW_COPY_SHADER_DWORDS
                    | scatter::SCALAR_COPY_SHADER_DWORDS => scatter::execute,
                    _ => followup::execute,
                };
                execute(
                    device,
                    &args.request,
                    &args.shader,
                    args.srt,
                    scalar,
                    inputs,
                )
            }
            .map_err(|message| (GPU_ERROR, message))?;
            drop(before);
            let slot = &storage[packed.output_slot];
            if output.len() != slot.size {
                return Err((
                    INTERNAL_ERROR,
                    "packed grid returned a different output window".into(),
                ));
            }
            unsafe { ptr::copy_nonoverlapping(output.as_ptr(), slot.bytes, slot.size) };
            return Ok(());
        }
        if code_dwords == initializer::SHADER_DWORDS {
            let scalar = args
                .constants
                .ok_or_else(|| invalid("packed grid initializer needs a scalar snapshot"))?;
            let output = initializer::execute(
                device,
                &args.request,
                &args.shader,
                args.srt,
                scalar,
                &before,
            )
            .map_err(|message| (GPU_ERROR, message))?;
            drop(before);
            let slots = &storage[2..];
            if output.len() != slots.len()
                || output
                    .iter()
                    .zip(slots)
                    .any(|(bytes, slot)| bytes.len() != slot.size)
            {
                return Err((
                    INTERNAL_ERROR,
                    "packed grid initializer returned different output windows".into(),
                ));
            }
            for (bytes, slot) in output.iter().zip(slots) {
                unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), slot.bytes, slot.size) };
            }
            return Ok(());
        }
        let output = guest_worklist::execute(
            device,
            &args.request,
            &args.shader,
            args.srt,
            args.constants,
            &before,
        )
        .map_err(|message| (GPU_ERROR, message))?;
        drop(before);
        if output.len() != storage.len()
            || output
                .iter()
                .zip(storage)
                .any(|(bytes, slot)| bytes.len() != slot.size)
        {
            return Err((INTERNAL_ERROR, "work-list result storage mismatch".into()));
        }
        for (bytes, slot) in output.iter().zip(storage) {
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), slot.bytes, slot.size) };
        }
        Ok(())
    })
}

/// # Safety
/// Inputs must be readable and stable. Output and error buffers must be
/// writable and disjoint from every input and each other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_check_guest_worklist_indirect(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
    args_address: u64,
    ordered_args: *const NeoGuestReadRange,
    output: *mut NeoGuestWorklistViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err(invalid("invalid indirect work-list views output"));
        }
        let args = unsafe { arguments::<704>(request, code, code_dwords, srt, 72, constants, 44)? };
        let ordered = if ordered_args.is_null() {
            None
        } else {
            Some(unsafe { read_span(ordered_args, ARGS_BYTES)? })
        };
        let ranges = guest_worklist::check_indirect(
            &args.request,
            &args.shader,
            args.srt,
            args.constants.unwrap(),
            args_address,
            ordered,
        )
        .map_err(|message| (INVALID_ARGUMENT, message))?;
        unsafe { output.write(views(ranges)?) };
        Ok(())
    })
}
