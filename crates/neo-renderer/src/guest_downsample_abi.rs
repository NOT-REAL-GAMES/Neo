use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_image_ops_abi::{
    NeoGuestImageOpRequest, overlaps_output, read_arguments, read_span,
};
use crate::guest_rectangle::invalid;
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestReadRange, NeoRenderer, call,
};
use neo_amd::hw::{
    guest_downsample::{self, CONSTANTS_BYTES, MipView, Request, Views, rgba16f},
    guest_resources::{Access, GuestSpan},
    tile,
};
use std::{ffi::c_char, ops::Range, ptr};

const MIN_OUTPUTS: usize = 2;
const MAX_OUTPUTS: usize = 4;
const RGBA_BYTES: usize = 4;
const COLOR_SIDE: u32 = 2048;
const COLOR_MIPS: u32 = 12;
const RGBA8_UNORM: u32 = 56;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestMipView {
    pub level: u32,
    pub side: u32,
    pub data: NeoGuestBufferRange,
    pub metadata: NeoGuestBufferRange,
}

impl From<MipView> for NeoGuestMipView {
    fn from(view: MipView) -> Self {
        Self {
            level: view.level,
            side: view.side,
            data: view.data.into(),
            metadata: view
                .metadata
                .map_or_else(NeoGuestBufferRange::default, Into::into),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestDownsampleViews {
    pub color_allocation: NeoGuestBufferRange,
    pub metadata_allocation: NeoGuestBufferRange,
    pub source: NeoGuestMipView,
    pub output_count: u32,
    pub reserved: u32,
    pub outputs: [NeoGuestMipView; MAX_OUTPUTS],
}

impl TryFrom<Views> for NeoGuestDownsampleViews {
    type Error = Failure;

    fn try_from(views: Views) -> Result<Self, Self::Error> {
        let output_count = views.outputs.len();
        let mut outputs = [NeoGuestMipView::default(); MAX_OUTPUTS];
        let active = outputs.get_mut(..output_count).ok_or((
            INTERNAL_ERROR,
            "downsample returned too many mip views".into(),
        ))?;
        for (slot, view) in active.iter_mut().zip(views.outputs) {
            *slot = view.into();
        }
        Ok(Self {
            color_allocation: views.color_allocation.into(),
            metadata_allocation: views.metadata_allocation.into(),
            source: views.source.into(),
            output_count: output_count as u32,
            reserved: 0,
            outputs,
        })
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestMipWriteRange {
    pub level: u32,
    pub reserved: u32,
    pub address: u64,
    pub bytes: *mut u8,
    pub size: usize,
}

struct DownsampleArguments<'a> {
    request: Request,
    code: Vec<u8>,
    srt: GuestSpan<'a>,
    constants: GuestSpan<'a>,
    views: Views,
}

unsafe fn read_downsample_arguments<'a>(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
    fp16: bool,
) -> Result<DownsampleArguments<'a>, Failure> {
    let (request, code, srt_bytes) = match code_dwords {
        192 => {
            let (request, code) = unsafe { read_arguments::<768>(request, code, code_dwords)? };
            (request, code.to_vec(), 168)
        }
        140 => {
            let (request, code) = unsafe { read_arguments::<560>(request, code, code_dwords)? };
            (request, code.to_vec(), 136)
        }
        80 => {
            let (request, code) = unsafe { read_arguments::<320>(request, code, code_dwords)? };
            (request, code.to_vec(), 104)
        }
        _ => {
            return Err((
                INVALID_ARGUMENT,
                "unsupported downsample shader size".into(),
            ));
        }
    };
    let request = Request {
        groups: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        user_data: [request.user_data[0], request.user_data[1]],
    };
    let srt = unsafe { read_span(srt, srt_bytes)? };
    let constants = unsafe { read_span(constants, CONSTANTS_BYTES)? };
    let check = if fp16 {
        rgba16f::validate
    } else {
        guest_downsample::validate
    };
    let views =
        check(&request, &code, srt, constants).map_err(|message| (INVALID_ARGUMENT, message))?;
    Ok(DownsampleArguments {
        request,
        code,
        srt,
        constants,
        views,
    })
}

fn rgba_bytes(view: &MipView) -> usize {
    let side = view.side as usize;
    side * side * RGBA_BYTES
}

/// # Safety
/// The request and bound code and resource spans stay readable throughout the
/// call. The views and error buffers are writable and disjoint from all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_fp16_mips(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
    output: *mut NeoGuestDownsampleViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err(invalid("RGBA16F mips require a views output"));
        }
        let args =
            unsafe { read_downsample_arguments(request, code, code_dwords, srt, constants, true) }?;
        let views = NeoGuestDownsampleViews::try_from(args.views)?;
        unsafe { output.write(views) };
        Ok(())
    })
}

/// # Safety
/// The renderer is serialized. All input structs and resource spans remain
/// readable. Initialized guest storage is writable and disjoint from every
/// argument. The error buffer is independently writable for its declared size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_fp16_mips(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
    guest_storage: *mut u8,
    storage_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(guest_storage, storage_bytes, error.cast(), error_cap) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || guest_storage.is_null()
            || storage_bytes != rgba16f::ALLOCATION_BYTES
        {
            return Err(invalid(
                "RGBA16F mips need a renderer and complete physical backing",
            ));
        }
        let args =
            unsafe { read_downsample_arguments(request, code, code_dwords, srt, constants, true) }?;
        let ranges = [
            (renderer.cast_const().cast(), size_of::<NeoRenderer>()),
            (request.cast(), size_of::<NeoGuestImageOpRequest>()),
            (code.cast(), rgba16f::SHADER_BYTES),
            (srt.cast(), size_of::<NeoGuestReadRange>()),
            (constants.cast(), size_of::<NeoGuestReadRange>()),
            (args.srt.bytes.as_ptr(), args.srt.bytes.len()),
            (args.constants.bytes.as_ptr(), args.constants.bytes.len()),
        ];
        if ranges
            .into_iter()
            .any(|(address, bytes)| host_overlap(guest_storage, storage_bytes, address, bytes))
        {
            return Err(invalid("RGBA16F mip backing overlaps another argument"));
        }
        let device = unsafe { &*renderer }.platform.device();
        let storage = GuestSpan {
            guest_va: args.views.color_allocation.start,
            bytes: unsafe { std::slice::from_raw_parts(guest_storage, storage_bytes) },
            access: Access::ReadOnly,
        };
        let result = rgba16f::execute(
            device,
            &args.request,
            &args.code,
            args.srt,
            args.constants,
            storage,
        )
        .map_err(|message| (GPU_ERROR, message))?;
        if result.len() != storage_bytes {
            return Err((
                INTERNAL_ERROR,
                "native RGBA16F mip allocation is incomplete".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(result.as_ptr(), guest_storage, storage_bytes) };
        Ok(())
    })
}

fn overlaps(left: &Range<usize>, right: &Range<usize>) -> bool {
    left.start < right.end && right.start < left.end
}

fn check_outputs(
    outputs: &[NeoGuestMipWriteRange],
    expected: &[MipView],
    inputs: [&[u8]; 3],
) -> Result<(), Failure> {
    if outputs.len() != expected.len() || !(MIN_OUTPUTS..=MAX_OUTPUTS).contains(&outputs.len()) {
        return Err((
            INVALID_ARGUMENT,
            "wrong number of downsample outputs".into(),
        ));
    }
    let descriptors_begin = outputs.as_ptr().addr();
    let descriptor_range = descriptors_begin..descriptors_begin + std::mem::size_of_val(outputs);
    let mut checked = [const { 0..0 }; MAX_OUTPUTS];
    for (index, (output, view)) in outputs.iter().zip(expected).enumerate() {
        if output.level != view.level
            || output.reserved != 0
            || output.address != view.data.start
            || output.size != rgba_bytes(view)
            || output.bytes.is_null()
        {
            return Err((
                INVALID_ARGUMENT,
                format!("invalid output span for downsample mip {}", view.level),
            ));
        }
        let start = output.bytes.addr();
        let end = start.checked_add(output.size).ok_or((
            INVALID_ARGUMENT,
            "downsample output address overflows".into(),
        ))?;
        let range = start..end;
        if overlaps(&range, &descriptor_range)
            || checked[..index].iter().any(|other| overlaps(other, &range))
            || inputs
                .iter()
                .any(|input| overlaps_output(input, output.bytes, output.size))
        {
            return Err((
                INVALID_ARGUMENT,
                "downsample host output spans overlap".into(),
            ));
        }
        checked[index] = range;
    }
    Ok(())
}

/// # Safety
/// The request, code, SRT and constants must stay readable. Output and error
/// must be writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_downsample(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
    output: *mut NeoGuestDownsampleViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err((INVALID_ARGUMENT, "invalid downsample views output".into()));
        }
        let args = unsafe {
            read_downsample_arguments(request, code, code_dwords, srt, constants, false)?
        };
        let views = NeoGuestDownsampleViews::try_from(args.views)?;
        unsafe { output.write(views) };
        Ok(())
    })
}

/// # Safety
/// The handle must be valid and calls serialized. Inputs must remain readable
/// and stable. Output and error memory must be writable and disjoint from
/// inputs, the renderer handle, and each other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_downsample(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
    source_rgba8: *const NeoGuestReadRange,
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
            || !(MIN_OUTPUTS..=MAX_OUTPUTS).contains(&output_count)
        {
            return Err((
                INVALID_ARGUMENT,
                "invalid downsample renderer or outputs".into(),
            ));
        }
        let args = unsafe {
            read_downsample_arguments(request, code, code_dwords, srt, constants, false)?
        };
        let source = unsafe { read_span(source_rgba8, rgba_bytes(&args.views.source))? };
        if source.guest_va != args.views.source.data.start {
            return Err((
                INVALID_ARGUMENT,
                "wrong downsample source data address".into(),
            ));
        }
        let outputs = unsafe { std::slice::from_raw_parts(outputs, output_count) };
        check_outputs(
            outputs,
            &args.views.outputs,
            [source.bytes, args.srt.bytes, args.constants.bytes],
        )?;
        let device = unsafe { &*renderer }.platform.device();
        let result = guest_downsample::execute(
            device,
            &args.request,
            &args.code,
            args.srt,
            args.constants,
            source,
        )
        .map_err(|message| (GPU_ERROR, message))?;
        if result.len() != args.views.outputs.len()
            || result
                .iter()
                .zip(&args.views.outputs)
                .any(|(mip, view)| &mip.view != view || mip.rgba8.len() != rgba_bytes(view))
        {
            return Err((
                INTERNAL_ERROR,
                "downsample returned incomplete mip outputs".into(),
            ));
        }
        for (mip, output) in result.iter().zip(outputs) {
            unsafe { ptr::copy_nonoverlapping(mip.rgba8.as_ptr(), output.bytes, output.size) };
        }
        Ok(())
    })
}

fn guest_color_layout() -> Result<tile::Layout, Failure> {
    let format =
        tile::format(RGBA8_UNORM).ok_or((INTERNAL_ERROR, "missing RGBA8 tile format".into()))?;
    let surface = tile::Surface::new_2d(
        tile::R_X_64KB,
        format,
        COLOR_SIDE,
        COLOR_SIDE,
        1,
        COLOR_MIPS,
    );
    tile::Layout::new(&surface).map_err(|message| (INTERNAL_ERROR, message))
}

/// # Safety
/// The RGBA input must stay readable. Tiled storage must be writable and
/// initialized. Both regions and the error buffer must be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_tile_guest_color_mip(
    level: u32,
    rgba: *const u8,
    rgba_bytes: usize,
    tiled: *mut u8,
    tiled_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if level >= COLOR_MIPS || rgba.is_null() || tiled.is_null() {
            return Err((INVALID_ARGUMENT, "invalid guest color mip or buffer".into()));
        }
        let layout = guest_color_layout()?;
        let mip = &layout.mips[level as usize];
        let expected_rgba = mip.cols as usize * mip.rows as usize * RGBA_BYTES;
        if rgba_bytes != expected_rgba || tiled_bytes != mip.size as usize {
            return Err((
                INVALID_ARGUMENT,
                "wrong guest color mip buffer length".into(),
            ));
        }
        let rgba = unsafe { std::slice::from_raw_parts(rgba, rgba_bytes) };
        if overlaps_output(rgba, tiled, tiled_bytes) {
            return Err((INVALID_ARGUMENT, "guest color mip buffers overlap".into()));
        }
        let tiled = unsafe { std::slice::from_raw_parts_mut(tiled, tiled_bytes) };
        for y in 0..mip.rows {
            for x in 0..mip.cols {
                let src = (y as usize * mip.cols as usize + x as usize) * RGBA_BYTES;
                let dst = (layout.offset(level, x, y, 0) - mip.offset) as usize;
                tiled[dst..dst + RGBA_BYTES].copy_from_slice(&rgba[src..src + RGBA_BYTES]);
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_spans_may_share_a_guest_tail_but_must_be_host_disjoint() {
        let mut bytes = [0u8; 32];
        let shared_tail = 0x20_0000..0x21_0000;
        let mip = |level| MipView {
            level,
            side: 1,
            data: shared_tail.clone(),
            metadata: None,
        };
        let expected = [mip(8), mip(9), mip(10), mip(11)];
        let outputs = std::array::from_fn::<_, 4, _>(|i| NeoGuestMipWriteRange {
            level: expected[i].level,
            reserved: 0,
            address: shared_tail.start,
            bytes: bytes[i * 4..].as_mut_ptr(),
            size: 4,
        });
        assert!(check_outputs(&outputs[..1], &expected[..1], [&[], &[], &[]]).is_err());
        for count in 2..=MAX_OUTPUTS {
            let mut outputs = outputs;
            let expected = &expected[..count];
            assert!(check_outputs(&outputs[..count], expected, [&[], &[], &[]]).is_ok());
            assert!(check_outputs(&outputs[..count], expected, [&bytes[..4], &[], &[]]).is_err());
            outputs[1].bytes = outputs[0].bytes;
            assert!(check_outputs(&outputs[..count], expected, [&[], &[], &[]]).is_err());
            outputs[1].bytes = bytes[4..].as_mut_ptr();
            outputs[1].level += 1;
            assert!(check_outputs(&outputs[..count], expected, [&[], &[], &[]]).is_err());
        }
    }

    #[test]
    #[ignore = "requires the captured a479 downsample shader"]
    fn captured_two_output_program_validates_the_checked_mip_views() {
        let code = std::fs::read(std::env::var_os("NEO_DOWNSAMPLE_TWO_SHADER").unwrap()).unwrap();
        assert_eq!(code.len(), 320);
        let code: Vec<_> = code
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();

        const COLOR: u64 = 0xfb_d036_0000;
        const DCC: u64 = 0xfb_d18c_0000;
        const SRT: u64 = 0x10_4b15_a548;
        const CONSTANTS: u64 = 0x10_4b15_a5b0;
        // Resource payloads are authored because this trace captures only the
        // shader and launch. The verified layout binds mip 5 and two tail mips.
        let tsharp = |level: u32, write_compress: bool| {
            [
                (COLOR >> 8) as u32,
                0xc380_0000 | (COLOR >> 40) as u32,
                0x01ff_c1ff,
                0x91b0_0fac | level << 16 | level << 12,
                0,
                0x0070_00b0,
                0x006b_0000 | u32::from(write_compress) << 20,
                (DCC >> 16) as u32,
            ]
        };
        let srt = [tsharp(5, false), tsharp(7, true), tsharp(6, true)]
            .into_iter()
            .flatten()
            .chain([CONSTANTS as u32, (CONSTANTS >> 32) as u32])
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let constants = [1.0f32 / 32.0, 1.0 / 32.0, 5.0, 0.0].map(f32::to_le_bytes);
        let mut srt = NeoGuestReadRange {
            address: SRT,
            bytes: srt.as_ptr(),
            size: srt.len(),
        };
        let constants = NeoGuestReadRange {
            address: CONSTANTS,
            bytes: constants.as_ptr().cast(),
            size: size_of_val(&constants),
        };
        let request = NeoGuestImageOpRequest {
            struct_size: size_of::<NeoGuestImageOpRequest>() as u32,
            groups: [4, 4, 1],
            threads: [8, 8, 1],
            initiator: 0x41,
            rsrc1: 0x402c_0142,
            rsrc2: 0x984,
            rsrc3: 0,
            user_data: [SRT as u32, (SRT >> 32) as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        };
        let validate = |srt, views: &mut NeoGuestDownsampleViews| unsafe {
            neo_renderer_validate_guest_downsample(
                &request,
                code.as_ptr(),
                code.len(),
                srt,
                &constants,
                views,
                ptr::null_mut(),
                0,
            )
        };
        let mut views = NeoGuestDownsampleViews::default();
        assert_eq!(validate(&srt, &mut views), crate::OK);
        let tail = NeoGuestBufferRange {
            address: COLOR,
            bytes: 0x10000,
        };
        assert_eq!(views.source.level, 5);
        assert_eq!(views.source.side, 64);
        assert_eq!(views.source.data, tail);
        assert_eq!(
            views.source.metadata,
            NeoGuestBufferRange {
                address: DCC,
                bytes: 0x1000
            }
        );
        assert_eq!(views.output_count, 2);
        for (output, level, side) in [(&views.outputs[0], 6, 32), (&views.outputs[1], 7, 16)] {
            assert_eq!((output.level, output.side), (level, side));
            assert_eq!(output.data, tail);
            assert_eq!(output.metadata, NeoGuestBufferRange::default());
        }
        assert_eq!(views.outputs[2..], [NeoGuestMipView::default(); 2]);

        let expected = views;
        srt.size -= 1;
        assert_eq!(validate(&srt, &mut views), INVALID_ARGUMENT);
        assert_eq!(views, expected);
    }

    #[test]
    fn writes_one_guest_mip_and_keeps_other_texels_in_the_tail() {
        let layout = guest_color_layout().unwrap();
        let mut tiled = vec![0xa5; 65536];
        let mut expected = tiled.clone();
        for (level, value) in [(5, 0x2b), (11, 0xe3), (7, 0x14)] {
            let mip = &layout.mips[level as usize];
            let rgba = vec![value; mip.cols as usize * mip.rows as usize * RGBA_BYTES];
            let status = unsafe {
                neo_renderer_tile_guest_color_mip(
                    level,
                    rgba.as_ptr(),
                    rgba.len(),
                    tiled.as_mut_ptr(),
                    tiled.len(),
                    ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(status, crate::OK);
            for y in 0..mip.rows {
                for x in 0..mip.cols {
                    let offset = layout.offset(level, x, y, 0) as usize;
                    expected[offset..offset + RGBA_BYTES].fill(value);
                }
            }
            assert_eq!(tiled, expected);
        }
        let status = unsafe {
            neo_renderer_tile_guest_color_mip(
                11,
                [1u8; 4].as_ptr(),
                4,
                tiled.as_mut_ptr(),
                tiled.len() - 1,
                ptr::null_mut(),
                0,
            )
        };
        assert_eq!(status, INVALID_ARGUMENT);
        assert_eq!(tiled, expected);
    }
}
