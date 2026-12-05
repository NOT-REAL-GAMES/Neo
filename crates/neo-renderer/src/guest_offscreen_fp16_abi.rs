//! Checked replay of the offscreen 128² RGBA16F draw.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_cull_abi::NeoGuestCullRead;
use crate::guest_rectangle::invalid;
use crate::{Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::{
    guest_offscreen_fp16::{self as fp16, GS_DWORDS, OUTPUT_BYTES, PS_DWORDS},
    tile,
};
use std::{
    ffi::{c_char, c_void},
    ptr, slice,
};

const SIDE: u32 = 128;
const PIXEL_BYTES: usize = 8;

#[repr(C)]
pub struct NeoGuestFp16Draw {
    gs_words: *const u32,
    gs_dwords: u64,
    ps_words: *const u32,
    ps_dwords: u64,
    ps_global: u64,
    ps_local: u64,
}

const _: () = assert!(size_of::<NeoGuestFp16Draw>() == 48);

unsafe fn bindings(
    draw: *const NeoGuestFp16Draw,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
) -> Result<fp16::Plan, Failure> {
    if draw.is_null() || !draw.is_aligned() {
        return Err(invalid("missing RGBA16F draw request"));
    }
    let draw = unsafe { &*draw };
    if draw.gs_words.is_null()
        || !draw.gs_words.is_aligned()
        || draw.gs_dwords != GS_DWORDS as u64
        || draw.ps_words.is_null()
        || !draw.ps_words.is_aligned()
        || draw.ps_dwords != PS_DWORDS as u64
    {
        return Err(invalid("invalid RGBA16F shader spans"));
    }
    let read = read.ok_or_else(|| invalid("RGBA16F draw requires the checked ordered reader"))?;
    fp16::plan(
        &fp16::Request {
            geometry: unsafe { slice::from_raw_parts(draw.gs_words, GS_DWORDS) },
            pixel: unsafe { slice::from_raw_parts(draw.ps_words, PS_DWORDS) },
            ps_global: draw.ps_global,
            ps_local: draw.ps_local,
        },
        |address, target| {
            let size = target.len();
            if unsafe { read(user, address, target.as_mut_ptr(), size) } == 1 {
                Ok(())
            } else {
                Err(format!(
                    "RGBA16F draw lost checked guest range {address:#x}+{size:#x}"
                ))
            }
        },
    )
    .map_err(invalid)
}

fn copy_pixels(layout: &tile::Layout, source: &[u8], target: &mut [u8], detile: bool) {
    let base = layout.mips[0].offset;
    for y in 0..SIDE {
        for x in 0..SIDE {
            let tiled = (layout.offset(0, x, y, 0) - base) as usize;
            let linear = ((y * SIDE + x) as usize) * PIXEL_BYTES;
            let (from, to) = if detile {
                (tiled, linear)
            } else {
                (linear, tiled)
            };
            target[to..to + PIXEL_BYTES].copy_from_slice(&source[from..from + PIXEL_BYTES]);
        }
    }
}

/// # Safety
/// The draw, code, and exact callback snapshots are readable throughout the
/// call. The callback is synchronous and cannot unwind through FFI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_fp16_draw(
    draw: *const NeoGuestFp16Draw,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        unsafe { bindings(draw, read, user) }?;
        Ok(())
    })
}

/// # Safety
/// The renderer is serialized. The shaders and checked callback remain valid.
/// The initialized physical mip and the error buffer are independently
/// writable and disjoint from every input and the renderer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_fp16_draw(
    renderer: *mut NeoRenderer,
    draw: *const NeoGuestFp16Draw,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    guest_mip0: *mut u8,
    mip0_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(guest_mip0, mip0_bytes, error.cast(), error_cap) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || draw.is_null()
            || !draw.is_aligned()
            || guest_mip0.is_null()
            || mip0_bytes != OUTPUT_BYTES
        {
            return Err(invalid("RGBA16F draw needs a complete writable mip zero"));
        }
        let inputs = unsafe { &*draw };
        let ranges = [
            (renderer.cast_const().cast(), size_of::<NeoRenderer>()),
            (draw.cast(), size_of::<NeoGuestFp16Draw>()),
            (inputs.gs_words.cast(), GS_DWORDS * size_of::<u32>()),
            (inputs.ps_words.cast(), PS_DWORDS * size_of::<u32>()),
        ];
        if ranges
            .into_iter()
            .any(|(base, bytes)| host_overlap(guest_mip0, mip0_bytes, base, bytes))
        {
            return Err(invalid("RGBA16F target overlaps another argument"));
        }
        let plan = unsafe { bindings(draw, read, user) }?;
        let internal = |message| (INTERNAL_ERROR, message);
        let format =
            tile::format(71).ok_or_else(|| internal("RGBA16F tile format unavailable".into()))?;
        let layout = tile::Layout::new(&tile::Surface::new_2d(
            tile::R_X_64KB,
            format,
            SIDE,
            SIDE,
            1,
            7,
        ))
        .map_err(internal)?;
        if layout.mips[0].offset != 0x10000 || layout.mips[0].size != OUTPUT_BYTES as u64 {
            return Err(internal(
                "RGBA16F target has an unexpected mip-zero tile layout".into(),
            ));
        }
        let initial = unsafe { slice::from_raw_parts(guest_mip0, mip0_bytes) };
        let mut linear = vec![0; OUTPUT_BYTES];
        copy_pixels(&layout, initial, &mut linear, true);
        let device = unsafe { &*renderer }.platform.device();
        let rendered =
            fp16::execute(device, &plan, &linear).map_err(|message| (GPU_ERROR, message))?;
        if rendered.len() != OUTPUT_BYTES {
            return Err(internal(
                "native RGBA16F draw returned an incomplete mip".into(),
            ));
        }
        let mut tiled = initial.to_vec();
        copy_pixels(&layout, &rendered, &mut tiled, false);
        unsafe { ptr::copy_nonoverlapping(tiled.as_ptr(), guest_mip0, mip0_bytes) };
        Ok(())
    })
}
