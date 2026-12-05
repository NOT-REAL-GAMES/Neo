//! Native replay of the scene's three-target fullscreen atlas draw.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_rectangle::invalid;
use crate::{Failure, GPU_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::gfx::{
    NggStartupMrtDraw, STARTUP_MRT_GS_DWORDS, STARTUP_MRT_PLANE_BYTES, STARTUP_MRT_PS_DWORDS,
    STARTUP_MRT_VERTEX_BYTES, execute_startup_mrt, validate_startup_mrt,
};
use std::{ffi::c_char, ptr, slice};

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestColorAtlasDraw {
    gs_words: *const u32,
    gs_dwords: u64,
    ps_words: *const u32,
    ps_dwords: u64,
    vertex_data: *const u8,
    vertex_bytes: u64,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestColorAtlasOutput {
    rgba: [*mut u8; 3],
    rgba_sizes: [u64; 3],
}

const _: () = assert!(size_of::<NeoGuestColorAtlasDraw>() == 48);
const _: () = assert!(size_of::<NeoGuestColorAtlasOutput>() == 48);

impl NeoGuestColorAtlasDraw {
    fn spans(self) -> [(*const u8, usize); 3] {
        [
            (
                self.gs_words.cast(),
                STARTUP_MRT_GS_DWORDS * size_of::<u32>(),
            ),
            (
                self.ps_words.cast(),
                STARTUP_MRT_PS_DWORDS * size_of::<u32>(),
            ),
            (self.vertex_data, STARTUP_MRT_VERTEX_BYTES),
        ]
    }

    unsafe fn bindings(&self) -> Result<NggStartupMrtDraw<'_>, Failure> {
        if self.gs_words.is_null()
            || !self.gs_words.is_aligned()
            || self.gs_dwords != STARTUP_MRT_GS_DWORDS as u64
            || self.ps_words.is_null()
            || !self.ps_words.is_aligned()
            || self.ps_dwords != STARTUP_MRT_PS_DWORDS as u64
            || self.vertex_data.is_null()
            || self.vertex_bytes != STARTUP_MRT_VERTEX_BYTES as u64
        {
            return Err(invalid("invalid guest color atlas shader or vertex spans"));
        }
        Ok(NggStartupMrtDraw {
            geometry: unsafe { slice::from_raw_parts(self.gs_words, STARTUP_MRT_GS_DWORDS) },
            pixel: unsafe { slice::from_raw_parts(self.ps_words, STARTUP_MRT_PS_DWORDS) },
            vertex_data: unsafe {
                slice::from_raw_parts(self.vertex_data, STARTUP_MRT_VERTEX_BYTES)
            },
        })
    }
}

/// # Safety
/// The draw and its shader and vertex spans must remain readable for the call.
/// The error buffer must be writable and disjoint from those inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_color_atlas(
    draw: *const NeoGuestColorAtlasDraw,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(
        draw.cast(),
        size_of::<NeoGuestColorAtlasDraw>(),
        error.cast(),
        error_cap,
    ) {
        return INVALID_ARGUMENT;
    }
    let draw = (!draw.is_null() && draw.is_aligned()).then(|| unsafe { draw.read() });
    if draw.is_some_and(|draw| {
        draw.spans()
            .into_iter()
            .any(|(input, len)| host_overlap(input, len, error.cast(), error_cap))
    }) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let draw = draw.ok_or_else(|| invalid("missing guest color atlas draw"))?;
        validate_startup_mrt(&unsafe { draw.bindings() }?).map_err(invalid)
    })
}

/// # Safety
/// All argument structs and inputs must remain readable for the call. The live
/// renderer must be serialized. The three output planes and error buffer must
/// be writable and disjoint from each other and all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_color_atlas(
    renderer: *mut NeoRenderer,
    draw: *const NeoGuestColorAtlasDraw,
    output: *const NeoGuestColorAtlasOutput,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let arguments = [
        (renderer.cast_const().cast(), size_of::<NeoRenderer>()),
        (draw.cast(), size_of::<NeoGuestColorAtlasDraw>()),
        (output.cast(), size_of::<NeoGuestColorAtlasOutput>()),
    ];
    if arguments
        .iter()
        .any(|&(input, len)| host_overlap(input, len, error.cast(), error_cap))
    {
        return INVALID_ARGUMENT;
    }
    let draw = (!draw.is_null() && draw.is_aligned()).then(|| unsafe { draw.read() });
    let output = (!output.is_null() && output.is_aligned()).then(|| unsafe { output.read() });
    if draw.is_some_and(|draw| {
        draw.spans()
            .into_iter()
            .any(|(input, len)| host_overlap(input, len, error.cast(), error_cap))
    }) || output.is_some_and(|output| {
        output
            .rgba
            .into_iter()
            .zip(output.rgba_sizes)
            .any(|(base, len)| host_overlap(base, len as usize, error.cast(), error_cap))
    }) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() {
            return Err(invalid("missing guest color atlas renderer"));
        }
        let draw = draw.ok_or_else(|| invalid("missing guest color atlas draw"))?;
        let output = output.ok_or_else(|| invalid("missing guest color atlas output"))?;
        let bindings = unsafe { draw.bindings() }?;
        let bytes = STARTUP_MRT_PLANE_BYTES;
        if output.rgba_sizes != [bytes as u64; 3] || output.rgba.iter().any(|plane| plane.is_null())
        {
            return Err(invalid(
                "guest color atlas needs three complete RGBA8 output planes",
            ));
        }
        for (index, plane) in output.rgba.into_iter().enumerate() {
            if arguments
                .into_iter()
                .chain(draw.spans())
                .chain(
                    output.rgba[..index]
                        .iter()
                        .map(|previous| (previous.cast_const(), bytes)),
                )
                .any(|(input, len)| host_overlap(plane, bytes, input, len))
            {
                return Err(invalid(
                    "guest color atlas output overlaps another argument",
                ));
            }
        }
        validate_startup_mrt(&bindings).map_err(invalid)?;
        let device = unsafe { &*renderer }.platform.device();
        let planes =
            execute_startup_mrt(device, &bindings).map_err(|message| (GPU_ERROR, message))?;
        if planes.iter().any(|plane| plane.len() != bytes) {
            return Err((
                GPU_ERROR,
                "native color atlas returned an incomplete output".into(),
            ));
        }
        for (plane, destination) in planes.iter().zip(output.rgba) {
            unsafe { ptr::copy_nonoverlapping(plane.as_ptr(), destination, bytes) };
        }
        Ok(())
    })
}
