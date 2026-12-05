use crate::guest_image_ops_abi::{overlaps_output, read_span};
use crate::guest_rectangle::{invalid, word};
use crate::{Failure, GPU_ERROR, INTERNAL_ERROR, NeoGuestReadRange, NeoRenderer, call};
use neo_amd::hw::gfx::{ColorTargetFormat, draw_ngg_procedural};
use neo_amd::hw::guest_procedural_shader::{self, PARAMETER_BYTES, PARAMETER_OFFSET};
use neo_amd::hw::guest_resources::GuestSpan;
use neo_amd::hw::tile;
use std::{ffi::c_char, ptr};

const VA_LIMIT: u64 = 1 << 48;
const VSHARP_BYTES: usize = 16;
const PAYLOAD_END: u64 = (PARAMETER_OFFSET + PARAMETER_BYTES) as u64;
const GS_DWORDS: usize = 80;
const MAX_SIDE: u32 = 256;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestProceduralRequest {
    pub struct_size: u32,
    pub pipe_bank_xor: u32,
    pub gs_vsharp: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestProceduralTarget {
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub bytes_per_pixel: u32,
    pub shader_color_format: u32,
    pub shader_mask: u32,
    pub tight_bytes: u64,
    pub tiled_bytes: u64,
}

fn layout(
    width: u32,
    height: u32,
    format: u32,
    pipe_bank_xor: u32,
) -> Result<tile::Layout, Failure> {
    if !(1..=MAX_SIDE).contains(&width)
        || !(1..=MAX_SIDE).contains(&height)
        || !matches!(format, 23 | 29 | 36 | 71)
        || pipe_bank_xor & !0xcf != 0
    {
        return Err(invalid("unsupported guest procedural color layout"));
    }
    let format = tile::format(format).ok_or((INTERNAL_ERROR, "missing color format".into()))?;
    let mut surface = tile::Surface::new_2d(tile::R_X_64KB, format, width, height, 1, 1);
    surface.pipe_bank_xor = pipe_bank_xor;
    tile::Layout::new(&surface).map_err(invalid)
}

fn tight_bytes(surface: &tile::Surface) -> u64 {
    u64::from(surface.width) * u64::from(surface.height) * u64::from(surface.bytes)
}

fn check_parameters<'a>(
    root: u64,
    vsharp: GuestSpan<'_>,
    parameters: GuestSpan<'a>,
) -> Result<&'a [u8; PARAMETER_BYTES], Failure> {
    if vsharp.guest_va != root
        || root < 4096
        || !root.is_multiple_of(8)
        || root > VA_LIMIT - VSHARP_BYTES as u64
        || vsharp.bytes.len() != VSHARP_BYTES
    {
        return Err(invalid("invalid guest procedural GS V# snapshot"));
    }
    let [lo, hi, records, flags] = std::array::from_fn(|i| word(vsharp.bytes, i * 4));
    let base = u64::from(lo) | u64::from(hi & 0xffff) << 32;
    let stride_and_flags = hi >> 16;
    // Both scalar loads address bytes directly. The live V# has unit stride
    // and no swizzle, and its bounds cover both [0x10, 0x30) and [0x30, 0x34).
    let measured = stride_and_flags == 1 && records == 0x120 && flags == 0x3000_5004;
    let archived = matches!(stride_and_flags, 0 | 1) && matches!(flags, 0x0000_5204 | 0x3101_6fac);
    if !(archived || measured)
        || u64::from(records) < PAYLOAD_END
        || base < 4096
        || !base.is_multiple_of(4)
        || base > VA_LIMIT - u64::from(records)
    {
        return Err(invalid(
            "guest procedural GS V# is not a checked linear byte buffer",
        ));
    }
    let address = base + PARAMETER_OFFSET as u64;
    if parameters.guest_va != address || (root < base + PAYLOAD_END && address < root + 16) {
        return Err(invalid(
            "guest procedural GS parameters have invalid provenance",
        ));
    }
    parameters
        .bytes
        .try_into()
        .map_err(|_| invalid("guest procedural GS parameter size differs from its scalar reads"))
}

struct Draw<'a> {
    gs: &'a [u32],
    ps: &'a [u32],
    parameters: &'a [u8; PARAMETER_BYTES],
    target: NeoGuestProceduralTarget,
    layout: tile::Layout,
}

unsafe fn prepare<'a>(
    request: *const NeoGuestProceduralRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    vsharp: *const NeoGuestReadRange,
    parameters: *const NeoGuestReadRange,
) -> Result<Draw<'a>, Failure> {
    if request.is_null()
        || !request.is_aligned()
        || gs.is_null()
        || !gs.is_aligned()
        || gs_dwords != GS_DWORDS
        || ps.is_null()
        || !ps.is_aligned()
        || !matches!(ps_dwords, 112 | 224 | 240 | 352)
    {
        return Err(invalid(
            "invalid guest procedural request or shader arguments",
        ));
    }
    let size = unsafe { ptr::addr_of!((*request).struct_size).read() };
    if (size as usize) < size_of::<NeoGuestProceduralRequest>() {
        return Err(invalid("guest procedural request is too small"));
    }
    let request = unsafe { request.read() };
    let gs = unsafe { std::slice::from_raw_parts(gs, gs_dwords) };
    let ps = unsafe { std::slice::from_raw_parts(ps, ps_dwords) };
    let vsharp = unsafe { read_span(vsharp, VSHARP_BYTES)? };
    let parameters = unsafe { read_span(parameters, PARAMETER_BYTES)? };
    let parameters = check_parameters(request.gs_vsharp, vsharp, parameters)?;
    let shader = guest_procedural_shader::lower(gs, ps).map_err(invalid)?;
    let target = shader.target;
    let format = match target.format {
        ColorTargetFormat::Rg16Unorm => 23,
        ColorTargetFormat::Rg16Float => 29,
        ColorTargetFormat::R11G11B10Float => 36,
        ColorTargetFormat::Rgba16Float => 71,
        _ => {
            return Err((
                INTERNAL_ERROR,
                "unexpected procedural color encoding".into(),
            ));
        }
    };
    let layout = layout(target.width, target.height, format, request.pipe_bank_xor)?;
    Ok(Draw {
        gs,
        ps,
        parameters,
        target: NeoGuestProceduralTarget {
            width: target.width,
            height: target.height,
            format,
            bytes_per_pixel: target.format.bytes_per_pixel(),
            shader_color_format: target.shader_color_format,
            shader_mask: target.shader_mask,
            tight_bytes: tight_bytes(&layout.surface),
            tiled_bytes: layout.total_size,
        },
        layout,
    })
}

fn write_color(layout: &tile::Layout, tight: &[u8], tiled: &mut [u8]) -> Result<(), Failure> {
    let surface = &layout.surface;
    if tight.len() as u64 != tight_bytes(surface) || tiled.len() as u64 != layout.total_size {
        return Err(invalid(
            "procedural pixel spans differ from the checked layout",
        ));
    }
    let width = surface.width as usize;
    let bytes = surface.bytes as usize;
    for (index, pixel) in tight.chunks_exact(bytes).enumerate() {
        let offset = layout.offset(0, (index % width) as u32, (index / width) as u32, 0) as usize;
        tiled[offset..offset + bytes].copy_from_slice(pixel);
    }
    Ok(())
}

/// # Safety
/// Inputs must remain readable. The target and error buffers must be writable
/// and disjoint from each other and all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_procedural(
    request: *const NeoGuestProceduralRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    vsharp: *const NeoGuestReadRange,
    parameters: *const NeoGuestReadRange,
    target: *mut NeoGuestProceduralTarget,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if target.is_null() || !target.is_aligned() {
            return Err(invalid("invalid guest procedural target output"));
        }
        let draw = unsafe { prepare(request, gs, gs_dwords, ps, ps_dwords, vsharp, parameters)? };
        unsafe { target.write(draw.target) };
        Ok(())
    })
}

/// # Safety
/// The renderer must be live and serialized. Input pointers must stay readable.
/// Tiled storage and error must be writable, initialized, and disjoint from
/// the inputs, the renderer, and each other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_procedural(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestProceduralRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    vsharp: *const NeoGuestReadRange,
    parameters: *const NeoGuestReadRange,
    tiled: *mut u8,
    tiled_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || tiled.is_null() {
            return Err(invalid("invalid procedural renderer or target span"));
        }
        let draw = unsafe { prepare(request, gs, gs_dwords, ps, ps_dwords, vsharp, parameters)? };
        if tiled_bytes as u64 != draw.target.tiled_bytes {
            return Err(invalid("guest procedural target storage size is incorrect"));
        }
        let device = unsafe { &*renderer }.platform.device();
        let gpu = |message| (GPU_ERROR, message);
        let context = device.context().map_err(gpu)?;
        let tight = draw_ngg_procedural(device, &context, draw.gs, draw.ps, draw.parameters)
            .map_err(gpu)?;
        let storage = unsafe { std::slice::from_raw_parts_mut(tiled, tiled_bytes) };
        write_color(&draw.layout, &tight, storage)
    })
}

/// # Safety
/// Target and tight source must be readable. Tiled storage must be initialized
/// and writable. All input, output, and error spans must be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_tile_guest_procedural_color(
    target: *const NeoGuestProceduralTarget,
    pipe_bank_xor: u32,
    tight: *const u8,
    tight_size: usize,
    tiled: *mut u8,
    tiled_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if target.is_null() || !target.is_aligned() || tight.is_null() || tiled.is_null() {
            return Err(invalid("invalid procedural color tiling arguments"));
        }
        let target = unsafe { target.read() };
        let layout = layout(target.width, target.height, target.format, pipe_bank_xor)?;
        if target.bytes_per_pixel != layout.surface.bytes
            || target.tight_bytes != tight_bytes(&layout.surface)
            || target.tiled_bytes != layout.total_size
            || tight_size as u64 != target.tight_bytes
            || tiled_size as u64 != target.tiled_bytes
        {
            return Err(invalid(
                "procedural color tiling sizes differ from the checked layout",
            ));
        }
        let tight = unsafe { std::slice::from_raw_parts(tight, tight_size) };
        if overlaps_output(tight, tiled, tiled_size) {
            return Err(invalid("procedural color tiling spans overlap"));
        }
        let tiled = unsafe { std::slice::from_raw_parts_mut(tiled, tiled_size) };
        write_color(&layout, tight, tiled)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{INVALID_ARGUMENT, OK};

    const ROOT: u64 = 0x10_4b73_b7b8;
    const PAYLOAD: u64 = 0x10_4b73_b800;

    fn descriptor(stride: u32, records: u32, flags: u32) -> [u8; VSHARP_BYTES] {
        [
            PAYLOAD as u32,
            (PAYLOAD >> 32) as u32 | stride << 16,
            records,
            flags,
        ]
        .map(u32::to_le_bytes)
        .as_flattened()
        .try_into()
        .unwrap()
    }

    fn span(guest_va: u64, bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va,
            bytes,
            access: neo_amd::hw::guest_resources::Access::ReadOnly,
        }
    }

    #[test]
    fn procedural_parameter_proof_checks_the_exact_scalar_window() {
        let payload = [0xa8; PARAMETER_BYTES];
        for (stride, records, flags, supported) in [
            (1, 52, 0x5204, true),
            (0, 52, 0x3101_6fac, true),
            (1, 0x120, 0x3000_5004, true),
            (0, 0x120, 0x3000_5004, false),
            (1, 0x11f, 0x3000_5004, false),
            (0x8001, 0x120, 0x3000_5004, false),
            (1, 0x120, 0x3080_5004, false),
            (1, 51, 0x5204, false),
            (2, 52, 0x5204, false),
            (1, 52, 0x5204 | 1 << 23, false),
        ] {
            let vsharp = descriptor(stride, records, flags);
            assert_eq!(
                check_parameters(ROOT, span(ROOT, &vsharp), span(PAYLOAD + 16, &payload)).is_ok(),
                supported,
            );
            assert!(
                check_parameters(ROOT, span(ROOT, &vsharp), span(PAYLOAD + 12, &payload)).is_err()
            );
        }
        let vsharp = descriptor(1, 52, 0x5204);
        assert!(
            check_parameters(
                PAYLOAD + 16,
                span(PAYLOAD + 16, &vsharp),
                span(PAYLOAD + 16, &payload),
            )
            .is_err()
        );
    }

    #[test]
    fn procedural_tiling_preserves_padding_and_raw_float_bits() {
        for (width, height, format, bytes_per_pixel) in [(127, 128, 23, 4), (64, 64, 71, 8)] {
            let pipe_bank_xor = 0x41;
            let layout = layout(width, height, format, pipe_bank_xor).unwrap();
            let target = NeoGuestProceduralTarget {
                width,
                height,
                format,
                bytes_per_pixel,
                shader_color_format: if format == 23 { 5 } else { 4 },
                shader_mask: if format == 23 { 3 } else { 15 },
                tight_bytes: tight_bytes(&layout.surface),
                tiled_bytes: layout.total_size,
            };
            assert_eq!(target.tiled_bytes, 65536);
            let tight: Vec<_> = (0..target.tight_bytes)
                .map(|i| (i.wrapping_mul(17) % 127) as u8)
                .collect();
            let mut tiled = vec![0xa5; target.tiled_bytes as usize];
            let pack = |tiled: &mut [u8]| unsafe {
                neo_renderer_tile_guest_procedural_color(
                    &target,
                    pipe_bank_xor,
                    tight.as_ptr(),
                    tight.len(),
                    tiled.as_mut_ptr(),
                    tiled.len(),
                    ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(pack(&mut tiled[..65535]), INVALID_ARGUMENT);
            assert!(tiled.iter().all(|&byte| byte == 0xa5));
            assert_eq!(pack(&mut tiled), OK);
            assert_eq!(
                tiled.iter().filter(|&&byte| byte == 0xa5).count(),
                tiled.len() - tight.len(),
            );
            let decoded = tile::detile(&layout.surface, &tiled).unwrap();
            assert_eq!(decoded[0].data, tight);
        }
    }

    #[test]
    #[ignore = "requires the six private archived or live procedural draw captures"]
    fn procedural_c_abi_describes_the_six_archived_shader_pairs() {
        let root = std::path::PathBuf::from(std::env::var_os("NEO_PROCEDURAL_CAPTURE").unwrap());
        let gs_name = "GS_639ec6480a1e7755.bin";
        let archived = root.join(gs_name).is_file();
        let mut draws = if archived {
            vec![root.clone(); 6]
        } else {
            std::fs::read_dir(&root)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .filter(|path| path.join("procedural-gs-vsharp.bin").is_file())
                .collect::<Vec<_>>()
        };
        draws.sort_unstable();
        assert_eq!(draws.len(), 6);
        let code = |path: std::path::PathBuf| {
            let bytes = std::fs::read(path).unwrap();
            assert_eq!(bytes.len() % 4, 0);
            bytes
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let expected = [
            ("PS_e46ed5009125b56e.bin", 256, 256, 71, 8, 15, 0x80000),
            ("PS_9a8e8b1247d6eb3e.bin", 256, 256, 36, 4, 7, 0x40000),
            ("PS_c9a923477c1c4517.bin", 256, 256, 29, 4, 15, 0x40000),
            ("PS_0e2edb1b110f8a48.bin", 64, 2, 36, 4, 7, 0x10000),
            ("PS_06de99eccc111aa8.bin", 127, 128, 23, 4, 3, 0x10000),
            ("PS_31d8c9db70eebac7.bin", 64, 64, 71, 8, 15, 0x10000),
        ];
        for (draw, (name, width, height, format, bytes, mask, tiled)) in
            draws.into_iter().zip(expected)
        {
            let gs = code(draw.join(gs_name));
            let mut ps = code(draw.join(name));
            let (root, buffer, parameter_address, payload) = if archived {
                (
                    ROOT,
                    descriptor(1, 52, 0x5204),
                    PAYLOAD + PARAMETER_OFFSET as u64,
                    [0x42; PARAMETER_BYTES],
                )
            } else {
                let manifest = std::fs::read_to_string(draw.join("manifest.txt")).unwrap();
                let captured_va = |name| {
                    let entry = manifest
                        .lines()
                        .find_map(|line| line.strip_prefix(name))
                        .unwrap();
                    let hex = entry
                        .strip_prefix(" VA 0x")
                        .unwrap()
                        .split_ascii_whitespace()
                        .next()
                        .unwrap();
                    u64::from_str_radix(hex, 16).unwrap()
                };
                let descriptor = "procedural-gs-vsharp.bin";
                let parameters = "procedural-gs-constants-before.storage.bin";
                (
                    captured_va(descriptor),
                    std::fs::read(draw.join(descriptor))
                        .unwrap()
                        .try_into()
                        .unwrap(),
                    captured_va(parameters),
                    std::fs::read(draw.join(parameters))
                        .unwrap()
                        .try_into()
                        .unwrap(),
                )
            };
            let request = NeoGuestProceduralRequest {
                struct_size: size_of::<NeoGuestProceduralRequest>() as u32,
                pipe_bank_xor: 0,
                gs_vsharp: root,
            };
            let vsharp = NeoGuestReadRange {
                address: root,
                bytes: buffer.as_ptr(),
                size: buffer.len(),
            };
            let parameters = NeoGuestReadRange {
                address: parameter_address,
                bytes: payload.as_ptr(),
                size: payload.len(),
            };
            let validate = |ps: &[u32], target: &mut NeoGuestProceduralTarget| unsafe {
                neo_renderer_validate_guest_procedural(
                    &request,
                    gs.as_ptr(),
                    gs.len(),
                    ps.as_ptr(),
                    ps.len(),
                    &vsharp,
                    &parameters,
                    target,
                    ptr::null_mut(),
                    0,
                )
            };
            let mut target = NeoGuestProceduralTarget::default();
            assert_eq!(validate(&ps, &mut target), OK, "{}", draw.display());
            assert_eq!(
                target,
                NeoGuestProceduralTarget {
                    width,
                    height,
                    format,
                    bytes_per_pixel: bytes,
                    shader_color_format: if format == 23 { 5 } else { 4 },
                    shader_mask: mask,
                    tight_bytes: u64::from(width * height * bytes),
                    tiled_bytes: tiled,
                }
            );
            let checked_target = target;
            ps[0] ^= 1;
            assert_eq!(validate(&ps, &mut target), INVALID_ARGUMENT);
            assert_eq!(target, checked_target);
        }
    }
}
