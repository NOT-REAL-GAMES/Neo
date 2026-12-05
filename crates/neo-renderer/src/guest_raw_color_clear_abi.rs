//! Exact startup clears into single-level guest R_X_64KB color buffers.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_rectangle::invalid;
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestDrawRequest, NeoRenderer, call,
    guest_draw,
};
use neo_amd::hw::amdgpu::{DOMAIN_GTT, Device};
use neo_amd::hw::gfx::{self, ColorTargetFormat};
use neo_amd::hw::tile;
use std::{ffi::c_char, ptr, slice};

const GS_DWORDS: usize = 100;
const PS_DWORDS: usize = 12;
const VERTEX_BYTES: usize = 112;
const SHADER_REGS: [u32; 4] = [0x622c_0042, 0x0003_0004, 0x022c_0000, 4];
const POSITIONS: [[f32; 3]; 3] = [[-1.0, 1.0, 1.0], [-1.0, -3.0, 1.0], [3.0, 1.0, 1.0]];

struct Profile {
    side: u32,
    format: ColorTargetFormat,
    color: [f32; 4],
    texel: &'static [u8],
}

impl Profile {
    fn new(
        request: NeoGuestDrawRequest,
        color_info: u32,
        pipe_bank_xor: u32,
    ) -> Result<Self, Failure> {
        let (side, format, color, texel): (_, _, _, &[_]) =
            match (request.width, request.height, color_info) {
                (64, 64, 0x0000_8004) => (64, ColorTargetFormat::R8Unorm, [0.0; 4], &[0]),
                (512, 512, 0x0004_0714) => (
                    512,
                    ColorTargetFormat::Rg16Float,
                    [-10000.0, 16.0, 0.0, 0.0],
                    &[0xe2, 0xf0, 0x00, 0x4c],
                ),
                (2048, 2048, 0x0000_800c) => (2048, ColorTargetFormat::R16Unorm, [0.0; 4], &[0, 0]),
                _ => return Err(invalid("unsupported startup raw color format or extent")),
            };
        if pipe_bank_xor != 0 {
            return Err(invalid(
                "startup raw color target requires zero pipe-bank XOR",
            ));
        }
        Ok(Self {
            side,
            format,
            color,
            texel,
        })
    }

    fn surface(&self) -> tile::Surface {
        tile::Surface {
            mode: tile::R_X_64KB,
            bytes: self.texel.len() as u32,
            texels: 1,
            width: self.side,
            height: self.side,
            depth: 1,
            layers: 1,
            levels: 1,
            volume: false,
            pipe_bank_xor: 0,
        }
    }

    fn guest_bytes(&self) -> Result<usize, Failure> {
        let layout = tile::Layout::new(&self.surface()).map_err(internal)?;
        usize::try_from(layout.total_size)
            .map_err(|_| internal("startup raw color allocation overflow".into()))
    }

    fn logical_bytes(&self) -> usize {
        self.side as usize * self.side as usize * self.texel.len()
    }

    fn check_readback(&self, pixels: &[u8]) -> Result<(), Failure> {
        if pixels.len() != self.logical_bytes()
            || !pixels
                .chunks_exact(self.texel.len())
                .all(|texel| texel == self.texel)
        {
            return Err(gpu(
                "startup raw color readback differs from the measured full clear".into(),
            ));
        }
        Ok(())
    }
}

struct Checked<'a> {
    profile: Profile,
    gs: Vec<u32>,
    ps: Vec<u32>,
    vertex: &'a [u8],
}

fn internal(error: String) -> Failure {
    (INTERNAL_ERROR, error)
}

fn gpu(error: String) -> Failure {
    (GPU_ERROR, error)
}

fn check_vertices(vertex: &[u8], color: [f32; 4]) -> Result<(), Failure> {
    let word = |offset| u32::from_le_bytes(vertex[offset..offset + 4].try_into().unwrap());
    if vertex.len() != VERTEX_BYTES || word(0) != 0x08e3 || word(12) != 0x0ee4 {
        return Err(invalid(
            "startup raw color draw requires the measured packed vertex layout",
        ));
    }
    for (index, position) in POSITIONS.into_iter().enumerate() {
        for (component, value) in position.into_iter().chain(color).enumerate() {
            if word(16 + index * 28 + component * 4) != value.to_bits() {
                return Err(invalid(
                    "startup raw color draw differs from the captured fullscreen triangle or clear value",
                ));
            }
        }
    }
    Ok(())
}

unsafe fn validate<'a>(
    request: *const NeoGuestDrawRequest,
    color_info: u32,
    pipe_bank_xor: u32,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    vertex: *const u8,
    vertex_bytes: usize,
) -> Result<Checked<'a>, Failure> {
    if request.is_null()
        || !request.is_aligned()
        || vertex.is_null()
        || vertex_bytes != VERTEX_BYTES
        || gs.is_null()
        || !gs.is_aligned()
        || gs_dwords != GS_DWORDS
        || ps.is_null()
        || !ps.is_aligned()
        || ps_dwords != PS_DWORDS
    {
        return Err(invalid("invalid startup raw color draw input span"));
    }
    if (unsafe { request.cast::<u32>().read() } as usize) < size_of::<NeoGuestDrawRequest>() {
        return Err(invalid("startup raw color draw request is too small"));
    }
    let request = unsafe { request.read() };
    let profile = Profile::new(request, color_info, pipe_bank_xor)?;
    if [
        request.gs_rsrc1,
        request.gs_rsrc2,
        request.ps_rsrc1,
        request.ps_rsrc2,
    ] != SHADER_REGS
    {
        return Err(invalid(
            "startup raw color draw requires the captured shader registers",
        ));
    }
    let gs = unsafe { slice::from_raw_parts(gs, GS_DWORDS) };
    let ps = unsafe { slice::from_raw_parts(ps, PS_DWORDS) };
    let vertex = unsafe { slice::from_raw_parts(vertex, VERTEX_BYTES) };
    if guest_draw::shader_digest(gs) != guest_draw::STARTUP_GS_DIGEST
        || guest_draw::shader_digest(ps) != guest_draw::STARTUP_PS_DIGEST
    {
        return Err(invalid(
            "startup raw color shader pair differs from the capture",
        ));
    }
    check_vertices(vertex, profile.color)?;
    Ok(Checked {
        profile,
        gs: guest_draw::lower_shader(gs, request.gs_rsrc1)?,
        ps: guest_draw::lower_shader(ps, request.ps_rsrc1)?,
        vertex,
    })
}

fn draw(device: &Device, checked: &Checked<'_>) -> Result<Vec<u8>, Failure> {
    let p = &checked.profile;
    let mut target =
        gfx::NativeStartupTarget::new(device, p.format, p.side, p.side).map_err(gpu)?;
    let mut geometry = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    let mut pixel = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    let mut vertex = device.alloc(VERTEX_BYTES as u64, DOMAIN_GTT).map_err(gpu)?;
    geometry.try_dwords().map_err(gpu)?[..checked.gs.len()].copy_from_slice(&checked.gs);
    pixel.try_dwords().map_err(gpu)?[..checked.ps.len()].copy_from_slice(&checked.ps);
    vertex.try_bytes().map_err(gpu)?[..VERTEX_BYTES].copy_from_slice(checked.vertex);
    let context = device.context().map_err(gpu)?;
    // The sealed shader pair only reads the checked packed vertex data.
    unsafe {
        gfx::draw_ngg_startup_color(
            device,
            &context,
            &gfx::NggStartupColorDraw {
                geometry: &geometry,
                pixel: &pixel,
                vertex_data: &vertex,
                vertex_data_offset: 0,
                vertex_data_bytes: VERTEX_BYTES as u64,
                target: &target,
            },
        )
    }
    .map_err(gpu)?;
    let pixels = target.readback().map_err(gpu)?;
    p.check_readback(&pixels)?;
    Ok(pixels)
}

fn retile(profile: &Profile, pixels: Vec<u8>, prior: &[u8]) -> Result<Vec<u8>, Failure> {
    if prior.len() != profile.guest_bytes()? || pixels.len() != profile.logical_bytes() {
        return Err(invalid(
            "startup raw color readback and guest allocation extents must match",
        ));
    }
    let mut tiled = prior.to_vec();
    let level = tile::Level {
        width: profile.side,
        height: profile.side,
        cols: profile.side,
        rows: profile.side,
        slices: 1,
        bytes: profile.texel.len() as u32,
        data: pixels,
    };
    tile::tile_into(&profile.surface(), &[level], &mut tiled).map_err(internal)?;
    Ok(tiled)
}

fn overlaps_input(
    request: *const NeoGuestDrawRequest,
    gs: *const u32,
    ps: *const u32,
    vertex: *const u8,
    output: *const u8,
    output_bytes: usize,
) -> bool {
    [
        (request.cast(), size_of::<NeoGuestDrawRequest>()),
        (gs.cast(), size_of::<u32>() * GS_DWORDS),
        (ps.cast(), size_of::<u32>() * PS_DWORDS),
        (vertex, VERTEX_BYTES),
    ]
    .into_iter()
    .any(|(input, bytes)| host_overlap(input, bytes, output, output_bytes))
}

/// # Safety
/// Inputs must be valid and stable. Size output and error storage are writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_raw_color_clear(
    request: *const NeoGuestDrawRequest,
    color_info: u32,
    pipe_bank_xor: u32,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    vertex: *const u8,
    vertex_bytes: usize,
    guest_bytes: *mut usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(
        guest_bytes.cast(),
        size_of::<usize>(),
        error.cast(),
        error_cap,
    ) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if guest_bytes.is_null()
            || !guest_bytes.is_aligned()
            || overlaps_input(
                request,
                gs,
                ps,
                vertex,
                guest_bytes.cast(),
                size_of::<usize>(),
            )
        {
            return Err(invalid(
                "invalid or overlapping startup raw color size output",
            ));
        }
        let checked = unsafe {
            validate(
                request,
                color_info,
                pipe_bank_xor,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                vertex,
                vertex_bytes,
            )?
        };
        let bytes = checked.profile.guest_bytes()?;
        unsafe { guest_bytes.write(bytes) };
        Ok(())
    })
}

/// # Safety
/// The handle must be valid and serialized. Input ranges must remain stable. Guest
/// storage must be initialized, writable and disjoint from inputs, handle and errors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_raw_color_clear(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestDrawRequest,
    color_info: u32,
    pipe_bank_xor: u32,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    vertex: *const u8,
    vertex_bytes: usize,
    guest_tiled: *mut u8,
    guest_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(guest_tiled, guest_bytes, error.cast(), error_cap) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || guest_tiled.is_null()
            || guest_tiled.addr().checked_add(guest_bytes).is_none()
            || host_overlap(
                renderer.cast(),
                size_of::<NeoRenderer>(),
                guest_tiled,
                guest_bytes,
            )
            || overlaps_input(request, gs, ps, vertex, guest_tiled, guest_bytes)
        {
            return Err(invalid(
                "invalid or overlapping startup raw color renderer and guest allocation",
            ));
        }
        let checked = unsafe {
            validate(
                request,
                color_info,
                pipe_bank_xor,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                vertex,
                vertex_bytes,
            )?
        };
        if guest_bytes != checked.profile.guest_bytes()? {
            return Err(invalid(
                "startup raw color requires the exact full tiled allocation",
            ));
        }
        let device = unsafe { &*renderer }.platform.device();
        let pixels = draw(device, &checked)?;
        let prior = unsafe { slice::from_raw_parts(guest_tiled, guest_bytes) };
        let tiled = retile(&checked.profile, pixels, prior)?;
        unsafe { ptr::copy_nonoverlapping(tiled.as_ptr(), guest_tiled, guest_bytes) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROFILES: [(u32, u32, usize); 3] = [
        (64, 0x8004, 0x10000),
        (512, 0x40714, 0x100000),
        (2048, 0x800c, 0x800000),
    ];

    fn request(side: u32) -> NeoGuestDrawRequest {
        let [gs_rsrc1, gs_rsrc2, ps_rsrc1, ps_rsrc2] = SHADER_REGS;
        NeoGuestDrawRequest {
            struct_size: size_of::<NeoGuestDrawRequest>() as u32,
            width: side,
            height: side,
            gs_rsrc1,
            gs_rsrc2,
            ps_rsrc1,
            ps_rsrc2,
        }
    }

    #[test]
    fn retile_preserves_padding_and_all_logical_color_bytes() {
        for (side, info, expected_bytes) in PROFILES {
            let profile = Profile::new(request(side), info, 0).unwrap();
            assert_eq!(profile.guest_bytes().unwrap(), expected_bytes);
            assert!(Profile::new(request(side), info, 1).is_err());
            let surface = profile.surface();
            let layout = tile::Layout::new(&surface).unwrap();
            let bpe = profile.texel.len();
            let raw: Vec<u8> = (0..profile.logical_bytes())
                .map(|offset| ((offset * 137 + offset / 17) & 127) as u8)
                .collect();
            let backing = vec![0x9e; expected_bytes];
            let tiled = retile(&profile, raw.clone(), &backing).unwrap();
            let mut elements = Vec::with_capacity(raw.len());
            for y in 0..side {
                for x in 0..side {
                    let offset = layout.offset(0, x, y, 0) as usize;
                    elements.extend_from_slice(&tiled[offset..offset + bpe]);
                }
            }
            assert_eq!(elements, raw);
            assert_eq!(
                tiled.iter().filter(|&&byte| byte == 0x9e).count(),
                expected_bytes - raw.len(),
            );
            assert!(retile(&profile, raw, &backing[..expected_bytes - 1]).is_err());
        }
    }

    #[test]
    fn only_exact_full_clear_can_be_published() {
        for (side, info, _) in PROFILES {
            let profile = Profile::new(request(side), info, 0).unwrap();
            let mut pixels = profile.texel.repeat((side * side) as usize);
            profile.check_readback(&pixels).unwrap();
            pixels[0] ^= 1;
            assert_eq!(profile.check_readback(&pixels).unwrap_err().0, GPU_ERROR);
        }
    }

    #[test]
    #[ignore = "requires the private startup raw color capture"]
    fn validates_all_four_captured_clear_draws_through_c_abi() {
        use std::{fs, path::PathBuf};
        let capture = PathBuf::from(std::env::var_os("NEO_RAW_COLOR_CLEAR_CAPTURE").unwrap());
        for (directory, (side, info, expected_bytes)) in [
            ("draw-01-00104bd20080-0063", PROFILES[0]),
            ("draw-02-00104bd20080-009d", PROFILES[1]),
            ("draw-03-00104bd20080-00b7", PROFILES[2]),
            ("draw-04-00104bd20080-0108", PROFILES[0]),
        ] {
            let folder = capture.join(directory);
            let shader = |name| {
                fs::read(folder.join(name))
                    .unwrap()
                    .chunks_exact(4)
                    .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                    .collect::<Vec<_>>()
            };
            let gs = shader("GS_9bc7c8ab44dd29c3.bin");
            let ps = shader("PS_feb8c37bb0434d6d.bin");
            let mut vertex = fs::read(folder.join("gs-packed-vertices.bin")).unwrap();
            let request = request(side);
            let check = |vertex: &[u8], output: &mut usize| {
                let mut error = [0i8; 256];
                let result = unsafe {
                    neo_renderer_validate_guest_raw_color_clear(
                        &request,
                        info,
                        0,
                        gs.as_ptr(),
                        gs.len(),
                        ps.as_ptr(),
                        ps.len(),
                        vertex.as_ptr(),
                        vertex.len(),
                        output,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                if result == crate::OK {
                    assert_eq!(error[0], 0);
                }
                (result, error.map(|c| c as u8))
            };
            let mut size = usize::MAX;
            let (result, error) = check(&vertex, &mut size);
            assert_eq!(result, crate::OK, "{}", String::from_utf8_lossy(&error));
            assert_eq!(size, expected_bytes);
            vertex[16] ^= 1;
            size = usize::MAX;
            assert_eq!(check(&vertex, &mut size).0, INVALID_ARGUMENT);
            assert_eq!(size, usize::MAX);
        }
    }
}
