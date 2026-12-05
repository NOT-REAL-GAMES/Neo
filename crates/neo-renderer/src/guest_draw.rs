use crate::{Failure, GPU_ERROR, INVALID_ARGUMENT, NeoGuestDrawRequest};
use neo_amd::hw::amdgpu::{DOMAIN_GTT, Device};
use neo_amd::hw::{gfx, isa::rdna2, tile};
use sha2::{Digest, Sha256};
use xxhash_rust::xxh3::xxh3_64;

// This pair reads one vertex buffer and interpolates one parameter. The caller
// supplies the guest code and the buffer selected by its user SGPRs.
const GEOMETRY_HASH: u64 = 0x9bc7_c8ab_44dd_29c3;
const PIXEL_HASH: u64 = 0xfeb8_c37b_b043_4d6d;
pub(super) const STARTUP_GS_DIGEST: [u8; 32] = [
    0x68, 0xfb, 0x35, 0x0f, 0x2f, 0x77, 0x05, 0x63, 0xf3, 0xf2, 0x8b, 0xd6, 0x4f, 0xf8, 0x63, 0x47,
    0x5f, 0x0c, 0xad, 0x68, 0xfd, 0xa1, 0x6a, 0x60, 0x0d, 0x77, 0xcf, 0xc3, 0xce, 0xb7, 0x7f, 0x5a,
];
pub(super) const STARTUP_PS_DIGEST: [u8; 32] = [
    0x33, 0xfa, 0xc6, 0x4f, 0xb2, 0x2f, 0xc5, 0x8f, 0xc2, 0x00, 0x93, 0x4a, 0xa7, 0xd4, 0x82, 0x3f,
    0xfc, 0x94, 0x10, 0x6b, 0x8b, 0x0a, 0x21, 0x02, 0x2d, 0xcb, 0x4d, 0x27, 0xf6, 0x9c, 0xb2, 0x1b,
];

pub fn tile_rgba8(
    width: u32,
    height: u32,
    pipe_bank_xor: u32,
    rgba: &[u8],
    tiled: &mut [u8],
) -> Result<(), Failure> {
    let surface = rgba8_surface(width, height, pipe_bank_xor);
    tile::tile_rgba8_render_target_into(&surface, rgba, tiled)
        .map_err(|error| (INVALID_ARGUMENT, error))
}

pub fn detile_rgba8(
    width: u32,
    height: u32,
    pipe_bank_xor: u32,
    tiled: &[u8],
    rgba: &mut [std::mem::MaybeUninit<u8>],
) -> Result<(), Failure> {
    let surface = rgba8_surface(width, height, pipe_bank_xor);
    tile::detile_rgba8_render_target_into(&surface, tiled, rgba)
        .map_err(|error| (INVALID_ARGUMENT, error))
}

fn rgba8_surface(width: u32, height: u32, pipe_bank_xor: u32) -> tile::Surface {
    tile::Surface {
        mode: tile::R_X_64KB,
        bytes: 4,
        texels: 1,
        width,
        height,
        depth: 1,
        layers: 1,
        levels: 1,
        volume: false,
        pipe_bank_xor,
    }
}

pub(super) fn hash(words: &[u32]) -> u64 {
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    xxh3_64(&bytes)
}

pub(super) fn shader_digest(words: &[u32]) -> [u8; 32] {
    let mut digest = Sha256::new();
    for word in words {
        digest.update(word.to_le_bytes());
    }
    digest.finalize().into()
}

pub(super) fn valid_attribute(vertex: &[u8], offset: usize, components: usize) -> bool {
    let word = u32::from_le_bytes(vertex[offset..offset + 4].try_into().unwrap());
    if (word & 15) as usize != components {
        return false;
    }
    let stride = ((word >> 3) & 60) as usize;
    let start = ((word >> 7) & !3) as usize;
    // Vertex IDs are 0 through 2 in this nonindexed draw.
    start + 2 * stride + components * 4 <= vertex.len()
}

pub(super) fn lower_shader(words: &[u32], rsrc1: u32) -> Result<Vec<u32>, Failure> {
    let program = rdna2::lower(words).map_err(|error| (INVALID_ARGUMENT, error))?;
    rdna2::verify(words, &program).map_err(|error| (INVALID_ARGUMENT, error))?;
    let allocated_vgprs = 4 * ((rsrc1 & 0x3f) + 1);
    if program.vgprs > allocated_vgprs || program.code.len() * 4 > 4096 {
        return Err((
            INVALID_ARGUMENT,
            "lowered shader exceeds the supported register or code allocation".into(),
        ));
    }
    Ok(program.code)
}

pub fn execute(
    device: &Device,
    request: &NeoGuestDrawRequest,
    gs: &[u32],
    ps: &[u32],
    vertex: &[u8],
    image: &mut [u8],
) -> Result<Option<Vec<u8>>, Failure> {
    if [
        request.gs_rsrc1,
        request.gs_rsrc2,
        request.ps_rsrc1,
        request.ps_rsrc2,
    ] != [0x622c_0042, 0x0003_0004, 0x022c_0000, 0x4]
        || hash(gs) != GEOMETRY_HASH
        || hash(ps) != PIXEL_HASH
    {
        return Err((
            INVALID_ARGUMENT,
            "unsupported guest graphics shader pair or register allocation".into(),
        ));
    }
    if vertex.len() != 112 || !valid_attribute(vertex, 0, 3) || !valid_attribute(vertex, 12, 4) {
        return Err((
            INVALID_ARGUMENT,
            "guest vertex attributes exceed the supplied buffer or use a different format".into(),
        ));
    }
    let gs = lower_shader(gs, request.gs_rsrc1)?;
    let ps = lower_shader(ps, request.ps_rsrc1)?;
    let gpu_error = |error| (GPU_ERROR, error);
    let layout = gfx::LinearRgba8Target::new(request.width, request.height).map_err(gpu_error)?;
    // Renders into the caller's image itself when it is whole pages; `None` then tells the
    // caller that there is nothing to copy back.
    let mut target = match crate::guest_rectangle::wrap_image(device, &layout, image) {
        Some(target) => target,
        None => device
            .alloc(layout.byte_size(), DOMAIN_GTT)
            .map_err(gpu_error)?,
    };
    let wrapped = crate::guest_rectangle::target_is_image(&target, image);
    if !wrapped {
        device.set_defer(false);
    } else if target.in_flight().map_err(gpu_error)? {
        // Earlier draws into this image have not finished, and the clear below is a CPU write.
        device.settle(std::time::Duration::from_secs(2)).map_err(gpu_error)?;
    }
    let mut geometry = device.alloc(4096, DOMAIN_GTT).map_err(gpu_error)?;
    let mut pixel = device.alloc(4096, DOMAIN_GTT).map_err(gpu_error)?;
    let mut vertex_data = device
        .alloc(vertex.len() as u64, DOMAIN_GTT)
        .map_err(gpu_error)?;

    target.dwords().fill(0xff00_0000);
    geometry.dwords()[..gs.len()].copy_from_slice(&gs);
    pixel.dwords()[..ps.len()].copy_from_slice(&ps);
    vertex_data.bytes()[..vertex.len()].copy_from_slice(vertex);
    let context = crate::guest_rectangle::draw_context(device).map_err(gpu_error)?;
    // The programs and their resource-derived read ranges were checked above.
    unsafe {
        gfx::draw_ngg(
            device,
            &context,
            &gfx::NggDraw {
                geometry: &geometry,
                pixel: &pixel,
                vertex_data: &vertex_data,
                vertex_data_offset: 0,
                vertex_data_bytes: vertex.len() as u64,
                target: &target,
                layout: &layout,
            },
        )
    }
    .map_err(gpu_error)?;

    if wrapped {
        if !target.deferred() {
            // Establishes that the draw has retired and no submission owns the pages.
            target.try_bytes().map_err(gpu_error)?;
        }
        return Ok(None);
    }
    let logical_pitch = request.width as usize * 4;
    let pitch = layout.row_pitch() as usize;
    let mut frame = Vec::with_capacity(logical_pitch * request.height as usize);
    for row in target
        .bytes()
        .chunks_exact(pitch)
        .take(request.height as usize)
    {
        frame.extend_from_slice(&row[..logical_pitch]);
    }
    Ok(Some(frame))
}

#[cfg(test)]
mod tests {
    use super::valid_attribute;

    #[test]
    fn verifies_all_three_vertices_in_the_attribute_range() {
        let mut vertex = [0u8; 112];
        let encode = |format: u32, stride: u32, start: u32| format | (stride << 3) | (start << 7);
        vertex[..4].copy_from_slice(&encode(3, 28, 16).to_le_bytes());
        vertex[12..16].copy_from_slice(&encode(4, 28, 28).to_le_bytes());
        assert!(valid_attribute(&vertex, 0, 3));
        assert!(valid_attribute(&vertex, 12, 4));
        assert!(!valid_attribute(&vertex[..99], 12, 4));
        assert!(!valid_attribute(&vertex, 12, 3));
    }
}
