use super::{NeoGuestWorldMrtPlanes, invalid};
use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::{Failure, GPU_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::{
    gfx, guest_indexed_world_geometry as geometry, guest_stencil::StencilLayout,
    guest_world_mrt::indexed,
};
use neo_amd::world_indexed;
use std::{
    ffi::{c_char, c_void},
    mem::size_of,
    ptr, slice,
};

const REMAP_BYTES: usize = 12;
const GUEST_LIMIT: u64 = 1 << 48;

type IndexedRead = unsafe extern "C" fn(*mut c_void, u32, u64, *mut u8, usize) -> i32;
type HostRange = (*const u8, usize);

#[repr(C)]
pub struct NeoGuestWorldMrtIndexedRequest {
    struct_size: u32,
    reserved: u32,
    arguments: [u32; 5],
    gs_user_data: [u32; 8],
    ps_user_data: [u32; 8],
    remap: NeoGuestBufferRange,
}

#[repr(C)]
pub struct NeoGuestWorldMrtIndexedDraw {
    request: *const NeoGuestWorldMrtIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    indices: *const u8,
    index_bytes: usize,
    read: Option<IndexedRead>,
    userdata: *mut c_void,
}

fn valid_host<T>(base: *const T, bytes: usize) -> bool {
    !base.is_null()
        && base.is_aligned()
        && bytes <= isize::MAX as usize
        && base.addr().checked_add(bytes).is_some()
}

fn overlap(a: HostRange, b: HostRange) -> bool {
    host_overlap(a.0, a.1, b.0, b.1)
}

fn guest_end(address: u64, bytes: u64) -> Option<u64> {
    address
        .checked_add(bytes)
        .filter(|&end| address >= 4096 && bytes != 0 && end <= GUEST_LIMIT)
}

fn indexed_read_kind(
    remap: NeoGuestBufferRange,
    kind: geometry::ReadKind,
    address: u64,
    bytes: usize,
) -> Result<u32, String> {
    let end = guest_end(address, bytes as u64).ok_or("invalid indexed world guest read range")?;
    let remap_end =
        guest_end(remap.address, remap.bytes).ok_or("invalid indexed world remap span")?;
    match kind {
        geometry::ReadKind::RetiredRemap if address == remap.address && end == remap_end => Ok(1),
        geometry::ReadKind::RetiredRemap => {
            Err("indexed world remap read differs from its retired span".into())
        }
        _ if address < remap_end && remap.address < end => {
            Err("indexed world regular read overlaps its retired remap".into())
        }
        geometry::ReadKind::Immutable => Ok(0),
        geometry::ReadKind::Image => Ok(2),
    }
}

fn checked_request(
    request: &NeoGuestWorldMrtIndexedRequest,
) -> Result<(indexed::Request, gfx::IndexedWorldProfile), Failure> {
    if request.struct_size as usize != size_of::<NeoGuestWorldMrtIndexedRequest>()
        || request.reserved != 0
        || request.remap.bytes != REMAP_BYTES as u64
        || request.remap.address % 4 != 0
        || guest_end(request.remap.address, request.remap.bytes).is_none()
    {
        return Err(invalid(
            "indexed world draw differs from its measured launch or remap",
        ));
    }
    let profile = indexed::profile_for_draw(request.arguments)
        .ok_or_else(|| invalid("indexed world draw differs from its measured launch"))?;
    Ok((
        indexed::Request {
            arguments: request.arguments,
            gs_user: request.gs_user_data,
            ps_user: request.ps_user_data,
        },
        profile,
    ))
}

fn check_attachments(
    attachments: &[HostRange; 5],
    immutable: &[HostRange],
    stencil: StencilLayout,
) -> Result<(), Failure> {
    let color = gfx::WORLD_MRT_COLOR_BYTES;
    let depth = gfx::DEPTH_STENCIL_PIXELS * size_of::<u32>();
    if attachments
        .iter()
        .zip([color, color, color, depth, stencil.storage_bytes()])
        .enumerate()
        .any(|(i, (&(base, bytes), expected))| {
            bytes != expected
                || !valid_host(base, bytes)
                || attachments[..i]
                    .iter()
                    .chain(immutable)
                    .any(|&range| overlap((base, bytes), range))
        })
    {
        return Err(invalid(
            "indexed world requires complete disjoint host attachment planes",
        ));
    }
    Ok(())
}

/// # Safety
/// The caller must supply valid host storage for all pointers and lengths.
/// The exact single-sample draw state and the ordered index/remap identities
/// are checked by the caller. The synchronous reader may only read immutable
/// ordered inputs and must not unwind. Its userdata remains valid and
/// disjoint from writable attachments and error storage. Output buffers are
/// writable for the call and must not be used concurrently.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_world_mrt_indexed(
    renderer: *mut NeoRenderer,
    draw: *const NeoGuestWorldMrtIndexedDraw,
    planes: *const NeoGuestWorldMrtPlanes<3>,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let error_range = (error.cast::<u8>().cast_const(), error_cap);
    if error_cap != 0 && !valid_host(error_range.0, error_cap) {
        return INVALID_ARGUMENT;
    }
    let fixed = [
        (renderer.cast::<u8>().cast_const(), size_of::<NeoRenderer>()),
        (draw.cast(), size_of::<NeoGuestWorldMrtIndexedDraw>()),
        (planes.cast(), size_of::<NeoGuestWorldMrtPlanes<3>>()),
    ];
    if fixed.into_iter().any(|span| overlap(span, error_range))
        || !valid_host(draw, fixed[1].1)
        || !valid_host(planes, fixed[2].1)
    {
        return INVALID_ARGUMENT;
    }
    let draw = unsafe { &*draw };
    let planes = unsafe { &*planes };
    let attachments = [
        (planes.colors[0].cast_const(), planes.color_bytes),
        (planes.colors[1].cast_const(), planes.color_bytes),
        (planes.colors[2].cast_const(), planes.color_bytes),
        (planes.linear_z.cast_const(), planes.linear_z_bytes),
        (
            planes.tiled_stencil.cast_const(),
            planes.tiled_stencil_bytes,
        ),
    ];
    let variable = [
        (
            draw.request.cast::<u8>(),
            size_of::<NeoGuestWorldMrtIndexedRequest>(),
        ),
        (
            draw.gs.cast(),
            draw.gs_dwords.saturating_mul(size_of::<u32>()),
        ),
        (
            draw.ps.cast(),
            draw.ps_dwords.saturating_mul(size_of::<u32>()),
        ),
        (draw.indices, draw.index_bytes),
    ];
    if attachments
        .iter()
        .chain(&variable)
        .any(|&span| overlap(span, error_range))
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if !valid_host(renderer, fixed[0].1)
            || !valid_host(draw.request, variable[0].1)
            || !valid_host(draw.gs, variable[1].1)
            || !valid_host(draw.ps, variable[2].1)
            || !valid_host(draw.indices, variable[3].1)
        {
            return Err(invalid(
                "invalid indexed world request, shader or index storage",
            ));
        }
        if unsafe { draw.request.cast::<u32>().read() } as usize != variable[0].1 {
            return Err(invalid("invalid indexed world request size"));
        }
        let request = unsafe { &*draw.request };
        let (native_request, profile) = checked_request(request)?;
        let (gs_dwords, ps_dwords) = match profile {
            gfx::IndexedWorldProfile::Gs7756Ps390e => (2232, 744),
            gfx::IndexedWorldProfile::Gs2897PsB591 => (2280, 840),
        };
        let index_bytes = size_of::<u16>() * native_request.arguments[0] as usize;
        if (draw.gs_dwords, draw.ps_dwords, draw.index_bytes) != (gs_dwords, ps_dwords, index_bytes)
        {
            return Err(invalid(
                "indexed world shader or index extent differs from its profile",
            ));
        }
        let read = draw
            .read
            .ok_or_else(|| invalid("indexed world draw needs an ordered reader"))?;
        let [width, height] = gfx::DEPTH_STENCIL_EXTENT;
        let stencil_layout = StencilLayout::new(width, height).map_err(invalid)?;
        let immutable = [
            fixed[0],
            fixed[1],
            fixed[2],
            variable[0],
            variable[1],
            variable[2],
            variable[3],
        ];
        check_attachments(&attachments, &immutable, stencil_layout)?;

        let renderer = unsafe { &*renderer };
        let gs = unsafe { slice::from_raw_parts(draw.gs, gs_dwords) };
        let ps = unsafe { slice::from_raw_parts(draw.ps, ps_dwords) };
        let indices = unsafe { slice::from_raw_parts(draw.indices, index_bytes) };
        let plan = indexed::prepare(
            native_request,
            gs,
            ps,
            indices,
            |kind, address, destination| {
                let kind = indexed_read_kind(request.remap, kind, address, destination.len())?;
                if unsafe {
                    read(
                        draw.userdata,
                        kind,
                        address,
                        destination.as_mut_ptr(),
                        destination.len(),
                    )
                } != 1
                {
                    return Err(format!(
                        "indexed world ordered read {kind} rejected {address:#x}+{:#x}",
                        destination.len()
                    ));
                }
                Ok(())
            },
            |input| {
                let result = world_indexed::check(
                    renderer.platform.gpu(),
                    profile,
                    world_indexed::Inputs {
                        indices: input.indices,
                        packed: input.packed,
                        remap: input.remap,
                        instances: input.instances,
                        model_records: input.model_records,
                        wind: input.wind,
                        particle_records: input.particle_records,
                        layer_prefix: input.layer_prefix,
                        layer_records: input.layer_records,
                        draw_constants: input.draw_constants,
                        texture_records: input.texture_records,
                    },
                )?;
                Ok(geometry::Selection {
                    model_mask: result.model_mask,
                    particle_count: result.particle_count,
                    pixel_slots: result.pixel_slots,
                    layer_slots: result.layer_slots,
                })
            },
        )
        .map_err(invalid)?;

        let colors = planes
            .colors
            .map(|base| unsafe { slice::from_raw_parts(base, planes.color_bytes) });
        let z32 = unsafe { slice::from_raw_parts(planes.linear_z, planes.linear_z_bytes) };
        let mut stencil =
            unsafe { slice::from_raw_parts(planes.tiled_stencil, planes.tiled_stencil_bytes) }
                .to_vec();
        let s8 = stencil_layout.read_guest(&stencil).map_err(invalid)?;
        let device = renderer.platform.device();
        let gpu_error = |message| (GPU_ERROR, message);
        let context = device.context().map_err(gpu_error)?;
        let output =
            indexed::execute(device, &context, plan, colors, z32, &s8).map_err(gpu_error)?;
        if output
            .colors
            .iter()
            .any(|data| data.len() != planes.color_bytes)
            || output.z32.len() != planes.linear_z_bytes
        {
            return Err(gpu_error(
                "indexed world returned incomplete native attachments".into(),
            ));
        }
        stencil_layout
            .write_guest(&output.s8, &mut stencil)
            .map_err(gpu_error)?;

        unsafe {
            for (pixels, plane) in output.colors.iter().zip(planes.colors) {
                ptr::copy_nonoverlapping(pixels.as_ptr(), plane, pixels.len());
            }
            ptr::copy_nonoverlapping(output.z32.as_ptr(), planes.linear_z, output.z32.len());
            ptr::copy_nonoverlapping(stencil.as_ptr(), planes.tiled_stencil, stencil.len());
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_remap_read_needs_exact_kind_and_interval() {
        use geometry::ReadKind::{Image, Immutable, RetiredRemap};
        let remap = NeoGuestBufferRange {
            address: 0x104d8fee80,
            bytes: 12,
        };
        assert_eq!(
            indexed_read_kind(remap, RetiredRemap, remap.address, 12),
            Ok(1)
        );
        assert_eq!(
            indexed_read_kind(remap, Immutable, remap.address - 4, 4),
            Ok(0)
        );
        assert_eq!(
            indexed_read_kind(remap, Image, remap.address + 12, 4),
            Ok(2)
        );
        for (kind, address, bytes) in [
            (RetiredRemap, remap.address + 4, 8),
            (RetiredRemap, remap.address, 16),
            (Immutable, remap.address, 12),
            (Image, remap.address - 4, 8),
            (Immutable, GUEST_LIMIT - 4, 8),
            (Immutable, remap.address, 0),
        ] {
            assert!(indexed_read_kind(remap, kind, address, bytes).is_err());
        }
    }

    #[test]
    fn indexed_output_planes_must_be_disjoint_and_complete() {
        let extent = gfx::DEPTH_STENCIL_EXTENT;
        let stencil = StencilLayout::new(extent[0], extent[1]).unwrap();
        let colors = gfx::WORLD_MRT_COLOR_BYTES;
        let range = |address, bytes| (ptr::without_provenance::<u8>(address), bytes);
        let mut planes = [
            range(0x1000_0000, colors),
            range(0x2000_0000, colors),
            range(0x3000_0000, colors),
            range(0x4000_0000, gfx::DEPTH_STENCIL_PIXELS * size_of::<u32>()),
            range(0x5000_0000, stencil.storage_bytes()),
        ];
        let index_bytes = 12;
        let index = [range(0x6000_0000, index_bytes)];
        assert!(check_attachments(&planes, &index, stencil).is_ok());
        assert!(check_attachments(&planes, &[range(0x1000_0002, index_bytes)], stencil).is_err());
        let saved = planes[4];
        planes[4] = range(0x5000_0000, stencil.storage_bytes() - 1);
        assert!(check_attachments(&planes, &index, stencil).is_err());
        planes[4] = (planes[0].0, saved.1);
        assert!(check_attachments(&planes, &index, stencil).is_err());
    }
}
