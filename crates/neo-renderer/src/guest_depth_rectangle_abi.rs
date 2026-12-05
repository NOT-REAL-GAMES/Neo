use crate::guest_image_ops_abi::overlaps_output;
use crate::guest_rectangle::{invalid, word};
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, NeoGuestReadRange, NeoGuestRectangleRequest, NeoRenderer,
    borrow_guest_ranges, call,
};
use neo_amd::hw::gfx::{
    DEPTH_RECTANGLE_EXTENT, DEPTH_RECTANGLE_PIXELS, DepthRectangle, draw_ngg_depth_rectangle,
};
use std::{ffi::c_char, mem::size_of, ptr, slice};

const GS_DWORDS: usize = 148;
const PS_DWORDS: usize = 28;
const PLANE_BYTES: usize = DEPTH_RECTANGLE_PIXELS * 4;
const VA_LIMIT: u64 = 1 << 48;

fn checked_address(address: u64, size: usize, align: u64) -> bool {
    address >= 4096 && address.is_multiple_of(align) && address <= VA_LIMIT - size as u64
}

fn window<const N: usize>(
    snapshots: &[(u64, &[u8])],
    address: u64,
    align: u64,
) -> Result<[u8; N], Failure> {
    if !checked_address(address, N, align) {
        return Err(invalid("invalid depth rectangle guest resource address"));
    }
    let mut seen = [false; N];
    let mut bytes = [0; N];
    let end = address + N as u64;
    for &(guest_va, data) in snapshots {
        let start = address.max(guest_va);
        let finish = end.min(guest_va + data.len() as u64);
        if start >= finish {
            continue;
        }
        let count = (finish - start) as usize;
        let from = (start - guest_va) as usize;
        let to = (start - address) as usize;
        for (i, &value) in data[from..from + count].iter().enumerate() {
            let at = to + i;
            if seen[at] && bytes[at] != value {
                return Err(invalid(
                    "conflicting depth rectangle guest resource snapshots",
                ));
            }
            bytes[at] = value;
            seen[at] = true;
        }
    }
    if !seen.into_iter().all(|v| v) {
        return Err(invalid(format!(
            "incomplete depth rectangle guest span {address:#x}+{N:#x}"
        )));
    }
    Ok(bytes)
}

unsafe fn prepare(
    request: *const NeoGuestRectangleRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
) -> Result<DepthRectangle, Failure> {
    if request.is_null()
        || !request.is_aligned()
        || gs.is_null()
        || !gs.is_aligned()
        || gs_dwords != GS_DWORDS
        || ps.is_null()
        || !ps.is_aligned()
        || ps_dwords != PS_DWORDS
        || ranges.is_null()
        || !ranges.is_aligned()
        || !(1..=8).contains(&range_count)
    {
        return Err(invalid("invalid depth rectangle arguments"));
    }
    if (unsafe { ptr::addr_of!((*request).struct_size).read() } as usize)
        < size_of::<NeoGuestRectangleRequest>()
    {
        return Err(invalid("depth rectangle request is too small"));
    }
    let request = unsafe { request.read() };
    if [request.width, request.height] != DEPTH_RECTANGLE_EXTENT
        || request.reserved != 0
        || [
            request.gs_rsrc1,
            request.gs_rsrc2,
            request.ps_rsrc1,
            request.ps_rsrc2,
        ] != [0x622c_00c2, 0x0003_0008, 0x022c_0001, 4]
    {
        return Err(invalid("unsupported depth rectangle state"));
    }
    let ranges = unsafe { slice::from_raw_parts(ranges, range_count) };
    let snapshots = unsafe { borrow_guest_ranges(ranges)? };
    for &(base, bytes) in &snapshots {
        if !checked_address(base, bytes.len(), 1) {
            return Err(invalid("invalid depth rectangle snapshot span"));
        }
    }
    let descriptor = window::<512>(&snapshots, request.gs_descriptors, 16)?;
    let metadata = window::<12>(&snapshots, request.gs_metadata, 8)?;
    if [word(&metadata, 0), word(&metadata, 4), word(&metadata, 8)] != [0x2540, 0x31c60, 0x42020] {
        return Err(invalid("unsupported depth rectangle GS attribute metadata"));
    }
    let [lo, hi, records, flags] = std::array::from_fn(|i| word(&descriptor, i * 4));
    let vertex_base = u64::from(lo) | (u64::from(hi & 0xffff) << 32);
    if hi >> 16 != 24
        || records != 0xaa
        || flags != 0x5204
        || !checked_address(vertex_base, (records * 24) as usize, 16)
    {
        return Err(invalid(
            "unsupported depth rectangle V# stride, bounds, or flags",
        ));
    }
    // Exact slot0 formats address XYZ at +0, RGBA at +12 and UV at +16. The shader
    // indexes with the six generated vertex IDs. All three captures can overlap.
    let vertices = window::<144>(&snapshots, vertex_base, 16)?;
    let ps_pointer = u64::from_le_bytes(window::<8>(&snapshots, request.ps_root, 8)?);
    let constants_address = ps_pointer
        .checked_add(0x20)
        .ok_or_else(|| invalid("depth rectangle PS resource address overflows"))?;
    let constants = window::<16>(&snapshots, constants_address, 4)?;
    let gs = unsafe { slice::from_raw_parts(gs, GS_DWORDS) };
    let ps = unsafe { slice::from_raw_parts(ps, PS_DWORDS) };
    DepthRectangle::new(gs, ps, vertices, constants).map_err(invalid)
}

/// # Safety
/// The request, shader code, snapshots and error pointer must be valid for their advertised
/// lengths. The read inputs must remain stable and disjoint from the error span.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_depth_rectangle(
    request: *const NeoGuestRectangleRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        unsafe { prepare(request, gs, gs_dwords, ps, ps_dwords, ranges, range_count) }?;
        Ok(())
    })
}

/// # Safety
/// The renderer handle must be valid and calls serialized. The complete tightly packed
/// initialized attachment planes, request, code, snapshot and error spans must remain valid.
/// The output planes and error buffer must be disjoint from each other and every input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_depth_rectangle(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestRectangleRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    rg16f: *mut u8,
    rg16f_size: usize,
    z32: *mut u8,
    z32_size: usize,
    s8: *const u8,
    s8_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || rg16f.is_null()
            || rg16f_size != PLANE_BYTES
            || z32.is_null()
            || z32_size != PLANE_BYTES
            || s8.is_null()
            || s8_size != DEPTH_RECTANGLE_PIXELS
            || rg16f.addr().checked_add(rg16f_size).is_none()
            || z32.addr().checked_add(z32_size).is_none()
            || s8.addr().checked_add(s8_size).is_none()
        {
            return Err(invalid(
                "invalid depth rectangle renderer or attachment buffers",
            ));
        }
        let draw = unsafe { prepare(request, gs, gs_dwords, ps, ps_dwords, ranges, range_count) }?;
        let rg16f_before = unsafe { slice::from_raw_parts(rg16f, rg16f_size) };
        let z32_before = unsafe { slice::from_raw_parts(z32, z32_size) };
        let stencil = unsafe { slice::from_raw_parts(s8, s8_size) };
        if overlaps_output(rg16f_before, z32, z32_size)
            || overlaps_output(stencil, rg16f, rg16f_size)
            || overlaps_output(stencil, z32, z32_size)
        {
            return Err(invalid("depth rectangle attachment buffers overlap"));
        }
        let device = unsafe { &*renderer }.platform.device();
        let context = device.context().map_err(|message| (GPU_ERROR, message))?;
        let result =
            draw_ngg_depth_rectangle(device, &context, &draw, rg16f_before, z32_before, stencil)
                .map_err(|message| (GPU_ERROR, message))?;
        if result.rg16f.len() != rg16f_size || result.z32.len() != z32_size {
            return Err((INTERNAL_ERROR, "incomplete depth rectangle readback".into()));
        }
        unsafe {
            ptr::copy_nonoverlapping(result.rg16f.as_ptr(), rg16f, rg16f_size);
            ptr::copy_nonoverlapping(result.z32.as_ptr(), z32, z32_size);
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{INVALID_ARGUMENT, OK};
    use std::{env, fs, path::Path};

    #[test]
    fn aliases_must_cover_exact_window_and_agree() {
        assert_eq!(
            window::<4>(&[(0x2000, &[1, 2, 3]), (0x2002, &[3, 4])], 0x2000, 1).unwrap(),
            [1, 2, 3, 4],
        );
        assert!(window::<4>(&[(0x2000, &[1, 2]), (0x2003, &[4])], 0x2000, 1).is_err());
        assert!(window::<4>(&[(0x2000, &[1, 2, 3]), (0x2002, &[9, 4])], 0x2000, 1).is_err());
        assert!(window::<4>(&[], VA_LIMIT - 3, 1).is_err());
    }

    #[test]
    #[ignore = "requires the local authentic GX +0x100 shader and data capture"]
    fn validates_original_gx_depth_rectangle() {
        let dir = env::var("NEO_DEPTH_RECTANGLE_CAPTURE").unwrap();
        let read = |name: &str| fs::read(Path::new(&dir).join(name)).unwrap();
        let gs = read("GS_5295df3ff5605952.bin");
        let ps = read("PS_1a89aaa32a58a1f0.bin");
        let as_dwords = |code: &[u8]| {
            code.chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let gs = as_dwords(&gs);
        let ps = as_dwords(&ps);
        let request = NeoGuestRectangleRequest {
            struct_size: size_of::<NeoGuestRectangleRequest>() as u32,
            width: 2560,
            height: 1440,
            gs_rsrc1: 0x622c00c2,
            gs_rsrc2: 0x30008,
            ps_rsrc1: 0x022c0001,
            ps_rsrc2: 4,
            reserved: 0,
            gs_descriptors: 0x104bc7ef70,
            gs_metadata: 0x1005c72680,
            ps_root: 0x104bc7ee50,
        };
        let sources = [
            (request.gs_descriptors, read("gs-vsharp-table.bin")),
            (request.gs_metadata, read("gs-attribute-table.bin")),
            (0x104bc7ef80, read("gs-vertex-attribute-0.bin")),
            (0x104bc7ef8c, read("gs-vertex-attribute-1.bin")),
            (0x104bc7ef90, read("gs-vertex-attribute-2.bin")),
            (request.ps_root, read("ps-srt-root-qword.bin")),
            (0x104bc7ffa0, read("ps-alpha-constants-plus-0020.bin")),
        ];
        let mut spans: Vec<_> = sources
            .iter()
            .map(|(address, data)| NeoGuestReadRange {
                address: *address,
                bytes: data.as_ptr(),
                size: data.len(),
            })
            .collect();
        let check =
            |req: &NeoGuestRectangleRequest, program: &[u32], ranges: &[NeoGuestReadRange]| {
                let mut error = [0; 1024];
                let result = unsafe {
                    neo_renderer_validate_guest_depth_rectangle(
                        req,
                        gs.as_ptr(),
                        gs.len(),
                        program.as_ptr(),
                        program.len(),
                        ranges.as_ptr(),
                        ranges.len(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                (
                    result,
                    unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) }
                        .to_string_lossy()
                        .into_owned(),
                )
            };
        assert_eq!(check(&request, &ps, &spans), (OK, String::new()));
        let mut unsupported = request;
        unsupported.reserved = 1;
        assert_eq!(check(&unsupported, &ps, &spans).0, INVALID_ARGUMENT);
        let mut wrong_ps = ps.clone();
        wrong_ps[0] ^= 1;
        assert_eq!(check(&request, &wrong_ps, &spans).0, INVALID_ARGUMENT);
        let mut wrong_vertex = sources[2].1.clone();
        wrong_vertex[0] ^= 1;
        spans[2].bytes = wrong_vertex.as_ptr();
        assert!(check(&request, &ps, &spans).1.contains("conflicting"));
    }
}
