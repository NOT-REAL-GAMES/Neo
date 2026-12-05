use crate::guest_composite::{patch_resource, qword};
use crate::guest_image_ops_abi::overlaps_output;
use crate::guest_indexed_vanity_abi::ImageUpload;
use crate::guest_lut_abi::read_range;
use crate::guest_rectangle::{
    DESCRIPTOR_TABLE_BYTES, METADATA_BYTES, Snapshot, data_range, invalid, read_target,
    snapshot_at, target_with_image, validate_vertex_fetch, word,
};
use crate::{
    Failure, GPU_ERROR, NeoGuestReadRange, NeoGuestRectangleRequest, NeoRenderer,
    borrow_guest_ranges, call, guest_draw,
};
use neo_amd::hw::amdgpu::{DOMAIN_GTT, Device};
use neo_amd::hw::gfx::{self, ALPHA_RECTANGLE_PS_ROOT_BYTES, ALPHA_RECTANGLE_PS_VGPRS};
use neo_amd::hw::guest_resources::{Access, GuestResources, GuestSpan};
use neo_amd::hw::guest_texture::TSharp;
use std::{ffi::c_char, ptr, slice};

const EXTENT: [u32; 2] = [3840, 2160];
const RGBA_BYTES: usize = EXTENT[0] as usize * EXTENT[1] as usize * 4;
const GS_DWORDS: usize = 148;
const PS_DWORDS: usize = 84;
const DESCRIPTOR_BYTES: usize = 32;
const CONSTANT_POINTER_OFFSET: usize = 2 * DESCRIPTOR_BYTES;
const TEXTURE_BYTES: usize = 262_144;
// BC3_UNORM, 512x468, S_4KB, one mip, identity selectors, no DCC.
const TEXTURE_FIELDS: [u32; 7] = [0xcad0_0000, 0x0074_c07f, 0x9050_0fac, 0, 0x0070_0000, 0, 0];
const GS_DIGEST: [u8; 32] = [
    0x1d, 0x19, 0xf8, 0xd0, 0x78, 0xc1, 0x25, 0x74, 0x47, 0x9a, 0x87, 0x1b, 0x6d, 0xba, 0x3f, 0x22,
    0xd9, 0x73, 0x0d, 0x00, 0x87, 0x38, 0xba, 0x3d, 0xff, 0xc8, 0x7a, 0x3d, 0x09, 0x0e, 0xb7, 0x7a,
];
const PS_DIGEST: [u8; 32] = [
    0x29, 0x0a, 0x0e, 0xe0, 0x4c, 0x1b, 0x17, 0x82, 0x05, 0xa5, 0x85, 0x9a, 0xb4, 0xe3, 0xbd, 0xba,
    0x7c, 0xd0, 0x26, 0x98, 0x38, 0x8e, 0x4e, 0xf5, 0xc3, 0x76, 0xd5, 0x1e, 0x16, 0x73, 0xdc, 0x64,
];

struct Arguments<'a> {
    request: NeoGuestRectangleRequest,
    gs: &'a [u32],
    ps: &'a [u32],
    snapshots: Vec<Snapshot<'a>>,
    textures: [GuestSpan<'a>; 2],
}

unsafe fn arguments<'a>(
    request: *const NeoGuestRectangleRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestReadRange,
) -> Result<Arguments<'a>, Failure> {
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
        || !(1..=64).contains(&range_count)
        || textures.is_null()
        || !textures.is_aligned()
    {
        return Err(invalid("invalid dual-alpha rectangle input"));
    }
    if (unsafe { ptr::addr_of!((*request).struct_size).read() } as usize)
        < size_of::<NeoGuestRectangleRequest>()
    {
        return Err(invalid("dual-alpha rectangle request is too small"));
    }
    let textures = unsafe { &*textures.cast::<[NeoGuestReadRange; 2]>() };
    Ok(Arguments {
        request: unsafe { request.read() },
        gs: unsafe { slice::from_raw_parts(gs, gs_dwords) },
        ps: unsafe { slice::from_raw_parts(ps, ps_dwords) },
        snapshots: unsafe { borrow_guest_ranges(slice::from_raw_parts(ranges, range_count))? },
        textures: [
            unsafe { read_range(&textures[0], TEXTURE_BYTES)? },
            unsafe { read_range(&textures[1], TEXTURE_BYTES)? },
        ],
    })
}

struct Checked<'a> {
    gs: Vec<u32>,
    ps: Vec<u32>,
    root: &'a [u8],
    textures: [ImageUpload<'a>; 2],
}

fn validate<'a>(args: &Arguments<'a>) -> Result<Checked<'a>, Failure> {
    let request = &args.request;
    if [request.width, request.height] != EXTENT
        || [
            request.gs_rsrc1,
            request.gs_rsrc2,
            request.ps_rsrc1,
            request.ps_rsrc2,
        ] != [0x622c_00c2, 0x0003_0008, 0x022c_00c2, 4]
        || request.reserved != 0
        || !request.gs_descriptors.is_multiple_of(16)
        || !request.gs_metadata.is_multiple_of(8)
        || !request.ps_root.is_multiple_of(8)
        || guest_draw::shader_digest(args.gs) != GS_DIGEST
        || guest_draw::shader_digest(args.ps) != PS_DIGEST
    {
        return Err(invalid(
            "unsupported dual-alpha rectangle shader, target, or registers",
        ));
    }
    validate_vertex_fetch(
        request.gs_descriptors,
        request.gs_metadata,
        2,
        3,
        &args.snapshots,
    )?;
    let root = snapshot_at(
        &args.snapshots,
        request.ps_root,
        ALPHA_RECTANGLE_PS_ROOT_BYTES as usize,
    )?;
    let constants = qword(root, CONSTANT_POINTER_OFFSET)
        .checked_add(0x30)
        .filter(|address| address.is_multiple_of(16))
        .ok_or_else(|| invalid("invalid dual-alpha rectangle constants address"))?;
    snapshot_at(&args.snapshots, constants, 16)?;
    let first = check_texture(root, 0, args.textures[0])?;
    let second = check_texture(root, DESCRIPTOR_BYTES, args.textures[1])?;
    let gs = guest_draw::lower_shader(args.gs, request.gs_rsrc1)?;
    let ps = guest_draw::lower_shader(args.ps, ALPHA_RECTANGLE_PS_VGPRS / 4 - 1)?;
    Ok(Checked {
        gs,
        ps,
        root,
        textures: [first, second],
    })
}

fn check_texture<'a>(
    root: &[u8],
    offset: usize,
    source: GuestSpan<'a>,
) -> Result<ImageUpload<'a>, Failure> {
    let view = TSharp(std::array::from_fn(|index| word(root, offset + index * 4)));
    ImageUpload::checked(view, TEXTURE_FIELDS, TEXTURE_BYTES, source)
        .map_err(|_| invalid("dual-alpha texture differs from the measured 512x468 BC3 view"))
}

fn execute(
    device: &Device,
    args: &Arguments<'_>,
    checked: Checked<'_>,
    previous: &[u8],
) -> Result<Vec<u8>, Failure> {
    let request = &args.request;
    let gpu = |error| (GPU_ERROR, error);
    let [first, second] = checked.textures;
    let textures = [first.bind(device)?, second.bind(device)?];
    let mut raw = [0; CONSTANT_POINTER_OFFSET];
    for (replacement, texture) in raw.chunks_exact_mut(DESCRIPTOR_BYTES).zip(&textures) {
        for (dword, word) in replacement.chunks_exact_mut(4).zip(texture.descriptor) {
            dword.copy_from_slice(&word.to_le_bytes());
        }
    }
    let patched = patch_resource(
        &args.snapshots,
        request.ps_root,
        &checked.root[..CONSTANT_POINTER_OFFSET],
        &raw,
    )?;
    let spans = patched
        .iter()
        .map(|(guest_va, bytes)| GuestSpan {
            guest_va: *guest_va,
            bytes,
            access: Access::ReadOnly,
        })
        .collect::<Vec<_>>();
    let resources = GuestResources::bind(device, &spans).map_err(gpu)?;
    let descriptors = resources
        .lookup(request.gs_descriptors, DESCRIPTOR_TABLE_BYTES as u64, 16)
        .map_err(invalid)?;
    let metadata = resources
        .lookup(request.gs_metadata, METADATA_BYTES as u64, 8)
        .map_err(invalid)?;
    let ps_root = resources
        .lookup(request.ps_root, ALPHA_RECTANGLE_PS_ROOT_BYTES, 8)
        .map_err(invalid)?;
    let roots = [descriptors.buffer.va, metadata.buffer.va, ps_root.buffer.va];
    let extra = resources
        .buffers()
        .filter(|buffer| !roots.contains(&buffer.va))
        .chain(textures.iter().map(|texture| &texture.buffer))
        .collect::<Vec<_>>();

    let layout = gfx::LinearRgba8Target::new(request.width, request.height).map_err(gpu)?;
    let mut target = target_with_image(device, &layout, previous).map_err(gpu)?;
    let mut geometry = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    let mut pixel = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    geometry.try_dwords().map_err(gpu)?[..checked.gs.len()].copy_from_slice(&checked.gs);
    pixel.try_dwords().map_err(gpu)?[..checked.ps.len()].copy_from_slice(&checked.ps);
    let context = device.context().map_err(gpu)?;
    // The digest, register allocation, all shader accesses and both sampled image views were checked.
    unsafe {
        gfx::draw_ngg_alpha_rectangle(
            device,
            &context,
            &gfx::NggRectangleDraw {
                geometry: &geometry,
                pixel: &pixel,
                target: &target,
                layout: &layout,
                gs_descriptors: data_range(descriptors),
                gs_metadata: data_range(metadata),
                ps_root: data_range(ps_root),
                extra_buffers: &extra,
            },
        )
    }
    .map_err(gpu)?;
    read_target(&mut target, &layout).map_err(gpu)
}

/// # Safety
/// Input ranges and the two texture span descriptors must remain valid throughout the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_alpha_rectangle(
    request: *const NeoGuestRectangleRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestReadRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let args = unsafe {
            arguments(
                request,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                ranges,
                range_count,
                textures,
            )?
        };
        validate(&args).map(|_| ())
    })
}

/// # Safety
/// The renderer must be valid and serialized. The writable image and error storage must be
/// disjoint from the other arguments. All declared shader and texture storage must be readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_alpha_rectangle(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestRectangleRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestReadRange,
    rgba8: *mut u8,
    rgba8_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || rgba8.is_null()
            || rgba8_size != RGBA_BYTES
        {
            return Err(invalid("invalid dual-alpha rectangle renderer or output"));
        }
        let args = unsafe {
            arguments(
                request,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                ranges,
                range_count,
                textures,
            )?
        };
        if args
            .snapshots
            .iter()
            .map(|(_, bytes)| *bytes)
            .chain(args.textures.iter().map(|texture| texture.bytes))
            .any(|bytes| overlaps_output(bytes, rgba8, RGBA_BYTES))
        {
            return Err(invalid(
                "dual-alpha rectangle output aliases captured storage",
            ));
        }
        let checked = validate(&args)?;
        let device = unsafe { &*renderer }.platform.device();
        let image = execute(device, &args, checked, unsafe {
            slice::from_raw_parts(rgba8, RGBA_BYTES)
        })?;
        if image.len() != RGBA_BYTES {
            return Err((
                crate::INTERNAL_ERROR,
                "incomplete dual-alpha rectangle readback".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(image.as_ptr(), rgba8, RGBA_BYTES) };
        Ok(())
    })
}
