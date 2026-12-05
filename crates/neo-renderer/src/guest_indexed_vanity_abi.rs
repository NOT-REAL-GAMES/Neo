use crate::guest_alpha8_abi::{self, Programs, check_snapshots, host_overlap};
use crate::guest_image_ops_abi::overlaps_output;
use crate::guest_indexed::checked_indices;
use crate::guest_indexed_abi::read_request;
use crate::guest_lut_abi::read_range;
use crate::guest_rectangle::{
    DESCRIPTOR_TABLE_BYTES, Snapshot, data_range, invalid, read_target_into, snapshot_at,
    target_with_image, validate_vertex_fetch, word,
};
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestIndexedRequest,
    NeoGuestReadRange, NeoRenderer, borrow_guest_ranges, call,
};
use neo_amd::hw::amdgpu::{DOMAIN_GTT, Device};
use neo_amd::hw::gfx::{self, NggDataRange};
use neo_amd::hw::guest_indexed_vanity::{self, LoweredVanity, Profile, Roots};
use neo_amd::hw::guest_resources::{Access, GuestResources, GuestSpan};
use neo_amd::hw::guest_texture::{NativeTexture, TSharp};
use neo_amd::hw::tile;
use std::{ffi::c_char, ptr, slice};

const WIDTH: u32 = 3840;
const HEIGHT: u32 = 2160;
const ALPHA_BYTES: usize = WIDTH as usize * HEIGHT as usize;
const RGBA_BYTES: usize = ALPHA_BYTES * 4;
const MAX_NOISE_BYTES: usize = 262_144;
const MAX_SAMPLE_BYTES: usize = 4_194_304;
const SAMPLE_CONTROLS: [u32; 4] = [0x92, 0x00ff_f000, 0x0a50_0000, 0];
pub(super) const BC1_UNORM: u32 = 169;
pub(super) const BC3_UNORM: u32 = 173;
const BC7_UNORM: u32 = 181;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Target {
    Rgba8,
    Alpha8,
}

impl Target {
    fn accepts_indices(self, profile: Profile, count: u32, capacity: u32) -> bool {
        match self {
            Self::Rgba8 => profile == Profile::AlphaMask || (count == 30 && capacity == 30),
            Self::Alpha8 => {
                matches!(profile, Profile::Dithered | Profile::DitheredTexture)
                    && count == 6
                    && capacity == 6
            }
        }
    }

    fn bytes(self) -> usize {
        match self {
            Self::Rgba8 => RGBA_BYTES,
            Self::Alpha8 => ALPHA_BYTES,
        }
    }
}

#[repr(C)]
pub struct NeoGuestIndexedVanityInputs {
    pub struct_size: u32,
    pub sampler_index: u32,
    pub ps_global: u64,
    pub noise: NeoGuestReadRange,
    pub texture: NeoGuestReadRange,
}

struct Arguments<'a> {
    request: NeoGuestIndexedRequest,
    gs: &'a [u32],
    ps: &'a [u32],
    snapshots: Vec<Snapshot<'a>>,
    ps_global: u64,
    sampler_index: u32,
    noise: Option<GuestSpan<'a>>,
    texture: GuestSpan<'a>,
}

unsafe fn arguments<'a>(
    request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    inputs: *const NeoGuestIndexedVanityInputs,
) -> Result<Arguments<'a>, Failure> {
    let request = unsafe { read_request(request)? };
    if gs.is_null()
        || !gs.is_aligned()
        || !matches!(gs_dwords, 112 | 124 | 148)
        || ps.is_null()
        || !ps.is_aligned()
        || !matches!(ps_dwords, 36 | 68 | 76 | 92)
        || ranges.is_null()
        || !ranges.is_aligned()
        || !(1..=64).contains(&range_count)
        || inputs.is_null()
        || !inputs.is_aligned()
    {
        return Err(invalid("invalid indexed vanity shader or resource inputs"));
    }
    if (unsafe { ptr::addr_of!((*inputs).struct_size).read() } as usize)
        < size_of::<NeoGuestIndexedVanityInputs>()
    {
        return Err(invalid("indexed vanity resource structure is too small"));
    }
    let inputs = unsafe { &*inputs };
    let empty_noise =
        inputs.noise.address == 0 && inputs.noise.bytes.is_null() && inputs.noise.size == 0;
    let noise = if empty_noise {
        None
    } else {
        Some(unsafe { read_range(&inputs.noise, MAX_NOISE_BYTES)? })
    };
    let ranges = unsafe { slice::from_raw_parts(ranges, range_count) };
    Ok(Arguments {
        request,
        gs: unsafe { slice::from_raw_parts(gs, gs_dwords) },
        ps: unsafe { slice::from_raw_parts(ps, ps_dwords) },
        snapshots: unsafe { borrow_guest_ranges(ranges)? },
        ps_global: inputs.ps_global,
        sampler_index: inputs.sampler_index,
        noise,
        texture: unsafe { read_range(&inputs.texture, MAX_SAMPLE_BYTES)? },
    })
}

pub(super) struct ImageUpload<'a> {
    descriptor: TSharp,
    bytes: &'a [u8],
    alignment: u64,
}

impl<'a> ImageUpload<'a> {
    pub(super) fn checked_color_block(
        view: TSharp,
        source: GuestSpan<'a>,
    ) -> Result<Self, Failure> {
        let format = view.format();
        if !matches!(format, BC1_UNORM | BC3_UNORM | BC7_UNORM) {
            return Err(invalid("indexed color requires BC1, BC3, or BC7 UNORM"));
        }
        // Width-1 spans WORD1[31:30] and WORD2[11:0]. WORD2[27:14] is height-1.
        // Only those fields and the backing address vary in this single-mip S_4KB view.
        let fields = [
            (view.0[1] & 0xc000_0000) | (format << 20),
            view.0[2] & 0x0fff_cfff,
            0x9050_0fac,
            0,
            0x0070_0000,
            0,
            0,
        ];
        Self::checked(view, fields, source.bytes.len(), source)
    }

    pub(super) fn checked(
        descriptor: TSharp,
        expected: [u32; 7],
        stored_bytes: usize,
        source: GuestSpan<'a>,
    ) -> Result<Self, Failure> {
        let mut fields: [u32; 7] = descriptor.0[1..].try_into().unwrap();
        fields[0] &= !0xff;
        if fields != expected
            || descriptor.is_null()
            || source.access != Access::ReadOnly
            || !tile::same_on_every_gfx10(descriptor.tile_mode())
        {
            return Err(invalid(
                "indexed vanity image differs from its measured layout or backing",
            ));
        }
        let format = tile::format(descriptor.format())
            .ok_or_else(|| invalid("unknown vanity image format"))?;
        let surface = descriptor.surface(format, 1, 1).map_err(invalid)?;
        let layout = tile::Layout::new(&surface).map_err(invalid)?;
        let alignment = u64::from(layout.base_align);
        let base = descriptor.base_field();
        if layout.total_size != stored_bytes as u64
            || !base.is_multiple_of(alignment)
            || base
                .checked_add(layout.total_size)
                .is_none_or(|end| end > 1 << 48)
            || source.guest_va != base
            || source.bytes.len() != stored_bytes
        {
            // Image descriptors can lie at an aligned slice within a larger immutable allocation.
            return Err(invalid(
                "indexed vanity image address or padded layout is invalid",
            ));
        }
        Ok(Self {
            descriptor,
            bytes: source.bytes,
            alignment,
        })
    }

    pub(super) fn bind<'d>(&self, device: &'d Device) -> Result<NativeTexture<'d>, Failure> {
        let gpu = |message| (GPU_ERROR, message);
        let mut buffer = device
            .alloc(self.bytes.len() as u64, DOMAIN_GTT)
            .map_err(gpu)?;
        if buffer.va == 0
            || !buffer.va.is_multiple_of(self.alignment)
            || buffer
                .va
                .checked_add(buffer.size)
                .is_none_or(|end| end > 1 << 48)
        {
            return Err(gpu("invalid native vanity image address".into()));
        }
        buffer.try_bytes().map_err(gpu)?[..self.bytes.len()].copy_from_slice(self.bytes);
        let descriptor = self
            .descriptor
            .retargeted(buffer.va, self.descriptor.tile_mode())
            .0;
        Ok(NativeTexture { buffer, descriptor })
    }
}

fn checked_sample<'a>(
    profile: Profile,
    descriptor: TSharp,
    source: GuestSpan<'a>,
) -> Result<ImageUpload<'a>, Failure> {
    let (fields, bytes) = match profile {
        Profile::Dithered | Profile::DitheredTexture => (
            [0xc4d0_0000, 0x0000_003f, 0x9000_0fac, 0, 0x0070_0000, 0, 0],
            4096,
        ),
        Profile::Color => return ImageUpload::checked_color_block(descriptor, source),
        Profile::AlphaMask => (
            [0xc010_0000, 0x01ff_c1ff, 0x9000_0800, 0, 0x0070_0000, 0, 0],
            4_194_304,
        ),
    };
    ImageUpload::checked(descriptor, fields, bytes, source)
}

struct Checked<'a> {
    stages: LoweredVanity,
    roots: Roots,
    srt: &'a [u8],
    index_bytes: u64,
    noise: Option<ImageUpload<'a>>,
    texture: ImageUpload<'a>,
}

fn validated<'a>(args: &Arguments<'a>, target: Target) -> Result<Checked<'a>, Failure> {
    let profile = guest_indexed_vanity::identify(args.gs, args.ps).map_err(invalid)?;
    let request = &args.request;
    let rsrc = match profile {
        Profile::Dithered => [0x622c_0144, 0x022c_00c3],
        Profile::DitheredTexture => [0x622c_0182, 0x022c_0101],
        Profile::Color => [0x622c_0144, 0x022c_0083],
        Profile::AlphaMask => [0x622c_0182, 0x022c_0081],
    };
    if [request.width, request.height] != [WIDTH, HEIGHT]
        || !target.accepts_indices(profile, request.index_count, request.max_index_count)
        || [request.gs_rsrc1, request.ps_rsrc1] != rsrc
        || request.gs_rsrc2 != 0x0003_0010
        || request.ps_rsrc2 != 0x0a
        || !request.gs_constants_root.is_multiple_of(8)
        || !request.gs_descriptors.is_multiple_of(16)
        || !request.gs_metadata.is_multiple_of(8)
        || !args.ps_global.is_multiple_of(16)
    {
        return Err(invalid(
            "unsupported indexed vanity target, resource registers, or indices",
        ));
    }
    let snapshots = &args.snapshots;
    if target == Target::Alpha8 {
        check_snapshots(snapshots)?;
    }
    let (index_bytes, max_index) = checked_indices(request, snapshots)?;
    validate_vertex_fetch(
        request.gs_descriptors,
        request.gs_metadata,
        max_index,
        profile.vertex_attributes(),
        snapshots,
    )?;
    let srt = snapshot_at(snapshots, request.gs_constants_root, profile.srt_bytes())?;
    let global = snapshot_at(snapshots, args.ps_global, 16)?;
    let roots = guest_indexed_vanity::describe_roots_for(profile, srt, global, args.sampler_index)
        .map_err(invalid)?;
    snapshot_at(
        snapshots,
        roots.gs_constants.start,
        profile.gs_constants_bytes(),
    )?;
    if let Some(frame) = &roots.frame {
        snapshot_at(snapshots, frame.start, 4)?;
    }
    let sampler = snapshot_at(snapshots, roots.sampler.start, 16)?;
    let sampler = std::array::from_fn(|i| word(sampler, i * 4));
    if sampler != SAMPLE_CONTROLS {
        return Err(invalid(
            "indexed vanity sampler slot differs from the capture",
        ));
    }
    let stages = guest_indexed_vanity::lower(args.gs, args.ps, sampler).map_err(invalid)?;
    let texture = checked_sample(profile, roots.sampled, args.texture)?;
    let noise = match (roots.noise, args.noise) {
        (Some(descriptor), Some(source)) => Some(ImageUpload::checked(
            descriptor,
            [
                0xc070_0000,
                0x000f_c00f,
                0xd050_0204,
                0x1f,
                0x0070_0000,
                0,
                0,
            ],
            MAX_NOISE_BYTES,
            source,
        )?),
        (None, None) => None,
        _ => {
            return Err(invalid(
                "indexed vanity noise data does not match the selected shader",
            ));
        }
    };
    Ok(Checked {
        stages,
        roots,
        srt,
        index_bytes: index_bytes as u64,
        noise,
        texture,
    })
}

fn image_range<'a, 'd>(texture: &'a NativeTexture<'d>) -> NggDataRange<'a, 'd> {
    NggDataRange {
        buffer: &texture.buffer,
        offset: 0,
        bytes: texture.buffer.size,
    }
}

fn execute(
    device: &Device,
    args: &Arguments<'_>,
    checked: Checked<'_>,
    attachment: &mut [u8],
    output: Target,
) -> Result<(), Failure> {
    let profile = checked.stages.profile;
    let spans: Vec<_> = args
        .snapshots
        .iter()
        .map(|&(guest_va, bytes)| GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        })
        .collect();
    let gpu = |message| (GPU_ERROR, message);
    let resources = GuestResources::bind(device, &spans).map_err(gpu)?;
    let request = &args.request;
    let indices = resources
        .lookup(request.indices, checked.index_bytes, 2)
        .map_err(invalid)?;
    let constants = resources
        .lookup(
            checked.roots.gs_constants.start,
            profile.gs_constants_bytes() as u64,
            4,
        )
        .map_err(invalid)?;
    let descriptors = resources
        .lookup(request.gs_descriptors, DESCRIPTOR_TABLE_BYTES as u64, 16)
        .map_err(invalid)?;
    let metadata = resources
        .lookup(
            request.gs_metadata,
            profile.vertex_attributes() as u64 * 4,
            8,
        )
        .map_err(invalid)?;
    let global = resources.lookup(args.ps_global, 16, 16).map_err(invalid)?;
    let sampler = resources
        .lookup(checked.roots.sampler.start, 16, 16)
        .map_err(invalid)?;
    let frame = checked
        .roots
        .frame
        .as_ref()
        .map(|field| resources.lookup(field.start, 4, 4).map_err(invalid))
        .transpose()?;
    let mut roots = vec![
        indices.buffer.va,
        constants.buffer.va,
        descriptors.buffer.va,
        metadata.buffer.va,
        global.buffer.va,
        sampler.buffer.va,
    ];
    roots.extend(frame.as_ref().map(|range| range.buffer.va));
    let vertex_buffers: Vec<_> = resources
        .buffers()
        .filter(|buffer| !roots.contains(&buffer.va))
        .collect();

    let texture = checked.texture.bind(device)?;
    let noise = checked
        .noise
        .as_ref()
        .map(|image| image.bind(device))
        .transpose()?;
    let mut root = device
        .alloc(profile.srt_bytes() as u64, DOMAIN_GTT)
        .map_err(gpu)?;
    let bytes = root.try_bytes().map_err(gpu)?;
    bytes[..checked.srt.len()].copy_from_slice(checked.srt);
    let sample_offset = if noise.is_some() { 0x30 } else { 8 };
    for (dst, word) in bytes[sample_offset..sample_offset + 32]
        .chunks_exact_mut(4)
        .zip(texture.descriptor)
    {
        dst.copy_from_slice(&word.to_le_bytes());
    }
    if let Some(noise) = &noise {
        for (dst, word) in bytes[0x10..0x30].chunks_exact_mut(4).zip(noise.descriptor) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
    }

    let dither = frame
        .zip(noise.as_ref())
        .map(|(frame, noise)| gfx::NggIndexedVanityDither {
            frame: data_range(frame),
            noise: image_range(noise),
        });
    // Both target layouts use the same verified bindings. The five PS user
    // SGPRs and relocated sampled resources are independent of color storage.
    macro_rules! draw {
        ($geometry:expr, $pixel:expr, $target:expr, $layout:expr) => {
            gfx::NggIndexedVanityDraw {
                draw: gfx::NggIndexedDraw {
                    geometry: $geometry,
                    pixel: $pixel,
                    target: $target,
                    layout: $layout,
                    indices: data_range(indices),
                    index_count: request.index_count,
                    gs_global: None,
                    gs_constants_root: NggDataRange {
                        buffer: &root,
                        offset: 0,
                        bytes: profile.srt_bytes() as u64,
                    },
                    gs_descriptors: data_range(descriptors),
                    gs_metadata: data_range(metadata),
                    gs_constants: data_range(constants),
                    vertex_buffers: &vertex_buffers,
                },
                ps_global: data_range(global),
                sampler: data_range(sampler),
                texture: image_range(&texture),
                dither,
            }
        };
    }
    if output == Target::Alpha8 {
        let programs = Programs {
            gs: checked.stages.geometry.code,
            ps: checked.stages.pixel.code,
        };
        let image = guest_alpha8_abi::render(
            device,
            attachment,
            programs,
            |context, layout, target, geometry, pixel| {
                // The dithered pair and six U16 indices were checked for this attachment.
                unsafe {
                    gfx::draw_ngg_indexed_vanity_alpha8(
                        device,
                        context,
                        &draw!(geometry, pixel, target, layout),
                        profile,
                    )
                }
                .map(|_| ())
                .map_err(gpu)
            },
        )?;
        if image.len() != attachment.len() {
            return Err((INTERNAL_ERROR, "incomplete indexed vanity readback".into()));
        }
        attachment.copy_from_slice(&image);
        return Ok(());
    }
    let mut geometry = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    let mut pixel = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    for (buffer, code) in [
        (&mut geometry, &checked.stages.geometry.code),
        (&mut pixel, &checked.stages.pixel.code),
    ] {
        buffer
            .try_dwords()
            .map_err(gpu)?
            .get_mut(..code.len())
            .ok_or_else(|| gpu("lowered vanity shader exceeds its code BO".into()))?
            .copy_from_slice(code);
    }
    let layout = gfx::LinearRgba8Target::new(WIDTH, HEIGHT).map_err(gpu)?;
    let mut target = target_with_image(device, &layout, attachment).map_err(gpu)?;
    let context = device.context().map_err(gpu)?;
    // The digest-bound shaders can only read the uploaded ranges and export color.
    unsafe {
        gfx::draw_ngg_indexed_vanity(
            device,
            &context,
            &draw!(&geometry, &pixel, &target, &layout),
            profile,
        )
    }
    .map_err(gpu)?;
    read_target_into(&mut target, &layout, attachment).map_err(gpu)
}

/// # Safety
/// All input spans must be valid and stable for the call. The error buffer is disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_indexed_vanity(
    request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    inputs: *const NeoGuestIndexedVanityInputs,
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
                inputs,
            )
        }?;
        validated(&args, Target::Rgba8).map(|_| ())
    })
}

/// # Safety
/// All input spans must be valid and stable for the call. The error buffer is disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_indexed_vanity_alpha8(
    request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    inputs: *const NeoGuestIndexedVanityInputs,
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
                inputs,
            )?
        };
        validated(&args, Target::Alpha8).map(|_| ())
    })
}

unsafe fn execute_for_target(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    inputs: *const NeoGuestIndexedVanityInputs,
    output: *mut u8,
    output_size: usize,
    error: *mut c_char,
    error_cap: usize,
    target: Target,
) -> i32 {
    if host_overlap(output, output_size, error.cast(), error_cap) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || output.is_null()
            || output_size != target.bytes()
            || output.addr().checked_add(output_size).is_none()
        {
            return Err(invalid(
                "indexed vanity requires one complete initialized target",
            ));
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
                inputs,
            )?
        };
        let protected: [(*const u8, usize); 6] = [
            (renderer.cast(), size_of::<NeoRenderer>()),
            (request.cast(), size_of::<NeoGuestIndexedRequest>()),
            (inputs.cast(), size_of::<NeoGuestIndexedVanityInputs>()),
            (ranges.cast(), range_count * size_of::<NeoGuestReadRange>()),
            (gs.cast(), size_of_val(args.gs)),
            (ps.cast(), size_of_val(args.ps)),
        ];
        if protected
            .into_iter()
            .any(|(input, bytes)| host_overlap(input, bytes, output, output_size))
            || overlaps_output(args.texture.bytes, output, output_size)
            || args
                .noise
                .is_some_and(|noise| overlaps_output(noise.bytes, output, output_size))
            || args
                .snapshots
                .iter()
                .any(|(_, bytes)| overlaps_output(bytes, output, output_size))
        {
            return Err(invalid("indexed vanity target overlaps a read-only input"));
        }
        let checked = validated(&args, target)?;
        let device = unsafe { &*renderer }.platform.device();
        let attachment = unsafe { slice::from_raw_parts_mut(output, output_size) };
        execute(device, &args, checked, attachment, target)
    })
}

/// # Safety
/// The handle must be valid and serialized. All inputs remain readable and stable.
/// The initialized RGBA attachment and error buffer must be writable and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_indexed_vanity(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    inputs: *const NeoGuestIndexedVanityInputs,
    rgba: *mut u8,
    rgba_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        execute_for_target(
            renderer,
            request,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            inputs,
            rgba,
            rgba_size,
            error,
            error_cap,
            Target::Rgba8,
        )
    }
}

/// # Safety
/// The handle must be valid and serialized. Inputs remain readable and stable.
/// The initialized A8 attachment and error buffer are writable and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_indexed_vanity_alpha8(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    inputs: *const NeoGuestIndexedVanityInputs,
    alpha: *mut u8,
    alpha_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        execute_for_target(
            renderer,
            request,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            inputs,
            alpha,
            alpha_size,
            error,
            error_cap,
            Target::Alpha8,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dithered_vanity_index_count_is_tied_to_the_attachment() {
        for profile in [Profile::Dithered, Profile::DitheredTexture] {
            assert!(Target::Rgba8.accepts_indices(profile, 30, 30));
            assert!(!Target::Rgba8.accepts_indices(profile, 6, 6));
            assert!(Target::Alpha8.accepts_indices(profile, 6, 6));
            assert!(!Target::Alpha8.accepts_indices(profile, 6, 30));
            assert!(!Target::Alpha8.accepts_indices(profile, 30, 30));
        }
        for profile in [Profile::Color, Profile::AlphaMask] {
            assert!(!Target::Alpha8.accepts_indices(profile, 6, 6));
        }
    }

    #[test]
    fn vanity_texture_profiles_require_exact_storage_and_desktop_compatible_alignment() {
        for (profile, descriptor, size, align) in [
            (
                Profile::Dithered,
                [
                    0x1074e0d8, 0xc4d00000, 0x3f, 0x90000fac, 0, 0x00700000, 0, 0,
                ],
                4096,
                256,
            ),
            (
                Profile::Color,
                [
                    0x0602f800, 0xcad00008, 0x007fc07f, 0x90500fac, 0, 0x00700000, 0, 0,
                ],
                262_144,
                4096,
            ),
            (
                Profile::Color,
                [
                    0x06033590, 0xcad00008, 0x000fc00f, 0x90500fac, 0, 0x00700000, 0, 0,
                ],
                4096,
                4096,
            ),
            (
                Profile::Color,
                [
                    0x060013a0, 0xca900008, 0x000ac002, 0x90500fac, 0, 0x00700000, 0, 0,
                ],
                4096,
                4096,
            ),
            (
                Profile::Color,
                [
                    0x0602c000, 0xcb500008, 0x00ffc1ff, 0x90500fac, 0, 0x00700000, 0, 0,
                ],
                2_097_152,
                4096,
            ),
            (
                Profile::AlphaMask,
                [
                    0x1064d600, 0xc0100000, 0x01ffc1ff, 0x90000800, 0, 0x00700000, 0, 0,
                ],
                4_194_304,
                256,
            ),
        ] {
            let descriptor = TSharp(descriptor);
            let storage = vec![0; size];
            let span = GuestSpan {
                guest_va: descriptor.base_field(),
                bytes: &storage,
                access: Access::ReadOnly,
            };
            assert_eq!(
                checked_sample(profile, descriptor, span).unwrap().alignment,
                align
            );
            assert!(
                checked_sample(
                    profile,
                    descriptor,
                    GuestSpan {
                        bytes: &storage[..size - 1],
                        ..span
                    }
                )
                .is_err()
            );
            for (word, bit) in [(1, 1 << 8), (2, 1 << 12), (6, 1 << 21)] {
                let mut invalid = descriptor;
                invalid.0[word] |= bit;
                assert!(checked_sample(profile, invalid, span).is_err());
            }
        }
    }

    #[test]
    #[ignore = "requires an authentic vanity capture with complete ordered raw image storage"]
    fn authentic_vanity_draw_validates_through_the_abi() {
        use std::{env, fs, path::PathBuf};
        let directory = PathBuf::from(
            env::var_os("NEO_INDEXED_VANITY_CAPTURE").expect("NEO_INDEXED_VANITY_CAPTURE"),
        );
        let manifest = fs::read_to_string(directory.join("manifest.txt")).unwrap();
        let read = |filename: &str| {
            let prefix = format!("{filename} VA ");
            let line = manifest
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .unwrap();
            let va = u64::from_str_radix(
                line.split_whitespace()
                    .next()
                    .unwrap()
                    .trim_start_matches("0x"),
                16,
            )
            .unwrap();
            (va, fs::read(directory.join(filename)).unwrap())
        };
        let programs = ["GS_", "PS_"].map(|prefix| {
            let filename = manifest
                .lines()
                .find(|line| line.starts_with(prefix))
                .unwrap()
                .split_whitespace()
                .next()
                .unwrap();
            read(filename)
                .1
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        });
        let [gs, ps] = programs;
        let profile = guest_indexed_vanity::identify(&gs, &ps).unwrap();
        let mut input_files = vec![
            "u16-indices.bin",
            "vanity-shared-srt.bin",
            "gs-indexed-constants.bin",
            "gs-vsharp-table.bin",
            "gs-attribute-table.bin",
            "gs-vertex-attribute-0.bin",
            "gs-vertex-attribute-1.bin",
            "ps-sampler-table-vsharp.bin",
            "ps-sampler-ssharp.bin",
        ];
        if profile.uses_noise() {
            input_files.push("vanity-ps-phase.bin");
        }
        if profile == Profile::AlphaMask {
            input_files.push("gs-vertex-attribute-2.bin");
        }
        let snapshots = input_files.into_iter().map(read).collect::<Vec<_>>();
        let span = |entry: &(u64, Vec<u8>)| NeoGuestReadRange {
            address: entry.0,
            bytes: entry.1.as_ptr(),
            size: entry.1.len(),
        };
        let ranges = snapshots.iter().map(span).collect::<Vec<_>>();
        let noise = if profile.uses_noise() {
            read("vanity-ps-noise-before.storage.bin")
        } else {
            (0, Vec::new())
        };
        let texture = read("vanity-ps-sampled-before.storage.bin");
        let inputs = NeoGuestIndexedVanityInputs {
            struct_size: size_of::<NeoGuestIndexedVanityInputs>() as u32,
            sampler_index: 5,
            ps_global: snapshots[7].0,
            noise: if noise.1.is_empty() {
                NeoGuestReadRange {
                    address: 0,
                    bytes: ptr::null(),
                    size: 0,
                }
            } else {
                span(&noise)
            },
            texture: span(&texture),
        };
        let [gs_rsrc1, ps_rsrc1] = match profile {
            Profile::Dithered => [0x622c0144, 0x022c00c3],
            Profile::DitheredTexture => [0x622c0182, 0x022c0101],
            Profile::Color => [0x622c0144, 0x022c0083],
            Profile::AlphaMask => [0x622c0182, 0x022c0081],
        };
        let count = (snapshots[0].1.len() / 2) as u32;
        let request = NeoGuestIndexedRequest {
            struct_size: size_of::<NeoGuestIndexedRequest>() as u32,
            width: WIDTH,
            height: HEIGHT,
            index_count: count,
            max_index_count: count,
            gs_rsrc1,
            gs_rsrc2: 0x30010,
            ps_rsrc1,
            ps_rsrc2: 0x0a,
            reserved: 0,
            indices: snapshots[0].0,
            gs_constants_root: snapshots[1].0,
            gs_descriptors: snapshots[3].0,
            gs_metadata: snapshots[4].0,
        };
        let mut error = [0; 1024];
        let result = unsafe {
            neo_renderer_validate_guest_indexed_vanity(
                &request,
                gs.as_ptr(),
                gs.len(),
                ps.as_ptr(),
                ps.len(),
                ranges.as_ptr(),
                ranges.len(),
                &inputs,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        assert_eq!(
            result,
            crate::OK,
            "{}",
            unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) }.to_string_lossy()
        );
    }
}
