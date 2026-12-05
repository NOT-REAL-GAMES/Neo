use crate::guest_composite::{check_object_constants, patch_resource, qword};
use crate::guest_draw::shader_digest;
use crate::guest_rectangle::{
    DESCRIPTOR_TABLE_BYTES, METADATA_BYTES, Snapshot, data_range, invalid, read_target_unless_wrapped,
    snapshot_at, target_with_image, validate_vertex_fetch, word,
};
use crate::{Failure, GPU_ERROR, NeoGuestStripRequest, guest_draw};
use neo_amd::hw::amdgpu::{DOMAIN_GTT, Device};
use neo_amd::hw::gfx::{self, NggStripProfile, STRIP_GS_VGPRS, STRIP_PS_VGPRS};
use neo_amd::hw::guest_resources::{Access, GuestResources, GuestSpan};
use neo_amd::hw::guest_texture::{PixelSource, TSharp, TargetSource, TextureUpload};

const VIDEO_GEOMETRY: [u8; 32] = [
    0xc2, 0x8f, 0xbb, 0xcc, 0xc1, 0xce, 0xd1, 0xde, 0x8d, 0x41, 0x5a, 0x14, 0x05, 0x56, 0x36, 0x4a,
    0xfd, 0x56, 0x78, 0x0c, 0x53, 0x0a, 0xc2, 0xed, 0x7c, 0x13, 0xca, 0x06, 0x29, 0xcb, 0xf0, 0xce,
];
const VIDEO_PIXEL: [u8; 32] = [
    0x29, 0xe9, 0xd5, 0xdf, 0xa9, 0x03, 0x65, 0x7a, 0x98, 0x5e, 0x90, 0x45, 0xcd, 0x06, 0xbf, 0xef,
    0x58, 0x02, 0xb7, 0x9b, 0xb1, 0x5b, 0xd8, 0x60, 0xc6, 0x10, 0x8f, 0xed, 0x89, 0x6a, 0xca, 0x89,
];
const COMPOSITE_GEOMETRY: [u8; 32] = [
    0xf4, 0xf6, 0x78, 0x08, 0xac, 0x32, 0x27, 0x83, 0x29, 0xc8, 0x22, 0x42, 0xc4, 0xb9, 0xb3, 0xa4,
    0x48, 0x77, 0x10, 0xa4, 0x50, 0x37, 0x0a, 0x02, 0x9b, 0x81, 0xf6, 0xba, 0x73, 0x17, 0xb4, 0xde,
];
const COMPOSITE_PIXEL: [u8; 32] = [
    0x20, 0x2b, 0xd0, 0x53, 0xd9, 0xb0, 0xac, 0xd0, 0x15, 0x26, 0xc4, 0x4e, 0x88, 0x57, 0xa0, 0xca,
    0x41, 0x0a, 0x6b, 0x48, 0xa5, 0x26, 0xf8, 0xd0, 0xe1, 0x78, 0x23, 0x57, 0x76, 0xb5, 0x37, 0xe4,
];

pub(super) const LINEAR_R8: u32 = 1;
pub(super) const RESOLVED_RGBA8: u32 = 2;

pub(super) struct StripTexture<'a> {
    pub kind: u32,
    pub width: u32,
    pub height: u32,
    pub address: u64,
    pub size: usize,
    pub bytes: Option<&'a [u8]>,
}

struct Sample<'a> {
    address: u64,
    descriptor: &'a [u8],
    words: [u32; 8],
}

pub(super) struct ValidatedStrip<'a> {
    profile: NggStripProfile,
    samples: Vec<Sample<'a>>,
}

fn checked_span<'a>(
    snapshots: &[Snapshot<'a>],
    base: u64,
    offset: u64,
    size: usize,
) -> Result<&'a [u8], Failure> {
    let address = base
        .checked_add(offset)
        .filter(|value| *value != 0 && *value & 3 == 0)
        .ok_or_else(|| invalid("invalid guest strip scalar address"))?;
    snapshot_at(snapshots, address, size)
}

fn validate_texture(
    sample: &Sample<'_>,
    source: &StripTexture<'_>,
    expected_extent: [u32; 2],
    profile: NggStripProfile,
) -> Result<(), Failure> {
    let texture = TSharp(sample.words);
    if [texture.width(), texture.height()] != expected_extent
        || [source.width, source.height] != expected_extent
        || texture.ty() != 9
        || texture.base_level() != 0
        || texture.last_level() != 0
        || texture.max_mip() != 0
        || texture.depth() != 0
        || texture.base_array() != 0
        || source.address != texture.base_field()
        || source.address == 0
    {
        return Err(invalid(
            "strip T# does not identify its declared texture source",
        ));
    }
    if profile == NggStripProfile::ColorLookup {
        let bytes = source
            .bytes
            .ok_or_else(|| invalid("missing R8 strip texture bytes"))?;
        if source.kind != LINEAR_R8 {
            return Err(invalid("unsupported linear R8 strip texture"));
        }
        let source = TargetSource {
            guest_base: source.address,
            width: source.width,
            height: source.height,
            pixels: PixelSource::GuestTiled(bytes),
        };
        return TextureUpload::new_linear_r8(sample.words, source)
            .map(|_| ())
            .map_err(invalid);
    }
    if source.kind != RESOLVED_RGBA8
        || source.size != source.width as usize * source.height as usize * 4
        || texture.tile_mode() != 27
        || texture.format() != 130
        || texture.dst_sel() != 0xfac
        || !texture.compression_en()
        || sample.words[6] & (1 << 20) != 0
        || source.address & 0xffff != 0
    {
        return Err(invalid("unsupported resolved sRGB strip texture"));
    }
    TextureUpload::validate_rgba8_layout(sample.words, source.address, expected_extent)
        .map_err(invalid)
}

pub(super) fn validate<'a>(
    request: &NeoGuestStripRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'a>],
    textures: &[StripTexture<'_>],
) -> Result<ValidatedStrip<'a>, Failure> {
    if request.gs_rsrc2 != 0x0003_000c || request.ps_rsrc2 != 4 || request.srt & 7 != 0 {
        return Err(invalid(
            "unsupported guest strip resources or register allocation",
        ));
    }
    let profile = match (
        request.gs_rsrc1,
        shader_digest(gs),
        request.ps_rsrc1,
        shader_digest(ps),
    ) {
        (0x622c_0283, VIDEO_GEOMETRY, 0x022c_01c2, VIDEO_PIXEL) => NggStripProfile::ColorLookup,
        (0x622c_0202, COMPOSITE_GEOMETRY, 0x022c_0082, COMPOSITE_PIXEL) => {
            NggStripProfile::Composite
        }
        _ => return Err(invalid("unsupported guest strip shader pair")),
    };
    let root = snapshot_at(snapshots, request.srt, profile.root_bytes() as usize)?;
    check_object_constants(root, snapshots)?;
    validate_vertex_fetch(request.gs_descriptors, request.gs_metadata, 3, 3, snapshots)?;
    let frame_slot = if profile == NggStripProfile::ColorLookup {
        0x10
    } else {
        0x30
    };
    checked_span(snapshots, qword(root, frame_slot), 0x160, 64)?;
    let offsets: &[usize] = if profile == NggStripProfile::ColorLookup {
        let controls = qword(root, 0x98);
        checked_span(snapshots, controls, 0, 64)?;
        checked_span(snapshots, controls, 0x60, 16)?;
        let pixel_controls = checked_span(snapshots, controls, 0x70, 32)?;
        if word(pixel_controls, 0) != 0 {
            return Err(invalid(
                "optional 3D LUT is active in the guest video strip",
            ));
        }
        &[0x18, 0x38, 0x58]
    } else {
        &[0x10]
    };
    if textures.len() != offsets.len() {
        return Err(invalid("incomplete guest strip texture set"));
    }
    let mut samples = Vec::with_capacity(offsets.len());
    for (index, (&offset, texture)) in offsets.iter().zip(textures).enumerate() {
        let address = request
            .srt
            .checked_add(offset as u64)
            .ok_or_else(|| invalid("guest strip descriptor address overflow"))?;
        let descriptor = &root[offset..offset + 32];
        let words = std::array::from_fn(|word_index| word(descriptor, word_index * 4));
        let sample = Sample {
            address,
            descriptor,
            words,
        };
        let size = if index == 0 {
            [request.width, request.height]
        } else {
            [request.width / 2, request.height / 2]
        };
        validate_texture(&sample, texture, size, profile)?;
        samples.push(sample);
    }
    Ok(ValidatedStrip { profile, samples })
}

pub(super) fn execute(
    device: &Device,
    request: &NeoGuestStripRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'_>],
    textures: &[StripTexture<'_>],
    previous: &[u8],
) -> Result<Option<Vec<u8>>, Failure> {
    let ValidatedStrip { profile, samples } = validate(request, gs, ps, snapshots, textures)?;
    let gs_rsrc1 = (request.gs_rsrc1 & !0x3f) | (STRIP_GS_VGPRS / 4 - 1);
    let ps_rsrc1 = (request.ps_rsrc1 & !0x3f) | (STRIP_PS_VGPRS / 4 - 1);
    let gs = guest_draw::lower_shader(gs, gs_rsrc1)?;
    let ps = guest_draw::lower_shader(ps, ps_rsrc1)?;
    let gpu = |message| (GPU_ERROR, message);
    let mut native_textures = Vec::with_capacity(samples.len());
    let mut patched: Vec<_> = snapshots
        .iter()
        .map(|&(va, data)| (va, data.to_vec()))
        .collect();
    let mut uploads = Vec::with_capacity(samples.len());
    for texture in textures.iter().take(samples.len()) {
        let data = texture
            .bytes
            .ok_or_else(|| invalid("missing guest strip texture bytes"))?;
        let source = TargetSource {
            guest_base: texture.address,
            width: texture.width,
            height: texture.height,
            pixels: if texture.kind == LINEAR_R8 {
                PixelSource::GuestTiled(data)
            } else {
                PixelSource::ResolvedRgba8(data)
            },
        };
        let sample = &samples[uploads.len()];
        uploads.push(
            if texture.kind == LINEAR_R8 {
                TextureUpload::new_linear_r8(sample.words, source)
            } else {
                TextureUpload::new(sample.words, source)
            }
            .map_err(invalid)?,
        );
    }
    for (sample, upload) in samples.iter().zip(&uploads) {
        // A full frame sampled by a strip is 33 MiB: it is read where it is when it can be.
        let native = upload.bind_in_place(device).map_err(gpu)?;
        let replacement: [u8; 32] =
            std::array::from_fn(|i| native.descriptor[i / 4].to_le_bytes()[i % 4]);
        let views: Vec<_> = patched
            .iter()
            .map(|(va, data)| (*va, data.as_slice()))
            .collect();
        patched = patch_resource(&views, sample.address, sample.descriptor, &replacement)?;
        native_textures.push(native);
    }
    let spans: Vec<_> = patched
        .iter()
        .map(|(va, bytes)| GuestSpan {
            guest_va: *va,
            bytes,
            access: Access::ReadOnly,
        })
        .collect();
    let resources = GuestResources::bind(device, &spans).map_err(gpu)?;
    let root = resources
        .lookup(request.srt, profile.root_bytes(), 8)
        .map_err(invalid)?;
    let descriptors = resources
        .lookup(request.gs_descriptors, DESCRIPTOR_TABLE_BYTES as u64, 16)
        .map_err(invalid)?;
    let metadata = resources
        .lookup(request.gs_metadata, METADATA_BYTES as u64, 8)
        .map_err(invalid)?;
    let roots = [root.buffer.va, descriptors.buffer.va, metadata.buffer.va];
    let extra: Vec<_> = resources
        .buffers()
        .filter(|buffer| !roots.contains(&buffer.va))
        .collect();
    let native_ranges: Vec<_> = native_textures
        .iter()
        .map(|texture| gfx::NggDataRange {
            buffer: &texture.buffer,
            offset: 0,
            bytes: texture.buffer.size,
        })
        .collect();

    let layout = gfx::LinearRgba8Target::new(request.width, request.height).map_err(gpu)?;
    let mut target = target_with_image(device, &layout, previous).map_err(gpu)?;
    let mut geometry = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    let mut pixel = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    geometry.dwords()[..gs.len()].copy_from_slice(&gs);
    pixel.dwords()[..ps.len()].copy_from_slice(&ps);
    let context = crate::guest_rectangle::draw_context(device).map_err(gpu)?;
    // Exact shader identities, sampler inputs and indirect reads were checked above.
    unsafe {
        gfx::draw_ngg_strip(
            device,
            &context,
            &gfx::NggStripDraw {
                geometry: &geometry,
                pixel: &pixel,
                target: &target,
                layout: &layout,
                shared_root: data_range(root),
                gs_descriptors: data_range(descriptors),
                gs_metadata: data_range(metadata),
                textures: &native_ranges,
                extra_buffers: &extra,
            },
            profile,
        )
    }
    .map_err(gpu)?;
    read_target_unless_wrapped(&mut target, &layout, previous).map_err(gpu)
}
