use crate::guest_blur;
use crate::guest_rectangle::{Snapshot, data_range, invalid, read_target, target_with_image, word};
use crate::{Failure, GPU_ERROR, NeoGuestMeshColorRequest, guest_stencil_mesh};
use neo_amd::hw::amdgpu::{DOMAIN_GTT, Device};
use neo_amd::hw::gfx::{self, LinearRgba8Target, NggMeshColorDraw};
use neo_amd::hw::guest_resources::{Access, GuestResources, GuestSpan};
use neo_amd::hw::guest_texture::{NativeTexture, PixelSource, TSharp, TargetSource, TextureUpload};
use neo_amd::hw::{isa::rdna2, tile};

use crate::guest_stencil_mesh::{MATERIAL_STRIDE, material_range};

const SAMPLER_COUNT: usize = 128;
const TEXTURE_COUNT: u32 = 0x20000;
const BC3_SRGB: u32 = 174;
const ORDERED_MIP_THREE_WORD: u32 = 0x91b3_3fac;
// The 27-row material table's final color segment selects nine distinct views.
pub(super) const MAX_VIEWS: usize = 9;

#[derive(Clone, Copy)]
pub(super) struct ImageView {
    slot: u32,
    guest: TSharp,
    address: u64,
}

pub(super) struct ImageBinding<'a, 'd> {
    pub slot: u32,
    pub guest: TSharp,
    pub native: &'a NativeTexture<'d>,
}

pub(super) struct Draw<'a> {
    request: NeoGuestMeshColorRequest,
    geometry: guest_stencil_mesh::ValidatedDraw<'a>,
    pixel: rdna2::Lowered,
    global: GuestSpan<'a>,
    samplers: GuestSpan<'a>,
    images: Vec<ImageView>,
}

fn table_descriptor(descriptor: &[u8], stride: u32, entries: u32) -> Result<u64, Failure> {
    let high = word(descriptor, 4);
    let address = u64::from(word(descriptor, 0)) | u64::from(high & 0xffff) << 32;
    if high >> 16 != stride
        || word(descriptor, 8) != entries
        || word(descriptor, 12) != 0x5204
        || address < 4096
        || !address.is_multiple_of(16)
        || address + u64::from(stride) * u64::from(entries) > 1 << 48
    {
        return Err(invalid("unsupported mesh color global V#"));
    }
    Ok(address)
}

fn selected_views(frame: &[u8], materials: &[u8]) -> Result<Vec<u32>, Failure> {
    let range = material_range(frame, materials)?;
    let initial = word(frame, 0x20);
    let mut row = range.start;
    let end = range.end;
    let rows: Vec<_> = materials.chunks_exact(MATERIAL_STRIDE).collect();
    let mut slots = vec![initial];
    while row < end {
        // Bit 20 and bit 25 are clear: the current row always takes the RGBA sample.
        slots.push(word(rows[row], 0));
        let next = row + 1;
        // The alpha lookahead can advance the loop even when its weight is zero.
        // Bit 31 inverts the sampled alpha without changing the referenced T#.
        if next < rows.len() && word(rows[next], 0x50) & 4 != 0 {
            let weight = f32::from_bits(word(rows[next], 0xac));
            if !weight.is_finite() {
                return Err(invalid("invalid mesh color alpha lookahead weight"));
            }
            if weight != 0.0 {
                slots.push(word(rows[next], 0));
            }
            row = next;
        }
        row += 1;
    }
    slots.sort_unstable();
    slots.dedup();
    if slots.len() > MAX_VIEWS || slots.iter().any(|&slot| slot >= TEXTURE_COUNT) {
        return Err(invalid(
            "mesh color texture index exceeds the verified table",
        ));
    }
    Ok(slots)
}

pub(super) fn validate<'a>(
    request: &NeoGuestMeshColorRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'a>],
) -> Result<Draw<'a>, Failure> {
    let geometry = guest_stencil_mesh::validate(&request.mesh, gs, ps, snapshots)?;
    validate_color(request, ps, snapshots, geometry)
}

pub(super) fn validate_for_side<'a>(
    request: &NeoGuestMeshColorRequest,
    side: u32,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'a>],
) -> Result<Draw<'a>, Failure> {
    let geometry = guest_stencil_mesh::validate_for_side(&request.mesh, side, gs, ps, snapshots)?;
    validate_color(request, ps, snapshots, geometry)
}

fn validate_color<'a>(
    request: &NeoGuestMeshColorRequest,
    ps: &[u32],
    snapshots: &[Snapshot<'a>],
    geometry: guest_stencil_mesh::ValidatedDraw<'a>,
) -> Result<Draw<'a>, Failure> {
    let global = guest_stencil_mesh::captured(snapshots, request.ps_global, 32, 16)?;
    let samplers_va = table_descriptor(&global.bytes[..16], 16, SAMPLER_COUNT as u32)?;
    let textures_va = table_descriptor(&global.bytes[16..], 32, TEXTURE_COUNT)?;
    let samplers = guest_stencil_mesh::captured(snapshots, samplers_va, SAMPLER_COUNT * 16, 16)?;
    let pixel_inputs = rdna2::MeshSamplerInputs {
        frame: geometry.frame(),
        materials: geometry.materials(),
        sampler_table: samplers.bytes,
    };
    let pixel = rdna2::lower_mesh_pixel(ps, &pixel_inputs).map_err(invalid)?;
    rdna2::verify_mesh_pixel(ps, &pixel, &pixel_inputs).map_err(invalid)?;
    if pixel.vgprs > 32 || pixel.code.len() * 4 > 8192 {
        return Err(invalid("lowered mesh color PS exceeds its allocation"));
    }

    let mut spans = geometry.resources.to_vec();
    spans.extend([global, samplers]);
    let mut images = Vec::new();
    for slot in selected_views(geometry.frame(), geometry.materials())? {
        let address = textures_va + u64::from(slot) * 32;
        let descriptor = guest_stencil_mesh::captured(snapshots, address, 32, 16)?;
        let guest = TSharp(std::array::from_fn(|i| word(descriptor.bytes, i * 4)));
        spans.push(descriptor);
        images.push(ImageView {
            slot,
            guest,
            address,
        });
    }
    guest_stencil_mesh::validate_ranges(&spans)?;
    Ok(Draw {
        request: *request,
        geometry,
        pixel,
        global,
        samplers,
        images,
    })
}

fn upload_view(mut guest: TSharp) -> Result<TSharp, Failure> {
    if guest.format() == BC3_SRGB {
        let extent = [guest.width(), guest.height()];
        let levels = [guest.base_level(), guest.last_level(), guest.max_mip()];
        let supported = matches!(
            (guest.tile_mode(), extent, levels),
            (tile::S_64KB, [1024, 1024], [0..=3, 8, 8])
                | (tile::S_4KB, [512, 512], [3, 7, 7])
        );
        if !supported {
            return Err(invalid("mesh color BC3 view differs from its checked mip layout"));
        }
    }
    if guest.0[3] == ORDERED_MIP_THREE_WORD {
        let input = guest_blur::resolve_input(guest, 0.0)
            .map_err(|(_, error)| invalid(format!("mesh color ordered mip-three view: {error}")))?;
        // Keep the original allocation as the ABI provenance tag. The caller
        // supplies its ordered logical mip three, so this view exposes only that
        // 256-square sRGB image at native level zero.
        let last = input.mip.side - 1;
        guest.0[1] = guest.0[1] & !(3 << 30) | (last & 3) << 30;
        guest.0[2] = 1 << 31 | last << 14 | last >> 2;
        guest.0[3] &= !(0xff << 12);
        guest.0[5] &= !(0xf << 4);
        guest.0[6..].fill(0);
        return Ok(guest);
    }

    // This measured view exposes mip zero of a 12-level sRGB DCC allocation.
    // The ordered producer supplies just logical mip-zero pixels. Keep validating
    // the original descriptor and its address, while materializing one host mip.
    if guest.0[1] & !0xff == 0xc820_0000
        && guest.0[2..7] == [0x01ff_c1ff, 0x91b0_0fac, 0, 0x0070_00b0, 0x006b_0000]
        && guest.0[7] != 0
    {
        guest.0[5] &= !(0xf << 4);
    }
    Ok(guest)
}

fn checked_image<'a, 'd>(
    expected: ImageView,
    binding: &ImageBinding<'a, 'd>,
) -> Result<&'a neo_amd::hw::amdgpu::Buffer<'d>, Failure> {
    let guest = binding.guest;
    let native = TSharp(binding.native.descriptor);
    let buffer = &binding.native.buffer;
    if binding.slot != expected.slot || guest != expected.guest {
        return Err(invalid(
            "mesh color texture does not match its captured slot",
        ));
    }
    let upload = upload_view(guest)?;
    let mode = match upload.format() {
        56 | 130
            if upload.base_level() == 0 && upload.last_level() == 0 && upload.max_mip() == 0 =>
        {
            tile::LINEAR
        }
        BC3_SRGB | 181 | 182 if matches!(upload.tile_mode(), tile::S_4KB | tile::S_64KB) => {
            upload.tile_mode()
        }
        _ => return Err(invalid("unsupported mesh color image type or format")),
    };
    if upload.ty() != 9 || upload.is_null() {
        return Err(invalid("mesh color image must be a bound 2D view"));
    }
    let format =
        tile::format(upload.format()).ok_or_else(|| invalid("unknown mesh color image format"))?;
    // Repeat the uploader's normalized view fields for a typed BO supplied by the caller.
    let mut canonical = upload.retargeted(buffer.va, mode).0;
    canonical[1] &= !(1 << 29);
    canonical[2] = canonical[2] & (0xfff | 0x3fff << 14) | 1 << 31;
    canonical[4] = 0;
    canonical[5] = (canonical[5] & (1 << 23 | 0xf << 4)) | 4 << 20;
    canonical[6] = 0;
    canonical[7] = 0;
    let layout = tile::Layout::new(
        &native
            .surface(format, upload.max_mip() + 1, 1)
            .map_err(invalid)?,
    )
    .map_err(invalid)?;
    if native.0 != canonical
        || buffer.va == 0
        || !buffer.va.is_multiple_of(u64::from(layout.base_align))
        || buffer.size < layout.total_size
        || buffer
            .va
            .checked_add(layout.total_size)
            .is_none_or(|end| end > 1 << 48)
    {
        return Err(invalid(
            "native mesh color view differs from the checked guest image",
        ));
    }
    Ok(buffer)
}

pub(super) enum ImageSourceKind {
    GuestTiled,
    ResolvedRgba8,
}

pub(super) struct ImageSource<'a> {
    pub slot: u32,
    pub kind: ImageSourceKind,
    pub guest_va: u64,
    pub byte_count: usize,
    pub bytes: Option<&'a [u8]>,
}

fn source_view(image: ImageView, source: &ImageSource<'_>) -> Result<TSharp, Failure> {
    if image.guest.0[3] == ORDERED_MIP_THREE_WORD
        && !matches!(source.kind, ImageSourceKind::ResolvedRgba8)
    {
        return Err(invalid(
            "mesh color mip-three input requires an ordered RGBA8 producer",
        ));
    }
    upload_view(image.guest)
}

fn image_upload<'a>(
    image: ImageView,
    source: &ImageSource<'a>,
) -> Result<TextureUpload<'a>, Failure> {
    let bytes = source
        .bytes
        .ok_or_else(|| invalid("mesh color texture producer has no completed bytes"))?;
    let pixels = match source.kind {
        ImageSourceKind::GuestTiled => PixelSource::GuestTiled(bytes),
        ImageSourceKind::ResolvedRgba8 => PixelSource::ResolvedRgba8(bytes),
    };
    let upload = source_view(image, source)?;
    let data = TargetSource {
        guest_base: source.guest_va,
        width: upload.width(),
        height: upload.height(),
        pixels,
    };
    if matches!(upload.format(), BC3_SRGB | 181 | 182) {
        TextureUpload::new_block_compressed(upload.0, data).map_err(invalid)
    } else {
        TextureUpload::new(upload.0, data).map_err(invalid)
    }
}

impl Draw<'_> {
    pub(super) fn color_bytes(&self) -> usize {
        self.geometry.profile.stencil_bytes() * 4
    }

    fn sources<'a, 'd>(
        &self,
        input: &'a [ImageSource<'d>],
    ) -> Result<Vec<(ImageView, &'a ImageSource<'d>)>, Failure> {
        if input.len() != self.images.len() {
            return Err(invalid(
                "mesh color texture count differs from the reachable slots",
            ));
        }
        self.images
            .iter()
            .map(|&image| {
                let source = input
                    .iter()
                    .find(|source| source.slot == image.slot)
                    .ok_or_else(|| {
                        invalid(format!("mesh color texture slot {} is missing", image.slot))
                    })?;
                if self.geometry.profile.side == 256
                    && image.guest.0[3] != ORDERED_MIP_THREE_WORD
                    && !matches!(source.kind, ImageSourceKind::GuestTiled)
                {
                    return Err(invalid(
                        "small mesh color requires captured tiled textures or an ordered mip-three view",
                    ));
                }
                let upload = source_view(image, source)?;
                let [width, height] = [upload.width(), upload.height()];
                if matches!(upload.format(), BC3_SRGB | 181 | 182) {
                    if !matches!(source.kind, ImageSourceKind::GuestTiled)
                        || source
                            .bytes
                            .is_none_or(|bytes| bytes.len() != source.byte_count)
                    {
                        return Err(invalid(
                            "mesh color block-compressed view needs captured tiled backing",
                        ));
                    }
                    let prefix = TextureUpload::block_compressed_capture_bytes(
                        upload.0, source.guest_va, [width, height],
                    )
                    .map_err(invalid)?;
                    if source.byte_count as u64 != prefix {
                        // Existing callers may supply the complete physical allocation.
                        image_upload(image, source)?;
                    }
                    return Ok((image, source));
                }
                TextureUpload::validate_rgba8_layout(upload.0, source.guest_va, [width, height])
                    .map_err(invalid)?;
                let expected_bytes = match source.kind {
                    ImageSourceKind::ResolvedRgba8 => width as usize * height as usize * 4,
                    ImageSourceKind::GuestTiled => {
                        if image.guest.0[6] & (0xff << 24 | 3 << 20) != 0
                            || image.guest.0[7] != 0
                            || image.guest.0[4] & 0x3fff != 0
                            || source.bytes.is_none()
                        {
                            return Err(invalid(
                                "mesh color raw texture lacks uncompressed backing",
                            ));
                        }
                        let format = tile::format(upload.format())
                            .ok_or_else(|| invalid("unknown mesh color image format"))?;
                        let surface = upload.surface(format, 1, 1).map_err(invalid)?;
                        tile::Layout::new(&surface).map_err(invalid)?.total_size as usize
                    }
                };
                if source.byte_count != expected_bytes
                    || source
                        .bytes
                        .is_some_and(|bytes| bytes.len() != expected_bytes)
                {
                    return Err(invalid(
                        "mesh color texture backing differs from the captured extent",
                    ));
                }
                Ok((image, source))
            })
            .collect()
    }

    pub(super) fn validate_sources(&self, sources: &[ImageSource<'_>]) -> Result<(), Failure> {
        self.sources(sources).map(|_| ())
    }

    pub(super) fn execute_sources<'d>(
        &self,
        device: &'d Device,
        sources: &[ImageSource<'_>],
        previous: &[u8],
    ) -> Result<Vec<u8>, Failure> {
        let gpu = |error| (GPU_ERROR, error);
        let sources = self.sources(sources)?;
        if sources.iter().any(|(_, source)| source.bytes.is_none()) {
            return Err(invalid(
                "mesh color texture producer has no completed bytes",
            ));
        }
        let bound: Vec<_> = sources
            .into_iter()
            .map(|(view, source)| {
                let native = image_upload(view, source)?.bind(device).map_err(gpu)?;
                Ok((view, native))
            })
            .collect::<Result<_, Failure>>()?;
        let bindings: Vec<_> = bound
            .iter()
            .map(|(view, native)| ImageBinding {
                slot: view.slot,
                guest: view.guest,
                native,
            })
            .collect();
        // Each view was created by the validated uploader from its checked source.
        unsafe { self.execute(device, &bindings, previous) }
    }

    /// # Safety
    /// The supplied BOs must reproduce their original guest images at this point in the queue.
    pub(super) unsafe fn execute<'d>(
        &self,
        device: &'d Device,
        images: &[ImageBinding<'_, 'd>],
        previous: &[u8],
    ) -> Result<Vec<u8>, Failure> {
        if images.len() != self.images.len() || previous.len() != self.color_bytes() {
            return Err(invalid("invalid mesh color attachment or texture count"));
        }
        let mut texture_bos = Vec::with_capacity(images.len());
        let mut patched = Vec::with_capacity(images.len());
        for &view in &self.images {
            let binding = images
                .iter()
                .find(|image| image.slot == view.slot)
                .ok_or_else(|| invalid("mesh color image does not bind every reached slot"))?;
            texture_bos.push(checked_image(view, binding)?);
            let mut descriptor = [0; 32];
            for (bytes, word) in descriptor
                .chunks_exact_mut(4)
                .zip(binding.native.descriptor)
            {
                bytes.copy_from_slice(&word.to_le_bytes());
            }
            patched.push((view.address, descriptor));
        }
        let mut spans = self.geometry.resources.to_vec();
        spans.extend([self.global, self.samplers]);
        spans.extend(patched.iter().map(|(guest_va, bytes)| GuestSpan {
            guest_va: *guest_va,
            bytes,
            access: Access::ReadOnly,
        }));
        let gpu = |error| (GPU_ERROR, error);
        let gpu_resources = GuestResources::bind(device, &spans).map_err(gpu)?;
        let srt = gpu_resources
            .lookup(
                self.request.mesh.srt,
                guest_stencil_mesh::SRT_BYTES as u64,
                8,
            )
            .map_err(invalid)?;
        let vertex = gpu_resources
            .lookup(
                self.request.mesh.packed_vertex_stream,
                self.request.mesh.packed_vertex_bytes,
                16,
            )
            .map_err(invalid)?;
        let global = gpu_resources
            .lookup(self.request.ps_global, 32, 16)
            .map_err(invalid)?;
        let roots = [srt.buffer.va, vertex.buffer.va, global.buffer.va];
        let mut inputs: Vec<_> = gpu_resources
            .buffers()
            .filter(|bo| !roots.contains(&bo.va))
            .collect();
        inputs.extend(texture_bos);

        let side = self.geometry.profile.side;
        let layout = LinearRgba8Target::new_srgb(side, side).map_err(gpu)?;
        let mut target = target_with_image(device, &layout, previous).map_err(gpu)?;
        let mut geometry = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
        let mut pixel = device.alloc(8192, DOMAIN_GTT).map_err(gpu)?;
        for (bo, program) in [
            (&mut geometry, &self.geometry.geometry),
            (&mut pixel, &self.pixel.code),
        ] {
            let dst = bo.try_dwords().map_err(gpu)?;
            dst.fill(0xbf9f_0000);
            dst[..program.len()].copy_from_slice(program);
        }
        let context = device.context().map_err(gpu)?;
        // The shared roots and exact descriptor slots were checked before materialization.
        unsafe {
            gfx::draw_ngg_mesh_color_for_side(
                device,
                &context,
                &NggMeshColorDraw {
                    geometry: &geometry,
                    pixel: &pixel,
                    ps_vgprs: self.pixel.vgprs,
                    point_count: self.request.mesh.point_count,
                    srt: data_range(srt),
                    vertex_stream: data_range(vertex),
                    global: data_range(global),
                    inputs: &inputs,
                    target: &target,
                },
                side,
            )
        }
        .map_err(gpu)?;
        read_target(&mut target, &layout).map_err(gpu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(bytes: &mut [u8], offset: usize, word: u32) {
        bytes[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
    }

    #[test]
    fn mip_three_bc7_mesh_view_uses_the_first_standard_tile() {
        let raw = [
            0x0450_6000,
            0xcb50_0008,
            0x00ff_c0ff,
            0x9098_3fac,
            0,
            0x0070_0080,
            0,
            0,
        ];
        for format in [181, 182] {
            let mut guest = TSharp(raw);
            guest.0[1] = guest.0[1] & !(0x1ff << 20) | format << 20;
            let base = guest.base_field();
            let image = ImageView {
                slot: 16666,
                guest,
                address: 0x10042fc300,
            };
            let storage = vec![0xa7; 0x10000];
            let mut source = ImageSource {
                slot: image.slot,
                kind: ImageSourceKind::GuestTiled,
                guest_va: base,
                byte_count: storage.len(),
                bytes: Some(&storage),
            };
            assert_eq!(
                TextureUpload::bc7_capture_bytes(guest.0, base, [1024; 2]).unwrap(),
                0x10000
            );
            let upload = image_upload(image, &source).unwrap();
            assert_eq!(upload.bytes().len(), 0x160000);
            assert_eq!(&upload.bytes()[..storage.len()], &storage);
            let native = TSharp(upload.descriptor_at(0x1234_0100_0000, 0x160000).unwrap());
            assert_eq!(
                [
                    native.format(),
                    native.tile_mode(),
                    native.base_level(),
                    native.last_level()
                ],
                [format, 9, 3, 8]
            );
            source.bytes = Some(&storage[..storage.len() - 1]);
            assert!(image_upload(image, &source).is_err());
        }
    }

    #[test]
    fn bc3_mesh_views_preserve_srgb_and_shared_tail() {
        let guest = TSharp([
            0x04f9_e000,
            0xcae0_0008,
            0x00ff_c0ff,
            0x9098_2fac,
            0,
            0x0070_0080,
            0,
            0,
        ]);
        let image = ImageView {
            slot: 17665,
            guest,
            address: 0x1004303fc0,
        };
        for (base_level, bytes) in [(0, 0x160000), (1, 0x60000), (2, 0x20000), (3, 0x10000)] {
            let mut image = image;
            image.guest.0[3] = (image.guest.0[3] & !(0xf << 12)) | (base_level << 12);
            let prefix = vec![0xbc; bytes];
            let mut source = ImageSource {
                slot: image.slot,
                kind: ImageSourceKind::GuestTiled,
                guest_va: guest.base_field(),
                byte_count: prefix.len(),
                bytes: Some(&prefix),
            };
            let upload = image_upload(image, &source).unwrap();
            assert_eq!(upload.bytes().len(), 0x160000);
            let (visible, inactive) = upload.bytes().split_at(prefix.len());
            assert_eq!(visible, prefix);
            assert!(inactive.iter().all(|&byte| byte == 0));
            let native = TSharp(upload.descriptor_at(0x1234_0100_0000, 0x160000).unwrap());
            assert_eq!(native.format(), BC3_SRGB);
            assert_eq!(native.tile_mode(), tile::S_64KB);
            assert_eq!(native.base_level(), base_level);
            assert_eq!(native.last_level(), 8);
            assert_eq!(native.max_mip(), 8);

            source.bytes = Some(&prefix[..prefix.len() - 1]);
            assert!(image_upload(image, &source).is_err());
            source.bytes = Some(&prefix);
            image.guest.0[3] = (image.guest.0[3] & !(0xf << 12)) | (4 << 12);
            assert!(image_upload(image, &source).is_err());
        }
    }

    #[test]
    fn standard_4kb_bc3_mesh_view_keeps_mip_three_and_its_tail() {
        let guest = TSharp([
            0x0070_ea60, 0xcae0_0008, 0x007f_c07f, 0x9057_3fac, 0, 0x0070_0070, 0, 0,
        ]);
        let image = ImageView {
            slot: 37374,
            guest,
            address: 0x100439df60,
        };
        let prefix = vec![0xbc; 0x2000];
        let mut source = ImageSource {
            slot: image.slot,
            kind: ImageSourceKind::GuestTiled,
            guest_va: guest.base_field(),
            byte_count: prefix.len(),
            bytes: Some(&prefix),
        };
        let upload = image_upload(image, &source).unwrap();
        assert_eq!(upload.bytes().len(), 0x56000);
        assert_eq!(&upload.bytes()[..prefix.len()], prefix);
        let native = TSharp(upload.descriptor_at(0x1234_0100_0000, 0x56000).unwrap());
        assert_eq!(native.format(), BC3_SRGB);
        assert_eq!(native.tile_mode(), tile::S_4KB);
        assert_eq!([native.base_level(), native.last_level(), native.max_mip()], [3, 7, 7]);
        source.bytes = Some(&prefix[..prefix.len() - 1]);
        assert!(image_upload(image, &source).is_err());
    }

    #[test]
    fn follows_the_alpha_lookahead_and_deduplicates_views() {
        let mut frame = [0; 0x90];
        let mut rows = [0; 4 * MATERIAL_STRIDE];
        set(&mut frame, 0, 4);
        set(&mut frame, 0x20, 4904);
        set(&mut frame, 0x78, 2);
        set(&mut frame, 0x7c, 3);
        for (index, slot) in [20775, 20774, 20773, 20772].into_iter().enumerate() {
            set(&mut rows, index * MATERIAL_STRIDE, slot);
        }
        set(&mut rows, 3 * MATERIAL_STRIDE + 0x50, 4);
        set(&mut rows, 3 * MATERIAL_STRIDE + 0xac, 0.9f32.to_bits());
        assert_eq!(selected_views(&frame, &rows).unwrap(), [4904, 20772, 20773]);
        set(&mut frame, 0x7c, 4);
        set(&mut rows, 3 * MATERIAL_STRIDE + 0xac, (-0.0f32).to_bits());
        assert_eq!(selected_views(&frame, &rows).unwrap(), [4904, 20773]);
        set(&mut frame, 0x20, 20773);
        assert_eq!(selected_views(&frame, &rows).unwrap(), [20773]);
        set(&mut rows, 3 * MATERIAL_STRIDE + 0x50, 1 << 25);
        assert!(selected_views(&frame, &rows).is_err());
    }

    #[test]
    fn verifies_all_small_mesh_material_rows_and_sampled_slots() {
        let mut frame = [0; 0x90];
        let mut materials = [0; 5 * MATERIAL_STRIDE];
        set(&mut frame, 0, 5);
        set(&mut frame, 0x20, 11);
        set(&mut frame, 0x7c, 5);
        for (row, slot) in [18579, 18579, 18580, 18581, 18580].into_iter().enumerate() {
            set(&mut materials, row * MATERIAL_STRIDE, slot);
        }
        assert_eq!(
            selected_views(&frame, &materials).unwrap(),
            [11, 18579, 18580, 18581]
        );
        set(&mut materials, 4 * MATERIAL_STRIDE + 0x50, 0x20);
        assert!(selected_views(&frame, &materials).is_err());
        set(&mut materials, 4 * MATERIAL_STRIDE + 0x50, 0);
        set(&mut frame, 0x7c, 6);
        assert!(selected_views(&frame, &materials).is_err());

        let mut materials = [0; 19 * MATERIAL_STRIDE];
        set(&mut frame, 0, 19);
        set(&mut frame, 0x20, 4881);
        set(&mut frame, 0x78, 13);
        set(&mut frame, 0x7c, 17);
        for (row, slot) in [27423, 27423, 27421, 27421, 27422].into_iter().enumerate() {
            set(&mut materials, (13 + row) * MATERIAL_STRIDE, slot);
        }
        assert_eq!(
            selected_views(&frame, &materials).unwrap(),
            [4881, 27421, 27423]
        );
        set(&mut materials, 17 * MATERIAL_STRIDE + 0x50, 4);
        set(
            &mut materials,
            17 * MATERIAL_STRIDE + 0xac,
            0.5f32.to_bits(),
        );
        assert_eq!(
            selected_views(&frame, &materials).unwrap(),
            [4881, 27421, 27422, 27423]
        );
        set(&mut materials, 18 * MATERIAL_STRIDE + 0x50, 0x40);
        assert_eq!(
            selected_views(&frame, &materials).unwrap(),
            [4881, 27421, 27422, 27423]
        );
        set(&mut materials, 18 * MATERIAL_STRIDE + 0x50, 0x02);
        assert!(selected_views(&frame, &materials).is_err());
    }

    #[test]
    fn verifies_inverted_alpha_lookahead_reads_for_three_materials() {
        let mut frame = [0; 0x90];
        let mut materials = [0; 3 * MATERIAL_STRIDE];
        set(&mut frame, 0, 3);
        set(&mut frame, 0x20, 11);
        set(&mut frame, 0x7c, 3);
        for (row, slot) in (16230..=16232).enumerate() {
            set(&mut materials, row * MATERIAL_STRIDE, slot);
        }
        set(&mut materials, 2 * MATERIAL_STRIDE + 0x50, 0x8000_0004);
        set(&mut materials, 2 * MATERIAL_STRIDE + 0xac, 1.0f32.to_bits());
        assert_eq!(
            selected_views(&frame, &materials).unwrap(),
            [11, 16230, 16231, 16232]
        );
        set(&mut materials, 2 * MATERIAL_STRIDE + 0xac, 0);
        assert_eq!(
            selected_views(&frame, &materials).unwrap(),
            [11, 16230, 16231]
        );
        set(
            &mut materials,
            2 * MATERIAL_STRIDE + 0xac,
            f32::INFINITY.to_bits(),
        );
        assert!(selected_views(&frame, &materials).is_err());
    }

    #[test]
    fn selects_nine_views_from_the_measured_size_material_table() {
        let mut frame = [0; 0x90];
        let mut materials = [0; 27 * MATERIAL_STRIDE];
        set(&mut frame, 0, 27);
        set(&mut frame, 0x20, 11);
        set(&mut frame, 0x78, 18);
        set(&mut frame, 0x7c, 27);
        set(&mut materials, 4 * MATERIAL_STRIDE + 0x50, 0x0400_0000);
        for (row, slot) in (18..27).zip([18, 19, 20, 21, 22, 23, 24, 25, 24]) {
            set(&mut materials, row * MATERIAL_STRIDE, slot);
        }
        for row in [24, 26] {
            set(&mut materials, row * MATERIAL_STRIDE + 0x50, 0x8000_0004);
            set(&mut materials, row * MATERIAL_STRIDE + 0xac, 1.0f32.to_bits());
        }
        assert_eq!(
            selected_views(&frame, &materials).unwrap(),
            [11, 18, 19, 20, 21, 22, 23, 24, 25]
        );
        set(&mut materials, 26 * MATERIAL_STRIDE, 26);
        assert!(selected_views(&frame, &materials).is_err());
    }

    #[test]
    #[ignore = "requires the existing private small mesh pixel capture"]
    fn captured_small_mesh_proves_material_sampler_reads() {
        use std::{fs, path::PathBuf};
        let root = PathBuf::from(std::env::var_os("NEO_SMALL_MESH_CAPTURE").unwrap());
        let read = |name| fs::read(root.join(name)).unwrap();
        let code: Vec<_> = read("PS_4937508ca7e6a749.bin")
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        let frame = read("point-frame.bin");
        let mut materials = read("point-material-before.storage.bin");
        let sampler_table = read("point-global-samplers-before.storage.bin");
        let slots = match word(&frame, 0) {
            1 => vec![11, word(&materials, 0)],
            3 => vec![11, 16230, 16231, 16232],
            5 => vec![11, 18579, 18580, 18581],
            other => panic!("unrecognized small mesh fixture with {other} material rows"),
        };
        let mut unique_slots = slots;
        unique_slots.sort_unstable();
        unique_slots.dedup();
        assert_eq!(selected_views(&frame, &materials).unwrap(), unique_slots);
        let last_row = word(&frame, 0) as usize - 1;
        let inputs = rdna2::MeshSamplerInputs {
            frame: &frame,
            materials: &materials,
            sampler_table: &sampler_table,
        };
        let pixel = rdna2::lower_mesh_pixel(&code, &inputs).unwrap();
        assert!(pixel.vgprs <= 32);
        assert!(pixel.image_sample_adjustments > 0);
        rdna2::verify_mesh_pixel(&code, &pixel, &inputs).unwrap();
        set(&mut materials, last_row * MATERIAL_STRIDE + 0x58, 12);
        let invalid = rdna2::MeshSamplerInputs {
            frame: &frame,
            materials: &materials,
            sampler_table: &sampler_table,
        };
        assert!(rdna2::lower_mesh_pixel(&code, &invalid).is_err());
    }

    #[test]
    fn normalizes_only_the_measured_mip_zero_dcc_view() {
        let mut aux = TSharp([
            0xfbcf_ff00,
            0xc820_0000,
            0x01ff_c1ff,
            0x91b0_0fac,
            0,
            0x0070_00b0,
            0x006b_0000,
            0x00fb_d155,
        ]);
        let upload = upload_view(aux).unwrap();
        assert_eq!(upload.max_mip(), 0);
        assert_eq!(upload.format(), 130);
        assert_eq!(upload.base_field(), aux.base_field());
        TextureUpload::validate_rgba8_layout(upload.0, aux.base_field(), [2048, 2048]).unwrap();
        aux.0[3] |= 1 << 12;
        assert_eq!(upload_view(aux).unwrap(), aux);
    }

    #[test]
    fn ordered_mip_three_requires_original_allocation_and_keeps_srgb_texels() {
        let guest = TSharp([
            0xfbcf_ff00,
            0xc820_0000,
            0x01ff_c1ff,
            0x91b3_3fac,
            0,
            0x0070_00b0,
            0x006b_0000,
            0x00fb_d155,
        ]);
        let image = ImageView {
            slot: 4898,
            guest,
            address: 0x1004_2a03e0,
        };
        let mut rgba = vec![0; 0x40000];
        let texels = [21, 72, 240, 255, 235, 80, 18, 192];
        rgba[..8].copy_from_slice(&texels);
        let mut source = ImageSource {
            slot: image.slot,
            kind: ImageSourceKind::ResolvedRgba8,
            guest_va: guest.base_field(),
            byte_count: rgba.len(),
            bytes: Some(&rgba),
        };
        let upload = image_upload(image, &source).unwrap();
        assert_eq!(upload.bytes().len(), rgba.len());
        assert_eq!(&upload.bytes()[..8], &texels);
        let native = TSharp(upload.descriptor_at(0x1234_0100_0000, 0x40000).unwrap());
        assert_eq!(native.format(), 130);
        assert_eq!([native.width(), native.height()], [256; 2]);
        assert_eq!(
            [native.base_level(), native.last_level(), native.max_mip()],
            [0; 3]
        );
        assert_eq!(native.dst_sel(), 0xfac);
        assert!(!native.compression_en());

        source.guest_va += 0x20000;
        assert!(image_upload(image, &source).is_err());
        source.guest_va = guest.base_field();
        source.bytes = Some(&rgba[..rgba.len() - 1]);
        assert!(image_upload(image, &source).is_err());
        source.bytes = Some(&rgba);
        source.kind = ImageSourceKind::GuestTiled;
        assert!(image_upload(image, &source).is_err());

        let mut malformed = guest;
        malformed.0[7] = 0;
        assert!(upload_view(malformed).is_err());
        malformed.0[7] = (guest.base_field() >> 16) as u32;
        assert!(upload_view(malformed).is_err());
    }

    #[test]
    #[ignore = "requires the captured seven-row mip-three mesh color draws"]
    fn captured_mip_three_mesh_keeps_the_selected_slot_and_sampler_proof() {
        let root =
            std::path::PathBuf::from(std::env::var_os("NEO_MESH_MIP_THREE_CAPTURE").unwrap());
        for (name, other_slot) in [
            ("draw-02-00104b0600d0-0393", 27320),
            ("draw-03-00104b0600d0-041e", 27323),
        ] {
            let dir = root.join(name);
            let read = |name| std::fs::read(dir.join(name)).unwrap();
            let code = read("PS_4937508ca7e6a749.bin")
                .chunks_exact(4)
                .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>();
            let frame = read("point-frame.bin");
            let materials = read("point-material-before.storage.bin");
            let samplers = read("point-global-samplers-before.storage.bin");
            assert_eq!(
                selected_views(&frame, &materials).unwrap(),
                [4898, other_slot]
            );
            assert!(
                materials
                    .chunks_exact(MATERIAL_STRIDE)
                    .any(|row| word(row, 0x50) == 0x0800_0000)
            );
            let inputs = rdna2::MeshSamplerInputs {
                frame: &frame,
                materials: &materials,
                sampler_table: &samplers,
            };
            let pixel = rdna2::lower_mesh_pixel(&code, &inputs).unwrap();
            rdna2::verify_mesh_pixel(&code, &pixel, &inputs).unwrap();
            let descriptor = read("point-ps-texture-slot-04898-tsharp.bin");
            let guest = TSharp(std::array::from_fn(|i| word(&descriptor, i * 4)));
            let resolved = upload_view(guest).unwrap();
            assert_eq!(resolved.format(), 130);
            assert_eq!(resolved.base_field(), 0xfbcfff0000);
            assert_eq!([resolved.width(), resolved.height()], [256; 2]);
        }
    }

    #[test]
    #[ignore = "requires the existing private colored mesh capture with complete geometry"]
    fn captured_color_mesh_resolves_exact_descriptor_slots() {
        use std::{fs, path::PathBuf};

        fn address(manifest: &str, file: &str) -> u64 {
            let prefix = format!("{file} VA 0x");
            let value = manifest
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .unwrap();
            u64::from_str_radix(value.split_whitespace().next().unwrap(), 16).unwrap()
        }

        let base = PathBuf::from(std::env::var_os("NEO_MESH_COLOR_CAPTURE").unwrap());
        let mut paths = fs::read_dir(base)
            .unwrap()
            .map(|item| item.unwrap().path())
            .filter(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("draw-0"))
            })
            .collect::<Vec<_>>();
        paths.sort();
        let full_manifest = fs::read_to_string(paths[0].join("manifest.txt")).unwrap();
        for (directory, slots) in paths[1..3]
            .iter()
            .zip([[11, 20774, 20775], [4904, 20772, 20773]])
        {
            let manifest = fs::read_to_string(directory.join("manifest.txt")).unwrap();
            let words = |file: &str| {
                fs::read(directory.join(file))
                    .unwrap()
                    .chunks_exact(4)
                    .map(|dword| u32::from_le_bytes(dword.try_into().unwrap()))
                    .collect::<Vec<_>>()
            };
            let gs = words("GS_0e34cf3532eb4481.bin");
            let ps = words("PS_4937508ca7e6a749.bin");
            let mut spans = Vec::new();
            for file in ["point-gs-mesh.bin", "point-gs-packed-stream.bin"] {
                spans.push((
                    address(&full_manifest, file),
                    fs::read(paths[0].join(file)).unwrap(),
                ));
            }
            let srt = address(&manifest, "point-shared-srt.bin");
            let ps_global = address(&manifest, "point-global-vsharp.bin");
            let mut files: Vec<_> = [
                "point-shared-srt.bin",
                "point-frame.bin",
                "point-material-before.storage.bin",
                "point-global-vsharp.bin",
                "point-global-samplers-before.storage.bin",
            ]
            .map(str::to_owned)
            .to_vec();
            files.extend(slots.map(|slot| format!("point-ps-texture-slot-{slot:05}-tsharp.bin")));
            for file in files {
                spans.push((
                    address(&manifest, &file),
                    fs::read(directory.join(&file)).unwrap(),
                ));
            }
            let request = NeoGuestMeshColorRequest {
                mesh: crate::NeoGuestStencilMeshRequest {
                    struct_size: size_of::<NeoGuestMeshColorRequest>() as u32,
                    point_count: 92,
                    gs_rsrc1: 0x022c_0104,
                    gs_rsrc2: 0x0009_0014,
                    ps_rsrc1: 0x022c_0147,
                    ps_rsrc2: 0x14,
                    srt,
                    packed_vertex_stream: spans[1].0,
                    packed_vertex_bytes: spans[1].1.len() as u64,
                },
                ps_global,
            };
            let snapshots: Vec<_> = spans
                .iter()
                .map(|(va, bytes)| (*va, bytes.as_slice()))
                .collect();
            let draw = validate(&request, &gs, &ps, &snapshots).unwrap();
            assert!(draw.images.iter().map(|view| view.slot).eq(slots));

            // Validate the measured storage footprints before texture payloads are
            // available. BC7 test bytes are authored solely to exercise layout checks.
            let texels: Vec<_> = draw
                .images
                .iter()
                .map(|view| match view.slot {
                    11 => {
                        fs::read(directory.join("point-ps-texture-slot-00011-before.storage.bin"))
                            .unwrap()
                    }
                    20772 | 20774 => vec![0; 352256],
                    20775 => vec![0; 1441792],
                    20773 => vec![0; 0x20000],
                    4904 => Vec::new(),
                    other => panic!("unexpected slot {other}"),
                })
                .collect();
            let sources: Vec<_> = draw
                .images
                .iter()
                .zip(&texels)
                .map(|(view, pixels)| {
                    let resolved = pixels.is_empty();
                    ImageSource {
                        slot: view.slot,
                        kind: if resolved {
                            ImageSourceKind::ResolvedRgba8
                        } else {
                            ImageSourceKind::GuestTiled
                        },
                        guest_va: view.guest.base_field(),
                        byte_count: if resolved {
                            draw.color_bytes()
                        } else {
                            pixels.len()
                        },
                        bytes: (!resolved).then_some(pixels.as_slice()),
                    }
                })
                .collect();
            draw.validate_sources(&sources).unwrap();
        }
    }
}
