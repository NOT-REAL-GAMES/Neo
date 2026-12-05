use crate::guest_draw::{lower_shader, shader_digest};
use crate::guest_rectangle::{Snapshot, data_range, invalid, snapshot_at, word};
use crate::{Failure, GPU_ERROR, NeoGuestStencilMeshRequest};
use neo_amd::hw::amdgpu::{DOMAIN_GTT, Device};
use neo_amd::hw::gfx::{self, MeshStencilWriteMask, NggMeshStencilDraw};
use neo_amd::hw::guest_resources::{Access, GuestResources, GuestSpan, MAX_CAPTURE_BYTES};
use neo_amd::hw::guest_stencil::{NativeStencil, StencilLayout};
use neo_amd::hw::isa::rdna2::{MESH_MATERIAL_FLAG_MASK, MESH_MAX_MATERIAL_RECORDS};

const GEOMETRY_SHA: [u8; 32] = [
    0xee, 0x64, 0xb2, 0x15, 0x9e, 0x48, 0x04, 0xd1, 0xc0, 0xb8, 0x3e, 0x7d, 0x7d, 0xc4, 0x03, 0x3a,
    0x01, 0x57, 0x21, 0x63, 0xe3, 0x77, 0xd9, 0xa6, 0x50, 0x79, 0x2e, 0x27, 0x87, 0x43, 0x95, 0x69,
];
const PIXEL_SHA: [u8; 32] = [
    0x55, 0x88, 0x08, 0x2f, 0xc1, 0x1b, 0xfe, 0xf2, 0xa3, 0xca, 0xb7, 0x6a, 0x9e, 0x72, 0xf1, 0x9e,
    0xe2, 0x10, 0xa3, 0xcb, 0x98, 0x15, 0x55, 0x36, 0xf2, 0xff, 0xb2, 0x2d, 0xa9, 0x8c, 0xe1, 0xf6,
];
pub(super) const SRT_BYTES: usize = 0x48;
const FRAME_BYTES: usize = 0x90;
pub(super) const MATERIAL_STRIDE: usize = 0x130;
const VERTEX_OPACITY_FLAG: u32 = 1 << 6;
const GEOMETRY_END: usize = 0x7d0 / 4;
const DEBUG_BRANCH: usize = 0x188 / 4;

#[derive(Clone, Copy)]
pub(super) struct MeshProfile {
    pub side: u32,
}

impl MeshProfile {
    pub(super) fn for_point_count(point_count: u32) -> Result<Self, Failure> {
        let side = match point_count {
            92 => 2048,
            23 | 52 | 130 => 256,
            _ => return Err(invalid("unsupported stencil mesh point count")),
        };
        Ok(Self { side })
    }

    pub(super) fn for_side(point_count: u32, side: u32) -> Result<Self, Failure> {
        match (point_count, side) {
            (92 | 130, 2048) | (130, 1024) | (23 | 52 | 92 | 130, 256) => Ok(Self { side }),
            _ => Err(invalid(
                "unsupported point count and extent for stencil mesh",
            )),
        }
    }

    pub(super) fn stencil_bytes(self) -> usize {
        (self.side * self.side) as usize
    }
}

pub(super) struct ValidatedDraw<'a> {
    pub geometry: Vec<u32>,
    pub resources: [GuestSpan<'a>; 5],
    pub profile: MeshProfile,
}

impl<'a> ValidatedDraw<'a> {
    pub(super) fn frame(&self) -> &'a [u8] {
        self.resources[2].bytes
    }

    pub(super) fn materials(&self) -> &'a [u8] {
        self.resources[3].bytes
    }
}

pub(super) fn captured<'a>(
    snapshots: &[Snapshot<'a>],
    address: u64,
    bytes: usize,
    alignment: u64,
) -> Result<GuestSpan<'a>, Failure> {
    if !(1..=MAX_CAPTURE_BYTES).contains(&bytes)
        || !address.is_multiple_of(alignment)
        || address < 4096
        || address
            .checked_add(bytes as u64)
            .is_none_or(|end| end > 1 << 48 || (address < 1 << 32 && end > 1 << 32))
    {
        return Err(invalid("invalid stencil mesh guest resource extent"));
    }
    Ok(GuestSpan {
        guest_va: address,
        bytes: snapshot_at(snapshots, address, bytes)?,
        access: Access::ReadOnly,
    })
}

fn buffer<'a>(
    snapshots: &[Snapshot<'a>],
    descriptor: &[u8],
    stride: usize,
    flags: u32,
) -> Result<GuestSpan<'a>, Failure> {
    let high = word(descriptor, 4);
    if high >> 16 != stride as u32 || word(descriptor, 12) != flags {
        return Err(invalid("unsupported stencil mesh buffer descriptor"));
    }
    let address = u64::from(word(descriptor, 0)) | u64::from(high & 0xffff) << 32;
    let bytes = word(descriptor, 8) as usize * stride;
    captured(snapshots, address, bytes, 4)
}

fn max_vertex(mesh: &[u8], point_count: u32) -> Result<usize, Failure> {
    let records_end = 12 + 16 * point_count as usize;
    if mesh.len() < records_end || word(mesh, 0) & 0x1ffff != point_count {
        return Err(invalid(
            "stencil mesh cluster records do not match the draw count",
        ));
    }
    let vertex_table_offset = records_end + 4 * word(mesh, 4) as usize;
    if vertex_table_offset > mesh.len() {
        return Err(invalid("stencil mesh index tables exceed the descriptor"));
    }
    let primitives = &mesh[records_end..vertex_table_offset];
    let vertices = &mesh[vertex_table_offset..];
    let mut max_vertex = 0;
    for cluster in 0..point_count as usize {
        let first = 12 + cluster * 16;
        let counts = word(mesh, first);
        let starts = word(mesh, first + 4);
        let vertex_count = (counts as usize & 0x7f) + 1;
        let primitive_count = (counts as usize >> 7 & 0x7f) + 1;
        let first_primitive = ((((counts as usize) << 1) & 0x10000) | (starts as usize >> 16)) * 4;
        let first_vertex = ((((counts as usize) << 2) & 0x10000) | (starts as usize & 0xffff)) * 2;
        let primitive_bytes = primitives
            .get(first_primitive..first_primitive + primitive_count * 4)
            .ok_or_else(|| invalid("stencil mesh primitive range exceeds the primitive table"))?;
        for offset in (0..primitive_bytes.len()).step_by(4) {
            let packed = word(primitive_bytes, offset) as usize;
            if [0, 7, 14]
                .iter()
                .any(|&shift| packed >> shift & 0x7f >= vertex_count)
            {
                return Err(invalid(
                    "stencil mesh triangle references an unexported vertex",
                ));
            }
        }
        let end = first_vertex + vertex_count * 2;
        // The GS reads aligned dwords, selecting either half after the load.
        if end.next_multiple_of(4) > vertices.len() {
            return Err(invalid("stencil mesh vertex range exceeds the U16 table"));
        }
        for index in vertices[first_vertex..end].chunks_exact(2) {
            max_vertex = max_vertex.max(u16::from_le_bytes(index.try_into().unwrap()) as usize);
        }
    }
    Ok(max_vertex)
}

fn validate_vertex_stream(
    stream: &[u8],
    max_vertex: usize,
    secondary_opacity_attribute: bool,
) -> Result<(), Failure> {
    if stream.len() < 0x80 || !stream.len().is_multiple_of(16) {
        return Err(invalid("invalid packed stencil vertex stream"));
    }
    for offset in [0x4, 0xc, 0x10, 0x38, 0x3c, 0x40, 0x44]
        .into_iter()
        .chain(secondary_opacity_attribute.then_some(0x30))
    {
        let metadata = word(stream, offset) as usize;
        let format = metadata & 0xf;
        let stride = (metadata >> 3) & 60;
        let base = (metadata >> 7) & !3;
        let width = match (offset, format) {
            (0x4, 6) | (0x30, _) => 4,
            (0x4, _) => 16,
            (_, 2) => 8,
            _ => 4,
        };
        if base + max_vertex * stride + width > stream.len() {
            return Err(invalid(
                "stencil mesh attribute exceeds the packed vertex stream",
            ));
        }
    }
    Ok(())
}

pub(super) fn material_range(
    frame: &[u8],
    materials: &[u8],
) -> Result<std::ops::Range<usize>, Failure> {
    if frame.len() != FRAME_BYTES {
        return Err(invalid("incomplete mesh frame"));
    }
    let count = word(frame, 0) as usize;
    if !(1..=MESH_MAX_MATERIAL_RECORDS).contains(&count)
        || materials.len() != count * MATERIAL_STRIDE
    {
        return Err(invalid(
            "mesh material count does not match the captured V#",
        ));
    }
    let start = word(frame, 0x78) as usize;
    let end = word(frame, 0x7c) as usize;
    if start >= end || end > count {
        return Err(invalid("mesh material range exceeds its captured rows"));
    }
    // Bit 1 would enable GS image reads. Bit 6 selects a bounded packed
    // vertex attribute checked in validate_resources.
    if materials
        .chunks_exact(MATERIAL_STRIDE)
        .any(|row| word(row, 0x50) & !MESH_MATERIAL_FLAG_MASK != 0)
    {
        return Err(invalid(
            "mesh material flags enable an unsupported shader path",
        ));
    }
    Ok(start..end)
}

fn validate_resources<'a>(
    request: &NeoGuestStencilMeshRequest,
    snapshots: &[Snapshot<'a>],
) -> Result<[GuestSpan<'a>; 5], Failure> {
    let srt = captured(snapshots, request.srt, SRT_BYTES, 8)?;
    let frame_va = u64::from_le_bytes(srt.bytes[0x40..0x48].try_into().unwrap());
    let frame = captured(snapshots, frame_va, FRAME_BYTES, 4)?;
    let materials = buffer(snapshots, &srt.bytes[..16], MATERIAL_STRIDE, 0x0000_5204)?;
    let mesh = buffer(snapshots, &srt.bytes[16..32], 1, 0x3000_5004)?;
    let packed_bytes = usize::try_from(request.packed_vertex_bytes)
        .map_err(|_| invalid("invalid packed stencil vertex byte count"))?;
    let fixed_extents = match request.point_count {
        23 => Some((0x37080, 0x38c0)),
        130 => Some((0xff200, 0x15990)),
        _ => None,
    };
    if fixed_extents.is_some_and(|(stream_bytes, mesh_bytes)| {
        packed_bytes != stream_bytes || mesh.bytes.len() != mesh_bytes
    }) {
        return Err(invalid(
            "small mesh requires its captured stream and mesh extents",
        ));
    }
    let packed = captured(snapshots, request.packed_vertex_stream, packed_bytes, 16)?;
    // The GS enumerates clusters from the mesh header and materials from frame[0].
    // The material range and per-row flags are independent of the geometry extent.
    material_range(frame.bytes, materials.bytes)?;
    // The GS probes the entire material table. With bit 6 set, selectors 0..3
    // use the loaded primary RGBA and selectors 4..7 load a second RGBA8 attribute.
    // The selector within either group only chooses the component after the load.
    let uses_vertex_opacity = materials
        .bytes
        .chunks_exact(MATERIAL_STRIDE)
        .any(|row| word(row, 0x50) & VERTEX_OPACITY_FLAG != 0);
    let secondary_opacity_attribute = if uses_vertex_opacity {
        match word(frame.bytes, 0x70) {
            0..=3 => false,
            4..=7 => true,
            _ => return Err(invalid("unsupported stencil mesh vertex opacity selector")),
        }
    } else {
        false
    };
    validate_vertex_stream(
        packed.bytes,
        max_vertex(mesh.bytes, request.point_count)?,
        secondary_opacity_attribute,
    )?;

    let ranges = [srt, packed, frame, materials, mesh];
    validate_ranges(&ranges)?;
    Ok(ranges)
}

pub(super) fn validate_ranges(ranges: &[GuestSpan<'_>]) -> Result<(), Failure> {
    let mut page_budget = 0;
    for (index, span) in ranges.iter().enumerate() {
        let start = span.guest_va;
        let end = start + span.bytes.len() as u64;
        page_budget += end.next_multiple_of(4096) - (start & !4095);
        if ranges[index + 1..]
            .iter()
            .any(|other| start < other.guest_va + other.bytes.len() as u64 && other.guest_va < end)
        {
            return Err(invalid(
                "stencil mesh capture contains overlapping shader resources",
            ));
        }
    }
    if page_budget > MAX_CAPTURE_BYTES as u64 {
        return Err(invalid(
            "stencil mesh pages exceed the guest resource budget",
        ));
    }
    Ok(())
}

pub(super) fn validate<'a>(
    request: &NeoGuestStencilMeshRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'a>],
) -> Result<ValidatedDraw<'a>, Failure> {
    let profile = MeshProfile::for_point_count(request.point_count)?;
    validate_profile(request, profile, false, gs, ps, snapshots)
}

pub(super) fn validate_for_side<'a>(
    request: &NeoGuestStencilMeshRequest,
    side: u32,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'a>],
) -> Result<ValidatedDraw<'a>, Failure> {
    let profile = MeshProfile::for_side(request.point_count, side)?;
    validate_profile(request, profile, true, gs, ps, snapshots)
}

fn validate_profile<'a>(
    request: &NeoGuestStencilMeshRequest,
    profile: MeshProfile,
    require_frame_side: bool,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'a>],
) -> Result<ValidatedDraw<'a>, Failure> {
    if [
        request.gs_rsrc1,
        request.gs_rsrc2,
        request.ps_rsrc1,
        request.ps_rsrc2,
    ] != [0x022c_0104, 0x0009_0014, 0x022c_0147, 0x14]
        || shader_digest(gs) != GEOMETRY_SHA
        || shader_digest(ps) != PIXEL_SHA
    {
        return Err(invalid(
            "unsupported stencil mesh shader pair or register state",
        ));
    }
    let resources = validate_resources(request, snapshots)?;
    if require_frame_side && word(resources[2].bytes, 0x10) != profile.side {
        return Err(invalid(
            "stencil mesh frame extent does not match the selected side",
        ));
    }
    // The guest-only CDBG_SYS routine after S_ENDPGM calls a PS5 callback. Keep the known
    // non-debug path and drop the unreachable routine before lowering branches.
    let mut program = gs[..GEOMETRY_END].to_vec();
    if program[DEBUG_BRANCH] != 0xbf97_0191 || program[GEOMETRY_END - 1] != 0xbf81_0000 {
        return Err(invalid("invalid stencil mesh debug branch or program end"));
    }
    program[DEBUG_BRANCH] = 0xbf80_0000;
    let geometry = lower_shader(&program, request.gs_rsrc1)?;
    Ok(ValidatedDraw {
        geometry,
        resources,
        profile,
    })
}

pub(super) fn execute(
    device: &Device,
    request: &NeoGuestStencilMeshRequest,
    draw: ValidatedDraw<'_>,
    previous: &[u8],
    mask: MeshStencilWriteMask,
) -> Result<Vec<u8>, Failure> {
    let ValidatedDraw {
        geometry,
        resources,
        profile,
    } = draw;
    let gpu = |error| (GPU_ERROR, error);
    let layout = StencilLayout::new(profile.side, profile.side).map_err(invalid)?;
    let before = layout.read_guest(previous).map_err(invalid)?;
    let mut stencil = NativeStencil::upload(device, layout, &before).map_err(gpu)?;
    let replay = GuestResources::bind(device, &resources).map_err(gpu)?;
    let srt = replay
        .lookup(request.srt, SRT_BYTES as u64, 8)
        .map_err(invalid)?;
    let vertex = replay
        .lookup(
            request.packed_vertex_stream,
            request.packed_vertex_bytes,
            16,
        )
        .map_err(invalid)?;
    let inputs: Vec<_> = replay
        .buffers()
        .filter(|bo| bo.va != srt.buffer.va && bo.va != vertex.buffer.va)
        .collect();
    let mut code = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    code.try_dwords().map_err(gpu)?[..geometry.len()].copy_from_slice(&geometry);
    let context = device.context().map_err(gpu)?;
    // The shader identities and all reachable GS memory accesses were checked above.
    // The audited PS restores its original coverage and only exports masked-off color.
    unsafe {
        gfx::draw_ngg_mesh_stencil_for_side(
            device,
            &context,
            &NggMeshStencilDraw {
                geometry: &code,
                point_count: request.point_count,
                srt: data_range(srt),
                vertex_stream: data_range(vertex),
                inputs: &inputs,
                stencil: &stencil,
            },
            mask,
            profile.side,
        )
    }
    .map_err(gpu)?;
    let after = stencil.read_rows().map_err(gpu)?;
    if before
        .iter()
        .zip(&after)
        .any(|(&old, &new)| new != old && new != (old | mask.bits()))
    {
        return Err(gpu(
            "stencil mesh wrote outside its verified update mask".into()
        ));
    }
    let mut tiled = previous.to_vec();
    layout.write_guest(&after, &mut tiled).map_err(gpu)?;
    Ok(tiled)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOT: u64 = 0x1000;
    const FRAME: u64 = 0x2000;
    const MATERIALS: u64 = 0x3000;
    const MESH: u64 = 0x6000;
    const PACKED: u64 = 0x7000;
    const PACKED_SIZE: usize = 256;
    const REQUEST: NeoGuestStencilMeshRequest = NeoGuestStencilMeshRequest {
        struct_size: size_of::<NeoGuestStencilMeshRequest>() as u32,
        point_count: 92,
        gs_rsrc1: 0x022c_0104,
        gs_rsrc2: 0x0009_0014,
        ps_rsrc1: 0x022c_0147,
        ps_rsrc2: 0x14,
        srt: ROOT,
        packed_vertex_stream: PACKED,
        packed_vertex_bytes: PACKED_SIZE as u64,
    };

    fn set_word(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn authored_inputs(point_count: u32, material_count: usize) -> [(u64, Vec<u8>); 5] {
        let records_end = 12 + 16 * point_count as usize;
        let mut mesh = vec![0; records_end + 4 + 8];
        set_word(&mut mesh, 0, 0x8000_0000 | point_count);
        set_word(&mut mesh, 4, 1); // One primitive dword, then the packed U16 table.
        for point in 0..point_count as usize {
            set_word(&mut mesh, 12 + point * 16, 2); // Three vertices, one primitive.
        }
        set_word(&mut mesh, records_end, (2 << 14) | (1 << 7));
        set_word(&mut mesh, records_end + 4, (3 << 16) | 1);
        set_word(&mut mesh, records_end + 8, 5);

        let mut srt = vec![0; SRT_BYTES];
        for (i, value) in [
            MATERIALS as u32,
            (MATERIAL_STRIDE as u32) << 16,
            material_count as u32,
            0x5204,
            MESH as u32,
            1 << 16,
            mesh.len() as u32,
            0x3000_5004,
        ]
        .into_iter()
        .enumerate()
        {
            set_word(&mut srt, i * 4, value);
        }
        srt[0x40..0x48].copy_from_slice(&FRAME.to_le_bytes());
        let mut frame = vec![0; FRAME_BYTES];
        set_word(&mut frame, 0, material_count as u32);
        set_word(&mut frame, 0x7c, material_count as u32);
        let mut materials = vec![0; material_count * MATERIAL_STRIDE];
        if material_count == 3 {
            set_word(&mut materials, 2 * MATERIAL_STRIDE + 0x50, 0x8000_0004);
        }
        let mut packed = vec![0; PACKED_SIZE];
        for offset in [0x4, 0xc, 0x10, 0x38, 0x3c, 0x40, 0x44] {
            set_word(&mut packed, offset, (0x80 << 7) | (8 << 3) | 2);
        }
        [
            (ROOT, srt),
            (FRAME, frame),
            (MATERIALS, materials),
            (MESH, mesh),
            (PACKED, packed),
        ]
    }

    #[test]
    fn checks_mesh_local_indices_and_the_last_packed_halfword() {
        let mut capture = authored_inputs(REQUEST.point_count, 4);
        let mesh = &mut capture[3].1;
        assert_eq!(max_vertex(mesh, REQUEST.point_count).unwrap(), 5);
        let records_end = 12 + 16 * REQUEST.point_count as usize;
        set_word(mesh, records_end, 3 << 14);
        assert!(
            max_vertex(mesh, REQUEST.point_count)
                .unwrap_err()
                .1
                .contains("unexported")
        );
        set_word(mesh, records_end, (2 << 14) | (1 << 7));
        mesh.pop(); // The final U16 exists, but the enclosing dword does not.
        assert!(
            max_vertex(mesh, REQUEST.point_count)
                .unwrap_err()
                .1
                .contains("U16 table")
        );
    }

    #[test]
    fn requires_complete_geometry_and_a_dead_image_branch() {
        let check = |capture: &[(u64, Vec<u8>); 5]| {
            let snapshots = capture
                .each_ref()
                .map(|(va, bytes)| (*va, bytes.as_slice()));
            validate_resources(&REQUEST, &snapshots).map(|_| ())
        };
        let mut capture = authored_inputs(REQUEST.point_count, 4);
        check(&capture).unwrap();
        set_word(&mut capture[2].1, 0x130 + 0x50, 2);
        assert!(check(&capture).unwrap_err().1.contains("material flags"));
        set_word(&mut capture[2].1, 0x130 + 0x50, 0x0800_0004);
        check(&capture).unwrap();
        set_word(&mut capture[2].1, 0x130 + 0x50, 0x0400_0000);
        check(&capture).unwrap();
        set_word(&mut capture[2].1, 0x130 + 0x50, 0x8);
        check(&capture).unwrap();
        set_word(&mut capture[4].1, 0xc, (0xf0 << 7) | (8 << 3) | 2);
        assert!(check(&capture).unwrap_err().1.contains("attribute exceeds"));
        set_word(&mut capture[4].1, 0xc, (0x80 << 7) | (8 << 3) | 2);
        capture[3].1.pop();
        assert!(check(&capture).unwrap_err().1.contains("missing"));
    }

    #[test]
    fn checks_vertex_opacity_attribute_selected_by_material_flags() {
        let request = NeoGuestStencilMeshRequest {
            point_count: 52,
            ..REQUEST
        };
        let check = |capture: &[(u64, Vec<u8>); 5]| {
            let snapshots = capture
                .each_ref()
                .map(|(va, bytes)| (*va, bytes.as_slice()));
            validate_resources(&request, &snapshots).map(|_| ())
        };
        let mut capture = authored_inputs(request.point_count, 2);
        set_word(&mut capture[1].1, 0x7c, 1);
        // The GS also sees rows outside the active PS window.
        set_word(&mut capture[2].1, 0x50, 0x0800_0000);
        set_word(
            &mut capture[2].1,
            MATERIAL_STRIDE + 0x50,
            VERTEX_OPACITY_FLAG,
        );
        set_word(&mut capture[4].1, 0x30, (0xd8 << 7) | (8 << 3) | 2);

        for selector in 0..=3 {
            set_word(&mut capture[1].1, 0x70, selector);
            check(&capture).unwrap();
        }
        for selector in 4..=7 {
            set_word(&mut capture[1].1, 0x70, selector);
            assert!(check(&capture).unwrap_err().1.contains("attribute exceeds"));
        }
        // Five strides plus the fixed RGBA8 fetch exactly fits this stream.
        // The metadata format nibble does not affect this instruction's width.
        set_word(&mut capture[4].1, 0x30, (0xd4 << 7) | (8 << 3) | 2);
        for selector in 4..=7 {
            set_word(&mut capture[1].1, 0x70, selector);
            check(&capture).unwrap();
        }
        for selector in [8, u32::MAX] {
            set_word(&mut capture[1].1, 0x70, selector);
            assert!(check(&capture).unwrap_err().1.contains("opacity selector"));
        }
        set_word(&mut capture[1].1, 0x70, 2);
        set_word(
            &mut capture[2].1,
            MATERIAL_STRIDE + 0x50,
            VERTEX_OPACITY_FLAG | 2,
        );
        assert!(check(&capture).unwrap_err().1.contains("material flags"));
    }

    #[test]
    fn validates_small_mesh_full_cluster_and_material_ranges() {
        let request = NeoGuestStencilMeshRequest {
            point_count: 52,
            ..REQUEST
        };
        let profile = MeshProfile::for_point_count(request.point_count).unwrap();
        assert_eq!(profile.side, 256);
        assert_eq!(profile.stencil_bytes(), 65_536);
        assert_eq!(
            MeshProfile::for_point_count(92).unwrap().stencil_bytes(),
            4_194_304
        );
        assert!(MeshProfile::for_point_count(53).is_err());
        assert_eq!(
            MeshProfile::for_side(130, 2048).unwrap().stencil_bytes(),
            4_194_304
        );
        assert_eq!(
            MeshProfile::for_side(130, 1024).unwrap().stencil_bytes(),
            1_048_576
        );
        assert!(MeshProfile::for_side(52, 2048).is_err());
        assert!(MeshProfile::for_side(92, 1024).is_err());
        assert_eq!(
            MeshProfile::for_side(92, 256).unwrap().stencil_bytes(),
            65_536
        );
        let check = |capture: &[(u64, Vec<u8>); 5]| {
            let snapshots = capture
                .each_ref()
                .map(|(va, bytes)| (*va, bytes.as_slice()));
            validate_resources(&request, &snapshots).map(|_| ())
        };
        let mut capture = authored_inputs(request.point_count, 5);
        check(&capture).unwrap();
        set_word(&mut capture[1].1, 0, 4);
        assert!(check(&capture).unwrap_err().1.contains("material count"));
        set_word(&mut capture[1].1, 0, 5);
        set_word(&mut capture[1].1, 0x70, 8);
        set_word(&mut capture[2].1, 4 * MATERIAL_STRIDE + 0x50, 0x40);
        assert!(check(&capture).unwrap_err().1.contains("opacity selector"));
        set_word(&mut capture[2].1, 4 * MATERIAL_STRIDE + 0x50, 0);
        set_word(&mut capture[3].1, 0, 0x8000_0035);
        assert!(check(&capture).unwrap_err().1.contains("cluster records"));
        set_word(&mut capture[3].1, 0, 0x8000_0034);
        let last = 12 + 16 * 51;
        set_word(&mut capture[3].1, last + 4, 0x1_0000);
        assert!(check(&capture).unwrap_err().1.contains("primitive table"));
        set_word(&mut capture[3].1, last + 4, 2);
        assert!(check(&capture).unwrap_err().1.contains("U16 table"));

        for count in [1, 3, MESH_MAX_MATERIAL_RECORDS] {
            check(&authored_inputs(request.point_count, count)).unwrap();
        }
        let mut capture = authored_inputs(request.point_count, 3);
        set_word(&mut capture[2].1, 2 * MATERIAL_STRIDE + 0x50, 0x8000_0000);
        set_word(&mut capture[2].1, MATERIAL_STRIDE + 0x50, 0x1c);
        check(&capture).unwrap();
        set_word(&mut capture[1].1, 0x7c, 4);
        assert!(check(&capture).unwrap_err().1.contains("material range"));
        let over_limit = authored_inputs(request.point_count, MESH_MAX_MATERIAL_RECORDS + 1);
        assert!(check(&over_limit).unwrap_err().1.contains("material count"));
    }

    #[test]
    fn validates_measured_twenty_three_and_one_hundred_thirty_point_extents() {
        for (count, material_count, mesh_bytes, packed_bytes) in [
            (23, 1, 0x38c0, 0x37080),
            (23, 2, 0x38c0, 0x37080),
            (23, MESH_MAX_MATERIAL_RECORDS, 0x38c0, 0x37080),
            (130, 1, 0x15990, 0xff200),
            (130, 2, 0x15990, 0xff200),
            (130, MESH_MAX_MATERIAL_RECORDS, 0x15990, 0xff200),
        ] {
            let request = NeoGuestStencilMeshRequest {
                point_count: count,
                packed_vertex_stream: 0x20000,
                packed_vertex_bytes: packed_bytes as u64,
                ..REQUEST
            };
            assert_eq!(
                MeshProfile::for_point_count(count).unwrap().stencil_bytes(),
                65536
            );
            let mut capture = authored_inputs(count, material_count);
            set_word(&mut capture[0].1, 0x18, mesh_bytes as u32);
            capture[3].1.resize(mesh_bytes, 0);
            capture[4].0 = request.packed_vertex_stream;
            capture[4].1.resize(packed_bytes, 0);
            let check = |request: &NeoGuestStencilMeshRequest, capture: &[(u64, Vec<u8>); 5]| {
                let snapshots = capture
                    .each_ref()
                    .map(|(va, bytes)| (*va, bytes.as_slice()));
                validate_resources(request, &snapshots).map(|_| ())
            };
            check(&request, &capture).unwrap();
            let wrong = NeoGuestStencilMeshRequest {
                packed_vertex_bytes: packed_bytes as u64 - 16,
                ..request
            };
            assert!(
                check(&wrong, &capture)
                    .unwrap_err()
                    .1
                    .contains("captured stream")
            );
            let last = 12 + 16 * (count as usize - 1);
            set_word(&mut capture[3].1, last + 4, 0x1_0000);
            assert!(
                check(&request, &capture)
                    .unwrap_err()
                    .1
                    .contains("primitive table")
            );
        }
    }

    #[test]
    #[ignore = "requires the live one-material 23-point stencil capture"]
    fn captured_23_point_stencil_accepts_one_material_row() {
        let path = std::path::PathBuf::from(std::env::var_os("NEO_STENCIL_23_CAPTURE").unwrap());
        check_stencil_capture(&path, 23, 1);
    }

    #[test]
    #[ignore = "requires the live 130-point stencil write-mask capture"]
    fn captured_130_point_stencil_accepts_both_verified_write_masks() {
        let path = std::path::PathBuf::from(std::env::var_os("NEO_STENCIL_130_CAPTURE").unwrap());
        check_stencil_capture(&path, 130, 1);
    }

    #[test]
    #[ignore = "requires the live 130-point two-material stencil capture"]
    fn captured_130_point_stencil_accepts_two_material_rows() {
        let path =
            std::path::PathBuf::from(std::env::var_os("NEO_STENCIL_130_TWO_CAPTURE").unwrap());
        check_stencil_capture(&path, 130, 2);
    }

    #[test]
    #[ignore = "requires local point mesh captures with both opacity selectors"]
    fn captured_vertex_opacity_selectors_validate() {
        let root =
            std::path::PathBuf::from(std::env::var_os("NEO_STENCIL_OPACITY_CAPTURES").unwrap());
        for (name, selector) in [("primary", 1), ("secondary", 4)] {
            let path = root.join(name);
            let frame = std::fs::read(path.join("point-frame.bin")).unwrap();
            let materials = std::fs::read(path.join("point-material-before.storage.bin")).unwrap();
            assert_eq!(word(&frame, 0x70), selector);
            assert_eq!(
                word(&materials, MATERIAL_STRIDE + 0x50),
                VERTEX_OPACITY_FLAG
            );
            check_stencil_capture(&path, 52, 2);
        }
    }

    fn check_stencil_capture(path: &std::path::Path, point_count: u32, material_count: usize) {
        let manifest = std::fs::read_to_string(path.join("manifest.txt")).unwrap();
        let files = [
            "point-shared-srt.bin",
            "point-gs-packed-stream.bin",
            "point-frame.bin",
            "point-material-before.storage.bin",
            "point-gs-mesh.bin",
        ];
        let addresses = files.map(|file| {
            let prefix = format!("{file} VA 0x");
            let line = manifest
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .unwrap();
            u64::from_str_radix(line.split_ascii_whitespace().next().unwrap(), 16).unwrap()
        });
        let read = |file| std::fs::read(path.join(file)).unwrap();
        let storage = files.map(read);
        let snapshots: [Snapshot<'_>; 5] =
            std::array::from_fn(|i| (addresses[i], storage[i].as_slice()));
        let words = |file| {
            read(file)
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let request = NeoGuestStencilMeshRequest {
            point_count,
            srt: addresses[0],
            packed_vertex_stream: addresses[1],
            packed_vertex_bytes: storage[1].len() as u64,
            ..REQUEST
        };
        let gs = words("GS_0e34cf3532eb4481.bin");
        let ps = words("PS_4937508ca7e6a749.bin");
        let draw = validate(&request, &gs, &ps, &snapshots).unwrap();
        assert_eq!(draw.profile.stencil_bytes(), 65536);
        assert_eq!(
            material_range(draw.frame(), draw.materials()).unwrap(),
            0..material_count
        );
        assert_eq!(draw.materials().len(), material_count * MATERIAL_STRIDE);

        let ranges = snapshots.map(|(address, bytes)| crate::NeoGuestReadRange {
            address,
            bytes: bytes.as_ptr(),
            size: bytes.len(),
        });
        for (mask, expected) in [
            (0, crate::INVALID_ARGUMENT),
            (
                1,
                if point_count == 130 {
                    crate::OK
                } else {
                    crate::INVALID_ARGUMENT
                },
            ),
            (2, crate::OK),
            (3, crate::INVALID_ARGUMENT),
        ] {
            let status = unsafe {
                crate::guest_stencil_mesh_abi::neo_renderer_validate_guest_stencil_mesh_with_mask(
                    &request,
                    mask,
                    gs.as_ptr(),
                    gs.len(),
                    ps.as_ptr(),
                    ps.len(),
                    ranges.as_ptr(),
                    ranges.len(),
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(
                status, expected,
                "preflight mask {mask} for {point_count} points"
            );
        }
        let legacy = unsafe {
            crate::guest_stencil_mesh_abi::neo_renderer_validate_guest_stencil_mesh(
                &request,
                gs.as_ptr(),
                gs.len(),
                ps.as_ptr(),
                ps.len(),
                ranges.as_ptr(),
                ranges.len(),
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(legacy, crate::OK);

        let write_mask = if point_count == 130 { 1 } else { 2 };
        let validate_side = |side, ranges: &[crate::NeoGuestReadRange]| unsafe {
            crate::guest_stencil_mesh_abi::neo_renderer_validate_guest_stencil_mesh_for_side(
                &request,
                side,
                write_mask,
                gs.as_ptr(),
                gs.len(),
                ps.as_ptr(),
                ps.len(),
                ranges.as_ptr(),
                ranges.len(),
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(validate_side(256, &ranges), crate::OK);
        assert_eq!(validate_side(2048, &ranges), crate::INVALID_ARGUMENT);
        if point_count == 130 {
            let mut frame = storage[2].clone();
            set_word(&mut frame, 0x10, 2048);
            let mut large_ranges = ranges;
            large_ranges[2].bytes = frame.as_ptr();
            assert_eq!(validate_side(2048, &large_ranges), crate::OK);
            assert_eq!(validate_side(256, &large_ranges), crate::INVALID_ARGUMENT);
        }
    }

    #[test]
    #[ignore = "requires the existing private stencil shader capture"]
    fn captured_shaders_validate_without_the_debug_callback() {
        fn words(path: &std::path::Path) -> Vec<u32> {
            std::fs::read(path)
                .unwrap()
                .chunks_exact(4)
                .map(|dword| u32::from_le_bytes(dword.try_into().unwrap()))
                .collect()
        }
        let root = std::path::PathBuf::from(std::env::var_os("NEO_STENCIL_CAPTURE").unwrap());
        let gs = words(&root.join("GS_0e34cf3532eb4481.bin"));
        let ps = words(&root.join("PS_4937508ca7e6a749.bin"));
        for (point_count, material_count) in [(92, 4), (52, 5), (52, 3), (52, 1)] {
            let request = NeoGuestStencilMeshRequest {
                point_count,
                ..REQUEST
            };
            let capture = authored_inputs(point_count, material_count);
            let snapshots = capture
                .each_ref()
                .map(|(va, bytes)| (*va, bytes.as_slice()));
            let native = validate(&request, &gs, &ps, &snapshots).unwrap();
            assert_eq!(native.geometry[DEBUG_BRANCH], 0xbf80_0000);
            assert!(!native.geometry.contains(&0xe004_0018));
            let mut corrupt = gs.clone();
            corrupt[0] ^= 1;
            assert!(validate(&request, &corrupt, &ps, &snapshots).is_err());
        }
    }
}
