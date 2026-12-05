//! Checked FFI views and atomic host writeback for the captured volume dispatches.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_cull_abi::NeoGuestCullRead;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments, read_span};
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestReadRange, NeoRenderer, call,
};
use neo_amd::hw::{
    guest_resources::{Access, GuestSpan},
    guest_volume::{self, ImageView, Request, resonance_upload, scene_mips, scene_records},
};
use std::{
    ffi::{c_char, c_void},
    ops::Range,
    ptr, slice,
};

const SEED_DWORDS: usize = 368;
const COPY_DWORDS: usize = 36;
const PROPAGATION_DWORDS: usize = 840;
const PROPAGATION_MIXED_DWORDS: usize = guest_volume::PROPAGATION_MIXED_DWORDS;
const FILTER_DWORDS: usize = 780;
const FILTER_MIXED_DWORDS: usize = guest_volume::FILTER_MIXED_DWORDS;
const RELAXATION_DWORDS: usize = 148;
const CORRECTION_DWORDS: usize = 180;
const INDEX_DWORDS: usize = guest_volume::index::INDEX_DWORDS;
const RECORD_DWORDS: usize = guest_volume::record::RECORD_DWORDS;
const TERRAIN_DWORDS: usize = guest_volume::terrain::TERRAIN_DWORDS;
const SHAPE_DWORDS: usize = guest_volume::shape_force::SHAPE_DWORDS;
const BOUNDARY_XZ_DWORDS: usize = guest_volume::boundary::BOUNDARY_DWORDS[0];
const BOUNDARY_Y_DWORDS: usize = guest_volume::boundary::BOUNDARY_DWORDS[1];
const REDUCTION_DWORDS: usize = guest_volume::reduction::REDUCTION_DWORDS;
const RECOMBINE_DWORDS: usize = guest_volume::recombine::RECOMBINE_DWORDS;
const CLUSTER_DWORDS: usize = guest_volume::cluster::CLUSTER_DWORDS;
const SCENE_SETUP_DWORDS: usize = guest_volume::scene::SCENE_DWORDS[0];
const SCENE_TEXTURES_DWORDS: usize = guest_volume::scene::SCENE_DWORDS[1];
const SCENE_VOLUME_DWORDS: usize = guest_volume::scene::SCENE_DWORDS[2];
const SCENE_TABLE_DWORDS: usize = guest_volume::scene::SCENE_DWORDS[3];
const SCENE_ATMOSPHERE_DWORDS: usize = guest_volume::scene::SCENE_DWORDS[4];
const SCENE_SCATTER_DWORDS: usize = guest_volume::scene::SCENE_DWORDS[7];
const SCENE_CURVE_DWORDS: usize = guest_volume::scene::SCENE_DWORDS[8];
const SCENE_BLEND_DWORDS: usize = guest_volume::scene::SCENE_DWORDS[9];
const SCENE_MIP_BLUR_DWORDS: usize = 64;
const SCENE_RECORD_VOLUME_DWORDS: usize = scene_records::E19D_DWORDS;
const SCENE_RECORD_BUFFER_DWORDS: usize = scene_records::RECORD_DWORDS;
const SEED_BYTES: usize = SEED_DWORDS * size_of::<u32>();
const COPY_BYTES: usize = COPY_DWORDS * size_of::<u32>();
const PROPAGATION_BYTES: usize = PROPAGATION_DWORDS * size_of::<u32>();
const PROPAGATION_MIXED_BYTES: usize = PROPAGATION_MIXED_DWORDS * size_of::<u32>();
const FILTER_BYTES: usize = FILTER_DWORDS * size_of::<u32>();
const FILTER_MIXED_BYTES: usize = FILTER_MIXED_DWORDS * size_of::<u32>();
const RELAXATION_BYTES: usize = RELAXATION_DWORDS * size_of::<u32>();
const CORRECTION_BYTES: usize = CORRECTION_DWORDS * size_of::<u32>();
const INDEX_BYTES: usize = INDEX_DWORDS * size_of::<u32>();
const RECORD_BYTES: usize = RECORD_DWORDS * size_of::<u32>();
const TERRAIN_BYTES: usize = TERRAIN_DWORDS * size_of::<u32>();
const SHAPE_BYTES: usize = SHAPE_DWORDS * size_of::<u32>();
const BOUNDARY_XZ_BYTES: usize = BOUNDARY_XZ_DWORDS * size_of::<u32>();
const BOUNDARY_Y_BYTES: usize = BOUNDARY_Y_DWORDS * size_of::<u32>();
const REDUCTION_BYTES: usize = REDUCTION_DWORDS * size_of::<u32>();
const RECOMBINE_BYTES: usize = RECOMBINE_DWORDS * size_of::<u32>();
const CLUSTER_BYTES: usize = CLUSTER_DWORDS * size_of::<u32>();
const SCENE_SETUP_BYTES: usize = SCENE_SETUP_DWORDS * size_of::<u32>();
const SCENE_TEXTURES_BYTES: usize = SCENE_TEXTURES_DWORDS * size_of::<u32>();
const SCENE_VOLUME_BYTES: usize = SCENE_VOLUME_DWORDS * size_of::<u32>();
const SCENE_TABLE_BYTES: usize = SCENE_TABLE_DWORDS * size_of::<u32>();
const SCENE_ATMOSPHERE_BYTES: usize = SCENE_ATMOSPHERE_DWORDS * size_of::<u32>();
const SCENE_SCATTER_BYTES: usize = SCENE_SCATTER_DWORDS * size_of::<u32>();
const SCENE_CURVE_BYTES: usize = SCENE_CURVE_DWORDS * size_of::<u32>();
const SCENE_BLEND_BYTES: usize = SCENE_BLEND_DWORDS * size_of::<u32>();
const SCENE_MIP_BLUR_BYTES: usize = SCENE_MIP_BLUR_DWORDS * size_of::<u32>();
const SCENE_RECORD_VOLUME_BYTES: usize = SCENE_RECORD_VOLUME_DWORDS * size_of::<u32>();
const SCENE_RECORD_BUFFER_BYTES: usize = SCENE_RECORD_BUFFER_DWORDS * size_of::<u32>();
const LEGACY_MAX_INPUTS: usize = 3;
const MAX_INPUTS: usize = 5;
const MAX_OUTPUTS: usize = 5;

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct NeoGuestVolumeImageView {
    data: NeoGuestBufferRange,
    extent: [u32; 3],
    format: u32,
    srt_offset: u32,
    required_upload_bytes: u32,
}

impl From<ImageView> for NeoGuestVolumeImageView {
    fn from(view: ImageView) -> Self {
        Self {
            data: view.guest_range.into(),
            extent: view.extent,
            format: view.format,
            srt_offset: view.srt_offset as u32,
            required_upload_bytes: 0,
        }
    }
}

#[repr(C)]
pub struct NeoGuestVolumeViews {
    scalar: NeoGuestBufferRange,
    input_count: u32,
    output_count: u32,
    requires_before: u32,
    reserved: u32,
    inputs: [NeoGuestVolumeImageView; LEGACY_MAX_INPUTS],
    outputs: [NeoGuestVolumeImageView; MAX_OUTPUTS],
}

#[derive(Default)]
#[repr(C)]
pub struct NeoGuestVolumeViewsV2 {
    scalar: NeoGuestBufferRange,
    input_count: u32,
    output_count: u32,
    requires_before: u32,
    reserved: u32,
    inputs: [NeoGuestVolumeImageView; MAX_INPUTS],
    outputs: [NeoGuestVolumeImageView; MAX_OUTPUTS],
}

#[repr(C)]
pub struct NeoGuestVolumeOutput {
    address: u64,
    bytes: *mut u8,
    size: usize,
}

#[repr(C)]
pub struct NeoGuestVolumeUploadViews {
    source: NeoGuestBufferRange,
    destination: NeoGuestVolumeImageView,
    requires_before: u32,
}

const UPLOAD_SHADER_BYTES: usize = resonance_upload::SHADER_DWORDS * size_of::<u32>();

struct UploadArguments<'a> {
    request: Request,
    code: [u8; UPLOAD_SHADER_BYTES],
    buffers: [u32; 8],
    controls: GuestSpan<'a>,
}

impl UploadArguments<'_> {
    fn views(&self) -> Result<resonance_upload::UploadViews, Failure> {
        resonance_upload::validate(&self.request, &self.code, self.buffers, self.controls)
            .map_err(invalid)
    }
}

unsafe fn upload_arguments<'a>(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    controls_view: *const u32,
    controls: *const NeoGuestReadRange,
) -> Result<UploadArguments<'a>, Failure> {
    if controls_view.is_null() || !controls_view.is_aligned() {
        return Err(invalid("invalid volume upload controls descriptor"));
    }
    let (request, code) =
        unsafe { read_arguments::<UPLOAD_SHADER_BYTES>(request, code, code_dwords) }?;
    let mut buffers = [0; 8];
    buffers[..4].copy_from_slice(&request.user_data[8..12]);
    buffers[4..].copy_from_slice(unsafe { slice::from_raw_parts(controls_view, 4) });
    let request = Request {
        groups: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        user_data: request.user_data[..8].try_into().unwrap(),
    };
    let controls = unsafe { read_span(controls, resonance_upload::CONTROLS_BYTES) }?;
    Ok(UploadArguments {
        request,
        code,
        buffers,
        controls,
    })
}

/// # Safety
/// Inputs must be readable. Output views and error storage must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_volume_upload(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    controls_view: *const u32,
    controls: *const NeoGuestReadRange,
    output: *mut NeoGuestVolumeUploadViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err(invalid("invalid guest volume upload views pointer"));
        }
        let args =
            unsafe { upload_arguments(request, code, code_dwords, controls_view, controls) }?;
        let views = args.views()?;
        unsafe {
            output.write(NeoGuestVolumeUploadViews {
                source: views.source.into(),
                destination: views.destination.into(),
                requires_before: u32::from(views.requires_before),
            });
        }
        Ok(())
    })
}

/// # Safety
/// Inputs must be readable. The output and error spans must be writable and disjoint from
/// each other and the inputs. The output bytes must also be readable for a padded volume.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_volume_upload(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    controls_view: *const u32,
    controls: *const NeoGuestReadRange,
    source: *const NeoGuestReadRange,
    output: *const NeoGuestVolumeOutput,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || output.is_null() || !output.is_aligned()
        {
            return Err(invalid(
                "invalid guest volume upload renderer or output pointer",
            ));
        }
        let args =
            unsafe { upload_arguments(request, code, code_dwords, controls_view, controls) }?;
        let views = args.views()?;
        let source =
            unsafe { read_span(source, (views.source.end - views.source.start) as usize) }?;
        let output = unsafe { &*output };
        let destination: NeoGuestBufferRange = views.destination.guest_range.into();
        if output.bytes.is_null()
            || output.bytes.addr().checked_add(output.size).is_none()
            || output.address != destination.address
            || output.size as u64 != destination.bytes
            || output_overlaps_input(output, args.controls)
            || output_overlaps_input(output, source)
        {
            return Err(invalid(
                "guest volume upload output differs from its checked disjoint view",
            ));
        }
        let before = views.requires_before.then(|| GuestSpan {
            guest_va: output.address,
            bytes: unsafe { slice::from_raw_parts(output.bytes.cast_const(), output.size) },
            access: Access::ReadOnly,
        });
        let device = unsafe { &*renderer }.platform.device();
        let done = resonance_upload::execute(
            device,
            &args.request,
            &args.code,
            args.buffers,
            args.controls,
            source,
            before,
        )
        .map_err(|message| (GPU_ERROR, message))?;
        if done.guest_va != output.address || done.guest_bytes.len() != output.size {
            return Err((
                INTERNAL_ERROR,
                "guest volume upload returned a different write range".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(done.guest_bytes.as_ptr(), output.bytes, output.size) };
        Ok(())
    })
}

struct Arguments<'a> {
    request: Request,
    user_data_8: u32,
    code: Vec<u8>,
    srt: GuestSpan<'a>,
}

fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

unsafe fn arguments<'a>(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
) -> Result<Arguments<'a>, Failure> {
    let (request, code, srt_bytes) = match code_dwords {
        SEED_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<SEED_BYTES>(request, code, code_dwords) }?;
            (request, code.to_vec(), 0xb0)
        }
        COPY_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<COPY_BYTES>(request, code, code_dwords) }?;
            (request, code.to_vec(), 0x80)
        }
        PROPAGATION_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<PROPAGATION_BYTES>(request, code, code_dwords) }?;
            let srt_bytes = if request.rsrc1 == 0x402c_0188 && request.rsrc2 == 0x988 {
                guest_volume::scene::SCENE_SRT_BYTES[6]
            } else {
                0x110
            };
            (request, code.to_vec(), srt_bytes)
        }
        PROPAGATION_MIXED_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<PROPAGATION_MIXED_BYTES>(request, code, code_dwords) }?;
            (request, code.to_vec(), guest_volume::PROPAGATION_SRT_BYTES)
        }
        FILTER_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<FILTER_BYTES>(request, code, code_dwords) }?;
            (request, code.to_vec(), 0xd0)
        }
        FILTER_MIXED_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<FILTER_MIXED_BYTES>(request, code, code_dwords) }?;
            (request, code.to_vec(), guest_volume::FILTER_SRT_BYTES)
        }
        RELAXATION_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<RELAXATION_BYTES>(request, code, code_dwords) }?;
            (request, code.to_vec(), 0x50)
        }
        CORRECTION_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<CORRECTION_BYTES>(request, code, code_dwords) }?;
            (request, code.to_vec(), 0x70)
        }
        INDEX_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<INDEX_BYTES>(request, code, code_dwords) }?;
            (request, code.to_vec(), guest_volume::index::INDEX_SRT_BYTES)
        }
        RECORD_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<RECORD_BYTES>(request, code, code_dwords) }?;
            (
                request,
                code.to_vec(),
                guest_volume::record::RECORD_SRT_BYTES,
            )
        }
        TERRAIN_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<TERRAIN_BYTES>(request, code, code_dwords) }?;
            let bytes = if request.rsrc1 == 0x402c_008a && request.rsrc2 == 0x98c {
                0x40
            } else {
                guest_volume::terrain::TERRAIN_SRT_BYTES
            };
            (request, code.to_vec(), bytes)
        }
        SHAPE_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<SHAPE_BYTES>(request, code, code_dwords) }?;
            (
                request,
                code.to_vec(),
                guest_volume::shape_force::SHAPE_SRT_BYTES,
            )
        }
        BOUNDARY_XZ_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<BOUNDARY_XZ_BYTES>(request, code, code_dwords) }?;
            (
                request,
                code.to_vec(),
                guest_volume::boundary::BOUNDARY_SRT_BYTES,
            )
        }
        BOUNDARY_Y_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<BOUNDARY_Y_BYTES>(request, code, code_dwords) }?;
            (
                request,
                code.to_vec(),
                guest_volume::boundary::BOUNDARY_SRT_BYTES,
            )
        }
        REDUCTION_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<REDUCTION_BYTES>(request, code, code_dwords) }?;
            (
                request,
                code.to_vec(),
                guest_volume::reduction::REDUCTION_SRT_BYTES,
            )
        }
        RECOMBINE_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<RECOMBINE_BYTES>(request, code, code_dwords) }?;
            (
                request,
                code.to_vec(),
                guest_volume::recombine::RECOMBINE_SRT_BYTES,
            )
        }
        CLUSTER_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<CLUSTER_BYTES>(request, code, code_dwords) }?;
            (
                request,
                code.to_vec(),
                guest_volume::cluster::CLUSTER_SRT_BYTES,
            )
        }
        SCENE_SETUP_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<SCENE_SETUP_BYTES>(request, code, code_dwords) }?;
            let bytes = if request.rsrc1 == 0x402c_00c5 && request.rsrc2 == 0x10988 {
                0xa0
            } else {
                guest_volume::scene::SCENE_SRT_BYTES[0]
            };
            (request, code.to_vec(), bytes)
        }
        SCENE_TEXTURES_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<SCENE_TEXTURES_BYTES>(request, code, code_dwords) }?;
            (
                request,
                code.to_vec(),
                guest_volume::scene::SCENE_SRT_BYTES[1],
            )
        }
        SCENE_VOLUME_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<SCENE_VOLUME_BYTES>(request, code, code_dwords) }?;
            (
                request,
                code.to_vec(),
                guest_volume::scene::SCENE_SRT_BYTES[2],
            )
        }
        SCENE_TABLE_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<SCENE_TABLE_BYTES>(request, code, code_dwords) }?;
            (
                request,
                code.to_vec(),
                guest_volume::scene::SCENE_SRT_BYTES[3],
            )
        }
        SCENE_ATMOSPHERE_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<SCENE_ATMOSPHERE_BYTES>(request, code, code_dwords) }?;
            let stage = if request.rsrc1 == 0x402c_0145 { 4 } else { 5 };
            (
                request,
                code.to_vec(),
                guest_volume::scene::SCENE_SRT_BYTES[stage],
            )
        }
        SCENE_SCATTER_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<SCENE_SCATTER_BYTES>(request, code, code_dwords) }?;
            (
                request,
                code.to_vec(),
                guest_volume::scene::SCENE_SRT_BYTES[7],
            )
        }
        SCENE_CURVE_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<SCENE_CURVE_BYTES>(request, code, code_dwords) }?;
            (
                request,
                code.to_vec(),
                guest_volume::scene::SCENE_SRT_BYTES[8],
            )
        }
        SCENE_BLEND_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<SCENE_BLEND_BYTES>(request, code, code_dwords) }?;
            (
                request,
                code.to_vec(),
                guest_volume::scene::SCENE_SRT_BYTES[9],
            )
        }
        SCENE_MIP_BLUR_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<SCENE_MIP_BLUR_BYTES>(request, code, code_dwords) }?;
            (request, code.to_vec(), 0x40)
        }
        SCENE_RECORD_VOLUME_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<SCENE_RECORD_VOLUME_BYTES>(request, code, code_dwords) }?;
            (request, code.to_vec(), scene_records::SRT_BYTES)
        }
        SCENE_RECORD_BUFFER_DWORDS => {
            let (request, code) =
                unsafe { read_arguments::<SCENE_RECORD_BUFFER_BYTES>(request, code, code_dwords) }?;
            (request, code.to_vec(), scene_records::SRT_BYTES)
        }
        _ => return Err(invalid("invalid guest volume shader size")),
    };
    let user_data_8 = request.user_data[8];
    let request = Request {
        groups: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        user_data: request.user_data[..8].try_into().unwrap(),
    };
    let srt = unsafe { read_span(srt, srt_bytes) }?;
    Ok(Arguments {
        request,
        user_data_8,
        code,
        srt,
    })
}

impl Arguments<'_> {
    fn scene_mips(&self) -> bool {
        let registers = [self.request.rsrc1, self.request.rsrc2];
        self.code.len() == SCENE_MIP_BLUR_BYTES
            || (self.code.len() == SCENE_SETUP_BYTES && registers == [0x402c_00c5, 0x10988])
            || (self.code.len() == TERRAIN_BYTES && registers == [0x402c_008a, 0x98c])
    }

    fn scene_records(&self) -> bool {
        matches!(
            self.code.len(),
            SCENE_RECORD_VOLUME_BYTES | SCENE_RECORD_BUFFER_BYTES
        )
    }

    fn scene(&self) -> bool {
        matches!(
            self.code.len(),
            SCENE_SETUP_BYTES
                | SCENE_TEXTURES_BYTES
                | SCENE_VOLUME_BYTES
                | SCENE_TABLE_BYTES
                | SCENE_ATMOSPHERE_BYTES
                | SCENE_SCATTER_BYTES
                | SCENE_CURVE_BYTES
                | SCENE_BLEND_BYTES
        ) || (self.code.len() == PROPAGATION_BYTES
            && self.request.rsrc1 == 0x402c_0188
            && self.request.rsrc2 == 0x988)
    }

    fn sampled_seed(&self) -> bool {
        self.code.len() == SEED_BYTES && (self.request.user_data[7] & 1) != 0
    }

    fn propagation(&self) -> bool {
        matches!(self.code.len(), PROPAGATION_BYTES | PROPAGATION_MIXED_BYTES)
    }

    fn filter(&self) -> bool {
        matches!(self.code.len(), FILTER_BYTES | FILTER_MIXED_BYTES)
    }

    fn relaxation(&self) -> bool {
        self.code.len() == RELAXATION_BYTES
    }

    fn correction(&self) -> bool {
        self.code.len() == CORRECTION_BYTES
    }

    fn index(&self) -> bool {
        self.code.len() == INDEX_BYTES
    }

    fn views(
        &self,
        read: Option<NeoGuestCullRead>,
        user: *mut c_void,
        capture_record_inputs: bool,
    ) -> Result<NeoGuestVolumeViewsV2, Failure> {
        if self.scene_mips() {
            let (pointer, scalar) = scene_mip_scalars(self, read, user)?;
            let views = scene_mips::validate(
                &self.request,
                &self.code,
                self.srt,
                pointer.span(),
                scalar.span(),
            )
            .map_err(invalid)?;
            let mut result = NeoGuestVolumeViewsV2 {
                input_count: 1,
                output_count: views.outputs.len() as u32,
                ..Default::default()
            };
            result.inputs[0] = scene_mip_view(views.input, views.input_view);
            for ((destination, range), view) in result
                .outputs
                .iter_mut()
                .zip(views.outputs)
                .zip(views.output_views)
            {
                *destination = scene_mip_view(range, view);
            }
            return Ok(result);
        }
        if self.scene_records() {
            let read =
                read.ok_or_else(|| invalid("guest scene records need a checked read callback"))?;
            let views =
                scene_records::validate(&self.request, &self.code, self.srt, |address, bytes| {
                    read_complex(read, user, address, bytes)
                })
                .map_err(invalid)?;
            let mut result = NeoGuestVolumeViewsV2 {
                output_count: 1,
                requires_before: u32::from(views.requires_before),
                ..Default::default()
            };
            result.outputs[0] =
                views
                    .image
                    .map(Into::into)
                    .unwrap_or_else(|| NeoGuestVolumeImageView {
                        data: views.output.into(),
                        srt_offset: views.srt_offset as u32,
                        ..Default::default()
                    });
            return Ok(result);
        }
        if self.index() {
            let read =
                read.ok_or_else(|| invalid("guest volume index needs a checked read callback"))?;
            let data = guest_volume::index::validate(
                &self.request,
                &self.code,
                self.srt,
                |address, bytes| read_complex(read, user, address, bytes),
            )
            .map_err(invalid)?;
            return Ok(NeoGuestVolumeViewsV2 {
                scalar: Default::default(),
                input_count: 0,
                output_count: 1,
                requires_before: 0,
                reserved: 0,
                inputs: Default::default(),
                outputs: [
                    dense_index_view(data),
                    Default::default(),
                    Default::default(),
                    Default::default(),
                    Default::default(),
                ],
            });
        }
        if self.code.len() == RECORD_BYTES {
            let read =
                read.ok_or_else(|| invalid("guest volume record needs a checked read callback"))?;
            let views = guest_volume::record::validate(
                &self.request,
                &self.code,
                self.srt,
                |address, bytes| read_complex(read, user, address, bytes),
            )
            .map_err(invalid)?;
            if capture_record_inputs {
                guest_volume::record::capture_active_parameters(&views, |address, bytes| {
                    read_complex(read, user, address, bytes)
                })
                .map_err(invalid)?;
            }
            let mut result = serialize_views(None, Vec::new(), vec![views.destination])?;
            result.inputs[0] = dense_index_view(views.indices);
            result.input_count = 1;
            result.requires_before = 1;
            return Ok(result);
        }
        if self.code.len() == TERRAIN_BYTES {
            let read =
                read.ok_or_else(|| invalid("guest volume terrain needs a checked read callback"))?;
            let destination = guest_volume::terrain::validate(
                &self.request,
                &self.code,
                self.srt,
                |address, bytes| read_complex(read, user, address, bytes),
            )
            .map_err(invalid)?;
            let mut result = serialize_views(None, Vec::new(), vec![destination])?;
            result.requires_before = 1;
            return Ok(result);
        }
        if matches!(
            self.code.len(),
            SHAPE_BYTES | BOUNDARY_XZ_BYTES | BOUNDARY_Y_BYTES
        ) {
            let read = read.ok_or_else(|| {
                invalid("partial guest volume update needs a checked read callback")
            })?;
            let capture = |address, bytes: &mut [u8]| read_complex(read, user, address, bytes);
            let destination = if self.code.len() == SHAPE_BYTES {
                guest_volume::shape_force::validate(&self.request, &self.code, self.srt, capture)
            } else {
                guest_volume::boundary::validate(&self.request, &self.code, self.srt, capture)
            }
            .map_err(invalid)?;
            let mut result = serialize_views(None, Vec::new(), vec![destination])?;
            result.requires_before = 1;
            return Ok(result);
        }
        if self.code.len() == REDUCTION_BYTES {
            let read = read
                .ok_or_else(|| invalid("guest volume reduction needs a checked read callback"))?;
            let views = guest_volume::reduction::validate(
                &self.request,
                self.user_data_8,
                &self.code,
                self.srt,
                |address, bytes| read_complex(read, user, address, bytes),
            )
            .map_err(invalid)?;
            let mut result = serialize_views(None, vec![views.source], vec![views.destination])?;
            result.requires_before = 1;
            return Ok(result);
        }
        if self.filter() || self.relaxation() || self.correction() {
            let read =
                read.ok_or_else(|| invalid("guest volume update needs a checked read callback"))?;
            let capture = |address, bytes: &mut [u8]| read_complex(read, user, address, bytes);
            let views = match self.code.len() {
                FILTER_BYTES | FILTER_MIXED_BYTES => {
                    guest_volume::validate_filter(&self.request, &self.code, self.srt, capture)
                }
                RELAXATION_BYTES => {
                    guest_volume::validate_relaxation(&self.request, &self.code, self.srt, capture)
                }
                CORRECTION_BYTES => {
                    guest_volume::validate_correction(&self.request, &self.code, self.srt, capture)
                }
                _ => unreachable!(),
            }
            .map_err(invalid)?;
            let mut result = serialize_views(Some(views.scalar), views.inputs, views.outputs)?;
            result.requires_before = 1;
            return Ok(result);
        }
        if self.code.len() == RECOMBINE_BYTES {
            let read = read
                .ok_or_else(|| invalid("guest volume recombine needs a checked read callback"))?;
            let views = guest_volume::recombine::validate(
                &self.request,
                &self.code,
                self.srt,
                |address, bytes| read_complex(read, user, address, bytes),
            )
            .map_err(invalid)?;
            return serialize_views(None, views.inputs, views.outputs);
        }
        if self.code.len() == CLUSTER_BYTES {
            let read =
                read.ok_or_else(|| invalid("guest volume cluster needs a checked read callback"))?;
            let views = guest_volume::cluster::validate(
                &self.request,
                &self.code,
                self.srt,
                |address, bytes| read_complex(read, user, address, bytes),
            )
            .map_err(invalid)?;
            let mut result = NeoGuestVolumeViewsV2 {
                input_count: views.inputs.len() as u32,
                output_count: 1,
                requires_before: 1,
                ..Default::default()
            };
            for (index, range) in views.inputs.into_iter().enumerate() {
                result.inputs[index] = NeoGuestVolumeImageView {
                    data: range.into(),
                    srt_offset: index as u32 * 0x10,
                    required_upload_bytes: views.active_input_bytes[index],
                    ..Default::default()
                };
            }
            result.outputs[0] = NeoGuestVolumeImageView {
                data: views.output.into(),
                srt_offset: 0x20,
                ..Default::default()
            };
            return Ok(result);
        }
        if self.scene() {
            let read = read.ok_or_else(|| invalid("guest scene needs a checked read callback"))?;
            let views = guest_volume::scene::validate(
                &self.request,
                &self.code,
                self.srt,
                |address, bytes| read_complex(read, user, address, bytes),
            )
            .map_err(invalid)?;
            let mut result = serialize_views(None, views.inputs, views.outputs)?;
            result.requires_before = 1;
            return Ok(result);
        }
        if self.propagation() {
            let read = read
                .ok_or_else(|| invalid("guest volume propagation needs a checked read callback"))?;
            let views = guest_volume::validate_propagation(
                &self.request,
                &self.code,
                self.srt,
                |address, bytes| read_complex(read, user, address, bytes),
            )
            .map_err(invalid)?;
            return serialize_views(Some(views.scalar), views.inputs, views.outputs);
        }
        let views = guest_volume::validate(&self.request, &self.code, self.srt).map_err(invalid)?;
        serialize_views(views.scalar, views.inputs, views.outputs)
    }
}

fn dense_index_view(range: Range<u64>) -> NeoGuestVolumeImageView {
    NeoGuestVolumeImageView {
        data: range.into(),
        extent: [64; 3],
        format: 0,
        srt_offset: 0x20,
        required_upload_bytes: 0,
    }
}

fn scene_mip_view(range: Range<u64>, view: scene_mips::MipView) -> NeoGuestVolumeImageView {
    NeoGuestVolumeImageView {
        data: range.into(),
        extent: [view.side, view.side, 1],
        format: view.format,
        srt_offset: view.srt_offset,
        required_upload_bytes: 0,
    }
}

#[derive(Default)]
struct SceneMipRead {
    address: u64,
    bytes: Vec<u8>,
}

impl SceneMipRead {
    fn span(&self) -> Option<GuestSpan<'_>> {
        (!self.bytes.is_empty()).then_some(GuestSpan {
            guest_va: self.address,
            bytes: &self.bytes,
            access: Access::ReadOnly,
        })
    }
}

fn scene_mip_scalars(
    args: &Arguments<'_>,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
) -> Result<(SceneMipRead, SceneMipRead), Failure> {
    let views = scene_mips::describe(&args.request, &args.code, args.srt).map_err(invalid)?;
    let Some(pointer) = views.scalar_pointer else {
        return Ok(Default::default());
    };
    let read = read.ok_or_else(|| invalid("guest scene mip needs checked scalar backing"))?;
    let mut bytes = [0; 8];
    read_complex(read, user, pointer.start, &mut bytes).map_err(invalid)?;
    let target = u64::from_le_bytes(bytes)
        .checked_add(views.scalar_offset)
        .filter(|a| *a < 1u64 << 48)
        .ok_or_else(|| invalid("guest scene mip scalar address overflows"))?;
    let mut scalar = vec![0; views.scalar_bytes as usize];
    read_complex(read, user, target, &mut scalar).map_err(invalid)?;
    Ok((
        SceneMipRead {
            address: pointer.start,
            bytes: bytes.to_vec(),
        },
        SceneMipRead {
            address: target,
            bytes: scalar,
        },
    ))
}

fn serialize_views(
    scalar: Option<Range<u64>>,
    inputs: Vec<ImageView>,
    outputs: Vec<ImageView>,
) -> Result<NeoGuestVolumeViewsV2, Failure> {
    if inputs.len() > MAX_INPUTS || !(1..=MAX_OUTPUTS).contains(&outputs.len()) {
        return Err((INTERNAL_ERROR, "unexpected guest volume view count".into()));
    }
    let mut output = NeoGuestVolumeViewsV2 {
        scalar: scalar.map(Into::into).unwrap_or_default(),
        input_count: inputs.len() as u32,
        output_count: outputs.len() as u32,
        requires_before: 0,
        reserved: 0,
        inputs: Default::default(),
        outputs: Default::default(),
    };
    for (target, view) in output.inputs.iter_mut().zip(inputs) {
        *target = view.into();
    }
    for (target, view) in output.outputs.iter_mut().zip(outputs) {
        *target = view.into();
    }
    Ok(output)
}

fn checked_views(
    args: Arguments<'_>,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    capture_record_inputs: bool,
) -> Result<NeoGuestVolumeViewsV2, Failure> {
    let views = args.views(read, user, capture_record_inputs)?;
    if args.sampled_seed() {
        let read =
            read.ok_or_else(|| invalid("complex guest volume needs a checked read callback"))?;
        guest_volume::validate_complex(&args.request, &args.code, args.srt, |address, bytes| {
            read_complex(read, user, address, bytes)
        })
        .map_err(invalid)?;
    }
    Ok(views)
}

/// # Safety
/// The request, code and SRT must stay readable. The output and error storage
/// must be writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_volume(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    output: *mut NeoGuestVolumeViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err(invalid("invalid guest volume views pointer"));
        }
        let args = unsafe { arguments(request, code, code_dwords, srt) }?;
        let views = checked_views(args, read, user, false)?;
        if views.input_count as usize > LEGACY_MAX_INPUTS {
            return Err(invalid("guest volume dispatch requires v2 views"));
        }
        let views = NeoGuestVolumeViews {
            scalar: views.scalar,
            input_count: views.input_count,
            output_count: views.output_count,
            requires_before: views.requires_before,
            reserved: 0,
            inputs: views.inputs[..LEGACY_MAX_INPUTS].try_into().unwrap(),
            outputs: views.outputs,
        };
        unsafe { output.write(views) };
        Ok(())
    })
}

/// # Safety
/// The request, code and SRT must stay readable. The output and error storage
/// must be writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_volume_v2(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    output: *mut NeoGuestVolumeViewsV2,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err(invalid("invalid guest volume v2 views pointer"));
        }
        let args = unsafe { arguments(request, code, code_dwords, srt) }?;
        let views = checked_views(args, read, user, true)?;
        unsafe { output.write(views) };
        Ok(())
    })
}

fn output_overlaps_input(output: &NeoGuestVolumeOutput, input: GuestSpan<'_>) -> bool {
    host_overlap(
        output.bytes,
        output.size,
        input.bytes.as_ptr(),
        input.bytes.len(),
    )
}

fn read_complex(
    read: NeoGuestCullRead,
    user: *mut c_void,
    address: u64,
    bytes: &mut [u8],
) -> Result<(), String> {
    if unsafe { read(user, address, bytes.as_mut_ptr(), bytes.len()) } == 1 {
        Ok(())
    } else {
        Err(format!(
            "could not read guest volume span {address:#x}+{:#x}",
            bytes.len()
        ))
    }
}

/// # Safety
/// Inputs remain readable for the serialized call. Output spans must be writable
/// and disjoint from each other, the inputs and error storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_volume(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    scalar: *const NeoGuestReadRange,
    inputs: *const NeoGuestReadRange,
    input_count: usize,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    outputs: *const NeoGuestVolumeOutput,
    output_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || (input_count != 0 && (inputs.is_null() || !inputs.is_aligned()))
            || outputs.is_null()
            || !outputs.is_aligned()
        {
            return Err(invalid("invalid guest volume renderer or views pointer"));
        }
        let args = unsafe { arguments(request, code, code_dwords, srt) }?;
        let views = args.views(read, user, false)?;
        if input_count != views.input_count as usize
            || output_count != views.output_count as usize
            || scalar.is_null()
                != (views.scalar.bytes == 0
                    || args.sampled_seed()
                    || args.propagation()
                    || args.filter()
                    || args.relaxation()
                    || args.correction())
        {
            return Err(invalid(
                "guest volume resource count differs from the checked views",
            ));
        }
        let scalar = if !scalar.is_null() {
            Some(unsafe { read_span(scalar, views.scalar.bytes as usize) }?)
        } else {
            None
        };
        let mut sources = Vec::with_capacity(input_count);
        if input_count != 0 {
            for (input, view) in unsafe { slice::from_raw_parts(inputs, input_count) }
                .iter()
                .zip(views.inputs)
            {
                sources.push(unsafe { read_span(input, view.data.bytes as usize) }?);
            }
        }
        let outputs = unsafe { slice::from_raw_parts(outputs, output_count) };
        for (i, (output, view)) in outputs.iter().zip(views.outputs).enumerate() {
            if output.bytes.is_null()
                || output.bytes.addr().checked_add(output.size).is_none()
                || output.address != view.data.address
                || output.size as u64 != view.data.bytes
                || std::iter::once(args.srt)
                    .chain(scalar)
                    .chain(sources.iter().copied())
                    .any(|input| output_overlaps_input(output, input))
                || outputs[..i]
                    .iter()
                    .any(|other| host_overlap(output.bytes, output.size, other.bytes, other.size))
            {
                return Err(invalid(
                    "guest volume output differs from its checked disjoint view",
                ));
            }
        }
        let device = unsafe { &*renderer }.platform.device();
        let completed = if views.requires_before != 0 {
            let read =
                read.ok_or_else(|| invalid("guest volume update needs a checked read callback"))?;
            let before: Vec<_> = outputs
                .iter()
                .map(|output| GuestSpan {
                    guest_va: output.address,
                    bytes: unsafe { slice::from_raw_parts(output.bytes.cast_const(), output.size) },
                    access: Access::ReadOnly,
                })
                .collect();
            let capture = |address, bytes: &mut [u8]| read_complex(read, user, address, bytes);
            match args.code.len() {
                FILTER_BYTES | FILTER_MIXED_BYTES => guest_volume::execute_filter(
                    device,
                    &args.request,
                    &args.code,
                    args.srt,
                    capture,
                    &sources,
                    &before,
                ),
                RELAXATION_BYTES => guest_volume::execute_relaxation(
                    device,
                    &args.request,
                    &args.code,
                    args.srt,
                    capture,
                    &sources,
                    &before,
                ),
                CORRECTION_BYTES => guest_volume::execute_correction(
                    device,
                    &args.request,
                    &args.code,
                    args.srt,
                    capture,
                    &sources,
                    &before,
                ),
                RECORD_BYTES => guest_volume::record::execute(
                    device,
                    &args.request,
                    &args.code,
                    args.srt,
                    capture,
                    sources[0],
                    before[0],
                )
                .map(|output| vec![output]),
                REDUCTION_BYTES => guest_volume::reduction::execute(
                    device,
                    &args.request,
                    args.user_data_8,
                    &args.code,
                    args.srt,
                    capture,
                    sources[0],
                    before[0],
                )
                .map(|output| vec![output]),
                CLUSTER_BYTES => guest_volume::cluster::execute(
                    device,
                    &args.request,
                    &args.code,
                    args.srt,
                    capture,
                    &sources,
                    before[0],
                )
                .map(|output| vec![output]),
                _ if args.scene() => guest_volume::scene::execute(
                    device,
                    &args.request,
                    &args.code,
                    args.srt,
                    capture,
                    &sources,
                    &before,
                ),
                TERRAIN_BYTES => guest_volume::terrain::execute(
                    device,
                    &args.request,
                    &args.code,
                    args.srt,
                    capture,
                    before[0],
                )
                .map(|output| vec![output]),
                SHAPE_BYTES => guest_volume::shape_force::execute(
                    device,
                    &args.request,
                    &args.code,
                    args.srt,
                    capture,
                    before[0],
                )
                .map(|output| vec![output]),
                BOUNDARY_XZ_BYTES | BOUNDARY_Y_BYTES => guest_volume::boundary::execute(
                    device,
                    &args.request,
                    &args.code,
                    args.srt,
                    capture,
                    before[0],
                )
                .map(|output| vec![output]),
                _ => unreachable!(),
            }
        } else if args.scene_mips() {
            let (pointer, scalar) = scene_mip_scalars(&args, read, user)?;
            scene_mips::execute(
                device,
                &args.request,
                &args.code,
                args.srt,
                pointer.span(),
                scalar.span(),
                sources[0],
            )
        } else if args.scene_records() {
            let read =
                read.ok_or_else(|| invalid("guest scene records need a checked read callback"))?;
            scene_records::execute(
                device,
                &args.request,
                &args.code,
                args.srt,
                |address, bytes| read_complex(read, user, address, bytes),
                None,
            )
            .map(|output| vec![output])
        } else if args.index() {
            let read =
                read.ok_or_else(|| invalid("guest volume index needs a checked read callback"))?;
            guest_volume::index::execute(
                device,
                &args.request,
                &args.code,
                args.srt,
                |address, bytes| read_complex(read, user, address, bytes),
            )
            .map(|output| vec![output])
        } else if args.code.len() == RECOMBINE_BYTES {
            let read = read
                .ok_or_else(|| invalid("guest volume recombine needs a checked read callback"))?;
            guest_volume::recombine::execute(
                device,
                &args.request,
                &args.code,
                args.srt,
                |address, bytes| read_complex(read, user, address, bytes),
                &sources,
            )
        } else if args.propagation() {
            let read = read
                .ok_or_else(|| invalid("guest volume propagation needs a checked read callback"))?;
            guest_volume::execute_propagation(
                device,
                &args.request,
                &args.code,
                args.srt,
                |address, bytes| read_complex(read, user, address, bytes),
                &sources,
            )
        } else if args.sampled_seed() {
            let read =
                read.ok_or_else(|| invalid("complex guest volume needs a checked read callback"))?;
            guest_volume::execute_complex(
                device,
                &args.request,
                &args.code,
                args.srt,
                |address, bytes| read_complex(read, user, address, bytes),
            )
        } else {
            guest_volume::execute(
                device,
                &args.request,
                &args.code,
                args.srt,
                scalar,
                &sources,
            )
        }
        .map_err(|message| (GPU_ERROR, message))?;
        if completed.len() != output_count
            || completed.iter().zip(outputs).any(|(done, output)| {
                done.guest_va != output.address || done.guest_bytes.len() != output.size
            })
        {
            return Err((
                INTERNAL_ERROR,
                "guest volume returned different write ranges".into(),
            ));
        }
        for (done, output) in completed.iter().zip(outputs) {
            unsafe {
                ptr::copy_nonoverlapping(done.guest_bytes.as_ptr(), output.bytes, output.size)
            };
        }
        Ok(())
    })
}
