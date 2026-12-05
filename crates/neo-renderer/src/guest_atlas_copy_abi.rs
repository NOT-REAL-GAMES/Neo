use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_image_ops_abi::{
    NeoGuestImageOpRequest, overlaps_output, read_arguments, read_span,
};
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestReadRange, NeoRenderer, call,
};
use neo_amd::hw::{
    guest_atlas_copy::{
        self, CONSTANTS_BYTES, Request, SAMPLED_CONSTANTS_BYTES, SAMPLED_SHADER_BYTES,
        SHADER_BYTES, SRT_BYTES, Views,
    },
    guest_resources::{Access, GuestSpan},
};
use std::{ffi::c_char, ptr};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestAtlasCopyViews {
    pub source: NeoGuestBufferRange,
    pub destination: NeoGuestBufferRange,
    pub origin: [u32; 2],
}

impl From<Views> for NeoGuestAtlasCopyViews {
    fn from(views: Views) -> Self {
        Self {
            source: views.source.into(),
            destination: views.destination.into(),
            origin: views.origin,
        }
    }
}

struct AtlasArguments<'a> {
    request: Request,
    shader: [u8; SAMPLED_SHADER_BYTES],
    shader_bytes: usize,
    srt: GuestSpan<'a>,
    constants: GuestSpan<'a>,
    views: NeoGuestAtlasCopyViews,
}

unsafe fn read_atlas_arguments<'a>(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
) -> Result<AtlasArguments<'a>, Failure> {
    let (request, shader, shader_bytes, constants_bytes) =
        if code_dwords == SAMPLED_SHADER_BYTES / 4 {
            let (request, shader) =
                unsafe { read_arguments::<SAMPLED_SHADER_BYTES>(request, code, code_dwords)? };
            (
                request,
                shader,
                SAMPLED_SHADER_BYTES,
                SAMPLED_CONSTANTS_BYTES,
            )
        } else {
            let (request, code) =
                unsafe { read_arguments::<SHADER_BYTES>(request, code, code_dwords)? };
            let mut shader = [0; SAMPLED_SHADER_BYTES];
            shader[..SHADER_BYTES].copy_from_slice(&code);
            (request, shader, SHADER_BYTES, CONSTANTS_BYTES)
        };
    let request = Request {
        groups: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        user_data: [request.user_data[0], request.user_data[1]],
    };
    let srt = unsafe { read_span(srt, SRT_BYTES)? };
    let constants = unsafe { read_span(constants, constants_bytes)? };
    let views = guest_atlas_copy::validate(&request, &shader[..shader_bytes], srt, constants)
        .map_err(|message| (INVALID_ARGUMENT, message))?
        .into();
    Ok(AtlasArguments {
        request,
        shader,
        shader_bytes,
        srt,
        constants,
        views,
    })
}

/// # Safety
/// All inputs must remain readable. The output and error buffers must be
/// writable and disjoint from each other and every input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_atlas_copy(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
    output: *mut NeoGuestAtlasCopyViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err((INVALID_ARGUMENT, "invalid atlas copy views output".into()));
        }
        let args = unsafe { read_atlas_arguments(request, code, code_dwords, srt, constants)? };
        unsafe { output.write(args.views) };
        Ok(())
    })
}

/// # Safety
/// The renderer must be valid and calls serialized. Inputs must remain
/// readable. The destination must be initialized, writable and disjoint
/// from every input and the writable error buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_atlas_copy(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
    source_tiled: *const NeoGuestReadRange,
    destination_tiled: *mut u8,
    destination_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || destination_tiled.is_null() {
            return Err((
                INVALID_ARGUMENT,
                "invalid renderer or atlas copy destination".into(),
            ));
        }
        let args = unsafe { read_atlas_arguments(request, code, code_dwords, srt, constants)? };
        if destination_bytes as u64 != args.views.destination.bytes {
            return Err((
                INVALID_ARGUMENT,
                "invalid atlas copy destination length".into(),
            ));
        }
        let source = unsafe { read_span(source_tiled, args.views.source.bytes as usize)? };
        if source.guest_va != args.views.source.address
            || [args.srt, args.constants, source]
                .iter()
                .any(|span| overlaps_output(span.bytes, destination_tiled, destination_bytes))
        {
            return Err((
                INVALID_ARGUMENT,
                "invalid source address or overlapping atlas copy buffers".into(),
            ));
        }
        let previous = GuestSpan {
            guest_va: args.views.destination.address,
            bytes: unsafe { std::slice::from_raw_parts(destination_tiled, destination_bytes) },
            access: Access::ReadOnly,
        };
        let device = unsafe { &*renderer }.platform.device();
        let result = guest_atlas_copy::execute(
            device,
            &args.request,
            &args.shader[..args.shader_bytes],
            args.srt,
            args.constants,
            source,
            previous,
        )
        .map_err(|message| (GPU_ERROR, message))?;
        if result.len() != destination_bytes {
            return Err((
                INTERNAL_ERROR,
                "atlas copy returned an unexpected storage extent".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(result.as_ptr(), destination_tiled, destination_bytes) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ATLAS_BYTES: u64 = 384 * 384 * 8;
    const SOURCE_BYTES: u64 = 16 * 1024;

    fn guest_range(address: u64, bytes: &[u8]) -> NeoGuestReadRange {
        NeoGuestReadRange {
            address,
            bytes: bytes.as_ptr(),
            size: bytes.len(),
        }
    }

    fn validate(
        request: &NeoGuestImageOpRequest,
        shader: &[u32],
        srt: &NeoGuestReadRange,
        constants: &NeoGuestReadRange,
        views: &mut NeoGuestAtlasCopyViews,
    ) -> i32 {
        unsafe {
            neo_renderer_validate_guest_atlas_copy(
                request,
                shader.as_ptr(),
                shader.len(),
                srt,
                constants,
                views,
                ptr::null_mut(),
                0,
            )
        }
    }

    #[test]
    #[ignore = "requires the 18 local c387 atlas dispatch captures"]
    fn captured_atlas_submissions_describe_exact_ranges_and_tiles() {
        let root = std::path::PathBuf::from(
            std::env::var_os("NEO_ATLAS_COPY_CAPTURE").expect("atlas capture path"),
        );
        for index in 0..18 {
            let offset = 0xbe + index * 0x27;
            let dir = root.join(format!("compute-{index:02}-00104bbc00d0-{offset:04x}"));
            let manifest = std::fs::read_to_string(dir.join("manifest.txt")).unwrap();
            let address = |name| {
                let prefix = format!("{name} VA 0x");
                let hex = manifest
                    .lines()
                    .find_map(|line| line.strip_prefix(&prefix))
                    .unwrap()
                    .split_ascii_whitespace()
                    .next()
                    .unwrap();
                u64::from_str_radix(hex, 16).unwrap()
            };
            let shader: Vec<_> = std::fs::read(dir.join("CS_c3879e53d01486f4.bin"))
                .unwrap()
                .chunks_exact(4)
                .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
                .collect();
            let srt = std::fs::read(dir.join("cs-srt.bin")).unwrap();
            let scalars = std::fs::read(dir.join("cs-constant-0000-0018.bin")).unwrap();
            let root_address = address("cs-srt.bin");
            let constants_address = address("cs-constant-0000-0018.bin");
            let mut user_data = [0; 12];
            user_data[..2].copy_from_slice(&[root_address as u32, (root_address >> 32) as u32]);
            let request = NeoGuestImageOpRequest {
                struct_size: size_of::<NeoGuestImageOpRequest>() as u32,
                groups: [16, 16, 1],
                threads: [8, 8, 1],
                initiator: 0x41,
                rsrc1: 0x402c0081,
                rsrc2: 0xb84,
                rsrc3: 0,
                user_data,
            };
            let srt_range = guest_range(root_address, &srt);
            let constants_range = guest_range(constants_address, &scalars);
            let mut views = NeoGuestAtlasCopyViews::default();
            assert_eq!(
                validate(&request, &shader, &srt_range, &constants_range, &mut views),
                crate::OK
            );
            let source_hex = manifest
                .lines()
                .find_map(|line| line.strip_prefix("SRT+0x28 read-only T# base 0x"))
                .unwrap()
                .split_ascii_whitespace()
                .next()
                .unwrap();
            assert_eq!(
                views.source.address,
                u64::from_str_radix(source_hex, 16).unwrap()
            );
            assert_eq!(views.source.bytes, SOURCE_BYTES);
            assert_eq!(
                views.destination.address,
                if index < 9 {
                    0x1060a50200
                } else {
                    0x1060b70200
                }
            );
            assert_eq!(views.destination.bytes, ATLAS_BYTES);
            assert_eq!(views.origin, [index % 3 * 128, index % 9 / 3 * 128]);

            if index == 0 {
                let expected = views;
                let shortened = guest_range(constants_address, &scalars[..23]);
                assert_eq!(
                    validate(&request, &shader, &srt_range, &shortened, &mut views),
                    INVALID_ARGUMENT
                );
                assert_eq!(views, expected);
                let wrong_address = guest_range(constants_address + 4, &scalars);
                assert_eq!(
                    validate(&request, &shader, &srt_range, &wrong_address, &mut views),
                    INVALID_ARGUMENT
                );
                assert_eq!(views, expected);
                let mut outside = scalars.clone();
                outside[16..20].copy_from_slice(&384u32.to_le_bytes());
                let outside = guest_range(constants_address, &outside);
                assert_eq!(
                    validate(&request, &shader, &srt_range, &outside, &mut views),
                    INVALID_ARGUMENT
                );
                assert_eq!(views, expected);
            }
        }
    }
}
