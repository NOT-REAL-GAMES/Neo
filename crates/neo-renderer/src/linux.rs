use super::{
    FRAME_BYTES, Failure, GPU_ERROR, GUEST_COMPUTE_CODE_DWORDS, HEIGHT, INTERNAL_ERROR,
    INVALID_ARGUMENT, NeoGuestComputeRequest, NeoGuestDrawRequest, UNAVAILABLE, WIDTH, guest_draw,
};
use neo_amd::hw::amdgpu::{Device, IpType};
use neo_amd::hw::{gfx, guest_compute};
use neo_amd::image_run::image_params;
use neo_amd::kernel::{Gpu, Kernel};
use neo_amd::material_slots::{MaterialSlotProfile, material_slots};
use neo_amd::table_walk::TableWalk;
use std::cell::{Cell, RefCell};
use std::time::Duration;
use std::fs;
use std::os::unix::fs::FileTypeExt;
use std::path::Path;

const DIAGNOSTIC: &str = include_str!("diagnostic.neo");
const _: () = assert!(GUEST_COMPUTE_CODE_DWORDS == guest_compute::FILL_SHADER.len());

pub struct Renderer {
    gpu: Gpu,
    diagnostic: Kernel,
    material_selection: RefCell<Option<MaterialSelection>>,
    /// Set by the caller once it promises to call `settle` before its CPU touches an image a
    /// draw was given. Draws into wrapped images may then return while the GPU still works.
    deferred_draws: Cell<bool>,
    /// The first failure of a draw that was settled on the way into another operation, kept
    /// for the caller's next `settle`.
    deferred_failure: RefCell<Option<String>>,
}

/// Lets the draws of one call leave their completion to `Renderer::settle`.
pub(super) struct Deferring<'d>(&'d Device);

impl Drop for Deferring<'_> {
    fn drop(&mut self) {
        self.0.set_defer(false);
    }
}

struct MaterialSelection {
    profile: MaterialSlotProfile,
    frame: Vec<u8>,
    materials: Vec<u8>,
    samplers: Vec<u8>,
    slots: Vec<u32>,
}

fn render_node_name(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix("renderD"))
        .is_some_and(|suffix| !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()))
}

fn open_node(path: &Path) -> Result<Device, String> {
    let resolved = fs::canonicalize(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let metadata = resolved
        .metadata()
        .map_err(|e| format!("{}: {e}", resolved.display()))?;
    if !render_node_name(&resolved) || !metadata.file_type().is_char_device() {
        return Err(format!("{} is not a DRM render node", path.display()));
    }
    let node = resolved.to_str().ok_or("render node path must be UTF-8")?;
    if let Some(name) = resolved.file_name()
        && let Ok(vendor) =
            fs::read_to_string(Path::new("/sys/class/drm").join(name).join("device/vendor"))
        && vendor.trim() != "0x1002"
    {
        return Err(format!("{node} is not an AMD render node"));
    }
    let dev = Device::open(node)?;
    gfx::graphics_ring(&dev).map_err(|e| format!("{node}: {e}"))?;
    // The current Neo launcher uses the first compute instance and ring zero.
    dev.ring(IpType::Compute, 0, 0)
        .map_err(|e| format!("{node}: {e}"))?;
    Ok(dev)
}

fn discover_device() -> Result<Device, String> {
    let entries = fs::read_dir("/dev/dri").map_err(|e| format!("/dev/dri: {e}"))?;
    let mut nodes: Vec<_> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| render_node_name(path))
        .collect();
    nodes.sort();
    let mut diagnostics = Vec::new();
    for path in nodes {
        match open_node(&path) {
            Ok(device) => return Ok(device),
            Err(error) => diagnostics.push(error),
        }
    }
    if diagnostics.is_empty() {
        return Err("no DRM render devices found under /dev/dri".into());
    }
    Err(format!(
        "no usable gfx1036 render node: {}",
        diagnostics.join(". ")
    ))
}

fn diagnostic_kernel() -> Result<Kernel, String> {
    let program = neo_lang::parse(DIAGNOSTIC).map_err(|e| e.to_string())?;
    let entry = program.kernels.first().ok_or("missing diagnostic kernel")?;
    let ir = neo_lang::ir::lower_kernel(DIAGNOSTIC, entry).map_err(|e| e.to_string())?;
    neo_amd::isel::compile(&ir)
}

fn diagnostic_table_walk(gpu: &Gpu) -> Result<(), String> {
    // Crossing the low DWORD boundary exercises the address subtraction borrow.
    let base = 0x10_ffff_fff0u64;
    let mut slab = [0u32; 20];
    for (index, target) in [
        (0, 24),
        (2, 32),
        (4, 64),
        (6, 72),
        (8, 76),
        (10, 80),
        (12, 74),
        (14, 48),
        (16, 80),
    ] {
        let address = base + target;
        slab[index] = address as u32;
        slab[index + 1] = (address >> 32) as u32;
    }
    slab[18] = u32::MAX;
    let roots = [
        base,
        base + 8,
        base + 16,
        base + 40,
        base + 56,
        base - 8,
        base + 4,
        base + 80,
        base + (1 << 32),
    ];
    let expected = [
        Some(u32::MAX),
        Some(0),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    ];
    let actual = TableWalk::compile()?.read_words(gpu, base, &slab, &roots)?;
    if actual != expected {
        return Err(format!("read {actual:?}, expected {expected:?}"));
    }
    Ok(())
}

fn validate_guest_compute(
    request: &NeoGuestComputeRequest,
    code: &[u32],
    output_dwords: usize,
) -> Result<(guest_compute::Request, usize), Failure> {
    let request = guest_compute::Request {
        groups: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        output_guest_va: request.output_guest_va,
    };
    let required =
        guest_compute::validate_fill(&request, code).map_err(|e| (INVALID_ARGUMENT, e))?;
    if output_dwords < required {
        return Err((
            INVALID_ARGUMENT,
            format!("guest compute needs {required} writable output words"),
        ));
    }
    Ok((request, required))
}

impl Renderer {
    /// The device, with every deferred draw finished: whatever the caller does next may read
    /// what those draws wrote.
    #[track_caller]
    pub fn device(&self) -> &Device {
        self.settle_quietly();
        &self.gpu.dev
    }

    #[track_caller]
    pub(super) fn gpu(&self) -> &Gpu {
        self.settle_quietly();
        &self.gpu
    }

    pub(super) fn set_deferred_draws(&self, enabled: bool) {
        // NEO_RENDERER_WAIT_DRAWS=1 keeps every draw waiting for itself, for comparisons.
        static WAIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let wait = *WAIT.get_or_init(|| std::env::var_os("NEO_RENDERER_WAIT_DRAWS").is_some());
        self.deferred_draws.set(enabled && !wait);
    }

    /// The device for a draw that may return before the GPU finishes it. With `settle_first`
    /// earlier deferred draws are finished on entry, for draws whose CPU side reads images.
    #[track_caller]
    pub(super) fn deferring(&self, settle_first: bool) -> (&Device, Deferring<'_>) {
        if settle_first {
            self.settle_quietly();
        }
        let dev = &self.gpu.dev;
        dev.set_defer(self.deferred_draws.get() && self.deferred_failure.borrow().is_none());
        (dev, Deferring(dev))
    }

    /// Runs a draw that may return before the GPU finishes it. A draw can fail only because an
    /// unfinished one still holds something it needs, such as the GPU address of a guest page
    /// that both map; it has submitted nothing then, so it runs again after a settle.
    #[track_caller]
    pub(super) fn deferring_draw<T>(
        &self,
        settle_first: bool,
        draw: impl Fn(&Device) -> Result<T, Failure>,
    ) -> Result<T, Failure> {
        let (device, deferring) = self.deferring(settle_first);
        let unfinished = device.has_deferred();
        let submitted = device.deferred_count();
        match draw(device) {
            Err((_, reason)) if unfinished && device.deferred_count() <= submitted => {
                neo_amd::hw::trace::event(
                    "draw_retry",
                    &format!("\"reason\":{:?}", reason.chars().take(96).collect::<String>()),
                );
                drop(deferring);
                self.settle()?;
                let (device, _deferring) = self.deferring(false);
                draw(device)
            }
            result => result,
        }
    }

    /// Finishes the unfinished draws if one of them still writes memory that the coming draw
    /// reads on the CPU. An image that the draw samples in place is read by the GPU, after the
    /// draws that write it.
    pub(super) fn settle_before_reading(&self, inputs: &[&[u8]]) {
        let in_flight = |bytes: &&[u8]| {
            // Sources of at least 1 MiB are sampled in place when they are wrapped already.
            self.gpu
                .dev
                .user_memory_in_flight(bytes, bytes.len() >= 1 << 20)
                .unwrap_or(true)
        };
        if self.gpu.dev.has_deferred() && inputs.iter().any(in_flight) {
            self.settle_quietly();
        }
    }

    /// Finishes every deferred draw and reports the first failure since the last call.
    #[track_caller]
    pub(super) fn settle(&self) -> Result<(), Failure> {
        self.settle_quietly();
        match self.deferred_failure.borrow_mut().take() {
            Some(error) => Err((GPU_ERROR, error)),
            None => Ok(()),
        }
    }

    #[track_caller]
    fn settle_quietly(&self) {
        if !self.gpu.dev.has_deferred() {
            return;
        }
        if neo_amd::hw::trace::enabled() {
            let caller = std::panic::Location::caller();
            neo_amd::hw::trace::event(
                "settle_for",
                &format!("\"file\":{:?},\"line\":{}", caller.file(), caller.line()),
            );
        }
        if let Err(error) = self.gpu.dev.settle(Duration::from_secs(2)) {
            self.deferred_failure.borrow_mut().get_or_insert(error);
        }
    }

    pub(super) fn active_material_slots(
        &self,
        profile: MaterialSlotProfile,
        frame: &[u8],
        materials: &[u8],
        samplers: &[u8],
    ) -> Result<Vec<u32>, Failure> {
        if let Some(previous) = self.material_selection.borrow().as_ref()
            && previous.profile == profile
            && previous.frame == frame
            && previous.materials == materials
            && previous.samplers == samplers
        {
            return Ok(previous.slots.clone());
        }
        let slots = material_slots(self.gpu(), profile, frame, materials, samplers)
            .map_err(|error| (GPU_ERROR, format!("AMD material selection: {error}")))?;
        self.material_selection.replace(Some(MaterialSelection {
            profile,
            frame: frame.to_vec(),
            materials: materials.to_vec(),
            samplers: samplers.to_vec(),
            slots: slots.clone(),
        }));
        Ok(slots)
    }

    pub fn open(requested: Option<&str>) -> Result<Self, Failure> {
        let dev = match requested {
            Some(node) => open_node(Path::new(node)),
            None => discover_device(),
        }
        .map_err(|e| (UNAVAILABLE, e))?;
        let diagnostic =
            diagnostic_kernel().map_err(|e| (INTERNAL_ERROR, format!("Neo diagnostic: {e}")))?;
        Ok(Self {
            gpu: Gpu { dev },
            diagnostic,
            material_selection: RefCell::new(None),
            deferred_draws: Cell::new(false),
            deferred_failure: RefCell::new(None),
        })
    }

    pub fn smoke(&self) -> Result<Vec<u8>, Failure> {
        gfx::draw_smoke(&self.gpu.dev)
            .map_err(|e| (GPU_ERROR, format!("AMD indexed draw: {e}")))?;
        diagnostic_table_walk(&self.gpu)
            .map_err(|e| (GPU_ERROR, format!("AMD table walk: {e}")))?;
        let gpu_error = |error| (GPU_ERROR, error);
        let mut pixels = self.gpu.alloc(FRAME_BYTES as u64).map_err(gpu_error)?;
        pixels.bytes()[..FRAME_BYTES].fill(0);
        let args = image_params(
            &self.diagnostic.params,
            pixels.va,
            WIDTH,
            HEIGHT,
            0.0,
            0,
            self.diagnostic.params_bytes,
        )
        .map_err(|e| (INTERNAL_ERROR, format!("Neo diagnostic arguments: {e}")))?;
        let block = [8, 8, 1];
        let groups = [WIDTH.div_ceil(block[0]), HEIGHT.div_ceil(block[1]), 1];
        self.gpu
            .launch(&self.diagnostic, &args, groups, block, &[&pixels])
            .map_err(gpu_error)?;
        let frame = &pixels.bytes()[..FRAME_BYTES];
        for (index, pixel) in frame.as_chunks::<4>().0.iter().enumerate() {
            let x = (index as u32 % WIDTH) as u8;
            let y = (index as u32 / WIDTH) as u8;
            let expected = [4 * x, 4 * y, 4 * (x ^ y) + 3, 255];
            if *pixel != expected {
                return Err((
                    GPU_ERROR,
                    format!(
                        "Neo diagnostic pixel ({x}, {y}) read {pixel:?}, expected {expected:?}"
                    ),
                ));
            }
        }
        Ok(frame.to_owned())
    }

    pub fn execute_guest_compute(
        &self,
        request: &NeoGuestComputeRequest,
        code: &[u32],
        output_dwords: usize,
    ) -> Result<Vec<u32>, Failure> {
        let (request, required) = validate_guest_compute(request, code, output_dwords)?;
        let words = guest_compute::execute_fill(self.device(), &request, code)
            .map_err(|e| (GPU_ERROR, format!("AMD guest compute: {e}")))?;
        if words.len() != required {
            return Err((
                INTERNAL_ERROR,
                format!(
                    "guest compute returned {} words, expected {required}",
                    words.len()
                ),
            ));
        }
        Ok(words)
    }

    pub fn execute_guest_draw(
        &self,
        request: &NeoGuestDrawRequest,
        gs: &[u32],
        ps: &[u32],
        vertex: &[u8],
        image: &mut [u8],
    ) -> Result<Option<Vec<u8>>, Failure> {
        // The draw clears its image on the CPU first; it settles by itself if that image is
        // still being drawn into.
        let image = std::cell::RefCell::new(image);
        self.deferring_draw(false, |device| {
            guest_draw::execute(device, request, gs, ps, vertex, &mut image.borrow_mut())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_the_diagnostic_without_a_device() {
        let kernel = diagnostic_kernel().unwrap();
        assert!(!kernel.code.is_empty());
        assert_eq!(kernel.params_bytes, 16);
        TableWalk::compile().unwrap();
    }

    #[test]
    fn checks_fixture_identity_and_output_capacity_without_a_device() {
        let request = NeoGuestComputeRequest {
            struct_size: size_of::<NeoGuestComputeRequest>() as u32,
            groups: [2, 1, 1],
            threads: guest_compute::FILL_THREADS,
            initiator: guest_compute::FILL_INITIATOR,
            rsrc1: guest_compute::FILL_RSRC1,
            rsrc2: guest_compute::FILL_RSRC2,
            rsrc3: guest_compute::FILL_RSRC3,
            output_guest_va: guest_compute::FILL_OUTPUT_GUEST_VA,
        };
        let (_, required) =
            validate_guest_compute(&request, guest_compute::FILL_SHADER, 129).unwrap();
        assert_eq!(required, 128);
        assert!(matches!(
            validate_guest_compute(&request, guest_compute::FILL_SHADER, 127),
            Err((INVALID_ARGUMENT, _))
        ));
        let mut unrelated_code = guest_compute::FILL_SHADER.to_vec();
        unrelated_code[0] ^= 1;
        assert!(matches!(
            validate_guest_compute(&request, &unrelated_code, 128),
            Err((INVALID_ARGUMENT, _))
        ));
    }
}
