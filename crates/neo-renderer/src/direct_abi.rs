//! C ABI of amd-direct's direct-drive executor: the guest's own draws and dispatches, run from
//! guest memory mapped at guest addresses. Independent of the audited `NeoRenderer` handle.

use neo_amd::hw::direct::{ComputeLaunch, Direct, Dispatch, Draw, Launch, Program, Reg};
use std::ffi::{CStr, c_char};

pub struct NeoDirect(Direct);

#[repr(C)]
pub struct NeoDirectProgram {
    pub pgm_lo: u32,
    pub wave32: u32,
    pub guest_va: u64,
    pub hash: u64,
    pub code: *const u32,
    pub code_dwords: usize,
}

#[repr(C)]
pub struct NeoDirectDraw {
    pub context: *const Reg,
    pub context_count: usize,
    pub shader: *const Reg,
    pub shader_count: usize,
    pub uconfig: *const Reg,
    pub uconfig_count: usize,
    pub programs: *const NeoDirectProgram,
    pub program_count: usize,
    pub primitive_type: u32,
    pub index_type: u32,
    pub instances: u32,
    pub initiator: u32,
    /// 0 auto, 1 indexed, 2 indirect, 3 indexed indirect
    pub launch: u32,
    pub vertices: u32,
    pub index_va: u64,
    pub max_indices: u32,
    pub indirect_body: [u32; 4],
    pub indirect_base: u64,
}

#[repr(C)]
pub struct NeoDirectDispatch {
    pub program: NeoDirectProgram,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub threads: [u32; 3],
    pub start: [u32; 3],
    pub user: *const Reg,
    pub user_count: usize,
    /// 0 direct, 1 indirect
    pub launch: u32,
    pub counts: [u32; 3],
    pub initiator: u32,
    pub args_va: u64,
}

#[repr(C)]
pub struct NeoDirectRange {
    pub address: u64,
    pub bytes: u64,
}

#[repr(C)]
pub struct NeoDirectStats {
    pub draws: u64,
    pub dispatches: u64,
    pub submits: u64,
    pub lowered: u64,
    pub guest_bytes: u64,
    pub guest_buffers: u64,
    pub gpu_ns: u64,
    pub backing_bytes: u64,
    pub backing_buffers: u64,
}

unsafe fn report(error: *mut c_char, cap: usize, message: &str) {
    if error.is_null() || cap == 0 {
        return;
    }
    let bytes = message.as_bytes();
    let len = bytes.len().min(cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), error.cast::<u8>(), len);
        *error.add(len) = 0;
    }
}

unsafe fn finish(result: Result<(), String>, error: *mut c_char, cap: usize) -> i32 {
    match result {
        Ok(()) => 0,
        Err(message) => {
            unsafe { report(error, cap, &message) };
            // A program that does not re-encode costs only its own draw or dispatch.
            if message.starts_with("program ") { 2 } else { 3 }
        }
    }
}

unsafe fn slice<'a, T>(data: *const T, count: usize) -> &'a [T] {
    if data.is_null() || count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(data, count) }
    }
}

unsafe fn program<'a>(raw: &NeoDirectProgram) -> Program<'a> {
    Program {
        pgm_lo: raw.pgm_lo,
        guest_va: raw.guest_va,
        hash: raw.hash,
        code: unsafe { slice(raw.code, raw.code_dwords) },
        wave32: raw.wave32 != 0,
    }
}

/// # Safety
/// `node` is NULL or a NUL-terminated path; `error` has `error_cap` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_open(
    node: *const c_char,
    error: *mut c_char,
    error_cap: usize,
) -> *mut NeoDirect {
    let node = if node.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(node) }.to_str().ok().filter(|s| !s.is_empty()).map(str::to_owned)
    };
    let opened = node
        .map_or_else(neo_amd::hw::amdgpu::default_render_node, Ok)
        .and_then(|node| Direct::open(&node));
    match opened {
        Ok(mut direct) => {
            // The embedding process keeps guest memory at guest addresses inside the window.
            direct.follow_host_memory();
            Box::into_raw(Box::new(NeoDirect(direct)))
        }
        Err(message) => {
            unsafe { report(error, error_cap, &message) };
            std::ptr::null_mut()
        }
    }
}

/// Has `hold` and `release` called around every submission. `hold` returns true once guest
/// mappings can no longer change, until `release`; it must not wait.
///
/// # Safety
/// `direct` is a live handle that no other call is using; both functions stay callable for its
/// lifetime, from the thread that drives it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_set_memory_guard(
    direct: *mut NeoDirect,
    hold: unsafe extern "C" fn() -> bool,
    release: unsafe extern "C" fn(),
) {
    if let Some(direct) = unsafe { direct.as_mut() } {
        direct.0.set_memory_guard(hold, release);
    }
}

/// # Safety
/// `direct` is a live handle that no other call is using; `epoch` stays callable for its lifetime.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_set_memory_epoch(direct: *mut NeoDirect, epoch: unsafe extern "C" fn() -> u64) {
    if let Some(direct) = unsafe { direct.as_mut() } {
        direct.0.set_memory_epoch(epoch);
    }
}

/// # Safety
/// `direct` is a live handle that no other call is using; `memfd` stays open for its lifetime.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_set_backing(
    direct: *mut NeoDirect,
    memfd: std::ffi::c_int,
    size: u64,
    error: *mut c_char,
    cap: usize,
) -> i32 {
    let Some(direct) = (unsafe { direct.as_mut() }) else { return 1 };
    match direct.0.set_backing(memfd, size) {
        Ok(()) => 0,
        Err(message) => {
            unsafe { report(error, cap, &message) };
            1
        }
    }
}

/// # Safety
/// `direct` is NULL or a live handle that no other call is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_close(direct: *mut NeoDirect) {
    if !direct.is_null() {
        drop(unsafe { Box::from_raw(direct) });
    }
}

/// # Safety
/// Every range stays mapped read-write in this process until a later call leaves it out.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_sync_memory(
    direct: *mut NeoDirect,
    ranges: *const NeoDirectRange,
    count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let direct = unsafe { &mut (*direct).0 };
    let ranges: Vec<_> = unsafe { slice(ranges, count) }.iter().map(|r| (r.address, r.bytes)).collect();
    unsafe { finish(direct.sync_memory(&ranges), error, error_cap) }
}

/// # Safety
/// All pointers in `draw` are valid for their counts for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_draw(
    direct: *mut NeoDirect,
    draw: *const NeoDirectDraw,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let direct = unsafe { &mut (*direct).0 };
    let raw = unsafe { &*draw };
    let programs: Vec<_> =
        unsafe { slice(raw.programs, raw.program_count) }.iter().map(|p| unsafe { program(p) }).collect();
    let launch = match raw.launch {
        0 => Launch::Auto { vertices: raw.vertices },
        1 => Launch::Indexed { index_va: raw.index_va, max_indices: raw.max_indices, count: raw.vertices },
        2 => Launch::Indirect { base: raw.indirect_base, body: raw.indirect_body },
        3 => Launch::IndexedIndirect {
            base: raw.indirect_base,
            body: raw.indirect_body,
            index_va: raw.index_va,
            max_indices: raw.max_indices,
        },
        _ => {
            unsafe { report(error, error_cap, "unknown direct draw launch") };
            return 1;
        }
    };
    let result = direct.draw(&Draw {
        context: unsafe { slice(raw.context, raw.context_count) },
        shader: unsafe { slice(raw.shader, raw.shader_count) },
        uconfig: unsafe { slice(raw.uconfig, raw.uconfig_count) },
        programs: &programs,
        primitive_type: raw.primitive_type,
        index_type: raw.index_type,
        instances: raw.instances,
        initiator: raw.initiator,
        launch,
    });
    unsafe { finish(result, error, error_cap) }
}

/// # Safety
/// All pointers in `dispatch` are valid for their counts for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_dispatch(
    direct: *mut NeoDirect,
    dispatch: *const NeoDirectDispatch,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let direct = unsafe { &mut (*direct).0 };
    let raw = unsafe { &*dispatch };
    let launch = match raw.launch {
        0 => ComputeLaunch::Direct { counts: raw.counts, initiator: raw.initiator },
        _ => ComputeLaunch::Indirect { args_va: raw.args_va, initiator: raw.initiator },
    };
    let result = direct.dispatch(&Dispatch {
        program: unsafe { program(&raw.program) },
        rsrc1: raw.rsrc1,
        rsrc2: raw.rsrc2,
        threads: raw.threads,
        start: raw.start,
        user: unsafe { slice(raw.user, raw.user_count) },
        launch,
    });
    unsafe { finish(result, error, error_cap) }
}

/// # Safety
/// `direct` is a live handle that no other call is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_barrier(direct: *mut NeoDirect) {
    // A failure here is a failed flush; the next call that returns a status reports it again.
    let _ = unsafe { &mut (*direct).0 }.barrier();
}

/// # Safety
/// `direct` is a live handle that no other call is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_flush(direct: *mut NeoDirect, error: *mut c_char, error_cap: usize) -> i32 {
    let direct = unsafe { &mut (*direct).0 };
    unsafe { finish(direct.flush(), error, error_cap) }
}

/// Passes a run of consecutive guest register writes through. `bank`: 0 context, 1 SH, 2 uconfig.
///
/// # Safety
/// `direct` is a live handle that no other call is using; `values` holds `count` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_set(
    direct: *mut NeoDirect,
    bank: u32,
    offset: u32,
    values: *const u32,
    count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let direct = unsafe { &mut (*direct).0 };
    for (index, &value) in unsafe { slice(values, count) }.iter().enumerate() {
        if let Err(message) = direct.set_reg(bank as usize, offset + index as u32, value) {
            return unsafe { finish(Err(message), error, error_cap) };
        }
    }
    0
}

/// Passes a guest packet through. `kind`: 0 plain, 1 launches GPU work, 2 state that is kept and
/// replayed under `key` when a new submission starts, 3 an event that makes the pipeline write
/// memory, which later ordering points wait for.
///
/// # Safety
/// `direct` is a live handle that no other call is using; `words` holds `count` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_packet(
    direct: *mut NeoDirect,
    words: *const u32,
    count: usize,
    kind: u32,
    key: u32,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let direct = unsafe { &mut (*direct).0 };
    let words = unsafe { slice(words, count) };
    let result = match kind {
        2 => direct.sticky(key, words),
        3 => direct.event(words),
        _ => direct.packet(words, kind == 1),
    };
    unsafe { finish(result, error, error_cap) }
}

/// Points a stage at the re-encoded form of a guest program; `rsrc1` is the guest's value.
///
/// # Safety
/// `direct` is a live handle that no other call is using; `program` is valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_bind(
    direct: *mut NeoDirect,
    raw: *const NeoDirectProgram,
    rsrc1: u32,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let direct = unsafe { &mut (*direct).0 };
    let bound = unsafe { program(&*raw) };
    unsafe { finish(direct.bind(&bound, rsrc1), error, error_cap) }
}

/// The guest reset its queue state.
///
/// # Safety
/// `direct` is a live handle that no other call is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_reset_state(direct: *mut NeoDirect) {
    unsafe { (*direct).0.reset_state() };
}

/// The guest cleared its context registers or put back a saved set: they return to the cleared
/// state and then take `values[i]` at `offsets[i]`.
///
/// # Safety
/// `direct` is a live handle that no other call is using; `offsets` and `values` hold `count`
/// words each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_reset_context(
    direct: *mut NeoDirect,
    offsets: *const u32,
    values: *const u32,
    count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let direct = unsafe { &mut (*direct).0 };
    let pairs: Vec<(u32, u32)> =
        unsafe { slice(offsets, count) }.iter().copied().zip(unsafe { slice(values, count) }.iter().copied()).collect();
    unsafe { finish(direct.reset_context(&pairs), error, error_cap) }
}

/// Writes words to guest memory in command order.
///
/// # Safety
/// `direct` is a live handle that no other call is using; `words` holds `count` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_write(
    direct: *mut NeoDirect,
    va: u64,
    words: *const u32,
    count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let direct = unsafe { &mut (*direct).0 };
    unsafe { finish(direct.write_words(va, slice(words, count)), error, error_cap) }
}

/// Copies guest memory in command order.
///
/// # Safety
/// `direct` is a live handle that no other call is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_copy(
    direct: *mut NeoDirect,
    source: u64,
    target: u64,
    bytes: u64,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let direct = unsafe { &mut (*direct).0 };
    unsafe { finish(direct.copy(source, target, bytes), error, error_cap) }
}

/// Runs pending work and copies a surface of 32-bit elements out in row order.
///
/// # Safety
/// `direct` is a live handle that no other call is using; `out` holds `width * height` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_read_surface(
    direct: *mut NeoDirect,
    base_va: u64,
    width: u32,
    height: u32,
    sw_mode: u32,
    meta_va: u64,
    meta_bits: u32,
    out: *mut u32,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let direct = unsafe { &mut (*direct).0 };
    let out = unsafe { std::slice::from_raw_parts_mut(out, width as usize * height as usize) };
    let meta = (meta_va != 0).then_some((meta_va, meta_bits));
    unsafe { finish(direct.read_surface(base_va, width, height, sw_mode, meta, out), error, error_cap) }
}

/// # Safety
/// `direct` is a live handle and `stats` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_direct_stats(direct: *const NeoDirect, stats: *mut NeoDirectStats) {
    let s = unsafe { &(*direct).0.stats };
    unsafe {
        *stats = NeoDirectStats {
            draws: s.draws,
            dispatches: s.dispatches,
            submits: s.submits,
            lowered: s.lowered,
            guest_bytes: s.guest_bytes,
            guest_buffers: s.guest_buffers,
            gpu_ns: s.gpu_ns,
            backing_bytes: s.backing_bytes,
            backing_buffers: s.backing_buffers,
        };
    }
}
