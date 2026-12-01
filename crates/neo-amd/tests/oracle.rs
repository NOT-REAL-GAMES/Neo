//! Each kernel runs twice on the iGPU, compiled by neo-amd and by LLVM 21, and every output
//! word must match. Covers control flow (divergent if/else, loops, break, continue, return
//! inside loops, nested loops), conversions, comparisons, bool variables, math.
use neo_amd::image_run::run_buffers;

fn check(name: &str, src: &str, n: u32, scalars: &[u32]) {
    let prog = neo_lang::parse(src).unwrap();
    let f = neo_lang::ir::lower_kernel(src, &prog.kernels[0]).unwrap_or_else(|e| panic!("{e}"));
    let k = neo_amd::isel::compile(&f).unwrap();
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("oracle")
        .join(name);
    let lk = neo_amd::oracle::compile(&f, "gfx1036", &dir).unwrap();
    let inp: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2654435761) >> 7).collect();
    let bufs = vec![vec![0xDEAD_BEEFu32; n as usize], inp];
    let mut sc = vec![n];
    sc.extend_from_slice(scalars);
    let groups = [n.div_ceil(64), 1, 1];
    let a = run_buffers(&k, None, &bufs, &sc, groups, [64, 1, 1]).unwrap();
    let b = run_buffers(
        &lk.kernel,
        Some((lk.rsrc1, lk.rsrc2, lk.user_prefix)),
        &bufs,
        &sc,
        groups,
        [64, 1, 1],
    )
    .unwrap();
    let bad: Vec<usize> = (0..n as usize).filter(|i| a[0][*i] != b[0][*i]).collect();
    assert!(
        bad.is_empty(),
        "{} of {n} differ, first at {}: neo-amd {:#x} LLVM {:#x}",
        bad.len(),
        bad[0],
        a[0][bad[0]],
        b[0][bad[0]]
    );
    assert!(
        a[0].iter().any(|v| *v != 0xDEAD_BEEF),
        "kernel wrote nothing"
    );
}

const HEAD: &str = "kernel fn k(global u32* out, global u32* inp, u32 n";

#[test]
fn divergent_if_else() {
    check("divergent_if_else", &format!("{HEAD}) {{
        let i: u32 = block_id().x * block_dim().x + thread_id().x;
        if (i >= n) {{ return; }}
        let v: u32 = inp[i];
        let r: u32 = 0u;
        if ((v & 1u) == 1u) {{ r = v * 3u + 1u; }} else {{ r = v >> 1u; if (r > 1000u) {{ r = r - 1000u; }} }}
        out[i] = r;
    }}"), 1000, &[]);
}

#[test]
fn loops_break_continue() {
    check("loops_break_continue", &format!("{HEAD}) {{
        let i: u32 = block_id().x * block_dim().x + thread_id().x;
        if (i >= n) {{ return; }}
        let v: u32 = inp[i] & 255u;
        let acc: u32 = 0u;
        for (int j = 0; j < 64; ++j) {{
            if (as_u32(j) == v % 7u + 30u) {{ break; }}
            if ((as_u32(j) & 3u) == (v & 3u)) {{ continue; }}
            acc = acc + as_u32(j) * v;
        }}
        let w: u32 = v;
        let steps: u32 = 0u;
        while (w != 1u && w != 0u) {{ if ((w & 1u) == 0u) {{ w = w >> 1u; }} else {{ w = 3u * w + 1u; }} steps += 1u; }}
        out[i] = acc ^ (steps << 20u);
    }}"), 1000, &[]);
}

#[test]
fn return_inside_loop_and_nested_loops() {
    check(
        "return_inside_loop_and_nested_loops",
        &format!(
            "{HEAD}) {{
        let i: u32 = block_id().x * block_dim().x + thread_id().x;
        if (i >= n) {{ return; }}
        let v: u32 = inp[i];
        out[i] = 7u;
        let s: u32 = 0u;
        for (u32 a = 0u; a < 5u; a++) {{
            for (u32 b = 0u; b < 9u; b++) {{
                if (b > a + 3u) {{ break; }}
                s += (v >> (a + b)) & 1u;
            }}
            if (s > 6u && (v & 8u) != 0u) {{ out[i] = 1000u + s; return; }}
        }}
        out[i] = s;
    }}"
        ),
        777,
        &[],
    );
}

#[test]
fn floats_and_conversions() {
    check(
        "floats_and_conversions",
        &format!(
            "{HEAD}, f32 scale, i32 bias) {{
        let i: u32 = block_id().x * block_dim().x + thread_id().x;
        if (i >= n) {{ return; }}
        let x: f32 = as_f32(inp[i] & 65535u) * scale - 3.25f;
        let y: f32 = fminf(fmaxf(x / (as_f32(i) + 0.5f), -2.0f), 2.0f);
        let z: f32 = floorf(x * 0.125f) + ceilf(-y) + fabsf(x - y);
        let k: i32 = as_i32(z) + bias;
        let neg: bool = k < 0;
        let m: u32 = neg ? as_u32(-k) : as_u32(k) * 2u;
        out[i] = m + (as_u32(x > y) << 31u);
    }}"
        ),
        1000,
        &[0.01f32.to_bits(), (-17i32) as u32],
    );
}

#[test]
fn sin_cos() {
    check("sin_cos", &format!("{HEAD}) {{
        let i: u32 = block_id().x * block_dim().x + thread_id().x;
        if (i >= n) {{ return; }}
        let x: f32 = as_f32(inp[i] & 4095u) * 0.01f - 20.0f;
        out[i] = as_u32((sinf(x) + 1.0f) * 1000000.0f) ^ (as_u32((cosf(x * 1.7f) + 1.0f) * 1000000.0f) << 1u);
    }}"), 1000, &[]);
}

#[test]
fn bool_variables_in_divergent_code() {
    check(
        "bool_variables_in_divergent_code",
        &format!(
            "{HEAD}) {{
        let i: u32 = block_id().x * block_dim().x + thread_id().x;
        if (i >= n) {{ return; }}
        let v: u32 = inp[i];
        let seen: bool = false;
        let any: bool = (v & 1u) != 0u;
        for (u32 b = 0u; b < 16u; b++) {{
            if (((v >> b) & 3u) == 3u) {{ seen = true; }}
            any = any || b == (v & 15u);
        }}
        out[i] = as_u32(seen) + as_u32(any) * 2u + as_u32(!seen && any) * 4u;
    }}"
        ),
        1000,
        &[],
    );
}

#[test]
fn integer_division() {
    check("integer_division", &format!("{HEAD}, i32 d) {{
        let i: u32 = block_id().x * block_dim().x + thread_id().x;
        if (i >= n) {{ return; }}
        let v: u32 = inp[i];
        let s: i32 = as_i32(v) - 1073741824;
        let e: u32 = thread_id().x + 1u;
        out[i] = v / (i + 1u) + v % 1000u + (v / 64u) * 3u + (v % 16u) + as_u32(s / d) + as_u32(s % d) * 7u + as_u32(s / -5) + v / e;
    }}"), 1000, &[(-37i32) as u32]);
}

#[test]
fn shared_memory_reduction_with_barriers() {
    check("shared_memory_reduction_with_barriers", &format!("{HEAD}) {{
        shared u32 sums[64];
        shared u8 bytes[64];
        let t: u32 = thread_id().x;
        let i: u32 = block_id().x * block_dim().x + t;
        sums[t] = inp[i];
        bytes[t] = as_u8(inp[i]);
        block_barrier();
        for (u32 stride = 32u; stride > 0u; stride = stride >> 1u) {{
            if (t < stride) {{ sums[t] = sums[t] + sums[t + stride]; }}
            block_barrier();
        }}
        out[i] = sums[0] + bytes[63u - t] * 3u;
    }}"), 1024, &[]);
}

#[test]
fn atomics_global_and_shared() {
    check("atomics_global_and_shared", &format!("{HEAD}) {{
        shared u32 count[2];
        shared i32 lo[1];
        let t: u32 = thread_id().x;
        let i: u32 = block_id().x * block_dim().x + t;
        if (t == 0u) {{ count[0] = 0u; count[1] = 0u; lo[0] = 2147483647; }}
        block_barrier();
        let v: u32 = inp[i];
        atomicAdd(&count[0], v & 7u);
        atomicXor(&count[1], v);
        atomicMin(&lo[0], as_i32(v) - 1000000);
        // The output starts as 0xDEADBEEF everywhere (no grid-wide barrier to zero it first).
        atomicAdd(&out[v & 15u], 1u);
        atomicMin(&out[16u + (v & 15u)], v);
        atomicOr(&out[32u + (v & 7u)], 1u << (v & 31u));
        block_barrier();
        let old: u32 = atomicAdd(&count[0], 0u);
        if (t == 0u) {{
            out[64u + block_id().x * 3u] = old;
            out[65u + block_id().x * 3u] = count[1];
            out[66u + block_id().x * 3u] = as_u32(lo[0]);
        }}
    }}"), 1024, &[]);
}

#[test]
fn local_arrays() {
    check("local_arrays", &format!("{HEAD}) {{
        let i: u32 = block_id().x * block_dim().x + thread_id().x;
        if (i >= n) {{ return; }}
        let v: u32 = inp[i];
        float a[8];
        u32 b[5];
        for (u32 k = 0u; k < 8u; k++) {{ a[k] = as_f32(v >> k) * 0.5f; }}
        b[0] = v; b[4] = v ^ 0xffffu;
        b[v % 5u] += 7u;
        a[v & 7u] = -1.0f;
        let s: f32 = 0.0f;
        for (u32 k = 0u; k < 8u; k++) {{ s = s + a[k] * as_f32(k + 1u); }}
        out[i] = as_u32(s) + b[(v >> 3u) % 5u] + b[0] + b[4];
    }}"), 1000, &[]);
}
