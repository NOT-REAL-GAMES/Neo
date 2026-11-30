//! Milestone 1: a hand-built kernel (no compiler yet) writes each lane's global id into a buffer
//! on the iGPU, checked on the CPU and drawn as a picture.
use neo_amd::asm::*;
use neo_amd::kernel::{Gpu, Kernel};

fn main() -> Result<(), String> {
    let mut a = Asm::new();
    a.smem("s_load_dwordx2", 6, 0, 0); // out pointer
    a.smem("s_load_dword", 8, 0, 8); // hidden block_dim.x
    a.waitcnt(None, Some(0));
    a.sop2("s_mul_i32", S(9), S(2), S(8)); // group id * block size
    a.vop2("v_add_nc_u32", V(3), S(9), V(0)); // + thread id = global id
    a.vop2("v_lshlrev_b32", V(4), I(2), V(3)); // byte offset
    a.global("global_store_dword", 0, 4, 3, Some(6), 0);
    a.endpgm();
    let code = a.finish();
    for l in neo_amd::llvm::disassemble(&code, "gfx1036")? {
        println!("  {l}");
    }
    let k = Kernel {
        name: "global_ids".into(),
        code,
        vgprs: 5,
        sgprs: 10,
        lds_bytes: 0,
        params_bytes: 8,
        params: vec![],
    };

    let gpu = Gpu::open_igpu()?;
    println!("device: {}", gpu.dev.name());
    let (groups, block) = (64u32, 64u32);
    let n = (groups * block) as usize;
    let mut out = gpu.alloc((n * 4) as u64)?;
    out.dwords()[..n].fill(0xDEAD_BEEF);
    let t = gpu.launch(
        &k,
        &out.va.to_le_bytes(),
        [groups, 1, 1],
        [block, 1, 1],
        &[&out],
    )?;
    let got = out.dwords()[..n].to_vec();
    let bad = got
        .iter()
        .enumerate()
        .filter(|(i, v)| **v != *i as u32)
        .count();
    println!("{n} lanes in {t:?}: {} correct, {bad} wrong", n - bad);

    // Picture: one pixel per lane (64 x 64), hue from the value's wave (32 lanes), brightness
    // from the lane within it; a wrong value is drawn white.
    let mut img = image::RgbImage::new(64, 64);
    for (i, v) in got.iter().enumerate() {
        let px = if *v != i as u32 {
            [255, 255, 255]
        } else {
            let wave = v / 32;
            let lane = (v % 32) as f32 / 31.0;
            let hue = (wave as f32 * 0.618).fract() * 6.0;
            let (r, g, b) = hsv(hue, 0.7, 0.35 + 0.65 * lane);
            [r, g, b]
        };
        img.put_pixel(i as u32 % 64, i as u32 / 64, image::Rgb(px));
    }
    let big = image::imageops::resize(&img, 512, 512, image::imageops::FilterType::Nearest);
    let path = std::env::args()
        .nth(1)
        .unwrap_or("target/m1-global-ids.png".into());
    big.save(&path).map_err(|e| e.to_string())?;
    println!("wrote {path}");
    if bad == 0 { Ok(()) } else { Err("FAIL".into()) }
}

fn hsv(h: f32, s: f32, v: f32) -> (u8, u8, u8) {
    let c = v * s;
    let x = c * (1.0 - ((h % 2.0) - 1.0).abs());
    let (r, g, b) = match h as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = v - c;
    (
        ((r + m) * 255.0) as u8,
        ((g + m) * 255.0) as u8,
        ((b + m) * 255.0) as u8,
    )
}
