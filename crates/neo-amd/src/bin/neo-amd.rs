//! `neo-amd` command line: compile neo kernels to native AMD code and run them on the iGPU.
//!
//!   neo-amd asm   <file.neo> [kernel]                 print the GFX10-form code (LLVM syntax)
//!   neo-amd image <file.neo> <out.png> [W H] [time]   run an image kernel (pixels, width,
//!                                                      height[, time, frame]) and save a PNG
use neo_amd::image_run::{compile_file, run_image};

fn main() {
    if let Err(e) = real_main() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn real_main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("asm") => {
            let path = args.get(2).ok_or("missing file")?;
            let k = compile_file(path, args.get(3).map(String::as_str).unwrap_or("image"))?;
            println!("; {}: {} dwords, {} VGPRs, {} SGPRs", k.name, k.code.len(), k.vgprs, k.sgprs);
            for l in neo_amd::llvm::disassemble(&k.code, "gfx1036")? {
                println!("  {l}");
            }
            Ok(())
        }
        Some("image") => {
            let path = args.get(2).ok_or("missing file")?;
            let out = args.get(3).ok_or("missing output path")?;
            let w: u32 = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(512);
            let h: u32 = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(512);
            let time: f32 = args.get(6).map(|s| s.parse().unwrap()).unwrap_or(0.0);
            let k = compile_file(path, "image")?;
            let (rgba, t) = run_image(&k, w, h, time, 0)?;
            image::RgbaImage::from_raw(w, h, rgba).unwrap().save(out).map_err(|e| e.to_string())?;
            println!("{} on the iGPU: {w}x{h} in {t:?} -> {out}", k.name);
            Ok(())
        }
        Some("frames") => {
            // An animation: `count` frames of an image kernel, time advancing by `dt`.
            let path = args.get(2).ok_or("missing file")?;
            let dir = args.get(3).ok_or("missing output directory")?;
            let num = |i: usize, d: f32| args.get(i).map(|s| s.parse::<f32>().unwrap()).unwrap_or(d);
            let (w, h, count, dt) = (num(4, 320.0) as u32, num(5, 200.0) as u32, num(6, 48.0) as u32, num(7, 0.1));
            let k = compile_file(path, "image")?;
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            let mut total = std::time::Duration::ZERO;
            for i in 0..count {
                let (rgba, t) = run_image(&k, w, h, i as f32 * dt, i)?;
                total += t;
                image::RgbaImage::from_raw(w, h, rgba).unwrap().save(format!("{dir}/{i:04}.png")).map_err(|e| e.to_string())?;
            }
            println!("{count} frames of {w}x{h} in {total:?} (incl. submit) -> {dir}");
            Ok(())
        }
        Some("check") => {
            // neo-amd's code vs LLVM 21's for the same IR, same iGPU, same dispatch.
            let path = args.get(2).ok_or("missing file")?;
            let w: u32 = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(512);
            let h: u32 = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(512);
            let time: f32 = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(0.0);
            let f = neo_amd::image_run::lower_file(path, "image")?;
            let k = neo_amd::isel::compile(&f)?;
            let lk = neo_amd::oracle::compile(&f, "gfx1036", std::path::Path::new("target/oracle"))?;
            let (a, ta) = run_image(&k, w, h, time, 0)?;
            let (b, tb) = neo_amd::image_run::run_image_llvm(&lk, w, h, time, 0)?;
            let differ = a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).count();
            println!("neo-amd: {} dwords, {ta:?}; LLVM 21: {} dwords, {tb:?}", k.code.len(), lk.kernel.code.len());
            println!("{} of {} pixels identical, {differ} differ", w * h - differ as u32, w * h);
            if let Some(out) = args.get(6) {
                image::RgbaImage::from_raw(w, h, a).unwrap().save(format!("{out}.neo-amd.png")).map_err(|e| e.to_string())?;
                image::RgbaImage::from_raw(w, h, b).unwrap().save(format!("{out}.llvm.png")).map_err(|e| e.to_string())?;
            }
            if differ == 0 { Ok(()) } else { Err("outputs differ".into()) }
        }
        Some("stress") => {
            // A stress-quads kernel over live-window's instance grid, neo-amd vs LLVM 21.
            let path = args.get(2).ok_or("missing file")?;
            let kernel = args.get(3).ok_or("missing kernel name")?;
            let num = |i: usize, d: f32| args.get(i).map(|s| s.parse::<f32>().unwrap()).unwrap_or(d);
            let (w, h, time) = (num(4, 960.0) as u32, num(5, 540.0) as u32, num(6, 0.0));
            let g = neo_amd::stress::Grid { x: num(7, 256.0) as u32, y: num(8, 256.0) as u32, z: num(9, 128.0) as u32 };
            let f = neo_amd::image_run::lower_file(path, kernel)?;
            let k = neo_amd::isel::compile(&f)?;
            let lk = neo_amd::oracle::compile(&f, "gfx1036", std::path::Path::new("target/oracle"))?;
            use neo_amd::stress::*;
            let t0 = std::time::Instant::now();
            let bufs = vec![vec![0xCDCD_CDCDu32; (w * h) as usize], words(&demo_mesh()), words(&match std::env::var("NEO_AOSOA").ok().and_then(|v| v.parse().ok()) {
                Some(gs) => stress_instances_aosoa(&g, gs),
                None => stress_instances(&g),
            }), words(&camera(w, h, time, &g))];
            println!("{} instances packed in {:?}", g.x * g.y * g.z, t0.elapsed());
            let scalars = [w, h, time.to_bits(), 0];
            let groups = [w.div_ceil(16), h.div_ceil(16), 1];
            let t0 = std::time::Instant::now();
            let a = neo_amd::image_run::run_buffers(&k, None, &bufs, &scalars, groups, [16, 16, 1])?.swap_remove(0);
            let ta = t0.elapsed();
            let t0 = std::time::Instant::now();
            let b = neo_amd::image_run::run_buffers(&lk.kernel, Some((lk.rsrc1, lk.rsrc2, lk.user_prefix)), &bufs, &scalars, groups, [16, 16, 1])?.swap_remove(0);
            let tb = t0.elapsed();
            let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            println!("neo-amd: {} dwords, {ta:?}; LLVM 21: {} dwords, {tb:?} (incl. upload)", k.code.len(), lk.kernel.code.len());
            println!("{} of {} pixels identical, {differ} differ", w * h - differ as u32, w * h);
            let rgba = |px: &[u32]| px.iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8, 255]).collect::<Vec<u8>>();
            if let Some(out) = args.get(10) {
                image::RgbaImage::from_raw(w, h, rgba(&a)).unwrap().save(format!("{out}.neo-amd.png")).map_err(|e| e.to_string())?;
                image::RgbaImage::from_raw(w, h, rgba(&b)).unwrap().save(format!("{out}.llvm.png")).map_err(|e| e.to_string())?;
            }
            if differ == 0 { Ok(()) } else { Err("outputs differ".into()) }
        }
        _ => Err("usage: neo-amd asm <file.neo> [kernel] | neo-amd image <file.neo> <out.png> [W H] [time]".into()),
    }
}
