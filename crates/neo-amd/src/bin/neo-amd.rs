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
        Some("gfx12") => {
            // Every kernel in the given .neo files, built for RDNA 4: neo-amd's GFX10 code through
            // amd-direct's rdna4 lowering, decoded by LLVM 21 as gfx1201, next to LLVM's own build.
            let mut bad = 0;
            println!("{:<52} {:>7} {:>7} {:>7}  check", "kernel", "gfx10", "gfx12", "LLVM");
            for path in &args[2..] {
                let src = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
                let prog = neo_lang::parse(&src).map_err(|e| format!("{path}: {e}"))?;
                for kd in &prog.kernels {
                    let label = format!("{}:{}", std::path::Path::new(path).file_name().unwrap().to_string_lossy(), kd.name);
                    let res = (|| -> Result<(usize, usize, usize, String), String> {
                        let f = neo_lang::ir::lower_kernel(&src, kd).map_err(|e| e.to_string())?;
                        let k10 = neo_amd::isel::compile(&f)?;
                        let k12 = neo_amd::isel::compile_for(&f, neo_amd::isel::Target::Rdna4)?;
                        let lines = neo_amd::llvm::disassemble(&k12.code, "gfx1201")?;
                        if let Some(l) = lines.iter().find(|l| l.contains("<unknown>") || l.contains("invalid")) {
                            return Err(format!("LLVM cannot decode: {l}"));
                        }
                        if !lines.last().is_some_and(|l| l.starts_with("s_endpgm")) {
                            return Err("decoded code does not end in s_endpgm".into());
                        }
                        let lk = neo_amd::oracle::compile(&f, "gfx1201", std::path::Path::new("target/oracle12"))?;
                        Ok((k10.code.len(), k12.code.len(), lk.kernel.code.len(), format!("ok, {} instructions decode", lines.len())))
                    })();
                    match res {
                        Ok((a, b, c, msg)) => println!("{label:<52} {a:>7} {b:>7} {c:>7}  {msg}"),
                        Err(e) => {
                            let first = e.lines().next().unwrap_or("").chars().take(90).collect::<String>();
                            if !first.contains("not supported") && !first.contains("is not") && !first.contains("cannot return") {
                                bad += 1;
                            }
                            println!("{label:<52} {:>7} {:>7} {:>7}  skip: {first}", "-", "-", "-");
                        }
                    }
                }
            }
            if bad == 0 { Ok(()) } else { Err(format!("{bad} kernel(s) failed")) }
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
            let reps = std::env::var("NEO_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
            let (mut a, ta) = neo_amd::image_run::run_buffers_timed(&k, None, &bufs, &scalars, groups, [16, 16, 1], reps)?;
            let a = a.swap_remove(0);
            let (mut b, tb) = neo_amd::image_run::run_buffers_timed(&lk.kernel, Some((lk.rsrc1, lk.rsrc2, lk.user_prefix)), &bufs, &scalars, groups, [16, 16, 1], reps)?;
            let b = b.swap_remove(0);
            let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            println!("neo-amd: {} dwords, {ta:?}; LLVM 21: {} dwords, {tb:?} (best of {reps} launches)", k.code.len(), lk.kernel.code.len());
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
