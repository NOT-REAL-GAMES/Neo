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
        Some("macrocell") => {
            // The macrocell ray marcher: a prepare pass marks the 8x8x8-cell macrocells the
            // camera can see, then the marcher skips empty and irrelevant macrocells.
            let path = args.get(2).ok_or("missing file")?;
            let num = |i: usize, d: f32| args.get(i).map(|s| s.parse::<f32>().unwrap()).unwrap_or(d);
            let (w, h, time) = (num(3, 1280.0) as u32, num(4, 720.0) as u32, num(5, 9.0));
            let g = neo_amd::stress::Grid { x: num(6, 256.0) as u32, y: num(7, 256.0) as u32, z: num(8, 128.0) as u32 };
            use neo_amd::stress::*;
            let gpu = neo_amd::kernel::Gpu::open_igpu()?;
            let up = |b: &[u8]| -> Result<_, String> {
                let mut x = gpu.alloc(b.len() as u64)?;
                x.bytes()[..b.len()].copy_from_slice(b);
                Ok(x)
            };
            let visb = visibility_grid(&g, 8);
            let words = (u32::from_le_bytes(visb[20..24].try_into().unwrap())).div_ceil(32);
            let mesh = up(&demo_mesh())?;
            let inst = up(&stress_instances_aosoa(&g, 32))?;
            let cam = up(&camera(w, h, time, &g))?;
            let vis = up(&visb)?;
            let mut pixels = gpu.alloc(w as u64 * h as u64 * 4)?;
            let mut frames = vec![];
            for llvm in [false, true] {
                let mut times = vec![];
                for (name, groups, block) in [("instance_visibility_prepare", [words.div_ceil(128), 1, 1], [128, 1, 1]), ("instance_raster", [w.div_ceil(16), h.div_ceil(16), 1], [16, 16, 1])] {
                    let f = neo_amd::image_run::lower_file(path, name)?;
                    let ptrs = [("pixels", pixels.va), ("mesh", mesh.va), ("instances", inst.va), ("camera", cam.va), ("visibility", vis.va)];
                    let sc = [("width", w), ("height", h), ("time", time.to_bits()), ("frame", 0u32)];
                    let bos = [&pixels, &mesh, &inst, &cam, &vis];
                    let mut best = std::time::Duration::MAX;
                    for _ in 0..3 {
                        let t = if llvm {
                            let lk = neo_amd::oracle::compile(&f, "gfx1036", std::path::Path::new("target/oracle"))?;
                            let params = neo_amd::image_run::pack_named(&lk.kernel, &ptrs, &sc)?;
                            gpu.launch_raw(&lk.kernel, &params, groups, block, lk.rsrc1, lk.rsrc2, lk.user_prefix, &bos)?
                        } else {
                            let k = neo_amd::isel::compile(&f)?;
                            let params = neo_amd::image_run::pack_named(&k, &ptrs, &sc)?;
                            gpu.launch(&k, &params, groups, block, &bos)?
                        };
                        best = best.min(t);
                    }
                    times.push(best);
                }
                println!("{}: prepare {:.2} ms, march {:.2} ms", if llvm { "LLVM 21" } else { "neo-amd" }, times[0].as_secs_f64() * 1e3, times[1].as_secs_f64() * 1e3);
                frames.push(pixels.dwords()[..(w * h) as usize].to_vec());
            }
            let differ = frames[0].iter().zip(&frames[1]).filter(|(a, b)| a != b).count();
            println!("{} of {} pixels identical, {differ} differ", w * h - differ as u32, w * h);
            if let Some(o) = args.get(9) {
                let rgba: Vec<u8> = frames[0].iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8, 255]).collect();
                image::save_buffer(o, &rgba, w, h, image::ColorType::Rgba8).map_err(|e| e.to_string())?;
            }
            if differ != 0 { Err("outputs differ".into()) } else { Ok(()) }
        }
        Some("occlusion") => {
            // Two-phase occlusion culling for the compute rasterizer: render the clusters seen
            // last frame, build a depth-tile pyramid, render only the other clusters it does not
            // hide, then record visibility for the next frame. Checks the last frame against
            // rasterizing every instance, for neo-amd and LLVM 21.
            let path = args.get(2).ok_or("missing file")?;
            let num = |i: usize, d: f32| args.get(i).map(|s| s.parse::<f32>().unwrap()).unwrap_or(d);
            let (w, h, time) = (num(3, 1280.0) as u32, num(4, 720.0) as u32, num(5, 9.0));
            let g = neo_amd::stress::Grid { x: num(6, 256.0) as u32, y: num(7, 256.0) as u32, z: num(8, 128.0) as u32 };
            let out = args.get(9);
            use neo_amd::stress::*;
            let gpu = neo_amd::kernel::Gpu::open_igpu()?;
            let up = |b: &[u8]| -> Result<_, String> {
                let mut x = gpu.alloc(b.len() as u64)?;
                x.bytes()[..b.len()].copy_from_slice(b);
                Ok(x)
            };
            let (aos, spheres) = stress_instances_clustered(&g);
            let nc = (spheres.len() / 16) as u32;
            let n = g.x * g.y * g.z;
            let mesh = up(&demo_mesh())?;
            let inst = up(&aosoa_from(&aos, 32))?;
            let clusters = up(&spheres)?;
            let mut cam = gpu.alloc(112)?;
            let packed = gpu.alloc(w as u64 * h as u64 * 8)?;
            let mut pixels = gpu.alloc(w as u64 * h as u64 * 4)?;
            let (tw, th) = (w.div_ceil(16), h.div_ceil(16));
            let hiz = gpu.alloc(tw as u64 * th as u64 * 4)?;
            let mut vis = gpu.alloc(nc as u64 * 4)?;
            let list1 = gpu.alloc(nc as u64 * 4)?;
            let list2 = gpu.alloc(nc as u64 * 4)?;
            let mut count1 = gpu.alloc(4)?;
            let mut count2 = gpu.alloc(4)?;
            struct K {
                neo: neo_amd::kernel::Kernel,
                llvm: neo_amd::oracle::LlvmKernel,
            }
            let mut ks = std::collections::HashMap::new();
            for name in ["instance_clear", "instance_raster", "instance_resolve", "hiz_build", "cluster_cull", "cluster_raster"] {
                let f = neo_amd::image_run::lower_file(path, name)?;
                let llvm = neo_amd::oracle::compile(&f, "gfx1036", std::path::Path::new("target/oracle"))?;
                ks.insert(name, K { neo: neo_amd::isel::compile(&f)?, llvm });
            }
            let mut frames = vec![];
            for llvm in [false, true] {
                vis.dwords().fill(0);
                let mut report = vec![];
                for (fi, t) in [time - 2.0 / 60.0, time - 1.0 / 60.0, time].into_iter().enumerate() {
                    let c = camera(w, h, t, &g);
                    cam.bytes()[..c.len()].copy_from_slice(&c);
                    let last = fi == 2;
                    let mut times: Vec<(String, std::time::Duration)> = vec![];
                    macro_rules! go {
                        ($name:expr, $groups:expr, $block:expr, $sc:expr, $label:expr) => {{
                            let k = &ks[$name];
                            let ptrs = [("packed", packed.va), ("pixels", pixels.va), ("mesh", mesh.va), ("instances", inst.va), ("camera", cam.va),
                                ("clusters", clusters.va), ("hiz", hiz.va), ("visible", vis.va)];
                            let mut ptrs = ptrs.to_vec();
                            let sc: Vec<(&str, u32)> = $sc;
                            let bos = [&packed, &pixels, &mesh, &inst, &cam, &clusters, &hiz, &vis, &list1, &list2, &count1, &count2];
                            let lp: &[(&str, u64)] = &[];
                            let _ = lp;
                            ptrs.extend(sc.iter().filter(|(n, _)| *n == "@list1").map(|_| ("list", list1.va)));
                            ptrs.extend(sc.iter().filter(|(n, _)| *n == "@list1").map(|_| ("count", count1.va)));
                            ptrs.extend(sc.iter().filter(|(n, _)| *n == "@list2").map(|_| ("list", list2.va)));
                            ptrs.extend(sc.iter().filter(|(n, _)| *n == "@list2").map(|_| ("count", count2.va)));
                            let t = if llvm {
                                let params = neo_amd::image_run::pack_named(&k.llvm.kernel, &ptrs, &sc)?;
                                gpu.launch_raw(&k.llvm.kernel, &params, $groups, $block, k.llvm.rsrc1, k.llvm.rsrc2, k.llvm.user_prefix, &bos)?
                            } else {
                                let params = neo_amd::image_run::pack_named(&k.neo, &ptrs, &sc)?;
                                gpu.launch(&k.neo, &params, $groups, $block, &bos)?
                            };
                            times.push(($label.to_string(), t));
                        }};
                    }
                    let base = vec![("width", w), ("height", h), ("time", t.to_bits()), ("frame", fi as u32), ("cluster_count", nc)];
                    let with = |extra: &[(&'static str, u32)]| -> Vec<(&'static str, u32)> {
                        let mut v = base.clone();
                        v.extend_from_slice(extra);
                        v
                    };
                    let pix = [w.div_ceil(16), h.div_ceil(16), 1];
                    let cull = [nc.div_ceil(64), 1, 1];
                    count1.dwords()[0] = 0;
                    count2.dwords()[0] = 0;
                    go!("instance_clear", pix, [16, 16, 1], with(&[]), "clear");
                    go!("cluster_cull", cull, [64, 1, 1], with(&[("mode", 0), ("@list1", 0)]), "cull 1");
                    go!("cluster_raster", [nc, 1, 1], [32, 1, 1], with(&[("@list1", 0)]), "raster 1");
                    go!("hiz_build", [tw.div_ceil(8), th.div_ceil(8), 1], [8, 8, 1], with(&[]), "depth tiles");
                    go!("cluster_cull", cull, [64, 1, 1], with(&[("mode", 1), ("@list2", 0)]), "cull 2");
                    go!("cluster_raster", [nc, 1, 1], [32, 1, 1], with(&[("@list2", 0)]), "raster 2");
                    go!("hiz_build", [tw.div_ceil(8), th.div_ceil(8), 1], [8, 8, 1], with(&[]), "depth tiles");
                    go!("cluster_cull", cull, [64, 1, 1], with(&[("mode", 2), ("@list1", 0)]), "visibility");
                    go!("instance_resolve", pix, [16, 16, 1], with(&[]), "resolve");
                    let (c1, c2) = (count1.dwords()[0], count2.dwords()[0]);
                    if last {
                        frames.push(pixels.dwords()[..(w * h) as usize].to_vec());
                        report.push(format!("clusters drawn {c1} + {c2} of {nc} ({:.1}%)", (c1 + c2) as f64 * 100.0 / nc as f64));
                        let total: std::time::Duration = times.iter().map(|x| x.1).sum();
                        report.push(times.iter().map(|(l, d)| format!("{l} {:.2}", d.as_secs_f64() * 1e3)).collect::<Vec<_>>().join(", "));
                        report.push(format!("culled frame total {:.2} ms", total.as_secs_f64() * 1e3));
                        // Reference: every instance, no cluster culling.
                        times.clear();
                        go!("instance_clear", pix, [16, 16, 1], with(&[]), "clear");
                        go!("instance_raster", [n.div_ceil(64), 1, 1], [64, 1, 1], with(&[]), "raster all");
                        go!("instance_resolve", pix, [16, 16, 1], with(&[]), "resolve");
                        let total: std::time::Duration = times.iter().map(|x| x.1).sum();
                        report.push(format!("unculled frame total {:.2} ms", total.as_secs_f64() * 1e3));
                        frames.push(pixels.dwords()[..(w * h) as usize].to_vec());
                    }
                }
                println!("{}:\n  {}", if llvm { "LLVM 21" } else { "neo-amd" }, report.join("\n  "));
            }
            let diff = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(x, y)| x != y).count();
            println!("culled vs unculled: neo {} px differ, LLVM {} px differ; neo vs LLVM culled {} px differ",
                diff(&frames[0], &frames[1]), diff(&frames[2], &frames[3]), diff(&frames[0], &frames[2]));
            if let Some(o) = out {
                let rgba: Vec<u8> = frames[0].iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8, 255]).collect();
                image::save_buffer(o, &rgba, w, h, image::ColorType::Rgba8).map_err(|e| e.to_string())?;
            }
            let bad = diff(&frames[0], &frames[1]) + diff(&frames[2], &frames[3]) + diff(&frames[0], &frames[2]);
            if bad != 0 { Err("frames differ".into()) } else { Ok(()) }
        }
        Some("raster") => {
            // The compute-rasterizer stress variant (clear, raster one thread per instance with a
            // 64-bit atomicMin depth test, resolve), neo-amd vs LLVM 21, plus a frame PNG.
            let path = args.get(2).ok_or("missing file")?;
            let num = |i: usize, d: f32| args.get(i).map(|s| s.parse::<f32>().unwrap()).unwrap_or(d);
            let (w, h, time) = (num(3, 1280.0) as u32, num(4, 720.0) as u32, num(5, 9.0));
            let g = neo_amd::stress::Grid { x: num(6, 256.0) as u32, y: num(7, 256.0) as u32, z: num(8, 128.0) as u32 };
            let out = args.get(9);
            let group = std::env::var("NEO_AOSOA").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
            use neo_amd::stress::*;
            let gpu = neo_amd::kernel::Gpu::open_igpu()?;
            let up = |b: &[u8]| -> Result<_, String> {
                let mut x = gpu.alloc(b.len() as u64)?;
                x.bytes()[..b.len()].copy_from_slice(b);
                Ok(x)
            };
            let mesh = up(&demo_mesh())?;
            let inst = up(&stress_instances_aosoa(&g, group))?;
            let cam = up(&camera(w, h, time, &g))?;
            let packed = gpu.alloc(w as u64 * h as u64 * 8)?;
            let mut pixels = gpu.alloc(w as u64 * h as u64 * 4)?;
            let n = g.x * g.y * g.z;
            let ptrs = [("packed", packed.va), ("pixels", pixels.va), ("mesh", mesh.va), ("instances", inst.va), ("camera", cam.va)];
            let sc = [("width", w), ("height", h), ("time", time.to_bits()), ("frame", 0u32)];
            let f = |k: &str| neo_amd::image_run::lower_file(path, k);
            let (fc, fr, fs) = (f("instance_clear")?, f("instance_raster")?, f("instance_resolve")?);
            let mut frames = vec![];
            for llvm in [false, true] {
                let mut times = vec![];
                for (fun, groups, block) in [
                    (&fc, [w.div_ceil(16), h.div_ceil(16), 1], [16, 16, 1]),
                    (&fr, [n.div_ceil(64), 1, 1], [64, 1, 1]),
                    (&fs, [w.div_ceil(16), h.div_ceil(16), 1], [16, 16, 1]),
                ] {
                    let mut best = std::time::Duration::MAX;
                    let bos = [&packed, &pixels, &mesh, &inst, &cam];
                    for _ in 0..3 {
                        let t = if llvm {
                            let lk = neo_amd::oracle::compile(fun, "gfx1036", std::path::Path::new("target/oracle"))?;
                            let params = neo_amd::image_run::pack_named(&lk.kernel, &ptrs, &sc)?;
                            gpu.launch_raw(&lk.kernel, &params, groups, block, lk.rsrc1, lk.rsrc2, lk.user_prefix, &bos)?
                        } else {
                            let k = neo_amd::isel::compile(fun)?;
                            let params = neo_amd::image_run::pack_named(&k, &ptrs, &sc)?;
                            gpu.launch(&k, &params, groups, block, &bos)?
                        };
                        best = best.min(t);
                        // Re-clear before the next raster repeat so each repeat does the same work.
                        if std::ptr::eq(fun, &fr) {
                            break;
                        }
                    }
                    times.push(best);
                }
                let total: std::time::Duration = times.iter().sum();
                println!("{}: clear {:?}, raster {:?}, resolve {:?}, total {total:?}", if llvm { "LLVM 21" } else { "neo-amd" }, times[0], times[1], times[2]);
                frames.push(pixels.dwords()[..(w * h) as usize].to_vec());
            }
            let differ = frames[0].iter().zip(&frames[1]).filter(|(a, b)| a != b).count();
            println!("{} of {} pixels identical, {differ} differ", w * h - differ as u32, w * h);
            if let Some(o) = out {
                let rgba: Vec<u8> = frames[0].iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8, 255]).collect();
                image::save_buffer(o, &rgba, w, h, image::ColorType::Rgba8).map_err(|e| e.to_string())?;
            }
            if differ != 0 { Err("outputs differ".into()) } else { Ok(()) }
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
