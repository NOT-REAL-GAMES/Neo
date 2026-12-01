//! Neo demos on the AMD iGPU without interop: each frame neo-amd's native code runs on the
//! GPU through amdgpu, writes pixels into a GPU buffer in system memory, and the CPU copies
//! them into a softbuffer window. Linux only (amdgpu); the Windows demos keep their
//! CUDA + Direct3D 12 path.
#![cfg(target_os = "linux")]

use anyhow::{Context, Result, anyhow};
use neo_amd::hw::amdgpu::Buffer;
use neo_amd::kernel::{Gpu, Kernel};
use neo_amd::stress::{self, Grid};
use neo_lang::ir::Ty;
use std::num::NonZeroU32;
use std::rc::Rc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

/// What a demo draws.
#[derive(Clone, Debug)]
pub enum Scene {
    /// An image kernel `(pixels, width, height, time, frame)`.
    Image { file: String, kernel: String },
    /// The 3D instance-grid stress scene: an optional per-tile cull kernel, then the raster
    /// kernel, over the stress-quads mesh, an instance grid and live-window's orbit camera.
    Instances {
        file: String,
        cull: Option<String>,
        raster: String,
        grid: [u32; 3],
        /// AoSoA group size (32 or 64), or plain AoS.
        aosoa: Option<u32>,
    },
}

#[derive(Clone, Debug)]
pub struct Options {
    pub title: String,
    pub width: u32,
    pub height: u32,
    /// Stop after this many frames (and print the average frame time).
    pub frames: Option<u64>,
}

impl Options {
    pub fn new(title: &str, width: u32, height: u32) -> Self {
        let frames = std::env::var("NEO_FRAMES").ok().and_then(|v| v.parse().ok());
        Options { title: title.into(), width, height, frames }
    }
}

fn compile(file: &str, kernel: &str) -> Result<Kernel> {
    neo_amd::image_run::compile_file(file, kernel).map_err(|e| anyhow!(e))
}

/// GPU state that lives as long as the program (the device is leaked so buffers can borrow it).
struct Renderer {
    gpu: &'static Gpu,
    scene: Scene,
    kernels: Vec<Kernel>,
    mesh: Option<Buffer<'static>>,
    instances: Option<Buffer<'static>>,
    camera: Option<Buffer<'static>>,
    cull: Option<Buffer<'static>>,
    pixels: Option<Buffer<'static>>,
    size: (u32, u32),
    grid: Grid,
    start: Instant,
    frame: u32,
    gpu_time: Duration,
}

fn upload(gpu: &'static Gpu, bytes: &[u8]) -> Result<Buffer<'static>> {
    let mut b = gpu.alloc(bytes.len() as u64).map_err(|e| anyhow!(e))?;
    b.bytes()[..bytes.len()].copy_from_slice(bytes);
    Ok(b)
}

impl Renderer {
    fn new(scene: Scene) -> Result<Self> {
        let gpu: &'static Gpu = Box::leak(Box::new(Gpu::open_igpu().map_err(|e| anyhow!(e))?));
        let mut r = Renderer {
            gpu,
            scene: scene.clone(),
            kernels: vec![],
            mesh: None,
            instances: None,
            camera: None,
            cull: None,
            pixels: None,
            size: (0, 0),
            grid: Grid { x: 1, y: 1, z: 1 },
            start: Instant::now(),
            frame: 0,
            gpu_time: Duration::ZERO,
        };
        match &scene {
            Scene::Image { file, kernel } => r.kernels.push(compile(file, kernel)?),
            Scene::Instances { file, cull, raster, grid, aosoa } => {
                if let Some(c) = cull {
                    r.kernels.push(compile(file, c)?);
                }
                r.kernels.push(compile(file, raster)?);
                r.grid = Grid { x: grid[0], y: grid[1], z: grid[2] };
                let inst = match aosoa {
                    Some(g) => stress::stress_instances_aosoa(&r.grid, *g),
                    None => stress::stress_instances(&r.grid),
                };
                r.mesh = Some(upload(gpu, &stress::demo_mesh())?);
                r.instances = Some(upload(gpu, &inst)?);
                r.camera = Some(upload(gpu, &stress::camera(16, 16, 0.0, &r.grid))?);
            }
        }
        Ok(r)
    }

    fn resize(&mut self, w: u32, h: u32) -> Result<()> {
        if self.size == (w, h) {
            return Ok(());
        }
        self.size = (w, h);
        self.pixels = Some(self.gpu.alloc(w as u64 * h as u64 * 4).map_err(|e| anyhow!(e))?);
        if matches!(self.scene, Scene::Instances { cull: Some(_), .. }) {
            let tiles = w.div_ceil(8) as u64 * h.div_ceil(8) as u64;
            self.cull = Some(self.gpu.alloc(tiles * 16).map_err(|e| anyhow!(e))?);
        }
        Ok(())
    }

    /// Packs a kernel's parameters by name: pointers to the scene buffers, then the scalars.
    fn params(&self, k: &Kernel, time: f32) -> Result<Vec<u8>> {
        let (w, h) = self.size;
        let mut out = vec![0u8; k.params_bytes as usize];
        for p in &k.params {
            let va = |b: &Option<Buffer>| b.as_ref().map(|b| b.va).ok_or_else(|| anyhow!("no buffer for `{}`", p.name));
            let bytes = match (p.name.as_str(), &p.ty) {
                ("pixels", Ty::Ptr(..)) => va(&self.pixels)?.to_le_bytes().to_vec(),
                ("mesh", Ty::Ptr(..)) => va(&self.mesh)?.to_le_bytes().to_vec(),
                ("instances", Ty::Ptr(..)) => va(&self.instances)?.to_le_bytes().to_vec(),
                ("camera", Ty::Ptr(..)) => va(&self.camera)?.to_le_bytes().to_vec(),
                ("cull", Ty::Ptr(..)) => va(&self.cull)?.to_le_bytes().to_vec(),
                ("width", _) => w.to_le_bytes().to_vec(),
                ("height", _) => h.to_le_bytes().to_vec(),
                ("time", Ty::F32) => time.to_le_bytes().to_vec(),
                ("frame", _) => self.frame.to_le_bytes().to_vec(),
                (n, t) => return Err(anyhow!("the AMD demo runner has no value for parameter `{n}: {t}`")),
            };
            out[p.offset as usize..p.offset as usize + bytes.len()].copy_from_slice(&bytes);
        }
        Ok(out)
    }

    /// Saves the last frame as a PNG (NEO_SAVE_FRAME, with NEO_FRAMES).
    fn save(&mut self, path: &str) -> Result<()> {
        let (w, h) = self.size;
        let px = self.pixels.as_mut().ok_or_else(|| anyhow!("no frame yet"))?;
        let rgba: Vec<u8> = px.dwords()[..(w * h) as usize]
            .iter()
            .flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8, 255])
            .collect();
        image::save_buffer(path, &rgba, w, h, image::ColorType::Rgba8)?;
        Ok(())
    }

    /// Renders one frame into the pixel buffer.
    fn render(&mut self) -> Result<()> {
        let (w, h) = self.size;
        let time = self.start.elapsed().as_secs_f32();
        if let Some(cam) = self.camera.as_mut() {
            let c = stress::camera(w, h, time, &self.grid);
            cam.bytes()[..c.len()].copy_from_slice(&c);
        }
        let mut bos: Vec<&Buffer> = vec![];
        for b in [&self.pixels, &self.mesh, &self.instances, &self.camera, &self.cull].into_iter().flatten() {
            bos.push(b);
        }
        for (i, k) in self.kernels.iter().enumerate() {
            let cull_pass = i == 0 && self.kernels.len() == 2;
            let (gw, gh) = if cull_pass { (w.div_ceil(8), h.div_ceil(8)) } else { (w, h) };
            let params = self.params(k, time)?;
            let t = self
                .gpu
                .launch(k, &params, [gw.div_ceil(16), gh.div_ceil(16), 1], [16, 16, 1], &bos)
                .map_err(|e| anyhow!(e))?;
            self.gpu_time += t;
        }
        self.frame += 1;
        Ok(())
    }
}

struct App {
    opts: Options,
    renderer: Renderer,
    window: Option<Rc<Window>>,
    surface: Option<softbuffer::Surface<Rc<Window>, Rc<Window>>>,
    error: Option<anyhow::Error>,
    frames: u64,
    window_start: Instant,
    window_frames: u64,
    total_start: Instant,
}

impl App {
    fn frame(&mut self) -> Result<()> {
        let (Some(window), Some(surface)) = (self.window.as_ref(), self.surface.as_mut()) else {
            return Ok(());
        };
        let size = window.inner_size();
        let (w, h) = (size.width.max(1), size.height.max(1));
        surface
            .resize(NonZeroU32::new(w).unwrap(), NonZeroU32::new(h).unwrap())
            .map_err(|e| anyhow!("{e}"))?;
        self.renderer.resize(w, h)?;
        self.renderer.render()?;
        let mut buf = surface.buffer_mut().map_err(|e| anyhow!("{e}"))?;
        let px = self.renderer.pixels.as_mut().unwrap();
        let src = &px.dwords()[..(w * h) as usize];
        // Kernels write 0xAARRGGBB words; softbuffer wants 0x00RRGGBB.
        for (d, s) in buf.iter_mut().zip(src) {
            *d = s & 0x00FF_FFFF;
        }
        buf.present().map_err(|e| anyhow!("{e}"))?;
        self.frames += 1;
        self.window_frames += 1;
        let dt = self.window_start.elapsed();
        if dt >= Duration::from_secs(1) {
            let fps = self.window_frames as f64 / dt.as_secs_f64();
            let gpu = self.renderer.gpu_time.as_secs_f64() * 1000.0 / self.window_frames as f64;
            window.set_title(&format!("{} (AMD iGPU, neo-amd) {fps:.1} fps, GPU {gpu:.1} ms", self.opts.title));
            self.window_start = Instant::now();
            self.window_frames = 0;
            self.renderer.gpu_time = Duration::ZERO;
        }
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(format!("{} (AMD iGPU, neo-amd)", self.opts.title))
            .with_inner_size(PhysicalSize::new(self.opts.width, self.opts.height));
        let r = (|| -> Result<()> {
            let window = Rc::new(el.create_window(attrs)?);
            let ctx = softbuffer::Context::new(window.clone()).map_err(|e| anyhow!("{e}"))?;
            self.surface = Some(softbuffer::Surface::new(&ctx, window.clone()).map_err(|e| anyhow!("{e}"))?);
            window.request_redraw();
            self.window = Some(window);
            Ok(())
        })();
        if let Err(e) = r {
            self.error = Some(e);
            el.exit();
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.frame() {
                    self.error = Some(e);
                    el.exit();
                    return;
                }
                if self.opts.frames.is_some_and(|n| self.frames >= n) {
                    let t = self.total_start.elapsed();
                    if let Ok(path) = std::env::var("NEO_SAVE_FRAME") {
                        if let Err(e) = self.renderer.save(&path) {
                            eprintln!("saving {path}: {e}");
                        }
                    }
                    println!(
                        "{} frames in {:.2?}: {:.1} fps",
                        self.frames,
                        t,
                        self.frames as f64 / t.as_secs_f64()
                    );
                    el.exit();
                    return;
                }
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            _ => {}
        }
    }
}

/// Opens a window and draws `scene` on the AMD iGPU until it is closed.
pub fn run(opts: Options, scene: Scene) -> Result<()> {
    let renderer = Renderer::new(scene).context("setting up the AMD iGPU")?;
    let el = EventLoop::new()?;
    let mut app = App {
        opts,
        renderer,
        window: None,
        surface: None,
        error: None,
        frames: 0,
        window_start: Instant::now(),
        window_frames: 0,
        total_start: Instant::now(),
    };
    el.run_app(&mut app)?;
    match app.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}
