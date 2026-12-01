// On Windows this program presents through CUDA + Direct3D 12 interop (app.rs). On Linux it
// runs the same Neo kernel natively on the AMD iGPU through neo-amd and shows it with a
// plain window, no interop. Elsewhere it builds as a stub that says so.
#[cfg(windows)]
include!("app.rs");

#[cfg(target_os = "linux")]
fn main() -> anyhow::Result<()> {
    use neo_amd_window::{Options, Scene, run};
    if std::env::args().skip(1).any(|a| a == "--draw-backend" || a == "--renderer") {
        eprintln!("on Linux this demo runs the tiled instance kernel on the AMD iGPU; the hardware-raster draw backends need Windows");
    }
    run(
        Options::new("Neo 3D Quad Stress", 1280, 720),
        Scene::Instances {
            file: "examples/stress-quads/three_d_instances_tiled_aosoa32.neo".into(),
            cull: None,
            raster: "instance_raster".into(),
            grid: [256, 256, 128],
            aosoa: Some(32),
        },
    )
}

#[cfg(not(any(windows, target_os = "linux")))]
fn main() {
    eprintln!("stress-quads-3d needs Windows (CUDA + Direct3D 12) or Linux with an AMD GPU.");
    std::process::exit(1);
}
