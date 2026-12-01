// On Windows this program presents through CUDA + Direct3D 12 interop (app.rs). On Linux it
// runs the same Neo kernel natively on the AMD iGPU through neo-amd and shows it with a
// plain window, no interop. Elsewhere it builds as a stub that says so.
#[cfg(windows)]
include!("app.rs");

#[cfg(target_os = "linux")]
fn main() -> anyhow::Result<()> {
    use neo_amd_window::{Options, Scene, run};
    run(
        Options::new("Neo Friendly Demo", 1280, 720),
        Scene::Instances {
            file: "examples/stress-quads/three_d_instances.neo".into(),
            cull: Some("instance_cull".into()),
            raster: "instance_raster".into(),
            grid: [128, 128, 64],
            aosoa: Some(32),
        },
    )
}

#[cfg(not(any(windows, target_os = "linux")))]
fn main() {
    eprintln!("friendly-demo needs Windows (CUDA + Direct3D 12) or Linux with an AMD GPU.");
    std::process::exit(1);
}
