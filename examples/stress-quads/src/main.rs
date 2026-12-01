// On Windows this program presents through CUDA + Direct3D 12 interop (app.rs). On Linux it
// runs the same Neo kernel natively on the AMD iGPU through neo-amd and shows it with a
// plain window, no interop. Elsewhere it builds as a stub that says so.
#[cfg(windows)]
include!("app.rs");

#[cfg(target_os = "linux")]
fn main() -> anyhow::Result<()> {
    use neo_amd_window::{Options, Scene, run};
    run(
        Options::new("Neo Quad Stress", 1600, 900),
        Scene::Image { file: "examples/stress-quads/million_quads.neo".into(), kernel: "image".into() },
    )
}

#[cfg(not(any(windows, target_os = "linux")))]
fn main() {
    eprintln!("stress-quads needs Windows (CUDA + Direct3D 12) or Linux with an AMD GPU.");
    std::process::exit(1);
}
