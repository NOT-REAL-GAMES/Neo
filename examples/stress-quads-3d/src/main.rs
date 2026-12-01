// This program presents through Direct3D 12, so it only runs on Windows. Elsewhere it builds
// as a stub that says so, which keeps `cargo build` at the workspace root working on Linux.
#[cfg(windows)]
include!("app.rs");

#[cfg(not(windows))]
fn main() {
    eprintln!("stress-quads-3d needs Windows: it presents through Direct3D 12.");
    std::process::exit(1);
}
