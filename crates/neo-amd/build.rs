fn main() {
    println!("cargo:rustc-link-lib=drm_amdgpu");
    println!("cargo:rustc-link-lib=drm");
}
