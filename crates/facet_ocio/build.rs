//! Compile the OpenColorIO shim (C++) against the installed library.

fn main() {
    println!("cargo:rerun-if-changed=src/ocio_shim.cpp");
    let lib = pkg_config::Config::new()
        .atleast_version("2.1")
        .cargo_metadata(false)
        .probe("OpenColorIO")
        .expect("OpenColorIO not found: install it (brew install opencolorio / apt install libopencolorio-dev)");
    let mut build = cc::Build::new();
    build.cpp(true).std("c++17").file("src/ocio_shim.cpp").warnings(false);
    for p in &lib.include_paths {
        build.include(p);
    }
    build.compile("facet_ocio_shim");
    for p in &lib.link_paths {
        println!("cargo:rustc-link-search=native={}", p.display());
    }
    for l in &lib.libs {
        println!("cargo:rustc-link-lib={l}");
    }
}
