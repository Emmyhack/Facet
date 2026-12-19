fn main() {
    println!("cargo:rerun-if-changed=src/shim.c");
    println!("cargo:rerun-if-changed=src/metal.m");
    println!("cargo:rerun-if-changed=openfx/include");
    cc::Build::new().file("src/shim.c").include("openfx/include").warnings(true).compile("facet_ofx_shim");
    // Metal buffer rendering (OpenFX 1.5) on macOS.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        cc::Build::new().file("src/metal.m").flag("-fobjc-arc").warnings(true).compile("facet_ofx_metal");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
}
