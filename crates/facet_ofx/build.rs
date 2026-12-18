fn main() {
    println!("cargo:rerun-if-changed=src/shim.c");
    println!("cargo:rerun-if-changed=openfx/include");
    cc::Build::new().file("src/shim.c").include("openfx/include").warnings(true).compile("facet_ofx_shim");
}
