//! Compile the LibRaw shim against the installed LibRaw (thread safe build).

fn main() {
    println!("cargo:rerun-if-changed=src/raw_shim.c");
    let lib =
        pkg_config::Config::new().atleast_version("0.21").cargo_metadata(false).probe("libraw_r").expect("LibRaw (libraw_r) not found: install it (brew install libraw / apt install libraw-dev)");
    let mut build = cc::Build::new();
    build.file("src/raw_shim.c");
    for p in &lib.include_paths {
        build.include(p);
    }
    build.warnings(false).compile("facet_raw_shim");
    for p in &lib.link_paths {
        println!("cargo:rustc-link-search=native={}", p.display());
    }
    // LibRaw's .pc names GNU's C++ runtime; macOS ships libc++.
    let macos = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos");
    for l in &lib.libs {
        let l = if macos && l == "stdc++" { "c++" } else { l.as_str() };
        println!("cargo:rustc-link-lib={l}");
    }
}
