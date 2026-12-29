use std::env;
use std::process::Command;

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let out = Command::new("clang")
            .arg("-print-resource-dir")
            .output()
            .expect("clang topilmadi");
        let dir = String::from_utf8(out.stdout).expect("clang chiqishi UTF-8 emas");
        println!("cargo:rustc-link-search=native={}/lib/darwin", dir.trim());
        println!("cargo:rustc-link-lib=static=clang_rt.osx");
    }
    tauri_build::build()
}
