fn main() {
    println!("cargo:rerun-if-changed=csrc/qnn_ocr.c");
    println!("cargo:rerun-if-changed=csrc/ort");
    if cfg!(unix) {
        cc::Build::new()
            .file("csrc/qnn_ocr.c")
            .include("csrc/ort")
            .warnings(false)
            .compile("msqnn_ocr");
        if cfg!(target_os = "linux") {
            println!("cargo:rustc-link-lib=dl");
        }
    }
}
