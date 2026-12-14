//! Compiles bpf/sentinel.bpf.c with clang (CO-RE) and generates the Rust
//! skeleton. `bpf/vmlinux.h` is a BTF dump; regenerate it with
//! `bpftool btf dump file /sys/kernel/btf/vmlinux format c > bpf/vmlinux.h`.
//! CO-RE relocations make the resulting object portable across kernels that
//! expose BTF; the hooks used require Linux >= 6.9 (bpf_prog_load signature)
//! and >= 6.15 for the io_uring "allowed" hook.
use libbpf_cargo::SkeletonBuilder;
use std::env;
use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let bpf_dir = manifest.join("bpf");
    let src = bpf_dir.join("sentinel.bpf.c");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("sentinel.skel.rs");
    let arch = match env::var("CARGO_CFG_TARGET_ARCH").unwrap().as_str() {
        "x86_64" => "x86",
        "aarch64" => "arm64",
        other => panic!("unsupported target arch {other}"),
    };
    SkeletonBuilder::new()
        .source(&src)
        .clang_args([
            format!("-I{}", bpf_dir.display()),
            format!("-D__TARGET_ARCH_{arch}"),
            "-Wall".to_string(),
            "-Werror".to_string(),
        ])
        .build_and_generate(&out)
        .expect("building BPF skeleton");
    for f in ["sentinel.bpf.c", "sentinel.h", "vmlinux.h"] {
        println!("cargo:rerun-if-changed={}", bpf_dir.join(f).display());
    }
}
