use std::{env, path::PathBuf, process::Command};

fn main() {
    if env::var_os("CARGO_FEATURE_SM120").is_none() {
        return;
    }
    println!("cargo:rerun-if-changed=projections.cu");
    println!("cargo:rerun-if-env-changed=CUTLASS");
    let root = PathBuf::from(env::var_os("CUTLASS").expect("Set CUTLASS to the CUTLASS checkout"));
    let obj = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("projections.o");
    let status = Command::new("nvcc")
        .args([
            "-std=c++17",
            "-O3",
            "-arch=sm_120a",
            "--expt-relaxed-constexpr",
            "-Xcompiler=-fPIC",
            "-I",
        ])
        .arg(root.join("include"))
        .arg("-I")
        .arg(root.join("tools/util/include"))
        .args(["-c", "projections.cu", "-o"])
        .arg(&obj)
        .status()
        .expect("CUDA 13 nvcc");
    assert!(status.success(), "CUDA compilation failed");
    println!("cargo:rustc-link-arg={}", obj.display());
    println!("cargo:rustc-link-arg=-lstdc++");
    println!("cargo:rustc-link-arg=-lc");
}
