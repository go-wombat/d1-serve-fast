use std::{env, path::PathBuf, process::Command};

fn main() {
    if env::var_os("CARGO_FEATURE_SM120").is_none() {
        return;
    }
    println!("cargo:rerun-if-changed=projections.cu");
    println!("cargo:rerun-if-env-changed=CUTLASS");
    let root = PathBuf::from(env::var_os("CUTLASS").expect("Set CUTLASS to the CUTLASS checkout"));
    println!("cargo:rerun-if-changed=text.cu");
    println!("cargo:rerun-if-changed=swiglu.cu");
    let mut sources = vec!["projections.cu"];
    if env::var_os("CARGO_FEATURE_NATIVE").is_some() {
        sources.extend(["text.cu", "nvfp4.cu"]);
        println!("cargo:rerun-if-changed=nvfp4.cu");
        println!("cargo:rerun-if-changed=vision.cu");
    }
    for source in sources {
        let obj = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join(format!("{source}.o"));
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
            .args(["-c", source, "-o"])
            .arg(&obj)
            .status()
            .expect("CUDA 13 nvcc");
        assert!(status.success(), "CUDA compilation failed");
        println!("cargo:rustc-link-arg={}", obj.display());
    }
    if env::var_os("CARGO_FEATURE_NATIVE").is_some() {
        println!("cargo:rustc-link-arg=-l:libcublas.so.13");
        println!("cargo:rustc-link-arg=-l:libcublasLt.so.13");
    }
    println!("cargo:rustc-link-arg=-l:libcudart.so.13");
    println!("cargo:rustc-link-arg=-lstdc++");
    println!("cargo:rustc-link-arg=-lc");
}
