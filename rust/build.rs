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
        sources.extend(["text.cu", "nvfp4.cu", "vision_int8.cu"]);
        println!("cargo:rerun-if-changed=nvfp4.cu");
        println!("cargo:rerun-if-changed=vision.cu");
        println!("cargo:rerun-if-changed=vision_int8.cu");
        println!("cargo:rerun-if-changed=audio.cu");
    }
    for source in sources {
        let obj = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join(format!("{source}.o"));
        // Portable kernels cover SM80+. The desktop CUTLASS paths run on SM120.
        let mut nvcc = Command::new("nvcc");
        if source == "text.cu" {
            for sm in ["80", "89", "90", "100", "120"] {
                nvcc.arg(format!("-gencode=arch=compute_{sm},code=sm_{sm}"));
            }
            nvcc.arg("-gencode=arch=compute_80,code=compute_80");
        } else {
            nvcc.arg("-arch=sm_120a");
        }
        let status = nvcc
            .args([
                "-std=c++17",
                "-O3",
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
