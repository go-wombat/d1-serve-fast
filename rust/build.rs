use std::{env, path::PathBuf, process::Command};

fn main() {
    // D1_ARCH=sm87 builds for the Jetson Orin (ARM, CUDA 12.6): SM87 alone, CUDA 12 libraries and, in place of the
    // SM120a FP8 and NVFP4 units, stubs that fail (the engine selects INT8 there and refuses FP8 before loading).
    println!("cargo:rerun-if-env-changed=D1_ARCH");
    println!("cargo::rustc-check-cfg=cfg(d1_orin)");
    let orin = env::var("D1_ARCH").as_deref() == Ok("sm87");
    if orin {
        println!("cargo:rustc-cfg=d1_orin");
    }
    let cuda = if orin { "12" } else { "13" };
    println!("cargo:rerun-if-changed=projections.cu");
    println!("cargo:rerun-if-env-changed=CUTLASS");
    let root = PathBuf::from(env::var_os("CUTLASS").expect("Set CUTLASS to the CUTLASS checkout"));
    println!("cargo:rerun-if-changed=text.cu");
    println!("cargo:rerun-if-changed=swiglu.cu");
    let mut sources = vec![if orin { "sm120_stubs.cu" } else { "projections.cu" }];
    sources.extend(["text.cu", "int8.cu"]);
    sources.push(if orin { "bf16.cu" } else { "nvfp4.cu" });
    println!("cargo:rerun-if-changed=int8.cu");
    println!("cargo:rerun-if-changed=bf16.cu");
    println!("cargo:rerun-if-changed=sm120_stubs.cu");
    println!("cargo:rerun-if-changed=nvfp4.cu");
    println!("cargo:rerun-if-changed=vision.cu");
    println!("cargo:rerun-if-changed=audio.cu");
    println!("cargo:rerun-if-env-changed=D1_FROST_DIR");
    println!("cargo:rerun-if-changed=attention.cuh");
    let frost = env::var_os("D1_FROST_DIR").filter(|_| !orin).map(PathBuf::from);
    if let Some(dir) = &frost {
        for file in ["frost.o", "vision_frost.o", "shim.o"] {
            let path = dir.join(file);
            println!("cargo:rerun-if-changed={}", path.display());
            println!("cargo:rustc-link-arg={}", path.display());
        }
        for header in ["frost.h", "vision_frost.h"] {
            println!("cargo:rerun-if-changed={}", dir.join(header).display());
        }
    }
    for source in sources {
        let obj = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join(format!("{source}.o"));
        // Portable kernels cover SM80+. The desktop CUTLASS paths run on SM120.
        let mut nvcc = Command::new("nvcc");
        if let Some(dir) = &frost {
            nvcc.arg("-DD1_FROST").arg("-I").arg(dir);
        }
        if orin {
            nvcc.arg("-arch=sm_87");
        } else if source == "text.cu" || source == "int8.cu" {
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
            .expect("nvcc");
        assert!(status.success(), "CUDA compilation failed");
        println!("cargo:rustc-link-arg={}", obj.display());
    }
    println!("cargo:rustc-link-arg=-l:libcublas.so.{cuda}");
    println!("cargo:rustc-link-arg=-l:libcublasLt.so.{cuda}");
    println!("cargo:rustc-link-arg=-l:libcudart.so.{cuda}");
    println!("cargo:rustc-link-arg=-lstdc++");
    println!("cargo:rustc-link-arg=-lc");
}
