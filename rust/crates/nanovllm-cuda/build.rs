use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_cuda_root() -> PathBuf {
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(val) = env::var(var) {
            let p = PathBuf::from(val);
            if p.join("include/cuda_runtime.h").exists() {
                return p;
            }
        }
    }
    if let Ok(home) = env::var("HOME") {
        let local = PathBuf::from(home).join(".local/cuda");
        if local.join("include/cuda_runtime.h").exists() {
            return local;
        }
    }
    let system = PathBuf::from("/usr/local/cuda");
    if system.join("include/cuda_runtime.h").exists() {
        return system;
    }
    panic!("CUDA toolkit not found. Set CUDA_HOME or install into ~/.local/cuda");
}

fn detect_arches() -> Vec<String> {
    if let Ok(arches) = env::var("NANOVLLM_CUDA_ARCH") {
        let parsed: Vec<String> = arches
            .split(|c| c == ',' || c == ';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();
        if !parsed.is_empty() {
            return parsed;
        }
    }
    // Fatbin covering Ampere (A100/RTX30xx via sm_80+PTX), Ada (RTX 40xx), and Hopper (H20/H100 + PTX for newer).
    vec!["80".to_string(), "89".to_string(), "90".to_string()]
}

fn find_nccl(cuda_inc: &Path, cuda_lib: &Path) -> Option<(PathBuf, PathBuf)> {
    let mut inc_candidates: Vec<PathBuf> = Vec::new();
    let mut lib_candidates: Vec<PathBuf> = Vec::new();

    if let Ok(v) = env::var("NCCL_INCLUDE_DIR") {
        inc_candidates.push(PathBuf::from(v));
    }
    if let Ok(v) = env::var("NCCL_LIB_DIR") {
        lib_candidates.push(PathBuf::from(v));
    }
    if let Ok(v) = env::var("NCCL_HOME") {
        let p = PathBuf::from(v);
        inc_candidates.push(p.join("include"));
        lib_candidates.push(p.join("lib64"));
        lib_candidates.push(p.join("lib"));
    }

    inc_candidates.push(cuda_inc.to_path_buf());
    inc_candidates.push(PathBuf::from("/usr/include"));
    inc_candidates.push(PathBuf::from("/usr/local/include"));
    inc_candidates.push(PathBuf::from("/usr/include/x86_64-linux-gnu"));
    inc_candidates.push(PathBuf::from("/usr/include/aarch64-linux-gnu"));

    lib_candidates.push(cuda_lib.to_path_buf());
    lib_candidates.push(PathBuf::from("/usr/lib/x86_64-linux-gnu"));
    lib_candidates.push(PathBuf::from("/usr/lib/aarch64-linux-gnu"));
    lib_candidates.push(PathBuf::from("/usr/lib64"));
    lib_candidates.push(PathBuf::from("/usr/lib"));
    lib_candidates.push(PathBuf::from("/usr/local/lib"));

    let nccl_inc = inc_candidates
        .into_iter()
        .find(|d| d.join("nccl.h").exists())?;
    let nccl_lib = lib_candidates
        .into_iter()
        .find(|d| d.join("libnccl.so").exists())?;
    Some((nccl_inc, nccl_lib))
}

fn compile_with_nvcc(
    cuda_root: &Path,
    csrc_dir: &Path,
    cuda_inc: &Path,
    nccl_inc: Option<&Path>,
    cu_file: &Path,
    obj_path: &Path,
    arches: &[String],
) -> bool {
    let nvcc = cuda_root.join("bin/nvcc");
    if !nvcc.exists() {
        return false;
    }
    let mut cmd = Command::new(&nvcc);
    cmd.arg("-O3")
        .arg("-std=c++17")
        .arg("-allow-unsupported-compiler")
        .arg("--compiler-options")
        .arg("-fPIC")
        .arg("-I")
        .arg(csrc_dir)
        .arg("-I")
        .arg(cuda_inc);
    if let Some(inc) = nccl_inc {
        cmd.arg("-DNANOVLLM_HAS_NCCL");
        if inc != cuda_inc {
            cmd.arg("-I").arg(inc);
        }
    }
    for a in arches {
        // Emit both SASS and PTX fallback so intermediate (e.g. sm_86) and newer (sm_100/120) GPUs can JIT.
        cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
        cmd.arg(format!("-gencode=arch=compute_{a},code=compute_{a}"));
    }
    cmd.arg("-c").arg(cu_file).arg("-o").arg(obj_path);
    cmd.status().is_ok_and(|s| s.success())
}

fn compile_with_clang(
    cuda_root: &Path,
    csrc_dir: &Path,
    cuda_inc: &Path,
    nccl_inc: Option<&Path>,
    cu_file: &Path,
    obj_path: &Path,
    arches: &[String],
) -> bool {
    let mut cmd = Command::new("clang++");
    cmd.arg("-O3")
        .arg("-std=c++17")
        .arg("-fPIC")
        .arg("-x")
        .arg("cuda")
        .arg(format!("--cuda-path={}", cuda_root.display()))
        .arg("-Wno-unknown-cuda-version")
        .arg("-I")
        .arg(csrc_dir)
        .arg("-I")
        .arg(cuda_inc);
    if let Some(inc) = nccl_inc {
        cmd.arg("-DNANOVLLM_HAS_NCCL");
        if inc != cuda_inc {
            cmd.arg("-I").arg(inc);
        }
    }
    for a in arches {
        cmd.arg(format!("--cuda-gpu-arch=sm_{a}"));
    }
    cmd.arg("-c").arg(cu_file).arg("-o").arg(obj_path);
    cmd.status().is_ok_and(|s| s.success())
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let csrc_dir = manifest_dir.join("../../csrc");
    let cu_file = csrc_dir.join("nanovllm_cuda.cu");
    let h_file = csrc_dir.join("nanovllm_cuda.h");

    println!("cargo:rerun-if-changed={}", cu_file.display());
    println!("cargo:rerun-if-changed={}", h_file.display());
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=NCCL_HOME");
    println!("cargo:rerun-if-env-changed=NCCL_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=NCCL_LIB_DIR");
    println!("cargo:rerun-if-env-changed=NANOVLLM_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=NANOVLLM_CUDA_COMPILER");

    let cuda_root = find_cuda_root();
    let cuda_inc = cuda_root.join("include");
    let cuda_lib = if cuda_root.join("lib64").exists() {
        cuda_root.join("lib64")
    } else {
        cuda_root.join("lib")
    };

    let nccl_paths = find_nccl(&cuda_inc, &cuda_lib);
    let nccl_inc_ref = nccl_paths.as_ref().map(|(inc, _)| inc.as_path());

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj_path = out_dir.join("nanovllm_cuda.o");
    let lib_path = out_dir.join("libnanovllm_cuda.a");
    let arches = detect_arches();

    let preferred = env::var("NANOVLLM_CUDA_COMPILER").unwrap_or_default();
    let compiled = if preferred == "clang++" {
        compile_with_clang(
            &cuda_root,
            &csrc_dir,
            &cuda_inc,
            nccl_inc_ref,
            &cu_file,
            &obj_path,
            &arches,
        )
    } else if preferred == "nvcc" {
        compile_with_nvcc(
            &cuda_root,
            &csrc_dir,
            &cuda_inc,
            nccl_inc_ref,
            &cu_file,
            &obj_path,
            &arches,
        )
    } else {
        compile_with_nvcc(
            &cuda_root,
            &csrc_dir,
            &cuda_inc,
            nccl_inc_ref,
            &cu_file,
            &obj_path,
            &arches,
        ) || compile_with_clang(
            &cuda_root,
            &csrc_dir,
            &cuda_inc,
            nccl_inc_ref,
            &cu_file,
            &obj_path,
            &arches,
        )
    };
    assert!(compiled, "Failed to compile CUDA backend with both nvcc and clang++");

    let ar_status = Command::new("ar")
        .args([
            "rcs",
            lib_path.to_str().unwrap(),
            obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to invoke ar");
    assert!(ar_status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=nanovllm_cuda");

    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cublas");
    if let Some((_, ref nccl_lib)) = nccl_paths {
        if nccl_lib != &cuda_lib {
            println!("cargo:rustc-link-search=native={}", nccl_lib.display());
            if let Ok(canon) = nccl_lib.canonicalize() {
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", canon.display());
            }
        }
        println!("cargo:rustc-link-lib=dylib=nccl");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");

    // Propagate CUDA lib path to downstream crates (like nanovllm-server) for binary RPATH.
    let lib_canon = Path::new(&cuda_lib)
        .canonicalize()
        .unwrap_or_else(|_| cuda_lib.clone());
    println!("cargo:cuda_lib={}", lib_canon.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_canon.display());
}
