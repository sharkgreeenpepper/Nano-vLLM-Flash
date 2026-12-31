fn main() {
    if let Ok(cuda_lib) = std::env::var("DEP_NANOVLLM_CUDA_CUDA_LIB") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{cuda_lib}");
    }
}
