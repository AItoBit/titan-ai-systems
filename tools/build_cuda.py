"""Use NVIDIA's runtime compiler and assembler without initializing a CUDA driver."""

import ctypes as C
import importlib.util
import subprocess
import sys
from pathlib import Path


def package(name):
    return Path(
        next(
            iter(importlib.util.find_spec("nvidia." + name).submodule_search_locations)
        )
    )


def build(sm):
    nvrtc = package("cuda_nvrtc")
    cc = package("cuda_nvcc")
    lib = C.CDLL(str(nvrtc / "lib/libnvrtc.so.12"))
    src = Path("cuda/kernels.cu").read_bytes()
    options = ["--std=c++17", f"--gpu-architecture=compute_{sm}"]
    for folder in (package("cuda_runtime"), cc, package("cuda_cccl")):
        options.append("-I" + str(folder / "include"))
    args = (C.c_char_p * len(options))(*(s.encode() for s in options))
    prog = C.c_void_p()

    def check(code):
        if code:
            raise RuntimeError(f"NVRTC error {code}")

    def output(get):
        size = C.c_size_t()
        check(getattr(lib, "nvrtcGet" + get + "Size")(prog, C.byref(size)))
        buf = C.create_string_buffer(size.value)
        check(getattr(lib, "nvrtcGet" + get)(prog, buf))
        return buf.value

    check(lib.nvrtcCreateProgram(C.byref(prog), src, b"kernels.cu", 0, None, None))
    try:
        status = lib.nvrtcCompileProgram(prog, len(options), args)
        if status:
            raise RuntimeError(output("ProgramLog").decode())
        ptx = output("PTX")
    finally:
        lib.nvrtcDestroyProgram(C.byref(prog))
    target = Path(f"build/kernels_sm{sm}")
    target.parent.mkdir(exist_ok=True)
    target.with_suffix(".ptx").write_bytes(ptx)
    subprocess.run(
        [
            cc / "bin/ptxas",
            "-v",
            f"-arch=sm_{sm}",
            target.with_suffix(".ptx"),
            "-o",
            target.with_suffix(".cubin"),
        ],
        check=True,
    )
    if b"mma.sync" not in ptx:
        raise RuntimeError("missing tensor core operation")
    return target


if __name__ == "__main__":
    build(int(sys.argv[1]) if len(sys.argv) > 1 else 80)
