# Auto-imported by Python at startup when this dir is on PYTHONPATH. Lets the TRELLIS.2
# o_voxel / flex_gemm stack IMPORT on GPU-less CPU nodes (m7i) so the dual_grid + voxelize_pbr
# CPU C++ kernels can run there. flex_gemm is a GPU library pulled in transitively by
# o_voxel.postprocess; at import it (1) eagerly inits a Triton GPU driver and (2) probes the GPU
# (name/capability/properties) to pick per-device autotune configs. None of those Triton kernels
# are EXECUTED on the CPU voxelize path — they only need to import. We stub the probes so import
# succeeds. Guarded by "no GPU present" so this is a strict no-op on GPU nodes.
import os as _os
if _os.environ.get("CPU_SHIM_DISABLE") != "1":
    try:
        import torch as _torch
        _no_gpu = not _torch.cuda.is_available()
    except Exception:
        _no_gpu = True
    if _no_gpu:
        # (1) Triton driver: install a dummy active driver so the autotuner's import-time
        #     driver.active.get_benchmarker() does not raise "0 active drivers".
        try:
            import triton.runtime.driver as _d   # NOTE: this name resolves to the DriverConfig singleton
            class _StubDriver:
                def get_benchmarker(self):
                    def _b(*a, **k):
                        raise RuntimeError("Triton GPU kernel executed on a CPU-only node")
                    return _b
                def __getattr__(self, n):
                    raise RuntimeError("Triton GPU driver attr %r on a CPU-only node" % n)
            _d.set_active(_StubDriver())
        except Exception:
            pass
        # (2) torch.cuda device probes: report an H100 so flex_gemm's per-device autotune config
        #     lookup (substring-matches 'H100'/'A100') succeeds. Never executed on the CPU path.
        try:
            import torch as _torch
            class _FakeProps:
                name = "NVIDIA H100"
                multi_processor_count = 132
                major, minor = 9, 0
                total_memory = 80 * 1024**3
            def _wrap(orig, fb):
                def _f(*a, **k):
                    try:
                        return orig(*a, **k)
                    except Exception:
                        return fb() if callable(fb) else fb
                return _f
            _torch.cuda.get_device_name = _wrap(_torch.cuda.get_device_name, "NVIDIA H100")
            _torch.cuda.get_device_capability = _wrap(_torch.cuda.get_device_capability, (9, 0))
            _torch.cuda.get_device_properties = _wrap(_torch.cuda.get_device_properties, _FakeProps)
        except Exception:
            pass
