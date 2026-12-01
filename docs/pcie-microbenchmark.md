# PCIe and GEMV microbenchmark

`benchmarks/pcie_microbench.py` tests 64 MiB pinned host-to-device and device-to-host copies and a repeated FP16 matrix-vector multiply. It warms each operation, calibrates operation counts, then records separate and simultaneous trials on dedicated CUDA streams. The buffers are checked for pinning and sample outputs are checked for correctness. Each raw trial includes CUDA event timing, transfer sizes, operation counts and event-window overlap. Rates use decimal GB/s. The result path must be new.

Run in a PyTorch environment with a compatible CUDA GPU and adequate host/GPU memory. For the pinned image used on this WSL workstation, from PowerShell in the project root:

```powershell
$image = 'lmcache/vllm-openai@sha256:70ae54404b399d30dae6b30f73c686627973bbb0a6ac3e2c07146eaded45b621'
$bind = 'type=bind,source=' + (Get-Location).Path + ',target=/workspace'
docker run --rm --user 0 --gpus all --ulimit memlock=-1 --mount $bind `
  --entrypoint python3 $image /workspace/benchmarks/pcie_microbench.py `
  --copy-mib 64 --target-seconds 0.5 --trials 3 --output /workspace/results/pcie-wsl.json
```

Each event interval can include host submission gaps or device scheduling, especially because Python threads submit the operations. The common event window is a bound on when the measured operations might overlap; it does **not** prove simultaneous DMA and GPU execution. Use Nsight Systems to establish actual overlap, and inspect all trial durations and common-window fractions before interpreting the GEMV slowdown. GEMV is an approximation of one memory-intensive decode operation, not an inference engine. Repeated reads of the same matrix and copies of the same buffers are not representative of all cache traffic. Results under WSL and a shared desktop GPU must not be generalized to bare-metal PCIe hardware. Record GPU clocks, power, temperature and other activity, and repeat under controlled conditions.

The initial WSL exploratory run is local in `results/pcie-wsl.json`. It is a functional check only, not evidence of a hardware limit or an offload performance conclusion.
