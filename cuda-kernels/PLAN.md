# CUDA Phase 1 Study Plan

Started Oct 22, 2026. Tick boxes as you finish (`- [ ]` → `- [x]`), log each week below, and commit this file with your code.

## Progress log

Update once a week (about two minutes). Newest week at the top.

| Week | Finished | Key results | Slipped / notes |
| --- | --- | --- | --- |
| 1 | in progress | axpy/add: 804 GB/s median (84% of 960 GB/s peak) on RTX 6000 Ada; transpose v1 written | ncu locked on university server; profiling moves to AWS |
| Setup | Oct 2026 | Peaks verified with `specs`: 960 GB/s, 91.1 TFLOPS, ridge 95 FLOP/byte, 96 MB L2 | AWS account set up; quota and budget pending? |

## Hardware baseline

| | RTX 6000 Ada (university server) | L4 (AWS g6.xlarge) |
| --- | --- | --- |
| Peak DRAM bandwidth | 960 GB/s | ~300 GB/s (verify with `specs`) |
| Peak FP32 | 91.1 TFLOPS | ~30 TFLOPS (verify with `specs`) |
| Ridge point | 95 FLOP/byte | (compute) |
| L2 cache | 96 MB | (verify) |
| Measured streaming bandwidth | 804 GB/s (84%) | |

## Overview

In 8 weeks you will write four classic kernels from scratch, profile each one against hardware peak, and publish a GitHub repo with write-ups. The plan assumes 10–12 hours a week: roughly 3 hours of reading and 7–9 hours of coding and profiling.

The arc is deliberate. Reduction and scan teach the memory hierarchy and synchronization. SGEMM teaches data reuse and the roofline. Softmax and FlashAttention combine both into fusion, the skill ML-infrastructure teams hire for.

**Setup checklist (do this before Week 1)**

- [x] Get an NVIDIA GPU: a local RTX 30/40/50-series card, or a cloud instance (Lambda, RunPod, vast.ai). Ampere or newer keeps later tensor-core work possible. *(University server, 8× RTX 6000 Ada.)*
- [x] Install the CUDA Toolkit, and confirm `nvcc --version` and `nvidia-smi` work.
- [ ] Confirm Nsight Compute (`ncu`) and Nsight Systems (`nsys`) run on your machine. On cloud VMs, profiler permissions are the most common blocker. *(nsys works on the server; ncu needs AWS.)*
- [x] Look up your GPU's peak memory bandwidth (GB/s) and peak FP32 throughput (TFLOPS). Every result in this plan gets compared against these two numbers.
- [x] Create one repo with a CMake build, a shared benchmarking harness (CUDA events, warmup runs, median of N), and a CPU reference for correctness checks.
- [ ] Learn enough C++ for the job: RAII wrappers for `cudaMalloc`/`cudaFree`, templates on block size, and a `CUDA_CHECK` error macro.
    - [ ] Write `CUDA_CHECK` from scratch; break a launch (2048 threads) and an out-of-bounds write on purpose.
    - [ ] Write `DeviceBuffer<T>` from scratch; test why copy is deleted and move is defined.
    - [ ] Write `benchmark()` from memory; compare with `bench.cuh`.
    - [ ] Templates on block size: do this in Week 2 (reduction v6).

**Compute workflow: university server + weekly AWS profiling**

All writing, testing, and timing happens on the university server's RTX 6000 Ada GPUs. Nsight Compute (`ncu`) is locked there, so profiling happens in one 2–3 hour AWS session per week, about $20–25 over the whole plan.

*One-time setup*

- [ ] AWS: create an IAM user with MFA, and use us-east-1.
- [ ] AWS: request the quota "Running On-Demand G and VT instances" = 8.
- [ ] AWS: set a $30 monthly budget with alerts at 50% and 100%.
- [ ] AWS: launch a `g6.xlarge` (1× L4) from the "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)", with shutdown behavior set to Stop.
- [ ] AWS: install the idle-shutdown script and a CloudWatch alarm (CPU below 5% for 1 hour → Stop). Test that the instance stops by itself.
- [ ] Both machines: add SSH config entries and connect from VS Code Remote-SSH.
- [ ] Both machines: clone the same GitHub repo.

*Daily, on the university server*

- Run `nvidia-smi`, pick an idle GPU, and pin to it with `CUDA_VISIBLE_DEVICES=<id>`. Never benchmark on a busy card.
- Check correctness against the CPU reference and with `compute-sanitizer`.
- Time with the CUDA-events harness and record GB/s or GFLOPS.
- Use `nsys profile --stats=true` for timelines, `nvcc -Xptxas -v` for registers, shared memory, and spills, and `cuobjdump -sass` to read the generated instructions.
- Add each kernel version you want profiled to a `TO_PROFILE.md` list, then `git push`.

*Weekly profiling session, on AWS*

1. Start the instance and update its IP in your SSH config.
2. `git pull`, then build with `-lineinfo` so profiles map back to your source lines.
3. Profile each kernel on the list: `sudo $(which ncu) --set full --import-source yes -o reports/<kernel>_v<N> ./<binary>`
4. Download the `reports/` folder, then stop the instance.
5. Study the reports in the Nsight Compute desktop app, and write the findings into that project's write-up.

*Comparing across machines*

Always compare a kernel against the peak of the machine it ran on. The RTX 6000 Ada has about 960 GB/s of memory bandwidth and 91 TFLOPS FP32; the L4 has about 300 GB/s and 30 TFLOPS FP32. Both are Ada (`sm_89`), so bottlenecks found on the L4 (bank conflicts, uncoalesced loads, stall reasons) apply to the RTX 6000 Ada, but absolute times do not.

## Weeks 1–2: Fundamentals and parallel reduction

The goal is a sum reduction that reaches 80% or more of peak memory bandwidth on 2^26 floats.

**Concepts to master:** the thread/block/grid hierarchy, warps and SIMT execution, the memory hierarchy (registers, shared, L1/L2, global), coalescing, occupancy, warp divergence, shared-memory bank conflicts, `__syncthreads`, and warp shuffles.

**Week 1: warm-up kernels**

- [ ] Read PMPP chapters 1–6 (hierarchy, memory, performance considerations).
- [ ] Write vector add, SAXPY, and a matrix transpose. Make the transpose go from naive to shared-memory tiled to padded (no bank conflicts).
    - [x] Vector add / SAXPY: 804 GB/s (84% of peak).
    - [ ] Transpose naive: ___ GB/s
    - [ ] Transpose shared-memory tiled: ___ GB/s
    - [ ] Transpose padded: ___ GB/s
- [ ] Measure each kernel's effective bandwidth (bytes moved ÷ time) against your GPU's peak.
- [ ] Run your first `ncu` profile. Find memory throughput, achieved occupancy, and the warp-stall reasons.

**Week 2: reduction, seven versions**

1. Interleaved addressing with a divergent branch
2. Interleaved addressing without divergence (strided index)
3. Sequential addressing (no bank conflicts)
4. First add during the global load (half the idle threads)
5. Unrolled last warp
6. Fully unrolled with a templated block size
7. Warp shuffles (`__shfl_down_sync`) plus a grid-stride loop, then compare against CUB's `DeviceReduce`

- [ ] Implement all seven versions and verify each against the CPU reference.
- [ ] Build a table of version, time, GB/s, % of peak, and the one sentence explaining each jump.
- [ ] Stretch: a single-pass reduction using atomics or a last-block-finishes pattern.

**Check yourself:** can you explain why version 3 beats version 2 by naming the hardware mechanism, not just "it's faster"?

## Week 3: Prefix scan, stream compaction, radix sort

The goal is a multi-block exclusive scan on arbitrary-length arrays, used to build compaction and a radix sort. Scan is the building block behind most irregular GPU algorithms, including sparse formats, histograms, and work queues.

- [ ] Read PMPP's chapter on prefix sum (scan) and GPU Gems 3, chapter 39.
- [ ] Write a single-block Hillis–Steele scan, then a Blelloch (work-efficient) scan. Compare their work, step counts, and measured time.
- [ ] Remove bank conflicts in Blelloch with padding.
- [ ] Extend it to arbitrary length: scan blocks, scan the block sums, then add the sums back.
- [ ] Optional: a warp-shuffle scan, and a look at how CUB's decoupled look-back gets a single pass.
- [ ] Build stream compaction (keep elements matching a predicate) as predicate, scan, then scatter.
- [ ] Build an LSD radix sort on 32-bit keys from your scan, then benchmark it against `thrust::sort`.

**Check yourself:** why is the work-efficient scan sometimes *slower* than Hillis–Steele for small inputs?

## Weeks 4–6: SGEMM ladder to near-cuBLAS

The goal is FP32 SGEMM at 4096×4096 reaching 80–90% of cuBLAS, with a roofline plot and a one-line explanation per step. This is the project interviewers ask about most, so it gets three weeks.

**Before coding:** compute the arithmetic intensity of naive GEMM vs. a tiled GEMM with tile size T. Then work out where each sits on your GPU's roofline. Your optimization background makes this the natural lens: every step below raises intensity or removes a stall.

**Week 4: from naive to shared-memory tiling**

1. Naive kernel (one thread per output element)
2. Global-memory coalescing (fix the thread-to-index mapping)
3. Shared-memory cache blocking

- [ ] Read Simon Boehm's CUDA matmul blog post end to end before starting; then close it and write your own.
- [ ] Benchmark versions 1–3 against `cublasSgemm`, and check correctness with a relative-error tolerance.

**Week 5: register blocking**

4. 1D block tiling (each thread computes a column of outputs)
5. 2D block tiling (each thread computes a small tile, e.g. 8×8)
6. Vectorized loads (`float4`) and transposing A in shared memory

- [ ] Use `ncu` source view to confirm loads are 128-bit and to find shared-memory bank conflicts.
- [ ] Track registers per thread and occupancy. Note where higher register use beats higher occupancy.

**Week 6: the last 20%**

7. Autotune the tile parameters (BM, BN, BK, TM, TN) with a small search script
8. Warp tiling (an explicit warp-level tile layer)
9. Double buffering (overlap the next tile's load with this tile's compute)

- [ ] Plot GFLOPS per version as a bar chart with cuBLAS as a reference line.
- [ ] Plot every version on a roofline.
- [ ] Optional: read the PTX/SASS (`cuobjdump -sass`) for your best kernel and find the FFMA inner loop.

**Check yourself:** for your final kernel, is it compute-bound or memory-bound, and which `ncu` metric proves it?

## Weeks 7–8: Fused softmax, layernorm, and FlashAttention

The goal is a FlashAttention forward kernel that is correct against a PyTorch reference and beats your own unfused attention (GEMM, softmax, GEMM) in both memory use and speed at long sequence lengths.

**Week 7: fusion and online algorithms**

- [ ] Write row-wise softmax three ways: naive three-pass, then one block per row with shared-memory reductions, then one warp per row with shuffles.
- [ ] Derive the online softmax recurrence (running max and running sum, rescaled as you go) on paper before coding it.
- [ ] Implement a single-pass online softmax and measure the bandwidth saved.
- [ ] Write a fused layernorm (mean and variance in one pass using Welford's algorithm).
- [ ] Expose your kernels to Python with a PyTorch C++ extension (`torch.utils.cpp_extension.load_inline`), and test against `torch.softmax` and `torch.nn.functional.layer_norm`.

**Week 8: FlashAttention forward**

- [ ] Read the FlashAttention paper (Dao et al., 2022), focusing on Algorithm 1 and the IO-complexity argument.
- [ ] Implement the forward pass in FP32 with fixed head dimension 64: tile Q, K, and V into shared memory, and keep the running max, sum, and output in registers.
- [ ] Compare against the naive version and against `torch.nn.functional.scaled_dot_product_attention` at sequence lengths 512–8192.
- [ ] Plot runtime and peak memory against sequence length.
- [ ] Optional: add causal masking, or switch to FP16 inputs with FP32 accumulation.

**Check yourself:** why does FlashAttention do *more* FLOPs than standard attention yet run faster?

## Profiling habit, write-ups, and exit criteria

Every kernel goes through the same five-step loop. This habit, more than any single kernel, is what hiring managers look for.

1. Write a correct version and check it against the reference.
2. Benchmark it (warmup, then the median of 20 or more runs) and compute GB/s or GFLOPS.
3. Compare against hardware peak and the library baseline (CUB, cuBLAS, PyTorch).
4. Profile with `ncu`, and name the limiter: memory bandwidth, latency, compute, or occupancy.
5. Change one thing, then repeat.

**Write-up template (one per project, in the repo README)**

- Problem and why it matters
- Hardware and peak numbers
- Table of versions: change made, time, throughput, % of peak or library
- Roofline or bar chart
- Two or three `ncu` findings that explained the big jumps
- What you would try next

**Exit criteria for Phase 1**

- [ ] Reduction reaches 80% or more of peak bandwidth.
- [ ] Scan, compaction, and radix sort are correct on arbitrary sizes, with timings against Thrust/CUB.
- [ ] SGEMM reaches 80% or more of cuBLAS at 4096×4096.
- [ ] FlashAttention forward is correct and beats unfused attention at long sequence lengths.
- [ ] The repo has four write-ups and a top-level README.
- [ ] You can whiteboard coalescing, bank conflicts, occupancy, and the roofline without notes.

If a week overruns, cut the optional items first. Never cut the write-ups.

## Resources by week

| Weeks | Primary | Supplementary |
| --- | --- | --- |
| Throughout | *Programming Massively Parallel Processors*, 4th ed. (Hwu, Kirk & El Hajj) | CUDA C++ Programming Guide; CUDA C++ Best Practices Guide; GPU MODE lectures and Discord |
| 1–2 | PMPP ch. 1–6, 10 (reduction) | Mark Harris, "Optimizing Parallel Reduction in CUDA" (NVIDIA slides); NVIDIA blog posts on warp shuffles and cooperative groups |
| 3 | PMPP ch. 11 (prefix sum) | GPU Gems 3, ch. 39; CUB documentation on decoupled look-back |
| 4–6 | Simon Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance" | Nsight Compute documentation (roofline, memory workload analysis); CUTLASS docs on efficient GEMM |
| 7–8 | Dao et al., "FlashAttention" (2022) | Milakov & Gimelshein, "Online normalizer calculation for softmax" (2018); PyTorch C++ extension tutorial |

Chapter numbers refer to the 4th edition of PMPP and may differ in other editions.
