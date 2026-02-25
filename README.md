# ⚡ Fused FP8 MoE Kernels for NVIDIA Blackwell (B200)
**Submission for MLSys 2026 NVIDIA Track: FlashInfer-Bench Contest** 

<div align="center">

![Hardware](https://img.shields.io/badge/Hardware-NVIDIA_B200-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![Framework](https://img.shields.io/badge/Framework-OpenAI_Triton-00A67E?style=for-the-badge&logo=openai&logoColor=white)
![Precision](https://img.shields.io/badge/Precision-FP8_(E4M3)-FF4B4B?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Contest_Ready-181717?style=for-the-badge&logo=github&logoColor=white)

</div>

## 📖 Abstract
As Large Language Models scale, Mixture-of-Experts (MoE) architectures have become the standard. However, MoE inference introduces severe memory bottlenecks due to token routing, scatter-gather operations, and quantization overheads. 

This repository provides **Custom Fused Triton Kernels** highly optimized for the **NVIDIA B200 (Blackwell)** architecture. By leveraging Blackwell's native **FP8 (E4M3) Tensor Cores** and rewriting memory-bound reduction steps with **Triton Atomic Operations**, this implementation achieves up to **4.68x end-to-end speedup** over PyTorch's native BF16 implementation and peaks at **832 TFLOPS**.

---

## 🧠 Core System Optimizations

During hardware profiling (via PyTorch Profiler), we identified several extreme bottlenecks in standard PyTorch MoE implementations. This project mitigates them through the following optimizations:

### 1. Eliminating Quantization Overhead (On-the-Fly FP8 Fusion)
- **The Bottleneck:** Converting BF16 activations to FP8 dynamically incurred massive memory I/O latency. Profiling revealed `aten::div` taking longer (~14.6ms) than the actual GEMM compute (~12ms).
- **The Solution:** We implemented a custom Triton quantization kernel that fuses scaling and casting into a single memory pass, completely eliminating PyTorch's `aten::div` and `aten::abs` overheads.

### 2. Atomic Scatter-Add Reductions (Removing `aten::index_add_`)
- **The Bottleneck:** In MoE models, routing tokens back to their original sequence requires a scatter-reduce operation. PyTorch's generic `aten::index_add_` was a primary bottleneck (~18.8ms).
- **The Solution:** We developed `_scatter_add_kernel` in Triton, utilizing `tl.atomic_add` with highly optimized block sizes (128x128) for coalesced memory access, slashing reduction latency by over 60%.

### 3. High-Throughput GEMMs
- Maximized Tensor Core utilization by structuring expert chunking and utilizing `tl.float8e4nv` types directly for matrix multiplications.

---

## 📊 Comprehensive Benchmarks (NVIDIA B200)

We conducted rigorous stress testing across different production-level architectural configurations. *All tests were performed on an NVIDIA B200 (192GB) instance.*

### Case Study 1: Architectural Scaling (Grok vs. Mixtral vs. DeepSeek)
Different models have varying Arithmetic Intensities. We ablated the intermediate dimension (`Inter`) and expert count to simulate real-world routing.

| Architecture Profile | Specs (Hidden, Inter, Experts) | Triton FP8 (TFLOPS) | PyTorch BF16 (TFLOPS) | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| **Grok-style (Compute Bound)** | `4096, 32768, 8` | **491 TFLOPS** | 104 TFLOPS | **4.68x 🚀** |
| **Mixtral-style** | `4096, 14336, 8` | **732 TFLOPS** | 298 TFLOPS | **2.45x 🔥** |
| **DeepSeek-style (Launch Bound)**| `2048, 1408, 160` | *Kernel Launch Bound* | - | *0.71x* ⚠️ |

> **🔬 Systems Insight on DeepSeek-style MoEs:** Profiling revealed that highly fragmented architectures (e.g., 160 experts with small intermediate dims) starve the B200 GPU. The sequential Python `for` loop queues too many lightweight kernels, making it strictly **CPU Launch Bound**. This proves that fine-grained MoEs inherently require **Grouped GEMM** C++ implementations to bypass Python dispatch overheads.

> **🧪 Ablation Study (Proving the Hypothesis):** To verify that the DeepSeek slowdown was strictly due to Python launch starvation and not the FP8 math itself, we conducted an ablation test. We artificially increased the intermediate dimension (`Inter`) from 1408 to 14336 to inject massive arithmetic intensity per expert. As predicted, the GPU remained busy enough to completely hide the CPU dispatch latency, instantly flipping the performance from a 0.71x slowdown to a **1.37x speedup**. This confirms that Blackwell's FP8 Tensor Cores are vastly superior, provided the workload is heavily compute-bound.

### Case Study 2: Massive Batch Scaling (High-Traffic Serving)
Testing behavior under massive prefill/serving loads (`M = 65,536` tokens).

| Implementation | Precision | Latency (ms) | Throughput (TFLOPS) |
| :--- | :--- | :--- | :--- |
| PyTorch Baseline | BF16 | 63.45 ms | 554.45 TFLOPS |
| **Triton Custom MoE**| **FP8 (E4M3)**| **42.28 ms** | **832.16 TFLOPS 🚀** |

*At 65k tokens, kernel launch overhead is entirely hidden, allowing Blackwell's FP8 Tensor Cores to fully unleash 832+ TFLOPS.*

---

## 📂 Project Architecture

The repository is structured as a production-grade Python package, adhering to modular ML systems design:

```text
fused-moe-benchmark/
├── kernels/               # Core Triton kernels (GEMM, Quantization, Scatter)
├── benchmark/             # Benchmarking scripts and profiling harnesses
├── utils/                 # Helper functions and metrics calculators
├── configs/               # Architectural configurations (Mixtral, DeepSeek)
├── tests/                 # Correctness testing (Triton vs PyTorch numerics)
├── pyproject.toml         # Build system dependencies
└── modal_app.py           # Cloud deployment script for B200 access

