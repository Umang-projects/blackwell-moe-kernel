import torch
import triton
from kernels.fused_moe import fused_moe_forward, quantize_fp8 # Need helper import
from torch.profiler import profile, record_function, ProfilerActivity

# ====================== PYTORCH BASELINE (hamesha BF16) ======================
def pytorch_moe_forward(x, router, w1, b1, w2, b2, num_experts=32, topk=8):
    M, hidden = x.shape
    Inter = w1.shape[1]
    scores = torch.softmax(router(x), dim=-1)
    topk_val, topk_idx = torch.topk(scores, k=topk, dim=-1)
    topk_val = topk_val / topk_val.sum(dim=-1, keepdim=True)
    flat_idx = topk_idx.view(-1)
    flat_val = topk_val.view(-1)
    sort_idx = torch.argsort(flat_idx)
    perm_tokens = x[sort_idx // topk]
    expert_counts = torch.bincount(flat_idx, minlength=num_experts).int()
    expert_offsets = torch.cumsum(expert_counts, dim=0) - expert_counts
    out = torch.zeros_like(x, dtype=torch.bfloat16)

    w1_T = w1.transpose(1, 2).contiguous()
    w2_T = w2.transpose(1, 2).contiguous()

    for e in range(num_experts):
        start = expert_offsets[e].item()
        end = start + expert_counts[e].item()
        if start == end: continue
        tokens_e = perm_tokens[start:end]
        h = torch.relu(torch.matmul(tokens_e, w1_T[e]) + b1[e])
        out_e = torch.matmul(h, w2_T[e]) + b2[e]
        weights_e = flat_val[sort_idx[start:end]][:, None].to(out_e.dtype)
        weighted = out_e * weights_e
        orig_pos = (sort_idx[start:end] // topk)
        out.index_add_(0, orig_pos, weighted)
    return out

# ====================== BENCHMARK (BF16 + FP8 Optimized) ======================
def benchmark_compare_all(x, router, w1, b1, w2, b2, num_experts=32, topk=8, warmup=2, repeat=20, use_fp8=False):
    mode = "FP8 (E4M3) - Pre-Quantized" if use_fp8 else "BF16"
    print(f"\n🔬 Running in {mode} mode...")

    # === OFFLINE QUANTIZATION STEP (Crucial for Speedup) ===
    w1_fp8_list = []
    w1_scale_list = []
    w2_fp8_list = []
    w2_scale_list = []

    if use_fp8:
        print("⏳ Pre-quantizing weights (Offline)...", end=" ")
        # Weights change nahi ho rahe, ek baar convert karke rakh lo
        for e in range(num_experts):
            q1, s1 = quantize_fp8(w1[e])
            w1_fp8_list.append(q1)
            w1_scale_list.append(s1)
            
            q2, s2 = quantize_fp8(w2[e])
            w2_fp8_list.append(q2)
            w2_scale_list.append(s2)
        print("Done.")
    else:
        # BF16 mode mein None pass karenge
        w1_fp8_list = None
        w1_scale_list = None
        w2_fp8_list = None
        w2_scale_list = None

    M, hidden = x.shape
    Inter = w1.shape[1]
    total_flops = M * topk * 4 * hidden * Inter

    # Wrapper lambda for testing
    def run_triton():
        return fused_moe_forward(
            x, router, w1, b1, w2, b2, num_experts, topk, use_fp8,
            w1_fp8_list, w1_scale_list, w2_fp8_list, w2_scale_list
        )

    print("Correctness check (small batch)...", end=" ")
    x_small = x[:128]
    # Small scale check ke liye bhi dummy pass kar dete hain ya None
    out_triton = fused_moe_forward(x_small, router, w1, b1, w2, b2, num_experts, topk, use_fp8) # Runtime quantize for check
    out_pt = pytorch_moe_forward(x_small, router, w1, b1, w2, b2, num_experts, topk)
    diff = (out_triton.float() - out_pt.float()).abs().max().item()
    print(f"triton vs pytorch diff: {diff:.4f}")

    # Triton
    print(f"\nWarming up Triton ({mode})...")
    for _ in range(warmup):
        run_triton()
    
    # Using manual timing loop instead of do_bench for control
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    
    start.record()
    for _ in range(repeat):
        run_triton()
    end.record()
    torch.cuda.synchronize()
    
    ms_triton = start.elapsed_time(end) / repeat
    tflops_triton = total_flops / 1e12 / (ms_triton / 1000.0)
    print(f"Triton time: {ms_triton:.3f} ms, TFLOPS: {tflops_triton:.3f}")

    # PyTorch (hamesha BF16)
    print("\nWarming up PyTorch baseline...")
    for _ in range(warmup):
        pytorch_moe_forward(x, router, w1, b1, w2, b2, num_experts, topk)
    torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        pytorch_moe_forward(x, router, w1, b1, w2, b2, num_experts, topk)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    ms_pt = sum(times)/len(times)
    tflops_pt = total_flops / 1e12 / (ms_pt / 1000.0)
    print(f"PyTorch time (avg): {ms_pt:.3f} ms, TFLOPS: {tflops_pt:.3f}")

    print("\n--- Summary ---")
    print(f"Triton ({mode}) : {ms_triton:.3f} ms | {tflops_triton:.2f} TFLOPS")
    print(f"PyTorch (BF16)         : {ms_pt:.3f} ms | {tflops_pt:.2f} TFLOPS")
    print(f"🚀 Speedup             : {ms_pt / ms_triton:.2f}x faster")

    # === PROFILING SECTION ===
    print(f"\n🕵️ Running Profiler for {mode}...")
    
    # 1. Warmup
    for _ in range(3):
        fused_moe_forward(x, router, w1, b1, w2, b2, num_experts, topk, use_fp8,
                          w1_fp8_list, w1_scale_list, w2_fp8_list, w2_scale_list)
    
    # 2. Run with Profiler
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        with record_function("model_inference"):
            # Hum 5 baar run karenge taaki average dikhe
            for i in range(5):
                fused_moe_forward(x, router, w1, b1, w2, b2, num_experts, topk, use_fp8,
                                  w1_fp8_list, w1_scale_list, w2_fp8_list, w2_scale_list)
    
    # 3. Print Results Table
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))

def main():
    M, hidden, Inter, num_experts, topk =1024,6144,32768, 8,2
    torch.manual_seed(0)
    x = torch.randn((M, hidden), device='cuda', dtype=torch.bfloat16).contiguous()
    w1 = torch.randn((num_experts, Inter, hidden), device='cuda', dtype=torch.bfloat16) * 0.02
    b1 = torch.randn((num_experts, Inter), device='cuda', dtype=torch.bfloat16)
    w2 = torch.randn((num_experts, hidden, Inter), device='cuda', dtype=torch.bfloat16) * 0.02
    b2 = torch.randn((num_experts, hidden), device='cuda', dtype=torch.bfloat16)
    router = torch.nn.Linear(hidden, num_experts, device='cuda', dtype=torch.bfloat16).to(torch.bfloat16)

    print(f"⚡ Connected to GPU: {torch.cuda.get_device_name(0)}")
    print(f"🚀 Running OPTIMIZED MoE Benchmark | M={M} | Experts={num_experts} | TopK={topk}")
    print("-" * 80)

    # BF16 Test
    benchmark_compare_all(x, router, w1, b1, w2, b2, num_experts, topk, use_fp8=False)

    # FP8 Test
    benchmark_compare_all(x, router, w1, b1, w2, b2, num_experts, topk, use_fp8=True)

if __name__ == "__main__":
    main()
