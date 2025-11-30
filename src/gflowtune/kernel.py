import torch
import triton
import triton.language as tl
import logging
from .environment import KernelConfig

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@triton.jit
def matmul_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c = accumulator.to(tl.float16)
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = C_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)

class TritonOracle:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if self.device.type == 'cuda':
            self.max_dim = 8192
            # Allocating smaller buffers for debug/safety if OOM occurs often
            try:
                self.a_buf = torch.randn((self.max_dim, self.max_dim), device='cuda', dtype=torch.float16)
                self.b_buf = torch.randn((self.max_dim, self.max_dim), device='cuda', dtype=torch.float16)
                self.c_buf = torch.empty((self.max_dim, self.max_dim), device='cuda', dtype=torch.float16)
            except torch.cuda.OutOfMemoryError:
                logger.warning("Not enough GPU memory for max buffer. Allocating on demand (slower).")
                self.a_buf = None

    def benchmark(self, config: KernelConfig, M: int, N: int, K: int):
        if self.device.type == 'cpu':
            return {'latency': 100.0, 'memory': 100.0, 'success': True}

        try:
            if self.a_buf is not None:
                a = self.a_buf[:M, :K]
                b = self.b_buf[:K, :N]
                c = self.c_buf[:M, :N]
            else:
                a = torch.randn((M, K), device='cuda', dtype=torch.float16)
                b = torch.randn((K, N), device='cuda', dtype=torch.float16)
                c = torch.empty((M, N), device='cuda', dtype=torch.float16)

            grid = lambda META: (
                triton.cdiv(M, META['BLOCK_M']) * triton.cdiv(N, META['BLOCK_N']), 
                config.split_k 
            )
            
            def run_kernel():
                matmul_kernel[grid](
                    a, b, c,
                    M, N, K,
                    a.stride(0), a.stride(1),
                    b.stride(0), b.stride(1),
                    c.stride(0), c.stride(1),
                    BLOCK_M=config.BLOCK_M, 
                    BLOCK_N=config.BLOCK_N, 
                    BLOCK_K=config.BLOCK_K,
                    GROUP_SIZE_M=config.group_size_m,
                    num_warps=config.num_warps,
                    num_stages=config.num_stages
                )

            # Benchmark
            # FIX: Robustly handle return type (float or list)
            ms = triton.testing.do_bench(run_kernel, warmup=5, rep=20, quantiles=[0.5])
            
            if isinstance(ms, float):
                latency = ms
            elif isinstance(ms, list) or isinstance(ms, tuple):
                latency = ms[0]
            else:
                logger.warning(f"Unexpected return type from do_bench: {type(ms)}")
                latency = float(ms) # Try casting

            # Memory score proxy
            memory_score = (M*K + K*N) * 2 / (1024**2)
            
            return {
                'latency': latency,
                'memory': memory_score,
                'success': True
            }

        except Exception as e:
            logger.error(f"Benchmark failed for {config}: {e}")
            return {
                'latency': float('inf'), 
                'memory': float('inf'), 
                'success': False, 
                'error': str(e)
            }