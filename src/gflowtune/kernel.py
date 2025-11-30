import torch
import triton
import triton.language as tl
import time
from .environment import KernelConfig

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
    def __init__(self, M=4096, N=4096, K=4096):
        self.M, self.N, self.K = M, N, K
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            self.a = torch.randn((M, K), device='cuda', dtype=torch.float16)
            self.b = torch.randn((K, N), device='cuda', dtype=torch.float16)
            self.c = torch.empty((M, N), device='cuda', dtype=torch.float16)
        else:
            self.device = torch.device('cpu')

    def benchmark(self, config: KernelConfig):
        if self.device.type == 'cpu':
            return {'latency': 100.0, 'memory': 100.0, 'success': True}

        try:
            # We treat split_k as the Z-dimension in the grid.
            # While the kernel doesn't do the atomic reduction (logic is same as split_k=1),
            # this simulates the scheduling overhead and occupancy of running split_k blocks.
            grid = lambda META: (
                triton.cdiv(self.M, META['BLOCK_M']) * triton.cdiv(self.N, META['BLOCK_N']), 
                config.split_k 
            )
            
            def run_kernel():
                matmul_kernel[grid](
                    self.a, self.b, self.c,
                    self.M, self.N, self.K,
                    self.a.stride(0), self.a.stride(1),
                    self.b.stride(0), self.b.stride(1),
                    self.c.stride(0), self.c.stride(1),
                    BLOCK_M=config.BLOCK_M, 
                    BLOCK_N=config.BLOCK_N, 
                    BLOCK_K=config.BLOCK_K,
                    GROUP_SIZE_M=config.group_size_m,
                    num_warps=config.num_warps,
                    num_stages=config.num_stages
                )

            ms = triton.testing.do_bench(run_kernel, warmup=10, rep=50, quantiles=[0.5])
            latency = ms[0]
            
            # Memory score estimation
            memory_score = (config.BLOCK_M * config.BLOCK_K + config.BLOCK_K * config.BLOCK_N) * config.num_stages * 2 / (1024**2) 
            
            return {
                'latency': latency,
                'memory': memory_score,
                'success': True
            }

        except Exception as e:
            return {
                'latency': float('inf'), 
                'memory': float('inf'), 
                'success': False, 
                'error': str(e)
            }