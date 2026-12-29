# Open-source contributions

I work on GPU inference performance in [vLLM](https://github.com/vllm-project/vllm): attention kernels, quantized KV caches and vision encoders, mostly in Triton.

## vLLM

| PR | What changed | Result | Status |
|---|---|---|---|
| [#69170](https://github.com/vllm-project/vllm/pull/69170) | Triton attention reads quantized KV caches several bytes per load instead of one | Serving throughput +10% to +48% | Merged 2026-11-24 |
| [#71803](https://github.com/vllm-project/vllm/pull/71803) | Inkling 2 vision encoder on RTX 50 series: bias add and cast moved into the GEMM kernel | Encoder GPU time -12% to -17% | Merged 2026-12-12 |
| [#71013](https://github.com/vllm-project/vllm/pull/71013) | `fp8_e5m2` KV cache with FlashInfer on Hopper and RTX 50 series | Server generates instead of crashing | Merged 2026-12-27 |
| [#78772](https://github.com/vllm-project/vllm/pull/78772) | MiniCPM5 attention gate kernel compiled once, not once per prompt length | About 78 ms of TTFT removed per new length | Draft |

### [#69170](https://github.com/vllm-project/vllm/pull/69170) Vectorize per-token-head KV tile loads in Triton attention

The Triton attention kernels read `int4`, `int8` and `fp8` per-token-head KV caches one byte per load instruction. The PR works out from the cache's strides and offsets the widest alignment the compiler can rely on, so the kernels load 8 or 4 bytes at a time.

- `vllm bench serve`, total token throughput: Qwen3-14B `int8` on an A100 from 3536 to 4701 tok/s (+33%), Qwen3-0.6B `fp8` on an RTX 5060 Ti from 9462 to 13958 tok/s (+48%). The smallest gain measured is +10% (Qwen3-8B `int4`).
- Kernel output is bit-identical to main, and GSM8K scores stay within run-to-run noise.
- +78 -1 lines in 3 files, test included. No change to the cache layout or memory use.

### [#71803](https://github.com/vllm-project/vllm/pull/71803) Inkling 2: add the vision linear bias in the SM12x K-group kernels

On RTX 50 series cards the Inkling 2 image encoder stored each GEMM result in fp32, then added the bias and cast to bf16 in two more PyTorch kernels, each reading and writing the whole output again. The PR does both inside the GEMM kernel.

- Image encoder GPU kernel time on an RTX 5090: -11.7% at 1024x1024, -17.4% at 2048x2048.
- Encoder output is bitwise equal to main on every image size tested.
- +58 -19 lines in 3 files.

### [#71013](https://github.com/vllm-project/vllm/pull/71013) Fall back to native FlashInfer decode for an `fp8_e5m2` KV cache

With `--kv-cache-dtype fp8_e5m2`, the FlashInfer backend on Hopper (SM90) and RTX 50 series (SM12x) decoded through a path that cannot read an e5m2 cache, so decode returned wrong output or hit an illegal memory access. The PR falls back to native decode for such a cache and logs a warning that names the alternative.

- `vllm serve <model> --kv-cache-dtype fp8_e5m2` now starts and generates on both architectures.
- `fp8` / `fp8_e4m3` and unquantized caches keep the fast decode path.
- +65 -2 lines in 2 files.

### [#78772](https://github.com/vllm-project/vllm/pull/78772) MiniCPM5: don't recompile the attention gate kernel per token count (draft)

The gate kernel took the element count as a compile-time constant, so Triton compiled a new variant inside the model step for every prompt length the process had not seen. The PR passes the count at run time.

- On an RTX 5060 Ti with dummy weights, mean TTFT over 200 prompts of unseen lengths goes from 235 ms to 163 ms.
- End-to-end results with the released weights on a Hopper card are still to be added before review.

## How I work

Every performance PR carries raw before/after logs from `vllm bench serve` or a profiler, a check that the output is unchanged (bit-identical where possible, `lm_eval` otherwise), and the smallest diff that does the job. I measure on an RTX 5060 Ti locally and on rented A100, RTX 5090 and Hopper cards.
