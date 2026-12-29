# 开源贡献

我在 [vLLM](https://github.com/vllm-project/vllm) 做 GPU 推理性能方面的工作：attention kernel、量化 KV cache 和视觉编码器，主要用 Triton 写。

[English](README.en.md)

## vLLM

| PR | 改了什么 | 结果 | 状态 |
|---|---|---|---|
| [#69170](https://github.com/vllm-project/vllm/pull/69170) | Triton attention 读量化 KV cache，每条 load 指令从读 1 字节改为读多个字节 | 服务吞吐 +10% 到 +48% | 2026-11-24 合并 |
| [#71803](https://github.com/vllm-project/vllm/pull/71803) | RTX 50 系列上的 Inkling 2 视觉编码器：加 bias 和类型转换并入 GEMM kernel | 编码器 GPU 时间 -12% 到 -17% | 2026-12-12 合并 |
| [#71013](https://github.com/vllm-project/vllm/pull/71013) | Hopper 和 RTX 50 系列上，FlashInfer 配 `fp8_e5m2` KV cache | 服务能正常生成，不再崩溃 | 2026-12-27 合并 |
| [#78772](https://github.com/vllm-project/vllm/pull/78772) | MiniCPM5 的 attention gate kernel 只编译一次，不再每种 prompt 长度编译一次 | 每遇到一个新长度，TTFT 少约 78 ms | 草稿 |

### [#69170](https://github.com/vllm-project/vllm/pull/69170) Vectorize per-token-head KV tile loads in Triton attention

Triton attention kernel 读 `int4`、`int8`、`fp8` 的 per-token-head KV cache 时，每条 load 指令只读 1 个字节。这个 PR 根据 cache 的 stride 和偏移，算出编译器可以依赖的最大对齐宽度，让 kernel 一次读 8 或 4 个字节。

- `vllm bench serve` 的总 token 吞吐：A100 上 Qwen3-14B `int8` 从 3536 升到 4701 tok/s（+33%），RTX 5060 Ti 上 Qwen3-0.6B `fp8` 从 9462 升到 13958 tok/s（+48%）。测到的最小提升是 +10%（Qwen3-8B `int4`）。
- kernel 输出与 main 逐位相同，GSM8K 分数的差别在两次运行之间的波动范围内。
- 3 个文件，+78 -1 行，含测试。cache 的内存布局和内存占用不变。

### [#71803](https://github.com/vllm-project/vllm/pull/71803) Inkling 2: add the vision linear bias in the SM12x K-group kernels

在 RTX 50 系列显卡上，Inkling 2 图像编码器把每次 GEMM 的结果存成 fp32，再用两个 PyTorch kernel 分别加 bias 和转成 bf16，每个 kernel 都要把整个输出重新读写一遍。这个 PR 把这两步放进 GEMM kernel 里完成。

- RTX 5090 上图像编码器的 GPU kernel 时间：1024x1024 时 -11.7%，2048x2048 时 -17.4%。
- 在测过的所有图像尺寸上，编码器输出与 main 逐位相同。
- 3 个文件，+58 -19 行。

### [#71013](https://github.com/vllm-project/vllm/pull/71013) Fall back to native FlashInfer decode for an `fp8_e5m2` KV cache

使用 `--kv-cache-dtype fp8_e5m2` 时，FlashInfer 后端在 Hopper（SM90）和 RTX 50 系列（SM12x）上走的 decode 路径读不了 e5m2 cache，结果是输出错误或者非法内存访问。这个 PR 让这种 cache 退回原生 decode，并打印一条警告，说明可以换用哪个选项。

- `vllm serve <model> --kv-cache-dtype fp8_e5m2` 现在在两种架构上都能启动并生成。
- `fp8` / `fp8_e4m3` 和未量化的 cache 仍然走快速 decode 路径。
- 2 个文件，+65 -2 行。

### [#78772](https://github.com/vllm-project/vllm/pull/78772) MiniCPM5: don't recompile the attention gate kernel per token count（草稿）

gate kernel 把元素个数当作编译期常量，所以进程每遇到一个没见过的 prompt 长度，Triton 就在模型的一步推理里编译一个新版本。这个 PR 改为在运行时传入元素个数。

- RTX 5060 Ti、dummy weights 下，200 条长度此前未见过的 prompt，平均 TTFT 从 235 ms 降到 163 ms。
- 用正式权重在 Hopper 显卡上的端到端结果还没补，补完再提交评审。
