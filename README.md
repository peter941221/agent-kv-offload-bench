# agent-kv-offload-bench

单卡多 Agent KV Cache 实验骨架，对比 GPU prefix caching、vLLM 原生 CPU offload、LMCache 和 FP8 KV cache。当前提供初步负载生成器、服务启动模板和缓存回填验证工具；已有目标 GPU 的功能预实验，尚无可用于组间比较的正式性能结论。

## 准备

实验服务建议使用 Linux + NVIDIA GPU。先固定并记录已验证的 vLLM/LMCache 版本、镜像摘要、模型及 tokenizer revision；GPU 环境和 Python 客户端可以分开。Docker 的服务容器通常需要 `--gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864`，并按宿主机内存调整 offload 容量。`configs/experiment.example.json` 是方案示例，不会自动配置命令行或服务。详见 [实验协议](docs/protocol.md)。

使用 WSL 2 时，按 Linux 虚拟机实际可用内存设置 offload，而非按 Windows 物理内存设置。WSL 和桌面 GPU 占用、PCIe 可见性及锁页限制可能影响测量，应记录并单独验证，不能直接将结果等同于原生 Linux。

一个已验证的 RTX 5090 + WSL 2 纯 GPU 冒烟测试及复现步骤见 [WSL 冒烟测试](docs/wsl-smoke.md)。
Native 和 LMCache 的初步验证、失败记录及 WSL 限制见 [卸载验证记录](docs/offload-validation.md)。
锁页内存双向搬运与模拟 GEMV 的初步测试见 [PCIe 微基准](docs/pcie-microbenchmark.md)。
28K 初始上下文的探索性运行与限制见 [长上下文预实验](docs/long-context-preflight.md)。
32K 缓存回填检查和输出一致性复核见 [回填门槛验证](docs/cache-gate.md)。
自编长文本问答的冷算、热缓存和回填探针见 [质量探针记录](docs/quality-probe.md)。
前缀缓存确定性和六轮上下文容量对照见 [一致性与容量检查](docs/consistency-capacity.md)。
WSL 上 Native 回填与短 Decode 的追踪预实验见 [重叠实验记录](docs/overlap-wsl.md)。
WSL 上启用页锁定后的功能验证、Native 失败及对照见 [页锁定实验记录](docs/wsl-pinned-memory.md)。
3–4 个闭环客户端的容量与排队探索见 [多 Agent 预实验](docs/multi-agent-explore.md)。
相同输入下 GPU 重算和 Native 卸载的结果见 [固定输入对照](docs/fixed-input-comparison.md)。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
bash scripts/hardware-info.sh | tee hardware.txt
# 在已经配置好 vLLM 的服务环境中运行：
bash scripts/serve.sh gpu
```

服务就绪后，在客户端终端执行一组小规模冒烟测试（下载对应 tokenizer 需要网络或本地缓存）：

```bash
agent-kv-bench --model Qwen/Qwen3-8B --concurrency 2 --turns 2 \
  --shared-tokens 100 --context-tokens 500 --tool-tokens 32 --output-tokens 32 \
  --output results/smoke
```

正式测试前用 `--help` 查看参数，确认固定 tokenizer revision，检查初始 token 长度、服务端输出长度和缓存命中；依次重启服务及独立缓存后，扫描四组 × 七档并发 × 两档等待时间并重复。每次输出目录必须是新目录；包含运行参数、逐请求 JSONL、完整的前后 Prometheus 快照及错误记录。结果和本地数据默认不纳入 Git。

使用 `agent-kv-report results/smoke` 汇总单次运行的 TTFT、客户端 token 到达间隔、请求成功数及样本量。汇总的吞吐包含准备负载和采集指标的时间，不代表稳态吞吐；没有预先定义 SLO 时不报告 goodput。

公平对比可以从一组完整成功、固定 tokenizer revision 的参考闭环运行导出固定轨迹，再用于每个实验组。导出时会重建并核对每轮输入哈希；重放使用相同的输入 token，即使当前组的输出不同也不会改变下一轮输入。实际输出和参考输出均会保存：

```bash
agent-kv-trace results/reference-run --output results/fixed-trace.json
agent-kv-bench --base-url http://localhost:18000 --model Qwen/Qwen3-8B \
  --tokenizer-revision <与参考运行相同的 revision> \
  --concurrency <参考运行并发数> --turns <参考运行轮数> \
  --output-tokens <参考运行输出长度> --trace results/fixed-trace.json \
  --output results/replay-run
```

重放保持闭环等待，即请求完成时间不同会导致后续到达时间不同；它不是固定到达时间的开放循环。输入来自轨迹，`--shared-tokens`、`--context-tokens`、`--tool-tokens` 和 `--seed` 不重新生成输入；工具等待和错峰参数仍由当前命令指定。运行目录包含轨迹快照和 SHA-256。未传 `--trace` 时仍使用各组实际生成的历史，两类结果应分别报告；当前合成输入不代表真实 Agent 工作负载。

客户端使用 vLLM 的 `return_token_ids` 流式扩展记录 token 事件并保留精确的多轮历史。输入与工具 token 在流开始前生成，序列化和落盘交由工作线程；网络、缓冲及线程竞争仍会影响测量。只有每个含 token 的事件都恰含一个 token 时才计算客户端逐 token 到达间隔。当前尚未实现自动扫描/缓存清理、统计绘图及 nsys 自动采集；这些是正式测量前的后续工作。公平性要求及限制见 [实验协议](docs/protocol.md)。

```bash
pytest
```

默认采用小而独立的原子提交；提交前检查内容，避免纳入模型、运行数据、凭据或大型追踪文件。
