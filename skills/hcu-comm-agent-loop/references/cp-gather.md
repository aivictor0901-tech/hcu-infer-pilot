# CP Gather · 从一次真实调用开始

接到“优化 CP Gather”时，可沿这条路径直接读代码、改实现和复测。现成对照工具覆盖一组已存在的 API。热点在其他地方时，换成实际入口、形状或测量方法。

## 能马上运行的例子

在主 Skill 目录执行。先看单机输入与双机输出的全局行映射，不需安装 Torch。

~~~bash
python scripts/bench_cp.py --dry-run --world-size 8 --rows 4096 --cols 512 --layout interleave
python scripts/bench_cp.py --dry-run --nodes 2 --world-size 16 --rows 4096 --cols 1024 --layout rank_major
~~~

在已授权、隔离且安装了对应 Torch、DTK、LightOp 的单机上，以下两次运行分别输出新文件。选择实际可用的设备和启动器。基线与候选都包含最终目标布局，内置指纹随轮次变化，并跨多轮检查复用。输出反映当前安装的版本，改源码后先重建并核实加载身份。

~~~bash
timeout -k 20s 360s torchrun --standalone --nproc-per-node=8 scripts/bench_cp.py --rows 4096 --cols 512 --layout interleave --output cp-token.json
timeout -k 20s 360s torchrun --standalone --nproc-per-node=8 scripts/bench_cp.py --rows 4096 --cols 512 --layout rank_major --output cp-rank.json
python scripts/compare_runs.py cp-token.json
python scripts/compare_runs.py cp-rank.json
~~~

双机可在调度器已分配的两个 worker 上分别用下式，共用 rendezvous、不同 NODE_RANK，输出由全局 rank 0 写入。由调度器设置整组超时和联动退出。`--route` 仅标注实际路径，不强制选择物理网络。与 [双机手册](two-node.md) 一起使用。

~~~bash
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" scripts/bench_cp.py --nodes 2 --route unknown --rows 4096 --cols 1024 --layout interleave --output cp-two.json
~~~

[基准源码](../scripts/bench_cp.py) 中的 baseline 用 all_gather_into_tensor，交错时再重排。candidate 用 IpcPeerBuffer 或 MultinodeAllGather。单机示例按现有 2/4/8 卡接口，双机按每机 4/8 卡接口，BF16 等长分片。实际工程可能有其他卡数、变长输入、跨流或融合算子，这些都可以另写对照。独立验证全局位置时，令原始行号编码包含 rank、源行和列，不能只比较总和。

## 也可以取消完整 Gather

`python scripts/probe_alternatives.py sparse` 以变长分片、空 rank、重复位置和尾行验证按需取行与稠密参考的索引是否一致。可通过 `--lengths`、`--wanted`、`--consumer` 和 `--layout` 传入不同案例。它模拟行号，未运行实际通信。评估时还要计入每个消费者发送索引、合并重复访问、跨卡随机读和上游额外计算。若请求行是数据依赖的，确认它们在该时刻已经可知。最终与原始注意力输出对照。

## 哪里改、怎么判断

| 观察 | 可动手的源码 | 可以检验的假设 |
|---|---|---|
| 暂存或写回占主导 | [Python 缓冲和槽位](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/python/lightop/communication/ipc_peer_buffer.py#L112-L158) | 让上游直接写可共享缓冲；若消费端只需要局部行，可不构造全量张量。把生产者耗时一起测 |
| 交错重排代价大 | [本地写入、peer pull](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/csrc/kernels/communication/ipc_all_gather.cu#L20-L71) | 对照直接写目标位置与收齐后重排。改变卡对轮转、向量宽度和行内分工，测有效传输与读写总量 |
| 同步占主导 | [设备屏障](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/csrc/kernels/communication/ipc_barrier.cu#L14-L36) | 找到最后到达的生产者，尝试按块或消费者选取依赖。即使减少屏障，也要证明读者看到了正确轮次 |
| 双机尾部长 | [跨机收集](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/csrc/kernels/communication/multinode_all_gather.cu#L118-L135) | 同位交换、机内扩散和最终布局可按条带或消费顺序重组。比较首块就绪、末块完成、慢卡争用 |

在 SGLang 侧可搜索 `cp_all_gather_rerange_output`、`try_prefill_ipc_all_gather` 和实际后端。Engram、SWA、Compressor、DSpark、最终输出的消费者不同。把请求真实形状、触发位置、调用频次、复用张量与回退比例记录到同一实验中。不要假设每处都要完整 AllGather，也不要把已舍入 BF16 的无损展开等同于任意 FP32 降精度。

观察到某一布局变慢时，可以重新设计该布局或分开选路。把未优化的旧实现、最快同义库实现和新候选放在同一精度与计时边界下，能更清楚地分辨算法与集成收益。
