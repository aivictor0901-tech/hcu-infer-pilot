# 双机通信优化 · gfx936 / gfx938

目标是在输出等价的前提下缩短最慢 rank 的关键路径，并让收益传到模型。可从链路、算法、数据流或消费者中最有希望的部分开始。下文的源码说明针对链接中的固定版本，试验顺序与参数是候选方案，均不代表双机实测。两个架构各自保存选路结果。

## 1. 先认清谁在传数据

按 **算子、进程组、阶段、消息大小** 记路由。同一次请求里，CP、EP、P/D 的 KV 传输可能完全不同。用宿主机标识和物理卡标识恢复 rank 映射，容器名、EP16、CP16 都不能单独决定机器数。分开记录建组和交换句柄的控制通道、数据后端、实际物理链路。

| route | 判定依据 | 第一轮试验 |
|---|---|---|
| `single` | 这次 collective 的参与者全在一台主机 | 评估本机 IPC 与 RCCL，双机作业也可能只有本地组 |
| `ib` | 该次传输确实使用 RDMA，经活动端口映射确认链路层为 InfiniBand | 先比默认映射与按卡到 HCA 亲和性分配 |
| `rdma` | 已证实 RDMA，端口是 Ethernet 且有 RoCE 证据，或链路层尚未核实 | 核对实际端口、路径、队列与重传，按观测细分 RoCE 或待定 |
| `hylink` | 跨主机卡对的拓扑与传输证据指向 HyLink，能复现相应流量 | 先比平台集合通信与同位 rank 分层，再测可用的 Fabric 直接访存 |
| `mixed` | 同一范围内跨机载荷走多种路径，或不同阶段有不同的跨机路由 | 按阶段拆表。可控时分别固定路径，再比较并发争用 |
| `unknown` | 仅有接口名、环境变量、端口存在或证据冲突 | 先做单卡对、并发卡对、全组回放，记录时延和数据量，保留现用传输后端 |

**最小判别实验**　先采等时长空载计数，再让一对跨机 rank 重复发固定载荷，调大一倍消息或次数后复测，最后同时启用所有卡对。核对进程组、通信库实际选路日志与链路计数增量，收发分开，扣除背景流量并按计数器定义换算单位。没有专用计数时交叉核对平台拓扑、后端日志、隔离对照，证据不足保留 `unknown`。在已识别的 HCA 上，可查看 `/sys/class/infiniband/<设备>/ports/<端口>/link_layer`，结合 RDMA 端点和端口活动判断。仅有 Ethernet 不能证明 RoCE。

Gloo、TCP 建组、网卡名、插件名及 `ncclAllGather` 调用都不足以识别实际物理链路。本机 HyLink 加跨机 IB 的分层实现，跨机部分仍记为 `ib`。跨机直访不可用时，仍可在实际支持的互联上优化集合通信与本地整理。

## 2. CP AllGather 先减少跨机副本，再隐藏本机整理

假设两机各 L 张卡，每卡输入 S 字节，所有 rank 都需要全量结果。未经压缩的双机交换，单机发往对机的必要新数据为 L×S，两个方向合计 2×L×S。此数不含控制、重传和协议头，不能用每卡输出 2×L×S 当作每卡跨机字节。先核对现有库算法是否已接近该数据量。

| 轮次 | 做法 | 观察与下一步 |
|---|---|---|
| A | 原生全组 AllGather，补齐下游需要的重排、展开或拷贝 | 记录整条链，保留相同最终布局的最快实现 |
| B | 跨机同 local rank 互换本地分片，机内发布就绪信号并由各卡拉取，直接写最终顺序 | 分别量跨机交换、本机 barrier、pull 和总耗时，按 rank-major、交错布局分桶 |
| C | 把 B 的大消息切成 2、4、8 条带逐档比较。跨机流交换下一条，本机流消费已完成的一条 | 每条带独立完成事件和槽位代次。测重叠是否抵消额外启动，保留整块小消息路径 |
| D | 只在下游允许时按已消费行裁剪、按原始精度传输，或把生产者直接写入 staging | 校验各 rank 的有效行、全局映射和尾块。已舍入 BF16 的值可在拉取时展开，任意 FP32 降精度须另测误差 |

[LightOp 建组与双槽](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/python/lightop/communication/multinode_all_gather.py#L57-L114) 和 [同流下的 RCCL、barrier 与 pull](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/csrc/kernels/communication/multinode_all_gather.cu#L118-L135) 对应 B。现有双槽用于安全复用，C 的双流重叠需另行实现并用时间线验证。该版本按连续主机块组织每机 4 或 8 个 rank。[pull 的向量化及交错写入](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/csrc/kernels/communication/multinode_all_gather.cu#L25-L58) 可继续试拓扑感知的卡对重排、非连续逻辑 rank 映射和对齐主体加标量尾部。保持输出按原逻辑 rank 或 token 顺序排列。

## 3. 按跨机路径选择热点

### IB 或已证实的 RDMA

1. **先查不均衡。** 建立物理卡、NUMA、HCA、端口、实际发送字节的映射。固定载荷比较单端口与多端口并发，再按实测带宽给端口分配条带。若最慢卡对受限，先调整通信配对与代理卡，保留模型专家布局。
2. **再查粒度。** 小消息优先复用通信器与已注册缓冲区，合并路由元数据和小包。大消息对比分块、在途深度、通道或 QP 数，每轮只改一项。观察每端口流量、完成等待、队列占用、重传和计算内核被挤占的时间。变更通信缓冲参数后重新计算容量。
3. **确认完成语义。** 先保证载荷对目标设备可见，再发布可读信号。根据后端的操作顺序、远端完成通知与设备可见性约定实现，单靠本地发送完成或 GPU 原子标志不能证明远端 DMA 已就绪。

### 跨机 HyLink / Fabric

1. 建立有向卡对矩阵，依次测远端读、远端写、并发读写和有效载荷尾延迟。把数据缓冲与信号缓冲分开验证，逐位检查跨机写入、发布、读取、确认和槽位复用。普通本机 IPC 仅负责机内映射。
2. 对比全互访直接拉取、配对卡跨机写入后机内分发、分区代理卡转发。全互访会让相同数据被多次跨机读取，小消息可能省同步，大消息优先试每份只过一次跨机链路。根据链路争用轮转源卡，比较本地与远端访问并发度、向量宽度和每卡 CTA 数。
3. [MegaMoE 的数据与信号句柄](https://github.com/QAQhh/DeepGEMM-megamoe-w8a8/blob/14c4650e144de69a2a25fdb5d3ad952cb088a47a/megamoe/__init__.py#L613-L650) 是一种实现参考。[运行时 rpc 选项](https://github.com/QAQhh/DeepGEMM-megamoe-w8a8/blob/14c4650e144de69a2a25fdb5d3ad952cb088a47a/megamoe/__init__.py#L37-L46) 要与 [构建宏](https://github.com/QAQhh/DeepGEMM-megamoe-w8a8/blob/14c4650e144de69a2a25fdb5d3ad952cb088a47a/setup.py#L38-L88) 一起核查。该版本未启用 `DG_HIP_USE_HSA_FABRIC` 时，[同名 handle 导入函数会回到 HIP IPC](https://github.com/QAQhh/DeepGEMM-megamoe-w8a8/blob/14c4650e144de69a2a25fdb5d3ad952cb088a47a/megamoe/dcu_megamoe_opt/csrc/python_api_hip.cpp#L228-L253)。核实实际加载库与跨机读写，不能仅凭选项判定 HyLink。

### 混合或未识别

按方向、阶段和消息桶分别保存证据。若两条跨机路径可独立使用，先做各自独占对照，再尝试按带宽分片并核对最后一片完成时间。双路径争用显存或计算资源时，试把延迟敏感的小消息和大块传输分时调度。无法确认物理路径时，优先改最终布局、冗余副本和调度间隙，继续保留可复现实验。

## 4. EP Dispatch / Combine 分段优化

保持相同 token、专家位置、路由权重和 GEMM。记录每个源 token 命中的专家数、去重后目的 rank 数和目的节点数。固定路由回放后，再测真实路由分布。

- **Dispatch**　先按目的节点去重，同一个 token 只传一次激活和必要路由元数据，在目标机再按专家分发。对比按 rank 直接发送与按节点聚合。测打包、跨机、目的机扇出、首批专家可计算时刻。保持输入 scale 与下游 GEMM 的约定一致。
- **Combine**　先比较按专家回传、按专家卡归约、按节点归约。后者可以减少跨机份数，但增加机内规约和同步。先做同精度对照，再比较整行与分组 INT8。若隐藏宽度为 H、每组 G 个值、scale 为 FP32，每份数据的净载荷是 H + 4×ceil(H/G) 字节，另计索引、对齐与控制。核对路由权重只作用一次、舍入顺序、空路由、shared expert 与反量化误差。
- **重叠**　按目标专家分块发布可用数据，使第一批 GEMM 与后续传输并发。比较单独通信收益、GEMM 变慢幅度和整层完成时间。用真实尾块及偏斜路由复测。

[DeepEP 的逻辑分组](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/csrc/deep_ep.cu#L43-L52) 使用固定的 [8 个本地 peer](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/csrc/kernels/configs.cuh#L10)。这套逻辑分组需要与实际卡对照。[跨机 Combine 的 BF16 实例](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/csrc/kernels/internode.cu#L1823-L1849) 可作基线。跨机 INT8 回程是新增候选。[MegaMoE 的 W4A8 HIPC 分支](https://github.com/QAQhh/DeepGEMM-megamoe-w8a8/blob/14c4650e144de69a2a25fdb5d3ad952cb088a47a/megamoe/__init__.py#L555-L563) 检查 EP8。扩到双机 EP16 可先保留每机八卡执行单元，显式加入全局专家编号转换和机间路由，再同全局实现对比。其他模式的超节点示例不能证明当前 W4A8 分支已适配。

| 若出现长尾 | 拆分等待 | 首个对照 |
|---|---|---|
| [Dispatch 转发](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/csrc/kernels/internode.cu#L765-L801) | 本机下游队列没空间，或上游 RDMA 数据未到 | 前者调本机消费和缓冲深度，后者对齐源 rank 的发出时间和端口流量 |
| [Combine 转发](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/csrc/kernels/internode.cu#L1550-L1593) | 跨机出口槽位未释放，或本机专家结果未齐 | 前者查远端消费与回收，后者对齐源端 GEMM、路由和本机发布 |

按 rank、channel、轮次采样 head、tail、容量和等待时间。区分队列满与空，先排除迟到的生产者。参考 [分开扫描收发块大小](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/tests/test_internode.py#L200-L260) 及 [容量公式](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/csrc/config.hpp#L14-L53) 生成合法候选。用去掉采样的版本复测。

## 5. ReduceScatter / AllReduce

以两机各 L 卡、每卡等长输入 S 字节的 SUM 为例。先对比平台原生集合通信。以下是分层算法的有效载荷推导，实际端口字节另测。

- **ReduceScatter**　每机先按最终目标 rank 归约，令本地第 j 张卡持有发给两机第 j 张卡的两片部分和。只交换属于对机的那片，再做本地加法。单机跨机发送总计 S/2，最终每卡保留 S/(2L)。试把最终加法与写回融合。
- **AllReduce**　机内 ReduceScatter 得 S/L，同位卡跨机交换并相加，机内 AllGather。单机跨机发送总计 S。按条带流水，比较独立执行、与上游计算重叠和最后一次本机聚合的代价。下游只消费本地分片时，先证明布局等价再试省掉最后一次 AllGather。

累加顺序可能改变浮点误差。核查累加 dtype、缩放位置、非整除尾部和最终逻辑 rank 映射。用已知 rank 编码输入检测遗漏、重复和错序。

## 6. 决定哪些修改留下

同一输入交替执行基线与候选，每轮取所有参与 rank 中最大的完整操作耗时，再统计中位数与尾延迟。按小消息、生产热点、尾块、路由偏斜、持续并发分别记录。跨主机绝对时间比较需先校准时钟，否则使用各 rank 本地持续时间与共同迭代号。

逐轮检查数据就绪、消费完成、槽位回收及下一代写入。多流和乱序分块各自追踪代次，验证慢 rank、连续复用、不同尾块长度和空贡献者。最后回到真实框架核实选路、模型精度、吞吐、时延和未改阶段的回归。局部提速没有传导时，先排查拷贝、排队、重叠损失和算子命中率，再决定保留范围。
