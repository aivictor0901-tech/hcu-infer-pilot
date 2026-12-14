# MoE 通信量化 · 从路由到可测的算法

用户只说“帮我优化 DeepSeek-V4.1 的 MoE 通信量化”时，从当前运行路径开始，不需要用户预选后端或量化粒度。

- **去程**　确认 Dispatch 发出的 dtype、scale 数量、布局和专家 GEMM 实际接受的格式。已有整行 INT8 时，先查重复量化、拷贝、打包和等待。不要把去程支持 INT8 当成回程也支持的证据。
- **回程**　确认路由权重在哪一步相乘、卡内归约与舍入位置、共享专家加法。按支持情况比较原精度、整行及分组量化。已有整行量化时直接以它为基线，不预设切换粒度一定更快。
- **可比性**　回放同一输入、TopK、路由权重、专家放置和 GEMM 后端。分别记录两端含量化与反量化的耗时、字节数和误差。若接口耦合只能同时更换两端，结果标记为组合收益。去程网络投递和 GEMM 需在实际后端验证，模型精度另测。

Decode 的回程已量化时，先查[紧凑路由、元数据复用和同步长尾](decode-combine.md)。下方 EP8、5120 维基准用于比较量化粒度。其他布局先核对后端，尤其是专家行的寻址规则。

## 离线验证一个新想法

在 Skill 目录下运行。示例刻意放入同卡多路、重复专家、无路由和动态范围相差很大的元素。宽度 5 的例子可检验尾组。文件用新的实验目录存放。以下命令按 Bash 给出。

~~~bash
python scripts/check_moe.py --demo --group-size row
python scripts/route_cost.py --demo
python scripts/check_moe.py --example > case.json
python scripts/check_moe.py case.json --group-size row
python scripts/check_moe.py case.json --group-size 2
python scripts/route_cost.py case.json --hidden 5120 --groups row,256,128 --rank-hosts A,B,B
python scripts/bench_combine.py --dry-run --tokens 4096
~~~

[数值工具](../scripts/check_moe.py) 的 case 里每个 token 由 source 和 token 联合标识。activation 是去程量化前数据。routes[] 中每项有 expert、weight、专家下投影行 down。它们是外部输入，工具不模拟专家网络。可选 shared 和 routed_scale 复现融合写回。连续专家编号以 experts_per_rank 分卡，实际 EPLB 或其他映射先显式转换。

- Dispatch 示例用整行对称 INT8 和最近偶数舍入。实际后端先核对量化入口、极小值和舍入。若后端不同，替换参考公式再验证。
- Combine 示例按槽位顺序在每张专家卡对同一 token 加权归约，按目标版本进行 BF16 舍入，按所选粒度取最大绝对值、量化并按来源归并。CPU 参考不能复现所有设备端 FMA 或快速倒数细节。通过 `reference.partials` 定位误差首次出现的位置。
- 将候选真实输出导成 JSON，按需包含 `dispatch` 的 source/token/q/scale 或 `outputs` 的 source/token/values，形状可直接参照 reference 下同名字段。使用 `python scripts/check_moe.py case.json --candidate observed.json --group-size row` 先报告误差。按项目口径给 `--atol`、`--rtol` 后才作通过判定。不要将参考复制成候选作为实现正确性的证据。

[流量估算](../scripts/route_cost.py) 也可读脱敏的紧凑路由。下例里 token 0 的四个槽位分别命中源卡、本机其他卡、对端两张卡。去程按目的机去重或回程按来源机聚合时，跨机副本可从两份变一份，代价是机内二次分发或归约。

~~~json
{"world_size":4,"experts_per_rank":2,"hidden":5120,"rank_hosts":["A","A","B","B"],
 "tokens":[{"source":0,"token":0,"routes":[0,2,4,6]}]}
~~~

remote_slots 计非源卡专家槽位，by_rank 计去重后的 token×目的卡，cross_host_by_rank 和 cross_host_by_host 只算跨机。每一列都代表一种假设下单方向的数据和 scale 逻辑字节。没有计入索引、padding、信号、转发或重传。真正的链路负载要查运行时。

## 尝试其他编码

`python scripts/probe_alternatives.py codec` 实际对同一行做有符号对称 INT4、INT8、打包和解包。`--values` 可替换输入。演示把 4 bit 的低半字节放在前面，按原长度去掉末尾 padding。观察 payload_hex、包含 FP32 scale 的字节数与还原误差。此参考使用最近偶数舍入，适合测试编码假设。接回模型时结合权重、误差分布、消费者如何解码和解码开销设计验证，不能仅用带宽比例预测收益。

## 可直接调用的 Combine 基准

在已授权的单机八卡隔离作业上使用当前 LightOp API。新实验使用新的文件名。

~~~bash
timeout -k 20s 360s torchrun --standalone --nproc-per-node=8 scripts/bench_combine.py --tokens 4096 --rounds 7 --iters 20 --output combine.json
python scripts/compare_runs.py combine.json
~~~

[基准源码](../scripts/bench_combine.py) 的基线为 256 元素一组，候选为 5120 维共用一个 scale。两边均测发送、同步、接收、共享专家写回和复用屏障。确定性 EP8、top-k 6 路由仅供复现该 API。检查每种实现与独立同算法参考的误差，同时比较未量化的 BF16 部分和路径。详见 `combine.json.metrics.json`。只有给出合适的 `--max-quant-error`，才判定是否符合该样例的最大绝对量化误差目标。它不代替业务精度。

## 把现象变成新设计

| 入口 | 可直接拿去试的对照 |
|---|---|
| [MegaMoE W4A8 去程](https://github.com/QAQhh/DeepGEMM-megamoe-w8a8/blob/14c4650e144de69a2a25fdb5d3ad952cb088a47a/megamoe/dcu_megamoe_opt/csrc/kernels/w4a8_route.cu#L413-L461) | 跟踪激活、scale、路由索引及 GEMM 的消费位置。试一次量化复用、只发送有效行、改变传输布局或上下游融合。变更去程粒度时连同点积缩放一起验证 |
| [LightOp 接口](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/python/lightop/communication/moe_int8_combine.py#L27-L144) | 核对实际 tiles 和命中的内核。改变格式时同时计算缓冲、指针对齐和接收寻址。受支持形状之外可扩写接口 |
| [加权、量化和接收](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/csrc/kernels/communication/moe_int8_combine.cu#L42-L298) | 分别改变卡内归约位置、量化粒度、跨 wave 工作量、发送和接收并发。比较全行、分段、混合精度或其他编码，按误差和实际收益选取 |
| [DeepEP 跨机入口](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/tests/test_internode.py#L200-L260) | 看就绪信号是否真的提前首包投递。可比较按主机聚合、完整条带流水、转发节点选择等方式。区分本机 HyLink 和实际跨机链路 |

用原始路由做归因，再用真实模型验证。记录去程、回程、专家 GEMM 及重叠对总时间的影响。INT8 与这两个粒度只是对照点。如果更适合换编码、移动计算或减少通信，可以换整套参考和实验。
