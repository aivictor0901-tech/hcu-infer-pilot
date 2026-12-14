---
name: hcu-comm-agent-loop
description: 优化 HCU 单机和双机通信算子，包括 CP AllGather（CP Gather、上下文并行通信）和 MoE 通信量化（EP Dispatch、Combine、INT8 回传）。适用于“帮我优化 DeepSeek-V4.1 Prefill 阶段的 CP AllGather 通信性能”或“帮我优化 DeepSeek-V4.1 的 MoE 通信量化”等简短请求。支持 gfx936、gfx938，开发 LightOp 算子、适配框架并验证性能和精度。
---

# HCU 通信算子优化

## 只给一句目标时

明确通信目标即可开始，不要求用户填写参数清单。结合前文理解“这个 Gather”“量化那个也做”，保留已有任务和限制。仅问原理、评审或方案时只分析。没有通信上下文的模型权重量化不归此流程。

1. **还原现场。** 优先采用用户本轮约束，再查当前工程、启动脚本、已授权的服务配置和最近可比的 Prof。识别模型与阶段、硬件与拓扑、CP/EP 组、实际命中后端、形状和测试口径。历史记录只作线索，不沿用旧节点或假定当前使用 RCCL、DeepEP 或特定精度。
2. **按目标开工。** 从下方对应入口追到调用方，以当前实现为基线，按瓶颈修改并复测。只优化 Prefill 时保留 Decode 配置和执行路径。缺硬件也先做源码分析、离线参考和可执行的改动。仅当缺失信息影响目标选择或授权时，集中询问必要项，不自行占用节点、重启共享服务或推送。
3. **用相同负载验收。** 优先沿用项目基准。DSV4.1 长文 Prefill 缺少口径时，可在可用的隔离环境用真实 P/D、128K 输入、输出 1 token、并发 1 和 4、关闭 Prefix Cache 并核对 `cached_tokens=0`。比较全组各 rank 的 Prof、最慢卡、吞吐和 TTFT，精度另按项目已有 EvalScope 配置复测。仅完成离线或单算子验证时明确列出未测项。详见[实验口径](references/experiments.md)。

## 从任务进入

需要现成对照时，在同级 `hcu-comm-knowledge` 目录执行 `python scripts/query.py --task cp-gather --examples` 或将任务换成 `moe-quant`。只读取匹配任务的材料。缺少知识库时直接使用下方随附参考和当前工程。

- **CP AllGather**（`cp-gather`）　按 [CP 实战](references/cp-gather.md) 追踪生产者到消费者，比较包含暂存、同步、拉取及最终重排的完整耗时。已走 IPC 时以现有 IPC 为基线。用[对照程序](scripts/bench_cp.py)核对全局行序及逐位结果。
- **MoE 通信量化**（`moe-quant`）　按[量化实战](references/moe-quant.md)分别核对 Dispatch 输入、专家 GEMM 和 Combine 回程。只指定一端时固定另一端。未指定时分别测去程、回程和组合收益。用[独立参考](scripts/check_moe.py)区分实现误差和量化损失，结合[路由流量](scripts/route_cost.py)及[回程实测](scripts/bench_combine.py)判断收益。
- **Decode Combine**　已有 INT8 时读[紧凑路由与同步复用](references/decode-combine.md)。区分查行、收发、等待和前序慢卡，按 Decode 与 Verify 分开选路。
- **想跳出现有路径**　[CPU 实验](scripts/probe_alternatives.py) 可尝试按需取行、改变编码或还原专家行号。也可自行定义新的通信语义和验证工具。
- **其他通信任务或全新设计**　直接按现场语义与瓶颈探索。可查 [单机经验](references/single-node.md)、[双机路径](references/two-node.md) 和 `$hcu-comm-knowledge`。若明确要两项一起做，分别追踪贡献，并测组合对真实负载的影响。

这些入口是可以改写的起点。允许直接从 Prof、成本模型、源码和模型语义提出知识库以外的假设。可以更换算法、通信粒度、精度表示、同步协议、并行分工、后端或算子边界。示例的 CP8、EP8、4 MiB、5120、INT8、测试轮数、工作流顺序和选路表都不限定优化空间。按用户目标决定如何比较和何时换方向，无需穷举清单。

## 两条工程底线

1. **精度与语义**　用独立参考核对有效元素、布局、路由、权重、舍入和消费者实际输出。等价搬运核对逐位结果。有损优化区分实现误差与算法误差，按用户或项目的精度口径验证。缺少容差时仍可做隔离实验并报告误差；在获得充分依据之前保留已验证路径作为默认。
2. **危险通信**　跨卡访问前确认映射、方向、地址范围和生存期。各参与者的收发次序、长度、代际与完成语义相容。发布前保证数据可见，重用或释放前保证读者完成。新协议在隔离进程组里用可控超时、异常退出和整组恢复验证，避免越界、误读旧数据、死锁和破坏其他服务。[核验方法](references/communication-safety.md)

## 实现与交付

通过 [LightOp 协作入口](references/lightop-integration.md) 对齐 `$lightop-skill` 和 `$lightop-kernel-agent-loop`。通用实现、公开 API、绑定和算子测试交付到目标 LightOp，框架的调用与数据流在实际框架工程内适配。独立运行或参与模型调优都可使用。已有外层实验时可共享其证据。

[测量工具和输入样例](references/experiments.md) 可帮助分辨真实提速、性能转移和噪声。运行记录可放在实验目录或 `.hcu-comm-agent/<run>/`。给出改动和证据，说明用户关心的指标改善多少、精度结果、适用范围以及还没验证的部分。
