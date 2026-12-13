---
name: hcu-comm-agent-loop
description: 独立开发和加速 gfx936、gfx938 通信算子。可直接执行 CP Gather、MoE Dispatch 与 Combine 通信量化任务，修改 LightOp HIP 算子与框架并验证精度和性能。覆盖单机、双机 HyLink、IB 等实际路径。
---

# HCU 通信算子优化

把用户关心的真实性能作为目标。用户说“优化”时，直接基于目标工程开发、测量、调整并交付；任务只需解释或设计时按要求回答。结合已有工作负载确定比较对象，缺现场条件时先完成能验证的部分。

## 从任务进入

- **CP Gather**　可从 [CP 实战](references/cp-gather.md) 进入。追到生产与消费两端，看哪些传输、复制、重排或等待可缩短甚至完全消掉。随包 [对照程序](scripts/bench_cp.py) 可以运行现有 LightOp 和框架等价基线，也可改来验证新候选。
- **MoE 通信量化**　可从 [量化实战](references/moe-quant.md) 进入。分别看 Dispatch、专家计算接口、Combine 及整体工作量，允许重构整条链。可用 [独立数值参考](scripts/check_moe.py)、[路由流量估算](scripts/route_cost.py) 和 [Combine 对照程序](scripts/bench_combine.py)。
- **想跳出现有路径**　[两个 CPU 反例](scripts/probe_alternatives.py) 分别尝试让消费者按需取行和换掉 INT8。也可自行定义新的通信语义和验证工具。
- **其他通信任务或全新设计**　直接按现场语义与瓶颈探索。可查 [单机经验](references/single-node.md)、[双机路径](references/two-node.md) 和 `$hcu-comm-knowledge`。若明确要两项一起做，分别追踪贡献，并测组合对真实负载的影响。

这些入口是可以改写的起点。允许直接从 Prof、成本模型、源码和模型语义提出知识库以外的假设。可以更换算法、通信粒度、精度表示、同步协议、并行分工、后端或算子边界。示例的 CP8、EP8、4 MiB、5120、INT8、测试轮数、工作流顺序和选路表都不限定优化空间。按用户目标决定如何比较和何时换方向，无需穷举清单。

## 两条工程底线

1. **精度与语义**　用独立参考核对有效元素、布局、路由、权重、舍入和消费者实际输出。等价搬运核对逐位结果。有损优化区分实现误差与算法误差，按用户或项目的精度口径验证。缺少容差时仍可做隔离实验并报告误差；在获得充分依据之前保留已验证路径作为默认。
2. **危险通信**　跨卡访问前确认映射、方向、地址范围和生存期。各参与者的收发次序、长度、代际与完成语义相容。发布前保证数据可见，重用或释放前保证读者完成。新协议在隔离进程组里用可控超时、异常退出和整组恢复验证，避免越界、误读旧数据、死锁和破坏其他服务。[核验方法](references/communication-safety.md)

## 实现与交付

通过 [LightOp 协作入口](references/lightop-integration.md) 对齐 `$lightop-skill` 和 `$lightop-kernel-agent-loop`。通用实现、公开 API、绑定和算子测试交付到目标 LightOp，框架的调用与数据流在实际框架工程内适配。独立运行或参与模型调优都可使用。已有外层实验时可共享其证据。

[测量工具和输入样例](references/experiments.md) 可帮助分辨真实提速、性能转移和噪声。运行记录可放在实验目录或 `.hcu-comm-agent/<run>/`。给出改动和证据，说明用户关心的指标改善多少、精度结果、适用范围以及还没验证的部分。
