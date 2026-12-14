---
name: hcu-comm-knowledge
description: 检索 gfx936、gfx938 通信算子源码、优化方法和验证案例。按单机、双机 HyLink、InfiniBand 或其他 RDMA 路径查询 CP、EP、IPC、RCCL 与 LightOp 的实现依据，为性能优化提供可测候选。
---

# HCU 通信知识检索

索引用于启发算法和复现实验。使用者可以修改、替换或跳过任何示例，直接探索新思路。先识别任务属于哪种算子、目标架构与实际跨机载荷。把“通信库能用”“运行时走了哪条路”“实测是否更快”分开回答。需要实现或迭代优化时把证据交给 `$hcu-comm-agent-loop` 或当前执行者。

从本目录使用 [离线查询](scripts/query.py)，参数可省略。多个关键词取交集。可按需要给自己的资料增加任意算子和链路标签，使用 `--op` 和 `--route` 查找，条目优先于未标标签的通用方法。仅依赖 Python 3.10+ 标准库。

~~~bash
python scripts/query.py --task cp-gather --examples
python scripts/query.py --task moe-quant --examples
python scripts/query.py --op combine --route single compact
python scripts/query.py --arch gfx936 --route ib --op combine
python scripts/query.py --arch gfx938 --route hylink --op allgather
python scripts/query.py --op dispatch --route rdma --json
python scripts/query.py --local --arch gfx936 IPC
~~~

- 加上 `--examples` 查询可运行的实验卡，包含源码定位、离线命令与预期观察。示例的工作目录为同级 `hcu-comm-agent-loop`，仅用 Python 标准库。查询只展示资料，不自动执行返回的代码。单独使用本知识库时也能阅读源码位置、计算方法与预期信号。
- [索引](assets/knowledge.json) 包含固定版本源码、手册定位和优化候选。可按 `single / ib / rdma / hylink / mixed / unknown` 查询。指单次 collective 的实际路径。`ib` 也会给出适用的通用 RDMA 方法。查不到具体链路时优先查 `unknown`。不要根据集群名称或 `RCCL` 推断传输。
- [构建与证据](references/platforms.md) 区分两款目标的构建、能力与验证。[后端与接口](references/hcu-communication-repos.md) 比较 LightOp、DeepEP、MegaMoE。[框架案例](references/dsv41.md) 定位 DSV4.1 的调用条件。[扩展方法](references/optimization-cases.md) 将现有实现边界转成优化实验。
- 只在需要时用 `--local` 加载 `HCU_COMM_LOCAL_INDEX` 指向的本地 JSON。可选索引沿用同一字段。离线包不包含内部资料。没有本地索引时仍返回内置结果。查询不下载原文。
- Decode 回程已量化或 fence 异常时，参考[星火 X3 的 Combine 对照](references/decode-combine.md)，区分查行、提前发布和前序慢卡。
- 交给执行者的内容包括源码位置与版本、为何可能提速、需改变哪些数据流、最小对照和如何证伪。共享方法可在两种架构上尝试。引用历史性能时保留同机型、版本、形状、输出布局与测试层次。
