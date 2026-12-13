# 实验输入、性能对照与交付

## 自由探索

规划脚本是辅助工具。可以直接提出新的通信方式，无需先拿到某个推荐结果。`op` 可以写 cp-gather、moe-quant 或自由命名的操作。`hypotheses` 可写入自拟方案，例如 `["消费者按需远读，省掉全量物化"]`。脚本原样保留，`experiments` 为可选参考。遇到超出脚本能力的情形，直接为候选建立合适的对照。

## 按载荷规划

可以给 `python scripts/plan_experiment.py evidence.json` 一份当前操作的观测记录。每个进程组、阶段和消息桶分别生成。**脚本归纳传入的证据，不会探测硬件。** 以下仅演示格式。

~~~json
{
  "arch": "gfx936", "op": "allgather", "hosts": 2,
  "paths": [
    {"cross_host": true, "transport": "rdma", "traffic_verified": true, "link_layer": "InfiniBand"}
  ]
}
~~~

- `hosts` 取此次 collective 的物理主机数 1 或 2。`op` 可取 allgather、embedding、dispatch、combine、reducescatter、allreduce。测到的本机转发可标 `cross_host=false`，分类只看跨机载荷。
- `traffic_verified` 指路由日志、隔离对照与链路活动能相互印证。只有端口配置或环境变量，填 false。保留原始证据文件。RDMA 使用 `transport=rdma`，从参与传输的端口填 `link_layer`。明确 InfiniBand 才归入 ib。Ethernet 或未核实链路层归入 rdma。
- HyLink 使用 `transport=hylink`，补 `topology_verified=true` 表示确认跨机有向路径，`direct_verified=true` 还需要确认跨机数据、控制区映射和读写可见性。能用 HyLink 不自动等于可用直接访存。
- 分别记录每一类已观察的跨机载荷。不同路径可标 mixed，再分开复测。证据不能归类则输出 unknown，给出判别试验和独立于链路的候选。拿输出 `knowledge_args` 作为配套知识 Skill 的 `scripts/query.py` 参数。

## 从 Prof 选出值得改的部分

单独采 Prof 和不带 Prof 的性能数据。用统一的 rank、调用序号、层、step、stream 及必要的 epoch 标记对齐。按进组、生产结束、发布、收发、消费、回收建立时间线。跨机时间戳需先校时或改用各机局部相对耗时和事件因果。屏障等得最长的 rank 可能最早到达。

`scripts/audit_trace.py` 支持含 traceEvents 的 Chrome JSON、gzip 或 ZIP。每份独立实验一个目录，rank 编号取文件名 TP-0、rank0 或 pid 内 TP00 等标注。两机的 TP 号若重复，先映射到全组唯一的 rank。工具清点已知 LightOp 通信符号及部分历史符号。缺 rank 或缺指定符号时 `--strict` 返回 2。RCCL 和 DeepEP 另按真实符号、流与范围分析。多流相加、各卡相加、单个共享屏障都不能作为请求耗时。

## 速度对照

用相同输入、卡组、拓扑、进程绑定、路由和最终布局，预热后交替运行对照与候选。把暂存、同步、收发、重排、反量化和最终消费需要的等待都放进计时范围。多流用结束事件汇合。每轮各 rank 使用相同调用次数，记录每次的平均微秒数。按时间对应的轮次配对，避免把整段 A 再整段 B 当成交替测试。以下数字是两轮合成示例，不能当作性能结论。

~~~json
{
  "arch":"gfx938", "route":"hylink", "case":"CP2 BF16 interleave sample",
  "world_size":2, "correct":true,
  "baseline_us":[[120,124],[125,122]],
  "candidate_us":[[114,112],[110,115]]
}
~~~

`python scripts/compare_runs.py paired.json` 每轮先取最慢 rank，分别算 P50、P95、配对差中位数、胜场和自举区间。候选减基线为负代表更快。耗时变化与加速比分开。正确性字段为 true、false 或 null，数值来自外部对照。默认建议 7 轮起评，可按预算和噪声用 `--min-pairs` 配置。keep、retest、reject 是一套偏重稳定时延的统计建议，只反映当前样例。可按用户目标改用吞吐、关键路径、P99、显存或组合目标，选择不同的实验和判优方法。样本相关、负载漂移和小样本会削弱统计解释。

## 聚焦收益

- 同一布局和 dtype 下的拷贝优先逐位比较。归约、量化分别核对独立参考的中间值和原精度结果。测试空 rank、无效/重复路由、非整除尾块、慢读者、不同流与反复回绕。按真实任务选择端到端精度集。
- 复测命中率与调用频率。只统计通信核时区分 GPU 工作与等待，估算总影响时扣掉能被其他工作覆盖的部分。慢时先看队列、主机同步、额外内存和排序开销。
- DSV4.1 的长文冷请求可复用真实 P→KV→D、输入 128K、输出 1 token、并发 1/4 的历史对照设计。对齐分块、SWA、缓存策略和专家放置，验证 cached_tokens=0。只有算子测试范围时单独标注。要求 Decode 不动时保留原服务和参数，分清代码未改与性能已验证。
- 建议每轮保存候选源码差异、构建标识、计时边界、原始 paired.json、精度、Prof 和决策，按业务重要形状加权。选择常用形状的赢家，其他形状可走不同实现。
