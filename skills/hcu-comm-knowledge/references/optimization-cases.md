# 从已有实现推导下一轮试验

以下都是对 gfx936 和 gfx938 可分别验证的假设。为每个试验记录完整输入、对照、预期信号和否定条件。需要实现时在 `$hcu-comm-agent-loop` 里查详细的单机及双机方法。

| 现有现象 | 下一步实现 | 什么结果会改变选择 |
|---|---|---|
| 相同字节的 CP Gather 有时更慢 | 将 rank 连续布局与 token 交错布局分桶。把重排和已舍入 BF16 的展开合入 peer pull。连续布局另试去掉 staging | 若省掉的重排不够抵消中间写和 barrier，分布局选路 |
| 框架只让小于指定大小的消息进快路径 | 以完整行作条带，保留 group 内相同的调用顺序，交替复用槽位 | 若小块投递成本随块数线性上升，增大条带或合并多个就绪信号 |
| W4A8 的本机路由绑定组大小 | 提取逻辑与物理 rank 映射、队列容量、专家偏移和尾部参数。保持热门形状特化 | 逆路由或权重应用次数不符先修映射，通用版本慢则保留特化 |
| 发送侧部分归约提前完成，通信仍未开始 | 记录每块最后生产、首条投递、第一份返回、归还时间。将整批 ready 改成每条带的生产与消费依赖 | 最后一个整批屏障还在时，先消除整批依赖再调 CTA |
| 双机同位卡互换 Prof 略快，事件计时持平 | 统计端到端事件范围、每轮最慢 rank，比较平面 RCCL、同位卡及分块重叠。单独测小消息和大块 KV | 若单次获益被长尾淹没，优先调慢卡对、额外同步和跨机副本 |
| IB 多口带宽不均 | 保持专家归属不变，先按卡与 HCA 亲和性分配代理，再按各口实测带宽分条带 | 总带宽升、尾时延变慢时查最慢端口和完成队列。避免用发送完成代替对端可读 |
| HyLink 的跨机远读多卡并发变慢 | 小包比较直接拉取，大包试同位卡仅传一次、机内扩散，保持 rank 逻辑顺序。先确认映射与内存可见性 | 同时看链路字节和本机拷贝。Fabric 后端名字不能证明物理路由或直接访问可用 |
| 两个阶段的计数互相污染 | 先隔离 CP、EP、P/D KV，对比单卡对、并发卡对及全组的载荷增量 | 若只看见建组和通知流量，把结论保留为待确认。继续做与传输无关的布局优化 |

## 参考入口

- [LightOp 跨机分层实现](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/csrc/kernels/communication/multinode_all_gather.cu#L118-L135) 决定现有调用顺序。
- [MegaMoE Fabric 分支](https://github.com/QAQhh/DeepGEMM-megamoe-w8a8/blob/14c4650e144de69a2a25fdb5d3ad952cb088a47a/megamoe/dcu_megamoe_opt/csrc/python_api_hip.cpp#L228-L253) 需结合实际编译选项。
- [DeepEP 跨机调参入口](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/tests/test_internode.py#L200-L260) 用于设计本地与 RDMA 粒度试验。
- [Linux 端口 ABI](https://www.kernel.org/doc/Documentation/ABI/stable/sysfs-class-infiniband) 提供端口类型与计数器字段。硬件路径需结合现场驱动和通信库验证。
