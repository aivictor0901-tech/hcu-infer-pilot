# DSV4.1 条件样例

仅作一张可复核的适配样例。开始前用实际 checkout、wheel 与服务端日志重建条件。

## CP

- SGLang 示例版本 8c18b27d22。沿 python/sglang/srt/layers/dp_attention.py 的 attn_cp_all_gather_into_tensor、layers/utils/hcu_cp_utils.py 的 cp_all_gather_rerange_output、distributed/device_communicators/hcu_prefill_ipc.py 的 try_prefill_ipc_all_gather 查找。标准入口在单机 P、CP8、非捕图、设备一致、连续且满足 4 字节对齐等条件下尝试。常规每 rank 上限 4 MiB，DSpark 辅助分段 8 MiB，Compressor 使用专门的 BF16 展开入口。
- LightOp fbd25a7 的 IpcPeerBuffer 允许同机 2/4/8 rank，不能据此推断框架都走该分支。比较 rank-major 拼接、轮转切分后的 token 顺序和有 gather_index 的尾块映射。每 rank [4096,512] BF16 恰好 4 MiB，[4096,5120] BF16 为 40 MiB；后者直接走常规整块入口超限，检查是否另有切分。比较原生收集加重排和整条暂存、同步、拉取流程，包含最终输出。
- 从 Engram、SWA、Compressor、DSpark、末尾 hidden 五处分别采集调用形状。BF16 展开应与已经舍入 BF16 再转 FP32 的结果逐位比较。词表交换只有持有该词表行的 rank 写目标位置，区别于 Engram 哈希收集。不能把所有共享的 copy 或 barrier 都归到 CP。
- 单缓冲可能含第二次同步。原生双缓冲依赖所有 rank 按顺序发布下一轮才可回收旧槽。确认等候上轮事件、当前流、数据写完以后发布以及对端读取结束的先后关系。跨节点不默认使用普通 HIP IPC。

## EP

- 查 layers/moe/mega_moe.py 与 hcu_prefill_int8_combine.py。该路径要求 P、EP8、hidden=5120、topk=6、激活 clamp、非捕图及相应开关与分组条件。关闭候选可能回退到其他 MegaMoE 路径，不能假定回退必为 DeepEP。
- 固定 MegaMoE dispatch、W4A8 grouped GEMM、路由和专家位置。参阅[目标仓库和后端源码](hcu-communication-repos.md)，区分独立 deep_gemm 包和 megamoe.w4a8.grouped_gemm。专家卡内为相同 token 先加权合并，跟踪 FP32 累加、BF16 舍入、absmax、最小 scale、取整与饱和，接收端再去重、反量化和加 shared expert。每个参与 rank 的一行有 5120 个 INT8 值，整行 1 个 FP32 scale 为 5124 B，256 分组为 5200 B。每行只少 76 B，归因还要检查发送核切分、归约、屏障和接收。调用方需要在复用前同步，空 rank 也要参与。
- 此 LightOp API 默认分组。per_token=True 仅在 hidden=5120 时选择整行。DeepEP 普通模式、低延迟模式、实验包、原生包各按具体版本验证；不把 dispatch 量化选项套给 combine。切换 dispatch 时检查 handle、逆路由、权重是否已乘、重复路由、offset、padding 和事件。若一次改变多个阶段，只能报告组合方案。
- 真实 P/D 性能样例为 128K 输入、输出 1、并发 1/4、PC 关闭且 cached_tokens=0，保持 SWA 容量和切块一致。精度另用同清单同参数，核对长文、通用任务和统计波动。旧日志、合成输入与当前实测分开。
