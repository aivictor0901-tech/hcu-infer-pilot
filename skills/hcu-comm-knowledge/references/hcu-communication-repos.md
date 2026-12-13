# 通信算子提交目标与参考实现

2026-12-13 静态快照。以实际任务指定的仓库和部署版本为准。先识别模型阶段、执行分支、参与组和版本，再查以下入口。默认不启用其他后端。

## 算子交付给 HYGON-AI/lightop

[上游合并记录](https://github.com/HYGON-AI/lightop/commit/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd) 包含 PR #245 和 fbd25a7。以目标仓库最新规范为准。优先复用 [Python 接口](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/python/lightop/communication/__init__.py#L6-L23) 中的 IpcPeerBuffer、MoeInt8Combine、VocabEmbeddingExchange、MultinodeAllGather。新调用用公开通用名，保留兼容名供老部署使用。不要把历史功能重新提交。

1. 对照 SGLang 调用条件、Python 参数、[C++ 绑定](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/csrc/pybind/export.cpp#L2529-L2559)、csrc/kernels/communication 和[测试](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/test/ci_tests/test_communication.py#L237-L258)。单机、多机和是否构建 RCCL 支持分别确认。
2. [ipc_comm.cu](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/csrc/kernels/communication/ipc_comm.cu#L25) 还有独立的 C 接口及同名同步核。与 [ipc_barrier.cu](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/csrc/kernels/communication/ipc_barrier.cu#L14) 的 peers、local、rank、ranks 版本分开识别。Prof 符号被裁短时，需要调用方或关联 ID 佐证。
3. 该提交 [setup.py](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/setup.py#L562-L569) 两次列出通信目录。在做构建前检查实际生成的编译单元是否去重，未实测前不推断编译会失败。新增算子核对命名、参数和校验、设备与流、fallback、相同输入的独立参考、单测、性能对照和框架回归。对应测试随功能一并提交。
4. LightOp 为新增通用算子的默认交付仓库。SGLang 保留模型条件、布局选择、后端调用、回退和生存期管理。两个 QAQhh 仓库可用于理解行为、做对照和定位；如要引用上游代码，先核对来源及目标仓库的许可证和归属要求。

## 三套 INT8 Combine 的差别

下表按 hidden=5120 计算。数值仅包括该份 INT8 及 FP32 scale，未计协议、对齐、元数据或信令。每份对应的归约单位不同，不能用单份字节数给三个实现排性能顺序。

| 路径 | 回传单位 | Scale | 每份有效字节 | 关键证据 |
|---|---|---|---:|---|
| LightOp，SGLang 8c18b27d 的 P 端 EP8 特定路径 | 同一 token 在一个参与专家 rank 的加权部分和 | per_token=True，行宽 5120 时 1 个，库默认按 256 分组 | 5,124 | [选项](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/python/lightop/communication/moe_int8_combine.py#L17-L44)、[发送核](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/csrc/kernels/communication/moe_int8_combine.cu#L119-L206) |
| QAQhh MegaMoE 14c4650e 新增的可选原语 | 同一 token 在一个参与专家 rank 的加权部分和 | 每 256 一组，20 个 | 5,200 | [归约和量化](https://github.com/QAQhh/DeepGEMM-megamoe-w8a8/blob/14c4650e144de69a2a25fdb5d3ad952cb088a47a/megamoe/dcu_megamoe_opt/csrc/kernels/w4a8_route.cu#L717-L791)、[绑定](https://github.com/QAQhh/DeepGEMM-megamoe-w8a8/blob/14c4650e144de69a2a25fdb5d3ad952cb088a47a/megamoe/dcu_megamoe_opt/csrc/kernels/w4a8_route.cu#L1603-L1631) |
| QAQhh DeepEP ef18ac92 低延迟 Combine，显式 quant_type=1 | 每个专家的结果行，接收端结合路由权重归约 | 每 128 一组，40 个 | 5,280 | [组宽](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/csrc/kernels/configs.cuh#L29)、[发送端](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/csrc/kernels/internode_ll.cu#L756-L831)、[接收端](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/csrc/kernels/internode_ll.cu#L1163-L1181) |

### QAQhh/DeepGEMM-megamoe-w8a8

- 名称带 W8A8，实际还包含 [W4A8 构建](https://github.com/QAQhh/DeepGEMM-megamoe-w8a8/blob/14c4650e144de69a2a25fdb5d3ad952cb088a47a/setup.py#L172-L202)。同一份 w4a8_route.cu 编成 w4a8_ext 和 w4a8_route_ext，后者设置 W4A8_ROUTE_ONLY 并导出 send_int8_partials 和 receive_int8_partials。核对导入对象和调用点，不能仅看仓库里有没有该符号。
- 对照 SGLang 的 mega_moe.py 及 hcu_prefill_int8_combine.py。命中时经输入暂存或量化、[rank_barrier](https://github.com/QAQhh/DeepGEMM-megamoe-w8a8/blob/14c4650e144de69a2a25fdb5d3ad952cb088a47a/megamoe/dcu_megamoe_opt/K3_fused/k3_fused.py#L131-L160)、[count_routes 与 gather_routes](https://github.com/QAQhh/DeepGEMM-megamoe-w8a8/blob/14c4650e144de69a2a25fdb5d3ad952cb088a47a/megamoe/dcu_megamoe_opt/csrc/kernels/w4a8_route.cu#L397-L461)、两次 [megamoe.w4a8.grouped_gemm](https://github.com/QAQhh/DeepGEMM-megamoe-w8a8/blob/14c4650e144de69a2a25fdb5d3ad952cb088a47a/megamoe/w4a8.py#L51-L69) 及中间激活，最后调用 LightOp Combine。该版本 grouped_gemm 进入 w4a8_ext.gemm。拆开记录启动选项、权重预处理和实际 GEMM 扩展。
- 可验证假设。此处框架显式 inverse.fill_(-1)，上述 gather_routes 也调用[元数据清理核](https://github.com/QAQhh/DeepGEMM-megamoe-w8a8/blob/14c4650e144de69a2a25fdb5d3ad952cb088a47a/megamoe/dcu_megamoe_opt/csrc/kernels/w4a8_route.cu#L378-L390)清空 inverse。仅针对已证明实际扩展确实覆盖整块的版本，先测试连续两轮改变有效路由、空 rank、尾块和流顺序，再考虑 A/B。容量 4096、EP8、TopK 6 时写入量为 768 KiB/卡/次，不是已测收益。旧版可能依赖框架初始化。

### QAQhh/DeepEP-das

- [普通 Combine](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/deep_ep/buffer.py#L593-L646) 和 [低延迟 Combine](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/deep_ep/buffer.py#L953-L1009) 分开建档。后者默认 quant_type=0，传 1 才启用 INT8。Dispatch 的 quant_type、quant_group_size 不能说明 Combine 已启用量化。所查 SGLang 8c18b27d 的 token_dispatcher/deepep.py 中两处低延迟 Combine 调用均未显式传 quant_type。
- 参考 [intranode.cu](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/csrc/kernels/intranode.cu) 定位单机队列和同步，参考 [低延迟快路径条件](https://github.com/QAQhh/DeepEP-das/blob/ef18ac92f001c7343f192952eab1e5b354bee3a0/csrc/kernels/internode_ll.cu#L1282-L1316) 核查形状、接收 hook、重叠、统计条件。该仓库 main 的源码不能替代早期 ac3937a4 的 copy5 原生包证据或此前的 normal INT8 实验包。
- 保持模式、路由、权重是否已乘、聚合顺序、数值容差、执行流和后处理的差异可见。跨后端改变分发和回程时只能给出整套比较结论。
