# gfx936 与 gfx938 的通信适配

记录芯片架构、实际加载的动态库、构建目标、DTK、进程与物理卡映射。架构可从已有设备日志的架构名、PyTorch 的 gcnArchName 或 rocminfo 核对。不要依赖机器别名推断架构。

| 检查 | gfx936 | gfx938 |
|---|---|---|
| LightOp 构建 | 核对 PYTORCH_ROCM_ARCH 和最终目标中包含 gfx936 | 核对工具链支持和最终目标中包含 gfx938 |
| MegaMoE 构建 | 对照固定版本的 MEGAMOE_DCU_ARCH=gfx936。W8A8 特定形状的说明不能决定 W4A8 是否命中 | 该版本参数默认 gfx938，仍要核对编译日志和已加载的扩展 |
| 证据 | 分别记录 CP 单测与实际 Prefill 的布局、路由和时延 | 首先核验目标卡算子结果。服务指标只引用本架构同版本的完整实测 |

[LightOp 构建代码](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/setup.py#L51-L61) · [MegaMoE 架构选择](https://github.com/QAQhh/DeepGEMM-megamoe-w8a8/blob/14c4650e144de69a2a25fdb5d3ad952cb088a47a/setup.py#L39-L43)

## 两种目标分别执行的检查

- 先核实 P2P 通路、进程间 IPC 映射、发布后读取和缓冲回收。检查每个有向卡对，区分链路可达、单独带宽和八卡争用。
- CP 对照组计入下游所需的重排，候选计入暂存、屏障和 pull。用包含目标卡型、并行组、数据布局、尺寸和精度的键保存测量。
- EP 固定路由并核对本卡专家加权和、舍入、scale、反量化与写回。对比 Dispatch 和 Combine 时分别记录运行分支、等待和流依赖。
- 对等分 Ring AllReduce，每卡输入 S 字节，两个阶段合计每卡发送和接收各 2(N−1)S/N。八卡每个方向都是 1.75S。CP AllGather 和 EP 回传应按各自的语义另算。
