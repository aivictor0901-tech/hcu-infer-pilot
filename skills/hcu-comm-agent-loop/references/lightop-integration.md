# 通信 Agent 如何使用 LightOp

**所有权。** 通信 Agent 负责优化目标、拓扑选路、跨卡算法、框架适配与结果判断。通用 HIP Kernel、Python 包装、绑定、构建和对应的正确性测试进入目标 LightOp。SGLang 保留模型条件、进程组、调度与回退。运行记录放到实验目录。

## 读取协作入口

先运行 `python scripts/resolve_lightop.py`，可用 `--root` 指定用户的实际 Skill 目录或总仓。脚本只列出文件与声明，不执行外部脚本。**读实际文件**，先采用用户明确指定且与 checkout 匹配的版本。不同来源的同名入口要核对版本和路径。

| 场景 | 读取顺序 | 用到的规则 |
|---|---|---|
| 新实现或改 API | [用户指定的 LightOp Skill 集合](https://github.com/Sherlolo/hcu-infer-pilot/blob/main/skills/lightop-skills) 对应的本机 `$lightop-skill` → `references/lightop-integration.md` → 对应算子源码 | 文件名、算子名、公开 Python 接口、绑定、导出、分类和 CI |
| 调内核 | [用户指定的 HIP 优化入口](https://github.com/Sherlolo/hcu-infer-pilot/tree/main/skills/lightop-kernel-agent-loop) 对应的 `$lightop-kernel-agent-loop` → `references/full-workflow.md` 和 `references/hip-optimization-rules.md` 的相关章节 | 基线、编译、资源、同卡计时、ISA、消融 |
| 查同类算子或性能计数 | 需要时查 `$lightop-kernel-knowledge`、`$dcu-profiler-report` | 定位实际 dispatch、计数器与证据 |

仓库中的 `skills/lightop-skills` 是子模块。若安装名实际指向 Humanize 运行时，只复用合适的规范和分析方法，不再开启另一个迭代循环。找不到外部 Skill 时沿用下述最小规范，注明实际采用来源。独立运行只需要当前入口和目标工程。

## 从源码到可测产物

1. 在目标 checkout 对照 [communication 包](https://github.com/HYGON-AI/lightop/tree/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/python/lightop/communication) 和 [原生实现](https://github.com/HYGON-AI/lightop/tree/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/csrc/kernels/communication)。从相近 Python 调用逆查到导出、注册、dispatch、HIP 内核和构建文件。按当前树确定具体位置。
2. 沿用现有 `communication` 分类。可由 P/D 复用的接口按动作和数据语义命名，如 `ipc_all_gather`、`moe_int8_combine`，避免模型、节点和阶段后缀。文件用项目已有的 snake_case，内部 kernel 的特化尽量在同一算子文件复用。扩展已有参数保持旧调用可用。检查原地写入、dtype、shape、stride、对齐、别名、设备、当前流、handle 所有权和可选符号缺失。
3. 核验绑定和导出，固定版本可从 [csrc/pybind/export.cpp](https://github.com/HYGON-AI/lightop/blob/902e1d7bd599d78b5bff92c0cd6d3c3b344e39bd/csrc/pybind/export.cpp)、通信头、Python 子包、顶层导入、`setup.py` 追踪。测试优先扩展现有 `test/ci_tests/` 用例或目标仓实际入口。每项新增算子或扩展和对应测试放在一起。独立参考不调用被测内核。不要将调优日志、临时产物、用户输入或 Agent 文件放入 LightOp。
4. 使用 checkout 支持的构建方式重新编译，核对目标 gfx、DTK、Torch、ABI、源码提交和未提交补丁。记录 wheel 或动态库哈希，新进程核对实际导入、执行符号及各 rank 一致性。版本或后端不一致时先排除旧包问题。用本地源码和目标二进制复核依赖、公开 API、测试收集、兼容及产物身份。
5. 框架给出 group、逻辑 rank、布局、张量、流、消费点和动态形状。按组一致决定实现，能力表可缓存，避免逐层 CPU 同步。热路径使用已验证的映射、预分配与事件。捕图与普通执行分别测试地址稳定性和重放。协议失配时整组退出并从稳定状态恢复，避免有的 rank 已发消息而另一些改走不同 collective。
6. 保留原实现的可选入口。最少覆盖正常路径、边界和回退。算子目标看逐 rank 正确性、最慢 rank 和长尾。框架目标再测调用频次、额外同步、临时显存、吞吐、精度及共享 Decode 调用。
