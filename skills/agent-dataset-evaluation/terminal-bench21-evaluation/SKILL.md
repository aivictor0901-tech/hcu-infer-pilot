---
name: terminal-bench21-evaluation
description: 使用 Harbor 和 Claude Code 对固定版本的 Terminal-Bench 2.1 进行 Agent 任务评测，包含可选环境准备、隔离启动、进度检查、原始 verifier 得分汇总与打包。用于任务成功率评测，不用于模型服务吞吐调优。
---

# Terminal-Bench 2.1 Agent 评测

把评测方法、准备证据和原始结果放进一个独立运行目录。Harbor 在干净的任务容器内运行 Agent，Agent 调用被测模型，题目自带的 verifier 判分。默认将 Harbor、Agent、verifier 放在同一台独立评测节点，与模型 P/D 节点分开；不要把“独立评测节点”误解为改变题目配置的 verifier 共享/独立容器模式。

## 启动提示

用户还没有选择准备模式时，原文展示以下提示，并等待选择；已选择则直接沿用：

> 是否进行完整环境准备？
> **A．完整准备（推荐）**
> **B．复用现有环境，跳过准备**
>
> 跳过准备可能因依赖、网络、资源或接口问题降低评测得分。报告会注明所选模式，并单列环境异常，保留原始 verifier 结果。

两种模式都沿用固定数据集里每题的 CPU、内存、存储、Agent/verifier 超时及验证脚本。完整准备是补齐运行条件，不是增加任务资源或放宽时间限制。本 Skill 不提供自定义资源配置选项。完整准备也不能保证消除任务原有限额下的 OOM；见 [环境准备](references/environment.md)。

## 执行流程

1. **固定输入。** 确定评测节点、数据集 Git revision 或官方发布 digest、全部题目清单、Harbor/Agent 版本、模型标识及服务版本、接口、推理强度、采样与输出预算、尝试次数和并发。内部单轮可每题一次；不要把单轮结果称为官方榜单成绩。完整集题数必须与所选版本的 manifest 核对，不从移动的 `latest` 推断题数。
2. **准备环境。** 按所选模式读 [environment.md](references/environment.md)。A 模式补齐依赖、镜像和网络，并运行独立的合成 smoke task；B 模式只作轻量检查，不安装、拉取镜像或执行完整准备。发现明确故障时先解决，不启动一轮已知会失败的评测。不向 Agent 暴露官方 tests 或 solution。
3. **生成和启动。** 读 [execution.md](references/execution.md)，复制 [配置模板](assets/evaluation.example.json) 到仓库外，填入真实输入。使用 `scripts/tb21.py init/preflight/smoke/run`；脚本面向 Linux 独立评测节点、Python 3.12+、Docker 预制镜像和 Claude Code。其他后端需按固定 Harbor 版本适配，不能假装已有检查覆盖。不要自动修改模型服务源码或启动参数。
4. **监控。** 用 `status` 检查进度、日志和容器。检查异常时记录事实与证据；137 只表示 SIGKILL，不能直接判为 OOM。不要自动清理任务镜像、重跑异常尝试、删除零分或替换已有结果。恢复规则见 execution.md；辅助脚本有重复启动保护，没有自动重试/恢复命令。
5. **汇总交付。** 读 [scoring.md](references/scoring.md)，运行 `summarize` 和 `export`。只依据原始 verifier reward 统计，不追加审查扣分。缺失 reward 保留为缺失，异常另列；未结束时只报进度，不报最终整集得分。交付方法、版本、逐题得分、异常、原始证据位置和 SHA256 清单。

运行数据和密钥放在仓库外。配置只写环境变量名称；报告脱敏，原始日志保持原样并在对外分享前检查。不要将任何实际评测成绩、轨迹、节点地址、凭据或运行归档提交到本 Skill 仓库。
