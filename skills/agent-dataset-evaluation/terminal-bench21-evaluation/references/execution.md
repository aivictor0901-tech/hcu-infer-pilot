# 固定输入、启动与恢复

## 输入与目录

在用户指定的独立评测节点执行。脚本本身只依赖 Python 标准库；指定的 runtime Python 还需要固定版本的 Harbor。提供的 helper 首先支持 Docker 预制镜像、Linux 任务和 Claude Code。需要本地构建、Compose 多容器、其他 Agent 或 Hub package 的版本特性时，使用所选 Harbor 的原生接口显式适配，并维持同一计分和资源约束；helper 遇到不支持的任务会停止。

将官方数据集检出到不可变的完整 Git commit，核对所选发布对应的题目清单。Hub 发布可以先按官方 digest 下载，再定位其对应的 Git 快照；不能直接把不明来源导出目录写成官方固定版本。模板中的 89 是需要与选定版本核对的预期值，不是运行时删题补题的依据。`init` 要求任务目录干净，记录所有题目文件 SHA256、原始资源/超时和镜像引用；不会执行 solution。

将 assets/evaluation.example.json 复制到仓库外，填好全部占位信息。`mode` 为 `full` 或 `reuse`；本 Skill 不提供资源/超时覆盖字段，拼错和未知配置字段会报错。`attempts` 表示每题尝试数；`concurrency` 是最多同时运行的 trial 数。`agent.reasoning_effort` 必须明确，示例中的 max 不是所有模型的默认推荐值。`method` 记录真实的模型版本、采样、输出预算和网关参数；helper 不会替用户修改服务或推测服务设置。

`agent.env` 是“容器内变量名 → 宿主机变量名”，不写变量值。除接口和密钥外，只有确认当前 Agent 支持且本轮需要的非资源参数才加入，例如输出预算的环境变量；实际值通过外部环境提供并在 method 中记录。不要通过此映射偷偷增加资源/超时或改变 verifier。

```bash
# 所有路径为示例。密钥由外部秘密管理或当前 shell 提供，不写入配置/仓库。
export TB21_BASE_URL='https://your-anthropic-compatible-endpoint.example'
# TB21_API_KEY 必须已由外部环境设置。
SKILL=/path/to/terminal-bench21-evaluation
RUN=/srv/evaluations/tb21-run-unique-id

python3 "$SKILL/scripts/tb21.py" init --config /srv/evaluations/evaluation.json --run-dir "$RUN"
python3 "$SKILL/scripts/tb21.py" preflight --run-dir "$RUN"
# 仅 A/full 模式：
python3 "$SKILL/scripts/tb21.py" smoke --run-dir "$RUN"
```

完整准备前按 environment.md 配置真正覆盖固定题目依赖的 `probes`。空 probes 不能通过 A 模式；缺失依赖时先补齐固定运行条件。smoke 仅写随机内容到文件，由合成 verifier 检查；不执行任何官方题目、不计入尝试数。失败日志单独保留，修复运行条件后可以再次 smoke，不会重跑正式任务。

## 正式启动

在 tmux/systemd 等可持续会话中运行，保留父进程，不要将长期任务依赖于交互 SSH 窗口：

```bash
python3 "$SKILL/scripts/tb21.py" run --run-dir "$RUN"
# 在另一终端查看：
python3 "$SKILL/scripts/tb21.py" status --run-dir "$RUN"
tail -f "$RUN/harbor.log"
```

helper 生成 `harbor-job.json`，用固定版本 Harbor 的 JobConfig 验证关键字段没有被忽略。沿用任务原始配置，timeout_multiplier=1，无 Agent/verifier 覆盖、无资源覆盖，Harbor retry.max_retries=0。旧/新 Harbor 的调度配置结构由实际 schema 选择；不支持的结构必须适配后重新验证。部署版本和 Agent 行为仍须以 smoke/正式 trial 为准。

`run` 先通过 O_EXCL 写入永久启动保留记录，再启动 Harbor；第二次启动同一个运行目录会报错。若进程在保留后崩溃，记录也不删除，避免因“不确定是否派发”导致重复尝试。运行数据在仓库外，任务容器由 Harbor 从干净环境创建。官方 tests 在验证阶段交由 Harbor 使用；不得将预检或 smoke 的副作用注入正式环境。

## 监控与故障处置

按用户约定汇报频率；未约定时只在实质进展、错误或完成时报告。`status` 是一次只读快照，不是后台调度器，Skill 不会默默创建定时任务。

关注完成/通过/零分/缺失 reward、API 错误、Agent 退出和超时、容器启动/镜像/依赖故障、宿主机容量与服务健康。遇到系统性基础设施错误，及时停止新增派发并保全已运行任务的证据；使用固定 Harbor 版本支持的优雅停止机制，确认它是否同时中断现有 trial。helper 不自动杀进程、删任务或更改并发，也不能保证某个 Harbor 版本支持“只停派发、继续在跑题目”。

出现异常不等于应删分：最终以原始 verifier 成绩统计，诊断旁列。不要在运行中清理镜像、修改 tasks、扩大预算或把失败尝试换成重新运行后的最佳结果。

## 恢复边界

helper 故意没有自动 resume：先检查 PID、容器、job/config/result、已完成和在跑 trial，确认是否真的停止。部分 Harbor 版本 `job resume` 默认过滤/删除 CancelledError 等尝试后重跑，不能不看实现就使用默认值。

需要恢复时，备份原目录，核对固定版本的 resume 行为，确保不删除/替换已存在的失败、异常和在跑尝试，只派发此前未开始的计划尝试；无法保证这一点就停止恢复，让用户决定是否开启一个明确标注的新轮次。原始轮次及其结果仍保留，不把多轮中每题最好结果拼成单轮成绩。不要删除 launch.json 作为“恢复”捷径。

## 官方方法与本地单轮

方法来源：[Terminal-Bench 2.1 官方仓库](https://github.com/harbor-framework/terminal-bench-2-1)、[Harbor 配置](https://docs.harborframework.com/jobs/configs)、[官方 verifier](https://docs.harborframework.com/tasks/verifier)。接口以固定安装版本为准，文档更新不代表可以修改已冻结的一轮。官方榜单次数、发布流程和资源规范在实际提交前另查 [SUBMIT.md](https://github.com/harbor-framework/terminal-bench-2-1/blob/main/leaderboard/SUBMIT.md)；不要自动上传任务轨迹或公开结果。
