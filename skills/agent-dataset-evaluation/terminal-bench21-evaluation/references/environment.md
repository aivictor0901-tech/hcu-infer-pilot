# 环境准备与异常证据

## 两种模式的范围

A 完整准备：核对固定任务的运行要求，安装固定版 Harbor/Agent 所需的运行条件，预拉取缺失镜像，检查所有任务镜像能启动，在任务容器网络中探测下载与依赖，再运行独立合成 smoke task。安装在专用虚拟环境、可丢弃探测容器或独立缓存内完成；不更改官方任务文件、基础镜像内容或 verifier。

B 复用环境：不执行上述安装、拉取、依赖补齐、镜像启动和 smoke。辅助脚本仍检查版本、数据集、必需环境变量、Docker/Compose、镜像是否存在及宿主机容量；明确失败就停止。报告写入 `skipped` 清单，不能把轻量检查称为“完整准备已通过”。

跳过准备可能让依赖缺失、下载失败、网关不兼容、容器启动失败或资源不足占用任务预算，最终表现为原始 reward=0 或没有 reward。它降低的是本次端到端任务成功率，不能据此推断模型能力下降。完整准备不能预知所有题目行为，报告需保留实际异常。

## 固定运行条件

- 在评测节点建专用 Python 3.12+ 虚拟环境，安装明确版本的 `harbor`，用其自带配置 schema 和 CLI 帮助确认接口。辅助脚本会校验安装版本并验证生成的原生 JobConfig；不支持的 schema 会停止，不默默忽略参数。
- 固定 Claude Code 版本并通过 Agent 安装参数传入；以 smoke 和实际 trial 的 `agent_info.version` 核对安装后的版本。主机能运行 Claude 命令不代表每题容器已能安装或运行它。
- 固定模型/服务和转换网关版本。Claude Code 需要兼容 Anthropic Messages 的接口；OpenAI `/v1/chat/completions` 地址不能直接替代。检查 tool use、流式响应、工具结果回传、reasoning 与输出长度设置；简单 HTTP 200 不能证明 Agent 链路可用。
- 准备模式改变运行条件，不改变每题原始资源、时间、网络策略或共享/独立 verifier 模式。合成 smoke 使用自己的有限资源和超时，只用于连通性检查，不加入数据集和计分分母。

## 网络、镜像与依赖

1. 从所选版本的 `task.toml`、Dockerfile、Agent 安装逻辑和 verifier 依赖声明列出需要的镜像、包和下载源。仅供操作者检查，不向 Agent 提供测试内容或答案。
2. 分别验证宿主机、Docker daemon、任务容器、verifier 容器的网络。宿主机能访问包索引不能证明容器能访问 GitHub Releases/CDN。对实际二进制 URL 做受限时长的完整 GET，验证状态、大小/校验值和可用性，不仅检查首页或 HEAD。
3. 代理由外部环境提供；`network_env` 只列需要传入任务/verifier 基线环境的变量名，例如 `http_proxy`、`https_proxy`、`no_proxy`。Docker daemon 拉取镜像使用它自己的代理配置，shell export 不一定对 daemon 生效。`no_proxy` 要覆盖内部模型/路由地址，并在容器内实测；通配符语义因客户端而异。
4. 镜像缺失时 A 模式拉取，B 模式报错。两种模式均记录实际 image ID。已有可用镜像不自动刷新 mutable tag；tag 对应内容若变化，旧准备证据失效。不要在评测期间运行 `docker system/image prune`。
5. 在可丢弃容器中按固定版本验证实际依赖安装与导入。不得把探测生成的文件、答案或 tests 放进 Agent 工作环境。若用缓存/镜像源，必须验证内容与原固定版本一致，记录来源，不通过修改 verifier 下载命令来规避失败。

`probes` 是可信操作者编写的命令列表。辅助脚本不会从题目 instruction 自动抽取并执行命令。下面是配置形状示例，需按实际任务的依赖修改，不能把单个下载探测当作全部依赖验证：

```json
[
  {
    "name": "host-package-index",
    "scope": "host",
    "argv": ["curl", "--fail", "--location", "--max-time", "30", "--output", "/dev/null", "https://pypi.org/simple/"],
    "timeout_sec": 40
  },
  {
    "name": "container-release-download",
    "scope": "container",
    "image": "*",
    "argv": ["/bin/sh", "-c", "curl --fail --location --max-time 90 --output /tmp/runtime.tar.gz \"${TB21_RUNTIME_URL}\" && test -s /tmp/runtime.tar.gz"],
    "timeout_sec": 120
  }
]
```

`image: "*"` 逐个覆盖原始任务镜像；也可按具体镜像分组配置不同探测。容器中没有 curl 时选其真实可用工具，或在可丢弃探测容器中验证安装路径。A 模式要求至少一个主机探测且每个任务/专用 verifier 镜像都有容器依赖探测；这只是覆盖下限，操作者仍需覆盖该镜像实际下载与依赖。每次命令有超时，超时会删除本次探测容器，不处理其他人的容器。辅助脚本不提供宿主机系统包的一键安装器；按发行版在专用节点补齐后重跑。

## 容量检查与 OOM

读取所有题目的 CPU、内存、存储、构建与执行超时，按并发估算宿主机容量；查看可用内存、swap/cgroup、Docker data-root、运行目录的空间与 inode、容器残留和 Agent 临时目录。辅助脚本只做保守内存上界和 Docker data-root 空间快照，不能估计所有依赖安装、轨迹和临时文件的真实磁盘峰值。给宿主机、daemon、Harbor 和下载缓存留余量，必要时与用户协调降低并发或更换评测节点，不擅自改任务资源。

OOM 可能来自题目原定的小内存上限：Agent 和 Node/Python、编译器、视频处理等子进程共同计入同一 cgroup。宿主机还有空闲内存，也不允许任务容器突破自己的限制。延长时间不能解决内存不足。

退出码 137 表示进程收到 SIGKILL；需要结合下面的同时间段证据判断，不能只凭 137 贴 OOM 标签：

- 容器实际 memory/swap 限额、Docker inspect/events。
- cgroup v2 `memory.max`、`memory.peak`（内核支持时）、`memory.events` 的 `oom`/`oom_kill`；必要时对应 v1 字段。
- 宿主机 kernel/journal 的 OOM 记录和被杀 PID；Agent 子进程日志、调度器/操作者终止记录。

只杀掉子进程时 `State.OOMKilled` 可能仍为 false。采证需在自动删除容器之前完成；若固定 Harbor 版本支持事件采集，可只读采集对应 trial 的 cgroup/事件。记录诊断置信度和证据，不通过追加扣分修改 verifier 成绩，也不在本 Skill 中自动放宽内存或超时。

## 准备证据有效期

配置、数据集内容、Harbor 版本、评测主机、实际镜像 ID、端点/代理/Agent 环境发生变化时重查相关部分。脚本会在启动前比对这些指纹；A 模式还要求相同准备证据下的成功 smoke。有效的准备证据可以复用，但网络/可用资源会随时间变化：正式启动前查看最近检查时间并重查容量与连通性，不能据旧报告承诺绝无环境问题。
