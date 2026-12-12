# 原始 verifier 计分、汇总与打包

## 计分

Harbor 在 Agent 结束后运行官方验证入口，Linux 通常是 `tests/test.sh`。按固定版本的共享/独立 verifier 配置运行，不能为“独立评测节点”而改写任务的验证模式。

原始奖励来自 trial 的 `verifier/reward.json`、`verifier/reward.txt` 或 Harbor result.json 中保存的 verifier rewards。helper 优先 reward.json，再 reward.txt，再 result.json；若文件与 result 不一致会保留两者并标注异常，不自行抹平。reward.json 包含多个指标时必须指定 `reward_metric`，不会把多个指标取最大或平均。无法理解的新结果结构需要先适配，不能猜出一个分数。

Terminal-Bench 二元任务以原始 reward=1 计通过、reward=0 计未通过。不因额外审查、异常退出、OOM 或超时另扣分；已有 reward=1 也保留。缺失/损坏 reward 保持 null，并列出原始错误，不能伪称 verifier 写出了 0。派生的整轮成功率中，完成但没有有效 reward 的尝试不贡献成功；不因基础设施异常从分母删除。

每题 K 次、共 N 题的完整轮次，成功率为通过尝试数/(N×K)。每题通过率为该题通过次数/K；不要求 K 次全部通过，也不选最好一次。单次内部测试可设 K=1；不是官方榜单多次评测的替代。

helper 要求计划内全部尝试都有终态 result，且每题次数匹配，才输出 final_success_rate。尚未派发/未完成的任务只显示进度和待完成数量；额外尝试、未知任务或非二元 reward 会阻止发布最终成功率。任务中断且缺少终态 result 时保持部分结果，需要另行查明终止状态，不把未开始的题直接说成失败。若仅缺 reward 但 trial 已结束，报告保留 null，并在完整轮次分母中计入该尝试。

## 输出

```bash
python3 "$SKILL/scripts/tb21.py" summarize --run-dir "$RUN"
python3 "$SKILL/scripts/tb21.py" export --run-dir "$RUN" --output /srv/evaluations/tb21-method-report.tar.gz
# 需要保留完整原始证据的本地归档：
python3 "$SKILL/scripts/tb21.py" export --run-dir "$RUN" --output /srv/evaluations/tb21-private-evidence.tar.gz --include-raw
```

- `report.md`：方法、模式、进度/最终成功率、逐次原始得分和异常。
- `scores.csv`、`summary.json`：可机读逐次结果，保留原始 reward、来源、缺失与异常。JSON 中的 raw_reward 和 harbor_rewards 保留各自含义。
- `evaluation.json`、`harbor-job.json`、`dataset-manifest.json`：输入版本、方法和每题原始资源/超时/文件哈希。
- `preflight.json`、`smoke.json`、`launch.json`：准备覆盖、跳过项、镜像 ID、合成 smoke 和启动证据。
- 原始 `jobs/evaluation/<trial>/`：Harbor 的 result、Agent 轨迹、验证输出与 reward；默认报告包不包含它们。`--include-raw` 本地包保留全部运行证据，包括单独的 smoke 目录/日志，不把 smoke 算进正式分数。
- tar 内 `SHA256SUMS`：每个归档文件的校验值；export 还输出整个压缩包 SHA256。

环境异常单列并注明证据、影响范围和是否已确认原因。API/依赖/镜像/网络/资源错误与任务未完成是不同诊断维度，不能用简单日志关键词把所有零分强行分成“模型错误”或“环境错误”。137 的证据要求见 environment.md。

生成的报告对当前环境中可识别的秘密作脱敏；这不等于原始日志天然不含凭据。原始文件不改写，本地 raw 包需在外发前检查；若要脱敏，另存副本并记录原始/副本的校验值。默认报告包也可能含用户填入 method 的内部信息，分享前应查看。helper 不上传、不公开、不提交任何实际结果到 Git。
