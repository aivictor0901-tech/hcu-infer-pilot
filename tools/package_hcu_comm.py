"""Build the project-scoped, offline HCU communication agent and its two skills."""
import argparse
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
AGENT = ".codex/agents/hcu-comm-optimizer.toml"
LOOP = "hcu-comm-agent-loop"
KNOWLEDGE = "hcu-comm-knowledge"
COMMON = ("SKILL.md", "skill-card.md", "agents/openai.yaml")
FILES = {
    LOOP: COMMON + (
        "references/decode-combine.md",
        "references/cp-gather.md", "references/moe-quant.md", "references/communication-safety.md",
        "scripts/probe_alternatives.py", "scripts/bench_cp.py", "scripts/bench_combine.py", "scripts/check_moe.py", "scripts/route_cost.py",
        "references/experiments.md", "references/lightop-integration.md",
        "references/single-node.md", "references/two-node.md", "scripts/audit_trace.py",
        "scripts/compare_runs.py", "scripts/plan_experiment.py", "scripts/resolve_lightop.py",
    ),
    KNOWLEDGE: COMMON + (
        "references/decode-combine.md",
        "references/dsv41.md", "references/hcu-communication-repos.md",
        "references/optimization-cases.md", "references/platforms.md",
        "assets/knowledge.json", "scripts/query.py",
    ),
}
GUIDE = """# HCU 通信算子优化 Agent

解压后保留隐藏目录。将这个目录作为独立项目打开，或将其中的 Agent 文件和两套 Skill 合入你的项目。已有同名文件时先比较。无需安装完整 hcu-infer-pilot 或初始化子模块。

## 一句话开始

在已加载 Skill 的项目中任选一句发送，模型可替换为当前项目的模型。

> 帮我优化 DeepSeek-V4.1 Prefill 阶段的 CP AllGather 通信性能。

> 帮我优化 DeepSeek-V4.1 的 MoE 通信量化。

默认从当前工程和可用的服务记录核对配置与基线。可以补充“只优化 Combine”或“只分析，不改代码”来限定范围。

## 其他入口

- 角色配置位于 .codex/agents/hcu-comm-optimizer.toml。在支持自定义角色的 Codex 项目中，可要求主 Agent 将通信任务交给 hcu_comm_optimizer。
- 直接使用 $hcu-comm-agent-loop 可以独立执行优化。使用 $hcu-comm-knowledge 检索方法。两个入口在 .agents/skills/ 下。没有自动发现时，可以直接指定对应的 SKILL.md 路径。
- 离线脚本使用 Python 3.10+ 标准库。真实构建和多卡测试需要用户的目标工程、工具链和硬件。另装的 LightOp Skill 通过本地路径关联，未安装时可查随包接入手册。

两个常见任务都可以直接交给 Agent 开发，也可以把已有试验当作起点。知识库里的建议不限制新算法。

- [CP Gather 复现和修改](.agents/skills/hcu-comm-agent-loop/references/cp-gather.md)
- [MoE 通信量化复现和修改](.agents/skills/hcu-comm-agent-loop/references/moe-quant.md)
- [Decode Combine 排查](.agents/skills/hcu-comm-agent-loop/references/decode-combine.md) · [星火 X3 对照](.agents/skills/hcu-comm-knowledge/references/decode-combine.md)
- [精度和通信安全](.agents/skills/hcu-comm-agent-loop/references/communication-safety.md)

从解压目录尝试

~~~bash
python .agents/skills/hcu-comm-knowledge/scripts/query.py --task cp-gather --examples
python .agents/skills/hcu-comm-knowledge/scripts/query.py --task moe-quant --examples
python .agents/skills/hcu-comm-agent-loop/scripts/bench_cp.py --dry-run --rows 4096 --cols 512
python .agents/skills/hcu-comm-agent-loop/scripts/check_moe.py --demo --group-size row
python .agents/skills/hcu-comm-agent-loop/scripts/bench_combine.py --dry-run --tokens 4096
python .agents/skills/hcu-comm-agent-loop/scripts/resolve_lightop.py
python .agents/skills/hcu-comm-knowledge/scripts/query.py --arch gfx938 --route hylink --op allgather
~~~

[主流程](.agents/skills/hcu-comm-agent-loop/SKILL.md) · [实验格式](.agents/skills/hcu-comm-agent-loop/references/experiments.md) · [知识检索](.agents/skills/hcu-comm-knowledge/SKILL.md)
"""


def package(path):
    contents = {AGENT: (ROOT / AGENT).read_bytes(), "使用说明.md": GUIDE.encode("utf-8")}
    for skill, files in FILES.items():
        for filename in files:
            contents[f".agents/skills/{skill}/{filename}"] = (
                ROOT / "skills" / skill / filename).read_bytes()
    with zipfile.ZipFile(path, "x") as z:
        for name, raw in sorted(contents.items()):
            item = zipfile.ZipInfo(name)
            item.external_attr = 0o100644 << 16
            z.writestr(item, raw.replace(b"\r\n", b"\n"), compress_type=zipfile.ZIP_DEFLATED)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="new ZIP filename")
    package(cli.parse_args().output)
