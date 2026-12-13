---
schema_version: 1
source:
  repo: aivictor0901-tech/hcu-infer-pilot
  path: skills/hcu-comm-agent-loop
---

# HCU 通信算子优化

主入口可独立承担单机或双机通信算子优化。将通信原语交付到 LightOp，在框架中接入与复测。可复用配套知识检索及本地 LightOp 规范。

## 使用

由 [SKILL.md](SKILL.md) 进入，或直接指明 `$hcu-comm-agent-loop`。面向 gfx936 和 gfx938。Python 3.10+ 标准库可运行离线工具。真实测量需要相应的构建环境和目标硬件。
