"""Build communication experiments from per-stage observations, without probing hardware."""
import argparse
import json
from pathlib import Path

OPS = {
    "allgather": "验证每个输出 token 的来源。对比原生收集加重排、拉取直写、生产者直写槽位。",
    "embedding": "重放真实词表命中，比较稠密归约、唯一所有者定向散发与目的地分桶写。",
    "dispatch": "固定同一条路由，按目标 rank 或主机去重，比较索引打包、元数据合并与本地扇出。",
    "combine": "核对权重乘法位置，先试同精度局部归约，再试分组和整行量化及接收融合。",
    "reducescatter": "把部分和按最终消费分片排列，尝试边接收边归约，直接写入目标分片。",
    "allreduce": "小消息试直接归约，大消息试分片归约加广播。对比消费者能否直接复用分片。",
}
ROUTES = {
    "single": "比较本机 P2P 读写、发布粒度、双槽轮转和 RCCL 路径，逐一量化暂存和重排。",
    "ib": "按实际 HCA 和 NUMA 亲和性配对，比较单轨与多轨、条带大小、在途深度和首块完成。",
    "rdma": "确认 RDMA 端点和链路层，比较分块流水、注册缓冲复用和各端口有效字节。",
    "hylink": "测跨主机有向卡对。比较平台集合通信、同位卡分层和分区代理转发。",
    "mixed": "拆分使用不同跨机链路的阶段或卡对，分别回放后测并发争用。",
    "unknown": "保持当前后端先做等价布局和分块优化。同时隔离单卡对，关联路由记录及载荷计数。",
}


def classify(hosts, observations):
    if type(hosts) is not int or hosts not in (1, 2):
        raise ValueError("hosts must be 1 or 2 for this group")
    if not isinstance(observations, list):
        raise ValueError("paths must be an array")
    routes, unresolved = set(), 0
    for path in observations:
        if not isinstance(path, dict):
            raise ValueError("each path must be an object")
        for key in ("cross_host", "traffic_verified", "topology_verified", "direct_verified"):
            if key in path and type(path[key]) is not bool:
                raise ValueError(key + " must be boolean")
        if path.get("cross_host") is False:
            continue
        if path.get("cross_host") is not True or not path.get("traffic_verified"):
            unresolved += 1
            continue
        backend = path.get("transport")
        if backend == "rdma":
            routes.add("ib" if path.get("link_layer") == "InfiniBand" else "rdma")
        elif backend == "hylink" and path.get("topology_verified"):
            routes.add("hylink")
        else:
            unresolved += 1
    if hosts == 1:
        if routes or any(p.get("cross_host") for p in observations):
            raise ValueError("cross-host observations conflict with a single-host group")
        return "single", 0
    if len(routes) > 1:
        return "mixed", unresolved
    if not routes or unresolved:
        return "unknown", unresolved
    return next(iter(routes)), 0


def plan(data):
    if not isinstance(data, dict):
        raise ValueError("input must be an object")
    arch, op = data.get("arch"), data.get("op")
    if arch not in ("gfx936", "gfx938") or not isinstance(op, str) or not op.strip():
        raise ValueError("provide gfx936/gfx938 and a nonempty operation name")
    op = {"cp-gather": "allgather", "cp_gather": "allgather"}.get(op.casefold(), op.casefold())
    hypotheses = data.get("hypotheses", [])
    if not isinstance(hypotheses, list) or any(not isinstance(h, str) or not h.strip() for h in hypotheses):
        raise ValueError("hypotheses must be a list of nonempty descriptions")
    hosts, paths = data.get("hosts"), data.get("paths", [])
    route, unresolved = classify(hosts, paths)
    steps = ([OPS[op]] if op in OPS else []) + [ROUTES[route]]
    if op == "moe-quant":
        steps.extend((OPS["dispatch"], OPS["combine"]))
    if route == "hylink":
        cross = [path for path in paths if path.get("cross_host")]
        if all(path.get("direct_verified") for path in cross):
            steps.append("在已验证的映射卡对上测远端 pull 与 push，按争用轮转，测就绪与槽位回收。")
        else:
            steps.append("验证跨机数据和信号映射、可见性及回收，再试直接访问。先推进集合通信分层。")
    if hosts == 2 and op in ("dispatch", "combine", "moe-quant"):
        steps.append("分开测试每机聚合、跨机交换、本机展开和消费。检查空目标及热点倾斜。")
    if hosts == 2 and op == "allgather":
        steps.append("对比平面、同位卡互换加机内拉取、条带就绪流水，测首块和尾块。")
    args = ["--arch", arch, "--route", route]
    if op == "moe-quant":
        args.extend(["--task", "moe-quant"])
    else:
        args.extend(["--op", op])
    return {"arch": arch, "op": op, "hosts": hosts, "route": route,
            "hypotheses": hypotheses, "suggestions_only": True,
            "unresolved": unresolved, "experiments": steps,
            "compare": "逐 rank 等价输出、每轮最慢 rank、P50/P95、实际传输字节与额外显存",
            "knowledge_args": args,
            "basis": "provided_observations_only"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="one operator and one process group per JSON file")
    try:
        print(json.dumps(plan(json.loads(parser.parse_args().input.read_text(encoding="utf-8-sig"))),
                         indent=2))
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
