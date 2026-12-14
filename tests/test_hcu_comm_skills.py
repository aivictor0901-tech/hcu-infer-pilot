"""Offline operator planning, evidence, integration and trace checks."""
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LOOP = ROOT / "skills" / "hcu-comm-agent-loop"
KB = ROOT / "skills" / "hcu-comm-knowledge"


class CommunicationSkillsTest(unittest.TestCase):
    def run_cli(self, script, *args, data=None, rc=0, addon=None):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [sys.executable, "-X", "utf8", "-B", str(script)]
            env = os.environ.copy()
            env.pop("HCU_COMM_LOCAL_INDEX", None)
            if addon is not None:
                local = Path(tmp) / "supplement.json"
                local.write_text(json.dumps(addon), encoding="utf-8")
                env["HCU_COMM_LOCAL_INDEX"] = str(local)
            if data is not None:
                p = Path(tmp) / "example.trace.json"
                p.write_text(json.dumps(data), encoding="utf-8")
                cmd.append(str(p))
            s = subprocess.run([*cmd, *args], env=env, cwd=tmp, capture_output=True, encoding="utf-8")
            self.assertEqual(s.returncode, rc, s.stderr)
            return json.loads(s.stdout) if s.stdout else None

    def plan(self, paths, hosts=2, rc=0):
        return self.run_cli(LOOP / "scripts/plan_experiment.py", rc=rc,
                            data=dict(arch="gfx938", op="allgather", hosts=hosts, paths=paths))

    def test_route_evidence(self):
        self.assertEqual(self.plan([], 1)["route"], "single")
        self.assertEqual(self.plan([{"rpc": True, "NCCL_IB_HCA": "x"}])["route"], "unknown")
        r = dict(cross_host=True, transport="rdma", traffic_verified=True)
        self.assertEqual(self.plan([r])["route"], "rdma")
        self.assertEqual(self.plan([{**r, "link_layer": "Ethernet"}])["route"], "rdma")
        ib = {**r, "link_layer": "InfiniBand"}
        hy = {**r, "transport": "hylink"}
        self.assertEqual(self.plan([hy])["route"], "unknown")
        hy["topology_verified"] = True
        self.assertEqual(self.plan([hy])["route"], "hylink")
        self.assertNotEqual(self.plan([hy])["experiments"],
                            self.plan([{**hy, "direct_verified": True}])["experiments"])
        self.assertEqual(self.plan([ib, hy])["route"], "mixed")
        self.assertEqual(self.plan([ib, {**hy, "cross_host": False}])["route"], "ib")
        self.assertEqual(self.plan([ib, {"cross_host": True}])["route"], "unknown")
        self.plan([ib], hosts=1, rc=2)
        self.plan([{**ib, "traffic_verified": "false"}], rc=2)

    def test_suggestions_resolve_to_sources(self):
        for transport, word in (("hylink", "Fabric"), ("rdma", "亲和性")):
            plan = self.plan([dict(transport=transport, topology_verified=True, cross_host=True,
                                   traffic_verified=True, link_layer="InfiniBand" if transport=="rdma" else "")])
            rows = self.run_cli(KB / "scripts/query.py", *plan["knowledge_args"], "--json")
            self.assertTrue(any(word in row["title"] for row in rows))
            self.assertTrue(all("gfx938" in r["arch"] for r in rows))
            self.assertTrue(all("allgather" in r.get("ops", ["allgather"]) for r in rows))

    def test_local_knowledge_is_optional(self):
        q = KB / "scripts/query.py"
        rows = self.run_cli(q, "--json")
        custom = {**rows[0], "title": "only-local", "arch": ["gfx936"]}
        self.assertEqual(self.run_cli(q, "--json", "only-local", addon=[custom]), [])
        self.assertEqual(self.run_cli(q, "--json", "--local", "only-local", addon=[custom])[0]["origin"], "本地")
        self.assertEqual(self.run_cli(q, "--json", "--local", "--arch", "gfx938", "only-local", addon=[custom]), [])
        self.run_cli(q, "--arch", "other", rc=2)
        self.run_cli(q, "--local", rc=2, addon=[{**custom, "arch": ["other"]}])

    def test_custom_algorithm_and_transport_are_searchable(self):
        q = KB / "scripts/query.py"
        record = dict(self.run_cli(q, "--json")[0], title="on-demand",
                      ops=["sparse-consumer-pull"], routes=["new_transport"])
        rows = self.run_cli(q, "--json", "--local", "--op", "sparse-consumer-pull",
                            "--route", "new_transport", addon=[record])
        self.assertEqual(rows[0]["title"], record["title"])

    def test_linked_and_standalone(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = LOOP / "scripts/resolve_lightop.py"
            self.assertFalse(self.run_cli(script, "--root", tmp)["guides"])
            for name in ("lightop-skill", "lightop-kernel-agent-loop"):
                d = Path(tmp) / "skills" / name
                d.mkdir(parents=True)
                (d / "SKILL.md").write_text("---\nname: " + name + "\n---\n", encoding="utf-8")
            guides = self.run_cli(script, "--root", tmp)["guides"]
            self.assertEqual({g["name"] for g in guides}, {"lightop-skill", "lightop-kernel-agent-loop"})

    def test_multinode_trace_coverage(self):
        for n in (15, 16):
            kernel = "multinode_all_gather_pull_kernel"
            events = [dict(ph="X", cat="gpu_kernel", pid=f"TP{i:02}", name=kernel, dur=i+1)
                      for i in range(n)]
            r = self.run_cli(LOOP / "scripts/audit_trace.py", "--expected-ranks", "16",
                             "--strict", "--require-symbol", kernel,
                             data={"traceEvents": events}, rc=0 if n == 16 else 2)
            g = next(iter(r["groups"].values()))
            self.assertEqual(g["missing_ranks"], list(range(n, 16)))
            self.assertEqual(g["by_symbol"][kernel]["slowest_ranks"], [n-1])

    def test_all_offline_examples_from_portable_package(self):
        safe = {"scripts/bench_cp.py": "--dry-run", "scripts/bench_combine.py": "--dry-run",
                "scripts/route_cost.py": "--demo", "scripts/check_moe.py": "--demo",
                "scripts/probe_alternatives.py": "cpu"}
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "demo.zip"
            subprocess.run([sys.executable, "-B", str(ROOT/"tools/package_hcu_comm.py"), str(out)],
                           cwd=t, check=True)
            with zipfile.ZipFile(out) as archive:
                archive.extractall(t)
            dirs = Path(t) / ".agents/skills"
            q = dirs / KB.name / "scripts/query.py"
            records = self.run_cli(q, "--examples", "--json")
            self.assertTrue(records)
            for r in records:
                with self.subTest(title=r["title"]):
                    runner, file, *args = shlex.split(r["example"])
                    self.assertEqual(runner, "python")
                    self.assertIn(file, safe)
                    if safe[file] == "cpu":
                        self.assertIn(args, (["codec"], ["sparse"], ["compact"]))
                    else:
                        self.assertIn(safe[file], args)
                    result = self.run_cli(dirs / LOOP.name / file, *args)
                    self.assertTrue(result.get("dry_run") or result.get("synthetic_demo")
                                    or result.get("scope", "").startswith("cpu_"))
                    self.assertTrue(r["observe"])
            for task in ("cp-gather", "moe-quant"):
                choices = self.run_cli(q, "--examples", "--task", task, "--json")
                self.assertTrue(choices)
                self.assertTrue(all(("allgather" in r["ops"]) == (task == "cp-gather") for r in choices))

    def test_portable_agent(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "skills.zip"
            subprocess.run([sys.executable, "-B", str(ROOT / "tools/package_hcu_comm.py"),
                            str(dest)], check=True, cwd=tmp)
            with zipfile.ZipFile(dest) as z:
                self.assertIsNone(z.testzip())
                self.assertIn(".codex/agents/hcu-comm-optimizer.toml", z.namelist())
                self.assertFalse(any("local-knowledge" in x for x in z.namelist()))
                z.extractall(tmp)
            skills = Path(tmp) / ".agents/skills"
            folder = skills / LOOP.name
            policy = (folder / "agents/openai.yaml").read_text(encoding="utf-8")
            self.assertRegex(policy, r"(?m)^\s+allow_implicit_invocation:\s*true\s*$")
            guide = (Path(tmp) / "使用说明.md").read_text(encoding="utf-8")
            prompts = [s.removeprefix("> ").strip() for s in guide.splitlines()
                       if s.startswith("> ") and "$" not in s]
            for topic in ("CP AllGather", "MoE 通信量化"):
                self.assertTrue(any(topic in p for p in prompts), topic)
            self.assertEqual(self.run_cli(folder / "scripts/resolve_lightop.py",
                                          "--root", skills)["guides"], [])
            rows = self.run_cli(skills / KB.name / "scripts/query.py", "--arch", "gfx938",
                                "--route", "hylink", "--op", "allgather", "--json")
            self.assertTrue(any("Fabric" in r["title"] for r in rows))
            for role in [folder, skills / KB.name]:
                for file in role.rglob("*.md"):
                    for link in re.findall(r"\]\(([^)]+)\)", file.read_text(encoding="utf8")):
                        if not link.startswith("https://"):
                            self.assertTrue((file.parent / link.split("#")[0]).is_file(), link)

    def test_skill_entrypoints(self):
        installer = (ROOT / "install_all_skills.sh").read_text(encoding="utf-8")
        for root in (LOOP, KB):
            skill = (root / "SKILL.md").read_text(encoding="utf-8")
            self.assertEqual(re.search(r"^name: (.+)$", skill, re.M)[1], root.name)
            self.assertIn("$"+root.name, (root/"agents/openai.yaml").read_text(encoding="utf-8"))
            self.assertIn(root.name + "|", installer)
            for ref in re.findall(r"\]\(([^)]+)\)", skill):
                if not ref.startswith("https://"):
                    self.assertTrue((root/ref).is_file(), ref)


if __name__ == "__main__":
    unittest.main()
