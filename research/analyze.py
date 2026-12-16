"""Recompute the report from the frozen GitHub sample or collect a fresh sample."""

import argparse
import csv
import json
import os
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
REPOS = """triton-lang/triton openxla/xla llvm/llvm-project vllm-project/vllm NVIDIA/TensorRT-LLM
NVIDIA/cutlass ai-dynamo/dynamo sgl-project/sglang jax-ml/jax Dao-AILab/flash-attention
NVIDIA/nccl iree-org/iree apache/tvm flashinfer-ai/flashinfer openxla/stablehlo""".split()
RULES = {
    "Reverts": r"\b(revert|rollback|backout|reland)\b",
    "Docs": r"\b(docs?|documentation|readme|typos?|tutorials?|docstrings?)\b",
    "Infrastructure": r"\b(ci|build|wheel|wheels|deps|docker|cmake|bazel|workflow|workflows|release|bump|packaging)\b",
    "Fixes": r"\b(fix(?:es|ed|ing)?|bugfix|regression|correct(?:ness)?|crash|wrong|incorrect|avoid|prevent|handle|guard|reject|missing|broken|restore|preserve|honor|respect|validate|overflow|miscompile|segfault|hang)\b",
    "Tests": r"\b(tests?|testing|coverage|benchmarks?|bench)\b",
    "Performance": r"\b(perf|speedup|faster|optimi[sz](?:e|ation|ations)|accelerate|performance|speed up|reduce|improve|fusion|fuse)\b",
    "Maintenance": r"\b(refactor|cleanup|clean up|simplify|rename|remove|deprecate|migrate|replace|deduplicate|move|drop)\b",
    "Features": r"\b(add|enable|implement|support|introduce|feature|feat|allow|extend|expose|new)\b",
}


def classify(title):
    title = title.lower().replace("_", " ")
    return next((k for k, v in RULES.items() if re.search(v, title)), "Other")


def search(query, n):
    params = urllib.parse.urlencode(
        dict(q=query, sort="updated", order="desc", per_page=n)
    )
    req = urllib.request.Request("https://api.github.com/search/issues?" + params)
    if os.getenv("GITHUB_TOKEN"):
        req.add_header("Authorization", "Bearer " + os.environ["GITHUB_TOKEN"])
    with urllib.request.urlopen(req, timeout=40) as response:
        res = json.load(response)
    if res["incomplete_results"]:
        raise RuntimeError("incomplete search")
    time.sleep(2.2 if os.getenv("GITHUB_TOKEN") else 6.2)
    return res["items"]


def collect(cutoff):
    for repo in REPOS:
        prs = search(f"repo:{repo} is:pr is:closed closed:<={cutoff}", 60)
        iss = search(
            f'repo:{repo} is:issue is:open no:assignee label:"good first issue","help wanted",bug',
            10,
        )
        if not iss:
            iss = search(f"repo:{repo} is:issue is:open no:assignee", 10)
        yield dict(
            repo=repo,
            pr=[
                [
                    p["number"],
                    p["title"],
                    p["created_at"],
                    p["closed_at"],
                    p["pull_request"]["merged_at"],
                    p["user"]["login"].endswith("[bot]"),
                ]
                for p in prs
            ],
            iss=[[p["number"], p["title"], p["updated_at"]] for p in iss],
        )


def freeze(rows, folder):
    rows = list(rows)
    folder.mkdir(exist_ok=True, parents=True)
    with (
        (folder / "pulls.csv").open("w", newline="") as f,
        (folder / "issues.csv").open("w", newline="") as g,
    ):
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            ["repo", "number", "closed_utc", "merged", "bot_suffix", "category", "url"]
        )
        issues = csv.writer(g, lineterminator="\n")
        issues.writerow(["repo", "number", "updated_utc", "url"])
        for row in rows:
            repo = row["repo"]
            for number, title, _, closed, merged, bot in row["pr"]:
                out.writerow(
                    [
                        repo,
                        number,
                        closed,
                        int(bool(merged)),
                        int(bot),
                        classify(title),
                        f"https://github.com/{repo}/pull/{number}",
                    ]
                )
            for number, _, updated in row["iss"]:
                issues.writerow(
                    [
                        repo,
                        number,
                        updated,
                        f"https://github.com/{repo}/issues/{number}",
                    ]
                )


def report(folder):
    with (folder / "pulls.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (folder / "issues.csv").open() as f:
        issues = list(csv.DictReader(f))
    assert len({x["url"] for x in rows}) == len(rows) > 0
    human = [x for x in rows if x["bot_suffix"] == "0"]

    def merged(group):
        return sum(int(x["merged"]) for x in group)

    def rate(group):
        return (
            f"{merged(group)}/{len(group)} ({100 * merged(group) / len(group):.1f}%)"
            if group
            else "—"
        )

    def select(group, k, v):
        return [r for r in group if r[k] == v]

    def common(group):
        count = Counter(
            x["category"]
            for x in group
            if x["merged"] == "1" and x["category"] != "Other"
        )
        return ", ".join(f"{name} ({n})" for name, n in count.most_common(2)) or "—"

    lines = [
        "# What gets merged in compiler and inference repositories?",
        "",
        f"GitHub snapshot with **{len(rows)} closed PRs** across {len(REPOS)} repositories and **{len(issues)} open issue leads**. Overall, {rate(rows)} merged. Removing accounts ending in `[bot]` leaves {rate(human)} merged.",
        "",
        "## By title category",
        "",
        "The first numeric column is the number of merged PRs in each category after filtering bot suffixes. The other columns use the closed PRs in that category as denominators. A category can be common without having the highest fraction merged.",
        "",
        "| Category | Merged, filtered | Merged / closed, filtered | Merged / closed, all |",
        "|---|---:|---:|---:|",
    ]
    for k in sorted(
        [*RULES, "Other"], key=lambda k: -merged(select(human, "category", k))
    ):
        group = select(human, "category", k)
        lines.append(
            f"| {k} | {merged(group)} | {rate(group)} | {rate(select(rows, 'category', k))} |"
        )
    lines += [
        "",
        "## By repository",
        "",
        "The two most frequent named categories are counts among merged PRs after filtering. The issue column links to a sampled open report. An unassigned report can already have an implementation.",
        "",
        "| Repository | Merged / closed, all | Merged / closed, filtered | Top categories | Issue sample |",
        "|---|---:|---:|---|---|",
    ]
    for repo in REPOS:
        sample = select(rows, "repo", repo)
        group = select(human, "repo", repo)
        leads = select(issues, "repo", repo)
        link = f"[#{leads[0]['number']}]({leads[0]['url']})" if leads else "—"
        lines.append(
            f"| [{repo}](https://github.com/{repo}/pulls) | {rate(sample)} | {rate(group)} | {common(group)} | {link} |"
        )
    lines += [
        "",
        "## Interpretation and replication",
        "",
        "The original capture on 2026-12-16 took up to 60 closed PRs per repository with a close date through 2026-12-15, ordered by most recently updated. The issue search sampled up to ten open unassigned reports per repository labeled bug, help wanted or good first issue, falling back to unassigned reports if empty. Source links are in [pulls.csv](pulls.csv) and [issues.csv](issues.csv).",
        "",
        "A nonempty merged timestamp counts as a merge. Classification uses the first matching English title rule in [analyze.py](analyze.py). Review the links for ambiguous cases. The bot suffix is only a proxy. Some accounts mirror internal changes. Maintainers, employees, external contributors and other automation are mixed. Small samples and different time spans make this unsuitable for predicting acceptance of an individual PR.",
        "",
        "Run `python research/analyze.py` to regenerate the tables. Use `python research/analyze.py --refresh 2026-12-15 --out build/survey` for fresh GitHub API queries. Search ordering, edits and open issues change over time. Optionally supply GITHUB_TOKEN in the environment for higher API limits.",
    ]
    (folder / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--refresh")
    args = p.parse_args()
    if args.refresh:
        freeze(collect(args.refresh), args.out)
    report(args.out)
