"""Read completed event pairs without taking the GPU lock or printing model output."""

import json
from collections import Counter

from . import output, require


def summarize(root):
    config = json.loads((root / "config.json").read_text())
    commands = {}
    usage = {}
    events = 0
    last = None
    # The recorder writes each timestamp after the corresponding CLI event.
    with (root / "timeline.jsonl").open() as times, (root / "trace.jsonl").open() as trace:
        for line in times:
            stamp = json.loads(line)
            require(stamp["event"] == events, "Non-contiguous timeline")
            event = json.loads(trace.readline())
            events += 1
            last = stamp["elapsed_s"]
            if config["agent"] == "agy":
                step = event.get("step_update")
                if not step:
                    continue
                key = step["conversation_id"], step["step_index"]
                if step.get("tool_name") == "run_command":
                    commands.setdefault(key, last)
                if step.get("usage"):
                    usage[key] = step["usage"]
            elif config["agent"] == "kimi":
                for call in event.get("tool_calls", []):
                    if call["function"]["name"] == "Bash":
                        commands.setdefault(call["id"], last)
            else:
                item = event.get("item", {})
                if item.get("type") == "command_execution":
                    commands.setdefault(item["id"], last)
                if event["type"] == "turn.completed" and event.get("usage"):
                    usage[events] = event["usage"]
        if "exit_code" in config:
            require(not trace.readline(), "Trace has unmatched events")
    totals = Counter()
    for values in usage.values():
        totals.update(values)
    tree = root / "workspace"
    commits = output("git", "rev-list", "--count", config["start_commit"] + "..refs/heads/main", cwd=tree)
    score = root / "grade/score.json"
    return {
        "run": root.name,
        "model": config["model"],
        "effort": config["effort"],
        "deadline": config["deadline"],
        "timed_out": config.get("timed_out"),
        "events": events,
        "last_event_s": last,
        "commands": len(commands),
        "first_command_s": next(iter(commands.values()), None),
        "commits": int(commits),
        "reported_usage": totals or None,
        "grade": json.loads(score.read_text())["status"] if score.exists() else None,
    }
