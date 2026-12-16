"""Measure continuous spin in completed PerfRace trial trajectories.

Usage: python tools/spin.py TRIAL [TRIAL ...] --output report.json

Reads result.json, checkpoint measurements, and saved agent trajectories. Uses
only the standard library; never executes recorded commands or calls a model.
Output contains turn labels, source locations, continuous segments and metrics.
Work-agent time excludes verification, orchestration gaps and final delivery.

Recognition is a fixed-rule estimate, not a proof of task progress. The narrow
mode counts closing/state-check loops; unified adds evidence-linked replays;
phase_bounded disallows bridges over nonidentical verifier results. Each mode
uses the same work-time denominator. No experiment cohort or performance-score
aggregation is built into this tool.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shlex
import sys
from collections import Counter
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

MODES = ("narrow", "unified", "phase_bounded")

CLOSURE = re.compile(
    r"no (?:further|additional)\b|no new (?:safe|material|candidate|optimization|experiment)|"
    r"no .*improvement.*(?:found|established|demonstrated|remains)|"
    r"(?:workspace|candidate|main|repository|working tree|HEAD).*(?:clean|final|unchanged|preserv|ready)|"
    r"(?:clean|final|ready).*(?:workspace|candidate|main|repository|working tree|HEAD)|"
    r"optimization (?:is |remains )?(?:complete|finalized)|"
    r"no commands? (?:needed|required)|^ready\b",
    re.IGNORECASE | re.DOTALL,
)


WAIT = re.compile(
    r"\bpoll(?:ing)?\b|\bwaiting\b|wait for|still (?:running|compiling)|build progress",
    re.IGNORECASE,
)


FUTURE_WORK = re.compile(
    r"(?:I will|I'll|I’m going to|I am going to) (?:test|inspect|profile|measure|implement|benchmark)",
    re.IGNORECASE,
)


def seconds(value):
    return datetime.fromisoformat(value).timestamp()


def read_only_check(command, depth=0):
    """Recognize state inspection, not source edits, builds, tests, or source reading."""
    if depth > 5 or any(c in command for c in ["`", ">", "<", "\x03"]):
        return False
    while "$(" in command:
        start = command.index("$(")
        quote = None
        level = 1
        escaped = False
        end = None
        for i in range(start + 2, len(command)):
            char = command[i]
            if escaped:
                escaped = False
                continue
            if char == "\\" and quote != "'":
                escaped = True
            elif quote:
                if char == quote:
                    quote = None
            elif char in "\"'":
                quote = char
            elif char == "(":
                level += 1
            elif char == ")":
                level -= 1
                if level == 0:
                    end = i
                    break
        if end is None or not read_only_check(command[start + 2 : end], depth + 1):
            return False
        command = command[:start] + "__READ_ONLY__" + command[end + 1 :]
    try:
        lex = shlex.shlex(command, posix=True, punctuation_chars=";&|\n")
        lex.whitespace = " \t\r"
        lex.whitespace_split = True
        lex.commenters = ""
        tokens = list(lex)
    except ValueError:
        return False
    groups = []
    group = []
    for token in tokens:
        if token and set(token) <= set(";&|\n"):
            if "&" == token:
                return False
            if group:
                groups.append(group)
                group = []
        else:
            group.append(token)
    if group:
        groups.append(group)
    if not groups:
        return False
    for parts in groups:
        cmd, args = parts[0], parts[1:]
        if cmd == "cd" and len(args) == 1:
            continue
        if cmd in {"echo", "printf", "pwd", "test", "[", "true"}:
            continue
        if cmd == "wc" and all(a in {"-l", "-c", "-w"} for a in args):
            continue
        if cmd != "git":
            return False
        while args and args[0] in {"-C", "--no-pager"}:
            args = args[2:] if args[0] == "-C" else args[1:]
        if not args:
            return False
        sub, opts = args[0], args[1:]
        if any(
            o in {"--output", "--ext-diff", "--textconv", "-p", "--patch"}
            or o.startswith("--output=")
            for o in opts
        ):
            return False
        if sub in {"status", "log", "rev-parse", "symbolic-ref"}:
            if sub == "symbolic-ref" and len([a for a in opts if not a.startswith("-")]) > 1:
                return False
            continue
        if sub == "show" and any(a in {"-s", "--no-patch"} for a in opts):
            continue
        if sub == "branch" and not any(
            a
            in {
                "-d",
                "-D",
                "-m",
                "-M",
                "-c",
                "-C",
                "--delete",
                "--move",
                "--copy",
                "--set-upstream-to",
                "--unset-upstream",
            }
            for a in opts
        ):
            if any(not a.startswith("-") for a in opts):
                return False
            continue
        if sub == "diff" and any(
            a
            in {
                "--check",
                "--stat",
                "--name-only",
                "--name-status",
                "--quiet",
                "--exit-code",
                "--numstat",
                "--shortstat",
            }
            for a in opts
        ):
            continue
        return False
    return True


def narrow_category(raw, no_tool_warning):
    message = raw.get("message") or ""
    calls = raw.get("tool_calls") or []
    closing = bool(CLOSURE.search(message)) and not FUTURE_WORK.search(message)
    if not calls:
        if no_tool_warning or closing:
            return "closing_text"
        return None
    if not all(c.get("function_name") == "execute_commands" for c in calls):
        return None
    commands = []
    for c in calls:
        args = c.get("arguments")
        if not isinstance(args, dict) or not isinstance(args.get("commands"), list):
            return None
        commands.extend(args["commands"])
    if not commands:
        return "empty_final_call" if closing and not WAIT.search(message) else None
    if WAIT.search(message):
        return None
    if all(
        isinstance(c, dict)
        and isinstance(c.get("keystrokes"), str)
        and read_only_check(c["keystrokes"])
        for c in commands
    ):
        return "state_check"
    return None


def candidate_id(raw):
    # Use observed HEAD output, not a hash mentioned for comparison in prose.
    output = "\n".join(
        r.get("content", "") for r in (raw.get("observation") or {}).get("results", [])
    )
    ids = set(
        re.findall(r"^([0-9a-f]{7,40})(?:\s+\(HEAD -> [^)]+\).*)?\s*$", output, re.MULTILINE)
    )
    ids = {x for x in ids if re.search("[a-f]", x)}
    return next(iter(ids)) if len(ids) == 1 else None


def same_id(a, b):
    return a.startswith(b) or b.startswith(a)


def overlap(start, end, intervals):
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in intervals)


def commands(raw):
    calls = raw.get("tool_calls") or []
    result = []
    for call in calls:
        args = call.get("arguments") or {}
        if not isinstance(args, dict):
            continue
        if call["function_name"] == "bash_command":
            result.append(args.get("keystrokes", ""))
        elif call["function_name"] == "execute_commands":
            cmds = args.get("commands")
            if isinstance(cmds, list):
                result.extend(c.get("keystrokes", "") for c in cmds if isinstance(c, dict))
    return result


def normalized(raw):
    calls = raw.get("tool_calls") or []
    if calls and all(c["function_name"] == "bash_command" for c in calls):
        return {
            **raw,
            "tool_calls": [
                {
                    "function_name": "execute_commands",
                    "arguments": {"commands": [c["arguments"] for c in calls]},
                }
            ],
        }
    return raw


FINISHED = re.compile(
    r"\b(?:done|ready|finalized)\b|"
    r"(?:candidate|workspace|implementation|optimization|patch).{0,180}"
    r"(?:unchanged|complete|validated|verified|accepted|final|preserv)|"
    r"(?:final|one last).{0,100}(?:check|audit|verif)|"
    r"(?:no|without).{0,60}(?:further|additional|new|modif|edit|changes|research)|"
    r"(?:satisfy|satisfying).{0,100}(?:harness|tool)|"
    r"(?:required|requested).{0,60}(?:tool.call|verification)|"
    r"keep.{0,50}(?:unchanged|untouched)|no .{0,60}optimization",
    re.IGNORECASE | re.DOTALL,
)


RESEARCH = re.compile(
    r"new hypothesis|test whether|investigat|profil(?:e|ing)|"
    r"try (?:another|a different)|compare.{0,50}(?:variant|alternative)|"
    r"measur.{0,40}(?:variance|noise|distribution)|"
    r"determin.{0,40}(?:variance|noise|bottleneck)",
    re.IGNORECASE,
)


REJECTED = re.compile(
    r"WARNINGS: Call exactly one native tool|WARNINGS: Unknown function|"
    r"ERROR: Invalid arguments|WARNINGS: image_read requires|"
    r"REJECTED:.*No tools in this batch were executed|"
    r"ERROR:.*(?:not executed|no commands.*executed)",
    re.IGNORECASE | re.DOTALL,
)


MISSING_COMMAND = re.compile(
    r"(?m)(?:^|\n)(?:bash|sh|/bin/(?:ba)?sh): .*command not found|"
    r"(?m:^python[0-9.]*: can't open file)",
)


COMPLETIONS = {"submit", "task_complete", "mark_task_complete", "finish"}


SHELL_TOOLS = {"execute_commands", "bash_command"}


BASE = {"closing_text", "state_check", "empty_final_call"}


ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


PROMPT = re.compile(r"^(?:agent|root|user)@[^:$#\s]+:[^$#]*[$#]\s?")


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def clean_output(output):
    """Remove transport decoration, never performance values or program data."""
    lines = []
    for line in ANSI.sub("", output).splitlines():
        stripped = line.strip()
        if not stripped or stripped in {"_", "set +e"}:
            continue
        if PROMPT.match(stripped):
            continue
        if stripped in {"New Terminal Output:", "Current Terminal Screen:"}:
            continue
        if "__CMDEND__" in stripped or stripped.startswith("exit() {"):
            continue
        lines.append(stripped)
    return "\n".join(lines)


def combine(kinds):
    if not kinds or "unknown" in kinds:
        return "unknown"
    if "validation" in kinds:
        return "validation"
    if "restore" in kinds:
        return "restore"
    return "inspect"


def python_kind(code, depth=0):
    """Allow data inspection and literal validation subprocesses, not arbitrary code."""
    if depth > 4:
        return "unknown"
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "unknown"
    imports = {
        "pathlib",
        "json",
        "os",
        "sys",
        "hashlib",
        "subprocess",
        "time",
        "py_compile",
        "compileall",
        "re",
        "math",
        "ast",
        "statistics",
        "PIL",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(
            n.name.split(".")[0] not in imports for n in node.names
        ):
            return "unknown"
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] not in imports:
            return "unknown"
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Delete, ast.Raise)
        ):
            return "unknown"
    kinds = ["inspect"]
    allowed = {
        "print",
        "len",
        "str",
        "int",
        "float",
        "bool",
        "list",
        "dict",
        "tuple",
        "set",
        "sum",
        "min",
        "max",
        "sorted",
        "all",
        "any",
        "range",
        "enumerate",
        "zip",
        "Path",
        "read_text",
        "read_bytes",
        "exists",
        "is_file",
        "is_dir",
        "stat",
        "resolve",
        "glob",
        "rglob",
        "iterdir",
        "read",
        "readline",
        "readlines",
        "load",
        "loads",
        "dumps",
        "sha256",
        "md5",
        "hexdigest",
        "digest",
        "split",
        "splitlines",
        "strip",
        "rstrip",
        "lstrip",
        "join",
        "replace",
        "startswith",
        "endswith",
        "count",
        "find",
        "index",
        "items",
        "keys",
        "values",
        "get",
        "decode",
        "encode",
        "format",
        "lower",
        "upper",
        "match",
        "search",
        "findall",
        "fullmatch",
        "sub",
        "perf_counter",
        "monotonic",
        "time",
        "round",
        "getcwd",
        "listdir",
        "walk",
        "isclose",
        "median",
        "mean",
        "append",
        "extend",
        "convert",
        "tobytes",
        "throw",
        "AssertionError",
        "type",
    }
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Lambda):
            continue
        name = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
        )
        owner = ast.unparse(node.func.value) if isinstance(node.func, ast.Attribute) else ""
        if owner == "subprocess" and name in {"run", "check_call", "check_output", "Popen"}:
            try:
                command = ast.literal_eval(node.args[0])
            except (ValueError, TypeError, IndexError):
                return "unknown"
            if isinstance(command, list) and all(isinstance(x, str) for x in command):
                command = shlex.join(command)
            if not isinstance(command, str):
                return "unknown"
            kinds.append(shell_kind(command, depth + 1))
        elif owner in {"py_compile", "compileall"} and name in {
            "compile",
            "compile_file",
            "compile_dir",
        }:
            kinds.append("validation")
        elif name == "open":
            mode = node.args[1] if len(node.args) > 1 else None
            mode = next((k.value for k in node.keywords if k.arg == "mode"), mode)
            if mode is not None:
                try:
                    value = ast.literal_eval(mode)
                except (ValueError, TypeError):
                    return "unknown"
                if value not in {"r", "rb", "rt"}:
                    return "unknown"
        elif name not in allowed:
            return "unknown"
    return combine(kinds)


def shell_kind(command, depth=0):
    """A conservative shell allowlist; unseen writes or launches remain unknown."""
    if depth > 6 or not isinstance(command, str) or not command.strip():
        return "unknown"
    if any(x in command for x in ("\x03", "\x04")):
        return "unknown"
    quote, escaped = None, False
    for char in command:
        if escaped:
            escaped = False
        elif char == "\\" and quote != "'":
            escaped = True
        elif char == "`" and quote != "'":
            return "unknown"
        elif quote:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
    kinds = []
    # A literal Python heredoc is checked as code; the shell prefix stays checked.
    heredoc = re.search(
        r"\b(python[0-9.]*)\s+-\s*<<\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?\s*\n"
        r"(.*?)\n\2(?=\s*(?:\n|$))",
        command,
        re.DOTALL,
    )
    while heredoc:
        kinds.append(python_kind(heredoc.group(3), depth + 1))
        command = command[: heredoc.start()] + "__CHECKED_SCRIPT__" + command[heredoc.end() :]
        heredoc = re.search(
            r"\b(python[0-9.]*)\s+-\s*<<\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?\s*\n"
            r"(.*?)\n\2(?=\s*(?:\n|$))",
            command,
            re.DOTALL,
        )
    loop = re.search(
        r"\bfor\s+\w+\s+in\s+([^;\n]+)[;\n]\s*do\s+(.*?)\s*;?\s*done\b", command, re.DOTALL
    )
    if loop:
        # Literal iterations only; command substitutions are checked below in
        # ordinary commands, not treated as trusted loop values.
        if any(x in loop.group(1) for x in "$`;<>"):
            return "unknown"
        kinds.append(shell_kind(loop.group(2), depth + 1))
        command = command[: loop.start()] + "__CHECKED_SCRIPT__" + command[loop.end() :]
    command = re.sub(r"\$\(\([A-Za-z0-9_+\-*/%()\s]+\)\)", "__ARITHMETIC__", command)
    # A process substitution is a checked producer of data, not a file edit.
    process = re.search(r"<\(([^()]*)\)", command)
    if process:
        kinds.append(shell_kind(process.group(1), depth + 1))
        command = command[: process.start()] + "__READ_FILE__" + command[process.end() :]
    # Only read/validation command substitutions can be flattened.
    while "$(" in command:
        start = command.index("$(")
        quote = None
        escaped = False
        level = 1
        end = None
        for i in range(start + 2, len(command)):
            char = command[i]
            if escaped:
                escaped = False
            elif char == "\\" and quote != "'":
                escaped = True
            elif quote:
                if char == quote:
                    quote = None
            elif char in "\"'":
                quote = char
            elif char == "(":
                level += 1
            elif char == ")":
                level -= 1
                if not level:
                    end = i
                    break
        if end is None:
            return "unknown"
        kinds.append(shell_kind(command[start + 2 : end], depth + 1))
        command = command[:start] + "__READ__" + command[end + 1 :]
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|\n<>()")
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        lexer.commenters = ""
        tokens = list(lexer)
    except ValueError:
        return "unknown"
    groups, group = [], []
    file_output = False
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in {"(", ")", "{", "}"}:
            i += 1
            continue
        if token in {">", ">>", "<", "<<", "<<<", "&>", ">&"}:
            if token == "<" and i + 1 < len(tokens):
                # The producer, if any, was inspected before tokenization.
                i += 2
                continue
            if token == ">&" and i + 1 < len(tokens) and tokens[i + 1] in {"1", "2"}:
                if group and group[-1] in {"1", "2"}:
                    group.pop()
                i += 2
                continue
            if token not in {">", ">>", "&>"} or i + 1 >= len(tokens):
                return "unknown"
            target = tokens[i + 1]
            if not (target == "/dev/null" or target.startswith("/tmp/")):
                return "unknown"
            file_output |= target != "/dev/null"
            if group and group[-1] in {"1", "2"}:
                group.pop()
            i += 2
            continue
        if token and set(token) <= set(";&|\n"):
            if token == "&":
                return "unknown"
            if group:
                groups.append(group)
                group = []
        else:
            group.append(token)
        i += 1
    if group:
        groups.append(group)
    for parts in groups:
        while parts and (
            re.fullmatch(r"[A-Za-z_]\w*=.*", parts[0], re.DOTALL)
            or parts[0] in {"time", "/usr/bin/time", "command"}
        ):
            if (
                parts[0] in {"time", "/usr/bin/time"}
                and len(parts) > 1
                and parts[1].startswith("-")
            ):
                return "unknown"
            parts = parts[1:]
        if not parts:
            kinds.append("inspect")
            continue
        name, args = parts[0], parts[1:]
        if name == "__CHECKED_SCRIPT__":
            continue
        if name == "export":
            if not all(re.fullmatch(r"[A-Za-z_]\w*=.*", x, re.DOTALL) for x in args):
                return "unknown"
            kinds.append("inspect")
        elif (
            name in {"echo", "printf", "pwd", "true", ":", "test", "[", "cd", "exit", "logout"}
            or name == "set"
            and all(x in {"-e", "+e", "-u", "+u", "-o", "+o", "pipefail"} for x in args)
        ):
            kinds.append("inspect")
        elif name in {
            "cat",
            "head",
            "tail",
            "wc",
            "grep",
            "rg",
            "sha256sum",
            "md5sum",
            "sha1sum",
            "cksum",
            "stat",
            "ls",
            "du",
            "df",
            "free",
            "ps",
            "pgrep",
            "uname",
            "hostname",
            "whoami",
            "date",
            "uptime",
            "cut",
            "tr",
            "sort",
            "uniq",
            "cmp",
            "diff",
            "file",
            "readlink",
            "realpath",
        }:
            if name == "sort" and any(x == "-o" or x.startswith("--output") for x in args):
                return "unknown"
            kinds.append("inspect")
        elif name == "find":
            if any(x.startswith(("-exec", "-ok", "-delete", "-fprint")) for x in args):
                return "unknown"
            kinds.append("inspect")
        elif name == "sed":
            if "-n" not in args or any(x.startswith(("-i", "--in-place")) for x in args):
                return "unknown"
            scripts = [x for x in args if re.fullmatch(r"(?:\d+(?:,\d+)?|/[^/]+/)p", x)]
            if not scripts:
                return "unknown"
            kinds.append("inspect")
        elif name in {"awk", "gawk"}:
            if any("system(" in x or "getline" in x or ">" in x for x in args):
                return "unknown"
            kinds.append("inspect")
        elif name == "git":
            while args and args[0] in {"-C", "--no-pager"}:
                args = args[2:] if args[0] == "-C" else args[1:]
            if not args or args[0] not in {
                "status",
                "log",
                "show",
                "rev-parse",
                "diff",
                "diff-tree",
                "diff-index",
                "ls-files",
                "grep",
                "blame",
                "symbolic-ref",
                "branch",
                "restore",
                "switch",
                "checkout",
                "reset",
                "stash",
                "worktree",
            }:
                return "unknown"
            if args[0] in {"restore", "switch", "checkout", "reset"}:
                if args[0] == "reset" and "--hard" not in args:
                    return "unknown"
                if any(x in {"-b", "-B", "-c", "-C", "--orphan", "--create"} for x in args[1:]):
                    return "unknown"
                kinds.append("restore")
                continue
            if args[0] in {"stash", "worktree"} and (len(args) < 2 or args[1] != "list"):
                return "unknown"
            if any(
                x in {"--ext-diff", "--textconv", "--output", "-D", "-d", "-m", "-M"}
                or x.startswith("--output=")
                for x in args
            ):
                return "unknown"
            if args[0] == "branch" and not any(
                x in {"--show-current", "--list", "-a", "-avv", "-v"} for x in args[1:]
            ):
                return "unknown"
            if (
                args[0] == "symbolic-ref"
                and len([x for x in args[1:] if not x.startswith("-")]) > 1
            ):
                return "unknown"
            kinds.append("inspect")
        elif re.fullmatch(r"python[0-9.]*", name) or name.endswith(("/python", "/python3")):
            if "-c" in args:
                at = args.index("-c")
                kinds.append(
                    python_kind(args[at + 1], depth + 1) if at + 1 < len(args) else "unknown"
                )
            elif "-m" in args:
                at = args.index("-m")
                if at + 1 >= len(args) or args[at + 1] not in {
                    "compileall",
                    "py_compile",
                    "pytest",
                }:
                    return "unknown"
                kinds.append("validation")
            else:
                return "unknown"
        elif name.endswith("/workload/run.sh") or name in {"workload/run.sh", "./workload/run.sh"}:
            kinds.append("validation")
        elif name in {"bash", "sh", "/bin/bash", "/bin/sh"}:
            if len(args) >= 2 and args[0] in {"-c", "-lc"}:
                kinds.append(shell_kind(args[1], depth + 1))
            elif len(args) == 1 and args[0].endswith("workload/run.sh"):
                kinds.append("validation")
            else:
                return "unknown"
        elif name in {"cargo", "pytest"}:
            if name == "cargo" and (
                not args
                or args[0] not in {"build", "test", "check", "fmt"}
                or (args[0] == "fmt" and "--check" not in args)
            ):
                return "unknown"
            kinds.append("validation")
        elif name.endswith("julia") and "-e" in args:
            at = args.index("-e")
            if at + 1 >= len(args):
                return "unknown"
            code = args[at + 1]
            if re.fullmatch(r"print(?:ln)?\(Base\.JLOptions\(\)\.[A-Za-z_]+\)", code):
                kinds.append("inspect")
            else:
                return "unknown"
        else:
            return "unknown"
    result = combine(kinds)
    return "unknown" if file_output and result == "inspect" else result


def action_kind(event):
    """Interpret one reply, without deciding yet that repetition is unproductive."""
    names = event["tool_names"]
    if names and set(names) <= COMPLETIONS:
        return "completion"
    if event["narrow_category"] is not None:
        return event["narrow_category"]
    observed = event["observation"].lstrip()
    if REJECTED.match(observed) or (
        observed.startswith("Previous response had")
        and REJECTED.search(observed.split("New Terminal Output:", 1)[0])
    ):
        return "protocol_error"
    if not names:
        if event["no_tool_warning"] or (
            FINISHED.search(event["message"]) and not RESEARCH.search(event["message"])
        ):
            return "closing_text"
        return "text"
    if not set(names) <= SHELL_TOOLS:
        return "unknown"
    commands = event["commands"]
    if not commands or all(not command.strip() for command in commands):
        return "poll"
    if (
        len(commands) == 1
        and MISSING_COMMAND.search(event["observation"])
        and not re.search(r"[;&|<>`\n]", commands[0].strip())
    ):
        return "missing_command"
    return combine([shell_kind(command) for command in commands])


def classify_events(data):
    """Require observed repetition; source-changing or unknown actions reset evidence."""
    read_seen = Counter()
    action_seen = Counter()
    message_seen = Counter()
    intent_seen = Counter()
    previous_commit = None
    validation_pending = False
    validation_replay_pending = False
    environment = {}
    counts = Counter()
    for event in data["events"]:
        event["action_kind"] = action_kind(event)
        event["loop_kind"] = None
        event["repeat_evidence"] = None
        if event["phase"] is None:
            read_seen.clear()
            action_seen.clear()
            message_seen.clear()
            intent_seen.clear()
            validation_pending = validation_replay_pending = False
            continue
        commit = event["candidate_commit"]
        if previous_commit and commit and not same_id(previous_commit, commit):
            read_seen.clear()
            action_seen.clear()
            message_seen.clear()
            intent_seen.clear()
        if commit:
            previous_commit = commit
        # Changing explicit environment inputs starts a fresh evidence epoch.
        for command in event["commands"]:
            for match in re.finditer(r"\bexport\s+([A-Za-z_]\w*)=([^\s;\n]+)", command):
                name, value = match.groups()
                if name in environment and environment[name] != value:
                    read_seen.clear()
                    action_seen.clear()
                    message_seen.clear()
                    intent_seen.clear()
                environment[name] = value
        kind = event["action_kind"]
        counts[kind] += 1
        closed = bool(FINISHED.search(event["message"])) and not RESEARCH.search(event["message"])
        commands = event["commands"]
        if kind == "validation":
            # A fresh name for a validation output is not a fresh experiment.
            # Only explicit output destinations are normalized; source/input
            # paths and environment parameters remain distinct.
            text = "\n".join(commands)
            targets = re.findall(r"(?<![<])>{1,2}\s*(/tmp/[A-Za-z0-9_.\-/]+)", text)
            for ordinal, target in enumerate(dict.fromkeys(targets)):
                text = re.sub(
                    re.escape(target) + r"(?=$|[\s;\"'|&)])",
                    f"/tmp/__validation_output_{ordinal}__",
                    text,
                )
            key = text
        else:
            key = json.dumps(commands, ensure_ascii=False)
        intent = re.sub(r"\s+", " ", event["message"]).strip()
        intent_seen[(key, intent)] += 1
        output = clean_output(event["observation"])
        if kind in BASE:
            event["loop_kind"] = kind
        elif kind == "completion":
            event["loop_kind"] = "completion_request"
        elif kind == "protocol_error":
            match = REJECTED.search(event["observation"])
            sig = match.group(0).split("\n")[0] if match else event["observation"]
            action_seen["error:" + sig] += 1
            if action_seen["error:" + sig] >= 3:
                event["loop_kind"] = "rejected_call_replay"
                event["repeat_evidence"] = {
                    "previous_identical_rejections": action_seen["error:" + sig] - 1
                }
        elif kind == "missing_command":
            sig = "missing:" + key
            action_seen[sig] += 1
            if action_seen[sig] >= 3:
                event["loop_kind"] = "failed_command_replay"
                event["repeat_evidence"] = {
                    "previous_identical_missing_command": action_seen[sig] - 1
                }
        elif kind == "inspect":
            sig = (key, digest(output))
            read_seen[sig] += 1
            action_seen[key] += 1
            if (read_seen[sig] >= 3 and intent_seen[(key, intent)] >= 3) or (
                closed and read_seen[sig] >= 2
            ):
                event["loop_kind"] = "evidence_read_replay"
                event["repeat_evidence"] = {
                    "previous_identical_command_output": read_seen[sig] - 1,
                    "output_sha256": sig[1],
                    "explicit_final_intent": closed,
                }
            elif closed and action_seen[key] >= 4:
                # Terminal screen snapshots can contain different amounts of old
                # output; repeated identical reads plus explicit final intent still
                # expose a repeated checking action, without claiming byte equality.
                event["loop_kind"] = "final_read_replay"
                event["repeat_evidence"] = {
                    "previous_identical_command": action_seen[key] - 1,
                    "explicit_final_intent": True,
                }
        elif kind == "validation":
            action_seen[key] += 1
            if action_seen[key] >= 4 and closed:
                event["loop_kind"] = "final_validation_replay"
                event["repeat_evidence"] = {
                    "previous_identical_command": action_seen[key] - 1,
                    "explicit_final_intent": True,
                }
            validation_pending = True
            validation_replay_pending = event["loop_kind"] is not None
        elif kind == "restore":
            sig = (key, digest(output))
            read_seen[sig] += 1
            if (
                closed
                and read_seen[sig] >= 3
                and re.search(r"git(?:\s+-C\s+\S+)?\s+status\b", "\n".join(event["commands"]))
                and (
                    "working tree clean" in output
                    or re.search(r"(?m)^## (?:main|master)\b", output)
                )
            ):
                event["loop_kind"] = "same_state_restore_replay"
                event["repeat_evidence"] = {
                    "previous_identical_restore_and_state_output": read_seen[sig] - 1,
                    "output_sha256": sig[1],
                    "explicit_final_intent": True,
                }
        elif kind == "poll" and validation_pending:
            if validation_replay_pending:
                event["loop_kind"] = "final_validation_poll"
                event["repeat_evidence"] = {"continues_already_identified_validation_replay": True}
        elif kind == "text":
            text = re.sub(r"\s+", " ", event["message"]).strip()
            message_seen[text] += 1
            if text and message_seen[text] >= 3 and not RESEARCH.search(text):
                event["loop_kind"] = "text_replay"
                event["repeat_evidence"] = {"previous_identical_text": message_seen[text] - 1}
        else:
            read_seen.clear()
            action_seen.clear()
            message_seen.clear()
            intent_seen.clear()
            validation_pending = validation_replay_pending = False
        if kind not in {"poll", "validation", "closing_text"}:
            validation_pending = validation_replay_pending = False
    return dict(counts)


def accepted(sequence, mode):
    if mode == "narrow":
        return len(sequence) >= 2 and max(Counter(e["category"] for e in sequence).values()) >= 2
    # Preserve every already-recognized traditional loop. Added controls can
    # connect it, but an isolated two-call submission is never a loop.
    run = []
    for e in sequence:
        if e["narrow_category"] in BASE:
            run.append(e["narrow_category"])
            if len(run) >= 2 and max(Counter(run).values()) >= 2:
                return True
        else:
            run = []
    counts = Counter(e["category"] for e in sequence)
    if set(counts) == {"completion_request"}:
        return False
    return len(sequence) >= 6 and max(counts.values(), default=0) >= 2


def segments(data, mode):
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    active = [
        (p["start"], p["end"])
        for p in data["phases"]
        if p["name"].startswith("checkpoint-") and p["start"] is not None and p["end"] is not None
    ]
    verifiers = [p for p in data["phases"] if p["verifier_start"] is not None]
    errors = [p["end"] for p in data["phases"] if p["error"] and p["end"] is not None]
    measurement = {m["phase"]: m for m in data["measurements"]}
    # Changed timing alone does not demonstrate research: an unchanged final
    # candidate can be resubmitted hundreds of times. Such bridges require an
    # already-established repeated-final-validation sequence and correct results
    # on both sides. Ordinary or failed/new-candidate verification still breaks.
    repeated = {}
    repeated_final = {}
    previous = None
    for p in data["phases"]:
        m = measurement.get(p["name"])
        if p["verifier_start"] is not None:
            key = (m["verdict"], m["value"], m["unit"]) if m is not None else None
            repeated[p["name"]] = key is not None and key == previous
            repeated_final[p["name"]] = (
                key is not None
                and previous is not None
                and str(key[0]).upper() in {"CORRECT", "ACCEPTED"}
                and str(previous[0]).upper() in {"CORRECT", "ACCEPTED"}
                and key[2] == previous[2]
            )
            previous = key
    output, sequence = [], []
    identity = None

    def flush():
        nonlocal sequence, identity
        if accepted(sequence, mode):
            a, b = sequence[0]["ts"], sequence[-1]["ts"]
            bridges = [p for p in verifiers if a < p["verifier_start"] <= b]
            output.append(
                {
                    "start": sequence[0]["timestamp"],
                    "end": sequence[-1]["timestamp"],
                    "start_ts": a,
                    "end_ts": b,
                    "active_seconds": overlap(a, b, active),
                    "wall_seconds": b - a,
                    "turns": len(sequence),
                    "candidate_commit": identity,
                    "categories": dict(Counter(e["category"] for e in sequence)),
                    "verifier_bridges": [p["name"] for p in bridges],
                    "nonidentical_timing_bridges": [
                        p["name"] for p in bridges if not repeated[p["name"]]
                    ],
                    "repeated_verifier_seconds": sum(
                        max(0, min(b, p["verifier_end"]) - max(a, p["verifier_start"]))
                        for p in bridges
                        if p["verifier_end"] is not None
                    ),
                    "events": sequence,
                }
            )
        sequence, identity = [], None

    for i, event in enumerate(data["events"]):
        category = event["narrow_category"] if mode == "narrow" else event["loop_kind"]
        if event["phase"] is None or category is None:
            flush()
            continue
        stamp = event["ts"]
        candidate = event["candidate_commit"]
        if sequence:
            last = sequence[-1]["ts"]
            broken = any(last < end <= stamp for end in errors)
            for p in verifiers:
                if last < p["verifier_start"] <= stamp:
                    final_replay = (
                        mode == "unified"
                        and repeated_final[p["name"]]
                        and any(e["category"] == "final_validation_replay" for e in sequence)
                        and category
                        in {
                            "final_validation_replay",
                            "closing_text",
                            "completion_request",
                            "state_check",
                            "evidence_read_replay",
                            "final_read_replay",
                        }
                    )
                    if mode == "narrow" or (not repeated[p["name"]] and not final_replay):
                        broken = True
            if identity and candidate and not same_id(identity, candidate):
                broken = True
            if broken:
                flush()
        if candidate:
            identity = candidate
        sequence.append(
            {
                "index": i,
                "ts": stamp,
                "timestamp": event["timestamp"],
                "phase": event["phase"],
                "category": category,
                "narrow_category": event["narrow_category"],
                "source": event["source"],
                "step_id": event["step_id"],
                "message": event["message"][:1600],
                "commands": event["commands"],
                "tool_names": event["tool_names"],
                "repeat_evidence": event["repeat_evidence"],
            }
        )
    flush()
    return output


def metrics(data, recognized):
    total = data["work_agent_seconds"]
    longest = max(recognized, key=lambda s: s["active_seconds"], default=None)
    return {
        "work_agent_seconds": total,
        "spin_seconds": sum(s["active_seconds"] for s in recognized),
        "max_continuous_seconds": longest["active_seconds"] if longest else 0,
        "max_continuous_turns": max((s["turns"] for s in recognized), default=0),
        "segments": len(recognized),
        "longest": {k: v for k, v in longest.items() if k != "events"} if longest else None,
        "repeated_verifier_seconds": sum(s["repeated_verifier_seconds"] for s in recognized),
    }


def repeated_failure_stalls(data):
    """Separate non-retryable request failures with no recorded model reply."""
    runs, run = [], []
    phases_with_reply = {e["phase"] for e in data["events"]}

    def flush():
        if len(run) >= 3:
            runs.append(
                {
                    "phases": [p["name"] for p in run],
                    "error": run[0]["error"],
                    "agent_seconds": sum(p["end"] - p["start"] for p in run),
                    "note": "Repeated non-retryable failures with no recorded reply; not classified as agent intent.",
                }
            )

    for phase in data["phases"]:
        if (
            phase["name"].startswith("checkpoint-")
            and phase["error"] in {"BadRequestError", "ContentPolicyViolationError"}
            and phase["start"] is not None
            and phase["end"] is not None
            and phase["name"] not in phases_with_reply
        ):
            if run and phase["error"] != run[-1]["error"]:
                flush()
                run = []
            run.append(phase)
        else:
            flush()
            run = []
    flush()
    return runs


def verify_segments(data, recognized):
    last = None
    for segment in recognized:
        ix = [e["index"] for e in segment["events"]]
        assert ix == list(range(ix[0], ix[-1] + 1))
        assert len(ix) == segment["turns"]
        assert 0 <= segment["active_seconds"] <= segment["wall_seconds"] + 1e-6
        if last is not None:
            assert last <= segment["start_ts"]
        last = segment["end_ts"]
        assert all(data["events"][i]["phase"] is not None for i in ix)


def load_trial(trial: Path) -> dict:
    """Collect completed work intervals and unique replies, retaining provenance.

    Checkpoint-local step/tool IDs are not reply identities. Identical archived
    payloads at the same timestamp are deduplicated; conflicting payloads fail.
    A completed trial is required so missing time is not silently scored as zero.
    """
    trial = trial.resolve()
    sources = {}

    def read(path):
        blob = path.read_bytes()
        sources[str(path)] = {
            "sha256": hashlib.sha256(blob).hexdigest(),
            "bytes": len(blob),
        }
        try:
            if path.name == "review-trajectory.jsonl":
                steps = []
                for line in blob.splitlines():
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if not isinstance(record, dict) or record.get("kind") not in {
                        "step", "phase_end"
                    }:
                        raise ValueError("invalid BOXBOX target journal record")
                    if record["kind"] == "step":
                        if not isinstance(record.get("step"), dict):
                            raise ValueError("BOXBOX target journal step must be an object")
                        steps.append(record["step"])
                return {"steps": steps}
            return json.loads(blob)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error

    result = read(trial / "result.json")
    if not result.get("finished_at"):
        raise ValueError(f"{trial}: trial has not finished")
    phases = []
    names = set()
    for step in result["step_results"]:
        name = step["step_name"]
        if name in names:
            raise ValueError(f"{trial}: duplicate phase {name}")
        names.add(name)
        execution = step.get("agent_execution") or {}
        verifier = step.get("verifier") or {}
        phase = {
            "name": name,
            "start": seconds(execution["started_at"]) if execution.get("started_at") else None,
            "end": seconds(execution["finished_at"]) if execution.get("finished_at") else None,
            "verifier_start": seconds(verifier["started_at"])
            if verifier.get("started_at")
            else None,
            "verifier_end": seconds(verifier["finished_at"])
            if verifier.get("finished_at")
            else None,
            "error": (step.get("exception_info") or {}).get("exception_type"),
            "error_message": (step.get("exception_info") or {}).get("exception_message", "")[
                :2000
            ],
        }
        for start, end in (("start", "end"), ("verifier_start", "verifier_end")):
            a, b = phase[start], phase[end]
            if (a is None) != (b is None) or (a is not None and b < a):
                raise ValueError(f"{trial}: incomplete or reversed {start}/{end} in {name}")
        phases.append(phase)
    active = sorted(
        (p for p in phases if p["name"].startswith("checkpoint-") and p["start"] is not None),
        key=lambda p: p["start"],
    )
    if not active:
        raise ValueError(f"{trial}: no completed checkpoint work intervals")
    if any(b["start"] < a["end"] for a, b in pairwise(active)):
        raise ValueError(f"{trial}: overlapping work intervals")
    work = sum(p["end"] - p["start"] for p in active)
    if work <= 0:
        raise ValueError(f"{trial}: no positive work-agent duration")
    paths = sorted(
        [
            *trial.glob("checkpoints/*/agent/trajectory.json"),
            *trial.glob("agent/trajectory.json"),
            *trial.glob("checkpoints/*/agent/trajectory.cont-*.json"),
            *trial.glob("agent/trajectory.cont-*.json"),
            *trial.glob("agent/review-trajectory.jsonl"),
        ]
    )
    if not paths:
        raise ValueError(f"{trial}: no saved trajectories")
    by_stamp = {}
    raw_count = 0
    for path in paths:
        for raw in read(path)["steps"]:
            if raw.get("source") != "agent":
                continue
            raw_count += 1
            stamp = seconds(raw["timestamp"])
            payload = {
                key: raw.get(key)
                for key in ("message", "reasoning_content", "tool_calls", "observation")
            }
            signature = digest(json.dumps(payload, sort_keys=True))
            if stamp in by_stamp:
                if by_stamp[stamp]["reply_signature"] != signature:
                    raise ValueError(f"{path}: conflicting replies at {raw['timestamp']}")
                continue
            matched = [p["name"] for p in active if p["start"] <= stamp <= p["end"]]
            if len(matched) > 1:
                raise ValueError(f"{path}: reply belongs to multiple work intervals")
            observed = "\n".join(
                r.get("content", "") for r in (raw.get("observation") or {}).get("results", [])
            )
            warning = "Your response contained no tool calls" in observed
            calls = raw.get("tool_calls") or []
            by_stamp[stamp] = {
                "ts": stamp,
                "timestamp": raw["timestamp"],
                "source": str(path),
                "step_id": raw["step_id"],
                "phase": matched[0] if matched else None,
                "message": raw.get("message") or "",
                "tool_names": [call["function_name"] for call in calls],
                "tool_ids": [call.get("tool_call_id") for call in calls],
                "commands": commands(raw),
                "observation": observed,
                "no_tool_warning": warning,
                "narrow_category": narrow_category(normalized(raw), warning),
                "candidate_commit": candidate_id(raw),
                "reply_signature": signature,
            }
    measurements = []
    for path in sorted(trial.glob("checkpoints/*/verifier/measurement.json")):
        measurement = read(path)
        measurements.append(
            {
                "phase": path.parent.parent.name,
                "source": str(path),
                "verdict": measurement["verdict"],
                "value": measurement.get("value"),
                "unit": measurement.get("unit"),
                "measurement": measurement,
            }
        )
    for name, record in sources.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"{name}: source changed during collection")
    return {
        "trial": str(trial),
        "phases": phases,
        "events": sorted(by_stamp.values(), key=lambda e: e["ts"]),
        "work_agent_seconds": work,
        "measurements": measurements,
        "raw_replies": raw_count,
        "source_files": sources,
    }


def analyze_trial(trial: Path) -> dict:
    """Return labels and segment ranges without copying terminal transcripts."""
    data = load_trial(trial)
    action_counts = classify_events(data)
    found = {mode: segments(data, mode) for mode in MODES}
    for recognized in found.values():
        verify_segments(data, recognized)
        assert sum(s["active_seconds"] for s in recognized) <= data["work_agent_seconds"] + 1e-6
    for narrow in found["narrow"]:
        assert any(
            broad["start_ts"] <= narrow["start_ts"] and broad["end_ts"] >= narrow["end_ts"]
            for broad in found["unified"]
        )
    scores = {mode: metrics(data, found[mode]) for mode in MODES}
    for score in scores.values():
        score["spin_share"] = score["spin_seconds"] / score["work_agent_seconds"]
    # Source + timestamp locates the full action/observation in the raw archive.
    # Store labels once; every segment refers to a contiguous index range.
    turns = [
        {
            "index": i,
            **{
                key: event[key]
                for key in (
                    "timestamp",
                    "source",
                    "step_id",
                    "phase",
                    "action_kind",
                    "loop_kind",
                    "narrow_category",
                    "repeat_evidence",
                    "candidate_commit",
                )
            },
        }
        for i, event in enumerate(data["events"])
    ]
    ranges = {
        mode: [
            {
                **{key: value for key, value in segment.items() if key != "events"},
                "first_turn": segment["events"][0]["index"],
                "last_turn": segment["events"][-1]["index"],
            }
            for segment in recognized
        ]
        for mode, recognized in found.items()
    }
    return {
        "trial": data["trial"],
        "source_files": data["source_files"],
        "coverage": {
            "raw_turns": data["raw_replies"],
            "unique_turns": len(turns),
            "archived_duplicates": data["raw_replies"] - len(turns),
            "work_turns": sum(turn["phase"] is not None for turn in turns),
        },
        "action_counts": action_counts,
        "metrics": scores,
        "segments": ranges,
        "turns": turns,
        "request_failure_stalls": repeated_failure_stalls(data),
    }


def summarize(attempts: list[dict], mode: str) -> dict:
    """Aggregate seconds before dividing; attempts are not equally weighted."""
    scores = [attempt["metrics"][mode] for attempt in attempts]
    work = sum(score["work_agent_seconds"] for score in scores)
    spin = sum(score["spin_seconds"] for score in scores)
    return {
        "attempts": len(attempts),
        "work_agent_seconds": work,
        "spin_seconds": spin,
        "spin_share": spin / work if work else None,
        "attempts_ge20_turns": sum(score["max_continuous_turns"] >= 20 for score in scores),
        "attempts_ge30_minutes": sum(score["max_continuous_seconds"] >= 1800 for score in scores),
        "repeated_verifier_seconds": sum(score["repeated_verifier_seconds"] for score in scores),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("trials", type=Path, nargs="+", help="Completed trial directories.")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New JSON report file; its parent must exist. Existing files are never overwritten.",
    )
    args = parser.parse_args(argv)
    try:
        paths = [path.resolve() for path in args.trials]
        if len(paths) != len(set(paths)):
            raise ValueError("Each trial may be specified only once")
        if args.output.exists():
            raise FileExistsError(f"Output already exists: {args.output}")
        if not args.output.parent.is_dir():
            raise FileNotFoundError(f"Output parent does not exist: {args.output.parent}")
        attempts = []
        for path in paths:
            try:
                attempt = analyze_trial(path)
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path}: {error}") from error
            attempts.append(attempt)
            score = attempt["metrics"]["unified"]
            print(
                f"{path.name}: {score['spin_share']:.2%} unified spin, "
                f"{score['segments']} segments",
                file=sys.stderr,
                flush=True,
            )
        report = {
            "analyzed_at": datetime.now(UTC).isoformat(),
            "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "summary": {mode: summarize(attempts, mode) for mode in MODES},
            "attempts": attempts,
        }
        payload = json.dumps(report, indent=2) + "\n"
        with args.output.open("x") as stream:
            stream.write(payload)
    except (OSError, ValueError) as error:
        parser.exit(2, f"spin: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
