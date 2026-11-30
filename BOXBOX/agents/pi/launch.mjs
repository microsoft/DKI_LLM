/** Own a CLI process and its logs; stop it from a separate container exec. */
import { spawn } from "node:child_process";
import { closeSync, existsSync, readFileSync, readdirSync, openSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [operation, directory] = process.argv.slice(2);
const cancelled = join(directory, "cancelled");
const pidFile = join(directory, "process.json");

function processInfo(pid) {
  try {
    const text = readFileSync(`/proc/${pid}/stat`, "utf8");
    const fields = text.slice(text.lastIndexOf(")") + 2).trim().split(/\s+/);
    return { pid: Number(pid), parent: Number(fields[1]), start: fields[19], state: fields[0] };
  } catch { return null; }
}

function alive(info) {
  const current = processInfo(info.pid);
  return current?.start === info.start && current.state !== "Z";
}

function signal(info, sig) {
  if (!alive(info)) return;
  try { process.kill(info.pid, sig); } catch (error) {
    if (error.code !== "ESRCH") throw error;
  }
}

function descendants(root) {
  const all = readdirSync("/proc").filter((name) => /^\d+$/.test(name)).map(processInfo).filter(Boolean);
  const result = [root];
  const seen = new Set([root.pid]);
  for (let i = 0; i < result.length; i++) {
    for (const info of all) {
      if (info.parent === result[i].pid && !seen.has(info.pid)) {
        seen.add(info.pid);
        result.push(info);
      }
    }
  }
  return result;
}

if (operation === "stop") {
  // The sentinel also covers cancellation before the launcher publishes its PID.
  writeFileSync(cancelled, "");
  if (existsSync(pidFile)) {
    const root = JSON.parse(readFileSync(pidFile, "utf8"));
    if (alive(root)) {
      const targets = descendants(root);
      signal(root, "SIGTERM");
      for (const target of targets.slice(1).reverse()) signal(target, "SIGTERM");
      for (let i = 0; i < 20 && targets.some(alive); i++) await delay(100);
      for (const target of targets.reverse()) signal(target, "SIGKILL");
    }
  }
} else if (operation === "run") {
  const request = JSON.parse(readFileSync(join(directory, "request.json"), "utf8"));
  const stdout = openSync(join(directory, "events.jsonl"), "a");
  const stderr = openSync(join(directory, "stderr.log"), "a");
  writeFileSync(pidFile, JSON.stringify(processInfo(process.pid)));
  if (existsSync(cancelled)) process.exit(143);
  const child = spawn("pi", request.args, { stdio: ["ignore", stdout, stderr] });
  let cancelledBySignal = false;
  const terminate = () => {
    cancelledBySignal = true;
    child.kill("SIGTERM");
  };
  process.on("SIGTERM", terminate);
  process.on("SIGHUP", terminate);
  child.on("error", (error) => {
    writeFileSync(join(directory, "exit.json"), JSON.stringify({ code: 1, error: error.code }));
    process.exitCode = 1;
  });
  child.on("close", (code, signal) => {
    closeSync(stdout);
    closeSync(stderr);
    const exitCode = cancelledBySignal ? 143 : (code ?? 1);
    writeFileSync(join(directory, "exit.json"), JSON.stringify({ code: exitCode, signal }));
    process.exitCode = exitCode;
  });
} else {
  throw new Error("Expected run or stop and a segment directory");
}
