#!/usr/bin/env node
// Thin launcher: runs the Python CLI through uv (https://docs.astral.sh/uv/).
// uv installs the bundled wheel and downloads a suitable Python on first run,
// so users need nothing but Node. If uv isn't installed, the official uv binary
// is fetched from Astral's GitHub releases into ~/.cache/pl-agent/uv.
// stdout is never written to here, so `pl-agent mcp` stays a clean MCP stream.
"use strict";

const { spawn, spawnSync } = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { pathToFileURL } = require("node:url");

const pkg = require("../package.json");
const wheel = path.join(__dirname, "..", "dist", `premier_league_agent-${pkg.version}-py3-none-any.whl`);
const checkout = path.resolve(__dirname, "..", "..");
const unbuilt = !fs.existsSync(wheel) && __dirname === path.join(checkout, "npm", "bin");
const SOURCE = process.env.PL_AGENT_SOURCE || (unbuilt ? checkout : pathToFileURL(wheel).href);
const isWin = process.platform === "win32";
const exe = (name) => (isWin ? `${name}.exe` : name);

function log(msg) {
  process.stderr.write(`[pl-agent] ${msg}\n`);
}

function onPath(cmd) {
  const r = spawnSync(cmd, ["--version"], { stdio: "ignore", shell: false });
  return r.status === 0;
}

function uvTarget() {
  const arch = { x64: "x86_64", arm64: "aarch64" }[process.arch];
  if (!arch) return null;
  if (process.platform === "darwin") return `${arch}-apple-darwin`;
  if (process.platform === "win32") return `${arch}-pc-windows-msvc`;
  if (process.platform === "linux") {
    const musl = fs.existsSync("/etc/alpine-release");
    return `${arch}-unknown-linux-${musl ? "musl" : "gnu"}`;
  }
  return null;
}

async function download(url, dest) {
  const res = await fetch(url, { redirect: "follow" });
  if (!res.ok) throw new Error(`download failed: ${res.status} ${url}`);
  fs.writeFileSync(dest, Buffer.from(await res.arrayBuffer()));
}

function extract(archive, dir) {
  const ok = (cmd, args) => spawnSync(cmd, args, { stdio: "inherit" }).status === 0;
  if (!isWin) return ok("tar", ["-xzf", archive, "-C", dir]);
  // Use Windows' own bsdtar (reads .zip); a GNU tar from Git Bash on PATH treats "C:" as a host.
  const sysTar = path.join(process.env.SystemRoot || "C:\\Windows", "System32", "tar.exe");
  if (fs.existsSync(sysTar) && ok(sysTar, ["-xf", archive, "-C", dir])) return true;
  const ps = `Expand-Archive -LiteralPath '${archive.replace(/'/g, "''")}' -DestinationPath '${dir.replace(/'/g, "''")}' -Force`;
  return ok("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command", ps]);
}

async function bootstrapUv() {
  const dir = path.join(
    process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache"),
    "pl-agent",
    "uv"
  );
  const uvx = path.join(dir, exe("uvx"));
  if (fs.existsSync(uvx)) return uvx;
  const target = uvTarget();
  if (!target) {
    throw new Error(
      `no prebuilt uv for ${process.platform}/${process.arch}; install uv: https://docs.astral.sh/uv/`
    );
  }
  const archive = `uv-${target}.${isWin ? "zip" : "tar.gz"}`;
  const url = `https://github.com/astral-sh/uv/releases/latest/download/${archive}`;
  log(`first run: downloading uv (${target}) from Astral's GitHub releases...`);
  fs.mkdirSync(dir, { recursive: true });
  const tmp = path.join(dir, archive);
  await download(url, tmp);
  if (!extract(tmp, dir)) {
    fs.rmSync(tmp, { force: true });
    throw new Error("could not extract uv archive");
  }
  fs.rmSync(tmp, { force: true });
  // archives contain either the binaries or a uv-<target>/ folder
  const nested = path.join(dir, `uv-${target}`);
  if (fs.existsSync(nested)) {
    for (const f of fs.readdirSync(nested)) fs.renameSync(path.join(nested, f), path.join(dir, f));
    fs.rmSync(nested, { recursive: true, force: true });
  }
  if (!isWin) {
    for (const f of ["uv", "uvx"]) {
      const p = path.join(dir, f);
      if (fs.existsSync(p)) fs.chmodSync(p, 0o755);
    }
  }
  if (!fs.existsSync(uvx)) throw new Error(`uvx not found after extracting ${archive}`);
  return uvx;
}

async function main() {
  let uvx = process.env.PL_AGENT_UVX || (onPath("uvx") ? "uvx" : null);
  if (!uvx) {
    try {
      uvx = await bootstrapUv();
    } catch (e) {
      log(String(e.message || e));
      log("Install uv manually (https://docs.astral.sh/uv/getting-started/installation/) and run again.");
      process.exit(127);
    }
  }
  const args = ["--quiet", "--from", SOURCE, "pl-agent", ...process.argv.slice(2)];
  const child = spawn(uvx, args, { stdio: "inherit", env: { ...process.env, PYTHONIOENCODING: "utf-8" } });
  for (const sig of ["SIGINT", "SIGTERM", "SIGHUP"]) {
    process.on(sig, () => child.kill(sig));
  }
  child.on("error", (e) => {
    log(`could not start uvx: ${e.message}`);
    process.exit(127);
  });
  child.on("exit", (code, signal) => {
    if (signal) process.kill(process.pid, signal);
    process.exit(code ?? 1);
  });
}

main();
