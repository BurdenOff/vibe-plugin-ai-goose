import { afterAll, describe, expect, it } from "bun:test";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  CLI_ARGS_FN,
  createPlugin,
  createPrereqsRoutes,
  gooseConfigPath,
  gooseConfiguredProvider,
  providerReadiness,
} from "../index.js";
import type { VendorCliEnv } from "../vendor-cli.js";

const BIN = "/usr/bin/goose";

const CONFIGURED = "GOOSE_PROVIDER: anthropic\nGOOSE_MODEL: claude-sonnet-4\n";

function host(
  version: string | null,
  present = true,
  config: string | null = CONFIGURED,
  overrides: Partial<VendorCliEnv> = {},
): VendorCliEnv {
  return {
    platform: "linux",
    env: { PATH: "/usr/bin" },
    home: "/home/u",
    execPath: "/usr/bin/bun",
    exists: (p) => present && p === BIN,
    readText: (p) =>
      p === join("/home/u", ".config", "goose", "config.yaml") ? config : null,
    ...overrides,
    run: () =>
      version === null
        ? { exitCode: 1, stdout: "", stderr: "boom" }
        : { exitCode: 0, stdout: `${version}\n`, stderr: "" },
  };
}

const binDir = mkdtempSync(join(tmpdir(), "goose-cli-"));
afterAll(() => rmSync(binDir, { recursive: true, force: true }));

function fakeCli(script: string): void {
  const file = join(binDir, "goose");
  writeFileSync(file, `#!/bin/sh\n${script}\n`);
  chmodSync(file, 0o755);
}

async function sendWithFakeCli(script: string) {
  fakeCli(script);
  const savedPath = process.env.PATH;
  process.env.PATH = `${binDir}:${savedPath ?? ""}`;
  try {
    const plugin = createPlugin({ name: "t", dataDir: binDir }) as unknown as {
      providers: {
        ai: {
          createSession: (
            c: Record<string, unknown>,
          ) => Promise<{ id: string }>;
          sendPrompt: (id: string, p: string) => Promise<{ content: string }>;
        };
      };
    };
    const ai = plugin.providers.ai;
    const s = await ai.createSession({
      name: "t",
      agentType: "goose",
      workingDirectory: binDir,
    });
    return await ai.sendPrompt(s.id, "hello");
  } finally {
    process.env.PATH = savedPath;
  }
}

describe("goose CLI arguments (BOFF-33913)", () => {
  it("runs one prompt quietly without a saved session", () => {
    const base = { name: "t", agentType: "goose" };
    expect(CLI_ARGS_FN(base)).toEqual([
      "run",
      "--no-session",
      "--quiet",
      "--instructions",
      "-",
    ]);
    expect(CLI_ARGS_FN({ ...base, model: "gpt-5" })).toContain("--model");
    expect(CLI_ARGS_FN(base)).not.toContain("--text");
  });

  it("downloads the release binary for each platform, Windows included", async () => {
    const { installCli, GOOSE_DOWNLOADS } = await import("../index.js");
    expect(GOOSE_DOWNLOADS["win32-x64"]?.binaryWithinArchive).toBe(
      "goose-package/goose.exe",
    );
    const seen: string[] = [];
    const ok = await installCli(async (spec) => {
      seen.push(spec.platform ?? "");
      return "/home/u/.boff/vibecontrols/tools/goose/goose";
    }, "linux-x64");
    expect(ok.ok).toBe(true);
    expect(seen).toEqual(["linux-x64"]);
    const none = await installCli(async () => "x", "win32-arm64");
    expect(none.ok).toBe(false);
    expect(none.message).toContain("no goose CLI build");
    const failed = await installCli(async () => {
      throw new Error("download failed (404)");
    }, "darwin-arm64");
    expect(failed.message).toContain("download failed (404)");
    expect(failed.manual).toContain("github.com/block/goose");
  });
});

describe("goose readiness", () => {
  it("is ready when the CLI runs", async () => {
    expect(await providerReadiness(host("1.64.0"))).toMatchObject({
      installed: true,
      ready: true,
    });
  });

  it("names the install step when the CLI is missing or broken", async () => {
    const missing = await providerReadiness(host(null, false));
    expect(missing.installed).toBe(false);
    expect(missing.nextStep).toContain("vibe ai install goose");
    const broken = await providerReadiness(host(null));
    expect(broken).toMatchObject({ installed: true, ready: false });
    expect(broken.nextStep).toBeTruthy();
  });

  it("is not ready until a model provider is configured", async () => {
    const bare = await providerReadiness(host("1.64.0", true, null));
    expect(bare).toMatchObject({ installed: true, ready: false });
    expect(bare.nextStep).toContain("goose configure");
    const ok = await providerReadiness(host("1.64.0"));
    expect(ok.message).toContain("(anthropic)");
  });

  it("reads GOOSE_PROVIDER from the environment or the config file", () => {
    expect(
      gooseConfiguredProvider(
        host("1", true, null, { env: { GOOSE_PROVIDER: "openai" } }),
      ),
    ).toBe("openai");
    expect(
      gooseConfiguredProvider(
        host("1", true, 'GOOSE_MODEL: x\nGOOSE_PROVIDER: "ollama" # local\n'),
      ),
    ).toBe("ollama");
    expect(gooseConfiguredProvider(host("1", true, "GOOSE_MODEL: x\n"))).toBe(
      null,
    );
    expect(
      gooseConfigPath(
        host("1", true, null, {
          platform: "win32",
          env: { APPDATA: "C:/Users/u/AppData/Roaming" },
        }),
      ),
    ).toBe(
      join(
        "C:/Users/u/AppData/Roaming",
        "Block",
        "goose",
        "config",
        "config.yaml",
      ),
    );
    expect(
      gooseConfigPath(
        host("1", true, null, { env: { XDG_CONFIG_HOME: "/x" } }),
      ),
    ).toBe(join("/x", "goose", "config.yaml"));
  });
});

describe("goose prereq routes", () => {
  it("installs, reports a CLI still not on PATH, and explains failures", async () => {
    let installed = false;
    const ok = createPrereqsRoutes(
      () => {
        installed = true;
        return { ok: true, message: "installed", manual: "" };
      },
      () => (installed ? "1.0.0" : null),
    );
    const status = (await (
      await ok.handle(new Request("http://localhost/prereqs/status"))
    ).json()) as { satisfied: boolean; missing: unknown[] };
    expect(status.satisfied).toBe(false);
    expect(status.missing).toHaveLength(1);
    const res = (await (
      await ok.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { ok: boolean };
    expect(res.ok).toBe(true);
    const again = (await (
      await ok.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { ok: boolean };
    expect(again.ok).toBe(true);

    const lost = createPrereqsRoutes(
      () => ({ ok: true, message: "installed", manual: "" }),
      () => null,
    );
    const lostBody = (await (
      await lost.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { ok: boolean; errors: Array<{ message: string }> };
    expect(lostBody.ok).toBe(false);
    expect(lostBody.errors[0]?.message).toContain("still not found");

    const failing = createPrereqsRoutes(
      () => ({
        ok: false,
        message: "No installer here.",
        manual: "do it by hand",
      }),
      () => null,
    );
    const failBody = (await (
      await failing.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { errors: Array<{ message: string }> };
    expect(failBody.errors[0]?.message).toContain("No installer here.");
    expect(failBody.errors[0]?.message).toContain("do it by hand");
  });
});

describe("goose prompt errors", () => {
  it("returns the answer of a successful run", async () => {
    const r = await sendWithFakeCli("echo answer");
    expect(r.content).toBe("answer");
  });

  it("raises a failed run as an error with the next step, even with output", async () => {
    await expect(
      sendWithFakeCli(
        "echo \"error: No provider configured. Run 'goose configure' first.\" >&2; exit 1",
      ),
    ).rejects.toThrow("goose configure");
  });
});
