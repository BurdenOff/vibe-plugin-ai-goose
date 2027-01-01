/**
 * vibe-plugin-goose
 *
 * Goose AI agent provider for VibeControls Agent.
 * CLI-only provider — spawns the CLI binary for prompt execution.
 */

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Elysia } from "elysia";
import {
  currentPlatform,
  installBinary,
  type BinaryDownload,
  type ToolPlatform,
} from "@vibecontrols/plugin-sdk/install";
import {
  cliFailureMessage,
  cliVersion,
  hostEnv,
  prereqInstallResult,
  resolveCli,
  runCliPrompt,
  type CliErrorHint,
  type InstallOutcome,
  type VendorCliEnv,
} from "./vendor-cli.js";
import type {
  HostServices,
  VibePlugin,
  ProfileContext,
} from "@vibecontrols/plugin-sdk";
import {
  ProviderRegistry,
  TelemetryEmitter,
  createLifecycleHooks,
} from "@vibecontrols/plugin-sdk";

// ── AI Provider Contract Types ──────────────────────────────────────────
// (provider-specific contract — kept inline; not part of the SDK surface)

type ProviderMode = "sdk" | "cli";

type AISessionStatus =
  "active" | "idle" | "processing" | "error" | "terminated";
type AILogType =
  "input" | "output" | "thinking" | "event" | "error" | "metadata";

interface AISessionConfig {
  name: string;
  agentType: string;
  model?: string;
  maxTokens?: number;
  temperature?: number;
  systemPrompt?: string;
  workingDirectory?: string;
  providerConfig?: Record<string, unknown>;
}

interface AISession {
  id: string;
  name: string;
  status: AISessionStatus;
  agentType: string;
  provider: string;
  config: AISessionConfig;
  stats: AIUsageStats;
  createdAt: string;
  updatedAt: string;
}

interface AIContext {
  id: string;
  type: string;
  content: string;
  metadata?: Record<string, unknown>;
}
interface AIResponse {
  content: string;
  model: string;
  inputTokens: number;
  outputTokens: number;
  durationMs: number;
  metadata?: Record<string, unknown>;
}
interface AIStreamChunk {
  type: "text" | "thinking" | "error" | "done";
  content: string;
  tokensUsed?: number;
}
interface AILog {
  id: string;
  sessionId: string;
  type: AILogType;
  content: string;
  tokenCount?: number;
  model?: string;
  durationMs?: number;
  createdAt: string;
}
interface AILogFilter {
  types?: AILogType[];
  startDate?: string;
  endDate?: string;
  search?: string;
  limit?: number;
  offset?: number;
}
interface AIUsageStats {
  inputTokens: number;
  outputTokens: number;
  requestCount: number;
  estimatedCostUsd: number;
}

interface AIAgentProvider {
  readonly name: string;
  createSession(config: AISessionConfig): Promise<AISession>;
  sendPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
  ): Promise<AIResponse>;
  streamPrompt?(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
    onChunk?: (chunk: AIStreamChunk) => void,
  ): Promise<AIResponse>;
  getSessionLogs(sessionId: string, filter?: AILogFilter): Promise<AILog[]>;
  getUsageStats(sessionId: string): Promise<AIUsageStats>;
  configureSession(
    sessionId: string,
    config: Partial<AISessionConfig>,
  ): Promise<void>;
  destroySession(sessionId: string): Promise<void>;
  listSessions(): Promise<AISession[]>;
  getSessionStatus(sessionId: string): Promise<AISessionStatus>;
  healthCheck(): Promise<{ ok: boolean; message?: string }>;
  getCapabilities?(): Record<string, boolean>;
  getMode?(): ProviderMode;
  setMode?(_mode: ProviderMode): void;
}

interface LogIngester {
  append(input: {
    sessionId: string;
    type: AILogType;
    content: string;
    tokenCount?: number;
    model?: string;
    durationMs?: number;
  }): unknown;
}

// ── Provider Implementation ──────────────────────────────────────────────

const PROVIDER_NAME = "goose";
const CLI_COMMAND = "goose";
/**
 * Resolve CLI binary path with platform-correct extension.
 * On Windows, Bun.spawn calls CreateProcess directly (no PATHEXT), so a bare
 * name won't find `name.exe`/`name.cmd`. Bun.which searches PATH like the shell.
 */
function platformExeName(base: string): string {
  return process.platform === "win32" ? `${base}.exe` : base;
}

/**
 * Resolved on every use, not once at load: a CLI installed by
 * `/prereqs/install` (often into `~/.bun/bin`, which may not be on the
 * agent's PATH) is found without a restart (BOFF-33913).
 */
function cliBin(): string {
  return resolveCli(CLI_COMMAND) ?? platformExeName(CLI_COMMAND);
}

const DISPLAY = "Goose";
const API_PREFIX = `/api/ai-${PROVIDER_NAME}`;
const SUPPORTED_MODES: ProviderMode[] = ["cli"];
// The goose CLI is a release binary (see GOOSE_DOWNLOADS).
const CLI_INSTALL_KIND = "binary" as const;

interface ManagedSession {
  id: string;
  config: AISessionConfig;
  status: AISessionStatus;
  stats: AIUsageStats;
  createdAt: string;
  updatedAt: string;
}

class ProviderImpl implements AIAgentProvider {
  readonly name = PROVIDER_NAME;
  private sessions = new Map<string, ManagedSession>();
  private logIngester: LogIngester | null = null;

  setHostServices(hs: HostServices) {
    const registry = new ProviderRegistry(hs);
    this.logIngester =
      registry.getProvider<LogIngester>("ai", "log-ingester") ?? null;
  }

  dispose(): void {
    this.sessions.clear();
    this.logIngester = null;
  }

  async createSession(config: AISessionConfig): Promise<AISession> {
    const id =
      (config.providerConfig?.["sessionId"] as string) || crypto.randomUUID();
    const now = new Date().toISOString();
    const existing = this.sessions.get(id);
    if (existing) {
      existing.status = "active";
      existing.updatedAt = now;
      return {
        id,
        name: existing.config.name,
        status: "active",
        agentType: existing.config.agentType,
        provider: PROVIDER_NAME,
        config: existing.config,
        stats: existing.stats,
        createdAt: existing.createdAt,
        updatedAt: now,
      };
    }
    const session: ManagedSession = {
      id,
      config,
      status: "active",
      stats: {
        inputTokens: 0,
        outputTokens: 0,
        requestCount: 0,
        estimatedCostUsd: 0,
      },
      createdAt: now,
      updatedAt: now,
    };
    this.sessions.set(id, session);
    return {
      id,
      name: config.name,
      status: "active",
      agentType: config.agentType,
      provider: PROVIDER_NAME,
      config,
      stats: session.stats,
      createdAt: now,
      updatedAt: now,
    };
  }

  async sendPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
  ): Promise<AIResponse> {
    const session = this.sessions.get(sessionId);
    if (!session) throw new Error(`Session ${sessionId} not found`);
    if (session.status === "terminated")
      throw new Error("Session is terminated");
    session.status = "processing";
    session.updatedAt = new Date().toISOString();
    const startTime = Date.now();

    let fullPrompt = prompt;
    if (context?.length) {
      fullPrompt =
        prompt +
        "\n\n" +
        context
          .map((c) => `--- Context (${c.type}): ---\n${c.content}`)
          .join("\n\n");
    }

    this.logIngester?.append({ sessionId, type: "input", content: prompt });

    try {
      const args = CLI_ARGS_FN(session.config);
      const result = await runCliPrompt([cliBin(), ...args], {
        cwd: session.config.workingDirectory || process.cwd(),
        stdin: fullPrompt,
        timeoutMs: PROMPT_TIMEOUT_MS,
      });
      const { stdout, stderr, exitCode } = result;
      const durationMs = Date.now() - startTime;

      // A non-zero exit is an error even when the CLI printed something:
      // sign-in and setup failures used to come back as the model's answer.
      if (exitCode !== 0 || result.timedOut)
        throw new Error(
          cliFailureMessage(
            DISPLAY,
            result,
            CLI_ERROR_HINTS,
            PROMPT_TIMEOUT_MS,
          ),
        );
      const content = stdout.trim() || stderr.trim();
      const inputTokens = Math.ceil(fullPrompt.length / 4);
      const outputTokens = Math.ceil(content.length / 4);
      session.stats.inputTokens += inputTokens;
      session.stats.outputTokens += outputTokens;
      session.stats.requestCount += 1;
      session.status = "active";
      session.updatedAt = new Date().toISOString();
      this.logIngester?.append({
        sessionId,
        type: "output",
        content,
        tokenCount: outputTokens,
        model: "default",
        durationMs,
      });
      return {
        content,
        model: "default",
        inputTokens,
        outputTokens,
        durationMs,
        metadata: { exitCode, provider: PROVIDER_NAME, mode: "cli" },
      };
    } catch (err) {
      session.status = "error";
      session.updatedAt = new Date().toISOString();
      const errorMsg = err instanceof Error ? err.message : "Unknown error";
      this.logIngester?.append({ sessionId, type: "error", content: errorMsg });
      throw err;
    }
  }

  async getSessionLogs(
    _sessionId: string,
    _filter?: AILogFilter,
  ): Promise<AILog[]> {
    return [];
  }
  async getUsageStats(sessionId: string): Promise<AIUsageStats> {
    return (
      this.sessions.get(sessionId)?.stats ?? {
        inputTokens: 0,
        outputTokens: 0,
        requestCount: 0,
        estimatedCostUsd: 0,
      }
    );
  }
  async configureSession(
    sessionId: string,
    config: Partial<AISessionConfig>,
  ): Promise<void> {
    const s = this.sessions.get(sessionId);
    if (s) {
      Object.assign(s.config, config);
      s.updatedAt = new Date().toISOString();
    }
  }
  async destroySession(sessionId: string): Promise<void> {
    const s = this.sessions.get(sessionId);
    if (s) {
      s.status = "terminated";
      s.updatedAt = new Date().toISOString();
    }
  }
  async listSessions(): Promise<AISession[]> {
    return Array.from(this.sessions.values()).map((s) => ({
      id: s.id,
      name: s.config.name,
      status: s.status,
      agentType: s.config.agentType,
      provider: PROVIDER_NAME,
      config: s.config,
      stats: s.stats,
      createdAt: s.createdAt,
      updatedAt: s.updatedAt,
    }));
  }
  async getSessionStatus(sessionId: string): Promise<AISessionStatus> {
    return this.sessions.get(sessionId)?.status ?? "terminated";
  }

  async healthCheck(): Promise<{ ok: boolean; message?: string }> {
    if (!resolveCli(CLI_COMMAND))
      return { ok: false, message: `${DISPLAY} not installed` };
    const version = await getCliVersion();
    return version
      ? { ok: true, message: `${DISPLAY} ${version}` }
      : { ok: false, message: `${DISPLAY} not available` };
  }

  getCapabilities() {
    return {
      streaming: false,
      vision: false,
      fileAttachments: false,
      toolUse: false,
      mcpSupport: false,
      voiceMode: false,
      cancelSupport: true,
      modelListing: false,
    };
  }
  getSupportedModes(): ProviderMode[] {
    return [...SUPPORTED_MODES];
  }
  getDisplayName(): string {
    return DISPLAY;
  }
  getPrereqApiPrefix(): string {
    return API_PREFIX;
  }
  async getReadiness() {
    return providerReadiness();
  }
  getMode(): ProviderMode {
    return "cli";
  }
  setMode(mode: ProviderMode) {
    if (mode !== "cli") throw new Error(`${DISPLAY} only supports CLI mode`);
  }
}

// ── CLI Args Builder ─────────────────────────────────────────────────────

/**
 * `goose run -i -` runs one prompt read from stdin; `--no-session` keeps it
 * out of the session list and `--quiet` prints only the answer.
 * The prompt goes on stdin (see runCliPrompt), never on the command line,
 * where every local user could read it in the process list (BOFF-36880).
 */
export function CLI_ARGS_FN(config: AISessionConfig): string[] {
  return [
    "run",
    "--no-session",
    "--quiet",
    ...(config.model ? ["--model", config.model] : []),
    "--instructions",
    "-",
  ];
}

/** Longest a one-shot prompt may run before it is stopped. */
const PROMPT_TIMEOUT_MS = 300_000;

/** Known failure causes and what the user should do (BOFF-33913). */
const CLI_ERROR_HINTS: CliErrorHint[] = [
  {
    match: /no provider configured|goose configure/i,
    nextStep:
      "Run `goose configure` in a terminal to choose a provider and model, or give the agent GOOSE_PROVIDER and GOOSE_MODEL plus that provider's API key.",
  },
  {
    match: /unauthori[sz]ed|invalid api key|\b401\b/i,
    nextStep:
      "Check the API key of the provider Goose uses (`goose configure`).",
  },
  {
    match: /could not be started|not found in \$PATH|ENOENT/i,
    nextStep: `Install it with \`vibe ai install ${PROVIDER_NAME}\` (or Plugins > ${DISPLAY} > Prerequisites).`,
  },
];

/** How to install the CLI by hand. */
const INSTALL_HINT =
  "download the goose CLI for your system from https://github.com/block/goose/releases/latest (Linux/macOS: curl -fsSL https://github.com/block/goose/releases/download/stable/download_cli.sh | CONFIGURE=false bash)";

// ── Plugin Export ────────────────────────────────────────────────────────

function getCliVersion(): Promise<string | null> {
  return cliVersion(CLI_COMMAND);
}

/**
 * Where `goose configure` writes its settings: `%APPDATA%\\Block\\goose\\config`
 * on Windows, otherwise `$XDG_CONFIG_HOME/goose` (default `~/.config/goose`).
 */
export function gooseConfigPath(host: VendorCliEnv): string {
  if (host.platform === "win32") {
    const appData = host.env.APPDATA || join(host.home, "AppData", "Roaming");
    return join(appData, "Block", "goose", "config", "config.yaml");
  }
  const base = host.env.XDG_CONFIG_HOME || join(host.home, ".config");
  return join(base, "goose", "config.yaml");
}

/**
 * The provider goose will use: GOOSE_PROVIDER in the agent's environment,
 * else the `GOOSE_PROVIDER:` entry of its config file. Null when goose has
 * not been configured, which makes every prompt fail.
 */
export function gooseConfiguredProvider(host: VendorCliEnv): string | null {
  const fromEnv = host.env.GOOSE_PROVIDER?.trim();
  if (fromEnv) return fromEnv;
  const text = host.readText?.(gooseConfigPath(host)) ?? null;
  if (!text) return null;
  const m =
    /^GOOSE_PROVIDER:[ \t]*["']?([^"'#\r\n]+?)["']?[ \t]*(?:#.*)?$/m.exec(text);
  return m?.[1]?.trim() || null;
}

/**
 * Install/readiness state for the provider picker and `vibe ai list`
 * (BOFF-33913): the CLI must run and have a model provider configured.
 * A wrong API key still surfaces as an error with the next step when a
 * prompt is sent.
 */
export async function providerReadiness(
  host: VendorCliEnv = hostEnv(),
): Promise<{
  installed: boolean;
  ready: boolean;
  version?: string;
  message: string;
  nextStep?: string;
}> {
  const bin = resolveCli(CLI_COMMAND, host);
  if (!bin) {
    return {
      installed: false,
      ready: false,
      message: `${DISPLAY} CLI (${CLI_COMMAND}) not found on PATH or in ~/.bun/bin.`,
      nextStep: `Run \`vibe ai install ${PROVIDER_NAME}\` (or Plugins > ${DISPLAY} > Prerequisites). By hand: ${INSTALL_HINT}`,
    };
  }
  const version = await cliVersion(CLI_COMMAND, host);
  if (!version) {
    return {
      installed: true,
      ready: false,
      message: `${DISPLAY} is installed at ${bin} but \`${CLI_COMMAND} --version\` failed.`,
      nextStep: "Reinstall it with `vibe ai install goose`.",
    };
  }
  const provider = gooseConfiguredProvider(host);
  if (!provider) {
    return {
      installed: true,
      ready: false,
      version,
      message: `${DISPLAY} ${version} is installed but has no model provider configured.`,
      nextStep:
        "Run `goose configure` in a terminal on this machine to choose a provider and model (or start the agent with GOOSE_PROVIDER, GOOSE_MODEL and that provider's API key), then press Check again.",
    };
  }
  return {
    installed: true,
    ready: true,
    version,
    message: `${DISPLAY} ${version} (${provider})`,
  };
}

const RELEASE = "https://github.com/block/goose/releases/download/stable";

/**
 * Release archives of the goose CLI per platform. Downloaded with the plugin
 * SDK installer into ~/.boff/vibecontrols/tools/goose, so no bash, curl or
 * sudo is needed, Windows included (BOFF-33913).
 */
export const GOOSE_DOWNLOADS: Partial<Record<ToolPlatform, BinaryDownload>> = {
  "linux-x64": {
    url: `${RELEASE}/goose-x86_64-unknown-linux-gnu.tar.gz`,
    binaryWithinArchive: "goose",
  },
  "linux-arm64": {
    url: `${RELEASE}/goose-aarch64-unknown-linux-gnu.tar.gz`,
    binaryWithinArchive: "goose",
  },
  "darwin-x64": {
    url: `${RELEASE}/goose-x86_64-apple-darwin.tar.gz`,
    binaryWithinArchive: "goose",
  },
  "darwin-arm64": {
    url: `${RELEASE}/goose-aarch64-apple-darwin.tar.gz`,
    binaryWithinArchive: "goose",
  },
  "win32-x64": {
    url: `${RELEASE}/goose-x86_64-pc-windows-msvc.zip`,
    binaryWithinArchive: "goose-package/goose.exe",
  },
};

export async function installCli(
  install: typeof installBinary = installBinary,
  platform: ToolPlatform = currentPlatform(),
): Promise<InstallOutcome> {
  if (!GOOSE_DOWNLOADS[platform]) {
    return {
      ok: false,
      message: `There is no goose CLI build for ${platform}.`,
      manual: INSTALL_HINT,
    };
  }
  try {
    const path = await install({
      name: CLI_COMMAND,
      downloads: GOOSE_DOWNLOADS,
      platform,
    });
    return { ok: true, message: `installed ${path}`, manual: INSTALL_HINT };
  } catch (err) {
    return {
      ok: false,
      message: `Downloading the goose CLI failed: ${err instanceof Error ? err.message : String(err)}.`,
      manual: INSTALL_HINT,
    };
  }
}

export function createPrereqsRoutes(
  install: () => InstallOutcome | Promise<InstallOutcome> = installCli,
  version: () => string | null | Promise<string | null> = getCliVersion,
) {
  return new Elysia({ prefix: "/prereqs" })
    .get("/status", async () => {
      const found = await version();
      return {
        satisfied: Boolean(found),
        missing: found
          ? []
          : [
              {
                name: CLI_COMMAND,
                kind: CLI_INSTALL_KIND,
                requiresSudo: false,
                description: `${DISPLAY} CLI. By hand: ${INSTALL_HINT}`,
              },
            ],
      };
    })
    .post("/install", async () => {
      if (await version())
        return prereqInstallResult(CLI_COMMAND, { ok: true, message: "" });
      const outcome = await install();
      if (outcome.ok && !(await version())) {
        return prereqInstallResult(CLI_COMMAND, {
          ok: false,
          message: `${outcome.message} finished, but the ${CLI_COMMAND} command is still not found.`,
          manual:
            "add the folder it was installed to (for Bun: ~/.bun/bin) to PATH, then restart the agent with `vibe restart`",
        });
      }
      return prereqInstallResult(CLI_COMMAND, outcome);
    });
}

const PLUGIN_NAME = PROVIDER_NAME;
function readPackageVersion(): string {
  try {
    const pkgPath = new URL("../package.json", import.meta.url);
    const parsed = JSON.parse(readFileSync(pkgPath, "utf-8")) as {
      version?: unknown;
    };
    if (typeof parsed.version === "string" && parsed.version.trim()) {
      return parsed.version.trim();
    }
  } catch {
    /* fallback below if package.json is unavailable */
  }
  return "0.0.0";
}

const PLUGIN_VERSION = readPackageVersion();

type GooseVibePlugin = VibePlugin & {
  providers?: { ai?: AIAgentProvider };
};

export const createPlugin = (_ctx: ProfileContext): GooseVibePlugin => {
  const provider = new ProviderImpl();

  const lifecycle = createLifecycleHooks({
    name: PLUGIN_NAME,
    telemetryEventName: "ai.provider.ready",
    onInit: (hostServices: HostServices) => {
      provider.setHostServices(hostServices);
      new TelemetryEmitter(PLUGIN_NAME, PLUGIN_VERSION, hostServices).emit(
        "ai.provider.ready",
        { provider: PLUGIN_NAME },
      );
    },
    onShutdown: async () => {
      await Promise.all(
        Array.from(provider["sessions"].keys()).map((id) =>
          provider.destroySession(id).catch(() => {}),
        ),
      );
      provider.dispose();
    },
  });

  return {
    capabilities: {
      secrets: "read",
      subprocess: true,
      gateway: false,
      telemetry: true,
    },
    name: PLUGIN_NAME,
    version: PLUGIN_VERSION,
    description: `${DISPLAY} AI agent provider for VibeControls`,
    tags: ["provider", "integration"],
    apiPrefix: API_PREFIX,
    prerequisites: [
      {
        name: CLI_COMMAND,
        kind: CLI_INSTALL_KIND,
        requiresSudo: false,
      },
    ],
    providers: { ai: provider },
    createRoutes: () => createPrereqsRoutes(),
    onServerStart: lifecycle.onServerStart,
    onServerStop: lifecycle.onServerStop,
  };
};
