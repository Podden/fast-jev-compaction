import type {
  On,
  PluginOptions,
  Register,
  SessionMessage,
  ToolResultSummary,
  ToolUseSummary,
  TurnCompleteInput,
} from 'claude-code';

import { compact, reductionRatio, resolveOptions, twice } from '../src/compact.js';
import { anchorOf, collectDirectives, isWithdrawn, listedDirectives, placeDirectives, restorePrompts, type Directive, type MidTurnPrompt } from '../src/directives.js';
import {
  buildCondenseRequest,
  CONDENSE_SYSTEM,
  condensePrompt,
  parseCondenseResponse,
} from '../src/condense.js';
import { buildJevRequest, DEFAULT_MODEL, parseJevResponse } from '../src/request.js';
import { cut } from '../src/state.js';
import type {
  CompactOptions,
  CompactResult,
  EpisodeCondenser,
  JevAsker,
  Message,
  ToolResult,
  ToolUse,
} from '../src/types.js';

const HOOK_DEFAULTS = {
  compactAtPercent: 60,
  minReductionRatio: 0.25,
  model: DEFAULT_MODEL,
  condenseModel: 'qwen3.8:27b',
};

export type HookFetchInit = {
  method?: string;
  headers?: Record<string, string>;
  body?: string;
};

export type HookFetchResponse = {
  status: number;
  ok: boolean;
  text: string;
};

/** The shape of `$.http.fetch`, so the hook can be driven without an engine. */
export type HookFetch = (url: string, init?: HookFetchInit) => Promise<HookFetchResponse>;

export type HookConfig = CompactOptions & {
  apiKey?: string;
  /** A System One endpoint other than TypeSafe's, e.g. a self-hosted decider; needs no key. */
  baseUrl?: string;
  compactAtPercent: number;
  minReductionRatio: number;
  model: string;
  /** OpenAI-compatible chat completions URL; set, kept episodes get a fact note. */
  condenseUrl?: string;
  condenseModel: string;
  /** A Claude model (`haiku` or a full id) that writes the fact note through the session's own client; wins over `condenseUrl`. */
  condenseClaudeModel?: string;
  /** OpenAI-compatible chat completions URL of the LLM that lists the user's standing instructions; unset: no list. */
  rulesUrl?: string;
  rulesModel?: string;
};

/**
 * The shape of `$.model.complete`. Up to 2.1.274 it resolved to the reply's
 * text; later hosts resolve `{ isAnswered: true, text }` or
 * `{ isAnswered: false, reason, status?, error? }`.
 */
export type ModelComplete = (request: {
  model: string;
  prompt: string;
  system?: string;
  maxTokens?: number;
}) => Promise<unknown>;

/** The reply's text from either shape of `$.model.complete`; throws on an unanswered or unknown reply. */
export function completionText(reply: unknown): string {
  if (typeof reply === 'string') return reply;
  const r = reply as { isAnswered?: unknown; text?: unknown; reason?: unknown; status?: unknown; error?: unknown };
  if (r && r.isAnswered === true && typeof r.text === 'string') return r.text;
  if (r && r.isAnswered === false) {
    const status = r.status === undefined || r.status === null ? '' : ` (HTTP ${String(r.status)})`;
    const error = r.error === undefined ? '' : `: ${String(r.error)}`;
    throw new Error(`$.model.complete not answered: ${String(r.reason)}${status}${error}`);
  }
  throw new Error('$.model.complete returned an unknown shape');
}

function optionNumber(options: PluginOptions, key: string, fallback: number): number {
  const value = options[key];
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function optionString(options: PluginOptions, key: string): string | undefined {
  const value = options[key];
  return typeof value === 'string' && value.length > 0 ? value : undefined;
}

/** Reads the plugin's `userConfig` values; anything missing takes the defaults. */
export function resolveHookConfig(options: PluginOptions): HookConfig {
  const numbers: Partial<Omit<CompactOptions, 'goal'>> = {};
  for (const key of [
    'keepThreshold',
    'preserveRecentMessages',
    'maxStateTokens',
    'maxRequestTokens',
    'truncateHeadChars',
    'maxConcurrentRequests',
    'condenseMinChars',
    'maxConcurrentCondense',
    'replyMinChars',
    'relevanceThreshold',
  ] as const) {
    const value = options[key];
    if (typeof value === 'number' && Number.isFinite(value)) numbers[key] = value;
  }
  const config: HookConfig = {
    ...numbers,
    compactAtPercent: optionNumber(options, 'compactAtPercent', HOOK_DEFAULTS.compactAtPercent),
    minReductionRatio: optionNumber(
      options,
      'minReductionRatio',
      HOOK_DEFAULTS.minReductionRatio,
    ),
    model: optionString(options, 'model') ?? HOOK_DEFAULTS.model,
    condenseModel: optionString(options, 'condenseModel') ?? HOOK_DEFAULTS.condenseModel,
  };
  const condenseUrl = optionString(options, 'condenseUrl');
  if (condenseUrl) config.condenseUrl = condenseUrl;
  const condenseClaudeModel = optionString(options, 'condenseClaudeModel');
  if (condenseClaudeModel) config.condenseClaudeModel = condenseClaudeModel;
  for (const key of ['rulesUrl', 'rulesModel'] as const) {
    const value = optionString(options, key);
    if (value) config[key] = value;
  }
  if (options.deciderRelevance === true) config.deciderRelevance = true;
  const apiKey = optionString(options, 'apiKey');
  if (apiKey) config.apiKey = apiKey;
  const baseUrl = optionString(options, 'baseUrl');
  if (baseUrl) config.baseUrl = baseUrl;
  const goal = optionString(options, 'goal');
  if (goal) config.goal = goal;
  return config;
}

/** A `JevAsker` over the engine's `$.http.fetch`. */
export function jevAsker(
  fetchFn: HookFetch,
  apiKey: string | undefined,
  model: string,
  baseUrl?: string,
): JevAsker {
  return {
    async ask(state, questions) {
      const request = buildJevRequest({ apiKey, model, baseUrl }, state, questions);
      const response = await fetchFn(request.url, {
        method: request.method,
        headers: request.headers,
        body: request.body,
      });
      return parseJevResponse(response.status, response.ok, response.text);
    },
  };
}

function toolUseSummary(tool: ToolUse): ToolUseSummary {
  const summary: ToolUseSummary = {
    tool_use_id: tool.tool_use_id,
    tool: tool.tool,
    input: tool.input,
  };
  if (tool.text !== undefined) summary.text = tool.text;
  if (tool.isError) summary.isError = true;
  return summary;
}

function toolResultSummary(result: ToolResult): ToolResultSummary {
  return {
    tool_use_id: result.tool_use_id,
    text: result.text,
    isError: result.isError ?? false,
  };
}

/**
 * Maps the library's output back onto session messages. Whatever came back
 * unchanged (a message, a tool use, a tool result) is the engine's own object,
 * handle included; anything rebuilt is a fresh message without a handle, so the
 * engine takes the edited content instead of its original.
 */
export function toSessionMessages(
  input: readonly SessionMessage[],
  output: readonly Message[],
): SessionMessage[] {
  const messages = new Map<Message, SessionMessage>();
  const uses = new Map<ToolUse, ToolUseSummary>();
  const results = new Map<ToolResult, ToolResultSummary>();
  for (const message of input) {
    messages.set(message, message);
    for (const tool of message.toolUses) uses.set(tool, tool);
    for (const result of message.toolResults ?? []) results.set(result, result);
  }
  return output.map((message) => {
    const own = messages.get(message);
    if (own) return own;
    const rebuilt: SessionMessage = {
      role: message.role,
      text: message.text,
      toolUses: message.toolUses.map((tool) => uses.get(tool) ?? toolUseSummary(tool)),
    };
    if (message.toolResults && message.toolResults.length > 0) {
      rebuilt.toolResults = message.toolResults.map(
        (result) => results.get(result) ?? toolResultSummary(result),
      );
    }
    return rebuilt;
  });
}

/** An `EpisodeCondenser` over the engine's `$.http.fetch`. */
export function llmCondenser(fetchFn: HookFetch, url: string, model: string): EpisodeCondenser {
  return {
    async condense(input) {
      const request = buildCondenseRequest({ url, model }, input);
      const response = await fetchFn(request.url, request);
      return parseCondenseResponse(response.status, response.ok, response.text);
    },
  };
}

/**
 * An `EpisodeCondenser` over `$.model.complete`: the session's own client and
 * credentials, so no key and no `$.http.fetch` time limit.
 */
export function claudeCondenser(complete: ModelComplete, model: string): EpisodeCondenser {
  return {
    async condense(input) {
      const note = completionText(
        await complete({ model, system: CONDENSE_SYSTEM, prompt: condensePrompt(input), maxTokens: 1000 }),
      ).trim();
      if (!note) throw new Error(`condense reply from ${model} has no text`);
      return note;
    },
  };
}

/** Asks the local LLM; without reasoning, because `$.http.fetch` gives up after 30 s. */
export async function askLlm(config: HookConfig, fetchFn: HookFetch, prompt: string): Promise<string> {
  const response = await fetchFn(config.rulesUrl!, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      model: config.rulesModel ?? config.condenseModel,
      max_tokens: 1500,
      temperature: 0,
      reasoning_effort: 'none',
      messages: [{ role: 'user', content: prompt }],
    }),
  });
  if (!response.ok) throw new Error(`rules: HTTP ${response.status} ${response.text.slice(0, 200)}`);
  const reply = JSON.parse(response.text) as { choices?: { message?: { content?: string | null } }[] };
  return reply.choices?.[0]?.message?.content ?? '';
}

type Store = {
  get: (key: string) => Promise<unknown>;
  set: (key: string, value: unknown) => Promise<void>;
  delete: (key: string) => Promise<void>;
  keys: () => Promise<string[]>;
};

/** Prints what the user took back from the queue, with the prompts sent again: only the session's log on disk knows. */
const QUEUE_SCRIPT = `
const fs = require('fs'), path = require('path');
const root = path.join(process.env.CLAUDE_CONFIG_DIR || path.join(require('os').homedir(), '.claude'), 'projects');
const file = fs.readdirSync(root).map((d) => path.join(root, d, process.argv[1] + '.jsonl')).find((f) => fs.existsSync(f));
const ops = file ? fs.readFileSync(file, 'utf8').split('\\n').filter((l) => l.includes('"queue-operation"')).map((l) => JSON.parse(l)).filter((o) => typeof o.content === 'string') : [];
const popped = ops.filter((o) => o.operation === 'popAll').map((o) => o.content).join('\\n');
console.log(JSON.stringify(ops.filter((o) => o.operation === 'popAll' || (o.operation === 'enqueue' && popped.includes(o.content.trim()))).map((o) => [o.operation, o.content])));
`;

const HUMAN_ORIGINS = new Set(['composer', 'bridge', 'slack-ping']);
const MAX_SESSIONS = 30;
const MAX_NOTE_CHARS = 20_000;

/**
 * Drops the engine's `handle` so each kept message is written as a fresh
 * record after the compact boundary. With handles, kept records keep their
 * parentUuid and message.id from before the boundary, and `--resume` walks
 * back into the full history or repeats them (#89, #129, #145;
 * anthropics/claude-code#95328). The engine's hidden bookkeeping for those
 * messages (reasoning, images) is lost; their text and tool pairs stay.
 */
export function withoutHandles(messages: readonly SessionMessage[]): SessionMessage[] {
  return messages.map(({ handle: _handle, ...rest }) => rest);
}

export type SessionCompaction = {
  result: CompactResult;
  messages: SessionMessage[];
};

/** Runs the library over a session transcript; throws when TypeSafe's key is missing or Jev fails. */
export async function compactSession(
  messages: readonly SessionMessage[],
  config: HookConfig,
  fetchFn: HookFetch,
  archive?: CompactOptions['archive'],
  complete?: ModelComplete,
): Promise<SessionCompaction> {
  if (!config.apiKey && !config.baseUrl) throw new Error('TYPESAFE_API_KEY is not configured');
  const condenser =
    config.condenseClaudeModel && complete
      ? claudeCondenser(complete, config.condenseClaudeModel)
      : config.condenseUrl
        ? llmCondenser(fetchFn, config.condenseUrl, config.condenseModel)
        : undefined;
  const result = await compact(
    messages,
    jevAsker(fetchFn, config.apiKey, config.model, config.baseUrl),
    { ...config, ...(condenser ? { condenser } : {}), ...(archive ? { archive } : {}) },
  );
  return { result, messages: toSessionMessages(messages, result.messages) };
}

function percent(ratio: number): string {
  return `${Math.round(ratio * 100)}%`;
}

function seconds(ms: number): string {
  return `${(ms / 1000).toFixed(1)} s`;
}

export function summarize(result: CompactResult): string {
  const { stats } = result;
  const parts = [
    `${stats.replaced} of ${stats.replaced + stats.kept} episodes replaced (${stats.callsRemoved} calls)`,
    stats.condensed > 0 || stats.condenseFailed > 0
      ? `${stats.condensed} condensed${
          stats.condenseFailed > 0 ? `, ${stats.condenseFailed} condense failed` : ''
        } in ${seconds(stats.condenseMs)}`
      : '',
    stats.repliesAbridged > 0 ? `${stats.repliesAbridged} long replies abridged` : '',
    stats.notesShrunk > 0 ? `${stats.notesShrunk} old notes shortened` : '',
    stats.skipped > 0 ? `${stats.skipped} too small` : '',
  ].filter(Boolean);
  return `${percent(reductionRatio(result))} reduction; ${parts.join(', ')}; state up to ~${
    stats.stateTokens
  } tokens in ${stats.requests} request(s), ${seconds(stats.deciderMs)}; total ${seconds(stats.ms)}`;
}

const UI_LOG_MAX_CHARS = 4096;

export function decisionLog(result: CompactResult): string {
  return result.decisions
    .map((d) => {
      const condense =
        d.condenseMs === undefined
          ? ''
          : `/condense=${d.condenseError === undefined ? 'ok' : 'failed'}:${seconds(d.condenseMs).replace(' ', '')}`;
      return `${d.id}:${d.calls}calls/${d.chars}ch:${d.action}/keep=${d.keep.toFixed(2)}${condense}`;
    })
    .join(' ');
}

/** One line naming each distinct condenser failure and how often it happened; none without failures. */
export function condenseErrorLines(result: CompactResult): string[] {
  const counts = new Map<string, number>();
  for (const { condenseError } of result.decisions) {
    if (condenseError !== undefined) counts.set(condenseError, (counts.get(condenseError) ?? 0) + 1);
  }
  if (counts.size === 0) return [];
  const listed = [...counts].map(([error, count]) => `${count}× ${error.slice(0, 300)}`).join(' | ');
  return [`condense errors: ${listed}`.slice(0, UI_LOG_MAX_CHARS)];
}

export function decisionLogLines(
  result: CompactResult,
  maxChars: number = UI_LOG_MAX_CHARS,
): string[] {
  const entries = decisionLog(result).split(' ').filter(Boolean);
  if (entries.length === 0) return ['decisions: (none)'];
  const chunks: string[] = [];
  let current = '';
  for (const entry of entries) {
    const next = current ? `${current} ${entry}` : entry;
    if (current && next.length > maxChars - 24) {
      chunks.push(current);
      current = entry;
    } else current = next;
  }
  chunks.push(current);
  return chunks.map((chunk, index) =>
    chunks.length === 1
      ? `decisions: ${chunk}`
      : `decisions (${index + 1}/${chunks.length}): ${chunk}`,
  );
}

async function getApiKey(
  $: {
    env: { get: (name: string) => Promise<string | undefined> };
    settings: { read: () => Promise<Readonly<Record<string, unknown>>> };
  },
  config: HookConfig,
): Promise<string | undefined> {
  if (config.apiKey) return config.apiKey;
  const fromEnv = await $.env.get('TYPESAFE_API_KEY');
  if (fromEnv) return fromEnv;
  const settings = await $.settings.read();
  const env = settings['env'];
  if (env && typeof env === 'object') {
    const value = (env as Record<string, unknown>)['TYPESAFE_API_KEY'];
    if (typeof value === 'string' && value) return value;
  }
  return undefined;
}

function notify(
  $: {
    ui: {
      log: (text: string) => void;
      toast: (text: string, options?: { timeoutMs?: number }) => void;
    };
  },
  text: string,
): void {
  $.ui.log(text);
  $.ui.toast(text, { timeoutMs: 15_000 });
}

// Reads and writes of the noted prompts take turns; prompts can overlap each other and a compaction.
let storing: Promise<unknown> = Promise.resolve();
// Declared at the top of the file: Claude Code refuses to load a hooks module that passes $ to a nested function.
function updateNotes($: { store: Store }, key: string, change: (notes: MidTurnPrompt[]) => MidTurnPrompt[]) {
  const run = storing.then(async () => {
    const notes = change(((await $.store.get(key)) as MidTurnPrompt[] | undefined) ?? []);
    if (notes.length === 0) return $.store.delete(key);
    const others = (await $.store.keys()).filter((k) => k.startsWith('midturn:') && k !== key);
    for (const old of others.slice(0, Math.max(0, others.length - MAX_SESSIONS))) await $.store.delete(old);
    return $.store.set(key, notes);
  });
  storing = run.catch(() => undefined);
  return run;
}

export const register: Register = (on: On, options: PluginOptions) => {
  const configured = resolveHookConfig(options);
  let compacting = false;

  // The engine leaves prompts typed mid-turn out of what a compact hook gets, so note them as they come in.
  on('prompt.submit', async ($, event, next) => {
    // One the user made wait becomes a turn, and a message, of its own.
    if (!event.turnId || event.wait || !HUMAN_ORIGINS.has(event.origin.kind)) return next(event);
    const after = await $.session.messages().then(anchorOf, () => undefined);
    const out = await next(event);
    // Another hook may have blocked or redacted it.
    if (after && out.drop === undefined && out.text.trim()) {
      const note = { text: cut(out.text, 0, MAX_NOTE_CHARS), after };
      await $.session
        .id()
        .then((id) => updateNotes($, `midturn:${id}`, (notes) => [...notes, note]))
        .catch((error) => $.ui.log(`mid-turn prompt not noted (${error instanceof Error ? error.message : String(error)})`));
    }
    return out;
  });

  on('session.compact', async ($, event, next) => {
    // Subagent and fork transcripts are short-lived; leave them to the engine.
    if (event.agentId) return next(event);
    const tag = `[${event.trigger}]`;
    // A speculative compaction would cost a full Jev run per turn (#107).
    if (event.trigger === 'precompute') {
      $.ui.log(`${tag} skipped: fast-jev-compaction does not precompute`);
      return { skip: 'fast-jev-compaction does not precompute' };
    }
    $.ui.log(`${tag} start: ${event.messages.length} messages`);
    const fetchFn: HookFetch = async (url, init) => {
      const response = await $.http.fetch(url, init);
      return { status: response.status, ok: response.ok, text: response.text };
    };
    // Losing the noted prompts must never cost the compaction itself.
    const key = `midturn:${await $.session.id().catch(() => 'unknown')}`;
    const noted = ((await $.store.get(key).catch(() => undefined)) as MidTurnPrompt[] | undefined) ?? [];
    const queue: [string, string][] =
      noted.length === 0
        ? []
        : await (async () => JSON.parse((await $.process.run(['node', '-e', QUEUE_SCRIPT, await $.session.id()], { timeoutMs: 10_000 })).stdout))().catch(
            (error) => {
              $.ui.log(`${tag} withdrawn prompts not checked (${error instanceof Error ? error.message : String(error)})`);
              return [];
            },
          );
    const sent = noted.filter((n) => !isWithdrawn(n.text, queue));
    const input = toSessionMessages(event.messages, restorePrompts(event.messages, sent));
    if (noted.length > 0) $.ui.log(`${tag} ${input.length - event.messages.length} of ${noted.length} mid-turn prompts put back`);
    const directives: Promise<Directive[]> = configured.rulesUrl
      ? collectDirectives(input, (prompt) => twice(() => askLlm(configured, fetchFn, prompt))).catch((error) => {
          notify($, `${tag} standing instructions not updated (${error instanceof Error ? error.message : String(error)})`);
          return listedDirectives(input);
        })
      : Promise.resolve([]);
    const fallBack = async (reason: string) => {
      notify($, `${tag} fallback to built-in summary (${reason})`);
      const started = Date.now();
      try {
        const out = await next({ ...event, messages: input });
        $.ui.log(
          `${tag} built-in summary ${
            out.skip !== undefined ? `skipped (${out.skip})` : `done: ${out.messages?.length ?? 0} messages`
          } in ${seconds(Date.now() - started)}`,
        );
        if (out.skip !== undefined) return out;
        const listed = await directives;
        const messages = out.messages && toSessionMessages(out.messages, placeDirectives(out.messages, listed, 0));
        // The summary removed what a prompt typed meanwhile was anchored to.
        const after = messages && anchorOf(messages);
        await updateNotes($, key, (notes) => notes.slice(noted.length).map((n) => (after ? { ...n, after } : n))).catch(() => undefined);
        return messages && listed.length > 0 ? { ...out, messages } : out;
      } catch (error) {
        $.ui.log(
          `${tag} built-in summary failed in ${seconds(Date.now() - started)} (${
            error instanceof Error ? error.message : String(error)
          })`,
        );
        throw error;
      }
    };
    // Asked for early by this plugin: with the decider away, waiting for a later turn beats losing the history to a summary.
    const giveUp = (reason: string) => {
      if (event.trigger !== 'plugin') return fallBack(reason);
      notify($, `${tag} postponed (${reason})`);
      return { skip: reason };
    };
    try {
      const config = { ...configured, apiKey: await getApiKey($, configured) };
      const folder = `.claude/fast-jev/${new Date().toISOString().replace(/[:.]/g, '-')}`;
      const { result, messages } = await compactSession(
        input,
        config,
        fetchFn,
        async (episode, text) => {
          // Full tool outputs stay on this machine; keep them out of git.
          await $.fs.write('.claude/fast-jev/.gitignore', '*\n');
          const path = `${folder}/${episode.id}.txt`;
          await $.fs.write(path, text);
          return path;
        },
        (request) => $.model.complete(request),
      );
      for (const line of decisionLogLines(result)) $.ui.log(line);
      for (const line of condenseErrorLines(result)) $.ui.log(line);
      if (result.stats.undecided > 0) $.ui.log(`${tag} ${result.stats.undecided} runs kept: the decider did not answer for them`);
      if (reductionRatio(result) < config.minReductionRatio) {
        const reason = `below ${percent(config.minReductionRatio)} minimum: ${summarize(result)}`;
        return result.stats.undecided > 0 ? giveUp(reason) : fallBack(reason);
      }
      notify(
        $,
        `${tag} kept ${messages.length}/${event.messages.length} messages, no summary (${summarize(result)})`,
      );
      const listed = await directives;
      $.ui.log(`${tag} ${listed.length} standing instructions listed`);
      // Only what went back in; a prompt typed during this compaction waits for the next one.
      await updateNotes($, key, (notes) => notes.slice(noted.length)).catch(() => undefined);
      return { messages: withoutHandles(toSessionMessages(messages, placeDirectives(messages, listed, resolveOptions(config).preserveRecentMessages))) };
    } catch (error) {
      return giveUp(error instanceof Error ? error.message : String(error));
    }
  });

  on('turn.complete', async ($, event: TurnCompleteInput, next) => {
    if (event.agentId || event.reason !== 'answer' || compacting) return next(event);
    // Set before the first await, so a second turn.complete cannot slip past (#107).
    compacting = true;
    const skipped = (error: unknown) =>
      $.ui.log(`auto-compact skipped (${error instanceof Error ? error.message : String(error)})`);
    try {
      const { context } = await $.session.usage();
      if ((context.percent ?? 0) < configured.compactAtPercent) {
        compacting = false;
        return next(event);
      }
      $.ui.log(
        `auto-compact requested at ${context.percent}% (${context.tokens ?? '?'} tokens, compactAtPercent ${configured.compactAtPercent})`,
      );
      // Inside this dispatch the turn still counts as in flight and compact()
      // is rejected; run it once the dispatch has resolved (#149).
      $.clock.after(0, () => {
        $.session
          .compact()
          .then((out) => {
            if (out.skip !== undefined) $.ui.log(`auto-compact skipped (${out.skip})`);
          })
          .catch(skipped)
          .finally(() => {
            compacting = false;
          });
      });
    } catch (error) {
      skipped(error);
      compacting = false;
    }
    return next(event);
  });
};

export { resolveOptions };
