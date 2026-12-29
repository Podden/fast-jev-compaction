import { cut, isPinned } from './state.js';
import type { CompactOptions, Message } from './types.js';

const REPLY_HEAD = 600;
const REPLY_TAIL = 300;
const NOTE_START = '[fast-jev-compaction ';

/** A note of an earlier compaction: header, one line per call, then the facts if condensed. */
const NOTE = /\[fast-jev-compaction (replaced|condensed) (\d+) tool call\(s\) here[^\n]*(?:\n- [^\n]*)*(?:\nFacts:(?:\n- [^\n]*)*)?/g;
/** A call that succeeded and left nothing else to know; failures and helper ids don't match. */
const PLAIN_CALL = / → ok, \d+ chars$/;

/**
 * Drops the lines of an earlier note that only say a call succeeded. Failed
 * calls, helper ids, facts and the archive path stay. Without this, notes pile
 * up over a session: nothing else ever looks at them again.
 */
export function shrinkNotes(text: string): string {
  return text.replace(NOTE, (note, kind: string, count: string) => {
    if (!note.endsWith(']')) return note;
    const [header = '', ...lines] = note.slice(0, -1).split('\n');
    const facts = lines.indexOf('Facts:');
    const calls = facts < 0 ? lines : lines.slice(0, facts);
    const left = calls.filter((line) => !PLAIN_CALL.test(line));
    if (left.length === calls.length) return note;
    const path = /Full outputs: .* \(Read it for details\)\./.exec(header)?.[0];
    const short = `${NOTE_START}${kind} ${count} earlier tool call(s).${path ? ` ${path}` : ''}`;
    return `${[short, ...left, ...(facts < 0 ? [] : lines.slice(facts))].join('\n')}]`;
  });
}

export interface TextResult {
  /** Same length and order as the input; untouched messages are the same objects. */
  messages: Message[];
  repliesAbridged: number;
  notesShrunk: number;
}

/**
 * Shortens what the assistant wrote outside the pinned messages: earlier notes
 * lose their plain call lines, and a reply of `replyMinChars` or more keeps its
 * opening and closing once `archive` has stored the full text. User messages
 * are never touched. Jev is not asked: on 134 replays decider answers did not
 * separate the replies whose details were used later (AUC 0.4).
 */
export async function compactTexts(
  messages: readonly Message[],
  options: { preserveRecentMessages: number; replyMinChars: number; archive?: CompactOptions['archive'] },
): Promise<TextResult> {
  const { archive, replyMinChars } = options;
  const result: TextResult = { messages: [], repliesAbridged: 0, notesShrunk: 0 };
  for (const [index, message] of messages.entries()) {
    if (message.role !== 'assistant' || isPinned(index, messages.length, options.preserveRecentMessages)) {
      result.messages.push(message);
      continue;
    }
    let text = shrinkNotes(message.text);
    if (text !== message.text) result.notesShrunk += 1;
    const noteAt = text.indexOf(NOTE_START);
    const reply = noteAt < 0 ? text : text.slice(0, noteAt).trimEnd();
    if (archive && replyMinChars > 0 && reply.length >= Math.max(replyMinChars, 2 * (REPLY_HEAD + REPLY_TAIL))) {
      const path = await archive({ id: `reply-${index}` }, reply).catch(() => undefined);
      if (path) {
        const omitted = reply.length - REPLY_HEAD - REPLY_TAIL;
        text = `${cut(reply, 0, REPLY_HEAD)}\n${NOTE_START}abridged ${omitted} chars of this reply. Full text: ${path} (Read it for details).]\n${cut(reply, reply.length - REPLY_TAIL)}${text.slice(reply.length)}`;
        result.repliesAbridged += 1;
      }
    }
    result.messages.push(text === message.text ? message : { ...withoutHandle(message), text });
  }
  return result;
}

/** A changed message must not carry the engine's handle, or the engine would take its original. */
function withoutHandle(message: Message): Message {
  const { role, text, toolUses, toolResults } = message;
  return toolResults ? { role, text, toolUses, toolResults } : { role, text, toolUses };
}
