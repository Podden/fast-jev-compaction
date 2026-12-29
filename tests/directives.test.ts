import { describe, expect, it } from 'vitest';
import { parseDirectives, placeDirectives, restorePrompts, userTexts, type Message } from '../src/index.js';

const say = (role: Message['role'], text: string): Message => ({ role, text, toolUses: [] });
const call = (...ids: string[]): Message => ({ role: 'assistant', text: '', toolUses: ids.map((id) => ({ tool_use_id: id, tool: 'Bash', input: {} })) });
const result = (id: string, text = 'ok'): Message => ({ role: 'user', text: '', toolUses: [], toolResults: [{ tool_use_id: id, text, isError: false }] });

describe('restorePrompts', () => {
  it('never splits parallel calls from their results and keeps the order of prompts', () => {
    const out = restorePrompts([say('user', 'go'), call('a', 'b'), result('a'), result('b'), say('assistant', 'done')], [
      { text: 'first', after: 'a' },
      { text: 'second', after: 'a' },
    ]);
    expect(out.map((m) => m.text || m.toolResults?.[0]?.tool_use_id || 'call')).toEqual(['go', 'call', 'a', 'b', 'first', 'second', 'done']);
  });

  it('does not repeat a prompt the transcript already holds', () => {
    const messages = [say('user', 'go'), say('assistant', 'done')];
    expect(restorePrompts(messages, [{ text: 'go' }])).toEqual(messages);
  });
});

describe('directives', () => {
  it('reads answers and refusals out of tool results, not plain outputs', () => {
    const ask: Message = { role: 'assistant', text: '', toolUses: [{ tool_use_id: 'q', tool: 'AskUserQuestion', input: {} }] };
    expect(userTexts([say('user', 'go'), ask, result('q', 'The user answered: port 9000'), call('x'), result('x', 'log line')])).toEqual([
      'go',
      'The user answered: port 9000',
    ]);
  });

  it('drops quotes the user never wrote', () => {
    expect(parseDirectives('[{"quote":"nie pushen"},{"quote":"immer pushen"}]', ['bitte\nnie  pushen!'])).toEqual([{ quote: 'nie pushen' }]);
  });

  it('replaces the block of an earlier compaction', () => {
    const once = placeDirectives([say('user', 'go'), say('assistant', 'ok'), say('user', 'next')], [{ quote: 'old rule' }], 0);
    const twice = placeDirectives([...once, say('assistant', 'more'), say('user', 'x')], [{ quote: 'new [rule]', note: 'why' }], 0);
    const all = twice.map((m) => m.text).join('\n');
    expect(all).not.toContain('old rule');
    expect(all).toContain('- "new [rule]" (why)');
    expect(twice[1]!.text).toBe('ok');
  });
});
