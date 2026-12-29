import { describe, expect, it } from 'vitest';
import { compact, type Message } from '../src/index.js';

const say = (role: Message['role'], text: string): Message => ({ role, text, toolUses: [] });
const run = (id: string): Message[] => [
  { role: 'assistant', text: '', toolUses: [{ tool_use_id: id, tool: 'Bash', input: { command: id } }] },
  { role: 'user', text: '', toolUses: [], toolResults: [{ tool_use_id: id, text: `${id} output\n`.repeat(200), isError: false }] },
];

describe('deciderRelevance', () => {
  it('drops a run the user interrupted and abandoned, with the later prompts in view', async () => {
    const messages = [say('user', 'go'), ...run('old'), say('user', 'nein, falsche Richtung'), ...run('new'), say('assistant', 'reading on'), say('user', 'ok')];
    const states: any[] = [];
    const asker = {
      ask: async (state: any) => {
        states.push(state);
        return { answers: { needed: { type: 'noul', noul: state.run.calls[0].includes('old') ? 0.05 : 0.9 } } };
      },
    };
    const result = await compact(messages, asker as never, { preserveRecentMessages: 1, deciderRelevance: true });
    expect(states[0].later[0]).toBe('user: nein, falsche Richtung');
    const text = JSON.stringify(result.messages);
    expect(text).not.toContain('old output\\\\nold output');
    expect(text).toContain('new output');
    expect(text).toContain('falsche Richtung');
    expect(result.decisions.map((d) => d.action)).toEqual(['replace', 'keep']);
  });
});
