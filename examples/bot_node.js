// Minimal Node bot: local retrieval + prompt caching.
//   1. python server.py --http 8765        (in the claude-rag folder, same machine)
//   2. set ANTHROPIC_API_KEY=...           (export on macOS/Linux)
//   3. node examples/bot_node.js "your question"
const RAG = process.env.RAG_URL || 'http://127.0.0.1:8765';
const MODEL = process.env.BOT_MODEL || 'claude-haiku-5-5';
const RULES = 'You are a helpful assistant. (Your long, fixed instructions go here - identical on every call.)';

async function excerpts(question, maxTokens = 800) {
  try {
    const r = await fetch(`${RAG}/context?max_tokens=${maxTokens}&q=${encodeURIComponent(question)}`);
    return (await r.json()).context || '';
  } catch (e) {
    return ''; // index not running: answer without it
  }
}

async function ask(question, history = []) {
  const body = {
    model: MODEL,
    max_tokens: 600,
    system: [
      // identical on every call -> cached once the prompt is long enough
      { type: 'text', text: RULES, cache_control: { type: 'ephemeral' } },
      // changes every call (excerpts, current time, notebook...) -> after the cached block
      { type: 'text', text: "Relevant excerpts from the user's files:\n" + (await excerpts(question)) },
    ],
    messages: history.slice(-8).concat([{ role: 'user', content: question }]),
  };
  const r = await fetch('https://api.anthropic.com/v1/messages', {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'x-api-key': process.env.ANTHROPIC_API_KEY, 'anthropic-version': '2023-06-01' },
    body: JSON.stringify(body),
  });
  const j = await r.json();
  if (!r.ok) throw new Error((j.error && j.error.message) || 'HTTP ' + r.status);
  console.error('usage', JSON.stringify(j.usage)); // watch cache_read_input_tokens climb
  return j.content.filter(b => b.type === 'text').map(b => b.text).join('');
}

ask(process.argv.slice(2).join(' ') || 'What is in my notes?').then(console.log, e => console.error(String(e)));
