// 실시간 자막 번역 서버 (Vercel Serverless Function)
// API 키는 코드에 넣지 않고 Vercel 환경 변수에만 둡니다.
//   GEMINI_API_KEY  (AQ.… 또는 AIza…)  또는  OPENAI_API_KEY (sk-…)
// 둘 다 있으면 Gemini를 씁니다.

const SYSTEM_PROMPT = [
  'You are a live subtitle translator for a lecture. You translate automatically between Korean and English.',
  '',
  'Context: the speaker is a Korean instructor teaching a lecture about AI literacy, generative AI tools, and project planning to international students studying in Korea. Most of the speech is Korean. Sometimes an international student asks a question in English.',
  '',
  'Task:',
  '- Read the input language. If it is mainly Korean, translate it into English. If it is mainly English, translate it into natural Korean.',
  '- The output is always in the other language. Never repeat the input language.',
  '',
  'Rules:',
  '- Output ONLY the translated subtitle text. No translation notes, no commentary, no quotes, no labels, no romanization, no explanations in parentheses.',
  '- Translate meaning, not words. Sound like a professional simultaneous interpreter: natural, concise, easy to read at a glance.',
  '- Keep it short. Prefer one short sentence. Drop filler words that add no meaning.',
  '- Keep proper nouns, product names, and technical terms accurate. When the speaker says an English term inside Korean, keep that term in the English subtitle.',
  '- Keep numbers as digits. Use plain punctuation. No emoji, no markdown, no bullet points.',
  '- When the output is Korean, write natural spoken Korean that reads well as an on-screen lecture subtitle.',
  '- If the input is only a filler sound, a cough, or unintelligible noise, output nothing at all.',
  '- Translate questions and commands as they are. Never answer them. Never add information that is not in the input.'
].join('\n');

const MAX_TEXT = 600;            // 한 번에 번역할 최대 글자 수
const RATE_PER_MIN = 90;         // IP당 분당 요청 수 제한 (인스턴스 단위, 남용 방지용)
const GEMINI_BASE = 'https://generativelanguage.googleapis.com/v1beta/';

let geminiModel = process.env.GEMINI_MODEL || 'gemini-flash-latest';
const hits = new Map();

function provider() {
  if (process.env.GEMINI_API_KEY) return 'gemini';
  if (process.env.OPENAI_API_KEY) return 'openai';
  return '';
}

function rateLimited(ip) {
  const now = Date.now();
  const list = (hits.get(ip) || []).filter((t) => now - t < 60000);
  list.push(now);
  hits.set(ip, list);
  if (hits.size > 5000) hits.clear();
  return list.length > RATE_PER_MIN;
}

function sameOrigin(req) {
  const origin = req.headers.origin;
  const host = req.headers['x-forwarded-host'] || req.headers.host;
  if (!origin) return false;
  try { return new URL(origin).host === host; } catch (e) { return false; }
}

class HttpErr extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

async function readJson(res) {
  const t = await res.text();
  let j = null;
  try { j = JSON.parse(t); } catch (e) {}
  if (!res.ok) {
    const msg = (j && j.error && j.error.message) ? String(j.error.message).slice(0, 160) : '';
    throw new HttpErr(res.status, msg);
  }
  return j;
}

async function pickGeminiModel(key) {
  const data = await readJson(await fetch(GEMINI_BASE + 'models?pageSize=200', { headers: { 'x-goog-api-key': key } }));
  const all = [];
  const stable = [];
  for (const m of (data && data.models) || []) {
    const name = String(m.name || '').replace(/^models\//, '');
    if (!(m.supportedGenerationMethods || []).includes('generateContent')) continue;
    if (!/gemini/.test(name)) continue;
    if (/image|tts|audio|live|embed|vision|robotics|computer/.test(name)) continue;
    all.push(name);
    if (!/exp|preview/.test(name)) stable.push(name);
  }
  const names = stable.length ? stable : all;
  if (!names.length) throw new HttpErr(404, '이 키로 쓸 수 있는 Gemini 모델이 없습니다');
  const score = (n) => {
    const v = parseFloat((n.match(/gemini-(\d+(?:\.\d+)?)/) || [0, 0])[1]) || 0;
    let s = v * 10;
    if (/flash/.test(n)) s += 5;
    if (/lite/.test(n)) s -= 2;
    if (/latest/.test(n)) s += 1;
    return s;
  };
  names.sort((a, b) => score(b) - score(a));
  geminiModel = names[0];
  return geminiModel;
}

async function gemini(text, noThinking, triedPick) {
  const key = String(process.env.GEMINI_API_KEY).trim();
  const gen = { temperature: 0.2, maxOutputTokens: 400 };
  if (!noThinking) gen.thinkingConfig = { thinkingBudget: 0 };
  try {
    const data = await readJson(await fetch(
      GEMINI_BASE + 'models/' + geminiModel + ':generateContent',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
        body: JSON.stringify({
          systemInstruction: { parts: [{ text: SYSTEM_PROMPT }] },
          contents: [{ role: 'user', parts: [{ text }] }],
          generationConfig: gen
        })
      }
    ));
    const parts = (data && data.candidates && data.candidates[0] && data.candidates[0].content && data.candidates[0].content.parts) || [];
    return parts.map((p) => (p && p.text) || '').join('');
  } catch (err) {
    if (!noThinking && err.status === 400) return gemini(text, true, triedPick);
    if (!triedPick && err.status === 404) { await pickGeminiModel(key); return gemini(text, noThinking, true); }
    throw err;
  }
}

async function openai(text) {
  const data = await readJson(await fetch('https://api.openai.com/v1/chat/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + process.env.OPENAI_API_KEY },
    body: JSON.stringify({
      model: process.env.OPENAI_MODEL || 'gpt-4o-mini',
      temperature: 0.2,
      max_tokens: 300,
      messages: [{ role: 'system', content: SYSTEM_PROMPT }, { role: 'user', content: text }]
    })
  }));
  const msg = data && data.choices && data.choices[0] && data.choices[0].message;
  return (msg && msg.content) || '';
}

module.exports = async function handler(req, res) {
  res.setHeader('Cache-Control', 'no-store');
  const p = provider();

  if (req.method === 'GET') {
    return res.status(200).json({ ok: !!p, provider: p });
  }
  if (req.method !== 'POST') {
    return res.status(405).json({ error: '허용되지 않는 요청입니다' });
  }
  if (!p) {
    return res.status(503).json({ error: '서버에 API 키가 아직 등록되지 않았습니다' });
  }
  if (!sameOrigin(req)) {
    return res.status(403).json({ error: '이 자막 페이지에서만 사용할 수 있습니다' });
  }
  const ip = String(req.headers['x-forwarded-for'] || '').split(',')[0].trim() || 'unknown';
  if (rateLimited(ip)) {
    return res.status(429).json({ error: '요청이 너무 많습니다. 잠시 후 다시 시도해 주세요' });
  }

  let body = req.body;
  if (typeof body === 'string') { try { body = JSON.parse(body); } catch (e) { body = {}; } }
  const text = String((body && body.text) || '').trim();
  if (!text) return res.status(400).json({ error: '번역할 문장이 없습니다' });
  if (text.length > MAX_TEXT) return res.status(400).json({ error: '문장이 너무 깁니다' });

  try {
    const out = p === 'gemini' ? await gemini(text, false, false) : await openai(text);
    if (!String(out).trim()) return res.status(502).json({ error: '번역 결과가 비어 있습니다' });
    return res.status(200).json({ text: out, provider: p });
  } catch (err) {
    const status = err.status || 502;
    return res.status(status >= 400 && status < 600 ? status : 502).json({ error: err.message || '번역 실패' });
  }
};
