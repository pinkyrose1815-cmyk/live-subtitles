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
const RATE_PER_MIN = 120;        // IP당 분당 요청 수 제한 (인스턴스 단위, 남용 방지용)
const GEMINI_BASE = 'https://generativelanguage.googleapis.com/v1beta/';

// 빠른 순서. 혼잡(503)·한도(429)·없음(404)·지연이면 다음 모델로 넘어갑니다.
let geminiModels = [
  process.env.GEMINI_MODEL,
  'gemini-3.5-flash-lite',
  'gemini-3.1-flash-lite',
  'gemini-3.6-flash'
].filter(Boolean);
const HEDGE_MS = 1500;           // 이 시간 안에 답이 없으면 다음 모델에도 동시에 요청
const CALL_TIMEOUT_MS = 8000;    // 모델 하나를 기다리는 최대 시간
const noThinkingConfig = new Set(); // thinkingLevel 설정을 받지 않는 모델
const coolUntil = new Map();        // 방금 실패한 모델은 잠시 뒤로 미룸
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

async function listGeminiModels(key) {
  const data = await readJson(await fetch(GEMINI_BASE + 'models?pageSize=200', {
    headers: { 'x-goog-api-key': key }, signal: AbortSignal.timeout(CALL_TIMEOUT_MS)
  }));
  const names = [];
  for (const m of (data && data.models) || []) {
    const name = String(m.name || '').replace(/^models\//, '');
    if (!(m.supportedGenerationMethods || []).includes('generateContent')) continue;
    if (!/^gemini.*flash/.test(name)) continue;
    if (/image|tts|audio|live|embed|vision|robotics|computer|exp|preview/.test(name)) continue;
    names.push(name);
  }
  const score = (n) => (parseFloat((n.match(/gemini-(\d+(?:\.\d+)?)/) || [0, 0])[1]) || 0) + (/lite/.test(n) ? 100 : 0);
  return names.sort((x, y) => score(y) - score(x)).slice(0, 3);
}

async function callGemini(model, text, key) {
  const gen = { temperature: 0.2, maxOutputTokens: 400 };
  if (!noThinkingConfig.has(model)) gen.thinkingConfig = { thinkingLevel: 'minimal' };
  try {
    const data = await readJson(await fetch(GEMINI_BASE + 'models/' + model + ':generateContent', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
      signal: AbortSignal.timeout(CALL_TIMEOUT_MS),
      body: JSON.stringify({
        systemInstruction: { parts: [{ text: SYSTEM_PROMPT }] },
        contents: [{ role: 'user', parts: [{ text }] }],
        generationConfig: gen
      })
    }));
    const c = data && data.candidates && data.candidates[0];
    const out = ((c && c.content && c.content.parts) || []).map((x) => (x && !x.thought && x.text) || '').join('');
    coolUntil.delete(model);
    return { text: out, model };
  } catch (err) {
    if (err.status === 400 && !noThinkingConfig.has(model)) {
      noThinkingConfig.add(model);
      return callGemini(model, text, key);
    }
    if (err.name === 'TimeoutError') err = new HttpErr(504, '번역 모델의 응답이 늦습니다');
    coolUntil.set(model, Date.now() + (err.status === 404 ? 3600000 : 30000));
    throw err;
  }
}

// 순서대로 시도하되, 실패하면 즉시, 늦으면 HEDGE_MS 뒤에 다음 모델도 함께 돌려 가장 빠른 답을 씁니다.
function raceModels(models, text, key) {
  return new Promise((resolve, reject) => {
    let next = 0, running = 0, done = false, timer = null, firstErr = null;
    const launch = () => {
      clearTimeout(timer);
      if (done || next >= models.length) return;
      const model = models[next++];
      running++;
      if (next < models.length) timer = setTimeout(launch, HEDGE_MS);
      callGemini(model, text, key).then((r) => {
        if (done) return;
        done = true; clearTimeout(timer); resolve(r);
      }, (err) => {
        running--;
        firstErr = firstErr || err;
        if (done) return;
        if (err.status === 400 || err.status === 401 || err.status === 403 || (next >= models.length && !running)) {
          done = true; clearTimeout(timer); reject(err.status === 404 ? firstErr : err);
          return;
        }
        if (next < models.length) launch();
      });
    };
    launch();
  });
}

async function gemini(text, draft) {
  const key = String(process.env.GEMINI_API_KEY).trim();
  const now = Date.now();
  let order = geminiModels.slice();
  // 미리보기는 두 번째 모델부터 써서 확정 문장용 한도를 아낍니다.
  if (draft && order.length > 1) order.push(order.shift());
  const ready = order.filter((m) => (coolUntil.get(m) || 0) <= now);
  if (ready.length) order = ready;
  if (draft) order = order.slice(0, 2);
  try {
    return await raceModels(order, text, key);
  } catch (err) {
    if (err.status !== 404) throw err;
    const found = await listGeminiModels(key);
    if (!found.length) throw new HttpErr(404, '이 키로 쓸 수 있는 Gemini 모델이 없습니다');
    geminiModels = found;
    return raceModels(found, text, key);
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
  return { text: (msg && msg.content) || '', model: 'openai' };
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
    const t0 = Date.now();
    const r = p === 'gemini' ? await gemini(text, !!body.draft) : await openai(text);
    if (!String(r.text).trim()) return res.status(502).json({ error: '번역 결과가 비어 있습니다' });
    return res.status(200).json({ text: r.text, provider: p, model: r.model, ms: Date.now() - t0 });
  } catch (err) {
    const status = err.status || 502;
    return res.status(status >= 400 && status < 600 ? status : 502).json({ error: err.message || '번역 실패' });
  }
};
