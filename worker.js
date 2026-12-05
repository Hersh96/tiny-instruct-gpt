import { Tokenizer, Model, formatChat, generate } from './dwight.js';

let tok = null;
const models = {};
let stopFlag = false;

async function fetchWithProgress(url, label) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = +res.headers.get('content-length') || 0;
  const reader = res.body.getReader();
  const chunks = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    postMessage({ type: 'progress', label, got, total });
  }
  const buf = new Uint8Array(got); let o = 0;
  for (const c of chunks) { buf.set(c, o); o += c.length; }
  return buf.buffer;
}

async function getModel(name) {
  if (models[name]) return models[name];
  if (!tok) tok = new Tokenizer(await (await fetch('tokenizer.json')).json());
  const manifest = await (await fetch(`models/${name}.json`)).json();
  const buf = await fetchWithProgress(`models/${name}.bin`, name);
  models[name] = new Model(manifest, buf);
  postMessage({ type: 'ready', name, nParams: models[name].nParams });
  return models[name];
}

onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === 'stop') { stopFlag = true; return; }
  try {
    if (msg.type === 'load') { await getModel(msg.name); return; }
    if (msg.type === 'generate') {
      stopFlag = false;
      const model = await getModel(msg.name);
      const ids = msg.mode === 'chat' ? tok.encode(formatChat(msg.text)) : [tok.eot, ...tok.encodeOrdinary(msg.text)];
      let last = '', n = 0; const t0 = performance.now();
      const it = generate(model, tok, ids, msg.opts);
      for (;;) {
        // Do a few tokens per macrotask so 'stop' messages can get through.
        let r;
        for (let k = 0; k < 4; k++) { r = it.next(); if (r.done) break; last = r.value; n++; }
        postMessage({ type: 'text', id: msg.id, text: last, tps: n / ((performance.now() - t0) / 1000) });
        if (r.done || stopFlag) break;
        await new Promise((res) => setTimeout(res, 0));
      }
      postMessage({ type: 'done', id: msg.id, text: last });
    }
  } catch (err) {
    postMessage({ type: 'error', id: msg.id, message: String(err && err.message || err) });
  }
};
