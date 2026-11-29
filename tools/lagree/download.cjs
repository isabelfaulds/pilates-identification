const { chromium } = require('playwright');
const path = require('node:path');
const fs = require('node:fs/promises');
const { parseArgs } = require('node:util');
const { randomInt } = require('node:crypto');
const { setTimeout: sleep } = require('node:timers/promises');
const { parse } = require('csv-parse/sync');
require('dotenv').config({ path: path.resolve(__dirname, '../../.env'), quiet: true });
const projectRoot = path.resolve(__dirname, '../..');
const catalogPath = path.join(projectRoot, 'output/lagree/micro-exercises.csv');

function filename(name) {
  const stem = name.trim().toLowerCase().replace(/\s+/g, '_')
    .replace(/[<>:"/\\|?*\x00-\x1f]/g, '_').replace(/[. ]+$/g, '');
  if (!stem || stem === '.' || stem === '..') throw new Error('Exercise name is empty or invalid');
  return `${stem}.mp4`;
}

function options(argv) {
  const { values } = parseArgs({ args: argv, options: {
    first: { type: 'string' }, 'min-delay': { type: 'string' }, 'max-delay': { type: 'string' },
    list: { type: 'boolean' }, force: { type: 'boolean' },
  }});
  const first = values.first === undefined ? null : Number(values.first);
  const minDelay = Number(values['min-delay'] ?? (first ? 30 : 0));
  const maxDelay = Number(values['max-delay'] ?? (first ? 44 : 0));
  if (first !== null && (!Number.isInteger(first) || first < 1)) throw new Error('--first must be a positive integer');
  if (![minDelay,maxDelay].every(n => Number.isInteger(n) && n >= 0 && n <= 3600) || maxDelay < minDelay) {
    throw new Error('Delay bounds must be integer seconds between 0 and 3600, with max >= min');
  }
  return { first, minDelay, maxDelay, list: !!values.list, force: !!values.force };
}

function queueVideos(rows, opts) {
  if (opts.first > rows.length) throw new Error('--first exceeds catalog size');
  const selected = opts.first ? rows.slice(0,opts.first) : rows.filter(row => row.training_data === '1');
  const counts = new Map();
  for (const row of rows) counts.set(filename(row.name),(counts.get(filename(row.name)) || 0)+1);
  const destinations = new Set();
  return selected.map(video => {
    const url = new URL(video.url);
    if (url.origin !== 'https://www.lagreeod.com' || !/^\/exercises\/[A-Za-z0-9]+$/.test(url.pathname)) {
      throw new Error('Expected a Lagree exercise URL');
    }
    const id = url.pathname.split('/').pop();
    const base = filename(video.name);
    const leaf = counts.get(base) > 1 ? `${base.slice(0,-4)}__${id}.mp4` : base;
    const out = path.resolve(projectRoot,video.folder || 'data/raw',leaf);
    if (destinations.has(out)) throw new Error(`Duplicate destination: ${out}`);
    destinations.add(out);
    return { id, name: video.name, url: video.url, out };
  });
}

function checkStatus(status) {
  if ([401,403,429].includes(status)) throw new Error(`Access/rate-limit response HTTP ${status}; stopping`);
  if (status >= 400) throw new Error(`HTTP ${status}`);
}

async function main() {
  const opts = options(process.argv.slice(2));
  const rows = parse(await fs.readFile(catalogPath,'utf8'),{ columns:true, skip_empty_lines:true, bom:true });
  const queue = queueVideos(rows,opts);
  console.log(`Selected ${queue.length} of ${rows.length} videos${opts.first ? ' in catalog order' : ' marked training_data=1'}.`);
  const pending = [];
  for (const video of queue) {
    if (opts.list) { console.log(`${video.name} -> ${path.relative(projectRoot,video.out)}`); continue; }
    const existing = await fs.stat(video.out).catch(error => { if (error.code !== 'ENOENT') throw error; return null; });
    video.status = !opts.force && existing?.isFile() && existing.size > 0 ? 'existing' : 'pending';
    if (video.status === 'pending') pending.push(video);
    else console.log('Already downloaded:',path.relative(projectRoot,video.out));
  }
  if (opts.list || !pending.length) return;
  const username = process.env.lagree_od_username;
  const password = process.env.lagree_od_password;
  if (!username || !password) throw new Error('Missing Lagree credentials in .env');
  let browser, lockPath, lockHeld = false, statePath, state;
  let stopped = false;
  const abort = new AbortController();
  const stop = () => { stopped = true; abort.abort(); browser?.close().catch(() => {}); };
  process.once('SIGTERM',stop); process.once('SIGINT',stop);
  const persist = async () => {
    if (!statePath) return;
    state.updated_at = new Date().toISOString();
    await fs.writeFile(`${statePath}.tmp`,JSON.stringify(state,null,2)+'\n');
    await fs.rename(`${statePath}.tmp`,statePath);
  };
  try {
    if (opts.first) {
      const dir = path.join(projectRoot,'data/processed/download_batches',`first_${opts.first}`);
      await fs.mkdir(dir,{recursive:true});
      lockPath = path.join(dir,'run.lock');
      try { await fs.writeFile(lockPath,String(process.pid),{flag:'wx'}); }
      catch (error) {
        if (error.code !== 'EEXIST') throw error;
        const pid = Number(await fs.readFile(lockPath,'utf8'));
        try { process.kill(pid,0); throw new Error(`Batch already running with PID ${pid}`); }
        catch (check) { if (check.code !== 'ESRCH') throw check; }
        await fs.unlink(lockPath); await fs.writeFile(lockPath,String(process.pid),{flag:'wx'});
      }
      lockHeld = true;
      statePath = path.join(dir,'status.json');
      state = { pid:process.pid, status:'logging_in', started_at:new Date().toISOString(),
                min_delay_seconds:opts.minDelay,max_delay_seconds:opts.maxDelay,queue };
      await persist();
    }
    browser = await chromium.launch({channel:'chrome',headless:true});
    const context = await browser.newContext();
    const page = await context.newPage();
    // Avoid fetching player media twice; the authenticated download uses request.get.
    await page.route('**/*',route => route.request().resourceType() === 'media' ? route.abort() : route.continue());
    const target = pending[0].url;
    const initial = await page.goto(target,{waitUntil:'domcontentloaded'});
    checkStatus(initial.status());
    await page.locator('#login-form input[name="email"]').evaluate((el,value) => {el.value=value;},username);
    await page.locator('#login-form input[name="password"]').evaluate((el,value) => {el.value=value;},password);
    let resolveLogin,rejectLogin;
    const loginResult = new Promise((resolve,reject) => { resolveLogin=resolve;rejectLogin=reject; });
    await page.route('**/login/validate_login',async route => {
      try {
        const response = await route.fetch(); checkStatus(response.status());
        const result = await response.json(); await route.fulfill({response}); resolveLogin(result);
      } catch (error) { rejectLogin(error); await route.abort().catch(() => {}); }
    });
    await page.locator('#login-form').evaluate(form => form.requestSubmit());
    let timer;
    const login = await Promise.race([loginResult,new Promise((_,reject) => {
      timer=setTimeout(() => reject(new Error('Login timed out')),30000);
    })]).finally(() => clearTimeout(timer));
    if (!login.success) throw new Error('Login rejected; check credentials or account verification');
    console.log('Login succeeded.');
    await sleep(1500,null,{signal:abort.signal});
    let failures = 0;
    for (let index=0; index<pending.length; index++) {
      const video = pending[index];
      if (stopped) throw new Error('Stopped by user');
      if (state) {state.status='downloading';state.current=video.name;delete state.next_download_at;}
      video.status='downloading'; await persist();
      try {
        const response = await page.goto(video.url,{waitUntil:'domcontentloaded'});
        checkStatus(response.status());
        const text = await page.locator('body').innerText();
        if (/verify (?:that )?you are human|checking your browser|unusual traffic|too many requests|access denied|complete the security check/i.test(text)) {
          throw new Error('Verification/access challenge detected; stopping for manual review');
        }
        await page.locator('.video-row .mvp-playlist-item[data-path], .video-row video').first().waitFor({state:'attached',timeout:20000});
        const sources = await page.locator('.video-row .mvp-playlist-item[data-path]').evaluateAll(els => els.flatMap(el => {
          try { return JSON.parse(el.dataset.path).map(source => source.mp4).filter(Boolean); } catch {return [];}
        }));
        const source = sources[0] || await page.locator('.video-row video, .video-row video source').evaluateAll(els => els.map(el => el.currentSrc || el.src).find(src => /^https?:/.test(src)));
        if (!source) throw new Error('No downloadable video found');
        const download = await context.request.get(source,{headers:{Referer:video.url},timeout:120000});
        try {
          checkStatus(download.status());
          if (!(download.headers()['content-type'] || '').startsWith('video/')) throw new Error('Response was not video');
          const bytes = await download.body();
          if (!bytes.length) throw new Error('Empty video response');
          await fs.mkdir(path.dirname(video.out),{recursive:true});
          await fs.writeFile(`${video.out}.part`,bytes); await fs.rename(`${video.out}.part`,video.out);
          video.status='downloaded';video.bytes=bytes.length;video.completed_at=new Date().toISOString();
          console.log(`[${index+1}/${pending.length}] Downloaded ${video.name} (${bytes.length} bytes)`);
        } finally {await download.dispose();}
      } catch (error) {
        video.status=stopped ? 'interrupted' : 'failed'; video.error=error.message.split('\n')[0];
        failures++;await persist();
        if (opts.first || /HTTP (401|403|429)|challenge detected/.test(error.message)) throw error;
        console.error(`Failed (${video.name}):`,video.error);
      }
      await persist();
      if (index+1 < pending.length) {
        const seconds = randomInt(opts.minDelay,opts.maxDelay+1);
        if (state) {state.status='waiting';state.next_download_at=new Date(Date.now()+seconds*1000).toISOString();await persist();}
        console.log(`Waiting ${seconds} seconds before the next video.`);
        await sleep(seconds*1000,null,{signal:abort.signal});
      }
    }
    if (state) {state.status=failures ? 'failed' : 'complete';delete state.current;delete state.next_download_at;}
    await persist();
    if (failures) process.exitCode=1;
    console.log(`Finished: ${queue.filter(v => v.status === 'downloaded').length} downloaded, ${queue.filter(v => v.status === 'existing').length} already present, ${failures} failed.`);
  } catch (error) {
    if (state) {state.status=stopped ? 'stopped' : 'failed';state.error=error.message.split('\n')[0];delete state.next_download_at;await persist();}
    throw error;
  } finally {
    await browser?.close().catch(() => {});
    if (lockHeld) await fs.unlink(lockPath).catch(() => {});
    process.removeListener('SIGTERM',stop);process.removeListener('SIGINT',stop);
  }
}

module.exports = {filename,options,queueVideos,checkStatus};
if (require.main === module) main().catch(error => {console.error('Stopped:',error.message.split('\n')[0]);process.exitCode=1;});
