let state = {
  campaigns: [],
  sources: [],
  clips: [],
  variants: [],
  posts: [],
  accounts: [],
  recipes: [],
  config: [],
  winners: [],
  jobs: [],
  logs: [],
  stuck_rows: [],
  currentSheet: 'recipes',
  selectedWfSourceId: '',
  lastLoadedStudioSourceId: '',
  pollTimer: null,
};

function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.add('hidden'), 3600);
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },
    ...opts,
  });
  const text = await res.text();
  let data;
  try { data = JSON.parse(text); } catch { data = text; }
  if (!res.ok) throw new Error(data?.detail || (typeof data === 'string' ? data : JSON.stringify(data)) || res.statusText);
  return data;
}

function esc(v) {
  return String(v ?? '').replace(/[&<>"']/g, s => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[s]));
}

function diagnoseError(rawMsg) {
  const m = String(rawMsg || '');
  const low = m.toLowerCase();
  if (low.includes('no ai api key') || low.includes('api_key_invalid') || low.includes('401') || low.includes('403')) {
    return {
      title: 'Missing or invalid AI API key',
      steps: [
        'Open Settings & Keys and enter a valid Gemini API key or Groq API key.',
        'Click Save Keys & Models, then Test Keys to verify connectivity.',
        'Return here and click Retry on the failed item.',
      ],
    };
  }
  if (low.includes('404') || low.includes('not_found') || low.includes('503') || low.includes('429') || low.includes('unavailable') || low.includes('timed out')) {
    return {
      title: 'AI model temporarily unavailable or rate-limited',
      steps: [
        'Check Settings & Keys to switch Primary Provider between Auto, Gemini, and Groq.',
        'Wait 15-30 seconds for rate limits to clear, then click Retry.',
      ],
    };
  }
  if (low.includes('not a bot') || low.includes('cookies-from-browser')) {
    return {
      title: 'YouTube wants this computer to sign in (bot check)',
      steps: [
        'YouTube does this after many downloads from one IP. It is not a broken link.',
        'Easiest: in Chrome install "Get cookies.txt LOCALLY", open youtube.com signed in, export cookies.txt, then in .env set YTDLP_COOKIES_FILE=C:\\path\\to\\cookies.txt and restart the app.',
        'Or set YTDLP_COOKIES_FROM_BROWSER=edge (close Edge first). Chrome itself usually fails here: it encrypts its cookies.',
        'Or download the MP4 yourself and use Upload Local Video.',
        'Click Retry.',
      ],
    };
  }
  if (low.includes('sign in') || low.includes('private') || low.includes('unavailable') || low.includes('yt-dlp') || low.includes('download')) {
    return {
      title: 'Source video could not be downloaded',
      steps: [
        'Verify the link is public (not private, members-only, or deleted).',
        'If YouTube blocks extraction, download the MP4 locally and upload it under Upload Local Video.',
        'Click Retry once the URL or local file is ready.',
      ],
    };
  }
  if (low.includes('ffmpeg') || low.includes('missing') || low.includes('no such file')) {
    return {
      title: 'Media file or FFmpeg step failed',
      steps: [
        'Confirm the parent source video or cut clip exists (run W1 or W2 first if missing).',
        'Click Retry on the failed item.',
      ],
    };
  }
  if (low.includes('https') || low.includes('instagram') || low.includes('token') || low.includes('youtube')) {
    return {
      title: 'Social publishing credential or URL issue',
      steps: [
        'In Publish & Winners -> Connect Account, verify your OAuth token JSON or IG access token is valid.',
        'For Instagram Reels, configure S3 or Google Drive so the rendered MP4 has a public HTTPS URL.',
        'Click Retry on the failed post.',
      ],
    };
  }
  if (low.includes('cancelled')) {
    return {
      title: 'Row is marked cancelled',
      steps: [
        'Cancelled rows are protected from automatic resets.',
        'Inspect the source/clip status before launching a new pipeline run.',
      ],
    };
  }
  return {
    title: 'Workflow execution error',
    steps: [
      'Inspect the raw error message and Task Logs below.',
      'Fix the underlying input or credential issue, then click Retry.',
    ],
  };
}

function renderDiagnosticCard(rowType, rowId, label, rawError, showRetry = true) {
  const diag = diagnoseError(rawError);
  return `
    <div class="diag-card">
      <div class="diag-head">
        <strong>${esc(label)} · <code>${esc(rowId)}</code> — ${esc(diag.title)}</strong>
        <div class="btn-row-tight">
          ${showRetry ? `<button class="btn btn-sm btn-secondary" onclick="retryRow('${esc(rowType)}','${esc(rowId)}')">Retry</button>` : ''}
          <button class="btn btn-sm btn-secondary" onclick="switchTab('settings')">Open Settings</button>
        </div>
      </div>
      <div class="diag-raw">${esc(rawError)}</div>
      <div class="diag-fix">
        <strong>How to fix:</strong>
        <ol>${diag.steps.map(s => `<li>${esc(s)}</li>`).join('')}</ol>
      </div>
    </div>
  `;
}

function switchTab(tabName) {
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === tabName));
  document.querySelectorAll('.panel').forEach(p => p.classList.toggle('active', p.id === 'tab-' + tabName));
}

document.getElementById('mainTabs').addEventListener('click', (e) => {
  const btn = e.target.closest('.tab');
  if (!btn) return;
  switchTab(btn.dataset.tab);
});

async function refreshAll(manual = false) {
  try {
    const [health, dash, campaigns, sources, clips, variants, posts, accounts, recipes, config, winners, jobs, keys] = await Promise.all([
      api('/api/health'),
      api('/api/dashboard'),
      api('/api/campaigns'),
      api('/api/sources'),
      api('/api/clips'),
      api('/api/variants'),
      api('/api/posts'),
      api('/api/accounts'),
      api('/api/recipes'),
      api('/api/config'),
      api('/api/winners'),
      api('/api/jobs'),
      api('/api/settings/keys'),
    ]);

    state = {
      ...state,
      campaigns,
      sources,
      clips,
      variants,
      posts,
      accounts,
      recipes,
      config,
      winners,
      jobs,
      logs: dash.logs || [],
      stuck_rows: dash.stuck_rows || [],
    };

    renderHealth(health);
    renderDashboard(dash);
    renderWorkflowTracker();
    renderCampaigns();
    renderSources();
    renderStudio();
    renderPublish();
    renderDiagnostics();
    renderSheet();
    renderJobsAndLogs();
    renderSettings(keys, config);

    if (manual) toast('Synced');
  } catch (err) {
    const pill = document.getElementById('pillSched');
    if (pill) {
      pill.textContent = 'Server Offline (run START_HERE.bat)';
      pill.className = 'pill warn';
    }
    toast('Server offline: ' + err.message);
  } finally {
    scheduleNextPoll();
  }
}

function scheduleNextPoll() {
  clearTimeout(state.pollTimer);
  const anyActive =
    state.sources.some(s => s.status === 'new' || s.status === 'working') ||
    state.clips.some(c => c.status === 'working') ||
    state.variants.some(v => v.status === 'working') ||
    state.posts.some(p => p.status === 'working') ||
    state.jobs.some(j => j.status === 'running');
  state.pollTimer = setTimeout(() => refreshAll(false), anyActive ? 3000 : 15000);
}

function renderHealth(h) {
  const setPill = (id, label, ok) => {
    const el = document.getElementById(id);
    el.textContent = label;
    el.className = 'pill ' + (ok ? 'ok' : 'warn');
  };
  setPill('pillFfmpeg', `FFmpeg (${h.encoder})`, h.ffmpeg_ok);
  setPill('pillGemini', h.gemini_configured ? 'Gemini Ready' : 'Gemini Key Missing', h.gemini_configured);
  setPill('pillGroq', h.groq_configured ? 'Groq Ready' : 'Groq Key Missing', h.groq_configured);
  setPill('pillSched', h.scheduler_running ? 'Scheduler On' : 'Scheduler Off', h.scheduler_running);
}

function renderDashboard(d) {
  const c = d.counts;
  const items = [
    ['Campaigns', c.campaigns, false],
    ['Sources', c.sources, false],
    ['Clips', c.clips, false],
    ['9:16 Variants', c.variants, false],
    ['Posts', c.posts, false],
    ['Winners', d.winners_count, false],
    ['Views', d.total_views.toLocaleString(), false],
    ['Errors', c.errors, c.errors > 0],
  ];
  document.getElementById('kpiRow').innerHTML = items.map(([l, v, isErr]) =>
    `<div class="kpi ${isErr ? 'kpi-error' : ''}"><div class="lbl">${esc(l)}</div><div class="val">${esc(v)}</div></div>`
  ).join('');
}

function onWfSourceChange() {
  state.selectedWfSourceId = document.getElementById('wfSourceSelect').value;
  renderWorkflowTracker();
}

function renderWorkflowTracker() {
  const card = document.getElementById('workflowTrackerCard');
  const sel = document.getElementById('wfSourceSelect');
  if (!state.sources.length) {
    sel.innerHTML = '<option value="">No sources yet</option>';
    document.getElementById('wfOverallBadge').textContent = 'Idle';
    document.getElementById('wfOverallBadge').className = 'badge';
    document.getElementById('wfStepper').innerHTML = '<div class="muted">Submit a source video below to run W1 -> W4.</div>';
    document.getElementById('wfErrorBox').classList.add('hidden');
    document.getElementById('wfLogsCount').textContent = '0';
    document.getElementById('wfLogsList').innerHTML = '';
    document.getElementById('wfCancelBtn').disabled = true;
    document.getElementById('wfRerunBtn').disabled = true;
    return;
  }

  // Prefer actively running source if user hasn't locked a selection
  const activeRunning = state.sources.find(s => s.status === 'working' || s.status === 'new');
  if (!state.selectedWfSourceId || !state.sources.some(s => s.source_id === state.selectedWfSourceId)) {
    state.selectedWfSourceId = (activeRunning || state.sources[0]).source_id;
  }

  sel.innerHTML = state.sources.map(s =>
    `<option value="${esc(s.source_id)}">${esc(s.source_id)} — ${esc((s.title || s.source_url).slice(0, 42))} (${esc(s.status)})</option>`
  ).join('');
  sel.value = state.selectedWfSourceId;

  const src = state.sources.find(s => s.source_id === state.selectedWfSourceId);
  const sClips = state.clips.filter(c => c.source_id === src.source_id);
  const sVars = state.variants.filter(v => v.source_id === src.source_id);
  const activeRecipesCount = state.recipes.filter(r => String(r.active).toLowerCase() === 'yes').length;

  const w1State = src.status === 'done' ? 'done' : (src.status === 'error' ? 'error' : (src.status === 'working' ? 'running' : 'pending'));
  const cutCount = sClips.filter(c => c.status === 'cut').length;
  const cutErr = sClips.filter(c => c.status === 'error').length;
  const cutWork = sClips.filter(c => c.status === 'working').length;
  const w2State = !sClips.length ? 'pending' : (cutErr ? 'error' : (cutWork ? 'running' : (cutCount === sClips.length ? 'done' : 'pending')));

  const expectedVars = cutCount * activeRecipesCount;
  const w3State = !cutCount ? 'pending' : (sVars.length >= expectedVars && expectedVars > 0 ? 'done' : (w2State === 'done' && sVars.length < expectedVars ? 'running' : 'pending'));

  const renCount = sVars.filter(v => v.status === 'rendered' || v.status === 'posted').length;
  const renErr = sVars.filter(v => v.status === 'error').length;
  const renWork = sVars.filter(v => v.status === 'working').length;
  const w4State = !sVars.length ? 'pending' : (renErr ? 'error' : (renWork ? 'running' : (renCount === sVars.length ? 'done' : 'pending')));

  const isRunning = [w1State, w2State, w3State, w4State].includes('running') || src.status === 'new';
  const hasError = [w1State, w2State, w3State, w4State].includes('error');
  const badge = document.getElementById('wfOverallBadge');
  badge.textContent = hasError ? 'Attention Needed' : (isRunning ? 'Running...' : (w4State === 'done' ? 'Completed' : src.status));
  badge.className = 'badge ' + (hasError ? 'error' : (isRunning ? 'running' : (w4State === 'done' ? 'done' : '')));

  document.getElementById('wfCancelBtn').disabled = !isRunning;
  document.getElementById('wfRerunBtn').disabled = isRunning;

  const steps = [
    ['W1 · Intake & Clip Finder', w1State, src.status === 'done' ? `${src.clips_found} clips found` : (src.status === 'working' ? 'Downloading / transcribing / finding hooks' : src.status)],
    ['W2 · FFmpeg Cutter', w2State, sClips.length ? `${cutCount}/${sClips.length} clips cut` : 'Waiting for W1'],
    ['W3 · Variant Planner', w3State, sVars.length ? `${sVars.length} variants planned` : 'Waiting for cuts'],
    ['W4 · 9:16 Renderer', w4State, sVars.length ? `${renCount}/${sVars.length} MP4s rendered` : 'Waiting for variants'],
  ];
  document.getElementById('wfStepper').innerHTML = steps.map(([title, st, detail]) => `
    <div class="step-box ${esc(st)}">
      <div class="step-top">
        <span>${esc(title)}</span>
        <span class="badge ${esc(st)}">${esc(st)}</span>
      </div>
      <div class="step-detail">${esc(detail)}</div>
    </div>
  `).join('');

  // Errors for selected source
  const errCards = [];
  if (src.status === 'error' && src.error_details) {
    errCards.push(renderDiagnosticCard('source', src.source_id, 'W1 Source', src.error_details));
  }
  sClips.filter(c => c.status === 'error').forEach(c => {
    errCards.push(renderDiagnosticCard('clip', c.clip_id, 'W2 Clip', c.error_details || 'Clip cut failed'));
  });
  sVars.filter(v => v.status === 'error').forEach(v => {
    errCards.push(renderDiagnosticCard('variant', v.variant_id, `W4 Variant (${v.recipe_id})`, v.error_details || 'Variant render failed'));
  });
  const errBox = document.getElementById('wfErrorBox');
  if (errCards.length) {
    errBox.innerHTML = errCards.join('');
    errBox.classList.remove('hidden');
  } else {
    errBox.innerHTML = '';
    errBox.classList.add('hidden');
  }

  // Filter logs related to this source, its clips, or its variants
  const relatedIds = new Set([src.source_id, ...sClips.map(c => c.clip_id), ...sVars.map(v => v.variant_id)]);
  const wfLogs = state.logs.filter(l => !l.row_id || relatedIds.has(l.row_id)).slice(0, 25);
  document.getElementById('wfLogsCount').textContent = String(wfLogs.length);
  document.getElementById('wfLogsList').innerHTML = wfLogs.length
    ? wfLogs.map(l => `<div class="log-line ${esc(l.level)}">[${esc(l.created_at)}] <strong>${esc(l.workflow)}</strong> ${l.row_id ? `<code>${esc(l.row_id)}</code>` : ''} ${esc(l.message)}</div>`).join('')
    : '<div class="muted">No logs recorded yet.</div>';

  // Auto-open logs drawer on error
  if (hasError) document.getElementById('wfLogsDetails').open = true;
}

function renderCampaigns() {
  const sel = document.getElementById('intakeCampaign');
  const prev = sel.value;
  sel.innerHTML = state.campaigns.map(c => `<option value="${esc(c.campaign_id)}">${esc(c.campaign_id)} — ${esc(c.name)} (Min ${Number(c.min_views).toLocaleString()})</option>`).join('');
  if (prev && state.campaigns.some(c => c.campaign_id === prev)) sel.value = prev;

  document.getElementById('campaignsList').innerHTML = state.campaigns.map(c => `
    <div class="camp-item">
      <div class="card-head" style="margin-bottom:6px;">
        <strong>${esc(c.name)}</strong>
        <div class="btn-row-tight">
          <span class="badge" style="border-left:4px solid ${esc(c.accent_colour || '#00E5FF')}">${esc(c.niche)} · min ${Number(c.min_views).toLocaleString()}</span>
          <label class="btn btn-sm btn-secondary" style="cursor:pointer;margin:0;" title="Upload PNG/JPG logo watermark">
            ${c.logo_path ? 'Logo Set' : '+ Logo'}
            <input type="file" accept=".png,.jpg,.jpeg,.webp" style="display:none;" onchange="uploadCampaignLogo('${esc(c.campaign_id)}', this)" />
          </label>
          <button class="btn btn-sm btn-secondary" onclick="deleteCampaign('${esc(c.campaign_id)}')" title="Delete unused campaign">Delete</button>
        </div>
      </div>
      <div class="muted" style="font-size:12px;word-break:break-all;margin-bottom:4px;">${esc(c.campaign_url)}</div>
      <div style="font-size:12px;color:var(--text-secondary);">${esc(c.rules)}</div>
    </div>
  `).join('');
}

function renderSources() {
  document.getElementById('sourcesTableBody').innerHTML = state.sources.length ? state.sources.map(s => `
    <tr>
      <td><code>${esc(s.source_id)}</code></td>
      <td>${esc(s.campaign_id)}</td>
      <td title="${esc(s.source_url)}">${esc(s.title || s.source_url)}</td>
      <td>${esc(s.resolution || '-')} ${s.fps ? `@ ${s.fps}fps` : ''}</td>
      <td>${s.clippability_score || 0}/100</td>
      <td>${s.clips_found}</td>
      <td><span class="badge ${esc(s.status)}">${esc(s.status)}</span></td>
      <td>
        <div class="btn-row-tight">
          <button class="btn btn-sm btn-secondary" onclick="runPipeline('${esc(s.source_id)}')">Run</button>
          <button class="btn btn-sm btn-secondary" onclick="inspectSource('${esc(s.source_id)}')">Studio</button>
          ${s.status === 'error' ? `<button class="btn btn-sm btn-secondary" onclick="retryRow('source','${esc(s.source_id)}')">Retry</button>` : ''}
          ${(s.status === 'working' || s.status === 'new') ? `<button class="btn btn-sm btn-danger" onclick="cancelRow('source','${esc(s.source_id)}')">Cancel</button>` : ''}
        </div>
      </td>
    </tr>
  `).join('') : '<tr><td colspan="8" class="muted">No sources submitted yet.</td></tr>';
}

function renderStudio() {
  const sel = document.getElementById('studioSourceSelect');
  const prev = sel.value;
  sel.innerHTML = state.sources.map(s => `<option value="${esc(s.source_id)}">${esc(s.source_id)} — ${esc(s.title)} (${s.clips_found} clips)</option>`).join('');
  if (prev && state.sources.some(s => s.source_id === prev)) sel.value = prev;

  const btn = document.getElementById('bundleDownloadBtn');
  if (sel.value) {
    btn.href = `/api/sources/${sel.value}/bundle.zip`;
    btn.classList.remove('disabled');
    btn.removeAttribute('aria-disabled');
    if (state.lastLoadedStudioSourceId !== sel.value) {
      loadSourceDetail(false);
    }
  } else {
    btn.href = '#';
    btn.classList.add('disabled');
    btn.setAttribute('aria-disabled', 'true');
  }

  document.getElementById('clipsGrid').innerHTML = state.clips.length ? state.clips.map(c => `
    <div class="media-card">
      <div class="card-head" style="margin-bottom:0;">
        <code>${esc(c.clip_id)} · ${c.duration_sec}s</code>
        <span class="badge ${esc(c.status)}">${esc(c.status)}</span>
      </div>
      <strong>${esc(c.hook)}</strong>
      <div class="muted" style="font-size:12px;">${c.start_sec}s – ${c.end_sec}s · ${esc(c.category)} · Score ${c.energy_score}</div>
      ${c.status === 'cut' ? `<video controls preload="metadata" src="/media/cuts/${esc(c.source_id)}/${esc(c.clip_id)}.mp4"></video>` : ''}
      ${c.error_details ? `<div class="diag-raw">${esc(c.error_details)}</div>` : ''}
      <div class="btn-row-tight">
        ${c.status === 'cut' ? `<a class="btn btn-sm btn-secondary" href="/api/clips/${esc(c.clip_id)}/download">Download Cut</a>` : ''}
        ${c.status === 'error' ? `<button class="btn btn-sm btn-secondary" onclick="retryRow('clip','${esc(c.clip_id)}')">Retry</button>` : ''}
      </div>
    </div>
  `).join('') : '<p class="muted">No clips cut yet.</p>';

  document.getElementById('variantsGrid').innerHTML = state.variants.length ? state.variants.map(v => `
    <div class="media-card">
      <div class="card-head" style="margin-bottom:0;">
        <code>${esc(v.variant_id)} · ${esc(v.recipe_id)}</code>
        <span class="badge ${esc(v.status)}">${esc(v.status)}</span>
      </div>
      <div class="muted" style="font-size:12px;">${esc(v.framing)} / ${esc(v.caption_style)} / ${esc(v.caption_position)}</div>
      ${v.top_text ? `<div style="font-size:12.5px;"><strong>Hook:</strong> ${esc(v.top_text)}</div>` : ''}
      ${(v.status === 'rendered' || v.status === 'posted') ? `<video controls preload="metadata" src="/media/variants/${esc(v.source_id)}/${esc(v.clip_id)}/${esc(v.variant_id)}_${esc(v.recipe_id)}.mp4"></video>` : ''}
      <div style="font-size:12.5px;color:var(--text-secondary);">${esc(v.caption)}<br><span style="color:var(--primary);">${esc(v.hashtags)}</span></div>
      ${v.error_details ? `<div class="diag-raw">${esc(v.error_details)}</div>` : ''}
      <div class="btn-row-tight">
        ${(v.status === 'rendered' || v.status === 'posted') ? `<a class="btn btn-sm btn-primary" href="/api/variants/${esc(v.variant_id)}/download">Download 9:16</a>` : ''}
        <button class="btn btn-sm btn-secondary" onclick='copyText(${JSON.stringify((v.caption || '') + "\n\n" + (v.hashtags || ''))})'>Copy Caption</button>
        ${v.status === 'error' ? `<button class="btn btn-sm btn-secondary" onclick="retryRow('variant','${esc(v.variant_id)}')">Retry</button>` : ''}
      </div>
    </div>
  `).join('') : '<p class="muted">No 9:16 variants rendered yet.</p>';
}

async function loadSourceDetail(force = false) {
  const sid = document.getElementById('studioSourceSelect').value;
  if (!sid) return;
  if (!force && state.lastLoadedStudioSourceId === sid) return;
  state.lastLoadedStudioSourceId = sid;
  document.getElementById('bundleDownloadBtn').href = `/api/sources/${sid}/bundle.zip`;
  const data = await api('/api/sources/' + sid);
  const spikes = data.audio_spikes || [];
  document.getElementById('spikesList').innerHTML = spikes.length
    ? spikes.map(sp => `<span class="chip">${sp.sec}s (+${sp.delta_db}dB ${esc(sp.kind)})</span>`).join('')
    : '<span class="muted">No spikes detected yet.</span>';
  const segs = data.transcript?.segments || [];
  document.getElementById('transcriptPreview').innerHTML = segs.length
    ? segs.map(s => `<div><code>[${Number(s.start).toFixed(1)}s]</code> ${esc(s.text)}</div>`).join('')
    : '<span class="muted">No transcript yet.</span>';
}

function renderPublish() {
  document.getElementById('pubVariant').innerHTML = state.variants
    .filter(v => v.status === 'rendered' || v.status === 'posted')
    .map(v => `<option value="${esc(v.variant_id)}">${esc(v.variant_id)} (${esc(v.recipe_id)}) — ${esc(v.hook)}</option>`).join('') || '<option value="">No rendered variants</option>';
  document.getElementById('pubAccount').innerHTML = state.accounts
    .map(a => `<option value="${esc(a.account_id)}">${esc(a.account_id)} — ${esc(a.platform)}: ${esc(a.channel_name)}</option>`).join('') || '<option value="">Connect an account first</option>';

  document.getElementById('winnersTableBody').innerHTML = state.winners.length ? state.winners.map(w => `
    <tr>
      <td><code>${esc(w.post_id)}</code></td>
      <td><code>${esc(w.variant_id)}</code></td>
      <td>${esc(w.recipe_id)}</td>
      <td>${esc(w.campaign_name)}</td>
      <td>${esc(w.platform)}</td>
      <td><strong>${Number(w.views).toLocaleString()}</strong></td>
      <td>${Number(w.min_views).toLocaleString()}</td>
      <td>${w.goal_pct}%</td>
      <td><span class="badge ${esc(w.winner)}">${esc(w.winner)}</span></td>
      <td>${w.post_url ? `<a href="${esc(w.post_url)}" target="_blank" rel="noopener">Open</a>` : '-'}</td>
    </tr>
  `).join('') : '<tr><td colspan="10" class="muted">No tracked posts yet.</td></tr>';

  document.getElementById('postsTableBody').innerHTML = state.posts.length ? state.posts.map(p => `
    <tr>
      <td><code>${esc(p.post_id)}</code></td>
      <td><code>${esc(p.variant_id)}</code></td>
      <td>${esc(p.channel_name || p.account_id)}</td>
      <td>${esc(p.platform)}</td>
      <td>${esc(p.scheduled_at)}</td>
      <td><span class="badge ${esc(p.status)}">${esc(p.status)}</span></td>
      <td>${Number(p.views).toLocaleString()}</td>
      <td>
        ${p.status === 'error' ? `<button class="btn btn-sm btn-secondary" onclick="retryRow('post','${esc(p.post_id)}')">Retry</button>` : '-'}
        ${p.error_details ? `<div class="diag-raw">${esc(p.error_details)}</div>` : ''}
      </td>
    </tr>
  `).join('') : '<tr><td colspan="8" class="muted">No scheduled posts yet.</td></tr>';
}

function renderDiagnostics() {
  const cards = [];
  state.sources.filter(s => s.status === 'error').forEach(s => cards.push(renderDiagnosticCard('source', s.source_id, 'Source', s.error_details || 'Source failed')));
  state.clips.filter(c => c.status === 'error').forEach(c => cards.push(renderDiagnosticCard('clip', c.clip_id, 'Clip', c.error_details || 'Cut failed')));
  state.variants.filter(v => v.status === 'error').forEach(v => cards.push(renderDiagnosticCard('variant', v.variant_id, 'Variant', v.error_details || 'Render failed')));
  state.posts.filter(p => p.status === 'error').forEach(p => cards.push(renderDiagnosticCard('post', p.post_id, 'Post', p.error_details || 'Publish failed')));

  const badge = document.getElementById('errorCountBadge');
  badge.textContent = `${cards.length} error${cards.length === 1 ? '' : 's'}`;
  badge.className = 'badge ' + (cards.length ? 'error' : 'done');
  document.getElementById('globalDiagnosticsList').innerHTML = cards.length
    ? cards.join('')
    : '<p class="muted">No active errors across Sources, Clips, Variants, or Posts.</p>';
}

function showSheet(name, btn) {
  state.currentSheet = name;
  document.querySelectorAll('.subtab').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderSheet();
}

function renderSheet() {
  const viewer = document.getElementById('sheetViewer');
  const s = state.currentSheet;
  if (s === 'recipes') {
    viewer.innerHTML = `<table><thead><tr>
      <th>recipe_id</th><th>active</th><th>framing</th><th>caption_style</th><th>caption_position</th><th>text_colour</th><th>top_text</th><th>notes</th>
    </tr></thead><tbody>${state.recipes.map(r => `
      <tr>
        <td><strong>${esc(r.recipe_id)}</strong></td>
        <td><select onchange="updateRecipe('${r.recipe_id}', 'active', this.value)">
          <option value="yes" ${r.active==='yes'?'selected':''}>yes</option>
          <option value="no" ${r.active==='no'?'selected':''}>no</option>
        </select></td>
        <td><select onchange="updateRecipe('${r.recipe_id}', 'framing', this.value)">
          ${['blur','black','white','crop','stack','auto'].map(o => `<option ${r.framing===o?'selected':''}>${o}</option>`).join('')}
        </select></td>
        <td><select onchange="updateRecipe('${r.recipe_id}', 'caption_style', this.value)">
          ${['bold','oneword','kinetic','invert','headline','split'].map(o => `<option ${r.caption_style===o?'selected':''}>${o}</option>`).join('')}
        </select></td>
        <td><select onchange="updateRecipe('${r.recipe_id}', 'caption_position', this.value)">
          ${['top','middle','bottom'].map(o => `<option ${r.caption_position===o?'selected':''}>${o}</option>`).join('')}
        </select></td>
        <td><select onchange="updateRecipe('${r.recipe_id}', 'text_colour', this.value)">
          ${['white','black'].map(o => `<option ${r.text_colour===o?'selected':''}>${o}</option>`).join('')}
        </select></td>
        <td><select onchange="updateRecipe('${r.recipe_id}', 'top_text', this.value)">
          ${['on','off'].map(o => `<option ${r.top_text===o?'selected':''}>${o}</option>`).join('')}
        </select></td>
        <td>${esc(r.notes)}</td>
      </tr>`).join('')}</tbody></table>`;
    return;
  }

  const rows = state[s] || [];
  if (!rows.length) {
    viewer.innerHTML = '<p class="muted" style="padding:12px;">No rows in this sheet yet.</p>';
    return;
  }
  const cols = Object.keys(rows[0]).filter(k => !k.endsWith('_json') && k !== 'local_path');
  viewer.innerHTML = `<table><thead><tr>${cols.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(r => `<tr>${cols.map(c => `<td>${esc(String(r[c] ?? '').slice(0, 120))}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}

function renderJobsAndLogs() {
  const stuck = state.stuck_rows || [];
  document.getElementById('stuckAlertBox').innerHTML = stuck.length
    ? `<div class="diag-card warn" style="margin-bottom:10px;"><strong>Watchdog:</strong> ${stuck.length} row(s) stuck &gt;60m in new/working: ${stuck.map(s => `<code>${esc(s.row_id)}</code>`).join(', ')}</div>`
    : '<p class="muted" style="margin-bottom:10px;">Watchdog OK: No rows stuck &gt;60m.</p>';

  document.getElementById('jobsTableBody').innerHTML = state.jobs.slice(0, 25).map(j => `
    <tr>
      <td><code>${esc(j.job_id)}</code></td>
      <td>${esc(j.workflow)}</td>
      <td><span class="badge ${esc(j.status)}">${esc(j.status)}</span></td>
      <td>${j.attempts}</td>
      <td>${esc(j.updated_at)}</td>
      <td style="color:var(--red);">${esc(j.error_details)}</td>
    </tr>
  `).join('') || '<tr><td colspan="6" class="muted">No jobs recorded yet.</td></tr>';

  renderLogsOnly();
}

function renderLogsOnly() {
  const level = document.getElementById('logLevelFilter').value;
  const filtered = state.logs.filter(l => {
    if (level === 'ERROR') return l.level === 'ERROR';
    if (level === 'WARN') return l.level === 'ERROR' || l.level === 'WARN';
    return true;
  });
  document.getElementById('auditLogsBox').innerHTML = filtered.length
    ? filtered.map(l => `<div class="log-line ${esc(l.level)}">[${esc(l.created_at)}] <strong>${esc(l.workflow)}</strong> ${l.row_id ? `<code>${esc(l.row_id)}</code>` : ''} — ${esc(l.message)}</div>`).join('')
    : '<div class="muted">No matching log entries.</div>';
}

function renderSettings(keys, configRows) {
  document.getElementById('geminiStatusBadge').textContent = keys.gemini_configured ? keys.gemini_masked : 'Not set';
  document.getElementById('geminiStatusBadge').className = 'badge ' + (keys.gemini_configured ? 'done' : 'error');
  document.getElementById('groqStatusBadge').textContent = keys.groq_configured ? keys.groq_masked : 'Not set';
  document.getElementById('groqStatusBadge').className = 'badge ' + (keys.groq_configured ? 'done' : 'error');

  document.getElementById('cfgAiProvider').value = keys.ai_provider || 'auto';
  document.getElementById('cfgGeminiModel').value = keys.gemini_model || 'gemini-3.8-flash';
  document.getElementById('cfgGroqModel').value = keys.groq_model || 'openai/gpt-oss-120b';
  document.getElementById('cfgWhisperModel').value = keys.groq_whisper_model || 'whisper-large-v3-turbo';
  document.getElementById('cfgS3Bucket').value = keys.s3_bucket || '';
  document.getElementById('cfgS3Region').value = keys.s3_region || 'us-east-1';
  document.getElementById('cfgSheetsId').value = keys.google_sheets_spreadsheet_id || '';
  document.getElementById('cfgDriveFolder').value = keys.google_drive_folder_id || '';

  const cfgMap = Object.fromEntries((configRows || []).map(r => [r.key, r.value]));
  document.getElementById('pMinClip').value = cfgMap.min_clip_sec || 20;
  document.getElementById('pMaxClip').value = cfgMap.max_clip_sec || 90;
  document.getElementById('pBatchCut').value = cfgMap.max_cut_batch || 5;
  document.getElementById('pViewsHours').value = cfgMap.views_every_hours || 6;
  document.getElementById('pTrackDays').value = cfgMap.track_days || 30;
  document.getElementById('pPostSpacing').value = cfgMap.post_spacing_minutes || 180;
}

// Actions
function toggleNewCampaign() {
  document.getElementById('newCampaignForm').classList.toggle('hidden');
}

async function createCampaign() {
  const name = document.getElementById('campName').value.trim();
  const campaign_url = document.getElementById('campUrl').value.trim();
  if (!name || !campaign_url) return toast('Enter Campaign Name and URL');
  try {
    await api('/api/campaigns', {
      method: 'POST',
      body: JSON.stringify({
        name,
        campaign_url,
        min_views: Number(document.getElementById('campMinViews').value || 10000),
        niche: document.getElementById('campNiche').value,
        accent_colour: document.getElementById('campAccent') ? document.getElementById('campAccent').value : '#00E5FF',
        rules: document.getElementById('campRules').value,
      }),
    });
    document.getElementById('campName').value = '';
    document.getElementById('campUrl').value = '';
    document.getElementById('campRules').value = '';
    toggleNewCampaign();
    toast('Campaign created');
    refreshAll();
  } catch (err) {
    toast('Campaign error: ' + err.message);
  }
}

async function deleteCampaign(campaignId) {
  try {
    await api(`/api/campaigns/${campaignId}`, { method: 'DELETE' });
    toast(`Deleted ${campaignId}`);
    refreshAll();
  } catch (err) {
    toast(err.message);
  }
}

async function uploadCampaignLogo(campaignId, inputEl) {
  const file = inputEl.files && inputEl.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append('file', file);
  try {
    const res = await fetch(`/api/campaigns/${encodeURIComponent(campaignId)}/logo`, { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Upload failed');
    toast(`Logo saved for ${campaignId}`);
    refreshAll();
  } catch (err) {
    toast('Logo error: ' + err.message);
  }
}

async function probeSource() {
  const url = document.getElementById('intakeUrl').value.trim();
  if (!url) return toast('Paste a video URL first');
  const btn = document.getElementById('probeBtn');
  const box = document.getElementById('probeResult');
  btn.disabled = true;
  btn.textContent = 'Checking...';
  box.classList.remove('hidden');
  box.textContent = 'Checking resolution, duration, heatmap peaks & clippability...';
  try {
    const res = await api('/api/sourcing/probe', {
      method: 'POST',
      body: JSON.stringify({
        source_url: url,
        campaign_id: document.getElementById('intakeCampaign').value,
        use_ai: true,
      }),
    });
    box.innerHTML = `<strong>${esc(res.title)}</strong> (${esc(res.platform)} · ${esc(res.resolution)} @ ${res.fps || '?'}fps · ${Math.round(res.duration_sec || 0)}s)<br>
      Score: <strong>${res.clippability_score}/100</strong> — ${esc(res.clippability_notes)}
      ${res.ai_brief?.verdict ? `<br>AI Verdict: <strong>${esc(res.ai_brief.verdict)}</strong> · Recipe: ${esc(res.ai_brief.suggested_recipe || '-')}` : ''}`;
  } catch (err) {
    box.innerHTML = `<span style="color:var(--red);">Check failed: ${esc(err.message)}</span>`;
  } finally {
    btn.disabled = false;
    btn.textContent = 'Check Source';
  }
}

async function submitSourceUrl() {
  const url = document.getElementById('intakeUrl').value.trim();
  const campaign_id = document.getElementById('intakeCampaign').value;
  if (!url || !campaign_id) return toast('Select a campaign and enter a video URL');
  const btn = document.getElementById('submitUrlBtn');
  btn.disabled = true;
  btn.textContent = 'Starting...';
  try {
    const res = await api('/api/sources', {
      method: 'POST',
      body: JSON.stringify({ campaign_id, source_url: url, auto_run: true }),
    });
    document.getElementById('intakeUrl').value = '';
    state.selectedWfSourceId = res.source_id;
    toast(`Started pipeline for ${res.source_id}`);
    refreshAll();
  } catch (err) {
    toast('Submit error: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Start Auto-Clipping';
  }
}

async function uploadSourceFile(e) {
  e.preventDefault();
  const fileInput = document.getElementById('uploadFileInput');
  const campaign_id = document.getElementById('intakeCampaign').value;
  if (!fileInput.files.length || !campaign_id) return toast('Select a campaign and video file');
  const btn = document.getElementById('uploadBtn');
  btn.disabled = true;
  btn.textContent = 'Uploading...';
  try {
    const fd = new FormData();
    fd.append('campaign_id', campaign_id);
    fd.append('auto_run', 'true');
    fd.append('file', fileInput.files[0]);
    const res = await fetch('/api/sources/upload', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data?.detail || 'Upload failed');
    fileInput.value = '';
    state.selectedWfSourceId = data.source_id;
    toast(`Uploaded ${data.source_id} — pipeline started`);
    refreshAll();
  } catch (err) {
    toast('Upload error: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Upload & Clip';
  }
}

async function runPipeline(sourceId) {
  try {
    await api(`/api/workflows/pipeline/${sourceId}`, { method: 'POST' });
    state.selectedWfSourceId = sourceId;
    toast(`Pipeline running for ${sourceId}`);
    refreshAll();
  } catch (err) {
    toast(err.message);
  }
}

function rerunSelectedSource() {
  if (state.selectedWfSourceId) runPipeline(state.selectedWfSourceId);
}

function cancelActiveSource() {
  if (state.selectedWfSourceId) cancelRow('source', state.selectedWfSourceId);
}

function inspectSource(sourceId) {
  switchTab('studio');
  document.getElementById('studioSourceSelect').value = sourceId;
  loadSourceDetail(true);
}

async function triggerWorkflow(endpoint, label) {
  toast(`Running ${label}...`);
  try {
    await api(endpoint, { method: 'POST' });
    toast(`${label} finished`);
    refreshAll();
  } catch (err) {
    toast(`${label} error: ` + err.message);
  }
}

async function updateRecipe(recipeId, field, value) {
  try {
    await api(`/api/recipes/${recipeId}`, { method: 'PUT', body: JSON.stringify({ [field]: value }) });
    toast(`Updated ${recipeId}`);
    refreshAll();
  } catch (err) {
    toast(err.message);
  }
}

async function schedulePostUI() {
  const variant_id = document.getElementById('pubVariant').value;
  const account_id = document.getElementById('pubAccount').value;
  if (!variant_id || !account_id) return toast('Select a rendered variant and connected account');
  try {
    await api('/api/posts/schedule', {
      method: 'POST',
      body: JSON.stringify({
        variant_id,
        account_id,
        scheduled_at: document.getElementById('pubScheduledAt').value.trim() || null,
      }),
    });
    toast('Post queued');
    refreshAll();
  } catch (err) {
    toast(err.message);
  }
}

async function connectAccountUI() {
  const channel_name = document.getElementById('accChannel').value.trim();
  if (!channel_name) return toast('Enter Channel Name');
  try {
    await api('/api/accounts', {
      method: 'POST',
      body: JSON.stringify({
        platform: document.getElementById('accPlatform').value,
        channel_name,
        handle: document.getElementById('accHandle').value,
        external_id: document.getElementById('accExtId').value,
        token_json: document.getElementById('accTokenJson').value || '{}',
      }),
    });
    document.getElementById('accChannel').value = '';
    document.getElementById('accHandle').value = '';
    document.getElementById('accExtId').value = '';
    document.getElementById('accTokenJson').value = '';
    toast('Account connected');
    refreshAll();
  } catch (err) {
    toast(err.message);
  }
}

async function cancelRow(type, id) {
  try {
    await api(`/api/cancel/${type}/${id}`, { method: 'POST' });
    toast(`Cancelled ${id}`);
    refreshAll();
  } catch (err) {
    toast(err.message);
  }
}

async function retryRow(type, id) {
  try {
    await api(`/api/retry/${type}/${id}`, { method: 'POST', body: JSON.stringify({ allow_cancelled: false }) });
    toast(`Reset ${id} for retry`);
    refreshAll();
  } catch (err) {
    toast(err.message);
  }
}

async function saveSettingsUI() {
  const btn = document.getElementById('saveKeysBtn');
  btn.disabled = true;
  try {
    await api('/api/settings/keys', {
      method: 'PUT',
      body: JSON.stringify({
        gemini_api_key: document.getElementById('keyGemini').value.trim() || null,
        groq_api_key: document.getElementById('keyGroq').value.trim() || null,
        ai_provider: document.getElementById('cfgAiProvider').value,
        gemini_model: document.getElementById('cfgGeminiModel').value,
        groq_model: document.getElementById('cfgGroqModel').value,
        groq_whisper_model: document.getElementById('cfgWhisperModel').value,
      }),
    });
    document.getElementById('keyGemini').value = '';
    document.getElementById('keyGroq').value = '';
    toast('Saved API keys & models');
    refreshAll();
  } catch (err) {
    toast(err.message);
  } finally {
    btn.disabled = false;
  }
}

async function testKeysUI() {
  const btn = document.getElementById('testKeysBtn');
  const box = document.getElementById('keyTestResult');
  btn.disabled = true;
  btn.textContent = 'Testing...';
  box.classList.remove('hidden');
  box.textContent = 'Testing Gemini & Groq endpoints...';
  try {
    const res = await api('/api/settings/test-keys', { method: 'POST' });
    box.innerHTML = `<div>Gemini: <strong>${res.gemini.ok ? 'OK' : 'FAIL'}</strong> — ${esc(res.gemini.detail)}</div>
      <div>Groq: <strong>${res.groq.ok ? 'OK' : 'FAIL'}</strong> — ${esc(res.groq.detail)}</div>`;
  } catch (err) {
    box.textContent = 'Test error: ' + err.message;
  } finally {
    btn.disabled = false;
    btn.textContent = 'Test Keys';
  }
}

async function saveCloudUI() {
  try {
    await api('/api/settings/keys', {
      method: 'PUT',
      body: JSON.stringify({
        s3_bucket: document.getElementById('cfgS3Bucket').value,
        s3_region: document.getElementById('cfgS3Region').value,
        google_sheets_spreadsheet_id: document.getElementById('cfgSheetsId').value,
        google_drive_folder_id: document.getElementById('cfgDriveFolder').value,
      }),
    });
    toast('Saved cloud settings');
    refreshAll();
  } catch (err) {
    toast(err.message);
  }
}

async function savePipelineConfigUI() {
  try {
    await api('/api/config', {
      method: 'PUT',
      body: JSON.stringify({
        updates: {
          min_clip_sec: document.getElementById('pMinClip').value,
          max_clip_sec: document.getElementById('pMaxClip').value,
          max_cut_batch: document.getElementById('pBatchCut').value,
          views_every_hours: document.getElementById('pViewsHours').value,
          track_days: document.getElementById('pTrackDays').value,
          post_spacing_minutes: document.getElementById('pPostSpacing').value,
        },
      }),
    });
    toast('Saved pipeline parameters');
    refreshAll();
  } catch (err) {
    toast(err.message);
  }
}

async function syncGoogleSheetsUI() {
  try {
    const res = await api('/api/workbook/sync-sheets', { method: 'POST' });
    toast(res.synced ? 'Synced to Google Sheets' : res.reason);
  } catch (err) {
    toast(err.message);
  }
}

function copyText(txt) {
  navigator.clipboard.writeText(txt);
  toast('Copied caption & hashtags');
}

refreshAll();
