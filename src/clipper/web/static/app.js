const $ = (id) => document.getElementById(id);
const state = {
  runs: [], currentId: null, detail: null, clipId: null, aspect: null,
  ratedOnly: false, query: '', activeKey: null, detailSequence: 0,
  drafts: new Map(), captionDrafts: new Map(), refreshing: false,
  historySignature: '', clipsSignature: '', aspectRoster: '', captionKey: null, bulkRunId: null,
};
const stages = {
  queued: 'Menunggu giliran', download: 'Mengunduh video YouTube',
  ingest: 'Menyiapkan audio', transcribe: 'Mengenali percakapan', vad: 'Mendeteksi ucapan',
  diarize: 'Mengenali pergantian speaker', scenes: 'Membaca pergantian scene',
  audio: 'Menganalisis suara', visual: 'Menganalisis wajah dan framing',
  structure: 'Menyusun alur percakapan', semantic: 'Memahami konteks video',
  candidates: 'Mencari kandidat momen', discovery: 'Menyaring momen yang kuat',
  verify: 'Memeriksa konteks dan akhir cerita', rank: 'Memilih momen tanpa duplikasi',
  edl: 'Menyusun klip', framing: 'Menyesuaikan framing', render: 'Merender dan memeriksa klip',
  done: 'Pemrosesan selesai', interrupted: 'Proses terhenti',
};
const statuses = {
  queued: 'Antrean', running: 'Diproses', done: 'Selesai', partial: 'Sebagian selesai',
  failed: 'Perlu dicoba lagi', interrupted: 'Bisa dilanjutkan',
};
const ratingLabels = ['', 'Belum kena', 'Kurang kuat', 'Lumayan', 'Bagus', 'Kena banget'];
const svgNamespace = 'http://www.w3.org/2000/svg';

function node(tag, className = '', text = '') {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text) element.textContent = text;
  return element;
}
function icon(name) {
  const svg = document.createElementNS(svgNamespace, 'svg');
  svg.setAttribute('class', 'icon');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  const use = document.createElementNS(svgNamespace, 'use');
  use.setAttribute('href', `/static/icons.svg#${name}`);
  svg.append(use);
  return svg;
}
function show(element, visible) { element.hidden = !visible; }
function clock(seconds) {
  const n = Math.max(0, Math.floor(Number(seconds) || 0));
  return `${Math.floor(n / 60)}:${String(n % 60).padStart(2, '0')}`;
}
function duration(seconds) { return `${Math.round(seconds)} detik`; }
function currentClip() { return state.detail?.clips.find((clip) => clip.clip_id === state.clipId); }
function clipKey() { return `${state.currentId}:${state.clipId}`; }
function makeCaption(run, clip) {
  const hook = clip.description?.trim() || clip.reasons?.[0] || `Potongan pilihan dari "${run.title}".`;
  return [
    clip.title,
    hook,
    run.request?.url ? `Tonton video lengkapnya di sini:\n${run.request.url}` : '',
    '#shorts',
  ].filter(Boolean).join('\n\n');
}
function rememberRun(id) {
  try { localStorage.setItem('clipper.currentRun', id); } catch { /* Storage may be disabled. */ }
}
function lastRun() {
  try { return localStorage.getItem('clipper.currentRun'); } catch { return null; }
}
async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options, headers: { 'Content-Type': 'application/json', ...options.headers },
  });
  let body;
  try { body = await response.json(); } catch { throw new Error('Server belum merespons. Coba lagi.'); }
  if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : 'Permintaan gagal. Coba lagi.');
  return body;
}
function connectionError(error) {
  $('connection-message').textContent = `Koneksi studio terputus. ${error.message}`;
  show($('connection-notice'), true);
}

function paintHistory(feedback) {
  const signature = JSON.stringify([state.runs, state.currentId]);
  if (signature !== state.historySignature) {
    state.historySignature = signature;
    const focused = document.activeElement?.dataset.runId;
    const items = state.runs.map((run) => {
      const button = node('button', `run-item${run.id === state.currentId ? ' active' : ''}`);
      button.type = 'button';
      button.dataset.runId = run.id;
      button.setAttribute('aria-pressed', String(run.id === state.currentId));
      button.append(node('span', 'run-title', run.title));
      const meta = node('span', 'run-meta');
      meta.append(icon(run.state === 'done' ? 'check' : 'clock'));
      meta.append(document.createTextNode(`${statuses[run.state] || run.state} · ${run.clip_count} klip`));
      button.append(meta);
      button.addEventListener('click', () => selectRun(run.id).catch(connectionError));
      return button;
    });
    $('run-list').replaceChildren(...items);
    if (!items.length) $('run-list').append(node('p', 'sidebar-note', 'Video pertama kamu akan muncul di sini.'));
    if (focused) items.find((item) => item.dataset.runId === focused)?.focus({ preventScroll: true });
    const options = state.runs.map((run) => {
      const option = node('option', '', run.title);
      option.value = run.id;
      option.selected = run.id === state.currentId;
      return option;
    });
    $('mobile-run').replaceChildren(...options);
  }
  if (!feedback) return;
  const count = feedback.rated_clips || 0;
  $('feedback-count').textContent = count ? `${count} klip sudah dinilai` : 'Selera kamu, makin terbaca.';
  $('feedback-note').textContent = count
    ? 'Contoh dari feedback dipakai saat memilih momen di video berikutnya.'
    : 'Rating jadi referensi untuk pemilihan momen berikutnya.';
}

function paintProgress(run) {
  const visible = run && run.state !== 'done';
  show($('processing-panel'), Boolean(visible));
  if (!visible) return;
  $('process-title').textContent = statuses[run.state] || 'Memproses video';
  $('process-stage').textContent = stages[run.stage] || run.stage;
  $('process-progress').value = run.progress || 0;
  $('process-error').textContent = run.error || '';
  show($('process-error'), Boolean(run.error));
  show($('resume-button'), ['failed', 'interrupted', 'partial'].includes(run.state));
}

function paintHeatmap(run) {
  const bins = run.heatmap || [];
  show($('replay-panel'), bins.length > 0);
  if (!bins.length || !run.duration) return;
  const chart = $('replay-chart');
  const rectangles = bins.map((bin) => {
    const rect = document.createElementNS(svgNamespace, 'rect');
    const end = Math.min(run.duration, bin.end_time);
    const height = Math.max(1, bin.value * 68);
    rect.setAttribute('x', String(bin.start_time / run.duration * 500));
    rect.setAttribute('y', String(70 - height));
    rect.setAttribute('width', String(Math.max(1, (end - bin.start_time) / run.duration * 500)));
    rect.setAttribute('height', String(height));
    const title = document.createElementNS(svgNamespace, 'title');
    title.textContent = `${clock(bin.start_time)}: intensitas relatif ${Math.round(bin.value * 100)}%`;
    rect.append(title);
    return rect;
  });
  chart.replaceChildren(...rectangles);
  $('replay-duration').textContent = clock(run.duration);
}

function filteredClips() {
  return (state.detail?.clips || []).filter((clip) => (
    (!state.ratedOnly || clip.feedback)
    && (!state.query || `${clip.title} ${clip.description}`.toLocaleLowerCase('id').includes(state.query))
  ));
}
function paintClipList() {
  const clips = filteredClips();
  const signature = JSON.stringify([clips, state.clipId, state.ratedOnly, state.query]);
  if (signature === state.clipsSignature) return;
  state.clipsSignature = signature;
  const focused = document.activeElement?.dataset.clipId;
  const rows = clips.map((clip) => {
    const li = node('li');
    const button = node('button', 'moment-item');
    button.type = 'button';
    button.dataset.clipId = clip.clip_id;
    button.setAttribute('aria-pressed', String(clip.clip_id === state.clipId));
    const thumbnail = node('div', 'moment-thumbnail');
    const image = node('img');
    image.alt = '';
    image.loading = 'lazy';
    image.src = clip.renders[0].poster_url;
    thumbnail.append(image, node('span', 'moment-duration', clock(clip.duration)));
    const meta = node('span', 'moment-meta');
    meta.append(node('span', '', `${clock(clip.start)} · ${clip.decision_source === 'human' ? 'Manual' : 'AI pick'}`));
    if (clip.feedback) {
      const rating = node('span', 'moment-rating');
      rating.append(icon('star'), document.createTextNode(`${clip.feedback.stars}/5`));
      meta.append(rating);
    }
    button.append(thumbnail, node('strong', 'moment-title', clip.title), meta);
    button.addEventListener('click', () => {
      captureDraft(); state.clipId = clip.clip_id; state.aspect = null;
      paintClipList(); paintClip();
    });
    li.append(button);
    return li;
  });
  $('clip-list').replaceChildren(...rows);
  if (focused) rows.map((li) => li.firstChild).find((item) => item.dataset.clipId === focused)?.focus({ preventScroll: true });
  $('clip-count').textContent = String(clips.length);
  show($('clip-list-empty'), !clips.length);
}

function captureDraft() {
  if (!state.activeKey) return;
  const draft = state.drafts.get(state.activeKey);
  if (!draft) return;
  const checked = document.querySelector('input[name="stars"]:checked');
  draft.stars = checked ? Number(checked.value) : null;
  draft.comment = $('feedback-comment').value;
}
function paintStars(value) {
  document.querySelectorAll('.star-choice').forEach((label) => {
    label.classList.toggle('is-on', Number(label.querySelector('input').value) <= value);
  });
}
function bindFeedback(clip) {
  const key = clipKey();
  if (state.activeKey === key) return;
  state.activeKey = key;
  if (!state.drafts.has(key)) {
    state.drafts.set(key, { stars: clip.feedback?.stars || null, comment: clip.feedback?.comment || '', dirty: false });
  }
  const draft = state.drafts.get(key);
  document.querySelectorAll('input[name="stars"]').forEach((input) => {
    input.checked = Number(input.value) === draft.stars;
  });
  $('feedback-comment').value = draft.comment;
  $('rating-label').textContent = draft.stars ? ratingLabels[draft.stars] : 'Belum dinilai';
  $('feedback-status').textContent = clip.feedback && !draft.dirty ? 'Feedback tersimpan' : '';
  show($('feedback-error'), false);
  paintStars(draft.stars || 0);
}

function paintClip() {
  const clip = currentClip();
  if (!clip) return;
  const render = clip.renders.find((item) => item.aspect === state.aspect) || clip.renders[0];
  state.aspect = render.aspect;
  const video = $('clip-video');
  if (video.getAttribute('src') !== render.url) {
    video.pause();
    video.src = render.url;
    video.poster = render.poster_url;
    video.setAttribute('aria-label', `Preview ${clip.title}, format ${render.aspect}`);
    video.load();
    document.querySelector('.viewer').classList.add('enter');
  }
  const roster = JSON.stringify(clip.renders.map((item) => item.aspect));
  if (state.aspectRoster !== roster) {
    state.aspectRoster = roster;
    $('aspect-tabs').replaceChildren(...clip.renders.map((item) => {
      const button = node('button', 'aspect-tab', item.aspect);
      button.type = 'button';
      button.dataset.aspect = item.aspect;
      button.setAttribute('aria-label', `Preview format ${item.aspect}`);
      button.addEventListener('click', () => { state.aspect = item.aspect; paintClip(); });
      return button;
    }));
  }
  $('aspect-tabs').querySelectorAll('button').forEach((button) => {
    const active = button.dataset.aspect === state.aspect;
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
  });
  $('download-button').href = render.download_url;
  $('download-button').setAttribute('aria-label', `Unduh MP4 format ${render.aspect}`);
  $('clip-title').textContent = clip.title;
  const manual = clip.decision_source === 'human';
  $('clip-origin').textContent = manual ? 'Pilihan manual' : 'Pilihan AI';
  $('clip-origin').className = `origin-badge${manual ? '' : ' ai'}`;
  const meta = [`${clock(clip.start)}–${clock(clip.end)}`, duration(clip.duration), `${render.width} × ${render.height}`];
  if (clip.score !== null) meta.push(`Skor momen ${Number(clip.score).toFixed(1)}/10`);
  $('clip-meta').textContent = meta.join(' · ');
  $('clip-qa').textContent = 'Perlu dicek ulang: ' + (render.qa_issues?.join('; ') || 'hasil pemeriksaan otomatis');
  show($('clip-qa'), render.qa_passed === false);
  const reasons = manual ? ['Bagian ini dipilih manual untuk testing. Ini bukan hasil seleksi otomatis AI.'] : clip.reasons;
  $('clip-reasons').replaceChildren(...reasons.map((reason) => node('li', '', reason)));
  if (clip.replay_interest !== null) $('clip-reasons').append(node('li', '', `Intensitas replay relatif dari YouTube: ${Math.round(clip.replay_interest * 100)}%.`));
  const key = clipKey();
  if (state.captionKey !== key) {
    state.captionKey = key;
    if (!state.captionDrafts.has(key)) state.captionDrafts.set(key, makeCaption(state.detail, clip));
    $('clip-caption').value = state.captionDrafts.get(key);
    $('caption-status').textContent = '';
  }
  bindFeedback(clip);
  paintBulkTools(state.detail);
}

function paintBulkTools(run) {
  const clips = run.clips || [];
  show($('bulk-download'), clips.length > 0);
  show($('bulk-review'), clips.length > 0);
  if (!clips.length) return;
  if (state.bulkRunId !== run.id) {
    state.bulkRunId = run.id;
    $('bulk-feedback-form').reset();
    $('bulk-feedback-status').textContent = '';
    show($('bulk-feedback-error'), false);
    $('bulk-review').open = false;
  }
  updateBulkReview(run);
  const selected = clips.find((clip) => clip.clip_id === state.clipId);
  const render = selected?.renders.find((item) => item.aspect === state.aspect) || clips[0].renders[0];
  const aspect = render.aspect.replace(':', 'x');
  $('bulk-download').href = `/api/runs/${encodeURIComponent(run.id)}/download-all?aspect=${encodeURIComponent(aspect)}`;
  $('bulk-download').querySelector('span').textContent = `Unduh semua klip ${render.aspect}`;
  $('bulk-download').setAttribute('aria-label', `Unduh semua klip format ${render.aspect}, arsip bernama ${run.title}`);
}

function updateBulkReview(run = state.detail) {
  if (!run) return;
  const total = run.clips.length;
  const rated = run.clips.filter((clip) => clip.feedback).length;
  const unrated = total - rated;
  const replace = $('bulk-scope').value === 'all';
  $('bulk-unrated-count').textContent = replace
    ? `${total} total · ${rated} rating akan diganti`
    : `${unrated} belum dinilai · ${total} total`;
  $('bulk-review-note').textContent = replace
    ? rated
      ? `${rated} rating dan komentar lama akan diganti setelah konfirmasi.`
      : `Rating massal akan disimpan untuk ${total} klip.`
    : unrated
      ? 'Hanya klip yang belum dinilai; feedback tersimpan tetap aman.'
      : 'Semua klip sudah dinilai. Pilih semua klip untuk mengganti feedback secara massal.';
  $('bulk-feedback-submit').disabled = (replace ? total : unrated) === 0;
  $('bulk-feedback-submit').textContent = replace ? 'Terapkan ke semua klip' : 'Simpan rating massal';
}

function paintEmpty(title, description, action = true) {
  show($('review-grid'), false);
  show($('empty-state'), true);
  $('empty-title').textContent = title;
  $('empty-description').textContent = description;
  show($('empty-action'), action);
}
function paintDetail() {
  const run = state.detail;
  if (!run) return;
  show($('initial-loading'), false);
  $('results-title').textContent = run.title;
  $('results-meta').textContent = [run.duration ? `${clock(run.duration)} video` : '', `${run.clips.length} klip tersedia`, run.feedback_used ? `${run.feedback_used} contoh feedback dipakai` : ''].filter(Boolean).join(' · ');
  const badge = $('result-status');
  badge.replaceChildren(icon(run.state === 'done' ? 'check' : 'clock'), document.createTextNode(statuses[run.state] || run.state));
  badge.className = `status-label${run.state === 'done' ? '' : ' pending'}`;
  show(badge, true);
  $('run-notice').textContent = run.notice;
  show($('run-notice'), Boolean(run.notice));
  paintProgress(run);
  paintHeatmap(run);
  paintBulkTools(run);
  const available = run.clips.filter((clip) => !state.ratedOnly || clip.feedback);
  if (!available.length) {
    $('clip-video').pause();
    if (state.ratedOnly) paintEmpty('Belum ada klip yang dinilai.', 'Nilai momen di tampilan Studio klip. Klip yang sudah dinilai bisa ditinjau lagi di sini.', false);
    else if (['queued', 'running'].includes(run.state)) paintEmpty('Momen lagi dicari.', 'Proses tetap berjalan saat halaman ini ditutup. Hasilnya muncul setelah render dan pemeriksaan selesai.', false);
    else if (['failed', 'interrupted'].includes(run.state)) paintEmpty('Proses belum selesai.', 'Gunakan tombol Lanjutkan proses di atas. Analisis yang sudah tersimpan akan dipakai kembali.', false);
    else paintEmpty('Belum ada momen yang lolos.', 'AI belum menemukan potongan yang cukup utuh dan jelas dari video ini. Coba video lain atau bagian percakapan yang lebih lengkap.');
    return;
  }
  show($('empty-state'), false);
  show($('review-grid'), true);
  if (!available.some((clip) => clip.clip_id === state.clipId)) {
    captureDraft(); state.clipId = available[0].clip_id; state.aspect = null;
  }
  paintClipList();
  paintClip();
}

async function loadDetail() {
  if (!state.currentId) return;
  const id = state.currentId;
  const sequence = ++state.detailSequence;
  const detail = await api(`/api/runs/${encodeURIComponent(id)}`);
  if (id !== state.currentId || sequence !== state.detailSequence) return;
  state.detail = detail;
  paintDetail();
}
async function selectRun(id) {
  if (id === state.currentId && state.detail) return;
  captureDraft();
  $('clip-video').pause();
  state.currentId = id; state.detail = null; state.clipId = null; state.aspect = null;
  rememberRun(id);
  paintHistory();
  await loadDetail();
}
async function refresh() {
  if (state.refreshing) return;
  state.refreshing = true;
  try {
    const library = await api('/api/runs');
    state.runs = library.runs;
    if (!state.currentId || !state.runs.some((run) => run.id === state.currentId)) {
      const remembered = lastRun();
      state.currentId = state.runs.some((run) => run.id === remembered) ? remembered : state.runs[0]?.id || null;
      state.detail = null;
    }
    paintHistory(library.feedback);
    if (state.currentId) await loadDetail();
    else {
      show($('initial-loading'), false);
      paintEmpty('Satu link, banyak kemungkinan.', 'Tempel video YouTube di atas. Momen yang sudah selesai akan muncul di sini.');
    }
    show($('connection-notice'), false);
  } catch (error) {
    show($('initial-loading'), false);
    connectionError(error);
  } finally { state.refreshing = false; }
}

$('source-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  show($('source-error'), false);
  const button = $('create-button');
  button.disabled = true;
  button.setAttribute('aria-busy', 'true');
  button.querySelector('span').textContent = 'Menyiapkan video…';
  try {
    const run = await api('/api/runs', {
      method: 'POST', body: JSON.stringify({
        url: $('youtube-link').value.trim(), selection: document.querySelector('input[name="selection"]:checked').value,
        aspect: $('output-format').value, sample_minutes: $('sample-option').checked ? 5 : null,
      }),
    });
    state.runs.unshift(run);
    state.ratedOnly = false;
    updateFilterButtons();
    await selectRun(run.id);
    await refresh();
  } catch (error) {
    $('source-error').textContent = error.message;
    show($('source-error'), true);
  } finally {
    button.disabled = false;
    button.removeAttribute('aria-busy');
    button.querySelector('span').textContent = 'Temukan momen';
  }
});
document.querySelectorAll('input[name="selection"]').forEach((input) => input.addEventListener('change', () => {
  $('mode-help').textContent = {
    ai: 'AI mencari humor, insight, cerita, dan debat yang kuat. Jumlah klip mengikuti kualitasnya.',
    replay: 'Utamakan bagian yang sering diulang penonton. Jika datanya tidak tersedia, AI membaca isi video.',
    mixed: 'AI mencari momen kuat, dibantu sinyal replay saat tersedia. Jumlah klip mengikuti kualitasnya.',
  }[input.value];
}));
$('mobile-run').addEventListener('change', (event) => selectRun(event.target.value).catch(connectionError));
$('clip-search').addEventListener('input', (event) => {
  state.query = event.target.value.trim().toLocaleLowerCase('id'); paintClipList();
});
function updateFilterButtons() {
  $('studio-filter').classList.toggle('active', !state.ratedOnly);
  $('rated-filter').classList.toggle('active', state.ratedOnly);
  $('studio-filter').setAttribute('aria-pressed', String(!state.ratedOnly));
  $('rated-filter').setAttribute('aria-pressed', String(state.ratedOnly));
}
for (const [id, rated] of [['studio-filter', false], ['rated-filter', true]]) {
  $(id).addEventListener('click', () => {
    captureDraft(); state.ratedOnly = rated; updateFilterButtons(); paintDetail();
  });
}
$('rating-group').addEventListener('change', () => {
  captureDraft();
  const draft = state.drafts.get(state.activeKey);
  if (!draft) return;
  draft.dirty = true;
  paintStars(draft.stars);
  $('rating-label').textContent = ratingLabels[draft.stars];
  $('feedback-status').textContent = 'Belum disimpan';
});
$('rating-group').addEventListener('pointerover', (event) => {
  const label = event.target.closest('.star-choice');
  if (label) paintStars(Number(label.querySelector('input').value));
});
$('rating-group').addEventListener('pointerleave', () => paintStars(state.drafts.get(state.activeKey)?.stars || 0));
$('feedback-comment').addEventListener('input', () => {
  captureDraft();
  const draft = state.drafts.get(state.activeKey);
  if (draft) { draft.dirty = true; $('feedback-status').textContent = 'Belum disimpan'; }
});
$('feedback-form').addEventListener('submit', async (event) => {
  event.preventDefault(); captureDraft();
  const clip = currentClip();
  const key = state.activeKey;
  const draft = state.drafts.get(key);
  if (!clip || !draft?.stars) return;
  const runId = state.currentId;
  const snapshot = { stars: draft.stars, comment: draft.comment };
  $('save-feedback').disabled = true;
  $('feedback-status').textContent = 'Menyimpan…';
  show($('feedback-error'), false);
  try {
    const saved = await api(`/api/runs/${encodeURIComponent(runId)}/clips/${encodeURIComponent(clip.clip_id)}/feedback`, { method: 'PUT', body: JSON.stringify(snapshot) });
    clip.feedback = saved;
    const unchanged = draft.stars === snapshot.stars && draft.comment === snapshot.comment;
    draft.dirty = !unchanged;
    if (key === state.activeKey) $('feedback-status').textContent = unchanged ? 'Feedback tersimpan' : 'Tersimpan. Ada perubahan baru yang belum disimpan.';
    paintClipList();
    await refresh();
  } catch (error) {
    if (key === state.activeKey) {
      $('feedback-error').textContent = error.message;
      show($('feedback-error'), true);
      $('feedback-status').textContent = 'Belum tersimpan';
    }
  } finally { $('save-feedback').disabled = false; }
});
$('clip-caption').addEventListener('input', () => {
  if (state.captionKey) state.captionDrafts.set(state.captionKey, $('clip-caption').value);
  $('caption-status').textContent = 'Caption bisa disalin.';
});
$('copy-caption').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText($('clip-caption').value);
    $('caption-status').textContent = 'Caption disalin.';
  } catch {
    $('caption-status').textContent = 'Clipboard tidak tersedia. Pilih teks caption untuk menyalinnya.';
  }
});
$('bulk-scope').addEventListener('change', () => {
  updateBulkReview();
  $('bulk-feedback-status').textContent = '';
});
$('bulk-feedback-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const stars = Number($('bulk-stars').value);
  if (!stars || !state.currentId || !state.detail) return;
  captureDraft();
  const hasPendingDraft = state.detail.clips.some((clip) => state.drafts.get(`${state.currentId}:${clip.clip_id}`)?.dirty);
  if (hasPendingDraft) {
    $('bulk-feedback-status').textContent = 'Simpan dulu perubahan feedback per klip yang masih terbuka.';
    return;
  }
  const runId = state.currentId;
  const comment = $('bulk-comment').value.trim();
  const includeRated = $('bulk-scope').value === 'all';
  const existingCount = state.detail.clips.filter((clip) => clip.feedback).length;
  if (includeRated && existingCount && !window.confirm(
    `Rating dan komentar lama pada ${existingCount} klip akan diganti dengan feedback massal ini. Lanjutkan?`,
  )) return;
  const button = $('bulk-feedback-submit');
  button.disabled = true;
  $('bulk-feedback-status').textContent = 'Menyimpan rating…';
  show($('bulk-feedback-error'), false);
  try {
    const result = await api(`/api/runs/${encodeURIComponent(runId)}/feedback/bulk`, {
      method: 'POST', body: JSON.stringify({ stars, comment, include_rated: includeRated }),
    });
    for (const clipId of result.rated_clip_ids) {
      const clip = state.detail.clips.find((item) => item.clip_id === clipId);
      if (!clip) continue;
      clip.feedback = { stars, comment, updated_at: new Date().toISOString() };
      const key = `${runId}:${clipId}`;
      state.drafts.set(key, { stars, comment, dirty: false });
      if (key === state.activeKey) {
        document.querySelectorAll('input[name="stars"]').forEach((input) => { input.checked = Number(input.value) === stars; });
        $('feedback-comment').value = comment;
        $('rating-label').textContent = ratingLabels[stars];
        $('feedback-status').textContent = 'Feedback tersimpan';
        paintStars(stars);
      }
    }
    $('bulk-feedback-status').textContent = `${result.rated_count} klip diberi nilai${result.replaced_count ? ` · ${result.replaced_count} feedback lama diganti` : result.skipped_count ? ` · ${result.skipped_count} feedback lama tetap aman` : ''}.`;
    $('bulk-feedback-form').reset();
    paintClipList();
    await refresh();
  } catch (error) {
    $('bulk-feedback-error').textContent = error.message;
    show($('bulk-feedback-error'), true);
    $('bulk-feedback-status').textContent = 'Rating belum tersimpan.';
  } finally {
    updateBulkReview();
  }
});
$('resume-button').addEventListener('click', async () => {
  $('resume-button').disabled = true;
  try {
    await api(`/api/runs/${encodeURIComponent(state.currentId)}/resume`, { method: 'POST' });
    await refresh();
  } catch (error) {
    $('process-error').textContent = error.message; show($('process-error'), true);
  } finally { $('resume-button').disabled = false; }
});
$('empty-action').addEventListener('click', () => {
  $('youtube-link').focus(); $('source-form').scrollIntoView({ block: 'center', behavior: 'smooth' });
});
$('reconnect-button').addEventListener('click', refresh);
document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
async function poll() {
  if (!document.hidden) await refresh();
  const active = state.runs.some((run) => ['queued', 'running'].includes(run.state));
  setTimeout(poll, active ? 3000 : 12000);
}
poll();

let youtubeState = null;
async function paintYouTube() {
  try {
    youtubeState = await api('/api/youtube');
    $('youtube-status').textContent = youtubeState.connected
      ? `${youtubeState.channel_title || '@dapetmomen'} · ${youtubeState.enabled ? 'Autopilot aktif' : 'Autopilot berhenti'}`
      : youtubeState.configured ? 'OAuth siap. Hubungkan channel untuk memulai.' : 'File OAuth belum dikonfigurasi.';
    $('youtube-toggle').disabled = !youtubeState.connected;
    $('youtube-toggle').textContent = youtubeState.enabled ? 'Hentikan autopilot' : 'Aktifkan autopilot';
    $('youtube-connect').hidden = youtubeState.connected;
    $('youtube-error').textContent = youtubeState.error || '';
    $('youtube-queue').replaceChildren(...youtubeState.uploads.map((upload) => {
      const item = node('li');
      const date = new Date(upload.publish_at).toLocaleString('id-ID', {timeZone: 'Asia/Jakarta'});
      item.textContent = `${upload.title} · ${date} WIB · ${upload.state}${upload.error ? ' · ' + upload.error : ''}`;
      if (upload.video_id) {
        const link = node('a', '', ' Buka YouTube');
        link.href = `https://www.youtube.com/watch?v=${encodeURIComponent(upload.video_id)}`;
        link.target = '_blank'; link.rel = 'noopener'; item.append(link);
      }
      return item;
    }));
    if (!youtubeState.uploads.length) $('youtube-queue').append(node('li', '', 'Belum ada antrean otomatis.'));
  } catch (error) { $('youtube-error').textContent = error.message; }
}
$('youtube-connect').addEventListener('click', async () => {
  try {
    const response = await api('/api/youtube/connect', {method: 'POST'});
    window.location.assign(response.url);
  } catch (error) { $('youtube-error').textContent = error.message; }
});
$('youtube-toggle').addEventListener('click', async () => {
  $('youtube-toggle').disabled = true;
  try {
    await api('/api/youtube/autopilot', {method: 'PUT', body: JSON.stringify({enabled: !youtubeState?.enabled})});
    await paintYouTube();
  } catch (error) { $('youtube-error').textContent = error.message; $('youtube-toggle').disabled = false; }
});
paintYouTube();
setInterval(() => { if (!document.hidden) paintYouTube(); }, 15000);
