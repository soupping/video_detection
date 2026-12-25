(() => {
const $ = (id) => document.getElementById(id);
const PALETTE = ['#ff6846', '#8adff0', '#d7ff5f', '#b8a1ff', '#5fe08b', '#f7b267', '#e07a9a', '#7cc6a4'];

const state = {
  videos: [],
  selected: new Set(),
  mode: 'single',
  running: false,
  cancel: false,
  results: [],
};

function escapeHtml(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function formatBytes(value) {
  const size = Number(value || 0);
  if (size >= 1024 * 1024) return `${(size / 1024 / 1024).toFixed(1)} MB`;
  if (size >= 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${size} B`;
}

function formatTime(value) {
  return value == null || Number.isNaN(Number(value)) ? '—' : `${Number(value).toFixed(2)}`;
}

function formatPercent(value) {
  return value == null ? '—' : `${(Number(value) * 100).toFixed(1)}%`;
}

function toast(message, isError = false) {
  const el = $('toast');
  el.textContent = message;
  el.className = `toast show${isError ? ' error' : ''}`;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { el.className = 'toast'; }, 2600);
}

function setStatus(text, mode = 'ok') {
  $('statusText').textContent = text;
  $('statusDot').className = `status-dot ${mode}`;
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  let data;
  try {
    data = await response.json();
  } catch {
    data = { error: `响应不是 JSON（HTTP ${response.status}）` };
  }
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

function colorFor(label) {
  let hash = 0;
  for (const ch of String(label || '')) hash = (hash * 31 + ch.charCodeAt(0)) >>> 0;
  return PALETTE[hash % PALETTE.length];
}

function updateSelectedCount() {
  const n = state.selected.size;
  $('selectedCount').textContent = `${n} 段已选`;
  $('runBatch').disabled = state.running || n === 0;
  if (!state.running) $('runBatch').textContent = n ? `开始批量检测（${n} 段）` : '开始批量检测';
}

function renderVideoList() {
  const box = $('videoList');
  if (!state.videos.length) {
    box.innerHTML = '<div class="empty-state">没有可选择的视频。先扫描目录，或展开手动输入路径。</div>';
    updateSelectedCount();
    return;
  }
  box.innerHTML = state.videos.map((video, index) => `
    <label class="video-row">
      <input type="checkbox" data-index="${index}" ${state.selected.has(video.path) ? 'checked' : ''}>
      <span>
        <strong>${escapeHtml(video.name || video.path.split('/').pop())}</strong>
        <small>${escapeHtml(video.relative || video.path)}${video.size ? ` · ${formatBytes(video.size)}` : ''}</small>
      </span>
    </label>`).join('');
  box.querySelectorAll('input[type="checkbox"]').forEach((input) => {
    input.addEventListener('change', () => {
      const video = state.videos[Number(input.dataset.index)];
      if (input.checked) state.selected.add(video.path);
      else state.selected.delete(video.path);
      updateSelectedCount();
    });
  });
  updateSelectedCount();
}

async function scanVideos() {
  const path = $('batchPath').value.trim();
  if (!path) { toast('请输入视频目录', true); return; }
  const limit = Math.max(1, Math.min(60, Number($('batchLimit').value) || 30));
  $('scanMeta').textContent = '扫描中…';
  $('videoList').innerHTML = '<div class="empty-state">正在扫描目录…</div>';
  try {
    const result = await api(`/api/scan_videos?path=${encodeURIComponent(path)}&limit=${limit}&sample=spread`);
    state.videos = result.videos || [];
    state.selected = new Set(state.videos.map((video) => video.path));
    const truncated = result.truncated ? ` · 从 ${result.total} 段中均匀抽取` : '';
    $('scanMeta').textContent = `扫描到 ${result.total} 段，显示 ${result.count} 段${truncated}`;
    renderVideoList();
  } catch (error) {
    $('scanMeta').textContent = '扫描失败';
    $('videoList').innerHTML = `<div class="empty-state">${escapeHtml(error.message)}</div>`;
    toast(error.message, true);
  }
}

async function pickFolder() {
  const current = $('batchPath').value.trim();
  toast('正在打开文件管理器…');
  try {
    const result = await api('/api/pick_folder', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: current }),
    });
    if (result.cancelled) return;
    $('batchPath').value = result.path;
    await scanVideos();
  } catch (error) {
    toast(error.message, true);
  }
}

function parseManualPaths() {
  const lines = $('manualPaths').value.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  if (!lines.length) { toast('请输入至少一个视频路径', true); return; }
  const known = new Set(state.videos.map((video) => video.path));
  for (const path of lines) {
    if (known.has(path)) continue;
    state.videos.push({ path, name: path.split('/').pop(), relative: '手动输入', size: 0 });
    state.selected.add(path);
    known.add(path);
  }
  renderVideoList();
  $('scanMeta').textContent = `已加入 ${lines.length} 条手动路径，当前 ${state.videos.length} 段`;
}

function clearResults() {
  state.results = [];
  $('resultsBody').hidden = true;
  $('resultsEmpty').hidden = false;
  $('statsMeta').textContent = '等待检测';
  $('exportCsv').disabled = true;
}

function normalizeResult(path, raw) {
  const name = path.split('/').pop();
  if (raw.mode === 'multi') {
    return {
      path, name, mode: 'multi', ok: true, duration: raw.duration,
      events: raw.events || [], model: raw.model || 'V22-F100',
    };
  }
  return {
    path, name, mode: 'single', ok: true, duration: raw.duration,
    action: raw.action?.prediction || null, direction: raw.direction || null,
  };
}

function updateProgress(done, total, name) {
  $('progressWrap').hidden = false;
  $('progressFill').style.width = `${total ? (done / total) * 100 : 0}%`;
  $('progressText').textContent = done < total
    ? `正在检测 ${done + 1}/${total} · ${name}`
    : `完成 ${done}/${total} · 成功 ${state.results.filter((r) => r.ok).length} · 失败 ${state.results.filter((r) => !r.ok).length}`;
}

async function runBatch() {
  if (state.running) return;
  const paths = state.videos.filter((video) => state.selected.has(video.path)).map((video) => video.path);
  if (!paths.length) { toast('请选择至少一个视频', true); return; }
  state.running = true;
  state.cancel = false;
  state.results = [];
  clearResults();
  $('stopBatch').hidden = false;
  $('stopBatch').disabled = false;
  $('runBatch').disabled = true;
  $('runBatch').textContent = '检测中…';
  $('progressWrap').hidden = false;
  $('progressFill').style.width = '0%';
  $('progressText').textContent = `准备检测 ${paths.length} 段…`;
  setStatus('批量检测中…', 'warn');

  for (let index = 0; index < paths.length; index += 1) {
    if (state.cancel) break;
    const path = paths[index];
    const name = path.split('/').pop();
    updateProgress(index, paths.length, name);
    try {
      const raw = await api('/api/analyze_video', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video: path, mode: state.mode }),
      });
      state.results.push(normalizeResult(path, raw));
    } catch (error) {
      state.results.push({ path, name, mode: state.mode, ok: false, error: error.message });
    }
    updateProgress(index + 1, paths.length, name);
  }

  state.running = false;
  $('stopBatch').hidden = true;
  updateSelectedCount();
  if (state.cancel) {
    $('progressText').textContent = `已停止 · 已完成 ${state.results.length}/${paths.length}`;
    setStatus('已停止', 'warn');
  } else {
    setStatus('批量检测完成', 'ok');
  }
  renderResults();
}

function rowsFromResults() {
  const rows = [];
  for (const result of state.results) {
    if (!result.ok) {
      rows.push({ path: result.path, name: result.name, action: '检测失败', direction: '—',
        start: null, end: null, confidence: null, error: result.error });
      continue;
    }
    if (result.mode === 'single') {
      rows.push({
        path: result.path, name: result.name,
        action: result.action?.label || '—',
        direction: result.direction?.label || '—',
        start: 0, end: result.duration, confidence: result.action?.confidence ?? null,
      });
    } else if (!result.events.length) {
      rows.push({ path: result.path, name: result.name, action: '未检出', direction: '—',
        start: null, end: null, confidence: null });
    } else {
      for (const event of result.events) {
        rows.push({
          path: result.path, name: result.name,
          action: event.action || '事件', direction: '—',
          start: event.start, end: event.end, confidence: event.confidence ?? null,
        });
      }
    }
  }
  return rows;
}

function renderBars(box, counts, total) {
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  if (!entries.length) {
    box.innerHTML = '<div class="muted">暂无数据</div>';
    return;
  }
  const max = entries[0][1];
  box.innerHTML = entries.map(([label, count]) => {
    const percent = total ? Math.round((count / total) * 100) : 0;
    return `<div class="bar-row" title="${escapeHtml(label)} · ${count}（${percent}%）">
      <span class="bar-label">${escapeHtml(label)}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.max(3, (count / max) * 100)}%;background:${colorFor(label)}"></div></div>
      <b>${count}</b>
    </div>`;
  }).join('');
}

function renderDirection(rows) {
  const box = $('directionChart');
  if (state.mode !== 'single') {
    $('directionTitle').textContent = '正倒放（多动作模式）';
    box.innerHTML = '<div class="muted">多动作检测模式不判断正倒放；请查看动作类别和时间轴。</div>';
    return;
  }
  $('directionTitle').textContent = '正倒放分布';
  const forward = rows.filter((row) => row.direction === '正放').length;
  const reverse = rows.filter((row) => row.direction === '倒放').length;
  const total = forward + reverse;
  const fp = total ? (forward / total) * 100 : 0;
  const rp = total ? (reverse / total) * 100 : 0;
  const cross = {};
  for (const row of rows) {
    if (row.error) continue;
    const key = row.action || '—';
    cross[key] = cross[key] || { 正放: 0, 倒放: 0 };
    if (row.direction === '正放' || row.direction === '倒放') cross[key][row.direction] += 1;
  }
  const table = Object.entries(cross).sort((a, b) => (b[1].正放 + b[1].倒放) - (a[1].正放 + a[1].倒放)).slice(0, 8)
    .map(([label, item]) => `<tr><td>${escapeHtml(label)}</td><td>${item.正放}</td><td>${item.倒放}</td></tr>`).join('');
  box.innerHTML = `
    <div class="direction-stack">
      <span class="forward" style="width:${fp}%">${forward ? `正放 ${forward}` : ''}</span>
      <span class="reverse" style="width:${rp}%">${reverse ? `倒放 ${reverse}` : ''}</span>
    </div>
    <div class="direction-legend"><span>正放 ${forward}</span><span>倒放 ${reverse}</span></div>
    <table class="cross-table">
      <thead><tr><th>动作类别</th><th>正放</th><th>倒放</th></tr></thead>
      <tbody>${table || '<tr><td colspan="3" class="muted">暂无</td></tr>'}</tbody>
    </table>`;
}

function renderDuration(rows) {
  const buckets = { '<1s': 0, '1-2s': 0, '2-4s': 0, '4-8s': 0, '8s+': 0 };
  for (const row of rows) {
    if (row.error || row.start == null || row.end == null) continue;
    const duration = Number(row.end) - Number(row.start);
    if (duration < 1) buckets['<1s'] += 1;
    else if (duration < 2) buckets['1-2s'] += 1;
    else if (duration < 4) buckets['2-4s'] += 1;
    else if (duration < 8) buckets['4-8s'] += 1;
    else buckets['8s+'] += 1;
  }
  renderBars($('durationChart'), buckets, Object.values(buckets).reduce((a, b) => a + b, 0));
}

function renderTimeline() {
  const box = $('timeline');
  const items = state.results.filter((result) => result.ok);
  if (!items.length) {
    box.innerHTML = '<div class="muted">暂无成功结果</div>';
    return;
  }
  box.innerHTML = items.map((result) => {
    const duration = Number(result.duration || 0) || Math.max(0, ...(result.events || []).map((event) => Number(event.end) || 0));
    const blocks = [];
    if (result.mode === 'single') {
      blocks.push({ label: result.action?.label || '动作', start: 0, end: duration || 0, text: `${result.action?.label || '动作'} · ${result.direction?.label || ''}` });
    } else {
      for (const event of result.events || []) {
        blocks.push({ label: event.action, start: Number(event.start), end: Number(event.end), text: `${event.action} · ${event.start}–${event.end}s` });
      }
    }
    const blockHtml = blocks.length && duration > 0
      ? blocks.map((block) => {
          const left = Math.max(0, Math.min(100, (block.start / duration) * 100));
          const width = Math.max(1, Math.min(100 - left, ((block.end - block.start) / duration) * 100));
          return `<span class="timeline-block" title="${escapeHtml(block.text)}" style="left:${left}%;width:${width}%;background:${colorFor(block.label)}"></span>`;
        }).join('')
      : '<span class="muted" style="padding:2px 5px">未检出区间</span>';
    return `<div class="timeline-row">
      <span class="timeline-label" title="${escapeHtml(result.path)}">${escapeHtml(result.name)}</span>
      <div class="timeline-track">${blockHtml}</div>
    </div>`;
  }).join('');
}

function renderTable(rows) {
  const body = $('detailTable').querySelector('tbody');
  if (!rows.length) {
    body.innerHTML = '<tr><td colspan="7" class="muted">暂无结果</td></tr>';
    return;
  }
  body.innerHTML = rows.map((row) => `
    <tr>
      <td>${escapeHtml(row.name)}${row.error ? `<small class="error-text"> ${escapeHtml(row.error)}</small>` : ''}</td>
      <td>${escapeHtml(row.action)}</td>
      <td>${escapeHtml(row.direction)}</td>
      <td>${formatTime(row.start)}</td>
      <td>${formatTime(row.end)}</td>
      <td>${formatPercent(row.confidence)}</td>
      <td><button type="button" class="mini-btn" data-preview="${escapeHtml(row.path)}">查看</button></td>
    </tr>`).join('');
  body.querySelectorAll('[data-preview]').forEach((button) => {
    button.addEventListener('click', () => openPreview(button.dataset.preview));
  });
}

function renderResults() {
  if (!state.results.length) { clearResults(); return; }
  $('resultsEmpty').hidden = true;
  $('resultsBody').hidden = false;
  $('exportCsv').disabled = false;
  const rows = rowsFromResults();
  const ok = state.results.filter((result) => result.ok);
  const failed = state.results.length - ok.length;
  const actionCounts = {};
  for (const row of rows) {
    if (row.error || row.action === '未检出') continue;
    actionCounts[row.action] = (actionCounts[row.action] || 0) + 1;
  }
  const totalDuration = ok.reduce((sum, result) => sum + (Number(result.duration) || 0), 0);
  const confidence = rows.map((row) => row.confidence).filter((value) => value != null);
  const meanConfidence = confidence.length ? confidence.reduce((a, b) => a + b, 0) / confidence.length : null;
  const directionRows = state.mode === 'single' ? rows.filter((row) => !row.error) : [];
  const forward = directionRows.filter((row) => row.direction === '正放').length;
  const reverse = directionRows.filter((row) => row.direction === '倒放').length;
  const metrics = [
    ['视频数', state.results.length],
    ['成功 / 失败', `${ok.length} / ${failed}`],
    ['动作类别', Object.keys(actionCounts).length],
    [state.mode === 'single' ? '正放 / 倒放' : '检测区间', state.mode === 'single' ? `${forward} / ${reverse}` : rows.filter((row) => !row.error).length],
    ['平均置信度', formatPercent(meanConfidence)],
    ['总时长', `${totalDuration.toFixed(1)}s`],
    ['成功视频时长', `${ok.filter((result) => result.duration != null).reduce((sum, result) => sum + Number(result.duration), 0).toFixed(1)}s`],
    ['检测模式', state.mode === 'single' ? '单动作 + 方向' : '多动作（实验性）'],
  ];
  $('statMetrics').innerHTML = metrics.map(([label, value]) =>
    `<div class="stat-metric"><b>${escapeHtml(value)}</b><span>${escapeHtml(label)}</span></div>`).join('');
  $('statsMeta').textContent = `${state.results.length} 段 · 成功 ${ok.length} 段${failed ? ` · 失败 ${failed} 段` : ''}`;
  renderBars($('actionChart'), actionCounts, rows.filter((row) => !row.error).length);
  renderDirection(rows);
  renderDuration(rows);
  renderTimeline();
  renderTable(rows);
}

function csvCell(value) {
  return `"${String(value ?? '').replaceAll('"', '""')}"`;
}

function exportCsv() {
  const rows = rowsFromResults();
  const lines = [['视频', '动作类别', '正倒放', '开始秒', '结束秒', '置信度']];
  for (const row of rows) {
    lines.push([row.name, row.action, row.direction, row.start ?? '', row.end ?? '', row.confidence ?? '']);
  }
  const text = '\ufeff' + lines.map((line) => line.map(csvCell).join(',')).join('\r\n');
  const blob = new Blob([text], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `videosense-batch-${new Date().toISOString().slice(0, 19).replaceAll(':', '-')}.csv`;
  link.click();
  URL.revokeObjectURL(url);
}

function openPreview(path) {
  $('previewName').textContent = path.split('/').pop();
  $('previewPath').textContent = path;
  $('previewVideo').src = `/api/video?path=${encodeURIComponent(path)}`;
  $('previewDialog').showModal();
}

function bindEvents() {
  $('scanForm').addEventListener('submit', (event) => { event.preventDefault(); scanVideos(); });
  $('batchPickFolder').addEventListener('click', pickFolder);
  $('selectAllVideos').addEventListener('click', () => {
    state.selected = new Set(state.videos.map((video) => video.path));
    renderVideoList();
  });
  $('clearAllVideos').addEventListener('click', () => {
    state.selected.clear();
    renderVideoList();
  });
  $('parseManual').addEventListener('click', parseManualPaths);
  $('runBatch').addEventListener('click', runBatch);
  $('stopBatch').addEventListener('click', () => {
    state.cancel = true;
    $('stopBatch').disabled = true;
    $('progressText').textContent = '正在停止，当前视频完成后停止…';
  });
  $('exportCsv').addEventListener('click', exportCsv);
  document.querySelectorAll('input[name="batchMode"]').forEach((input) => {
    input.addEventListener('change', () => {
      if (state.running) return;
      state.mode = input.value;
      clearResults();
    });
  });
}

window.addEventListener('DOMContentLoaded', () => {
  bindEvents();
});
})();
