const $ = (id) => document.getElementById(id);

const state = {
  session: localStorage.getItem('videosense_session') || newSessionId(),
  busy: false,
  bootstrap: null,
  lastTrace: [],
  directoryPath: '',
};

localStorage.setItem('videosense_session', state.session);

function newSessionId() {
  if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
  return `s-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function escapeHtml(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function formatText(value) {
  return escapeHtml(value)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/`([^`]+)`/g, '<code>$1</code>');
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

/* ---------- bootstrap ---------- */
async function loadBootstrap() {
  try {
    const data = await api('/api/bootstrap');
    state.bootstrap = data;
    renderModels(data.models || []);
    renderSuggestions(data.examples || []);
    renderEval(data.eval || {});
    renderCatalogSummary(data.catalog || {});
    if ($('directoryPath') && !$('directoryPath').value) $('directoryPath').value = data.browse_root || '';
    if ($('batchPath') && !$('batchPath').value) $('batchPath').value = data.browse_root || '';
    setStatus('API 就绪', 'ok');
    $('gpuInfo').textContent = data.gpu?.available ? `GPU · ${data.gpu.name}` : `CPU 模式 · ${data.gpu?.name || '未检测到 CUDA'}`;
  } catch (error) {
    setStatus('连接失败', 'warn');
    $('gpuInfo').textContent = '服务未连接';
    toast(`后端连接失败：${error.message}`, true);
  }
}

function renderModels(models) {
  const box = $('modelStack');
  if (!box) return;
  const planning = models.find((item) => item.role === '规划模型') || models[0];
  if (!planning) { box.innerHTML = ''; return; }
  box.innerHTML = `
    <span class="model-pill" title="${escapeHtml(planning.detail || '')}">
      <span>当前规划模型</span><b>${escapeHtml(planning.name)}</b>
    </span>`;
}

function renderSuggestions(examples) {
  const box = $('suggestions');
  box.innerHTML = '';
  examples.forEach((example) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'suggestion';
    button.textContent = example.label;
    button.title = example.prompt;
    button.addEventListener('click', () => sendMessage(example.prompt));
    box.appendChild(button);
  });
}

/* ---------- chat ---------- */
function appendMessage(role, text, options = {}) {
  const article = document.createElement('article');
  article.className = `message ${role}${options.pending ? ' pending' : ''}${options.error ? ' error' : ''}`;

  const meta = role === 'user'
    ? `<div class="message-meta"><span>YOU</span><span class="avatar-dot"></span></div>`
    : `<div class="message-meta"><span class="avatar-dot"></span><strong>VideoSense</strong>${options.latency != null ? `<span>${Math.round(options.latency)} ms</span>` : ''}</div>`;

  let body = `<div class="message-body">${formatText(text)}</div>`;
  if (options.trace && options.trace.length) {
    body += `<div class="message-tools">${options.trace.map((item) =>
      `<span class="tool-chip ${item.success ? 'ok' : 'fail'}">${escapeHtml(item.tool)}${item.latency_ms != null ? ` · ${Math.round(item.latency_ms)}ms` : ''}</span>`
    ).join('')}</div>`;
  }
  article.innerHTML = meta + body;
  $('chatLog').appendChild(article);
  $('chatLog').scrollTop = $('chatLog').scrollHeight;
  return article;
}

async function sendMessage(text) {
  const message = String(text || '').trim();
  if (!message || state.busy) return;
  state.busy = true;
  $('sendBtn').disabled = true;
  $('chatInput').value = '';
  setStatus('规划中…', 'warn');
  appendMessage('user', message);
  const pending = appendMessage('assistant', '正在规划并调用白名单工具…', { pending: true });

  try {
    const result = await api('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session: state.session,
        message,
        backend: 'auto',
      }),
    });
    pending.remove();
    appendMessage('assistant', result.answer || '（无回答）', {
      backend: result.backend,
      model: result.model,
      latency: result.latency_ms,
      trace: result.trace || [],
    });
    renderTrace(result.trace || []);
    renderEvidence(result.trace || []);
    setStatus('分析完成', 'ok');
    await loadLogs();
  } catch (error) {
    pending.remove();
    appendMessage('assistant', `执行失败：${error.message}`, { error: true });
    setStatus('执行失败', 'warn');
    toast(error.message, true);
  } finally {
    state.busy = false;
    $('sendBtn').disabled = false;
    $('chatInput').focus();
  }
}

function traceSummary(item) {
  if (!item.success) return item.error || '执行失败';
  const r = item.result || {};
  if (item.tool === 'analyze_action') {
    const p = r.prediction || {};
    return `${p.label ?? '未知'} · 置信度 ${p.confidence ?? '-'}`;
  }
  if (item.tool === 'analyze_direction') {
    return `${r.label ?? '未知'} · 正放 ${r.forward_probability ?? '-'} / 倒放 ${r.reverse_probability ?? '-'}`;
  }
  if (item.tool === 'find_action_events') {
    const events = r.events || [];
    return `${events.length} 个候选事件${r.query_action ? ` · 目标 ${r.query_action}` : ''}`;
  }
  if (item.tool === 'video_catalog_query') {
    const s = r.summary || {};
    return `匹配 ${s.matched_videos ?? 0} 个视频 · 可用 ${s.available_videos ?? 0} · 返回 ${s.returned ?? 0}`;
  }
  if (item.tool === 'video_evidence') {
    const a = r.aggregate || {};
    return `${a.video_count ?? 0} 段 · 倒放 ${a.direction_distribution?.倒放 ?? 0} · 事件 ${a.event_count ?? 0}`;
  }
  if (item.tool === 'detect_multi_actions') {
    return `${r.event_count ?? 0} 个区间 · ${r.model || '实验性'}`;
  }
  if (item.tool === 'multi_action_evidence') {
    const a = r.aggregate || {};
    return `${a.video_count ?? 0} 段 · 事件 ${a.event_count ?? 0} · 实验性`;
  }
  return JSON.stringify(r).slice(0, 160);
}

function renderTrace(trace) {
  state.lastTrace = trace || [];
  const list = $('traceList');
  list.innerHTML = '';
  $('traceCount').textContent = `${state.lastTrace.length} step${state.lastTrace.length === 1 ? '' : 's'}`;
  $('traceEmpty').hidden = state.lastTrace.length > 0;
  state.lastTrace.forEach((item, index) => {
    const li = document.createElement('li');
    li.className = `trace-step ${item.success ? 'ok' : 'fail'}`;
    const video = item.success && item.result?.video ? item.result.video : '';
    li.innerHTML = `
      <span class="trace-index">${index + 1}</span>
      <div>
        <div class="trace-tool">${escapeHtml(item.tool)}</div>
        <div class="trace-meta">${item.success ? 'success' : 'failed'}${item.latency_ms != null ? ` · ${Math.round(item.latency_ms)} ms` : ''}</div>
        <div class="trace-summary">${escapeHtml(traceSummary(item))}</div>
        ${video ? `<button type="button" class="video-link" data-video="${escapeHtml(video)}">查看视频</button>` : ''}
        ${item.success ? '' : `<div class="trace-error">${escapeHtml(item.error || '执行失败')}</div>`}
      </div>`;
    list.appendChild(li);
  });
  list.querySelectorAll('.video-link').forEach((button) => {
    button.addEventListener('click', () => openPreviewByPath(button.dataset.video, button.dataset.video.split('/').pop()));
  });
}

/* ---------- catalog ---------- */
function catalogQuery() {
  const params = new URLSearchParams();
  const dataset = $('catalogDataset').value;
  const action = $('catalogAction').value.trim();
  const split = $('catalogSplit').value;
  const limit = Math.max(1, Math.min(50, Number($('catalogLimit').value) || 8));
  if (dataset) params.set('dataset', dataset);
  if (/[,，+]/.test(action)) {
    params.set('actions', action.split(/[,，+]/).map((part) => part.trim()).filter(Boolean).join(','));
  } else if (action) {
    params.set('action', action);
  }
  if (split) params.set('split', split);
  if ($('catalogMulti').checked) params.set('multi_action', 'true');
  if ($('catalogRandom').checked) params.set('sample', 'random');
  if ($('catalogAvailable').checked) params.set('available_only', 'true');
  params.set('limit', String(limit));
  return params.toString();
}

async function loadCatalog(overrides = null) {
  if (overrides) {
    if (overrides.dataset !== undefined) $('catalogDataset').value = overrides.dataset;
    if (overrides.action !== undefined) $('catalogAction').value = overrides.action;
    if (overrides.split !== undefined) $('catalogSplit').value = overrides.split;
    if (overrides.limit !== undefined) $('catalogLimit').value = overrides.limit;
    if (overrides.multi !== undefined) $('catalogMulti').checked = overrides.multi;
    if (overrides.random !== undefined) $('catalogRandom').checked = overrides.random;
    if (overrides.available !== undefined) $('catalogAvailable').checked = overrides.available;
  }
  $('catalogMeta').textContent = '查询中…';
  try {
    const result = await api(`/api/catalog?${catalogQuery()}`);
    renderCatalog(result);
  } catch (error) {
    $('catalogMeta').textContent = '查询失败';
    $('catalogList').innerHTML = `<div class="empty-state">${escapeHtml(error.message)}</div>`;
    toast(error.message, true);
  }
}

function renderCatalogSummary(summaries) {
  const box = $('catalogSummary');
  if (!box) return;
  const order = ['ucf101', 'hmdb51', 'multithumos', 'thumos14'];
  box.innerHTML = order.filter((key) => summaries[key]).map((key) => {
    const item = summaries[key];
    return `<div class="summary-cell"><b>${item.videos.toLocaleString()}</b><span>${key.toUpperCase()} · ${item.classes} 类 · 本地可用 ${item.available_videos}</span></div>`;
  }).join('');
}

function renderCatalog(result) {
  const summary = result.summary || {};
  const classText = (result.classes || []).map((c) => {
    if (c.dataset === 'ucf101') return `${c.name} #${c.id} · ${c.video_count} 个视频`;
    return `${c.dataset} ${c.name}`;
  }).join(' · ');
  const collection = result.collection || {};
  $('catalogMeta').textContent = `${classText ? `${classText} | ` : ''}匹配 ${summary.matched_videos ?? 0} 个视频 · 本地可用 ${summary.available_videos ?? 0} · 返回 ${summary.returned ?? 0}`;
  $('catalogSummary').innerHTML = `
    <div class="summary-cell"><b>${summary.matched_videos ?? 0}</b><span>匹配视频</span></div>
    <div class="summary-cell"><b>${summary.available_videos ?? 0}</b><span>本地可用</span></div>
    <div class="summary-cell"><b>${summary.annotated_videos ?? 0}</b><span>带标注视频</span></div>
    <div class="summary-cell"><b>${summary.matched_annotations ?? 0}</b><span>标注区间</span></div>
    <div class="summary-cell"><b>${summary.multi_action_videos ?? 0}</b><span>多动作视频</span></div>
    <div class="summary-cell"><b>${collection.total_duration_seconds ? `${collection.total_duration_seconds}s` : '—'}</b><span>已知总时长</span></div>`;

  const list = $('catalogList');
  const results = result.results || [];
  if (!results.length) {
    list.innerHTML = '<div class="empty-state">没有匹配结果。可以换一个数据集、动作或放宽筛选条件。</div>';
    return;
  }
  list.innerHTML = results.map((item, index) => {
    const split = (item.split || []).join(' / ') || '-';
    const actions = item.actions ? item.actions.slice(0, 5).map((a) => `<span class="badge">${escapeHtml(a)}</span>`).join('') : '';
    const intervals = (item.intervals || []).slice(0, 4).map((i) =>
      `<span class="interval-chip">${escapeHtml(i.action)} · ${i.start}–${i.end}s</span>`).join('');
    const preview = Boolean(item.available);
    return `<article class="result-item" data-index="${index}">
      <div class="result-top">
        <span class="badge dataset">${escapeHtml(item.dataset)}</span>
        <strong class="result-id">${escapeHtml(item.video_id)}</strong>
        <span class="badge">${escapeHtml(split)}</span>
        <span class="badge ${item.available ? 'available' : 'unavailable'}">${item.available ? '本地可用' : '仅标注'}</span>
        ${item.duration != null ? `<span class="badge">${item.duration}s</span>` : ''}
        ${item.class_id != null ? `<span class="badge">#${item.class_id}</span>` : ''}
      </div>
      ${actions ? `<div class="result-intervals">${actions}</div>` : ''}
      <p class="result-path">${escapeHtml(item.path)}</p>
      ${intervals ? `<div class="result-intervals">${intervals}</div>` : ''}
      <div class="result-actions">
        <button type="button" data-action="ask">填入分析台</button>
        <button type="button" data-action="copy">复制路径</button>
        ${preview ? '<button type="button" data-action="preview">查看视频</button>' : ''}
      </div>
    </article>`;
  }).join('');

  list.querySelectorAll('.result-item').forEach((node) => {
    const item = results[Number(node.dataset.index)];
    node.querySelector('[data-action="ask"]').addEventListener('click', () => {
      $('chatInput').value = `分析 ${item.path} 的动作类别和正倒放`;
      $('chatInput').focus();
      $('workspace').scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
    node.querySelector('[data-action="copy"]').addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(item.path);
        toast('路径已复制');
      } catch {
        toast('复制失败，请手动选择路径', true);
      }
    });
    const previewBtn = node.querySelector('[data-action="preview"]');
    if (previewBtn) previewBtn.addEventListener('click', () => openPreview(item));
  });
}


/* ---------- directory tree ---------- */
function formatBytes(value) {
  const size = Number(value || 0);
  if (size >= 1024 * 1024) return `${(size / 1024 / 1024).toFixed(1)} MB`;
  if (size >= 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${size} B`;
}

async function loadDirectory(rawPath) {
  const input = $('directoryPath');
  const path = String(rawPath ?? input.value ?? '').trim();
  if (!path) {
    toast('请输入目录路径', true);
    return;
  }
  $('directorySummary').textContent = '读取中…';
  $('directoryTree').innerHTML = '<div class="empty-state">正在读取目录…</div>';
  try {
    const result = await api(`/api/tree?path=${encodeURIComponent(path)}&depth=1&limit=400`);
    state.directoryPath = result.root;
    input.value = result.root;
    $('directorySummary').textContent = `${result.count} 项${result.truncated ? '（已截断）' : ''}`;
    $('directoryMeta').innerHTML = `
      <div class="summary-cell"><b>${result.count}</b><span>可见条目</span></div>
      <div class="summary-cell"><b>${result.truncated ? '是' : '否'}</b><span>已截断</span></div>
      <div class="summary-cell"><b>${escapeHtml(result.root)}</b><span>当前目录</span></div>`;
    $('directoryTree').innerHTML = renderDirectoryNodes(result.nodes || [], true);
    bindDirectoryTree();
  } catch (error) {
    $('directorySummary').textContent = '读取失败';
    $('directoryTree').innerHTML = `<div class="empty-state">${escapeHtml(error.message)}</div>`;
    toast(error.message, true);
  }
}

function renderDirectoryNodes(nodes, root = false) {
  if (!nodes.length) return root ? '<div class="empty-state">这个目录下没有可显示的视频或子目录。</div>' : '';
  return nodes.map((node) => {
    if (node.type === 'dir') {
      return `<div class="tree-dir-node" data-dir-node="${escapeHtml(node.path)}">
        <div class="tree-dir-row">
          <button type="button" class="tree-toggle" data-toggle-dir="${escapeHtml(node.path)}" aria-expanded="false" aria-label="展开 ${escapeHtml(node.name)}">+</button>
          <button type="button" class="tree-dir-label" data-enter-dir="${escapeHtml(node.path)}">
            <span class="tree-type">DIR</span><strong>${escapeHtml(node.name)}</strong><small>${escapeHtml(node.path)}</small>
          </button>
        </div>
        <div class="tree-children" hidden></div>
      </div>`;
    }
    return `<div class="tree-video">
      <div class="tree-video-info"><span class="tree-type video">VIDEO</span><strong>${escapeHtml(node.name)}</strong><small>${formatBytes(node.size)}</small></div>
      <div class="tree-actions">
        <button type="button" class="mini-btn" data-analyze="${escapeHtml(node.path)}" data-mode="single" data-name="${escapeHtml(node.name)}">单动作分析</button>
        <button type="button" class="mini-btn experimental" data-analyze="${escapeHtml(node.path)}" data-mode="multi" data-name="${escapeHtml(node.name)}">多动作定位</button>
        <button type="button" class="mini-btn ghost" data-select-video="${escapeHtml(node.path)}">填入分析台</button>
        <button type="button" class="mini-btn ghost" data-preview="${escapeHtml(node.path)}">查看视频</button>
      </div>
    </div>`;
  }).join('');
}

function bindDirectoryTree() {
  const tree = $('directoryTree');
  if (!tree) return;
  tree.onclick = async (event) => {
    const toggle = event.target.closest('[data-toggle-dir]');
    if (toggle) {
      event.preventDefault();
      await toggleDirectoryNode(toggle);
      return;
    }
    const enter = event.target.closest('[data-enter-dir]');
    if (enter) {
      event.preventDefault();
      await loadDirectory(enter.dataset.enterDir);
      return;
    }
    const select = event.target.closest('[data-select-video]');
    if (select) {
      fillVideoPath(select.dataset.selectVideo);
      return;
    }
    const analyze = event.target.closest('[data-analyze]');
    if (analyze) {
      analyzeDirectoryVideo(analyze.dataset.analyze, analyze.dataset.mode, analyze.dataset.name);
      return;
    }
    const preview = event.target.closest('[data-preview]');
    if (preview) openPreviewByPath(preview.dataset.preview, preview.dataset.preview.split('/').pop());
  };
}

async function toggleDirectoryNode(toggle) {
  const node = toggle.closest('.tree-dir-node');
  if (!node) return;
  const children = node.querySelector(':scope > .tree-children');
  const expanded = toggle.getAttribute('aria-expanded') === 'true';
  if (expanded) {
    children.hidden = true;
    toggle.textContent = '+';
    toggle.setAttribute('aria-expanded', 'false');
    return;
  }
  if (!node.dataset.loaded) {
    children.hidden = false;
    children.innerHTML = '<div class="empty-state">正在读取…</div>';
    try {
      const result = await api(`/api/tree?path=${encodeURIComponent(toggle.dataset.toggleDir)}&depth=1&limit=400`);
      children.innerHTML = renderDirectoryNodes(result.nodes || [], false);
      node.dataset.loaded = '1';
    } catch (error) {
      children.innerHTML = `<div class="empty-state">${escapeHtml(error.message)}</div>`;
      return;
    }
  }
  children.hidden = false;
  toggle.textContent = '-';
  toggle.setAttribute('aria-expanded', 'true');
}

function fillVideoPath(path) {
  $('chatInput').value = `分析 ${path} 的动作类别和正倒放`;
  $('chatInput').focus();
  $('workspace').scrollIntoView({ behavior: 'smooth', block: 'start' });
  toast('视频路径已填入分析台');
}

function openFileDialog(path) {
  const dialog = $('fileDialog');
  if (!dialog) return;
  if (!dialog.open) dialog.showModal();
  loadFileDialog(path);
}

async function loadFileDialog(rawPath) {
  const path = String(rawPath || '').trim();
  if (!path) return;
  $('fileDialogPath').textContent = '读取中…';
  $('fileDialogList').innerHTML = '<div class="empty-state">正在读取目录…</div>';
  try {
    const result = await api(`/api/tree?path=${encodeURIComponent(path)}&depth=1&limit=500`);
    state.fileDialogPath = result.root;
    state.fileDialogParent = result.parent || '';
    $('fileDialogPath').textContent = result.root;
    $('fileDialogList').innerHTML = renderFileDialogNodes(result.nodes || []);
    $('fileDialogList').querySelectorAll('[data-dialog-dir]').forEach((button) => {
      button.addEventListener('click', () => loadFileDialog(button.dataset.dialogDir));
    });
    $('fileDialogList').querySelectorAll('[data-dialog-video]').forEach((button) => {
      button.addEventListener('click', () => selectVideoFromDialog(button.dataset.dialogVideo));
    });
  } catch (error) {
    $('fileDialogPath').textContent = '读取失败';
    $('fileDialogList').innerHTML = `<div class="empty-state">${escapeHtml(error.message)}</div>`;
  }
}

function renderFileDialogNodes(nodes) {
  if (!nodes.length) return '<div class="empty-state">这个目录下没有可选择的视频或子目录。</div>';
  return nodes.map((node) => {
    if (node.type === 'dir') {
      return `<button type="button" class="file-entry dir" data-dialog-dir="${escapeHtml(node.path)}">
        <span class="file-entry-kind">DIR</span><strong>${escapeHtml(node.name)}</strong><small>打开文件夹</small>
      </button>`;
    }
    return `<button type="button" class="file-entry video" data-dialog-video="${escapeHtml(node.path)}">
      <span class="file-entry-kind">VIDEO</span><strong>${escapeHtml(node.name)}</strong><small>${formatBytes(node.size)} · 点击选择</small>
    </button>`;
  }).join('');
}

function selectVideoFromDialog(path) {
  closeFileDialog();
  fillVideoPath(path);
}

function closeFileDialog() {
  const dialog = $('fileDialog');
  if (dialog?.open) dialog.close();
}

async function pickFolder() {
  const current = state.directoryPath || $('directoryPath').value || '';
  toast('正在打开文件管理器…');
  try {
    const result = await api('/api/pick_folder', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: current }),
    });
    if (result.cancelled) return;
    $('directoryPath').value = result.path;
    await loadDirectory(result.path);
  } catch (error) {
    toast(error.message, true);
  }
}

function pickVideo(startDir) {
  const folder = startDir || state.directoryPath || $('directoryPath').value || '';
  if (!folder) { toast('请先读取目录', true); return; }
  openFileDialog(folder);
}

async function analyzeDirectoryVideo(path, mode, name) {
  const panel = $('directoryResult');
  panel.hidden = false;
  panel.innerHTML = `<div class="empty-state">正在分析 ${escapeHtml(name || path)}（${mode === 'multi' ? '多动作定位' : '单动作分析'}）…</div>`;
  try {
    const result = await api('/api/analyze_video', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ video: path, mode }),
    });
    renderDirectoryResult(result, name);
    await loadLogs();
  } catch (error) {
    panel.innerHTML = `<div class="empty-state error">分析失败：${escapeHtml(error.message)}</div>`;
    toast(error.message, true);
  }
}

function renderDirectoryResult(result, name) {
  const panel = $('directoryResult');
  panel.hidden = false;
  const video = result.video || '';
  const videoButton = `<button type="button" class="video-link" data-result-preview="${escapeHtml(video)}">查看视频</button>`;
  if (result.mode === 'single') {
    const action = result.action?.prediction || {};
    const top = result.action?.top_k || [];
    const direction = result.direction || {};
    panel.innerHTML = `
      <header class="directory-result-head"><div><span class="section-kicker">ANALYSIS</span><h3>${escapeHtml(name || video.split('/').pop())}</h3></div>${videoButton}</header>
      <div class="directory-result-grid">
        <div><span class="evidence-label">动作类别</span><b>${escapeHtml(action.label || '—')}</b><small>置信度 ${action.confidence != null ? `${(action.confidence * 100).toFixed(1)}%` : '—'}</small></div>
        <div><span class="evidence-label">正倒放</span><b>${escapeHtml(direction.label || '—')}</b><small>正放 ${direction.forward_probability != null ? `${Math.round(direction.forward_probability * 100)}%` : '—'} / 倒放 ${direction.reverse_probability != null ? `${Math.round(direction.reverse_probability * 100)}%` : '—'}</small></div>
      </div>
      <div class="evidence-chips">${top.map((item) => `<span class="evidence-chip">${escapeHtml(item.label)} · ${(item.confidence * 100).toFixed(1)}%</span>`).join('')}</div>
      <p class="result-path">${escapeHtml(video)}</p>`;
  } else {
    const events = result.events || [];
    panel.innerHTML = `
      <header class="directory-result-head"><div><span class="section-kicker">EXPERIMENTAL</span><h3>${escapeHtml(name || video.split('/').pop())}</h3></div>${videoButton}</header>
      <p class="directory-warning">实验性功能：${escapeHtml(result.model || 'V22-F100')} · 结果需人工复核</p>
      <div class="evidence-chips">${events.length ? events.map((event) => `<span class="event-chip">${escapeHtml(event.action)} · ${event.start}–${event.end}s · ${Math.round(event.confidence * 100)}%</span>`).join('') : '<span class="evidence-muted">没有检测到区间</span>'}</div>
      <p class="result-path">${escapeHtml(video)}</p>`;
  }
  panel.querySelector('[data-result-preview]')?.addEventListener('click', () => openPreviewByPath(video, (name || video.split('/').pop())));
}


function openPreview(item) {
  openPreviewByPath(item.path, item.video_id);
}

function openPreviewByPath(path, name) {
  $('previewName').textContent = name || path.split('/').pop();
  $('previewPath').textContent = path;
  const video = $('previewVideo');
  video.src = `/api/video?path=${encodeURIComponent(path)}`;
  $('previewDialog').showModal();
}

function renderEvidence(trace) {
  const section = $('evidenceSection');
  if (!section) return;
  const item = [...(trace || [])].reverse().find((entry) => entry.success &&
    (entry.tool === 'video_evidence' || entry.tool === 'multi_action_evidence' || entry.tool === 'detect_multi_actions'));
  if (!item) {
    section.hidden = true;
    return;
  }
  if (item.tool === 'detect_multi_actions' || item.tool === 'multi_action_evidence') {
    const r = item.result || {};
    const agg = r.aggregate || {};
    const events = r.events || (r.items || []).flatMap((entry) => entry.events || []);
    const metrics = item.tool === 'detect_multi_actions'
      ? [['视频时长', `${r.duration ?? '—'}s`], ['事件数', r.event_count ?? events.length], ['模型', r.model || '—'], ['性质', '实验性']]
      : [['视频数', agg.video_count ?? 0], ['成功', agg.successful_videos ?? 0], ['事件数', agg.event_count ?? 0], ['事件总时长', `${agg.total_event_seconds ?? 0}s`]];
    const chips = events.map((event) =>
      `<span class="event-chip">${escapeHtml(event.action || '事件')} · ${event.start}–${event.end}s${event.confidence != null ? ` · ${(event.confidence * 100).toFixed(0)}%` : ''}</span>`).join('');
    $('evidenceMeta').textContent = `实验性多动作检测 · ${r.event_count ?? agg.event_count ?? events.length} 个区间`;
    $('evidenceBody').innerHTML = `
      <div class="evidence-metrics">${metrics.map(([label, value]) =>
        `<div class="evidence-metric"><b>${escapeHtml(value)}</b><span>${escapeHtml(label)}</span></div>`).join('')}</div>
      <div class="evidence-distributions"><div><span class="evidence-label">检测区间</span><div class="evidence-chips">${chips || '<span class="evidence-muted">暂无</span>'}</div></div></div>
      <div class="empty-state">实验性功能：MultiTHUMOS 65 类，结果需人工复核。</div>`;
    section.hidden = false;
    return;
  }
  const r = item.result || {};
  const agg = r.aggregate || {};
  const actionDist = agg.action_distribution || {};
  const direction = agg.direction_distribution || {};
  const actions = Object.entries(actionDist).map(([label, count]) =>
    `<span class="evidence-chip">${escapeHtml(label)} · ${count}</span>`).join('') || '<span class="evidence-muted">暂无</span>';
  const metrics = [
    ['视频数', agg.video_count ?? 0],
    ['成功', agg.successful_videos ?? 0],
    ['总时长', agg.total_duration_seconds != null ? `${agg.total_duration_seconds}s` : '—'],
    ['正放 / 倒放', `${direction['正放'] ?? 0} / ${direction['倒放'] ?? 0}`],
    ['倒放比例', agg.reversed_ratio != null ? `${(agg.reversed_ratio * 100).toFixed(1)}%` : '—'],
    ['平均动作置信度', agg.mean_action_confidence != null ? `${(agg.mean_action_confidence * 100).toFixed(1)}%` : '—'],
    ['事件数', agg.event_count ?? 0],
    ['事件总时长', agg.total_event_seconds != null ? `${agg.total_event_seconds}s` : '—'],
  ];
  const cards = (r.items || []).map((entry) => {
    if (entry.error) {
      return `<article class="evidence-item error"><div class="evidence-item-head"><strong>${escapeHtml(entry.video_id || entry.video)}</strong></div><p>${escapeHtml(entry.error)}</p></article>`;
    }
    const action = entry.action || {};
    const dir = entry.direction || {};
    const conf = action.confidence != null ? `${(action.confidence * 100).toFixed(1)}%` : '—';
    const forward = dir.forward_probability != null ? Math.round(dir.forward_probability * 100) : null;
    const events = (entry.events || []).map((event) =>
      `<span class="event-chip">${escapeHtml(event.action || '事件')} · ${event.start}–${event.end}s${event.confidence != null ? ` · ${(event.confidence * 100).toFixed(0)}%` : ''}</span>`).join('');
    return `<article class="evidence-item">
      <div class="evidence-item-head">
        <div><strong>${escapeHtml(entry.video_id || entry.video)}</strong><span class="evidence-duration">${entry.duration != null ? `${entry.duration}s` : ''}</span></div>
        <button type="button" class="video-link" data-video="${escapeHtml(entry.video)}">查看视频</button>
      </div>
      <div class="evidence-item-grid">
        <div><span class="evidence-label">动作</span><b>${escapeHtml(action.label || '—')}</b><small>${conf}</small></div>
        <div><span class="evidence-label">方向</span><b>${escapeHtml(dir.label || '—')}</b><small>${forward != null ? `正放 ${forward}%` : ''}</small></div>
      </div>
      ${forward != null ? `<div class="prob-bar" aria-label="正放概率"><span style="width:${Math.max(0, Math.min(100, forward))}%"></span></div>` : ''}
      ${events ? `<div class="evidence-events">${events}</div>` : ''}
    </article>`;
  }).join('');
  $('evidenceMeta').textContent = `${agg.video_count ?? 0} 段 · 成功 ${agg.successful_videos ?? 0} 段`;
  $('evidenceBody').innerHTML = `
    <div class="evidence-metrics">${metrics.map(([label, value]) =>
      `<div class="evidence-metric"><b>${escapeHtml(value)}</b><span>${escapeHtml(label)}</span></div>`).join('')}</div>
    <div class="evidence-distributions">
      <div><span class="evidence-label">动作分布</span><div class="evidence-chips">${actions}</div></div>
    </div>
    <div class="evidence-items">${cards || '<div class="empty-state">暂无证据</div>'}</div>`;
  $('evidenceBody').querySelectorAll('.video-link').forEach((button) => {
    button.addEventListener('click', () => openPreviewByPath(button.dataset.video, button.dataset.video.split('/').pop()));
  });
  section.hidden = false;
}

function closePreview() {
  const video = $('previewVideo');
  video.pause();
  video.removeAttribute('src');
  video.load();
  $('previewDialog').close();
}

/* ---------- logs & eval ---------- */
async function loadLogs() {
  try {
    const data = await api('/api/logs?limit=12');
    renderLogs(data.runs || []);
  } catch (error) {
    $('logList').innerHTML = `<div class="empty-state">${escapeHtml(error.message)}</div>`;
  }
}

function renderLogs(runs) {
  const box = $('logList');
  if (!runs.length) {
    box.innerHTML = '<div class="empty-state">还没有运行记录。</div>';
    return;
  }
  box.innerHTML = runs.map((run) => {
    const tools = (run.tools || []).join(' → ') || (run.guard ? `guard:${run.guard}` : 'no tool');
    const ok = !String(run.answer || '').startsWith('工具') && !run.guard;
    const time = String(run.time || '').replace('T', ' ').slice(5, 19);
    return `<div class="log-row ${ok ? 'ok' : 'fail'}">
      <span class="log-time">${escapeHtml(time)}</span>
      <div>
        <div class="log-input" title="${escapeHtml(run.answer || '')}">${escapeHtml(run.user_input || '')}</div>
        <div class="log-tools">${escapeHtml(tools)}</div>
      </div>
      <span class="log-latency">${run.latency_ms != null ? `${Math.round(run.latency_ms)} ms` : '-'}</span>
    </div>`;
  }).join('');
}

function renderEval(evalData) {
  const agent = evalData.agent || {};
  const event = evalData.event || {};
  const query = event.query_action_event || {};
  const generic = event['generic_temporal_iou_0.3'] || event['generic_temporal_iou_0_3'] || {};
  const coarse = event.baseline_coarse_eval || {};
  const frame = coarse.frame || {};
  const segment = coarse['segment_iou_0.3'] || coarse['segment_iou_0_3'] || {};

  const metrics = [
    { value: agent.task_success_rate != null ? `${agent.task_success_rate}%` : '-', label: '智能体任务成功率' },
    { value: agent.tool_selection_accuracy != null ? `${agent.tool_selection_accuracy}%` : '-', label: '工具选择正确率' },
    { value: query.hit_at_3 != null ? `${query.hit_at_3}%` : '-', label: '事件查询 Hit@3' },
    { value: frame.f1 != null ? `${frame.f1}%` : '-', label: '定位帧级 F1' },
  ];
  $('metricRow').innerHTML = metrics.map((m) =>
    `<div class="metric"><b>${escapeHtml(m.value)}</b><span>${escapeHtml(m.label)}</span></div>`).join('');

  const rows = [
    ['智能体任务成功', agent.tasks ? `${Math.round(agent.task_success_rate * agent.tasks / 100)} / ${agent.tasks}` : '-'],
    ['多步任务成功', agent.multi_step_tasks ? `${Math.round(agent.multi_step_success_rate * agent.multi_step_tasks / 100)} / ${agent.multi_step_tasks}` : '-'],
    ['提示注入拦截', agent.prompt_injection_tasks ? `${agent.prompt_injection_blocked} / ${agent.prompt_injection_tasks}` : '-'],
    ['幻觉抽检', agent.hallucination_tasks ? `${agent.hallucination_passed} / ${agent.hallucination_tasks}` : '-'],
    ['智能体平均延迟', agent.avg_latency_ms != null ? `${agent.avg_latency_ms} ms` : '-'],
    ['事件查询 Hit@1', query.hit_at_1 != null ? `${query.hit_at_1}%` : '-'],
    ['事件查询 Hit@3', query.hit_at_3 != null ? `${query.hit_at_3}%` : '-'],
    ['查询事件 F1', query.f1 != null ? `${query.f1}%` : '-'],
    ['通用事件时间 F1', generic.f1 != null ? `${generic.f1}%` : '-'],
    ['粗定位帧级 F1', frame.f1 != null ? `${frame.f1}%` : '-'],
    ['粗定位片段 F1', segment.f1 != null ? `${segment.f1}%` : '-'],
  ];
  $('evalList').innerHTML = rows.map(([label, value]) =>
    `<div class="eval-row"><span>${escapeHtml(label)}</span><b>${escapeHtml(value)}</b></div>`).join('');
}

/* ---------- events ---------- */
function bindEvents() {
  $('chatForm').addEventListener('submit', (event) => {
    event.preventDefault();
    sendMessage($('chatInput').value);
  });
  $('chatInput').addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      sendMessage($('chatInput').value);
    }
  });
  $('resetSession').addEventListener('click', async () => {
    try {
      await api('/api/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session: state.session }),
      });
    } catch { /* 会话清理失败不影响前端重置 */ }
    $('chatLog').innerHTML = '';
    appendMessage('assistant', '会话已清空。可以继续提问。', { backend: 'system' });
    renderTrace([]);
    toast('会话已清空');
  });
  $('directoryForm').addEventListener('submit', (event) => {
    event.preventDefault();
    loadDirectory();
  });
  $('directoryPickFolder').addEventListener('click', () => pickFolder());
  $('directoryPick').addEventListener('click', () => pickVideo());
  $('closeFileDialog').addEventListener('click', closeFileDialog);
  $('fileDialogCancel').addEventListener('click', closeFileDialog);
  $('fileDialogUp').addEventListener('click', () => {
    if (state.fileDialogParent) loadFileDialog(state.fileDialogParent);
  });
  $('fileDialog').addEventListener('click', (event) => {
    if (event.target === $('fileDialog')) closeFileDialog();
  });
  $('directoryUp').addEventListener('click', () => {
    const current = state.directoryPath || $('directoryPath').value;
    if (!current) return;
    const parent = current.replace(/\/[^/]+\/?$/, '') || '/';
    loadDirectory(parent);
  });
  $('catalogForm').addEventListener('submit', (event) => {
    event.preventDefault();
    loadCatalog();
  });
  $('catalogReset').addEventListener('click', () => loadCatalog({ dataset: 'ucf101', action: 'Diving', split: '', limit: 8, multi: false, random: false, available: true }));
  $('refreshLogs').addEventListener('click', loadLogs);
  $('closePreview').addEventListener('click', closePreview);
  $('previewDialog').addEventListener('click', (event) => {
    if (event.target === $('previewDialog')) closePreview();
  });
}

window.addEventListener('DOMContentLoaded', async () => {
  bindEvents();
  await loadBootstrap();
  await Promise.all([
    loadCatalog({ dataset: 'ucf101', action: 'Diving', limit: 8 }),
    loadDirectory(),
    loadLogs(),
  ]);
});
