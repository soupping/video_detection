"""VideoSense 本地 Web 入口：静态前端 + 智能体/目录/日志 API。

启动：pixi run web
默认地址：http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import os
import mimetypes
import re
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from agent import Agent, CALL_LOG, RUN_LOG
from video_tools import (ALLOWED_VIDEO_ROOTS, TOOL_SCHEMAS, ToolError, VideoToolbox,
                         _probe_duration, _safe_video_path, catalog, register_video_root,
                         video_catalog_query)

ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / 'web'
LOG_DIR = ROOT / 'logs'

TOOLBOX = VideoToolbox()
AGENTS: dict[str, Agent] = {}
AGENTS_LOCK = threading.Lock()
INFERENCE_LOCK = threading.Lock()
PREVIEW_CACHE = ROOT / 'runs' / 'preview_cache'
PREVIEW_LOCK = threading.Lock()
VIDEO_SUFFIXES = {'.avi', '.mp4', '.mov', '.mkv', '.webm'}
DEFAULT_BROWSE_ROOT = (
    Path('/datasets/期末') if Path('/datasets/期末').is_dir()
    else (ROOT / 'data' if (ROOT / 'data').is_dir() else ROOT)
)


def preview_source(path: Path) -> Path:
    """浏览器不能直接播放 AVI 时，按需转成临时 MP4 预览。"""
    if path.suffix.lower() != '.avi':
        return path
    try:
        PREVIEW_CACHE.mkdir(parents=True, exist_ok=True)
        target = PREVIEW_CACHE / f'{path.stem}-{path.stat().st_mtime_ns}.mp4'
        if target.exists():
            return target
        with PREVIEW_LOCK:
            if not target.exists():
                tmp = target.with_suffix('.tmp.mp4')
                subprocess.run(
                    ['ffmpeg', '-y', '-loglevel', 'error', '-i', str(path),
                     '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-c:v', 'libx264',
                     '-preset', 'veryfast', '-crf', '23', '-pix_fmt', 'yuv420p',
                     '-movflags', '+faststart', '-an', str(tmp)],
                    check=True, timeout=60,
                )
                tmp.replace(target)
        return target
    except Exception:
        return path

EXAMPLES = [
    {
        'label': '动作 + 方向',
        'prompt': '分析 data/UCF-101/Diving/v_Diving_g01_c01.avi 的动作类别和正倒放',
    },
    {
        'label': '长视频事件检索',
        'prompt': '在 data/MultiTHUMOS/videos/video_test_0000004.mp4 中定位 Diving 动作时间段',
    },
    {
        'label': '查随机路径',
        'prompt': 'Diving 的路径是什么？给我一个随机视频路径',
    },
    {
        'label': '多动作筛选',
        'prompt': '查询 MultiTHUMOS 同时包含 Diving 和 CliffDiving 的视频',
    },
    {
        'label': '多动作检测（实验性）',
        'prompt': '对 data/MultiTHUMOS/videos/video_test_0000004.mp4 做多动作检测',
    },
    {
        'label': '批量证据',
        'prompt': '分析 data/UCF-101/Diving/v_Diving_g01_c01.avi 和 runs/agent_demo/reversed_diving.avi 的动作、方向并汇总统计',
    },
]


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return default


def read_jsonl_tail(path: Path, limit: int):
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding='utf-8').splitlines()[-limit:]
    except OSError:
        return []
    result = []
    for line in lines:
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    result.reverse()
    return result


def eval_payload():
    return {
        'agent': read_json(LOG_DIR / 'agent_eval.json', {}),
        'agent_rule': read_json(LOG_DIR / 'agent_eval_rule.json', {}),
        'event': read_json(LOG_DIR / 'event_eval.json', {}),
        'coarse': read_json(LOG_DIR / 'coarse_eval.json', {}),
    }


def gpu_status():
    try:
        import torch
        available = bool(torch.cuda.is_available())
        return {
            'available': available,
            'name': torch.cuda.get_device_name(0) if available else 'CPU fallback',
        }
    except Exception as exc:
        return {'available': False, 'name': f'unavailable: {exc}'}




def _safe_directory(value: str | None) -> Path:
    raw = str(value or '').strip()
    if re.match(r'^[Dd]:[\\/]', raw):
        raw = '/datasets/' + raw[3:].replace('\\', '/')
    path = Path(raw or DEFAULT_BROWSE_ROOT).expanduser()
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    else:
        path = path.resolve()
    if not any(path == root or root in path.parents for root in ALLOWED_VIDEO_ROOTS):
        raise ToolError('目录不在允许范围内')
    if not path.is_dir():
        raise ToolError(f'目录不存在：{path}')
    return path


def _pick_folder(start: str | None = None) -> dict:
    """打开系统文件管理器选择视频根目录，并允许该目录作为本地浏览根。"""
    if not shutil.which('zenity'):
        raise ToolError('系统文件选择器不可用（未找到 zenity）')
    raw = str(start or '').strip()
    candidate = Path(raw).expanduser() if raw else DEFAULT_BROWSE_ROOT
    if not candidate.is_absolute():
        candidate = (ROOT / candidate).resolve()
    else:
        candidate = candidate.resolve()
    if not candidate.is_dir():
        candidate = DEFAULT_BROWSE_ROOT if DEFAULT_BROWSE_ROOT.is_dir() else ROOT
    command = [
        'zenity', '--file-selection', '--directory',
        '--title=选择视频目录',
        f'--filename={candidate}/',
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        raise ToolError('文件夹选择器超时')
    if result.returncode == 1:
        return {'cancelled': True}
    if result.returncode != 0:
        raise ToolError(result.stderr.strip() or '文件夹选择器打开失败')
    selected = result.stdout.strip()
    if not selected:
        return {'cancelled': True}
    folder = register_video_root(selected)
    return {'path': str(folder), 'name': folder.name}


def _pick_video(folder: Path) -> dict:
    """在服务器桌面会话中打开文件选择器，返回选中的视频路径。"""
    if not shutil.which('zenity'):
        raise ToolError('系统文件选择器不可用（未找到 zenity）')
    command = [
        'zenity', '--file-selection', '--title=选择视频',
        f'--filename={folder}/',
        '--file-filter=视频文件 | *.avi *.mp4 *.mov *.mkv *.webm',
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        raise ToolError('文件选择器超时')
    if result.returncode == 1:
        return {'cancelled': True}
    if result.returncode != 0:
        raise ToolError(result.stderr.strip() or '文件选择器打开失败')
    selected = result.stdout.strip()
    if not selected:
        return {'cancelled': True}
    video = _safe_video_path(selected)
    return {'path': str(video), 'name': video.name}


def _scan_videos(path: Path, limit: int = 30, sample: str = 'spread') -> dict:
    """递归扫描目录下的视频；超过上限时均匀抽样，保证不同子目录都有覆盖。"""
    limit = max(1, min(int(limit), 60))
    if sample not in ('spread', 'first'):
        raise ToolError('sample 仅支持 spread / first')
    found = []
    for current, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith('.') and d != '__MACOSX')
        for name in sorted(files):
            if Path(name).suffix.lower() not in VIDEO_SUFFIXES:
                continue
            file = Path(current) / name
            try:
                size = file.stat().st_size
            except OSError:
                size = 0
            found.append({
                'path': str(file), 'name': name, 'size': size,
                'relative': str(file.relative_to(path)),
            })
    total = len(found)
    if total <= limit or sample == 'first' or limit == 1:
        selected = found[:limit]
    else:
        selected = [found[round(i * (total - 1) / (limit - 1))] for i in range(limit)]
    return {
        'root': str(path),
        'videos': selected,
        'total': total,
        'count': len(selected),
        'truncated': total > len(selected),
        'sample': sample,
    }


def _directory_tree(path: Path, depth: int = 3, limit: int = 400) -> dict:
    counter = {'n': 0, 'truncated': False}

    def walk(folder: Path, remaining: int):
        nodes = []
        try:
            children = sorted(folder.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
        except OSError:
            return nodes
        for child in children:
            if child.name.startswith('.') or child.name == '__MACOSX':
                continue
            if counter['n'] >= limit:
                counter['truncated'] = True
                break
            if child.is_dir():
                counter['n'] += 1
                node = {'type': 'dir', 'name': child.name, 'path': str(child), 'children': []}
                if remaining > 1:
                    node['children'] = walk(child, remaining - 1)
                else:
                    node['truncated'] = True
                nodes.append(node)
            elif child.suffix.lower() in VIDEO_SUFFIXES:
                counter['n'] += 1
                try:
                    size = child.stat().st_size
                except OSError:
                    size = 0
                nodes.append({'type': 'video', 'name': child.name, 'path': str(child),
                              'size': size, 'available': True})
        return nodes

    allowed_parent = any(path.parent == root or root in path.parent.parents for root in ALLOWED_VIDEO_ROOTS)
    return {
        'root': str(path),
        'parent': str(path.parent) if allowed_parent else None,
        'nodes': walk(path, max(1, min(int(depth), 6))),
        'count': counter['n'],
        'truncated': counter['truncated'],
    }


def _analyze_video(video: str, mode: str) -> dict:
    path = _safe_video_path(video)
    if mode == 'single':
        action = TOOLBOX.analyze_action(str(path))
        direction = TOOLBOX.analyze_direction(str(path))
        return {'mode': 'single', 'video': str(path), 'duration': _probe_duration(path),
                'action': action, 'direction': direction}
    if mode == 'multi':
        result = TOOLBOX.detect_multi_actions(str(path))
        result['mode'] = 'multi'
        return result
    raise ToolError('mode 仅支持 single / multi')


def models_payload():
    return [
        {'role': '规划模型', 'name': os.environ.get('VIDEO_AGENT_MODEL', 'DeepSeek-V4.1-Flash'),
         'detail': '同济大模型 API；自动模式失败时回退规则规划'},
        {'role': '单动作识别', 'name': 'ResNet-50 + TSM',
         'detail': 'HMDB51 微调 · runs/experts/action-hmdb-20261225-110522/best.pt'},
        {'role': '正倒放', 'name': 'ResNet-50 + TSM',
         'detail': '方向专家 · runs/experts/stage3-20261220-130045/direction-full/best.pt'},
        {'role': '多动作检测', 'name': 'V22-F100',
         'detail': '实验性 · MultiTHUMOS 65 类 · 双路检测', 'experimental': True},
    ]


def bootstrap_payload():
    summaries = catalog()['summaries']
    return {
        'catalog': summaries,
        'eval': eval_payload(),
        'examples': EXAMPLES,
        'models': models_payload(),
        'tools': [{'name': name, 'description': schema['description']}
                  for name, schema in TOOL_SCHEMAS.items()],
        'gpu': gpu_status(),
        'browse_root': str(DEFAULT_BROWSE_ROOT),
        'log_dir': str(LOG_DIR),
    }


def get_agent(session: str, backend: str) -> Agent:
    with AGENTS_LOCK:
        agent = AGENTS.get(session)
        if agent is None:
            agent = Agent(backend=backend, toolbox=TOOLBOX)
            AGENTS[session] = agent
        agent.backend = backend
        return agent


class Handler(BaseHTTPRequestHandler):
    server_version = 'VideoSenseWeb/1.0'

    def log_message(self, fmt, *args):
        return

    def send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path):
        if not path.is_file():
            self.send_json({'error': '文件不存在'}, 404)
            return
        content_type = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
        data = path.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        self.wfile.write(data)

    def send_video(self, path: Path):
        if not path.is_file():
            self.send_json({'error': '视频不存在'}, 404)
            return
        path = preview_source(path)
        content_type = mimetypes.guess_type(path.name)[0] or 'video/mp4'
        size = path.stat().st_size
        range_header = self.headers.get('Range', '')
        match = re.match(r'bytes=(\d+)-(\d*)', range_header)
        if match:
            start = int(match.group(1))
            end = int(match.group(2)) if match.group(2) else size - 1
            end = min(end, size - 1)
            if start > end or start >= size:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{size}')
                self.end_headers()
                return
            length = end - start + 1
            self.send_response(206)
            self.send_header('Content-Type', content_type)
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.send_header('Content-Length', str(length))
            self.end_headers()
            with path.open('rb') as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(1024 * 128, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            return
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(size))
        self.end_headers()
        with path.open('rb') as f:
            while True:
                chunk = f.read(1024 * 128)
                if not chunk:
                    break
                self.wfile.write(chunk)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        try:
            if path in ('/', '/index.html'):
                self.send_file(WEB_ROOT / 'index.html')
                return
            if path in ('/stats', '/stats.html'):
                self.send_response(302)
                self.send_header('Location', '/#batch')
                self.end_headers()
                return
            if path.startswith('/static/'):
                target = (WEB_ROOT / path.removeprefix('/static/')).resolve()
                if not target.is_relative_to(WEB_ROOT.resolve()) or not target.is_file():
                    self.send_json({'error': '静态资源不存在'}, 404)
                    return
                self.send_file(target)
                return
            if path == '/api/health':
                self.send_json({'ok': True, 'gpu': gpu_status(), 'tools': list(TOOL_SCHEMAS)})
                return
            if path == '/api/bootstrap':
                self.send_json(bootstrap_payload())
                return
            if path == '/api/scan_videos':
                raw_path = params.get('path', [None])[0]
                folder = _safe_directory(raw_path)
                limit = int(params.get('limit', ['30'])[0])
                sample = params.get('sample', ['spread'])[0] or 'spread'
                self.send_json(_scan_videos(folder, limit=limit, sample=sample))
                return
            if path == '/api/tree':
                raw_path = params.get('path', [None])[0]
                folder = _safe_directory(raw_path)
                depth = int(params.get('depth', ['3'])[0])
                limit = int(params.get('limit', ['400'])[0])
                self.send_json(_directory_tree(folder, depth=depth, limit=limit))
                return
            if path == '/api/catalog':
                dataset = params.get('dataset', [None])[0] or None
                action = params.get('action', [None])[0] or None
                actions = []
                for value in params.get('actions', []):
                    actions.extend(part.strip() for part in value.split(',') if part.strip())
                split = params.get('split', [None])[0] or None
                query = params.get('query', [None])[0] or None
                limit = int(params.get('limit', ['10'])[0])
                multi = params.get('multi_action', ['false'])[0].lower() == 'true'
                sample = params.get('sample', ['first'])[0] or 'first'
                seed_raw = params.get('seed', [None])[0]
                seed = int(seed_raw) if seed_raw not in (None, '') else None
                available_only = params.get('available_only', ['false'])[0].lower() == 'true'
                result = video_catalog_query(
                    dataset=dataset, action=action, actions=actions or None,
                    split=split, query=query, multi_action=True if multi else None, limit=limit,
                    sample=sample, seed=seed, available_only=available_only,
                )
                self.send_json(result)
                return
            if path == '/api/logs':
                limit = max(1, min(100, int(params.get('limit', ['20'])[0])))
                self.send_json({
                    'runs': read_jsonl_tail(RUN_LOG, limit),
                    'calls': read_jsonl_tail(CALL_LOG, limit),
                })
                return
            if path == '/api/eval':
                self.send_json(eval_payload())
                return
            if path == '/api/video':
                raw = params.get('path', [''])[0]
                video = _safe_video_path(raw)
                if video.suffix.lower() not in ('.mp4', '.webm', '.mov', '.mkv', '.avi'):
                    raise ToolError('不支持的视频格式')
                self.send_video(video)
                return
            self.send_json({'error': 'not found'}, 404)
        except ToolError as exc:
            self.send_json({'error': str(exc)}, 400)
        except Exception as exc:
            self.send_json({'error': f'{type(exc).__name__}: {exc}'}, 500)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path not in ('/api/chat', '/api/reset', '/api/analyze_video', '/api/pick_video', '/api/pick_folder'):
            self.send_json({'error': 'not found'}, 404)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            raw = self.rfile.read(length) if length else b'{}'
            body = json.loads(raw.decode('utf-8') or '{}')
            session = str(body.get('session') or 'default')[:80]
            if parsed.path == '/api/reset':
                with AGENTS_LOCK:
                    AGENTS.pop(session, None)
                self.send_json({'ok': True})
                return
            if parsed.path == '/api/pick_video':
                folder = _safe_directory(body.get('path'))
                self.send_json(_pick_video(folder))
                return
            if parsed.path == '/api/pick_folder':
                self.send_json(_pick_folder(body.get('path')))
                return
            if parsed.path == '/api/analyze_video':
                video = body.get('video')
                mode = body.get('mode', 'single')
                if not isinstance(video, str) or not video.strip():
                    raise ToolError('请选择视频')
                if mode not in ('single', 'multi'):
                    raise ToolError('mode 仅支持 single / multi')
                with INFERENCE_LOCK:
                    result = _analyze_video(video.strip(), mode)
                self.send_json(result)
                return
            message = body.get('message')
            backend = body.get('backend', 'auto')
            if not isinstance(message, str) or not message.strip():
                raise ToolError('请输入问题')
            if len(message) > 4000:
                raise ToolError('问题过长，最多 4000 字符')
            if backend not in ('auto', 'rule', 'llm'):
                raise ToolError('backend 仅支持 auto / rule / llm')
            agent = get_agent(session, backend)
            with INFERENCE_LOCK:
                result = agent.ask(message.strip())
            self.send_json(result)
        except ToolError as exc:
            self.send_json({'error': str(exc)}, 400)
        except Exception as exc:
            self.send_json({'error': f'{type(exc).__name__}: {exc}'}, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f'VideoSense Web: http://{args.host}:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
