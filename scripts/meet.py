#!/usr/bin/env python3
"""Команда `meet` скилла Plus One — мост между сессией Claude Code и локальным слушателем встречи.

  meet up [--title T] [--no-open] [--new]          поднять слушатель, открыть страницу в Chrome, прогреть распознавание
  meet wait [--wait 90]                              ждать событие: вопрос, просьбу вслух, пробел в знании, плановый просмотр, начало и конец
  meet answer N [--src ИСТОЧНИК] [--miss] [--seen] < текст    ответ на событие N на странице, затем ждать следующее;
                                                     на пробел: если после события участники ответили сами — ответ не показан,
                                                     команда печатает их реплики (промолчать — skip, всё равно ответить — --seen)
  meet skip N [--why ПРИЧИНА]                        промолчать на событие N, затем ждать следующее
                                                     (answer и skip с --no-wait — не ждать следующее событие)
  meet note [--src ИСТОЧНИК] < текст                 подсказка на страницу без события
  meet ask ТЕКСТ                                     задать вопрос как со страницы (второй терминал, проверки)
  meet status                                        звук по каналам, распознавание, ожидающие события
  meet transcript [--min 5]                          расшифровка целиком или за последние минуты (подписи с именами)
  meet name 2 "Аня"                                  голосу «Участник 2» имя (или «Рядом 1», «Я»); пустое имя — вернуть номер
  meet state                                         все события и ответы (после сжатия контекста)
  meet final < итог.md                               итог встречи в final.md, сводка вопросов в questions.md
  meet start [--room] | meet stop                    начать или закончить встречу без кнопки
  meet play ФАЙЛ [--speed 1] [--stop 40]             проиграть записанную встречу в поднятый слушатель, реплика за репликой
                                                     в темпе речи, и закончить её через 40 с после последней (0 — не заканчивать);
                                                     пример без настоящей встречи: examples/scenes/
  meet feed ФАЙЛ [--speed 1] [--from N --to M]       то же без темпа речи: реплика приходит в момент своей отметки времени
  meet doctor                                        самопроверка: окружение, модели, порт, браузер
  meet url | meet down
Только стандартная библиотека: работает под системным python3; сервер запускается в окружении с распознаванием.
"""
import argparse, datetime as dt, json, os, pathlib, re, subprocess, sys, time, urllib.error, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
HOME = pathlib.Path(os.environ.get('PLUSONE_HOME', pathlib.Path.home() / 'meetings')).expanduser()
CUR = HOME / '.plusone.json'

def port_range():
    """Порты слушателя: PLUSONE_PORTS=8801-8809 (по умолчанию) или PLUSONE_PORT=N — начать с N."""
    lo, hi = 8801, 8809
    r = os.environ.get('PLUSONE_PORTS', '')
    if re.fullmatch(r'\s*\d+\s*-\s*\d+\s*', r): lo, hi = (int(x) for x in r.split('-'))
    if os.environ.get('PLUSONE_PORT', '').isdigit(): lo = int(os.environ['PLUSONE_PORT']); hi = max(hi, lo)
    return range(lo, hi + 1)


PORTS = port_range()
VENV_PY = ROOT / '.venv' / 'bin' / 'python'
NEED = 'import onnx_asr, onnxruntime, fastapi, uvicorn, numpy'


def env_python():
    """Окружение с распознаванием: <папка скилла>/.venv (ставит scripts/setup.sh); PLUSONE_PY — если хочется своё."""
    for p in [c for c in (os.environ.get('PLUSONE_PY'), str(VENV_PY)) if c]:
        if pathlib.Path(p).exists() and subprocess.run([p, '-c', NEED], capture_output=True, timeout=60).returncode == 0: return p
    sys.exit(f'нет окружения с распознаванием. Поставь одной командой: {ROOT / "scripts" / "setup.sh"}')


def open_cmd(url):
    """Чем открыть страницу: звук вкладки созвона берётся только в Chrome и браузерах на Chromium,
    поэтому сначала найденный такой браузер, иначе браузер по умолчанию с предупреждением. → (команда, предупреждение)"""
    ch = chrome_path()
    if sys.platform == 'darwin':
        if ch: return ['open', '-a', ch, url], ''
        return ['open', url], 'Chrome не найден, страница открыта в браузере по умолчанию: звук вкладки созвона там может не записаться'
    if ch: return [ch, url], ''
    return ['xdg-open', url], 'Chrome или Chromium не найден, страница открыта в браузере по умолчанию: звук вкладки созвона там может не записаться'


def open_url(url):
    cmd, warn = open_cmd(url)
    try: subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, start_new_session=True)
    except FileNotFoundError: warn = f'не открыл страницу ({cmd[0]} не найден) — открой сам: {url}'
    if warn: print(warn, flush=True)


def log_tail(d, n=3):
    try: lines = [l for l in (d / 'server.log').read_text(encoding='utf-8', errors='replace').splitlines() if l.strip()][-n:]
    except Exception: lines = []
    return 'последние строки журнала: ' + ' | '.join(lines) if lines else 'журнал пуст'


def cur():
    if not CUR.exists(): sys.exit('слушатель не запущен: сначала `meet up`')
    return json.loads(CUR.read_text())


def base():
    c = cur(); p = ping(c['port'])
    if p and p.get('dir') != c.get('dir'): sys.exit(f"на порту {c['port']} другой слушатель; запусти `meet up`")
    return f"http://127.0.0.1:{c['port']}"


def call(path, data=None, timeout=30):
    req = urllib.request.Request(base() + path, data=json.dumps(data, ensure_ascii=False).encode() if data is not None else None,
                                 headers={'Content-Type': 'application/json'} if data is not None else {}, method='POST' if data is not None else 'GET')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try: return json.loads(e.read().decode())
        except Exception: sys.exit(f'слушатель ответил {e.code}')
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        sys.exit(f'слушатель не отвечает ({e}); проверь `meet up`')


def ping(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/ping', timeout=1.5) as r:
            j = json.loads(r.read().decode()); return j if j.get('app') == 'plusone' else None
    except Exception: return None


def busy(port):
    import socket
    with socket.socket() as s:
        s.settimeout(0.3); return s.connect_ex(('127.0.0.1', port)) == 0


def stdin_text():
    """Текст из heredoc или файла. Открытый молчащий вход (так бывает у агентов) не ждём."""
    import select
    if sys.stdin is None or sys.stdin.closed or sys.stdin.isatty(): return ''
    try:
        if not select.select([sys.stdin], [], [], 0.3)[0]: return ''
    except Exception: return ''
    return sys.stdin.read()


# ---------- запуск ----------
def cmd_up(a):
    HOME.mkdir(parents=True, exist_ok=True)
    if CUR.exists() and not a.new:
        c = json.loads(CUR.read_text()); p = ping(c['port'])
        if p:
            print(f"слушатель уже работает: http://localhost:{c['port']}\nпапка встречи: {p['dir']}\nсостояние: {p['status']}, распознавание: {'готово' if p['asr'].get('ready') else 'греется'}")
            if not a.no_open: open_url(f"http://localhost:{c['port']}")
            return
    if CUR.exists() and a.new:
        cmd_down(a)
    slug = re.sub(r'[^\w\-]+', '-', (a.title or '').strip().lower(), flags=re.U).strip('-')[:40]
    d = HOME / (dt.datetime.now().strftime('%Y-%m-%d-%H%M') + ('-' + slug if slug else '')); d.mkdir(parents=True, exist_ok=True)
    py = env_python(); port = next((p for p in PORTS if not busy(p)), None)
    if port is None: sys.exit(f'порты {PORTS.start}–{PORTS.stop - 1} заняты; другой диапазон — PLUSONE_PORTS=9100-9110')
    log = open(d / 'server.log', 'a')
    proc = subprocess.Popen([py, str(HERE / 'server.py'), '--dir', str(d), '--port', str(port), '--title', a.title or ''],
                            stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
    for _ in range(150):
        if ping(port): break
        if proc.poll() is not None: sys.exit(f'слушатель не поднялся: {log_tail(d)}\nполный журнал: {d / "server.log"}; проверка — meet doctor')
        time.sleep(0.2)
    else:
        proc.terminate()                                              # не оставлять слушатель висеть на порту
        try: proc.wait(5)
        except subprocess.TimeoutExpired: proc.kill()
        sys.exit(f'слушатель не ответил за 30 с и остановлен. Частая причина — команды агента идут в песочнице без доступа '
                 f'к localhost или к кэшу моделей. {log_tail(d)}\nполный журнал: {d / "server.log"}; проверка — meet doctor')
    CUR.write_text(json.dumps({'port': port, 'pid': proc.pid, 'dir': str(d)}))
    url = f'http://localhost:{port}'
    if not a.no_open: open_url(url)
    ready = False
    for _ in range(int(a.warm * 5)):                                  # прогрев: распознавание готово, пока человек открывает созвон
        p = ping(port)
        if p and (p['asr'].get('ready') or p['asr'].get('error')): ready = p['asr'].get('ready'); break
        time.sleep(0.2)
    print(f'страница встречи: {url}\nпапка встречи: {d}\nраспознавание: ' + ('готово' if ready else 'ещё греется, страница покажет, когда готово'))


# ---------- цикл ----------
KIND = {'ask': 'ВОПРОС', 'call': 'ПРОСЬБА ВСЛУХ', 'gap': 'ПРОБЕЛ', 'review': 'ПЛАНОВЫЙ ПРОСМОТР'}


def fmt_next(r):
    o = []
    for n in r.get('news', []): o.append('=== ВСТРЕЧА НАЧАЛАСЬ ===' if n == 'start' else '=== ВСТРЕЧА ЗАКОНЧЕНА ===' + (f" {r['voices']}" if r.get('voices') else ''))
    for e in r.get('events', []):
        if e['kind'] == 'review':
            o.append(f"#{e['id']} ПЛАНОВЫЙ ПРОСМОТР · {e['c']} · детектор давно молчал, вот новые реплики. Чаще всего здесь нечего добавить: meet skip {e['id']}")
            if e.get('before'): o.append('ДО НИХ:'); o += e['before']
            o.append('НОВЫЕ РЕПЛИКИ:'); o += e.get('lines') or []
            continue
        what = KIND[e['kind']] + (f" ({e['label']})" if e['kind'] == 'gap' else '')
        who = f"{e['spk']}: " if e['spk'] and e['kind'] != 'ask' else (f"{e['spk']}: " if e['kind'] == 'ask' else '')
        q = ' … '.join(e['quotes'][-3:]) if e['kind'] in ('gap', 'call') else e['q']
        o.append(f"#{e['id']} {what} · {e['c']} · {who}«{q}»")
        pv = e.get('prev')
        if pv:
            o.append(f"   по этому моменту ты уже ответил (#{pv['id']}, {pv['ago']} с назад): «{pv['answer']}»"
                     + (f" — тебя спросили о том же, ответ уже на странице: meet skip {e['id']}. Если спрашивают о другом — ответь" if pv.get('call') else
                        " — прозвучала другая цифра: если её нет в прошлом ответе, объясни обе" if 'differ' in (e.get('why') or []) else
                        " — это тот же вопрос: meet skip. Отвечай, только если назвали новую цифру или возразили твоему ответу"))
    if r.get('ctx'):
        o.append('РАСШИФРОВКА (последние реплики):'); o += r['ctx']
    if any(e['kind'] == 'review' for e in r.get('events', [])) and any(e['kind'] != 'review' for e in r.get('events', [])):
        o.append('(просмотр и события выше — один кусок встречи: один ответ на один момент)')
    st = r['status']
    tail = {'ready': '(встреча ещё не началась)', 'live': f"(встреча идёт, {r['c']})", 'done': f"(встреча закончена, {r['c']}; расшифровка: {r['dir']}/transcript.md)"}[st]
    if st == 'live' and r.get('voices'): tail = tail[:-1] + f", {r['voices'].split(' (')[0]})"
    if st == 'live' and not r.get('events') and not r.get('news'): tail += ' — нового нет, жди дальше'
    if st == 'done' and not r.get('final'): tail += ' — напиши итог: meet final'
    if r.get('pending'): tail += ' · без ответа: ' + ' '.join(f'#{i}' for i in r['pending'])
    au = r.get('audio') or {}
    if st == 'live' and au.get('warn'): tail += f" · звук: {au['warn']}"
    o.append(tail)
    if r.get('events'): o.append('→ ответ: meet answer N [--src …] [--miss] <<\'A\' … A · промолчать: meet skip N')
    return '\n'.join(o)


def do_wait(wait):
    r = call(f'/api/next?wait={wait}', timeout=wait + 30); print(fmt_next(r))


def cmd_wait(a): do_wait(a.wait)


def cmd_answer(a):
    text = (stdin_text().strip() or ' '.join(a.text)).strip()
    if not text: sys.exit('пустой ответ: текст — в heredoc или аргументами')
    r = call('/api/answer', {'id': a.id, 'text': text, 'src': a.src, 'miss': a.miss, 'seen': a.seen})
    if r.get('called'):
        print(f"#{a.id}: к этому моменту к тебе обратились напрямую — «{r['called']}». Промолчать нельзя: ответь meet answer {a.id}; не нашёл — с флагом --miss.")
        return
    if r.get('hold'):
        print(f"#{a.id}: ответ НЕ показан — после события прозвучало:\n" + '\n'.join(r['hold']) +
              f"\nЕсли участники уже ответили — meet skip {a.id}. Если ответ всё ещё нужен (ответили неверно, назвали другую цифру) — "
              f"та же команда с флагом --seen.")
        return
    if not r.get('ok'): print(f'#{a.id}: нет такого события')
    elif r.get('state') == 'skipped': print(f'#{a.id}: на пробеле «не нашёл» не показываю — промолчал')
    else:
        n = len(text.split())
        print(f"#{a.id}: ответ на странице ({r.get('sec')} с от события)" + (f"; длинно ({n} слов) — дальше 1–3 короткие фразы" if n > 40 else ''))
    if not a.no_wait: do_wait(a.wait)


def cmd_skip(a):
    r = call('/api/answer', {'id': a.id, 'text': a.why, 'skip': True})
    if r.get('called'):
        print(f"#{a.id}: не промолчал — к этому моменту к тебе обратились напрямую: «{r['called']}». Ответь: meet answer {a.id} (не нашёл — с флагом --miss)")
        return
    print(f'#{a.id}: промолчал' if r.get('ok') else f'#{a.id}: нет такого события')
    if not a.no_wait: do_wait(a.wait)


def cmd_note(a):
    text = (stdin_text().strip() or ' '.join(a.text)).strip()
    if not text: sys.exit('пустая подсказка')
    call('/api/note', {'text': text, 'src': a.src}); print('подсказка на странице')


def cmd_ask(a):
    r = call('/api/ask', {'q': ' '.join(a.text) or stdin_text().strip(), 'by': 'cli'}); print(f"вопрос #{r.get('id')} отдан агенту")


def cmd_status(a):
    s = call('/api/state'); d = call('/api/dump'); au = d['audio']
    lv = ', '.join(f"{k} {v:.3f}" for k, v in (s.get('levels') or {}).items()) or 'звука ещё не было'
    age = ', '.join(f"{k} {v} с назад" for k, v in (au.get('age') or {}).items())
    asr = s['asr']; st = d['stats']; dz = sorted(d.get('diar_secs') or [])
    voices = f"голоса: {asr.get('diar') or 'ещё не готово'}" + (f"; {d['voices']}" if d.get('voices') else '')
    if dz: voices += f"; отпечаток голоса {int(dz[len(dz) // 2] * 1000)} мс на реплику"
    print(f"встреча: {s['status']}, {d['c']}, режим {'созвон' if s['mode'] == 'call' else 'комната'}, реплик {s['nlines']}\n"
          f"распознавание: {'готово, ' + asr['engine'] if asr.get('ready') else asr.get('error') or 'греется'}; очередь {asr.get('queue', 0)}\n"
          f"{voices}\n"
          f"звук: уровни {lv}; последний кусок: {age or '—'}\n"
          f"страница: микрофон {au.get('mic') or '—'}, вкладка {au.get('tab') or '—'}" + (f"; предупреждение: {au['warn']}" if au.get('warn') else '') + '\n'
          f"события: {st['events']} (вопросов {st['asks']}, просьб {st['calls']}, пробелов {st['gaps']}); закрыто {st['closed']}, не нашёл {st['missed']}, промолчал {st['skipped']}\n"
          f"папка: {d['dir']}")


def cmd_transcript(a):
    print(call(f'/api/transcript?minutes={a.min}')['text'] or '(расшифровка пуста)')


def cmd_name(a):
    r = call('/api/name', {'who': a.who, 'name': ' '.join(a.name)})
    if not r.get('ok'): sys.exit(r.get('error') or 'не вышло')
    print(f"«{r['old']}» теперь «{r['name']}»: на странице и в ответах `meet wait` / `meet transcript` — для всей встречи, в transcript.md — с {r['since']}")


def cmd_state(a):
    d = call('/api/dump'); st = d['stats']
    print(f"встреча: {d['status']}, {d['c']}, папка {d['dir']}\nзакрыто {st['closed']} из {st['events']}; не нашёл {st['missed']}; промолчал {st['skipped']}\n")
    for e in d['events']:
        if e['kind'] == 'review' and e['state'] != 'answered': continue
        head = {'ask': 'вопрос', 'call': 'просьба', 'gap': 'пробел', 'note': 'подсказка', 'review': 'просмотр'}[e['kind']]
        print(f"#{e['id']} [{e['c']}] {head} · {e['state']}: «{e['q'][:200]}»" + (f"\n   ответ: {e['answer']}" + (f" ({e['src']})" if e.get('src') else '') if e.get('answer') else ''))


def cmd_final(a):
    text = pathlib.Path(a.file).read_text(encoding='utf-8') if a.file else stdin_text()
    r = call('/api/final', {'md': text})
    if not r.get('ok'): sys.exit('итог не принят: ' + r.get('error', ''))
    print(f"итог: {r['path']}\nсводка вопросов: {pathlib.Path(r['path']).parent / 'questions.md'}")


def cmd_ctl(a):
    print(call('/api/control', {'action': a.cmd, 'mode': 'room' if getattr(a, 'room', False) else 'call'})['status'])


def sec(t):
    if isinstance(t, (int, float)): return float(t)
    p = [int(x) for x in str(t).split(':')]
    return float(p[0] * 60 + p[1]) if len(p) == 2 else float(p[0] * 3600 + p[1] * 60 + p[2])


LINE = re.compile(r'^\[(\d+:\d+(?::\d+)?)\]\s*(?:([^:]{1,80}?):\s+)?(.*)$')


def read_feed(path):
    """jsonl с полями t, s|spk, x — или текст «[чч:мм:сс] Имя: реплика»."""
    rows = []
    for l in pathlib.Path(path).read_text(encoding='utf-8').splitlines():
        l = l.strip()
        if not l: continue
        if l.startswith('{'):
            j = json.loads(l); rows.append({'t': sec(j['t']), 'spk': j.get('spk') or j.get('s') or '', 'x': j['x'], 'src': j.get('src')}); continue
        m = LINE.match(l)
        if m: rows.append({'t': sec(m.group(1)), 'spk': re.sub(r'\s*\([^)]*\)\s*$', '', m.group(2) or '').strip(), 'x': m.group(3)})
    return rows


def cmd_feed(a):
    rows = read_feed(a.file)[a.start:a.to]
    if not rows: sys.exit('в файле нет реплик')
    t0 = rows[0]['t']; w0 = time.time(); base_t = call('/api/state')['elapsed']
    for i, r in enumerate(rows):
        d = (r['t'] - t0) / a.speed - (time.time() - w0)
        if d > 0: time.sleep(d)
        nxt = rows[i + 1]['t'] if i + 1 < len(rows) else r['t'] + 5
        x = call('/api/line', {'spk': r['spk'], 'x': r['x'], 'src': r.get('src'), 't': base_t + (r['t'] - t0) / a.speed, 'd': max(1.0, min(15.0, (nxt - r['t']) / a.speed))})
        if not x.get('ok'): sys.exit('не принято: ' + x.get('error', ''))
    print(f'проиграно реплик: {len(rows)}')


def speak_sec(x, speed=1.0):
    """Сколько звучит реплика: ~2,6 слова в секунду."""
    return round((0.38 * len(x.split()) + 0.4) / speed, 2)


def cmd_play(a):
    """Записанная встреча — в поднятый слушатель, как будто её говорят: реплика приходит, когда договорена, паузы — как в файле."""
    rows = read_feed(a.file)
    if not rows: sys.exit('в файле нет реплик: нужны строки вида «[00:05] Ирина: текст»')
    url = base().replace('127.0.0.1', 'localhost')
    if call('/api/state')['status'] != 'live':
        call('/api/control', {'action': 'start', 'mode': 'call', 'played': True}); time.sleep(1.5)
    print(f'проигрываю {len(rows)} реплик в {url}; ответы агента появятся на странице', flush=True)
    t0 = rows[0]['t']; w0 = time.time()
    for r in rows:
        d = speak_sec(r['x'], a.speed)
        wait = (r['t'] - t0) / a.speed + d - (time.time() - w0)
        if wait > 0: time.sleep(wait)
        st = call('/api/state')
        if st['status'] != 'live': sys.exit('встречу закончили — проигрывание остановлено')
        x = call('/api/line', {'spk': r['spk'], 'x': r['x'], 't': max(0.0, st['elapsed'] - d), 'd': d})
        if not x.get('ok'): sys.exit('не принято: ' + x.get('error', ''))
        print(f"[{x['line']['c'][3:]}] {r['spk'] + ': ' if r['spk'] else ''}{r['x']}", flush=True)
    print(f'проиграно реплик: {len(rows)}', flush=True)
    if a.stop:
        print(f'встреча закончится сама через {a.stop:g} с, агент напишет итог (раньше — meet stop или кнопка «Закончить»)', flush=True)
        end = time.time() + a.stop
        while time.time() < end:
            time.sleep(1)
            if call('/api/state')['status'] != 'live': print('встречу уже закончили'); return
        call('/api/control', {'action': 'stop'}); print('встреча закончена')


def chrome_path():
    """Chrome или другой браузер на Chromium: странице нужен звук вкладки созвона."""
    import shutil
    if sys.platform == 'darwin':
        for app in ('Google Chrome', 'Chromium', 'Microsoft Edge', 'Brave Browser', 'Yandex'):
            for d in ('/Applications', str(pathlib.Path.home() / 'Applications')):
                if pathlib.Path(f'{d}/{app}.app').exists(): return f'{d}/{app}.app'
        return ''
    for b in ('google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser', 'microsoft-edge', 'brave-browser'):
        if shutil.which(b): return shutil.which(b)
    return ''


def cmd_doctor(a):
    """Самопроверка по строке на пункт: ок — или что не так и что сделать."""
    bad = []

    def row(ok, what, fix=''):
        print(f"{'ок ' if ok else 'НЕТ'}  {what}" + ('' if ok or not fix else f'\n     → {fix}'), flush=True)
        if not ok: bad.append(what)

    setup = ROOT / 'scripts' / 'setup.sh'
    row(sys.version_info >= (3, 9), f'python3 для команд: {sys.version.split()[0]}', 'нужен Python 3.9 или новее')
    py = os.environ.get('PLUSONE_PY') or str(VENV_PY); env_ok = False
    if not pathlib.Path(py).exists(): row(False, f'окружение распознавания: нет {py}', f'запусти {setup}')
    else:
        r = subprocess.run([py, '-c', NEED + '; import sys; print(sys.version.split()[0])'], capture_output=True, text=True, timeout=120)
        env_ok = r.returncode == 0
        row(env_ok, f'окружение распознавания: {py}' + (f' (Python {r.stdout.strip()})' if env_ok else ''),
            f'не хватает пакетов ({(r.stderr.strip().splitlines() or ["?"])[-1][:120]}); запусти {setup}')
    giga = os.environ.get('PLUSONE_GIGAAM', 'gigaam-v3-e2e-rnnt')
    if env_ok:
        r = subprocess.run([py, '-c', f"import onnx_asr; onnx_asr.load_model({giga!r}, providers=['CPUExecutionProvider'])"], capture_output=True, text=True,
                           timeout=300, env=dict(os.environ, HF_HUB_OFFLINE='1'))
        row(r.returncode == 0, f'модель распознавания {giga}: ' + ('скачана' if r.returncode == 0 else 'не скачана'), f'запусти {setup} — он скачает её (около 0,9 ГБ)')
    else: row(False, f'модель распознавания {giga}: не проверить без окружения', f'запусти {setup}')
    row((ROOT / 'models' / 'silero_vad.onnx').is_file(), 'нарезка на реплики: models/silero_vad.onnx', 'файл пропал — склонируй репозиторий заново')
    spk = ROOT / 'models' / 'spk' / '3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx'
    sh = env_ok and subprocess.run([py, '-c', 'import sherpa_onnx'], capture_output=True, timeout=60).returncode == 0
    row(spk.is_file() and sh, 'различение голосов: ' + ('готово' if spk.is_file() and sh else 'нет модели' if not spk.is_file() else 'нет пакета sherpa-onnx'),
        f'запусти {setup}; без этого подписи будут «Я» и «Собеседник»')
    free = next((p for p in PORTS if not busy(p)), None)
    row(free is not None, f'порт для страницы: {free}' if free else f'порты {PORTS.start}–{PORTS.stop - 1} заняты', 'задай другой диапазон: PLUSONE_PORTS=9100-9110')
    ch = chrome_path()
    row(bool(ch), f'браузер: {ch}' if ch else 'браузер на Chromium не найден', 'поставь Google Chrome: звук вкладки созвона страница берёт через него')
    try:
        HOME.mkdir(parents=True, exist_ok=True); tf = HOME / '.doctor'; tf.write_text('ok'); tf.unlink(); row(True, f'папка встреч: {HOME}')
    except Exception as e: row(False, f'папка встреч {HOME}: {e}', 'задай другую: PLUSONE_HOME=…')
    if CUR.exists():
        c = json.loads(CUR.read_text())
        if ping(c['port']): print(f"     слушатель уже работает: http://localhost:{c['port']}")
    print('всё готово: скажи агенту «давай начнём встречу»' if not bad else f'не готово: {len(bad)}')
    if bad: sys.exit(1)


def cmd_down(a):
    if CUR.exists():
        c = json.loads(CUR.read_text()); port = c['port']; p = ping(port)
        if p and p.get('dir') == c.get('dir'):            # на порту может работать чужой слушатель (другая папка встреч) — его не трогаем
            try: call('/api/down', {}, timeout=5)
            except SystemExit: pass
        else: port = None
        for _ in range(25):
            if not port or not busy(port): break
            time.sleep(0.2)
        CUR.unlink(missing_ok=True)
    if a.cmd == 'down': print('слушатель остановлен')


def main():
    ap = argparse.ArgumentParser(prog='meet'); sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('up'); p.add_argument('--title', default=''); p.add_argument('--no-open', action='store_true'); p.add_argument('--new', action='store_true')
    p.add_argument('--warm', type=float, default=25); p.set_defaults(f=cmd_up)
    p = sp.add_parser('wait'); p.add_argument('--wait', type=float, default=90); p.set_defaults(f=cmd_wait)
    for name, fn in (('answer', cmd_answer), ('skip', cmd_skip)):
        p = sp.add_parser(name); p.add_argument('id', type=int); p.add_argument('--wait', type=float, default=90); p.add_argument('--no-wait', action='store_true')
        if name == 'answer':
            p.add_argument('text', nargs='*'); p.add_argument('--src', default=''); p.add_argument('--miss', action='store_true'); p.add_argument('--seen', action='store_true')
        else: p.add_argument('--why', default='')
        p.set_defaults(f=fn)
    p = sp.add_parser('note'); p.add_argument('text', nargs='*'); p.add_argument('--src', default=''); p.set_defaults(f=cmd_note)
    p = sp.add_parser('ask'); p.add_argument('text', nargs='*'); p.set_defaults(f=cmd_ask)
    sp.add_parser('status').set_defaults(f=cmd_status)
    p = sp.add_parser('transcript'); p.add_argument('--min', type=float, default=0); p.set_defaults(f=cmd_transcript)
    sp.add_parser('state').set_defaults(f=cmd_state)
    p = sp.add_parser('name'); p.add_argument('who'); p.add_argument('name', nargs='*'); p.set_defaults(f=cmd_name)
    p = sp.add_parser('final'); p.add_argument('file', nargs='?'); p.set_defaults(f=cmd_final)
    p = sp.add_parser('start'); p.add_argument('--room', action='store_true'); p.set_defaults(f=cmd_ctl)
    sp.add_parser('stop').set_defaults(f=cmd_ctl)
    p = sp.add_parser('feed'); p.add_argument('file'); p.add_argument('--speed', type=float, default=1); p.add_argument('--from', dest='start', type=int, default=0)
    p.add_argument('--to', type=int, default=None); p.set_defaults(f=cmd_feed)
    p = sp.add_parser('play'); p.add_argument('file'); p.add_argument('--speed', type=float, default=1)
    p.add_argument('--stop', type=float, default=40, help='закончить встречу через столько секунд после последней реплики (0 — не заканчивать)')
    p.set_defaults(f=cmd_play)
    sp.add_parser('doctor').set_defaults(f=cmd_doctor)
    sp.add_parser('url').set_defaults(f=lambda a: print(base().replace('127.0.0.1', 'localhost')))
    sp.add_parser('down').set_defaults(f=cmd_down)
    a = ap.parse_args(); a.f(a)


if __name__ == '__main__':
    main()
