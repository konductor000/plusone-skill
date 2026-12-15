#!/usr/bin/env python3
"""Локальный слушатель встречи для скилла Plus One.

Браузер шлёт звук двух каналов кусками PCM 16 кГц: «me» — микрофон, «them» — звук вкладки с созвоном.
Сервер режет каждый канал на реплики по паузам (Silero VAD, ONNX), распознаёт их на этом компьютере
(GigaAM v3, запасной — Whisper) и складывает расшифровку. Каждая реплика сразу проходит детектор
пробелов в знании (gaps.py); вопрос со страницы или из терминала, обращение к агенту вслух и пробел
становятся событиями. Сессия Claude Code забирает события командой `meet wait` и отвечает `meet answer`.

Голоса (diar.py): сразу после распознавания реплика получает отпечаток голоса, и внутри
канала голос назначается онлайн. Подписи: вкладка — «Участник N», микрофон на созвоне — «Я», «Рядом N», встреча вживую —
«Участник N». Нет модели или пакета sherpa-onnx — подписи по каналам, причина в состоянии (asr.diar). `meet name` даёт
голосу имя: на странице и в событиях — для всей встречи, в transcript.md — с момента переименования (строка-отметка).
"""
import argparse, collections, datetime as dt, difflib, json, os, pathlib, queue, re, sys, threading, time, wave

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
import uvicorn

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from gaps import Detector, is_answer  # noqa: E402
import diar  # noqa: E402

SR = 16000
WIN = 512                                   # окно VAD: 32 мс
SPEECH_ON, SPEECH_OFF = 0.5, 0.35
END_SIL = float(os.environ.get('PLUSONE_END_SILENCE', '0.6'))   # столько тишины закрывает реплику
PRE_PAD = 0.3
MAX_SEG = float(os.environ.get('PLUSONE_MAX_SEG', '15'))        # длинный монолог режем, чтобы события не ждали
ASR = os.environ.get('PLUSONE_ASR', os.environ.get('MEET_ASR', 'gigaam'))
GIGA = os.environ.get('PLUSONE_GIGAAM', 'gigaam-v3-e2e-rnnt')
WHISPER = os.environ.get('PLUSONE_WHISPER', 'mlx-community/whisper-large-v3-turbo')
THREADS = int(os.environ.get('PLUSONE_ASR_THREADS', '2'))
MERGE = 12.0                                # пробелы ближе 12 с (от конца прошлого) — один момент
FOLLOW = 40.0                               # столько секунд после события та же тема — тот же вопрос: дописывается к нему или идёт с подсказкой «уже ответил»
WEAK = {'unsure', 'open'}
CALL_JOIN = 10.0                            # прямой вопрос через столько секунд после пробела — тот же момент: одно событие, один ответ
REVIEW = float(os.environ.get('PLUSONE_REVIEW_SEC', '60'))   # плановый просмотр: детектор столько секунд никого не будил — агенту новые реплики (0 — выключен)
REVIEW_MAX, REVIEW_BEFORE = 40, 3           # в просмотре: не больше 40 новых реплик и 3 реплики до них
CTX_SEC, CTX_MAX = 75.0, 14                 # кусок расшифровки при событии
BUILD = str(int(time.time()))
WHO = {'me': 'Я', 'them': 'Собеседник', 'room': ''}
DIAR = os.environ.get('PLUSONE_DIAR', '1') != '0'
SPK_NAME = '3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx'


def spk_model():
    """Модель голоса: явный путь или своя копия в models/spk скилла."""
    for p in (os.environ.get('PLUSONE_DIAR_MODEL'), ROOT / 'models' / 'spk' / SPK_NAME):
        if p and pathlib.Path(p).is_file(): return str(p)
    return ''


def plural(n, one, few, many):
    return one if n % 10 == 1 and n % 100 != 11 else few if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else many


JUNK = re.compile(r'субтитр|продолжение следует|dimatorzok|редактор субтитров|спасибо за просмотр', re.I)
FILL = set('а ам ум угу ага м мм ммм хм хмм э эм эээ ну вот так и окей ок оке ладно ясно понял да нет'.split())


def clock(sec):
    sec = max(0, int(sec)); h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f'{h:02d}:{m:02d}:{s:02d}'


def looks_junk(text):
    t = text.strip()
    if len(t) < 2 or JUNK.search(t) or re.search(r'(.)\1{14,}', t): return True
    w = [x.lower().strip('!?.,—-…') for x in t.split()]
    if len(w) >= 6 and collections.Counter(x for x in w if x).most_common(1)[0][1] / len(w) > 0.5: return True
    return False


def filler(text):
    w = [x.lower().strip('!?.,—-…') for x in text.split()]; w = [x for x in w if x]
    return len(w) <= 3 and all(x in FILL for x in w)


# ---------- эхо: собеседник из динамика попадает в микрофон ----------
def _plain(text): return ' '.join(re.sub(r'[^\w\s]', ' ', text.lower().replace('ё', 'е')).split())


def _contained(part, whole):
    return len(part) <= len(whole) and any(whole[i:i + len(part)] == part for i in range(len(whole) - len(part) + 1))


def together(a, b):
    first, second = sorted((a, b), key=lambda l: l['t']); gap = second['t'] - first['t']
    if first.get('d'): return gap <= 0.6 or second['t'] < first['t'] + first['d'] - END_SIL - 0.2
    if gap <= 1.5: return True
    w1, w2 = _plain(first.get('x', '')).split(), _plain(second.get('x', '')).split()
    return len(w2) >= 4 and _contained(w2, w1) and gap < 0.45 * len(w1)


def echo(a, b):
    a, b = _plain(a), _plain(b)
    if not a or not b: return False
    wa, wb = a.split(), b.split(); short, full = sorted((wa, wb), key=len)
    if len(short) >= 4 and _contained(short, full): return True
    if min(len(a), len(b)) < 0.8 * max(len(a), len(b)): return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.85


class Meeting:
    KEYS = ('title', 'status', 'mode', 't0', 't1', 'lines', 'events', 'final_md', 'taken', 'client', 'names', 'played')

    def __init__(self, d, title=''):
        self.dir = pathlib.Path(d); self.dir.mkdir(parents=True, exist_ok=True)
        self.cond = threading.Condition(threading.RLock())
        self.rev = 0; self.title = title; self.status = 'ready'; self.mode = 'call'
        self.t0 = None; self.t1 = None; self.lines = []; self.events = []; self.final_md = ''; self.taken = 0; self.played = False   # встречу проигрывает meet play: звука нет, странице не о чем предупреждать
        self.news = []; self.levels = {}; self.audio_seen = {}; self.client = {}; self.obs_seen = None; self.waiting = False
        self.asr = {'ready': False, 'engine': '', 'queue': 0, 'error': '', 'diar': ''}
        self.names = {}; self.voices = None          # имена голосов от человека (meet name); голоса по каналам — voices.json
        self.det = Detector(); self.audio_busy = None
        self.seen_t = -1.0; self.look_at = None    # до какой реплики агент уже видел расшифровку и когда в последний раз что-то забирал
        self.load()

    def load(self):
        f = self.dir / 'state.json'
        if f.exists():
            s = json.loads(f.read_text(encoding='utf-8'))
            for k in self.KEYS:
                if k in s: setattr(self, k, s[k])
            if self.status == 'live' and not self.t1: pass      # перезапуск посреди встречи: время идёт от прежнего t0

    def save(self):
        s = {k: getattr(self, k) for k in self.KEYS}
        tmp = self.dir / 'state.json.tmp'; tmp.write_text(json.dumps(s, ensure_ascii=False), encoding='utf-8'); tmp.replace(self.dir / 'state.json')

    def bump(self):
        self.rev += 1; self.save(); self.cond.notify_all()

    def elapsed(self):
        if not self.t0: return 0.0
        return (self.t1 or time.time()) - self.t0

    # --- расшифровка ---
    def add_line(self, src, text, t, d=None, spk='', fed=False, voice=None):
        with self.cond:
            if src in ('me', 'them'):
                other = 'them' if src == 'me' else 'me'
                for i in range(len(self.lines) - 1, -1, -1):
                    l = self.lines[i]
                    if t - l['t'] > 25: break
                    if l['src'] == other and together(l, {'t': t, 'd': d, 'x': text}) and echo(text, l['x']):
                        if src == 'me': return None             # эхо собеседника в микрофоне
                        self.unvoice(self.lines[i]); del self.lines[i]; break   # микрофон успел раньше — оставляем копию вкладки
            line = {'t': round(t, 2), 'c': clock(t), 'src': src, 'spk': spk or '', 'x': text, 'at': round(self.elapsed(), 2)}
            if voice is not None and d: self.voice(line, voice, float(d))   # после проверки эха: эхо голосов не заводит
            if d: line['d'] = round(float(d), 2)
            if fed: line['fed'] = True
            k = len(self.lines)
            while k > 0 and self.lines[k - 1]['t'] > line['t']: k -= 1
            self.lines.insert(k, line)
            with (self.dir / 'transcript.md').open('a', encoding='utf-8') as f: f.write(self.fmt(line) + '\n')
            if not filler(text):
                for h in self.det.feed(line): self.hit(h)
            self.bump(); return line

    # --- голоса ---
    def voice(self, line, emb, dur):
        """Номер голоса внутри канала и подпись. Ошибка разбиения не мешает расшифровке: подпись остаётся по каналу."""
        try:
            emb = np.asarray(emb, np.float32)
            if emb.ndim != 1 or not emb.size or not np.isfinite(emb).all() or not emb.any(): return     # битый отпечаток не портит голоса канала
            if self.voices is None: self.voices = diar.MeetingVoices(self.dir)
            vs = self.voices.by_src.setdefault(line['src'], diar.Voices())
            k, _, new = vs.assign(emb, dur); self.voices.save()
            line['v'] = k; line['spk'] = diar.label(line['src'], k, self.mode)
            if new: line['vnew'] = True
        except Exception as e:
            print('голос реплики не определён:', type(e).__name__, e, flush=True)

    def unvoice(self, line):
        """Реплика оказалась эхом и удаляется: голос, который она только что завела, убираем (если после него новых не было)."""
        if not line.get('vnew') or self.voices is None: return
        vs = self.voices.by_src.get(line['src'])
        if vs and len(vs.sums) == line['v'] + 1 and not any(l is not line and l['src'] == line['src'] and l.get('v') == line['v'] for l in self.lines):
            vs.sums.pop(); vs.secs.pop(); self.voices.save()

    def key(self, l):
        if l.get('v') is not None: return f"{l['src']}:{l['v']}"
        return 'spk:' + l['spk'] if l.get('spk') else 'src:' + l.get('src', '')

    def base_who(self, l):
        return l.get('spk') or WHO.get(l.get('src'), '')

    def who(self, l):
        return self.names.get(self.key(l)) or self.base_who(l)

    def ev_who(self, e):
        return self.names.get(e.get('vk') or '') or e.get('spk') or ''

    def voice_list(self):
        """Голоса встречи по первому появлению: [(ключ, подпись, имя или '')]."""
        seen = {}
        for l in self.lines:
            if l.get('v') is not None:
                k = self.key(l)
                if k not in seen: seen[k] = (k, l['spk'], self.names.get(k, ''))
        return list(seen.values())

    def voices_text(self):
        vl = self.voice_list()
        if not vl: return ''
        return f"голосов: {len(vl)} (" + ', '.join(b + (f' = {n}' if n else '') for _, b, n in vl) + ')'

    def rename(self, who, name):
        """«Участник 2 — это Аня»: who — номер («2» = «Участник 2»), подпись («Рядом 1», «Я») или прежнее имя."""
        with self.cond:
            want = (f'Участник {who.strip()}' if who.strip().isdigit() else who.strip()).lower(); cands = {}
            for l in reversed(self.lines): cands.setdefault(self.key(l), (self.base_who(l), self.who(l)))
            hit = [k for k, (b, _) in cands.items() if b.lower() == want] or [k for k, (_, c) in cands.items() if c.lower() == want]
            if not hit:
                known = sorted({c for _, c in cands.values() if c})
                return {'ok': False, 'error': f'нет голоса «{who}»' + (f'; есть: {", ".join(known)}' if known else '; реплик ещё нет')}
            k = hit[0]; old = cands[k][1]; name = name.strip()
            if name: self.names[k] = name
            else: self.names.pop(k, None)
            new = self.names.get(k) or cands[k][0]; now = self.elapsed()
            with (self.dir / 'transcript.md').open('a', encoding='utf-8') as f: f.write(f"[{clock(now)}] (дальше «{old}» подписан как «{new}»)\n")
            self.bump(); return {'ok': True, 'old': old, 'name': new, 'since': clock(now)}

    def fmt(self, l):
        w = self.who(l); return f"[{l['c']}] {(w + ': ') if w else ''}{l['x']}"

    def ctx(self, t_from=None, t_mark=None):
        """Кусок расшифровки к событию: последние ~75 с, не больше 14 реплик; реплики после события — под отметкой."""
        now = self.elapsed(); a = (t_from if t_from is not None else now) - CTX_SEC
        rows = [l for l in self.lines if l['t'] >= a][-CTX_MAX:]; out = []
        for l in rows:
            if t_mark is not None and l['t'] > t_mark and not any(o == '(после события:)' for o in out): out.append('(после события:)')
            out.append(self.fmt(l))
        return out

    # --- события ---
    def hit(self, h):
        """Срабатывание детектора → событие. Один момент — одно событие:
        пробелы ближе MERGE, пока агент их не забрал, — дописываются в одно событие;
        пока агент ищет ответ (событие забрано), новые реплики той же темы (ближе FOLLOW) дописываются к нему же —
        перед показом ответа `meet answer` покажет агенту то, что прозвучало после;
        после ответа новое событие той же темы получает подсказку «по этому ты уже ответил N с назад»."""
        line = h['line']
        end = line['at'] if line.get('fed') or not line.get('d') else line['t'] + max(0.0, line['d'] - END_SIL)   # текстом — от прихода реплики, звуком — от конца речи
        now = self.elapsed(); prev = None
        if h['kind'] == 'call':                         # пробел и следом прямой вопрос о том же — один момент, один ответ
            last = next((e for e in reversed(self.events[-8:]) if e['kind'] in ('gap', 'call')), None)
            if last and last['kind'] == 'gap' and line['t'] - last['end'] < CALL_JOIN:
                if last['state'] in ('new', 'taken'):
                    self.attach(last, h, line, end); last['kind'] = 'call'; last['label'] = 'просьба вслух'; last['called'] = line['x']; return
                if last['state'] == 'answered' and not last.get('miss'):
                    prev = {'id': last['id'], 'ago': round(time.time() - (last.get('answered_ts') or time.time())), 'answer': (last.get('answer') or '').split('\n')[0][:160], 'call': True}
        if h['kind'] == 'gap':
            last = next((e for e in reversed(self.events[-8:]) if e['kind'] in ('gap', 'call')), None)
            if last:
                gap_t = line['t'] - last['end']
                if last['state'] == 'new' and gap_t < MERGE:                                  # агент ещё не забрал — дописываем в тот же момент
                    self.attach(last, h, line, end); return
                if last['state'] == 'taken' and gap_t < FOLLOW:                             # агент уже ищет по этому моменту
                    self.attach(last, h, line, end)
                    if h['why'] == 'differ': last.setdefault('hold_lines', []).append(line['x'])
                    return
                if last['kind'] == 'gap' and gap_t < MERGE and (h['why'] in WEAK or h.get('late')): return   # слабый или запоздалый сигнал того же момента
                cur = line['t']                                 # цепочка той же темы: события ближе FOLLOW друг к другу, назад до ответа агента
                for e in reversed([e for e in self.events if e['kind'] in ('gap', 'call') or (e['kind'] == 'review' and e['state'] == 'answered')]):
                    if cur - e['end'] >= FOLLOW: break
                    if e['state'] == 'answered' and not e.get('miss'):
                        prev = {'id': e['id'], 'ago': round(time.time() - (e.get('answered_ts') or time.time())), 'answer': (e.get('answer') or '').split('\n')[0][:160]}
                        break
                    cur = e['t']
        e = {'id': len(self.events) + 1, 'kind': h['kind'], 'why': h['why'], 'whys': [h['why']], 'label': h['label'], 'q': line['x'],
             'quotes': [line['x']], 'spk': self.base_who(line), 'vk': self.key(line), 't': line['t'], 't_last': line['t'], 'c': line['c'], 'end': round(end, 2), 'made': round(now, 2),
             'made_ts': time.time(), 'lat': round(now - end, 2), 'state': 'new'}
        if prev: e['prev'] = prev
        self.events.append(e); self.log_event(e)
        if h['kind'] == 'call': self.bump()

    def attach(self, e, h, line, end):
        e['quotes'].append(line['x']); e['whys'] = sorted(set(e['whys']) | {h['why']}); e['end'] = round(max(e['end'], end), 2)
        e['t_last'] = max(e.get('t_last', e['t']), line['t']); self.bump()

    def fresh(self, e):
        """Что прозвучало после того, как агент забрал событие, и похоже на ответ участников (или вторую цифру)."""
        since = e.get('taken_at')
        if since is None: return []
        hold = set(e.get('hold_lines') or [])
        return [self.fmt(l) for l in self.lines if l.get('at', 0) > since and
                (l['x'] in hold or (self.key(l) != e.get('vk') and is_answer(l['x'])))]

    def ask(self, q, by='page'):
        with self.cond:
            now = self.elapsed()
            e = {'id': len(self.events) + 1, 'kind': 'ask', 'why': 'ask', 'whys': ['ask'], 'label': 'вопрос', 'q': q, 'quotes': [q], 'spk': 'командой meet ask' if by == 'cli' else 'со страницы',
                 't': round(now, 2), 'c': clock(now), 'end': round(now, 2), 'made': round(now, 2), 'made_ts': time.time(), 'lat': 0.0, 'state': 'new'}
            self.events.append(e); self.log_event(e); self.bump(); return e

    def log_event(self, e):
        with (self.dir / 'events.jsonl').open('a', encoding='utf-8') as f: f.write(json.dumps(e, ensure_ascii=False) + '\n')

    def tick(self):
        with self.cond:
            if self.status != 'live': return
            now = self.elapsed()
            if self.look_at is None: self.look_at = now
            busy = bool(self.audio_busy and self.audio_busy())
            if not busy:                                        # кто-то ещё говорит или речь распознаётся: вопрос, возможно, уже получает ответ
                hs = self.det.tick(now)
                for h in hs: self.hit(h)
                if hs: self.bump()
            late = now - self.look_at >= REVIEW + 20
            # вопрос ещё ждёт ответа участников (детектор держит его Q_WAIT секунд) — просмотр ждёт: иначе агент увидит вопрос без ответа
            due = REVIEW > 0 and now - self.look_at >= REVIEW and ((not busy and not self.det.open) or late)
            if due and not self.pending(): self.review(now)

    def review(self, now):
        """Плановый просмотр: детектор REVIEW секунд никого не будил, а новые реплики были, — отдать их агенту, решит он сам."""
        new = [l for l in self.lines if l['t'] > self.seen_t]
        if not any(not filler(l['x']) for l in new): self.look_at = now; return
        before = [l for l in self.lines if l['t'] <= self.seen_t][-REVIEW_BEFORE:]
        new = new[-REVIEW_MAX:]
        e = {'id': len(self.events) + 1, 'kind': 'review', 'why': 'review', 'whys': ['review'], 'label': 'плановый просмотр', 'q': '', 'quotes': [],
             'spk': '', 't': new[0]['t'], 't_last': new[-1]['t'], 'c': clock(now), 'end': round(now, 2), 'made': round(now, 2), 'made_ts': time.time(),
             'lat': 0.0, 'state': 'new', 'n_new': len(new), 'n_before': len(before)}
        self.events.append(e); self.log_event(e); self.bump()

    def take(self):
        """Что отдать агенту: новости и все новые события с куском расшифровки."""
        with self.cond: return self._take()

    def _take(self):
        out = {}
        if self.news: out['news'] = self.news; self.news = []
        new = [e for e in self.events if e['state'] == 'new']
        if new:
            now = self.elapsed()
            for e in new:
                e['state'] = 'taken'; e['taken_ts'] = time.time(); e['taken_at'] = round(now, 2)
                if e['kind'] in ('gap', 'call') and not e.get('prev'): e['prev'] = self.prev_answer(e)
            out['events'] = [dict(id=e['id'], kind=e['kind'], why=e['whys'], label=e['label'], spk=self.ev_who(e), c=e['c'], q=e['q'], quotes=e['quotes'],
                                  prev=e.get('prev')) for e in new]
            for e, o in zip(new, out['events']):
                if e['kind'] == 'review':
                    o['before'] = [self.fmt(l) for l in self.lines if l['t'] <= self.seen_t][-REVIEW_BEFORE:]
                    o['lines'] = [self.fmt(l) for l in self.lines if l['t'] > self.seen_t][-REVIEW_MAX:]
            heard = [e for e in new if e['kind'] in ('gap', 'call')]
            if heard or any(e['kind'] == 'ask' for e in new):
                out['ctx'] = self.ctx(min(e['t'] for e in heard) if heard else None, max(e.get('t_last', e['t']) for e in heard) if heard else None)
            if self.lines: self.seen_t = max(self.seen_t, max(l['t'] for l in self.lines))
            self.look_at = now
            self.bump()                                                  # страница: карточка «ищу»
        elif out: self.save()
        return out

    def prev_answer(self, e):
        """Ответ агента по тому же моменту, данный уже после того, как событие появилось (пока агент был занят просмотром или другим событием)."""
        for o in reversed(self.events):
            if o is e or o['state'] != 'answered' or o.get('miss') or o['kind'] not in ('gap', 'call', 'review'): continue
            if e['t'] - (o.get('t_last') or o['t']) < FOLLOW and (o.get('answered_ts') or 0) >= e['made_ts'] - FOLLOW:
                return {'id': o['id'], 'ago': round(time.time() - o['answered_ts']), 'answer': (o.get('answer') or '').split('\n')[0][:160]}
        return None

    def answer(self, eid, text, src='', miss=False, skip=False, seen=False):
        """Ответ на событие. Пробел: «не нашёл» не показывается (промолчать); если после того, как агент забрал событие,
        участники ответили сами или назвали вторую цифру, ответ не показывается, а возвращается `hold` с этими репликами —
        агент решает: промолчать или повторить с seen=True."""
        with self.cond:
            for e in self.events:
                if e['id'] == eid:
                    if skip and e.get('called') and not e.get('held') and not e.get('call_told'):     # к пробелу следом обратились напрямую — промолчать нельзя
                        e['call_told'] = True; self.save(); return {**e, 'called_hold': e['called']}
                    if e['kind'] in ('gap', 'review') and not skip:
                        if miss: skip = True; e['miss_dropped'] = True
                        elif not seen:
                            fr = self.fresh(e)
                            if fr:
                                e['held'] = e.get('held', 0) + 1; self.log_event({'id': eid, 'state': 'held', 'fresh': fr}); self.save()
                                return {**e, 'hold': fr}
                    if e['kind'] == 'call' and e.get('called') and miss and not e.get('held'):
                        fr = self.fresh(e)                       # к пробелу обратились напрямую, а люди тем временем ответили сами — показать агенту
                        if fr and not seen:
                            e['held'] = e.get('held', 0) + 1; self.save(); return {**e, 'hold': fr}
                    if skip and e['kind'] == 'call' and (e.get('prev') or {}).get('call'): e['dup'] = True     # прямой вопрос о том, на что уже ответил
                    e['state'] = 'skipped' if skip else 'answered'; e['answer'] = text.strip(); e['src'] = src.strip(); e['miss'] = bool(miss)
                    e['answered_ts'] = time.time(); e['sec'] = round(e['answered_ts'] - e['made_ts'], 1)
                    self.log_event({'id': eid, 'state': e['state'], 'answer': e['answer'], 'src': e['src'], 'miss': e['miss'], 'sec': e['sec']})
                    self.bump(); return e
        return None

    def note(self, text, src=''):
        """Подсказка агента без события (сам заметил)."""
        with self.cond:
            now = self.elapsed()
            e = {'id': len(self.events) + 1, 'kind': 'note', 'why': 'note', 'whys': ['note'], 'label': 'подсказка', 'q': '', 'quotes': [], 'spk': '', 't': round(now, 2), 'c': clock(now),
                 'end': round(now, 2), 'made': round(now, 2), 'made_ts': time.time(), 'lat': 0.0, 'state': 'answered', 'answer': text.strip(), 'src': src.strip(), 'miss': False,
                 'answered_ts': time.time(), 'sec': 0.0}
            self.events.append(e); self.log_event(e); self.bump(); return e

    def pending(self):
        return [e['id'] for e in self.events if e['state'] in ('new', 'taken')]

    def stats(self):
        ev = [e for e in self.events if (e['kind'] in ('ask', 'call', 'gap') and not e.get('dup')) or (e['kind'] == 'review' and e['state'] == 'answered')]
        ans = [e for e in ev if e['state'] == 'answered']
        closed = [e for e in ans if not e.get('miss')]
        secs = sorted(e['sec'] for e in ans if e.get('sec') is not None)
        lats = sorted(e['lat'] for e in ev if e['kind'] in ('call', 'gap'))
        med = lambda s: s[len(s) // 2] if s else None
        return {'events': len(ev), 'asks': sum(e['kind'] == 'ask' for e in ev), 'calls': sum(e['kind'] == 'call' for e in ev), 'gaps': sum(e['kind'] in ('gap', 'review') for e in ev),
                'reviews': sum(e['kind'] == 'review' for e in self.events), 'reviews_answered': sum(e['kind'] == 'review' and e['state'] == 'answered' for e in self.events),
                'answered': len(ans), 'closed': len(closed), 'missed': len(ans) - len(closed), 'skipped': sum(e['state'] == 'skipped' for e in ev),
                'notes': sum(e['kind'] == 'note' for e in self.events), 'answer_sec_median': med(secs), 'detect_sec_median': med(lats), 'detect_sec_max': lats[-1] if lats else None}

    def write_questions(self):
        """questions.md — все события и ответы: опора для итога и метрика «сколько вопросов закрыто»."""
        s = self.stats(); o = [f"# Вопросы встречи · {self.title or self.dir.name}", '',
                              f"Закрыто на встрече: {s['closed']}. Не нашёл: {s['missed']}. Без ответа: {len(self.pending())}. Пробелов, где агент промолчал: {s['skipped']}.", '']
        vt = self.voices_text()
        if vt: o.insert(-1, 'Г' + vt[1:] + '. Номер голоса — порядок, в котором он впервые прозвучал, а не имя.')
        for e in self.events:
            if e.get('dup') or (e['kind'] == 'review' and e['state'] != 'answered'): continue      # молчание по просмотру и повтор вопроса следа не оставляют
            if e['kind'] in ('note', 'review'):
                o.append(f"- [{e['c']}] подсказка: {e['answer']}" + (f" ({e['src']})" if e.get('src') else '')); continue
            head = {'ask': 'вопрос', 'call': 'просьба вслух', 'gap': 'пробел · ' + ', '.join(e['whys'])}[e['kind']]
            st = {'answered': ('не нашёл' if e.get('miss') else 'закрыт') + f", {e.get('sec')} с", 'skipped': 'промолчал', 'new': 'без ответа', 'taken': 'без ответа'}[e['state']]
            who = self.ev_who(e) if e['kind'] != 'ask' else ''
            o.append(f"- [{e['c']}] {head}: {(who + ': ') if who else ''}«{e['q'][:300]}» — {st}")
            if e.get('answer'): o.append(f"  ответ: {e['answer']}" + (f" ({e['src']})" if e.get('src') else ''))
        (self.dir / 'questions.md').write_text('\n'.join(o) + '\n', encoding='utf-8')

    def view(self, full=True):
        now = time.time()
        base = {'rev': self.rev, 'status': self.status, 'mode': self.mode, 'elapsed': round(self.elapsed(), 1), 'levels': self.levels, 'asr': self.asr,
                'age': {k: round(now - v, 1) for k, v in self.audio_seen.items()}, 'obs_age': round(now - self.obs_seen, 1) if self.obs_seen else None,
                'waiting': self.waiting, 'build': BUILD, 'nlines': len(self.lines), 'voices': len(self.voice_list()), 'played': self.played}
        if not full: return base
        feed = [{**{k: e.get(k) for k in ('id', 'kind', 'label', 'whys', 'q', 'c', 'state', 'answer', 'src', 'miss', 'sec')}, 'spk': self.ev_who(e)}
                for e in self.events if not e.get('dup') and (e['kind'] not in ('gap', 'review') or e['state'] in ('answered', 'taken', 'new'))]
        order = {k: i for i, (k, _, _) in enumerate(self.voice_list())}     # цвет подписи — по порядку появления голоса
        base.update(full=True, title=self.title, lines=[{'c': l['c'], 'who': self.who(l), 'src': l['src'], 'x': l['x'], 'v': order.get(self.key(l)),
                                                         'me': self.base_who(l) == 'Я'} for l in self.lines[-200:]],
                    feed=feed[-60:], final=bool(self.final_md), dir=str(self.dir), stats=self.stats())
        return base


# ---------- звук ----------
def ort_options():
    import onnxruntime as rt
    o = rt.SessionOptions(); o.intra_op_num_threads = THREADS; o.inter_op_num_threads = 1
    o.add_session_config_entry('session.intra_op.allow_spinning', '0'); o.add_session_config_entry('session.inter_op.allow_spinning', '0')
    return o


class OnnxVAD:
    """Потоковый Silero без torch; своё состояние у каждого канала."""
    def __init__(self):
        import onnxruntime as rt
        self.s = rt.InferenceSession(str(ROOT / 'models' / 'silero_vad.onnx'), providers=['CPUExecutionProvider'], sess_options=ort_options()); self.reset_states()

    def reset_states(self):
        self.state = np.zeros((2, 1, 128), np.float32); self.context = np.zeros((1, 64), np.float32)

    def __call__(self, x):
        x = np.concatenate((self.context, x.reshape(1, -1)), axis=1)
        out, self.state = self.s.run(None, {'input': x, 'state': self.state, 'sr': np.array(SR, dtype=np.int64)})
        self.context = x[:, -64:]; return float(out.item())


class Segmenter:
    def __init__(self, src, out):
        self.src = src; self.out = out; self.vad = OnnxVAD(); self.lock = threading.Lock(); self.reset(0.0)

    def reset(self, base):
        self.buf = np.zeros(0, np.float32); self.pre = collections.deque(maxlen=int(PRE_PAD * SR / WIN)); self.seg = []
        self.in_speech = False; self.sil = 0; self.n = 0; self.seg_n = 0; self.base = base; self.vad.reset_states()

    def feed(self, x):
        with self.lock:
            self.buf = np.concatenate([self.buf, x]); end_sil = max(1, int(END_SIL * SR / WIN))
            while len(self.buf) >= WIN:
                w = self.buf[:WIN]; self.buf = self.buf[WIN:]; self.n += WIN; p = self.vad(w)
                if self.in_speech:
                    self.seg.append(w)
                    if p < SPEECH_OFF:
                        self.sil += 1
                        if self.sil >= end_sil: self.in_speech = False; self.flush()
                    else: self.sil = 0
                    if self.in_speech and len(self.seg) * WIN > MAX_SEG * SR: self.flush(); self.seg_n = self.n
                elif p >= SPEECH_ON:
                    self.in_speech = True; self.sil = 0; self.seg = list(self.pre) + [w]; self.pre.clear(); self.seg_n = self.n - len(self.seg) * WIN
                else: self.pre.append(w)

    def flush(self):
        if not self.seg: return
        audio = np.concatenate(self.seg); self.seg = []
        if len(audio) >= SR * 0.4: self.out(self.src, audio, self.base + self.seg_n / SR)

    def finish(self):
        with self.lock: self.in_speech = False; self.flush()


class Audio:
    def __init__(self, M):
        self.M = M; self.q = queue.Queue(); self.segs = {}; self.wavs = {}; self.lock = threading.RLock(); self.asr_secs = []; self.working = 0
        self.emb = None; self.diar_secs = []
        M.audio_busy = lambda: bool(self.q.qsize() or self.working or any(s.in_speech for s in self.segs.values()))
        threading.Thread(target=self.loop, daemon=True).start()

    def put(self, src, audio, t):
        peak = float(np.abs(audio).max()) if len(audio) else 0.0
        if 0.002 < peak < 0.3: audio = audio * min(30.0, 0.5 / peak)   # тихий созвон: подтягиваем громкость реплики перед распознаванием
        self.q.put((src, audio, t, time.time())); self.M.asr['queue'] = self.q.qsize()

    def loop(self):
        M = self.M; tr = None
        if os.environ.get('PLUSONE_NO_ASR'): M.asr.update(error='распознавание выключено (PLUSONE_NO_ASR)'); return
        if ASR != 'whisper':
            try:
                import onnx_asr
                giga = onnx_asr.load_model(GIGA, providers=['CPUExecutionProvider'], sess_options=ort_options())
                def tr(a): return str(giga.recognize(a, sample_rate=SR) or '').strip()
                tr(np.zeros(SR, np.float32)); M.asr.update(ready=True, engine=GIGA)
            except Exception as e:
                tr = None; print(f'{GIGA} не поднялась ({type(e).__name__}: {e}) — беру Whisper', flush=True)
        if tr is None:
            try:
                import mlx_whisper
                def tr(a):
                    r = mlx_whisper.transcribe(a, path_or_hf_repo=WHISPER, language='ru', condition_on_previous_text=False, no_speech_threshold=0.6,
                                               compression_ratio_threshold=2.2, temperature=0.0)
                    return (r.get('text') or '').strip()
                tr(np.zeros(SR, np.float32)); M.asr.update(ready=True, engine=WHISPER.split('/')[-1])
            except Exception as e:
                M.asr.update(error=f'{type(e).__name__}: {e}'); print('распознавание не поднялось:', e, flush=True); return
        self.diar_up()
        with M.cond: M.bump()
        print('распознавание готово:', M.asr['engine'], flush=True)
        while True:
            src, audio, t, put_at = self.q.get(); M.asr['queue'] = self.q.qsize(); t0 = time.time(); self.working = 1
            try: text = tr(audio)
            except Exception as e: self.working = 0; print('ошибка распознавания:', e, flush=True); continue
            took = time.time() - t0; self.asr_secs.append(round(took, 3))
            if looks_junk(text): self.working = 0; continue
            voice = self.voiceprint(audio)                  # отпечаток голоса — сразу после распознавания, до записи реплики
            print(f'[{clock(t)}] {src} {len(audio) / SR:.1f}с → {took:.2f}с (ждал {t0 - put_at:.2f}с): {text[:90]}', flush=True)
            M.add_line(src, text, t, d=len(audio) / SR, voice=voice); self.working = 0

    def diar_up(self):
        """Модель голосов — заранее, чтобы первая реплика её не ждала. Не поднялась — подписи по каналам, причина в asr.diar."""
        M = self.M
        if not DIAR: M.asr['diar'] = 'выключено (PLUSONE_DIAR=0)'; return
        path = spk_model()
        if not path: M.asr['diar'] = f'выключено: нет модели голоса {SPK_NAME} (models/spk скилла или PLUSONE_DIAR_MODEL)'; return
        try: import sherpa_onnx  # noqa: F401
        except Exception: M.asr['diar'] = 'выключено: нет пакета sherpa-onnx в окружении слушателя (scripts/setup.sh)'; return
        e = diar.Embedder(path=path, threads=int(os.environ.get('PLUSONE_DIAR_THREADS', '1')))
        if e.load() is None: M.asr['diar'] = 'выключено: ' + e.error; return
        self.emb = e; M.asr['diar'] = 'готово'

    def voiceprint(self, audio):
        if self.emb is None: return None
        t0 = time.time()
        try: v = self.emb(audio)
        except Exception as e: print('отпечаток голоса не снят:', type(e).__name__, flush=True); return None
        self.diar_secs.append(round(time.time() - t0, 4)); return v

    def seg(self, src):
        with self.lock:
            if src not in self.segs:
                self.segs[src] = Segmenter(src, self.put); self.segs[src].reset(max(0.0, self.M.elapsed()))
            return self.segs[src]

    def feed(self, src, raw):
        M = self.M
        if M.status != 'live': return False
        raw = raw[:len(raw) // 2 * 2]; x = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
        if not len(x): return True
        s = self.seg(src)
        with self.lock:
            if src not in self.wavs:
                p = M.dir / f'audio-{src}.wav'
                if p.exists(): p = M.dir / f'audio-{src}-{int(time.time())}.wav'
                w = wave.open(str(p), 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); self.wavs[src] = w
            self.wavs[src].writeframes(raw)
        M.levels[src] = round(float(np.sqrt(np.mean(x * x))), 4); M.audio_seen[src] = time.time()
        drift = M.elapsed() - len(x) / SR - (s.base + s.n / SR)     # перезагрузка страницы или обрыв — подтягиваем время
        if drift > 2.0 and not s.in_speech: s.base += drift
        s.feed(x); return True

    def start(self):
        for s in self.segs.values(): s.reset(self.M.elapsed())

    def stop(self):
        for s in self.segs.values(): s.finish()
        with self.lock:
            for w in self.wavs.values():
                try: w.close()
                except Exception: pass
            self.wavs = {}

    def drain(self, timeout=30):
        end = time.time() + timeout
        while time.time() < end and self.q.qsize(): time.sleep(0.2)
        time.sleep(0.5)


# ---------- HTTP ----------
def build(M):
    app = FastAPI(); A = Audio(M); web = ROOT / 'web'

    def ticker():
        while True:
            time.sleep(1.0)
            try: M.tick()
            except Exception as e: print('tick:', e, flush=True)
    threading.Thread(target=ticker, daemon=True).start()

    def page(name, kind): return FileResponse(web / name, media_type=kind, headers={'Cache-Control': 'no-store'})

    @app.get('/')
    def index(): return page('index.html', 'text/html; charset=utf-8')

    @app.get('/app.js')
    def js(): return page('app.js', 'application/javascript; charset=utf-8')

    @app.get('/app.css')
    def css(): return page('app.css', 'text/css; charset=utf-8')

    @app.get('/logo.svg')
    def logo(): return page('logo.svg', 'image/svg+xml')

    @app.get('/fonts/{name}')
    def font(name: str):
        p = web / 'fonts' / pathlib.Path(name).name
        if p.suffix != '.woff2' or not p.is_file(): return JSONResponse({'ok': False}, status_code=404)
        return FileResponse(p, media_type='font/woff2')

    @app.get('/test/{name}')
    def testfile(name: str):
        d = os.environ.get('PLUSONE_TEST_DIR')                       # только для проверок: записи для подставного микрофона
        p = pathlib.Path(d or '/nonexistent') / pathlib.Path(name).name
        if not d or not p.is_file(): return JSONResponse({'ok': False}, status_code=404)
        return FileResponse(p)

    @app.get('/api/ping')
    def ping(): return {'ok': True, 'dir': str(M.dir), 'status': M.status, 'pid': os.getpid(), 'asr': M.asr, 'app': 'plusone'}

    @app.get('/api/state')
    def state(rev: int = -1):
        with M.cond: return M.view(full=rev != M.rev)

    @app.post('/api/control')
    async def control(req: Request):
        b = await req.json(); act = b.get('action')
        with M.cond:
            if act == 'start' and M.status != 'live':
                if M.status == 'done' and M.t0 and M.t1: M.t0 = time.time() - (M.t1 - M.t0); M.t1 = None
                else: M.t0 = time.time(); M.t1 = None
                M.mode = 'room' if b.get('mode') == 'room' else 'call'; M.played = bool(b.get('played')); M.status = 'live'; A.start(); M.news.append('start'); M.bump()
            elif act == 'stop' and M.status == 'live':
                A.stop(); M.t1 = time.time(); M.status = 'done'
                threading.Thread(target=finish, daemon=True).start()
            elif act == 'mode':
                M.mode = 'room' if b.get('mode') == 'room' else 'call'; M.bump()
        return {'ok': True, 'status': M.status}

    def finish():
        A.drain(); time.sleep(0.3)
        with M.cond:
            for h in M.det.tick(M.elapsed() + 60): M.hit(h)
            M.news.append('stop'); M.write_questions(); M.bump()

    @app.post('/api/audio')
    async def audio(req: Request, src: str = 'me'):
        raw = await req.body()
        return {'ok': A.feed('them' if src == 'them' else 'me', raw)}

    @app.post('/api/line')
    async def line(req: Request):
        """Реплика текстом — для показа и проверок без звука. s/spk — подпись говорящего."""
        b = await req.json()
        if M.status != 'live': return JSONResponse({'ok': False, 'error': 'встреча не идёт'}, status_code=409)
        x = str(b.get('x') or '').strip()
        if not x: return JSONResponse({'ok': False, 'error': 'пустая реплика'}, status_code=400)
        t = float(b['t']) if b.get('t') is not None else M.elapsed()
        l = M.add_line(b.get('src') if b.get('src') in ('me', 'them') else 'room', x, t, d=b.get('d'), spk=str(b.get('spk') or b.get('s') or ''), fed=True)
        return {'ok': True, 'line': l}

    @app.post('/api/client')
    async def client(req: Request):
        b = await req.json()
        with M.cond:
            M.client = {k: b.get(k) for k in ('mic', 'tab', 'tab_label', 'warn', 'mic_label')}; M.client['at'] = time.time()
        return {'ok': True}

    @app.post('/api/ask')
    async def ask(req: Request):
        b = await req.json(); q = str(b.get('q') or '').strip()
        if not q: return JSONResponse({'ok': False}, status_code=400)
        return {'ok': True, 'id': M.ask(q[:2000], by=b.get('by') or 'page')['id']}

    @app.get('/api/next')
    def nxt(wait: float = 90):
        end = time.time() + max(0.0, min(wait, 600))
        with M.cond:
            M.waiting = True
            try:
                while True:
                    M.obs_seen = time.time(); out = M.take()
                    if out or time.time() >= end: break
                    M.cond.wait(min(1.0, max(0.05, end - time.time())))
            finally:
                M.waiting = False; M.obs_seen = time.time()
            out.update(status=M.status, c=clock(M.elapsed()), dir=str(M.dir), pending=M.pending(), audio=audio_state(), final=bool(M.final_md), voices=M.voices_text())
            return out

    def audio_state():
        now = time.time(); c = M.client or {}
        return {'mode': M.mode, 'mic': c.get('mic'), 'tab': c.get('tab'), 'warn': c.get('warn') or '',
                'age': {k: round(now - v, 1) for k, v in M.audio_seen.items()}, 'client_age': round(now - c['at'], 1) if c.get('at') else None}

    @app.post('/api/answer')
    async def answer(req: Request):
        b = await req.json()
        e = M.answer(int(b.get('id') or 0), str(b.get('text') or ''), str(b.get('src') or ''), bool(b.get('miss')), bool(b.get('skip')), bool(b.get('seen')))
        if e and e.get('hold'): return {'ok': False, 'hold': e['hold']}
        if e and e.get('called_hold'): return {'ok': False, 'called': e['called_hold']}
        return {'ok': bool(e), 'sec': e and e.get('sec'), 'state': e and e['state']}

    @app.post('/api/note')
    async def note(req: Request):
        b = await req.json(); t = str(b.get('text') or '').strip()
        if not t: return JSONResponse({'ok': False}, status_code=400)
        return {'ok': True, 'id': M.note(t, str(b.get('src') or ''))['id']}

    @app.get('/api/dump')
    def dump():
        with M.cond: return {'status': M.status, 'c': clock(M.elapsed()), 'dir': str(M.dir), 'title': M.title, 'events': M.events, 'stats': M.stats(),
                             'nlines': len(M.lines), 'asr_secs': A.asr_secs[-500:], 'diar_secs': A.diar_secs[-500:], 'audio': audio_state(),
                             'diar': M.asr.get('diar', ''), 'voices': M.voices_text(), 't0': M.t0}

    @app.get('/api/transcript')
    def transcript(minutes: float = 0):
        with M.cond:
            a = M.elapsed() - minutes * 60 if minutes else -1
            return {'text': '\n'.join(M.fmt(l) for l in M.lines if l['t'] >= a)}

    @app.post('/api/final')
    async def final(req: Request):
        b = await req.json(); md = str(b.get('md') or '').strip()
        if not md: return JSONResponse({'ok': False, 'error': 'пустой итог'}, status_code=400)
        with M.cond:
            M.final_md = md; (M.dir / 'final.md').write_text(md + '\n', encoding='utf-8'); M.write_questions(); M.bump()
        return {'ok': True, 'path': str(M.dir / 'final.md')}

    @app.post('/api/name')
    async def name(req: Request):
        b = await req.json(); r = M.rename(str(b.get('who') or ''), str(b.get('name') or ''))
        return r if r['ok'] else JSONResponse(r, status_code=404)

    @app.get('/api/final')
    def final_get(): return {'md': M.final_md}

    @app.post('/api/down')
    def down():
        A.stop(); M.save(); threading.Timer(0.3, lambda: os._exit(0)).start(); return {'ok': True}

    return app


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dir', required=True); ap.add_argument('--port', type=int, default=8801); ap.add_argument('--title', default='')
    a = ap.parse_args(); M = Meeting(a.dir, a.title)
    print(f'встреча: {M.dir} · http://localhost:{a.port}', flush=True)
    uvicorn.run(build(M), host='127.0.0.1', port=a.port, log_level='warning')


if __name__ == '__main__':
    main()
