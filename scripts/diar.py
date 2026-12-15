"""Разбиение по голосам на лету: кто говорит внутри одного канала.

Каждая реплика после распознавания получает голосовой отпечаток (ONNX-модель через sherpa-onnx, на этом
компьютере). Внутри канала отпечатки складываются в «голоса» по порядку реплик, без ожидания конца встречи:

- реплика похожа на известный голос (косинус ≥ THRESHOLD) — это он; его средний отпечаток уточняется;
- не похожа (косинус < THRESHOLD − MARGIN) и длится не меньше MIN_NEW секунд — заводится новый голос сразу, без ожидания;
- короткая («угу», «да») и сомнительная (в зазоре MARGIN) новый голос не заводят: берут ближайший известный
  и его отпечаток не трогают.

Параметры подобраны замером: CAM++ 3D-Speaker zh-en, порог 0,5, зазор 0,05, новый голос — от 2,5 с.

Метки уже показанных реплик не меняются: голоса не сливаются задним числом.
Подписи: вкладка созвона — «Участник 1», «Участник 2»…; микрофон — первый голос «Я», следующие «Рядом 1», «Рядом 2»…;
встреча в комнате (один микрофон на всех) — «Участник N». Без модели или при ошибке — всё как раньше.
"""
import json
import os
import pathlib
import threading

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
ENABLED = os.environ.get('MEET_DIAR', '0') == '1'
MODEL = os.environ.get('MEET_DIAR_MODEL', str(ROOT / 'models' / 'spk' / '3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx'))
THRESHOLD = float(os.environ.get('MEET_DIAR_THRESHOLD', '0.5'))
MARGIN = 0.05                                                    # зазор под порогом: там — ближайший голос, но не новый
MIN_NEW = float(os.environ.get('MEET_DIAR_MIN_NEW', '2.5'))      # секунд: короче — новый голос не заводится
MIN_UPDATE = 1.0                                                 # секунд: короче — средний отпечаток не трогаем
MAX_VOICES = 12                                                  # больше голосов в одном канале не заводим
SR = 16000
PROMPT = '''\n\nВ репликах голоса различаются автоматически. «Участник 1», «Участник 2»… — разные голоса со стороны созвона (на очной встрече — все голоса комнаты); «Я» — человек, с которым ты работаешь; «Рядом 1», «Рядом 2»… — другие голоса у его микрофона. Номер — порядок, в котором голос впервые прозвучал, а не имя; короткие реплики и реплики двух людей подряд бывают подписаны не тем номером. Имена узнавай из самих реплик.'''


class Voices:
    """Голоса одного канала. Состояние — суммы отпечатков; сериализуется в JSON."""

    def __init__(self, threshold=None, min_new=None, margin=None, min_update=MIN_UPDATE, max_voices=MAX_VOICES):
        self.threshold = THRESHOLD if threshold is None else threshold
        self.min_new = MIN_NEW if min_new is None else min_new
        self.margin = MARGIN if margin is None else margin
        self.min_update = min_update; self.max_voices = max_voices
        self.sums = []; self.secs = []

    def centroid(self, k):
        v = self.sums[k]; return v / (np.linalg.norm(v) + 1e-9)

    def assign(self, emb, dur):
        """→ (номер голоса с 0, сходство, новый ли). Решение окончательное: метки потом не меняются."""
        e = np.asarray(emb, np.float32); e = e / (np.linalg.norm(e) + 1e-9)
        if not self.sums:
            self.sums.append(e * min(dur, 10.0)); self.secs.append(dur); return 0, 1.0, True
        sims = np.array([float(self.centroid(k) @ e) for k in range(len(self.sums))])
        k = int(sims.argmax()); s = float(sims[k])
        if s < self.threshold - self.margin and dur >= self.min_new and len(self.sums) < self.max_voices:
            self.sums.append(e * min(dur, 10.0)); self.secs.append(dur); return len(self.sums) - 1, s, True
        if s >= self.threshold and dur >= self.min_update:
            self.sums[k] = self.sums[k] + e * min(dur, 10.0); self.secs[k] += dur
        return k, s, False

    def dump(self):
        return {'threshold': self.threshold, 'sums': [v.round(6).tolist() for v in self.sums], 'secs': [round(s, 2) for s in self.secs]}

    @classmethod
    def load(cls, d):
        v = cls(threshold=d.get('threshold'))
        v.sums = [np.array(x, np.float32) for x in d.get('sums', [])]; v.secs = list(d.get('secs', []))
        return v


def label(src, k, mode='call'):
    if src == 'me' and mode == 'call': return 'Я' if k == 0 else f'Рядом {k}'
    return f'Участник {k + 1}'


class Embedder:
    """Отпечаток голоса. Модель грузится при первом вызове; без неё — None, сервис работает как раньше."""

    def __init__(self, path=MODEL, threads=1):
        self.path = path; self.threads = threads; self.ex = None; self.error = ''; self.lock = threading.Lock(); self.tried = False

    def load(self):
        if self.tried: return self.ex
        self.tried = True
        try:
            import sherpa_onnx
            if not pathlib.Path(self.path).is_file(): raise FileNotFoundError(self.path)
            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=self.path, num_threads=self.threads, provider='cpu')
            if not cfg.validate(): raise ValueError('модель голоса не прошла проверку')
            self.ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
            self(np.zeros(SR, np.float32))
            print('разбиение по голосам готово:', pathlib.Path(self.path).name, flush=True)
        except Exception as e:
            self.ex = None; self.error = f'{type(e).__name__}: {e}'
            print('разбиение по голосам не поднялось:', self.error, flush=True)
        return self.ex

    def __call__(self, audio):
        ex = self.load()
        if ex is None: return None
        with self.lock:
            s = ex.create_stream(); s.accept_waveform(SR, np.asarray(audio, np.float32)); s.input_finished()
            return np.array(ex.compute(s), np.float32)


class MeetingVoices:
    """Голоса встречи по каналам; хранится в voices.json папки встречи, чтобы пережить перезапуск."""

    def __init__(self, folder):
        self.path = pathlib.Path(folder) / 'voices.json'; self.by_src = {}; self.jobs = {}
        try:
            d = json.loads(self.path.read_text(encoding='utf-8'))
            self.by_src = {k: Voices.load(v) for k, v in d.get('channels', {}).items()}; self.jobs = d.get('jobs', {})
        except FileNotFoundError: pass
        except Exception as e: print('voices.json не прочитан:', type(e).__name__, flush=True)

    def assign(self, src, emb, dur, job_id=None):
        """→ номер голоса. Повтор того же задания (восстановление после сбоя) получает прежний номер."""
        if job_id and job_id in self.jobs: return self.jobs[job_id]
        k, _, _ = self.by_src.setdefault(src, Voices()).assign(emb, dur)
        if job_id:
            self.jobs[job_id] = k
            if len(self.jobs) > 400: self.jobs = dict(list(self.jobs.items())[-200:])     # повтор бывает только у недавних заданий
        self.save()
        return k

    def count(self, src):
        v = self.by_src.get(src); return len(v.sums) if v else 0

    def save(self):
        tmp = self.path.with_suffix('.tmp')
        try:
            tmp.write_text(json.dumps({'channels': {k: v.dump() for k, v in self.by_src.items()}, 'jobs': self.jobs}), encoding='utf-8')
            tmp.replace(self.path)
        except OSError as e: print('voices.json не записан:', type(e).__name__, flush=True)


embedder = Embedder(threads=int(os.environ.get('MEET_DIAR_THREADS', '1'))) if ENABLED else None
