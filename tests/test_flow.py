#!/usr/bin/env python3
"""События слушателя без звука: вопрос, на который ответили сами, — не будит; ответ поверх живого разговора задерживается;
один ответ на один вопрос; расхождение цифр; плановый просмотр; пробел и прямой вопрос — одно событие; возражение открывает вопрос.

  .venv/bin/python tests/test_flow.py
"""
import os, pathlib, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
os.environ.setdefault('PLUSONE_NO_ASR', '1')
import server  # noqa: E402

FAIL = []


def check(name, cond, info=''):
    print(('ok  ' if cond else 'FAIL') + ' ' + name + (f' — {info}' if info and not cond else ''))
    if not cond: FAIL.append(name)


class Clock:
    """Время встречи под управлением теста: elapsed() = self.t."""
    def __init__(self):
        self.M = server.Meeting(tempfile.mkdtemp(prefix='plusone-flow-')); self.M.status = 'live'; self.t = 0.0
        self.M.elapsed = lambda: self.t

    def say(self, spk, x, d=3.0):
        self.t += d; self.M.add_line('room', x, self.t - d, d=d, spk=spk, fed=True); self.t += 0.7
        self.M.tick()

    def wait(self, sec):
        end = self.t + sec
        while self.t < end: self.t = min(end, self.t + 1.0); self.M.tick()

    def take(self): return self.M.take()

    def gaps(self): return [e for e in self.M.events if e['kind'] in ('gap', 'call')]


def main():
    # 1. «Сами справились»: вопросы, на которые тут же ответили, агента не будят; «не знаю, как вам» — оборот речи
    c = Clock()
    for spk, x in [('Ирина', 'А когда релиз мобильного приложения с новой анкетой?'), ('Роман', 'Пятнадцатого декабря, как в плане, сборка уже на тестировании.'),
                   ('Ирина', 'Кто у нас отвечает за тексты на экранах анкеты?'), ('Полина', 'Я отвечаю, тексты согласовали с маркетингом ещё в пятницу.'),
                   ('Ирина', 'Отлично. Что мы решили по цвету кнопки «Отправить»?'), ('Роман', 'Оставили зелёную, это было на прошлом синке, я записал.'),
                   ('Полина', 'Не знаю, как вам, а мне зелёная больше нравится.')]:
        c.say(spk, x, d=0.38 * len(x.split()) + 0.4)
    c.wait(30)
    check('сами справились — событий нет', not c.gaps(), [e['q'] for e in c.gaps()])

    # 2. Вопрос «кто…?» без ответа — будит через Q_WAIT, а не на самой реплике
    c = Clock(); c.say('А', 'Кто у нас ведёт библиотеку тулбокса?')
    check('кто…? — не сразу', not c.gaps())
    c.wait(server.Detector().q_wait + 1)
    check('кто…? без ответа — будит', len(c.gaps()) == 1 and c.gaps()[0]['why'] == 'who', c.gaps())

    # 3. Явное «не помню» будит сразу; люди ответили, пока агент искал, — ответ не показан, агент видит их реплику
    c = Clock(); c.say('Аня', 'Не помню, где у нас лежит макет новой главной.')
    check('не помню — сразу', len(c.gaps()) == 1)
    r = c.take(); eid = r['events'][0]['id']
    c.say('Олег', 'В фигме, в папке проекта, я тебе ссылку утром кидал.')
    e = c.M.answer(eid, 'Макет — в Figma, папка проекта.', 'база знаний')
    check('ответили сами — ответ задержан', e and e.get('hold') and 'фигме' in e['hold'][0], e and e.get('hold'))
    check('задержанный ответ не на странице', c.M.events[0]['state'] == 'taken')
    e = c.M.answer(eid, '…', miss=True)
    check('«не нашёл» на пробеле — промолчал', e and e['state'] == 'skipped', e and e['state'])

    # 4. --seen: ответ всё равно нужен
    c = Clock(); c.say('Аня', 'Не помню, где у нас лежит макет.'); eid = c.take()['events'][0]['id']
    c.say('Олег', 'В почте, кажется.')
    e = c.M.answer(eid, 'В Figma.', 'база знаний')
    check('«кажется» — не ответ по существу, показан сразу', e and not e.get('hold') and e['state'] == 'answered')
    c = Clock(); c.say('Аня', 'Не помню, где у нас лежит макет.'); eid = c.take()['events'][0]['id']
    c.say('Олег', 'В почте лежит.')
    check('после hold с seen — показан', c.M.answer(eid, 'В Figma.', seen=True)['state'] == 'answered')

    # 5. Один ответ на один вопрос: продолжение темы, пока агент ищет, дописывается к событию; после ответа — подсказка
    c = Clock()
    c.say('Максим', 'Это надо согласовать с теми, кто ведёт справочник клиентов.'); eid = c.take()['events'][0]['id']
    c.say('Ирина', 'А кто его сейчас ведёт? Раньше вроде Игорь был.')
    c.say('Ксения', 'Не знаю, Игорь вроде ушёл на другой проект.')
    check('пока ищет — второго события нет', len(c.gaps()) == 1, [e['q'] for e in c.gaps()])
    c.M.answer(eid, 'Справочник ведёт Анна Мельникова с 01.11.', 'адресная книга')
    c.say('Максим', 'Давайте я выясню, и в четверг соберёмся ещё раз.')
    c.wait(10)
    r = c.take(); evs = r.get('events') or []
    check('после ответа — событие с подсказкой «уже ответил»', len(evs) == 1 and evs[0].get('prev') and evs[0]['prev']['id'] == eid, evs)

    # 5б. Цепочка: ответил на #1, промолчал на #2 — у #3 той же темы подсказка про #1
    c = Clock()
    c.say('Максим', 'Это надо согласовать с теми, кто ведёт справочник клиентов.'); e1 = c.take()['events'][0]['id']
    c.M.answer(e1, 'Справочник ведёт Анна Мельникова.', 'адресная книга')
    c.say('Ксения', 'Не знаю, Игорь вроде ушёл на другой проект.'); e2 = c.take()['events'][0]['id']; c.M.answer(e2, '', skip=True)
    c.say('Максим', 'Давайте я выясню, и в четверг соберёмся ещё раз.')
    evs = c.take().get('events') or []
    check('цепочка через промолчанное событие — подсказка про первый ответ', len(evs) == 1 and (evs[0].get('prev') or {}).get('id') == e1, evs)

    # 6. Разные цифры: вторая цифра, пока агент ищет, — ответ задержан и показывает её; после ответа — новый повод
    c = Clock(); c.say('Ирина', 'Давайте по воронке. Какая у нас сейчас конверсия в выдачу?')
    c.say('Глеб', 'Конверсия вроде двенадцать процентов, я в отчёте видел.')
    eid = c.take()['events'][0]['id']
    c.say('Денис', 'У меня восемь получается.')
    e = c.M.answer(eid, 'Ноябрь — 9,4 %, 12 % — октябрь.', 'дашборд')
    check('вторая цифра — ответ задержан', e and e.get('hold') and 'восемь' in ' '.join(e['hold']), e and e.get('hold'))
    c = Clock(); c.say('Глеб', 'Конверсия вроде двенадцать процентов.'); eid = c.take()['events'][0]['id']
    c.M.answer(eid, 'Ноябрь — 9,4 %.', 'дашборд'); c.wait(6)
    c.say('Денис', 'У меня восемь получается.')
    r = c.take(); evs = r.get('events') or []
    check('вторая цифра после ответа — новое событие «разные цифры»', len(evs) == 1 and 'differ' in evs[0]['why'] and evs[0].get('prev'), evs)

    # 7. Расшифровка к событию отмечает реплики после события
    c = Clock(); c.say('А', 'Кто у нас ведёт тулбокс?'); c.say('Б', 'Хороший вопрос.'); c.wait(10)
    r = c.take()
    check('после события — отметка в расшифровке', r.get('events') and '(после события:)' in r['ctx'], r.get('ctx'))

    # 8. Плановый просмотр: детектор молчал REVIEW секунд, реплики были — событие «просмотр» с новыми репликами
    c = Clock(); R = server.REVIEW
    talk = [('Ира', 'Давайте пройдёмся по плану релиза на эту неделю.'), ('Паша', 'Сборка готова, регресс начнём во вторник утром.'),
            ('Ира', 'Хорошо, а с дизайном всё сходится по макетам?'), ('Рустам', 'Да, мы с дизайнерами вчера всё сверили.')]
    while c.t < R - 5:
        for spk, x in talk: c.say(spk, x)
    check('до периода просмотра — событий нет', not c.M.events, [e['kind'] for e in c.M.events])
    c.wait(10)
    rv = [e for e in c.M.events if e['kind'] == 'review']
    check('детектор молчал — плановый просмотр', len(rv) == 1, [e['kind'] for e in c.M.events])
    r = c.take(); ev = (r.get('events') or [{}])[0]
    check('в просмотре — новые реплики', ev.get('kind') == 'review' and len(ev.get('lines') or []) >= 8 and 'регресс' in ' '.join(ev['lines']), ev)
    c.M.answer(ev['id'], '', skip=True)
    view = c.M.view(); c.M.write_questions(); qmd = (c.M.dir / 'questions.md').read_text()
    check('молчание по просмотру — следа нет', not [f for f in view['feed'] if f['kind'] == 'review'] and 'просмотр' not in qmd and c.M.stats()['events'] == 0, (view['feed'], qmd))
    c.wait(R + 5)
    check('новых реплик нет — нового просмотра нет', len([e for e in c.M.events if e['kind'] == 'review']) == 1)
    c.say('Паша', 'Ещё нам нужно выкатить конфиг на стенд.'); c.wait(R)
    rv = [e for e in c.M.events if e['kind'] == 'review']
    r = c.take(); ev = (r.get('events') or [{}])[0]
    check('второй просмотр — только новое и немного до него', len(rv) == 2 and ev.get('lines') == [c.M.fmt(c.M.lines[-1])] and len(ev.get('before') or []) == 3, ev)
    c.M.answer(ev['id'], 'Конфиг стенда выкатывает Рустам, заявка SEC-1.', 'трекер')
    check('ответ по просмотру — карточка на странице', [f for f in c.M.view()['feed'] if f['kind'] == 'review' and f['state'] == 'answered'])
    # вопрос ещё ждёт ответа участников — просмотр ждёт; ответили — просмотр с вопросом и ответом
    c = Clock()
    while c.t < R - 4: c.say('Ира', 'Сборка готова, регресс начнём во вторник утром.')
    c.say('Ира', 'Кто у нас отвечает за тексты на экранах анкеты?'); c.wait(3)
    check('вопрос ждёт ответа — просмотра нет', not c.M.events, [e['kind'] for e in c.M.events])
    c.say('Полина', 'Я отвечаю, тексты согласовали с маркетингом в пятницу.'); c.wait(2)
    r = c.take(); ev = (r.get('events') or [{}])[0]
    check('просмотр — вопрос вместе с ответом', ev.get('kind') == 'review' and 'Полина' in (ev.get('lines') or [''])[-1], ev)
    c.say('Ира', 'Отлично, тогда дальше.')
    e = c.M.answer(ev['id'], 'Тексты ведёт Гусева.', 'адресная книга')
    check('ответ по просмотру, а после него говорили, — агент видит новые реплики', e and e.get('hold'), e)
    # пока событие ждёт ответа агента, просмотр не приходит
    c = Clock(); c.say('Аня', 'Не помню, кто ведёт справочник.'); c.take()
    for _ in range(25): c.say('Олег', 'Ну давайте дальше по списку задач пройдёмся.')
    check('событие без ответа — просмотра нет', not [e for e in c.M.events if e['kind'] == 'review'])

    # 9. Пробел и следом прямой вопрос о том же — одно событие и один ответ
    c = Clock(); c.say('Глеб', 'Не помню, сколько слотов у агента.'); c.say('Ира', 'Плюс один, сколько слотов у агента?')
    g = c.gaps()
    check('пробел и вопрос до того, как агент забрал, — одно событие-просьба', len(g) == 1 and g[0]['kind'] == 'call' and len(g[0]['quotes']) == 2, g)
    c = Clock(); c.say('Глеб', 'Не помню, сколько слотов у агента.'); eid = c.take()['events'][0]['id']
    c.say('Ира', 'Плюс один, сколько слотов у агента?')
    check('вопрос, пока агент ищет, — к тому же событию', len(c.gaps()) == 1 and c.gaps()[0]['kind'] == 'call', c.gaps())
    e = c.M.answer(eid, '', skip=True)
    check('к пробелу обратились напрямую — промолчать нельзя', e and e.get('called_hold'), e)
    e = c.M.answer(eid, 'В базе знаний не нашёл. Спросить у Паши.', miss=True)
    check('«не нашёл» на прямой вопрос — на странице', e and e['state'] == 'answered' and e['miss'], e)
    c = Clock(); c.say('Глеб', 'Не помню, сколько слотов у агента.'); eid = c.take()['events'][0]['id']
    c.M.answer(eid, 'У агента 6 слотов.', 'дашборд'); c.say('Ира', 'Плюс один, сколько слотов у агента?')
    r = c.take(); evs = r.get('events') or []
    check('вопрос после ответа — подсказка «уже ответил»', len(evs) == 1 and (evs[0].get('prev') or {}).get('call'), evs)
    c.M.answer(evs[0]['id'], '', skip=True)
    check('повтор вопроса — второй карточки нет', len([f for f in c.M.view()['feed'] if f['kind'] in ('gap', 'call')]) == 1, c.M.view()['feed'])

    # 10. Уверенный ответ и возражение другого человека — вопрос открывается снова
    c = Clock(); c.say('Ира', 'Кто это у них делает?'); c.say('Паша', 'Николай, он у них по интеграции.'); c.say('Рустам', 'Он вроде не разработчик.')
    check('возражение на ответ — событие', len(c.gaps()) == 1 and 'doubt' in c.gaps()[0]['whys'], c.gaps())

    print('итог:', 'все проверки прошли' if not FAIL else f'провалено {len(FAIL)}: {FAIL}')
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
