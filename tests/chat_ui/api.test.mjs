import assert from 'node:assert/strict'
import test from 'node:test'
import { api, confirmTurn, readStream, phoenixLink, progressRows } from './src/app/api.ts'

test('스트림이 끝나면 종료 알림을 받지 못한 호출만 중단으로 표시한다', () => {
  const tool = { type: 'progress', kind: 'tool', name: 'T-06', state: 'start', ms: 0 }
  const model = { ...tool, kind: 'model', name: 'mock' }
  const events = [tool, model, { ...tool, state: 'end' }, tool, { ...model, state: 'error' }]
  const labels = (events, busy) => progressRows(events, busy).map(row => row.label)
  assert.deepEqual(labels(events, true), ['시작', '시작', '완료', '시작', '오류'])
  assert.deepEqual(labels(events, false), ['시작', '시작', '완료', '시작', '오류', '중단'])
  const parallel = [tool, tool, { ...tool, state: 'end' }]
  assert.deepEqual(labels(parallel, false), ['시작', '시작', '완료', '중단'])
  assert.deepEqual(labels([...parallel, { ...tool, state: 'blocked' }], false), ['시작', '시작', '완료', '차단'])
  assert.deepEqual(labels([model, model], false), ['시작', '시작', '중단', '중단'])
})

test('UTF-8 분할 수신 중 끝 이벤트를 받으면 뒤늦은 이벤트를 무시한다', async () => {
  const bytes = new TextEncoder().encode('{"type":"status","text":"읽는 중"}\n{"type":"done"}\n{"type":"status","text":"늦게 도착"}\n')
  const body = new ReadableStream({
    start(controller) {
      controller.enqueue(bytes.slice(0, 27))
      controller.enqueue(bytes.slice(27))
      controller.close()
    },
  })
  const seen = []
  await readStream(new Response(body), event => seen.push(event))
  assert.deepEqual(seen, [{ type: 'status', text: '읽는 중' }, { type: 'done' }])
})

test('종료 신호 없는 응답과 서버 오류는 성공으로 처리하지 않는다', async () => {
  await assert.rejects(readStream(new Response('{"type":"status","text":"읽는 중"}'), () => {}), /끊/)
  await assert.rejects(readStream(new Response('{"type":"error","text":"재확인"}\n{"type":"done"}'), () => {}), /재확인/)
})

test('Phoenix 링크는 로컬 HTTP 주소로 제한한다', () => {
  assert.ok(phoenixLink('http://127.0.0.1:6006'))
  for (const url of ['https://example.org/', 'http://localhost@example.org/', 'http://user@localhost/', 'javascript:alert(1)', undefined]) {
    assert.equal(phoenixLink(url), undefined)
  }
})

test('모의 요청은 무료이고 유료 요청은 매번 동의를 받아야 한다', () => {
  let accepted = true
  globalThis.confirm = () => accepted
  try {
    assert.deepEqual(confirmTurn('질문', 'mock'), { text: '질문', mode: 'mock' })
    assert.deepEqual(confirmTurn('질문', 'anthropic'), { text: '질문', mode: 'anthropic', confirmed: true })
    accepted = false
    assert.equal(confirmTurn('이어서', 'anthropic'), undefined)
  } finally {
    delete globalThis.confirm
  }
})

test('모든 업무 요청은 현재 탭의 계정과 화면에 표시한 버전을 같은 출처로 보낸다', async t => {
  const requests = []
  const signal = new AbortController().signal
  const noop = () => {}
  const storage = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage')
  Object.defineProperty(globalThis, 'sessionStorage', {
    value: { getItem: () => 'buyer' }, configurable: true,
  })
  t.after(() => {
    if (storage) Object.defineProperty(globalThis, 'sessionStorage', storage)
    else delete globalThis.sessionStorage
  })
  t.mock.method(globalThis, 'fetch', async (path, init) => {
    requests.push({ path, init })
    return new Response('{"type":"done"}')
  })
  await api.send('s1', 2, confirmTurn('질문', 'mock'), noop, signal)
  await api.act('s1', 3, {cardId: 'm1', action: 'approve', payload: {version: 1}}, noop, signal)
  await api.reply('s1', 4, {targetId: 'v1', subject: '회신', body: '납기 14일'}, signal)
  await api.sample('s1', 5, signal)
  await api.reset('s1', 6, signal)
  const actions = ['messages', 'act', 'reply', 'sample', 'reset']
  assert.equal(requests.length, actions.length)
  requests.forEach(({ path, init }, i) => {
    assert.equal(path, '/api/sessions/s1/' + actions[i])
    assert.equal(init.headers['X-Venfit-User'], 'buyer')
    assert.equal(init.mode, 'same-origin')
    assert.equal(init.signal, signal)
    assert.equal(JSON.parse(init.body).revision, i + 2)
  })
})
