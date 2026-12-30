import assert from 'node:assert/strict'
import test from 'node:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { runnerImport } from 'vite'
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

test('Phoenix 링크는 로컬 HTTP 주소와 16진수 ID로 제한한다', () => {
  assert.equal(phoenixLink('http://127.0.0.1:6006', 'traces', 'ab12'), 'http://127.0.0.1:6006/redirects/traces/ab12')
  assert.equal(phoenixLink('http://localhost:6006/', 'spans', '0f'), 'http://localhost:6006/redirects/spans/0f')
  for (const url of ['https://example.org/', 'http://localhost@example.org/', 'http://user@localhost/', 'javascript:alert(1)', undefined]) {
    assert.equal(phoenixLink(url, 'traces', 'ab12'), undefined)
  }
  for (const id of ['', undefined, '../spans', 'ab12?x=1', 'AB\n', 'ab12\n']) {
    assert.equal(phoenixLink('http://127.0.0.1:6006', 'spans', id), undefined)
  }
})

const run = {
  mode: 'mock', status: 'FAILED', reason: 'TOOL_ERROR', roles: ['구매 담당자 오케스트레이터'], partial: false,
  traceId: 'ab'.repeat(16), phoenix: 'sent', phoenixUrl: 'http://127.0.0.1:6006', inputTokens: null, outputTokens: null,
  intent: 'BRIEFING', allowedTools: ['T-06'],
  steps: [{ name: 'agent', agent_id: 'buyer', label: '구매 담당자 오케스트레이터', status: 'ERROR', span_id: '01', parent_id: null, ms: 9, error_code: 'TOOL_ERROR' }],
  calls: [
    { name: 'model', agent_id: 'buyer', label: '모델', status: 'OK', span_id: '02', parent_id: '01', ms: 4, model_id: 'fixed', input_tokens: 7, output_tokens: 3 },
    { name: 'T-06', agent_id: 'buyer', label: 'T-06 오늘 할 일 조회', status: 'ERROR', span_id: '03', parent_id: '01', ms: 5, http_status: 503, error_code: 'POLICY_UNAVAILABLE' },
  ],
}

async function render(lab) {
  const { module } = await runnerImport(`${import.meta.dirname}/src/app/Lab.tsx`)
  const session = { title: '대화', messages: [{ id: 'm', role: 'assistant', text: '', cards: [], at: '2026-12-28T00:00:00Z', lab }] }
  return renderToStaticMarkup(createElement(module.SessionLab, { session, progress: [], busy: false, buyer: true, error: '' }))
}

// 표의 행마다 하위 호출 여부와 열별 글자
const rows = html => [...html.matchAll(/<tr( class="sub")?>(.*?)<\/tr>/g)].slice(1)
  .map(([, sub, row]) => [!!sub, ...[...row.matchAll(/<t[hd][^>]*>(.*?)<\/t[hd]>/g)].map(m => m[1].replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim())])

test('span을 실행 순서대로 한 행씩 표시하고 하위 호출을 구분한다', async () => {
  const second = { ...run.steps[0], label: '견적 에이전트', status: 'OK', span_id: '04', error_code: null }
  const child = { ...run.calls[0], span_id: '05', parent_id: '04', input_tokens: null, output_tokens: null }
  const orphan = { ...run.calls[1], status: 'BLOCKED', span_id: '06', parent_id: null, http_status: null, error_code: 'TOOL_NOT_ALLOWED' }
  const html = await render({ ...run, steps: [...run.steps, second], calls: [...run.calls, child, orphan] })
  assert.deepEqual(rows(html).map(r => r.slice(0, 5)), [
    [false, '구매 담당자 오케스트레이터', 'ERROR TOOL_ERROR', '9ms', '–'],
    [true, '하위 호출 모델 fixed', 'OK', '4ms', '7 / 3'],
    [true, '하위 호출 T-06 오늘 할 일 조회', 'ERROR HTTP 503 POLICY_UNAVAILABLE', '5ms', '–'],
    [false, '견적 에이전트', 'OK', '9ms', '–'],
    [true, '하위 호출 모델 fixed', 'OK', '4ms', '미집계'],
    [false, 'T-06 오늘 할 일 조회', 'BLOCKED TOOL_NOT_ALLOWED', '5ms', '–'],
  ])
  assert.deepEqual(rows(html).map(r => r[5].split(' ')[0]), ['01', '02', '03', '04', '05', '06'])
})

test('실행과 호출은 전송에 성공했을 때만 해당 Phoenix 화면으로 연결한다', async () => {
  const html = await render(run)
  const links = [...html.matchAll(/href="([^"]+)"/g)].map(m => m[1].replace('http://127.0.0.1:6006/redirects/', ''))
  assert.deepEqual(links, ['traces/' + run.traceId, 'spans/01', 'spans/02', 'spans/03'])
  for (const text of ['의도 BRIEFING · 허용된 도구 T-06', 'HTTP 503 POLICY_UNAVAILABLE', '5ms']) assert.ok(html.includes(text), text)
  assert.ok(!html.includes('$') && !html.includes('비용'))

  for (const [phoenix, label] of [['missing', '추적 누락'], ['disabled', '사용 안 함']]) {
    const html = await render({ ...run, phoenix })
    assert.ok(!html.includes('href=') && html.includes(label) && html.includes(run.traceId))
  }
})

test('유료 모델은 실행과 호출의 비용을 표시한다', async () => {
  const [model, tool] = run.calls
  const html = await render({ ...run, mode: 'anthropic', costUsd: 0.0002, calls: [{ ...model, model_id: 'claude-test', cost_usd: 0.0002 }, tool] })
  assert.ok(html.includes('비용 $0.000200') && rows(html)[1][1] === '하위 호출 모델 claude-test $0.000200')
  assert.ok((await render({ ...run, mode: 'anthropic' })).includes('비용 미집계'))
})

test('새 필드가 없는 예전 실행 기록도 표시한다', async () => {
  const { steps, intent, allowedTools, ...old } = run
  const calls = [{ agent_id: 'buyer', name: 'T-06', status: 'OK', input_tokens: null, output_tokens: null }]
  const html = await render({ ...old, calls })
  assert.deepEqual(rows(html), [[false, 'buyer · T-06', 'OK', '–', '–', '–']])
  assert.ok(html.includes('traces/' + run.traceId))
  assert.ok(!(await render({ ...old, calls: [] })).includes('<table'))
  assert.ok(!html.includes('undefined') && !html.includes('spans/') && !html.includes('의도'))
})

test('기본 설정에서는 유료 요청만 매번 동의를 받는다', () => {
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

test('사전 동의 설정이 true일 때만 Anthropic 확인창을 생략한다', async t => {
  const prompt = t.mock.fn(() => false)
  globalThis.confirm = prompt
  t.after(() => { delete globalThis.confirm })
  for (const value of ['true', 'false', '1']) {
    const options = {
      define: { 'import.meta.env.VITE_ANTHROPIC_PREAPPROVED': JSON.stringify(value) },
    }
    const { module } = await runnerImport(`${import.meta.dirname}/src/app/api.ts`, options)
    const { module: lab } = await runnerImport(`${import.meta.dirname}/src/app/Lab.tsx`, options)
    const renderModel = mode => renderToStaticMarkup(createElement(lab.ModelSelect, { lab: { mode } }))
    assert.ok(renderModel('mock').includes('모의 응답'))
    assert.ok(renderModel('anthropic').includes('Anthropic · 유료'))
    assert.equal(renderModel('anthropic').includes('합성 데이터만'), value !== 'true')
    assert.equal(module.anthropicNote.includes('합성 데이터만'), value !== 'true')
    prompt.mock.resetCalls()
    assert.deepEqual(module.confirmTurn('연습', 'mock'), { text: '연습', mode: 'mock' })
    for (const text of ['질문', '후속 질문']) {
      const turn = module.confirmTurn(text, 'anthropic')
      assert.deepEqual(turn, value === 'true' ? { text, mode: 'anthropic', confirmed: true } : undefined)
    }
    assert.equal(prompt.mock.callCount(), value === 'true' ? 0 : 2)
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
