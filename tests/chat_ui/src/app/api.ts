import type { Home, MailText, ModelMode, ProgressEvent, Session, SessionSummary, StreamEvent, User } from '../../shared/contract'

const progressState = { start: '시작', end: '완료', blocked: '차단', error: '오류' }

export function progressRows(events: ProgressEvent[], busy: boolean) {
  const rows = events.map(({ kind, name, state, ms }) => ({ kind, name, label: progressState[state], ms: `${ms}ms` }))
  if (busy) return rows

  // 병렬 호출은 개별 식별자가 없으므로 시작 순서를 추측하지 않고 남은 건수만 표시한다.
  const pending = new Map<string, ProgressEvent[]>()
  for (const event of events) {
    const { kind, name, state } = event
    const key = kind + ':' + name
    const calls = pending.get(key) ?? []
    if (state === 'start') calls.push(event)
    else calls.pop()
    pending.set(key, calls)
  }
  for (const calls of pending.values()) {
    for (const { kind, name } of calls) rows.push({ kind, name, label: '중단', ms: '' })
  }
  return rows
}

// 두 탭에서 서로 다른 역할로 실험할 때 계정이 섞이지 않도록 한다.
const KEY = 'venfit.lab.user'
export const getUserId = () => sessionStorage.getItem(KEY)
export const setUserId = (id: string) => sessionStorage.setItem(KEY, id)
export const logout = () => { sessionStorage.removeItem(KEY); location.hash = '#/login' }
export const toChat = (id: string) => { location.hash = `#/c/${encodeURIComponent(id)}` }

export function phoenixLink(url: string | undefined, kind: 'traces' | 'spans', id?: string) {
  if (!url || !id || !/^[0-9a-f]+$/.test(id)) return
  try {
    const parsed = new URL(url)
    if (parsed.username || parsed.password) return
    if (parsed.protocol === 'http:' && ['127.0.0.1', 'localhost', '[::1]'].includes(parsed.hostname)) return new URL(`/redirects/${kind}/${id}`, parsed).href
  } catch { return }
}

async function call(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<Response> {
  const id = getUserId()
  const headers: Record<string, string> = {}
  if (id) headers['X-Venfit-User'] = id
  if (body !== undefined) headers['Content-Type'] = 'application/json'
  let res: Response
  try {
    res = await fetch(path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body), signal, mode: 'same-origin' })
  } catch (e) {
    if (signal?.aborted) throw e
    throw new Error('로컬 실험실에 연결할 수 없어요. 서버를 확인해 주세요.')
  }
  if (!res.ok) {
    if (res.status === 401 && id === getUserId()) logout()
    const data = await res.json().catch(() => null)
    throw new Error(data?.error || `요청을 처리할 수 없어요. (HTTP ${res.status})`)
  }
  return res
}

const json = <T>(method: string, path: string, body?: unknown, signal?: AbortSignal) =>
  call(method, path, body, signal).then((r) => r.json() as Promise<T>)

type Listener = (event: StreamEvent) => void

// NDJSON은 네트워크 청크와 줄 경계가 다르다. done 없이 닫힌 연결은 재전송하지 않는다.
export async function readStream(res: Response, on: Listener) {
  if (!res.body) throw new Error('응답 스트림이 비어 있어요.')
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let buf = ''
  try {
    for (;;) {
      const { value, done } = await reader.read()
      buf += value ?? ''
      const lines = buf.split('\n')
      buf = done ? '' : lines.pop() ?? ''
      for (const line of lines) {
        if (!line.trim()) continue
        let event: StreamEvent
        try { event = JSON.parse(line) } catch { throw new Error('응답 형식이 올바르지 않아요.') }
        if (event.type === 'error') throw new Error(event.text)
        on(event)
        if (event.type === 'done') return
      }
      if (done) throw new Error('연결이 끊겼어요. 대화 기록을 확인해 주세요.')
    }
  } finally {
    await reader.cancel().catch(() => {})
  }
}

const s = (id: string) => `/api/sessions/${encodeURIComponent(id)}`
export type Turn = { text: string; mode: ModelMode; confirmed?: true }
export const anthropicPreapproved = import.meta.env?.VITE_ANTHROPIC_PREAPPROVED === 'true'
export const anthropicNote = anthropicPreapproved ? 'Anthropic · 유료' : '유료 모델 · 합성 데이터만 입력해 주세요.'
export const confirmModel = (mode: ModelMode, sent: string): Omit<Turn, 'text'> | undefined => {
  if (mode === 'mock') return { mode }
  if (anthropicPreapproved || confirm(`이 요청에 유료 Anthropic 모델을 사용합니다. ${sent} 외부로 전송되며 비용이 발생할 수 있어요. 합성 데이터만 입력했는지 확인해 주세요.`)) {
    return { mode, confirmed: true }
  }
}
export const confirmTurn = (text: string, mode: ModelMode): Turn | undefined => {
  const model = confirmModel(mode, '이번 입력과 이전 대화 내용이')
  return model && { text, ...model }
}

export const api = {
  users: () => json<User[]>('GET', '/api/users'),
  home: () => json<Home>('GET', '/api/home'),
  sessions: () => json<SessionSummary[]>('GET', '/api/sessions'),
  createSession: () => json<Session>('POST', '/api/sessions'),
  session: (id: string, signal?: AbortSignal) => json<Session>('GET', s(id), undefined, signal),
  archive: (id: string, archived: boolean) => json<SessionSummary>('POST', `${s(id)}/archive`, { archived }),
  send: (id: string, revision: number, turn: Turn, on: Listener, signal: AbortSignal) =>
    call('POST', `${s(id)}/messages`, { ...turn, revision }, signal).then((r) => readStream(r, on)),
  act: (id: string, revision: number, body: { cardId: string; action: string; payload?: unknown } & Partial<Omit<Turn, 'text'>>, on: Listener, signal: AbortSignal) =>
    call('POST', `${s(id)}/act`, { ...body, revision }, signal).then((r) => readStream(r, on)),
  sample: (id: string, revision: number, signal: AbortSignal) =>
    json<Session>('POST', `${s(id)}/sample`, { revision }, signal),
  reset: (id: string, revision: number, signal: AbortSignal) =>
    json<Session>('POST', `${s(id)}/reset`, { revision }, signal),
  reply: (id: string, revision: number, body: MailText & {targetId: string}, signal: AbortSignal) =>
    json<Session>('POST', `${s(id)}/reply`, { ...body, revision }, signal),
}

const clock = new Intl.DateTimeFormat('ko-KR', {
  timeZone: 'Asia/Seoul', month: 'long', day: 'numeric', hour: '2-digit', minute: '2-digit', hourCycle: 'h23',
})
export const stamp = (iso: string) => {
  const d = new Date(iso)
  return isNaN(+d) ? iso : clock.format(d)
}
