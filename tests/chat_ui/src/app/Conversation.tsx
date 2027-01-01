import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { ChatMessage, ProgressEvent, Role, Session, SessionSummary, StreamEvent } from '../../shared/contract'
import { ChatScreen } from '../components/ChatScreen'
import type { SidebarProps } from '../components/Sidebar'
import { NextStep } from '../components/ui'
import { SessionLab, type LabSettings } from './Lab'
import { anthropicNote, api, confirmModel, confirmTurn, stamp, toChat, type Turn } from './api'
import { CardView, panelFor, type PanelRef } from './cards'
import { FlowText } from './FlowText'
import { StageBar, TraceSummary, WorkLive, type LiveStep } from './Work'

type Props = {
  id: string
  role?: Role
  lab: LabSettings
  sidebar: SidebarProps
  stampFromList?: string // 사이드바 목록의 updatedAt. 바뀌면 다른 계정·업체 회신 변화로 보고 다시 불러옴
  takePending: (id: string) => Turn | undefined // 첫 화면에서 넘어온 첫 문장
  onSummary: (s: SessionSummary) => void
  onBusy: (busy: boolean) => void // 사이드바에 '일하는 중' 표시
  refresh: () => void // 사이드바 세션 목록 다시 불러오기
}

let seq = 0
const local = (role: ChatMessage['role'], text: string, mascot?: ChatMessage['mascot']): ChatMessage =>
  ({ id: `local-${role}-${++seq}`, role, text, cards: [], mascot, at: new Date().toISOString() })

export function Conversation({ id, role, lab, sidebar, stampFromList, takePending, onSummary, onBusy, refresh }: Props) {
  const [session, setSession] = useState<Session | null>(null)
  const mode = session?.sample ? 'mock' : lab.mode
  const [busy, setBusy] = useState(false)
  const [steps, setSteps] = useState<LiveStep[]>([]) // 이번 답을 만드는 동안 받은 진행 문구와 받은 시각
  const [panel, setPanel] = useState<PanelRef | null>(null)
  const [showWork, setShowWork] = useState(false)
  const end = useRef<HTMLDivElement>(null)
  const [progress, setProgress] = useState<ProgressEvent[]>([])
  const [error, setError] = useState('')
  const [epoch, setEpoch] = useState(0)
  const abort = useRef<AbortController | null>(null)
  const fresh = useRef(new Set<string>()) // 이 화면에서 방금 도착한 답: 글자를 흘려 보여 줌
  const [flowed, setFlowed] = useState<Set<string>>(new Set())

  // 맨 아래에 붙어 있기: 아래를 보고 있으면(위로 올려 읽는 중이 아니면) 대화 열이 자랄 때마다 바로 맨 아래로.
  // 부드러운 스크롤은 내용이 계속 자라면 중간에 멈춰 작업 표시가 입력창 밑에 걸치므로 쓰지 않음
  const stick = useRef(true)
  const scroller = () => end.current?.closest('.thread') as HTMLElement | null
  const toBottom = () => { const el = scroller(); if (el) el.scrollTop = el.scrollHeight }
  useEffect(() => {
    const el = scroller()
    const col = el?.firstElementChild
    if (!el || !col) return
    // 따라가기는 사용자가 직접 위로 많이(80px 넘게) 올릴 때만 풀림. 내용이 줄거나 늘며 생기는 스크롤 이벤트로는 풀리지 않음
    const near = () => el.scrollHeight - el.scrollTop - el.clientHeight < 80
    let last = { top: el.scrollTop, height: el.scrollHeight }
    const onScroll = () => {
      const userUp = el.scrollTop < last.top && el.scrollHeight === last.height
      if (near()) stick.current = true
      else if (userUp) stick.current = false
      last = { top: el.scrollTop, height: el.scrollHeight }
    }
    const ro = new ResizeObserver(() => { if (stick.current) toBottom() })
    el.addEventListener('scroll', onScroll, { passive: true })
    ro.observe(col)
    ro.observe(el) // 답이 끝나 추천 문장 줄이 생기면 대화 창이 줄어듦. 그때도 마지막 줄이 가려지지 않게
    return () => { el.removeEventListener('scroll', onScroll); ro.disconnect() }
  }, [epoch])
  const append = (m: ChatMessage) => setSession((s) => s && { ...s, messages: [...s.messages, m] })

  const onEvent = (e: StreamEvent) => {
    if (e.type === 'status') setSteps((s) => (s[s.length - 1]?.text === e.text ? s : [...s, { text: e.text, at: Date.now(), visual: e.visual }]))
    else if (e.type === 'progress') setProgress(events => [...events, e])
    else if (e.type === 'message') {
      // 답이 도착하면 기다리는 동안 위를 보고 있었어도 다시 맨 아래를 따라가며 생성되는 모습을 보여 줌
      if (e.message.role === 'assistant' && e.message.text) { fresh.current.add(e.message.id); stick.current = true }
      setSession((s) => {
        if (!s) return s
        // 서버가 사용자 말을 되돌려 주면 먼저 붙여 둔 말풍선과 바꿈
        const i = e.message.role === 'user' ? s.messages.findIndex((m) => m.id.startsWith('local-user') && m.text === e.message.text) : -1
        const messages = i < 0 ? [...s.messages, e.message] : s.messages.map((m, j) => (j === i ? e.message : m))
        return { ...s, messages }
      })
    } else if (e.type === 'card') {
      setSession((s) => s && {
        ...s,
        messages: s.messages.map((m) => (m.id !== e.messageId ? m : { ...m, cards: m.cards.map((c) => (c.id === e.card.id ? e.card : c)) })),
      })
    } else if (e.type === 'session') {
      setSession((s) => s && { ...s, ...e.session })
      onSummary(e.session)
    }
  }

  // 이 화면이 소유한 마지막 요청만 목록·대화를 갱신한다. 초기화나 이동으로 폐기한 응답은 버린다.
  const run = async (
    go: (signal: AbortSignal, on: (e: StreamEvent) => void) => Promise<void | Session>,
    operation: 'stream' | 'sample' | 'reply' | 'reset' = 'stream',
  ) => {
    if (abort.current && operation !== 'reset') return
    abort.current?.abort()
    const ctl = new AbortController()
    abort.current = ctl
    setError('')
    setBusy(true)
    onBusy(true)
    setProgress([])
    setSteps([{ text: '요청을 읽는 중', at: Date.now() }])
    stick.current = true
    try {
      const result = await go(ctl.signal, e => {
        if (abort.current === ctl && !ctl.signal.aborted) onEvent(e)
      })
      if (abort.current !== ctl) return
      const updated = result ?? await api.session(id, ctl.signal)
      if (abort.current !== ctl || ctl.signal.aborted) return
      if (operation === 'sample') { onSummary(updated); toChat(updated.id); return }
      if (operation === 'reset') {
        setShowWork(false)
        setPanel(null)
        setEpoch(n => n + 1)
        fresh.current.clear()
        setFlowed(new Set())
      }
      setSession(updated)
      onSummary(updated)
    } catch (err) {
      if (abort.current !== ctl) return
      const msg = ctl.signal.aborted ? '기다리기를 멈췄어요. 다시 보내기 전에 처리 결과를 확인해 주세요.' : (err as Error).message
      setError(msg)
      try {
        const saved = await api.session(id)
        if (abort.current === ctl) setSession(saved)
      } catch {
        if (abort.current === ctl) { setSession(null); setError(msg + ' 최신 기록을 불러오지 못했어요.') }
      }
    } finally {
      if (abort.current === ctl) {
        abort.current = null
        setBusy(false)
        onBusy(false)
        refresh()
      }
    }
  }

  const stop = () => abort.current?.abort()
  const submit = (turn: Turn, revision: number) => {
    append(local('user', turn.text))
    void run((signal, on) => api.send(id, revision, turn, on, signal))
  }
  const send = (text: string) => {
    if (!session || abort.current || !text.trim()) return false
    const turn = confirmTurn(text.trim(), mode)
    if (!turn) return false
    submit(turn, session.revision)
  }
  const act = (cardId: string, action: string, payload?: unknown) => {
    if (!session || abort.current) return
    // 새로 고른 업체의 견적요청 메일이나 협상 메일을 작성할 때만 모델을 사용한다.
    const card = session.messages.flatMap(m => m.cards).find(c => c.id === cardId)
    const writes = /^(negotiate|delivery)-/.test(action) || card?.type === 'vendors' && card.rows.some(r => (payload as { selected: string[] }).selected.includes(r.code) && !(card.done && r.selected))
    const model = writes ? confirmModel(lab.mode, '품목명과 업체 이름이') : {}
    if (model) void run((signal, on) => api.act(id, session.revision, { cardId, action, payload, ...model }, on, signal))
  }
  const sample = () => {
    if (session?.canSample) void run(signal => api.sample(id, session.revision, signal), 'sample')
  }
  const reset = () => {
    if (session?.sample && confirm(`“${session.title}”만 처음 만든 상태로 되돌릴까요? 이 샘플에서 추가한 대화와 업무 기록이 사라져요.`)) {
      void run(signal => api.reset(id, session.revision, signal), 'reset')
    }
  }

  // 업무 상태는 읽어도 유지한다. 새로 연 대화에만 첫 입력을 한 번 전송한다.
  useEffect(() => {
    let live = true
    api.session(id).then((s) => {
      if (!live) return
      setSession(s)
      const first = takePending(id)
      if (first) submit(first, s.revision)
    }).catch((e: Error) => { if (live) setError(e.message) })
    return () => { live = false; abort.current?.abort(); abort.current = null; onBusy(false) }
  }, [id])

  // 목록에서 사라진 대화도 다시 확인하고, 열람할 수 없으면 이전 내용까지 비운다.
  useEffect(() => {
    if (!session || abort.current || stampFromList === session.updatedAt) return
    let live = true
    api.session(id).then((s) => { if (live && !abort.current) setSession(s) }).catch((err: Error) => {
      if (!live || abort.current) return
      setSession(null)
      setProgress([])
      setError(err.message)
    })
    return () => { live = false }
  }, [stampFromList, session?.revision, busy])

  const count = session?.messages.length ?? 0
  // 세션을 열면 스크롤 없이 바로 마지막 대화에서 시작
  useLayoutEffect(() => { if (stick.current) toBottom() }, [count, busy])

  const msgs = session?.messages ?? []
  const last = [...msgs].reverse().find((m) => m.role === 'assistant' && !m.id.startsWith('local-'))
  const chips = busy ? [] : last?.chips ?? []
  const predictions = [...new Set([...(last?.chips ?? []), ...(last?.next?.actions ?? [])])]

  const panelCard = panel && msgs.flatMap((m) => m.cards).find((c) => c.id === panel.cardId)
  const panelSpec = panel ? panelFor(panelCard ?? undefined, panel.key) : null
  const jumpTo = (id: string) => {
    const target = document.getElementById(id)
    stick.current = false
    if (matchMedia('(max-width: 1120px)').matches) setShowWork(false)
    target?.focus({ preventScroll: true })
    target?.scrollIntoView({ block: 'center' })
  }
  const workPanel = {
    title: '업무 기록',
    body: session?.work?.length ? <ol className="work-records">
      {session.work.map((event) => {
        const target = event.cardId ? `card-${event.cardId}` : event.messageId ? `message-${event.messageId}` : undefined
        return <li key={event.id}>
          <time dateTime={event.at}>{stamp(event.at)}</time>
          {target ? <button type="button" className="link" onClick={() => jumpTo(target)}>{event.label}</button> : <span>{event.label}</span>}
        </li>
      })}
    </ol> : <p>아직 기록된 업무가 없어요.</p>,
  }

  return (
    <ChatScreen
      key={epoch}
      sidebar={sidebar}
      lab={lab}
      sample={session?.sample}
      drafts={role === 'buyer'}
      experiment={<SessionLab session={session} progress={progress} buyer={role === 'buyer'} busy={busy} error={error}
        onReset={reset} onSample={sample}
        onReply={reply => { if (session) void run(signal => api.reply(id, session.revision, reply, signal), 'reply') }}
      />}
      above={error && <div className="warn-box" role="alert">{error}</div>}
      header={<>{session?.sample && <strong className="sample-label">샘플</strong>}<h1>{session?.sample ? session.title.replace(/^샘플 · /, '') : session?.title || '새 대화'}</h1>{session?.prKey && <span className="mono muted">{session.prKey}</span>}</>}
      stages={session?.stage ? <StageBar key={id} stage={session.stage} live={busy} held={!!session.hold} /> : undefined}
      note={mode === 'anthropic' ? anthropicNote : role === 'requester' ? '등록 버튼을 누르면 모의 ERP에만 반영돼요.' : '메일 발송과 ERP 전송은 승인 후 모의로 진행돼요.'}
      chips={chips}
      predictions={predictions}
      working={busy}
      placeholder={busy ? '벤핏이 일하는 동안에도 다음 요청을 쓸 수 있어요' : undefined}
      composerDisabled={busy || !session}
      onSend={send}
      onStop={busy ? stop : undefined}
      panel={showWork ? workPanel : panelSpec}
      onClosePanel={() => { setShowWork(false); setPanel(null) }}
      // 패널 단추: 닫혀 있으면 업무 기록을 엶. 카드의 근거·전문 보기는 같은 자리에 그 카드 상세를 띄움
      onTogglePanel={session ? () => { if (showWork || panelSpec) { setShowWork(false); setPanel(null) } else setShowWork(true) } : undefined}
    >
      {session?.recommendation?.status === 'pending' && !msgs.length && <div className="msg-event" role="status">업체 추천을 준비하고 있어요</div>}
      {msgs.map((m) => {
        if (m.role === 'user') return <div key={m.id} className="msg-user enter">{m.text}</div>
        if (m.role === 'event') return <div key={m.id} id={`message-${m.id}`} tabIndex={-1} className="msg-event enter">{m.text}</div>
        const isFresh = fresh.current.has(m.id)
        const flowing = isFresh && !flowed.has(m.id)
        const lead = isFresh
          ? <FlowText text={m.text} onDone={() => setFlowed((f) => new Set(f).add(m.id))} />
          : m.text
        return (
          <div key={m.id} id={`message-${m.id}`} tabIndex={-1} className={`msg-ai enter${m.mascot === 'error' ? ' error' : ''}`}>
            <span className="ai-mark" data-m={m.mascot} aria-hidden="true" />
            <div className="ai-body">
              {!!m.trace?.length && <TraceSummary trace={m.trace} took={m.took} />}
              {m.text && <p>{lead}</p>}
              {!flowing && (
                <>
                  {m.cards.map((c) => <div key={c.id} id={`card-${c.id}`} tabIndex={-1}>{m.sample && <span className="sample-label">샘플</span>}<CardView card={c} busy={busy} held={!!session?.hold} panel={lab.open ? null : panel} onAct={act} onSend={send} onPanel={(p) => { lab.setOpen(false); setShowWork(false); setPanel(p) }} /></div>)}
                  {m.next && m.next.actions.length > 0 && <NextStep question={m.next.question} actions={m.next.actions} busy={busy} onSend={send} />}
                </>
              )}
            </div>
          </div>
        )
      })}
      {session?.canSample && !busy && <button type="button" className="btn btn-sec sample-action" onClick={sample}>샘플로 계속</button>}
      <div ref={end} aria-live="polite">
        {busy && <WorkLive steps={steps} />}
      </div>
    </ChatScreen>
  )
}
