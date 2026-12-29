import { useState } from 'react'
import type { CallLog, ChatMessage, MailText, ModelMode, ProgressEvent, ReplyTarget, RunLog, Session } from '../../shared/contract'
import { anthropicPreapproved, phoenixLink, progressRows, stamp } from './api'

export type LabSettings = {
  open: boolean
  setOpen: (open: boolean) => void
  mode: ModelMode
  setMode: (mode: ModelMode) => void
}

const modelName = { mock: '모의 모델', anthropic: 'Anthropic · 유료' }
const paidNotice = anthropicPreapproved
  ? '질문과 이전 대화가 Anthropic에 바로 전송돼요. 합성 데이터만 입력해 주세요.'
  : '유료 요청마다 전송 전에 확인해요. 합성 데이터만 입력해 주세요.'
const phoenixState = { sent: '전송함', missing: '추적 누락', disabled: '사용 안 함' }

const usd = (cost?: number | null) => cost == null ? '미집계' : `$${cost.toFixed(6)}`

function TraceId({ id, name, href }: { id: string; name: string; href?: string }) {
  const [copy, setCopy] = useState('ID 복사')
  const copyId = async () => {
    try {
      await navigator.clipboard.writeText(id)
      setCopy('복사됨')
    } catch {
      setCopy('ID를 선택해 복사해 주세요')
    }
  }
  return (
    <div className="trace-id">
      <code className="mono">{id}</code>
      <button type="button" className="link" onClick={copyId}><span className="sr-only">{name} </span>{copy}</button>
      {href && <a className="link" href={href} target="_blank" rel="noreferrer"><span className="sr-only">{name} </span>Phoenix 열기 ↗</a>}
    </div>
  )
}

function CallRow({ call, log, sub }: { call: CallLog; log: RunLog; sub?: boolean }) {
  const label = call.label ?? `${call.agent_id} · ${call.name}`
  const error = [call.http_status && `HTTP ${call.http_status}`, call.error_code].filter(Boolean).join(' ')
  const model = call.name === 'model'
  const counted = call.input_tokens != null || call.output_tokens != null
  return (
    <tr className={sub ? 'sub' : undefined}>
      <th scope="row">
        {sub && <span className="sr-only">하위 호출 </span>}{label}
        {model && call.model_id && <p>{call.model_id}</p>}
        {model && log.mode === 'anthropic' && <p>{usd(call.cost_usd)}</p>}
      </th>
      <td>{call.status}{error && <p className="err">{error}</p>}</td>
      <td>{call.ms != null ? `${call.ms}ms` : '–'}</td>
      <td>{!model ? '–' : counted ? `${call.input_tokens ?? '미집계'} / ${call.output_tokens ?? '미집계'}` : '미집계'}</td>
      <td>{call.span_id ? <TraceId id={call.span_id} name={label} href={sentLink(log, 'spans', call.span_id)} /> : '–'}</td>
    </tr>
  )
}

const sentLink = (log: RunLog, kind: 'traces' | 'spans', id: string) =>
  log.phoenix === 'sent' ? phoenixLink(log.phoenixUrl, kind, id) : undefined

function RunDetails({ log, took }: { log: RunLog; took?: number }) {
  const steps = log.steps ?? []
  const rows = [
    ...steps.flatMap(s => [{ call: s, sub: false }, ...log.calls.filter(c => c.parent_id === s.span_id).map(call => ({ call, sub: true }))]),
    ...log.calls.filter(c => !steps.some(s => s.span_id === c.parent_id)).map(call => ({ call, sub: false })),
  ]
  return (
    <div className="run-details">
      <p>{modelName[log.mode]} · {log.status}{log.partial && ' · 일부 결과'}{took != null && ` · ${took}ms`}</p>
      {log.reason && <p>{log.reason}</p>}
      {log.roles.length > 0 && <p>{log.roles.join(' → ')}</p>}
      {log.intent && <p>의도 {log.intent} · 허용된 도구 {log.allowedTools?.join(', ') || '없음'}</p>}
      <p>토큰 · 입력 {log.inputTokens ?? '미집계'} / 출력 {log.outputTokens ?? '미집계'}{log.mode === 'anthropic' && ` · 비용 ${usd(log.costUsd)}`}</p>
      <p>Phoenix · {phoenixState[log.phoenix]}</p>
      {log.traceId && <TraceId id={log.traceId} name="실행" href={sentLink(log, 'traces', log.traceId)} />}
      {rows.length > 0 && <table>
        <thead><tr>{['단계', '상태', '시간', '토큰', 'span'].map(h => <th key={h} scope="col">{h}</th>)}</tr></thead>
        <tbody>{rows.map(({ call, sub }, i) => <CallRow key={call.span_id ?? i} call={call} log={log} sub={sub} />)}</tbody>
      </table>}
    </div>
  )
}

type HistoryProps = { messages: ChatMessage[]; progress: ProgressEvent[]; busy: boolean }
function History({ messages, progress, busy }: HistoryProps) {
  const history = messages.filter(m => m.lab).reverse()
  const rows = progressRows(progress, busy)
  return (
    <section>
      <h3>실행 기록</h3>
      {(busy || !!progress.length) && <details open={busy}>
        <summary>{busy ? '실행 중' : '최근 요청의 진행 내역'}</summary>
        <div role="status" className="live-log">
          {rows.length === 0 ? '응답을 기다리는 중' : rows.map((p, i) => (
            <div key={i}>{p.kind === 'model' ? '모델' : '도구'} · {p.name} · {p.label}{p.ms && ' · ' + p.ms}</div>
          ))}
        </div>
      </details>}
      {!busy && !history.length && <p>대화를 시작하면 모델과 도구의 실행 과정이 여기에 표시돼요.</p>}
      {history.map((m, i) => (
        <details key={m.id} open={i === 0 && !busy}>
          <summary>{history.length - i}번째 실행 · {stamp(m.at)}</summary>
          <RunDetails log={m.lab!} took={m.took} />
        </details>
      ))}
    </section>
  )
}

const templates = {
  '정상 견적': '요청하신 견적을 보내드립니다.\n단가 12,000원, 납기 발주 후 14일, 견적 유효기간 30일입니다.',
  '납기 누락': '요청하신 품목의 단가는 12,000원입니다. 견적 유효기간은 30일입니다.',
  '협상 회신': '협의하신 조건에 따라 단가를 11,500원으로 조정합니다. 납기는 발주 후 14일입니다.',
  '직접 작성': '',
}

type Reply = MailText & { targetId: string }
type MailProps = { targets: ReplyTarget[]; busy: boolean; onReply: (reply: Reply) => void }

function Inbox({ targets, busy, onReply }: MailProps) {
  const [selected, setSelected] = useState('')
  const [drafts, setDrafts] = useState<Record<string, MailText>>({})
  const target = targets.find(t => t.id === selected) ?? targets.find(t => !t.reply) ?? targets[0]
  if (!target) return <section><h3>업체 회신</h3><p>견적 요청을 승인해 모의 발송한 업체만 회신을 등록할 수 있어요.</p></section>

  const received = targets.filter(t => t.reply).length
  const draft = target.reply ?? drafts[target.id] ?? { subject: `Re: ${target.subject}`, body: '' }
  const edit = (patch: Partial<MailText>) => setDrafts({ ...drafts, [target.id]: { ...draft, ...patch } })
  const valid = draft.subject.trim() && draft.body.trim()
  const submit = () => {
    if (!busy && valid && !target.reply) onReply({ targetId: target.id, ...draft })
  }

  return (
    <section>
      <h3>업체 회신</h3>
      <p role="status">회신 {received}건 · 대기 {targets.length - received}건</p>
      <label className="field">발송한 메일
        <select value={target.id} onChange={e => setSelected(e.target.value)}>
          {targets.map(t => <option key={t.id} value={t.id}>
            {t.vendor} · {t.kind === 'negotiation' ? '협상' : '견적 요청'} v{t.version}{t.reply && ' · 회신 등록됨'}
          </option>)}
        </select>
      </label>
      <details>
        <summary>발송 원문 · {stamp(target.sentAt)}</summary>
        <p>{target.to}</p><b>{target.subject}</b><p className="mail-content">{target.body}</p>
      </details>
      {target.reply
        ? <><strong>모의 회신 등록됨</strong>
          <p>{target.sampleQuote ? `샘플 단가 ${target.sampleQuote.unitPrice.toLocaleString('ko-KR')}원 · 합성 자료` : '견적 추출 · 도구 연결 전'}</p>
          <b>{draft.subject}</b><p className="mail-content">{draft.body}</p></>
        : <form onSubmit={e => { e.preventDefault(); submit() }}>
            <div className="template-row">
              {Object.entries(templates).map(([label, body]) => (
                <button key={label} type="button" disabled={busy} className="btn btn-sm btn-sec" onClick={() => edit({ body })}>{label}</button>
              ))}
            </div>
            <label className="field">회신 제목<input required maxLength={300} disabled={busy} value={draft.subject} onChange={e => edit({ subject: e.target.value })} /></label>
            <label className="field">회신 본문<textarea required maxLength={20000} disabled={busy} rows={5} placeholder="예시를 고르거나 직접 작성하세요." value={draft.body} onChange={e => edit({ body: e.target.value })} /></label>
            <button className="btn btn-pri" disabled={busy || !valid}>모의 회신 등록</button>
          </form>}
    </section>
  )
}

type LabProps = {
  session: Session | null
  progress: ProgressEvent[]
  busy: boolean
  buyer: boolean
  onReply: (reply: Reply) => void
  onSample: () => void
  onReset: () => void
  error: string
}

export function SessionLab({ session, progress, busy, buyer, onReply, onSample, onReset, error }: LabProps) {
  return <>
    {error && <p role="alert" className="err">{error}</p>}
    <History messages={session?.messages ?? []} progress={progress} busy={busy} />
    {session && <>
      {buyer && session.sample && <Inbox targets={session.targets ?? []} busy={busy} onReply={onReply} />}
      <section>
        <h3>{session.sample ? '샘플 대화' : '현재 대화'}</h3>
        <p>{session.title || '새 대화'}</p>
        {session.canSample && <>
          <p>{session.sample ? '견적 추출 도구 연결 전입니다. 회신 원문을 유지하고 별도 샘플에서 합성 단가로 비교할 수 있어요.' : '연결되지 않은 업무를 별도 샘플에서 이어갈 수 있어요. 현재 대화는 그대로 남아요.'}</p>
          <button className="btn btn-sec" disabled={busy} onClick={onSample}>샘플로 계속</button>
        </>}
        {session.sample && <button className="btn btn-sec btn-danger" onClick={onReset}>이 샘플 초기화</button>}
      </section>
    </>}
  </>
}

export function ModelSelect({ lab, disabled }: { lab: LabSettings; disabled?: boolean }) {
  return (
    <section>
      <label className="field">다음 대화에 사용할 모델
        <select value={lab.mode} disabled={disabled} onChange={e => lab.setMode(e.target.value as ModelMode)}>
          <option value="mock">{modelName.mock}</option>
          <option value="anthropic">{modelName.anthropic}</option>
        </select>
      </label>
      <p>{lab.mode === 'mock' ? '모의 응답과 가상 업무 데이터로 실험해요.' : paidNotice}</p>
    </section>
  )
}
