import type { ReactNode } from 'react'
import type { CardAction, Verdict as V } from '../../shared/contract'
import { IconCheck } from './Icons'

type Done = { action: string; label: string; by: string; at: string }

export function Card({ title, meta, end, linked, className = '', children }: { title: ReactNode; meta?: ReactNode; end?: ReactNode; linked?: boolean; className?: string; children: ReactNode }) {
  return (
    <section className={`card${linked ? ' linked' : ''}${className ? ` ${className}` : ''}`} aria-label={typeof title === 'string' ? title : undefined}>
      <div className="card-head">
        <h4>{title}</h4>
        {meta && <span className="meta">{meta}</span>}
        {end && <span className="end">{end}</span>}
      </div>
      {children}
    </section>
  )
}

export function KV({ rows }: { rows: [ReactNode, ReactNode, ReactNode?][] }) {
  return (
    <dl className="kv">
      {rows.map(([k, v, note], i) => (
        <div key={i} style={{ display: 'contents' }}>
          <dt>{k}</dt>
          <dd className="num">{v}{note && <small>{note}</small>}</dd>
        </div>
      ))}
    </dl>
  )
}

const btnClass = (kind: CardAction['kind'] | undefined, first: boolean) =>
  kind === 'primary' || (!kind && first) ? 'btn btn-pri' : kind === 'destructive' ? 'btn btn-ghost btn-danger' : 'btn btn-sec'

// 카드 아래 버튼 줄. 처리한 뒤에는 버튼 자리에 '누가 언제 무엇을' 한 줄
export function Actions({ actions, done, busy, onPress, note, stamp, blocked }: { blocked?: (a: CardAction) => boolean; actions: CardAction[]; done?: Done; busy: boolean; onPress: (a: CardAction) => void; note?: ReactNode; stamp: (iso: string) => string }) {
  if (done) {
    return (
      <div className="card-foot done">
        <div className="done-line"><IconCheck size={16} /><b>{done.label}</b><span>{done.by} · {stamp(done.at)}</span></div>
      </div>
    )
  }
  if (!actions.length) return null
  const marked = actions.some((a) => a.kind)
  return (
    <div className="card-foot">
      {actions.map((a, i) => (
        <button key={a.id} type="button" className={btnClass(a.kind, !marked && i === 0)} disabled={busy || blocked?.(a)} onClick={() => onPress(a)}>{a.label}</button>
      ))}
      {note && <span className="note">{note}</span>}
    </div>
  )
}

// 답 아래 '다음 할 일': 첫 버튼이 추천
export function NextStep({ question, actions, busy, onSend }: { question?: string; actions: string[]; busy: boolean; onSend: (text: string) => void }) {
  return (
    <div className="next">
      {question && <p>{question}</p>}
      <div className="next-row">
        {actions.map((a, i) => (
          <button key={a} type="button" className={`btn btn-sm ${i === 0 ? 'btn-pri' : 'btn-sec'}`} disabled={busy} onClick={() => onSend(a)}>{a}</button>
        ))}
      </div>
    </div>
  )
}

const verdictText: Record<V, [string, string]> = { ok: ['ok', '적합'], fail: ['risk', '부적합'], unknown: ['unk', '확인 필요'] }
export function Verdict({ v, text }: { v: V; text?: string }) {
  const [cls, label] = verdictText[v]
  return <span className={`v ${cls}`}>{text ?? label}</span>
}

const evText: Record<V, string> = { ok: '맞음', fail: '안 맞음', unknown: '근거 없음' }
export function Evidence({ title, verdict, quote, source }: { title: string; verdict: V; quote?: string; source?: string }) {
  return (
    <div className="ev">
      <div className="ev-top">{title}<Verdict v={verdict} text={evText[verdict]} /></div>
      {quote && <p className="quote">{quote}</p>}
      {source && <cite>{source}</cite>}
    </div>
  )
}
