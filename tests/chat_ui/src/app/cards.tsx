import { useState, type CSSProperties, type ReactNode } from 'react'
import type { Card as CardData, CardAction } from '../../shared/contract'
import { IconChevronRight } from '../components/Icons'
import { Actions, Card, Evidence, KV, Verdict } from '../components/ui'
import { stamp, toChat } from './api'
import { QuoteBars, SuccessMark } from './Work'

// 상세 패널에 띄울 대상. 내용은 늘 최신 카드에서 다시 그림(카드가 갱신돼도 패널이 따라감)
export type PanelRef = { cardId: string; key: string }

type Props = {
  card: CardData
  busy: boolean
  held?: boolean
  panel: PanelRef | null
  onAct: (cardId: string, action: string, payload?: unknown) => void
  onSend: (text: string) => void
  onPanel: (p: PanelRef) => void
}

const numeric = (v: string) => /^[\d,.\s]+(원|일|EA|%)?$/.test(v.trim()) || /^[—-]$/.test(v.trim())
const statusText = (s: string) => (s === 'ok' || s === '확인' ? <span className="v ok">확인</span> : s === 'unknown' || s === '미확인' ? <span className="v unk">미확인</span> : s)

// 첫 화면 '내 차례'와 briefing 카드가 같이 쓰는 목록. 누르면 그 문장을 보냄
export function BriefList({ items, busy, onSend }: { items: { title: string; sub: string; action: string; send: string; sessionId?: string }[]; busy: boolean; onSend: (text: string) => void }) {
  return (
    <ul className="brief">
      {items.map((t, i) => (
        <li key={`${t.title}-${i}`}>
          <button type="button" className="todo-row" disabled={busy} onClick={() => t.sessionId ? toChat(t.sessionId) : onSend(t.send)}>
            <div><b className="num">{t.title}</b><span className="num">{t.sub}</span></div>
            {t.action && <em>{t.action} <IconChevronRight /></em>}
          </button>
        </li>
      ))}
    </ul>
  )
}

function Vendors({ card: c, busy, panel, onAct, onPanel }: Props & { card: Extract<CardData, { type: 'vendors' }> }) {
  const [picked, setPicked] = useState(() => new Set(c.rows.filter((r) => r.selected).map((r) => r.code)))
  const hasCheck = c.actions.some(a => a.id === 'rfq') && c.rows.some((r) => r.selectable)
  // columns가 업체·판정까지 담아 오면 그대로, cells 머리글만 오면 앞 두 열을 붙임
  const head = c.columns.length === (c.rows[0]?.cells.length ?? 0) + 2 ? c.columns.slice(2) : c.columns
  const open = (code: string) => onPanel({ cardId: c.id, key: code })
  const toggle = (code: string) => { const n = new Set(picked); if (n.has(code)) n.delete(code); else n.add(code); setPicked(n) }
  const right = head.map((_, i) => c.rows.every((r) => numeric(r.cells[i] ?? '')))
  return (
    <Card title={c.title} meta={c.meta} linked={panel?.cardId === c.id}>
      <div className="tbl-wrap">
        <table>
          <thead>
            <tr>
              {hasCheck && <th style={{ width: 40 }}><span className="sr">견적 요청 선택</span></th>}
              <th>업체</th><th>판정</th>
              {head.map((h, i) => <th key={h} className={right[i] ? 'r' : undefined}>{h}</th>)}
              <th><span className="sr">근거</span></th>
            </tr>
          </thead>
          <tbody>
            {c.rows.map((r) => {
              const shown = panel?.cardId === c.id && panel.key === r.code
              return (
                <tr key={r.code} className={`click${shown ? ' on' : ''}${r.verdict === 'fail' ? ' dim' : ''}`} onClick={() => open(r.code)}>
                  {hasCheck && (
                    <td onClick={(e) => e.stopPropagation()}>
                      {r.selectable && <input className="chk" type="checkbox" aria-label={`${r.name} 견적 요청`} checked={picked.has(r.code)} disabled={busy} onChange={() => toggle(r.code)} />}
                    </td>
                  )}
                  <td className="vname"><b>{r.name}</b>{r.sub && <span>{r.sub}</span>}</td>
                  <td><Verdict v={r.verdict} /></td>
                  {r.cells.map((v, i) => <td key={i} className={right[i] ? 'r num' : i === r.cells.length - 1 ? 'why' : v.length <= 14 ? 'nw' : undefined}>{v}</td>)}
                  <td><button type="button" className="link" aria-pressed={shown} aria-label={`${r.name} 근거 보기`} onClick={(e) => { e.stopPropagation(); open(r.code) }}>근거</button></td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <Actions actions={c.actions} done={c.done} busy={busy || !picked.size} stamp={stamp} onPress={(a) => onAct(c.id, a.id, { selected: [...picked] })} note={!c.done && hasCheck ? `${picked.size}곳 선택` : undefined} />
      {hasCheck && c.done && <div className="card-foot"><button type="button" className="btn btn-sec" disabled={busy || !picked.size || c.rows.every((row) => row.selected === picked.has(row.code))} onClick={() => onAct(c.id, 'rfq', { selected: [...picked] })}>업체 선택 변경</button></div>}
    </Card>
  )
}

function Mail({ card: c, busy, held, panel, onAct, onPanel }: Props & { card: Extract<CardData, { type: 'mail' }> }) {
  const [draft, setDraft] = useState<{ to: string; subject: string; body: string } | null>(null)
  const shown = panel?.cardId === c.id
  const summary = c.body.split('\n').find((l) => l.trim()) ?? ''
  const state = { approved: '승인함', sent: '보냄', rejected: '거절함', cancelled: '취소됨', draft: '' }[c.status]
  if (draft && c.actions.some(a => a.id === 'edit')) {
    const set = (k: keyof typeof draft) => (e: { target: { value: string } }) => setDraft({ ...draft, [k]: e.target.value })
    const id = `mail-${c.id}`
    return (
      <Card title={`${c.vendor} · 메일 고치기`} meta={`v${c.version} · 저장 전`}>
        <form onSubmit={(e) => { e.preventDefault(); onAct(c.id, 'edit', { ...draft, version: c.version }) }}>
          <div className="card-body stack">
            <div className="field"><label htmlFor={`${id}-to`}>받는 사람</label><input id={`${id}-to`} type="email" required value={draft.to} onChange={set('to')} /></div>
            <div className="field"><label htmlFor={`${id}-subject`}>제목</label><input id={`${id}-subject`} type="text" required value={draft.subject} onChange={set('subject')} /></div>
            <div className="field"><label htmlFor={`${id}-body`}>본문</label><textarea id={`${id}-body`} rows={12} required value={draft.body} onChange={set('body')} /></div>
          </div>
          <div className="card-foot">
            <button type="submit" className="btn btn-pri" disabled={busy}>저장</button>
            <button type="button" className="btn btn-sec" onClick={() => setDraft(null)}>취소</button>
            <span className="note">저장 후 v{c.version + 1}을 다시 승인해야 모의 발송돼요.</span>
          </div>
        </form>
      </Card>
    )
  }
  return (
    <Card
      title={c.title}
      meta={state && !c.done ? state : undefined}
      linked={shown}
      end={shown ? <span className="muted">오른쪽에 전문</span> : <button type="button" className="link" onClick={() => onPanel({ cardId: c.id, key: 'mail' })}>전문 보기</button>}
    >
      <div className="card-body"><KV rows={[['받는 사람', c.to], ['제목', c.subject], ['본문', summary]]} /></div>
      {c.previousApproval && <div className="card-body">
        v{c.previousApproval.version} 승인 무효{c.previousApproval.nextVersion ? c.status === 'sent' ? ` · v${c.version} 승인함` : ` · v${c.previousApproval.nextVersion} 재승인 필요` : ' · 업체 선택에서 제외됨'}
      </div>}
      <Actions
        actions={c.actions}
        done={c.done}
        busy={busy}
        stamp={stamp}
        blocked={(a) => !!held && a.id === 'approve'}
        note={held ? '보류 중이라 보낼 수 없어요.' : undefined}
        onPress={(a: CardAction) => (a.id === 'edit' ? setDraft({ to: c.to, subject: c.subject, body: c.body }) : onAct(c.id, a.id, { version: c.version }))}
      />
      {c.status === 'sent' && c.actions.some((action) => action.id === 'edit') && <div className="card-foot">
        <button type="button" className="btn btn-sec" disabled={busy} onClick={() => setDraft({ to: c.to, subject: c.subject, body: c.body })}>새 버전 작성</button>
      </div>}
    </Card>
  )
}

function Handoff({ card: c, busy, held, onAct }: Props & { card: Extract<CardData, { type: 'bundle' }> }) {
  const [selected, setSelected] = useState('')
  const [scope, setScope] = useState<string[]>([])
  const [reason, setReason] = useState('')
  const valid = selected && scope.length && reason.trim()
  return (
    <Card title={c.title} meta={c.meta} className="decide">
      <div className="tbl-wrap">
        <table>
          <thead><tr><th>업체 · 최종 견적</th><th>선정</th><th>ERP 전송</th></tr></thead>
          <tbody>
            {c.offers?.map(o => (
              <tr key={o.code}>
                <td>{o.name} · v{o.version}</td>
                <td><input type="radio" name={c.id} aria-label={`${o.name} 선정`} checked={selected === o.code} disabled={busy} onChange={() => setSelected(o.code)} /></td>
                <td><input type="checkbox" className="chk" aria-label={`${o.name} ERP 전송`} checked={scope.includes(o.code)} disabled={busy}
                  onChange={e => setScope(e.target.checked ? [...scope, o.code] : scope.filter(code => code !== o.code))} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="card-body">
        <label className="field">선정 사유
          <textarea required rows={2} disabled={busy} value={reason} onChange={e => setReason(e.target.value)} />
        </label>
      </div>
      <Actions actions={c.actions} busy={busy} stamp={stamp}
        blocked={a => a.id === 'approve' && (!valid || !!held)}
        onPress={a => onAct(c.id, a.id, a.id === 'approve' ? { selected, scope, reason: reason.trim() } : undefined)}
        note="선정 업체와 사유는 벤핏에만 저장해요. 체크한 견적만 모의 ERP에 보내요." />
    </Card>
  )
}

const lawLevel = { 위험: 'risk', 주의: 'warn', '판단 불가': 'unk', '해당 없음': 'ok' } as const

export function CardView(p: Props) {
  const { card: c, busy, panel, onAct, onSend, onPanel } = p
  switch (c.type) {
    case 'kv':
      if (!c.rows.some((r) => r.status)) return <Card title={c.title} meta={c.meta}><div className="card-body"><KV rows={c.rows.map((r) => [r.label, r.value, r.note])} /></div></Card>
      return (
        <Card title={c.title} meta={c.meta}>
          <div className="card-body">
            <dl className="kv with-status">
              {c.rows.map((r, i) => (
                <div key={i} style={{ display: 'contents' }}>
                  <dt>{r.label}</dt>
                  <dd className="num">{r.value}{r.note && <small>{r.note}</small>}</dd>
                  <dd>{r.status ? statusText(r.status) : ''}</dd>
                </div>
              ))}
            </dl>
          </div>
        </Card>
      )
    case 'erp_item':
    case 'bundle':
      if (c.type === 'bundle' && c.offers && !c.done) return <Handoff {...p} card={c} />
      return (
        <Card title={c.title} meta={c.meta} className={c.type === 'bundle' && !c.done ? 'decide' : ''}>
          <div className="card-body"><KV rows={c.rows.map((r) => [r.label, r.value, r.note])} /></div>
          <Actions actions={c.actions} done={c.done} busy={busy} stamp={stamp} onPress={(a) => onAct(c.id, a.id)} />
        </Card>
      )
    case 'vendors':
      return <Vendors key={c.rows.filter(r => r.selected).map(r => r.code).join(',')} {...p} card={c} />
    case 'mail':
      return <Mail key={c.version} {...p} card={c} />
    case 'table': {
      const hasSrc = c.rows.some((r) => r.source)
      const compare = c.title.startsWith('견적 비교') && c.columns[1] === '단가'
      const right = c.columns.map((_, i) => i > 0 && c.rows.every((r) => numeric(r.cells[i] ?? '')))
      return (
        <Card title={c.title} meta={c.meta} linked={panel?.cardId === c.id}>
          {compare && <QuoteBars rows={c.rows} />}
          <div className="tbl-wrap">
            <table className="num">
              <thead><tr>{c.columns.map((h, i) => <th key={h} className={right[i] ? 'r' : undefined}>{h}</th>)}{hasSrc && <th><span className="sr">원본</span></th>}</tr></thead>
              <tbody>
                {c.rows.map((r, i) => {
                  const shown = panel?.cardId === c.id && panel.key === String(i)
                  return (
                    <tr key={i} className={`${r.source ? 'click' : ''}${shown ? ' on' : ''}`} onClick={r.source ? () => onPanel({ cardId: c.id, key: String(i) }) : undefined}>
                      {r.cells.map((v, j) => (
                        <td key={j} className={right[j] ? 'r' : j === 0 ? 'vname' : v.length <= 14 ? 'nw' : undefined}>
                          {j === 0 ? <><b>{v}</b>{compare && <span className={i === 0 ? 'rank' : undefined}>{i + 1}순위</span>}</> : v}
                        </td>
                      ))}
                      {hasSrc && (
                        <td>{r.source && <button type="button" className="link" aria-pressed={shown} aria-label={`${r.cells[0] ?? ''} 원본 보기`} onClick={(e) => { e.stopPropagation(); onPanel({ cardId: c.id, key: String(i) }) }}>원본</button>}</td>
                      )}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          {!!c.notes?.length && <div className="card-note num">{c.notes.map((n, i) => <div key={i}>{n}</div>)}</div>}
        </Card>
      )
    }
    case 'result':
      return (
        <Card title={c.title}>
          <div className="card-body stack">
            <div className="result-head">
              {c.tone === 'ok' ? <SuccessMark /> : <span className="v risk">실패</span>}
            </div>
            <KV rows={c.rows.map((r) => [r.label, r.value])} />
            {c.note && <span className="muted" style={{ fontSize: 13 }}>{c.note}</span>}
          </div>
        </Card>
      )
    case 'human_check':
      return (
        <Card title={c.title}>
          <div className="card-body stack">
            <KV rows={c.rows.map((r) => [r.label, r.danger ? <span style={{ color: 'var(--risk)' }}>{r.value}</span> : r.value])} />
            {!!c.options.length && (
              <dl className="options">
                {c.options.map((o) => <div key={o.label} style={{ display: 'contents' }}><dt>{o.label}</dt><dd>{o.desc}</dd></div>)}
              </dl>
            )}
          </div>
          <Actions actions={c.actions} done={c.done} busy={busy} stamp={stamp} onPress={(a) => onAct(c.id, a.id)} />
        </Card>
      )
    case 'legal': {
      const count = (['위험', '주의', '판단 불가', '해당 없음'] as const).map((l) => [l, c.items.filter((x) => x.level === l).length] as const).filter(([, n]) => n)
      return (
        <Card title={c.title} meta="AI 제안" end={count.length ? <span className="muted">{count.map(([l, n]) => `${l} ${n}`).join(' · ')}</span> : undefined}>
          <div className="card-body">
            <ul className="laws">
              {c.items.map((r, i) => (
                <li key={i} className="law">
                  <span className={`v ${lawLevel[r.level]}`}>{r.level}</span>
                  <div>
                    <b>{r.article}</b>
                    <p>{r.why}</p>
                    {r.quote && <details><summary>조문 보기</summary><p className="quote">“{r.quote}”</p></details>}
                    <cite>{r.source}</cite>
                  </div>
                </li>
              ))}
            </ul>
          </div>
          {c.note && <div className="card-note">{c.note}</div>}
        </Card>
      )
    }
    case 'progress': {
      const done = c.steps.filter((x) => x.state === 'done').length
      return (
        <Card title={c.title} meta={c.meta}>
          <div className="card-body">
            <div className="progress-meter" role="img" aria-label={`${c.steps.length}단계 중 ${done}단계 끝남`}>
              <span className={done === c.steps.length ? 'full' : c.held ? 'held' : ''} style={{ width: `${(done / c.steps.length) * 100}%` }} />
            </div>
            <ol className="progress-steps">
              {c.steps.map((x, i) => (
                <li key={x.label} className={`p-step ${x.state}${x.state === 'now' && c.held ? ' held' : ''}`} style={{ '--i': i } as CSSProperties} aria-current={x.state === 'now' ? 'step' : undefined}>
                  <i aria-hidden="true" />
                  <strong>{x.label}</strong>
                  <span className="p-when num">{x.at ?? (x.state === 'now' ? (c.held ? '멈춤' : '진행 중') : '')}</span>
                  {x.note && <small>{x.note}</small>}
                </li>
              ))}
            </ol>
          </div>
        </Card>
      )
    }
    case 'briefing':
      return (
        <Card title={c.title} meta={c.meta}>
          <div className="card-body"><BriefList items={c.items} busy={busy} onSend={onSend} /></div>
        </Card>
      )
  }
}

// 상세 패널 제목·본문. 카드나 대상이 사라졌으면 null
export function panelFor(card: CardData | undefined, key: string): { title: string; body: ReactNode } | null {
  if (card?.type === 'vendors') {
    const r = card.rows.find((x) => x.code === key)
    if (!r) return null
    return {
      title: '업체 근거',
      body: (
        <>
          <div className="panel-sum"><b>{r.name}</b>{r.sub && <span>{r.sub}</span>}</div>
          <div className="verdict-box"><Verdict v={r.verdict} />{r.summary && <p>{r.summary}</p>}</div>
          {r.evidence?.length
            ? <><p className="panel-sec">근거 {r.evidence.length}건</p>{r.evidence.map((e, i) => <Evidence key={i} {...e} />)}</>
            : <p className="muted" style={{ margin: 0, fontSize: 13 }}>모은 근거가 아직 없어요.</p>}
        </>
      ),
    }
  }
  if (card?.type === 'mail') {
    return {
      title: '메일 전문',
      body: (
        <>
          <div className="panel-sum"><b>{card.vendor} · 초안 v{card.version}</b><span>받는 사람 {card.to}</span></div>
          <div className="doc"><p><b>{card.subject}</b></p><p style={{ whiteSpace: 'pre-line', marginTop: 10 }}>{card.body}</p></div>
        </>
      ),
    }
  }
  if (card?.type === 'table') {
    const src = card.rows[Number(key)]?.source
    if (!src) return null
    return {
      title: '견적 원본',
      body: (
        <>
          <div className="panel-sum"><b>{src.title}</b><span>{card.rows[Number(key)].cells[0]}</span></div>
          <div className="doc num">{src.lines.map((line, i) => <p key={i}>{line}</p>)}</div>
        </>
      ),
    }
  }
  return null
}
