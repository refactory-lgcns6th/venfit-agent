import type { CSSProperties } from 'react'
import type { SessionSummary, TraceStep } from '../../shared/contract'
import { IconCheck, IconChevronRight } from '../components/Icons'

// '찾는 중' → '찾음'처럼 끝난 단계는 짧은 과거형으로(시안의 '읽음·찾음·만듦')
const VERB: Record<string, string> = { 하는: '함', 찾는: '찾음', 쓰는: '씀', 만드는: '만듦', 읽는: '읽음', 뽑는: '뽑음', 보는: '봄', 모으는: '모음', 고르는: '고름', 맞추는: '맞춤', 보내는: '보냄' }
export const past = (text: string) => {
  const [head, ...rest] = text.split(' · ')
  const m = head.match(/^(.*?)(\S+) 중$/)
  if (!m) return text
  const [, before, w] = m
  const done = VERB[w] ?? (w.endsWith('하는') ? `${w.slice(0, -2)}함` : `${w}함`)
  return [before + done, ...rest].join(' · ')
}
const secs = (ms: number) => (ms < 100 ? '0.1초 미만' : `${(ms / 1000).toFixed(1)}초`)

export type LiveStep = { text: string; at: number; visual?: boolean } // at: 그 단계를 받은 시각(ms). visual: 표·카드를 만드는 단계

// 답을 만드는 동안: 지금 하는 일은 빛이 지나가는 한 줄, 끝난 단계는 걸린 시간과 함께 쌓이고
// 그 아래 '만드는 중' 카드가 테두리를 따라 흐르며 행이 채워지는 모습을 보여 줌
export function WorkLive({ steps }: { steps: LiveStep[] }) {
  const list = steps.length ? steps : [{ text: '요청을 읽는 중', at: Date.now() }]
  const now = list[list.length - 1]
  // 말로만 답할 때는 한 줄 표시만. 표·카드를 만드는 단계가 오면 그때 작업 과정과 만드는 중 카드를 펼침
  const visual = list.some((s) => s.visual)
  return (
    <div className="msg-ai working enter" aria-label="벤핏 작업 과정">
      <span className="ai-mark" aria-hidden="true" />
      <div className="ai-body">
        <div className="work live-head" role="status" aria-live="polite"><span className="shimmer">{now.text}</span></div>
        {visual && <ol className="steps">
          {list.map((s, i) => {
            const active = i === list.length - 1
            return (
              <li key={i} className={`step ${active ? 'now' : 'done'}${i === list.length - 2 ? ' enter' : ''}`}>
                <span className="ic">{!active && <IconCheck />}</span>
                <span className="x">{active ? s.text : past(s.text)}</span>
                <span className="t">{active ? '' : secs(list[i + 1].at - s.at)}</span>
              </li>
            )
          })}
        </ol>}
        {visual && (
          <div className="card drafting enter" aria-hidden="true">
            <div className="card-head"><h4>답 정리하는 중</h4><span className="meta">만드는 중</span></div>
            <div className="tbl-wrap"><table><tbody>
              {[0, 1].map((r) => (
                <tr key={r}>
                  <td><div className="sk" style={{ width: 84 }} /></td>
                  <td><div className="sk" style={{ width: 70, marginLeft: 'auto' }} /></td>
                  <td><div className="sk" style={{ width: 90, marginLeft: 'auto' }} /></td>
                  <td><div className="sk" style={{ width: 140 }} /></td>
                </tr>
              ))}
            </tbody></table></div>
          </div>
        )}
      </div>
    </div>
  )
}

// 답이 끝난 뒤: '무엇을 했는지 · n단계 · 몇 초' 한 줄로 접어 두고, 누르면 단계와 걸린 시간을 펼쳐 봄
export function TraceSummary({ trace, took }: { trace: TraceStep[]; took?: number }) {
  const label = (s: TraceStep) => {
    if (s.state === 'blocked') return s.text + ' 차단'
    if (s.state === 'error') return s.text + ' 오류'
    return past(s.text)
  }
  const what = [...new Set(trace.map(label))].join(' · ')
  return (
    <details className="work">
      <summary><span className="chev"><IconChevronRight /></span><span className="work-what">{what}</span><span className="work-meta">· {trace.length}단계{took ? ` · ${(took / 1000).toFixed(1)}초` : ''}</span></summary>
      <ol className="steps">
        {trace.map((s, i) => (
          <li key={i} className={s.state === 'end' ? 'step done' : 'step'}>
            <span className="ic">{s.state === 'end' && <IconCheck />}</span>
            <span className="x">{label(s)}</span>
            <span className="t">{secs(s.ms)}</span>
          </li>
        ))}
      </ol>
    </details>
  )
}

// 머리줄 안 구매 진행 단계: 끝난 단계는 채운 점, 지금 단계는 이름이 진하고 일하는 중이면 빛이 맥박 침
export function StageBar({ stage, live, held }: { stage: NonNullable<SessionSummary['stage']>; live: boolean; held?: boolean }) {
  return (
    <ol className="stages" aria-label="구매 진행 단계">

      {held && stage.completed?.every(Boolean) && <li className="stage now">보류</li>}
      {stage.steps.map((s, i) => {
        const done = stage.completed?.[i] ?? i <= stage.at
        const now = i === (stage.completed ? stage.completed.indexOf(false) : stage.at + 1)
        return (
          <li key={s} className={`stage${done ? ' done' : now ? ` now${held ? ' held' : live ? ' live' : ''}` : ''}`} style={{ '--i': i } as CSSProperties} aria-current={now ? 'step' : undefined}>
            <i /><span>{s}{now && held ? ' · 보류' : ''}</span>
            <span className="sr">{done ? '끝남' : now ? '지금 단계' : '남음'}</span>
          </li>
        )
      })}
    </ol>
  )
}

// 업체 회신 도착 같은 알림: 오른쪽 위에서 미끄러져 들어오고, 누르면 그 대화로 감
export type Toast = { id: string; title: string; text: string; href: string }
export function Toasts({ items, onClose }: { items: Toast[]; onClose: (id: string) => void }) {
  return (
    <div className="toasts" role="status" aria-live="polite">
      {items.map((t) => (
        <a key={t.id} className="toast" href={t.href} onClick={() => onClose(t.id)}>
          <span className="ai-mark" data-m="completed" aria-hidden="true" />
          <span><b>{t.title}</b>{t.text}</span>
        </a>
      ))}
    </div>
  )
}

// 견적 비교표 위 단가 줄: 최저가 대비 길이, 최저가만 강조색
export function QuoteBars({ rows }: { rows: { cells: string[] }[] }) {
  const won = (s = '') => Number(s.replace(/[^\d]/g, '')) || 0
  const data = rows.map((r) => ({ name: r.cells[0], price: won(r.cells[1]) })).filter((d) => d.price)
  if (data.length < 2) return null
  const min = Math.min(...data.map((d) => d.price))
  const max = Math.max(...data.map((d) => d.price))
  return (
    <div className="card-body">
      <div className="lanes" aria-hidden="true">
        {data.map((d, i) => {
          // 차이가 작아도 보이게 최저가를 40%, 최고가를 60%로 두고 끝 글자 자리를 남김. 실제 차액은 끝 글자로
          const w = 40 + (20 * (d.price - min)) / (max - min || 1)
          return (
            <div key={d.name} className="lane">
              <span className="lane-name">{d.name}</span>
              <div className="lane-track">
                <i className={`lane-bar${d.price === min ? ' best' : ''}`} style={{ width: `${w}%`, animationDelay: `${i * 120}ms` }} />
                <span className="lane-end" style={{ left: `${w}%` }}>{d.price.toLocaleString('ko-KR')}원{d.price > min ? ` · +${(d.price - min).toLocaleString('ko-KR')}원` : ' · 최저'}</span>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

// ERP 전송 성공: 원이 그려지고 체크가 그어짐
export function SuccessMark() {
  return (
    <span className="success-mark" aria-hidden="true">
      <svg width="36" height="36" viewBox="0 0 44 44">
        <circle className="sm-ring" cx="22" cy="22" r="19" fill="none" stroke="currentColor" strokeWidth="2.5" />
        <path className="sm-check" d="M13.5 22.5 19.5 28.5 31 16" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    </span>
  )
}
