import { useState, type CSSProperties } from 'react'
import type { SessionSummary } from '../../shared/contract'
import { flowMode, MODES, savedMode, type Mode } from '../app/mode'
import { IconChevron, IconDots, IconErp, IconPlus } from './Icons'
import { Menu } from './Menu'

export type SidebarProps = {
  user: { name: string; dept: string }
  onNavigate?: () => void
  onLogout: () => void
  sessions: SessionSummary[]
  currentId?: string
  busyId?: string // 지금 벤핏이 답을 만드는 세션
  onArchive: (s: SessionSummary) => void
}

const href = (s: SessionSummary) => `#/c/${encodeURIComponent(s.id)}`
const finished = (s: SessionSummary) => !!s.stage && (s.stage.completed?.every(Boolean) ?? s.stage.at >= s.stage.steps.length - 1)

// 두 번째 줄: PR 번호와 지금 어느 단계인지
const sub = (s: SessionSummary) => {
  const st = s.stage
  const step = !st ? (s.prKey ? '진행 확인' : '새 대화') : finished(s) ? `${st.steps[st.steps.length - 1]} 끝남` : `${st.steps[st.completed ? st.completed.indexOf(false) : st.at + 1]} 단계`
  return { pr: s.prKey, step }
}

function Row({ s, current, live, onArchive }: { s: SessionSummary; current: boolean; live: boolean; onArchive: () => void }) {
  const [menu, setMenu] = useState(false)
  const { pr, step } = sub(s)
  return (
    <div className="conv-row" onContextMenu={(e) => { e.preventDefault(); setMenu(true) }}>
      <a className="conv" href={href(s)} aria-current={current ? 'page' : undefined}>
        <span className="conv-title">{s.sample && !s.title.startsWith('샘플 · ') && <b>샘플 · </b>}{s.title || '새 대화'}</span>
        {live
          ? <i className="conv-live" aria-label="벤핏이 일하는 중" />
          : s.hold ? <span className="conv-note">보류{s.notice === 'reply' && s.noticeText ? ` · ${s.noticeText}` : ''}</span> : s.notice && <span className="conv-note">{s.noticeText ?? { reply: '회신', wait: '승인 대기', check: '확인 필요' }[s.notice]}</span>}
        <span className="conv-sub">{pr && <><span className="mono">{pr}</span> · </>}{step}</span>
      </a>
      <button type="button" className="conv-more" aria-label={`${s.title || '새 대화'} 메뉴`} aria-haspopup="menu" aria-expanded={menu} onClick={() => setMenu(true)}><IconDots /></button>
      {menu && (
        <Menu label="세션 메뉴" onClose={() => setMenu(false)} style={{ top: 'calc(100% - 4px)', right: 4 }}>
          <button role="menuitem" type="button" onClick={() => { setMenu(false); onArchive() }}>{s.archived ? '보관 해제' : '보관함으로 옮기기'}</button>
        </Menu>
      )}
    </div>
  )
}

function Group({ label, list, props, collapsible }: { label: string; list: SessionSummary[]; props: SidebarProps; collapsible?: boolean }) {
  const [open, setOpen] = useState(!collapsible || list.some((s) => s.id === props.currentId))
  if (!list.length) return null
  return (
    <section className="group">
      {collapsible
        ? <h3><button type="button" className="group-toggle" aria-expanded={open} onClick={() => setOpen(!open)}>{label} <IconChevron size={12} /></button></h3>
        : <h3>{label}</h3>}
      {open && list.map((s) => <Row key={s.id} s={s} current={s.id === props.currentId} live={s.id === props.busyId} onArchive={() => props.onArchive(s)} />)}
    </section>
  )
}

function ModeSwitch() {
  const [mode, setMode] = useState<Mode>(savedMode)
  return (
    <div className="mode" role="group" aria-label="화면 모드" style={{ '--i': MODES.findIndex((m) => m.value === mode) } as CSSProperties}>
      <span className="mode-thumb" aria-hidden="true" />
      {MODES.map((m) => (
        <button key={m.value} type="button" aria-pressed={mode === m.value} onClick={(e) => { if (m.value !== mode) { flowMode(m.value, e.currentTarget); setMode(m.value) } }}>{m.label}</button>
      ))}
    </div>
  )
}

// 대화 목록을 날짜가 아니라 '누구 차례인가'로 묶음: 내 차례 → 벤핏이 하는 중 → 끝남 → 보관함
export function Sidebar(props: SidebarProps) {
  const live = [...props.sessions].sort((a, b) => b.updatedAt.localeCompare(a.updatedAt)).filter((s) => !s.archived)
  const mine = live.filter((s) => s.notice && s.id !== props.busyId)
  const done = live.filter((s) => !mine.includes(s) && finished(s) && s.id !== props.busyId)
  const working = live.filter((s) => !mine.includes(s) && !done.includes(s))
  const archived = props.sessions.filter((s) => s.archived)
  const initials = props.user.name.slice(-2)
  return (
    <nav className="side" aria-label="대화 목록" onClick={e => { if ((e.target as Element).closest('a')) props.onNavigate?.() }}>
      <a className="brand" href="#/home" aria-label="벤핏 첫 화면으로"><img className="brand-icon" src="/brand/logo/venfit-favicon-32.svg" width={24} height={24} alt="" />Ven:Fit<small>VDF디스플레이</small></a>
      <a className="new-btn" href="#/home"><IconPlus /> 새 구매요청</a>
      <div className="side-scroll">
        <Group label="내 차례" list={mine} props={props} />
        <Group label="벤핏이 하는 중" list={working} props={props} />
        <Group label="끝남" list={done} props={props} />
        <Group label={`보관함 ${archived.length}`} list={archived} props={props} collapsible />
        {!props.sessions.length && <p className="side-empty">아직 대화가 없어요.</p>}
      </div>
      <span className="side-link"><IconErp /> 모의 ERP · 실제 전송 없음</span>
      <ModeSwitch />
      <div className="me">
        <span className="avatar" aria-hidden="true">{initials}</span>
        <div><b>{props.user.name}</b><span>{props.user.dept}</span></div>
        <button type="button" className="logout" onClick={props.onLogout}>로그아웃</button>
      </div>
    </nav>
  )
}
