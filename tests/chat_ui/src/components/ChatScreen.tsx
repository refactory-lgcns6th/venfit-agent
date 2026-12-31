import { useEffect, useRef, useState, type ReactNode } from 'react'
import { ModelSelect, type LabSettings } from '../app/Lab'
import { Composer } from './Composer'
import { IconClose, IconPanel } from './Icons'
import { Sidebar, type SidebarProps } from './Sidebar'

export type PanelSpec = { title: string; body: ReactNode }

type Props = {
  lab: LabSettings
  experiment?: ReactNode
  sidebar: SidebarProps
  header: ReactNode // 머리줄 왼쪽(제목·PR 번호·날짜)
  stages?: ReactNode // 머리줄 오른쪽 구매 진행 단계
  children: ReactNode // 대화 열
  sample?: boolean
  drafts?: boolean // 샘플에서도 견적요청 메일은 모델이 작성함
  home?: boolean // 첫 화면 여백
  chips?: string[]
  predictions?: string[]
  ghostWhenEmpty?: boolean
  placeholder?: string
  working?: boolean
  composerDisabled?: boolean
  onSend: (text: string) => void | false
  onStop?: () => void // 일하는 중 멈추기
  above?: ReactNode // 칩 위 한 줄 안내(연결 오류 등)
  note?: string // 입력창 아래 안내
  panel?: PanelSpec | null
  onClosePanel?: () => void
  onTogglePanel?: () => void // 패널을 열 수 있는 대상이 있을 때만
}

// 뼈대: 사이드바 | 본문(머리줄 · 대화 · 입력창) | 상세 패널
export function ChatScreen(p: Props) {
  const [fill, setFill] = useState<{ text: string; n: number }>()
  const [navigation, setNavigation] = useState(false)
  const { lab } = p
  const panelOpen = lab.open || !!p.panel
  const toggle = useRef<HTMLButtonElement>(null)
  const panelClose = useRef<HTMLButtonElement>(null)
  const menu = useRef<HTMLButtonElement>(null)
  const closePanel = () => {
    if (lab.open) lab.setOpen(false)
    else p.onClosePanel?.()
    toggle.current?.focus()
  }
  useEffect(() => {
    if (panelOpen && matchMedia('(max-width: 1120px)').matches) panelClose.current?.focus()
  }, [panelOpen, lab.open])
  return (
    <div className={`app${panelOpen ? '' : ' no-panel'}${navigation ? ' show-nav' : ''}`} onKeyDown={e => {
      if (e.key !== 'Escape' || e.defaultPrevented || (e.target as Element).closest('[role=menu]')) return
      if (navigation) { setNavigation(false); menu.current?.focus() }
      else if (panelOpen) closePanel()
    }}>
      {navigation && <button type="button" className="nav-backdrop" aria-label="목록 닫기" onClick={() => setNavigation(false)} />}
      <Sidebar {...p.sidebar} onNavigate={() => setNavigation(false)} />
      <main className="main">
        <header className="top">
          <button className="btn btn-ghost btn-ico nav-open" ref={menu} type="button" aria-label="대화 목록 열기" aria-expanded={navigation} onClick={() => setNavigation(true)}>
            <svg width="18" height="18" viewBox="0 0 18 18" stroke="currentColor" strokeWidth="1.5" aria-hidden="true"><path d="M1 3h16M1 9h16M1 15h16"/></svg>
          </button>
          <div className="top-title">{p.header}</div>
          {p.stages}
          <div className="top-actions">
            {p.onTogglePanel && <button type="button" className="btn btn-ghost btn-ico" aria-label="상세 패널" aria-pressed={!!p.panel && !lab.open} onClick={() => {
              lab.setOpen(false)
              if (!lab.open || !p.panel) p.onTogglePanel?.()
            }}><IconPanel /></button>}
            <button type="button" ref={toggle} className="btn btn-ghost btn-sm lab-toggle" aria-expanded={lab.open} aria-controls="lab" onClick={() => lab.setOpen(!lab.open)}>
              실험실{(!p.sample || p.drafts) && lab.mode === 'anthropic' && <b>유료</b>}
            </button>
          </div>
        </header>
        <div className="thread">
          <div className={`col${p.home ? ' home' : ''}`}>{p.children}</div>
        </div>
        <div className="dock"><div className="dock-in">
          {p.above}
          {!!p.chips?.length && (
            <div className="chips" aria-label="추천 문장">
              {p.chips.slice(0, 3).map((c) => <button key={c} type="button" className="chip" onClick={() => setFill({ text: c, n: (fill?.n ?? 0) + 1 })}>{c}</button>)}
            </div>
          )}
          <Composer
            predictions={p.predictions ?? p.chips ?? []}
            ghostWhenEmpty={p.ghostWhenEmpty}
            placeholder={p.placeholder}
            working={p.working}
            disabled={p.composerDisabled}
            fill={fill}
            onSend={p.onSend}
            onStop={p.onStop}
          />
          {p.note && <p className="dock-note">{p.note}</p>}
        </div></div>
      </main>
      {p.panel && (
        <aside className="panel" hidden={lab.open} aria-label={p.panel.title}>
          <div className="panel-head">
            <h2>{p.panel.title}</h2>
            <button type="button" className="btn btn-ghost btn-ico" ref={!lab.open ? panelClose : undefined} aria-label="패널 닫기" onClick={closePanel}><IconClose /></button>
          </div>
          <div className="panel-body">{p.panel.body}</div>
        </aside>
      )}
      <aside id="lab" hidden={!lab.open} className="panel lab" aria-label="실험실">
        <div className="panel-head">
          <h2>실험실</h2>
          <button type="button" ref={lab.open ? panelClose : undefined} className="btn btn-ghost btn-ico" aria-label="실험실 닫기" onClick={closePanel}><IconClose /></button>
        </div>
        <div className="panel-body">
          {p.sample && <section><h3>샘플 · 모의 업무</h3><p>{p.drafts ? '견적요청 메일을 작성할 때만 모델을 호출해요.' : '이 대화에서는 모델을 호출하지 않아요.'} 원본의 실행 기록은 아래에서 확인할 수 있어요.</p></section>}
          {(!p.sample || p.drafts) && <ModelSelect lab={lab} disabled={p.composerDisabled} />}
          {p.experiment ?? <p>대화를 열면 실행 기록, 모의 회신, 샘플과 초기화 기능을 확인할 수 있어요.</p>}
        </div>
      </aside>
    </div>
  )
}
