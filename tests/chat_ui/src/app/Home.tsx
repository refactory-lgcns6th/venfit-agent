import { useEffect, useRef, useState } from 'react'
import type { Home as HomeData } from '../../shared/contract'
import { ChatScreen } from '../components/ChatScreen'
import type { SidebarProps } from '../components/Sidebar'
import type { LabSettings } from './Lab'
import { anthropicNote, api, confirmTurn, stamp, type Turn } from './api'
import { BriefList } from './cards'
import { FlowText } from './FlowText'

// 인사의 이름 부분('박민수 님,')만 굵고 진하게, 나머지는 한 단계 옅게 흘려 보여 줌
function Greeting({ text, name }: { text: string; name: string }) {
  const i = name ? text.indexOf(name) : -1
  const comma = i < 0 ? -1 : text.indexOf(',', i)
  if (i !== 0 || comma < 0) return <FlowText text={text} />
  return <><b className="hello-name">{text.slice(0, comma + 1)}</b> <span className="hello-rest"><FlowText text={text.slice(comma + 1).trim()} /></span></>
}

const today = () => new Date().toLocaleDateString('ko-KR', { month: 'long', day: 'numeric', weekday: 'long', timeZone: 'Asia/Seoul' })

// 새 대화 첫 화면: 인사 한 줄, 내 차례 목록, 추천 칩과 입력창
export function Home({ sidebar, onStart, lab }: { sidebar: SidebarProps; lab: LabSettings; onStart: (sessionId: string, turn: Turn) => void }) {
  const [home, setHome] = useState<HomeData | null>(null)
  const [at, setAt] = useState('')
  const [error, setError] = useState('')
  const [starting, setStarting] = useState(false)

  const active = useRef(false)
  useEffect(() => {
    active.current = true
    let live = true
    const load = () => api.home().then(data => {
      if (live) { setHome(data); setAt(new Date().toISOString()); setError('') }
    }).catch(e => { if (live) setError(e.message) })
    load()
    addEventListener('focus', load)
    return () => { live = false; active.current = false; removeEventListener('focus', load) }
  }, [])

  const start = (text: string) => {
    if (starting || !text.trim()) return false
    const turn = confirmTurn(text.trim(), lab.mode)
    if (!turn) return false
    setStarting(true)
    setError('')
    api.createSession().then(s => {
      if (active.current) onStart(s.id, turn)
    }).catch(e => {
      if (active.current) { setError(e.message); setStarting(false) }
    })
  }

  const buyer = home?.user.role === 'buyer'

  return (
    <ChatScreen
      sidebar={sidebar}
      lab={lab}
      header={<span className="top-meta">{today()}</span>}
      home
      note={lab.mode === 'anthropic' ? anthropicNote : '로컬 실험실 · 메일 발송과 ERP 전송은 모의로 진행돼요.'}
      chips={home?.chips ?? []}
      predictions={home?.chips ?? []}
      placeholder=""
      composerDisabled={starting}
      onSend={start}
      above={error && <div className="warn-box" role="alert">{error}</div>}
    >
      {home && (
        <>
          <div className="hello enter">
            <span className="ai-mark hello-mark" aria-hidden="true" />
            <h2><Greeting text={home.greeting} name={home.user.name} /></h2>
            <p className="num">{stamp(at)} 기준</p>
          </div>
          {home.items.length > 0 && (
            <section className="todo enter" style={{ animationDelay: '60ms' }}>
              <h3>{buyer ? '내 차례' : '최근 내 요청'}</h3>
              <BriefList items={home.items} busy={starting} onSend={start} />
            </section>
          )}
        </>
      )}
    </ChatScreen>
  )
}
