import { useCallback, useEffect, useRef, useState } from 'react'
import type { ModelMode, SessionSummary, User } from '../../shared/contract'
import type { SidebarProps } from '../components/Sidebar'
import { api, getUserId, logout, setUserId, toChat, type Turn } from './api'
import { Conversation } from './Conversation'
import { Home } from './Home'
import { Toasts, type Toast } from './Work'

const roleName = { requester: '요청자', buyer: '구매 담당자' } as const

// 로그인: '회사 계정으로 로그인'을 누르면 계정을 고르는 단계(회사 SSO 흉내)
function Login() {
  const [users, setUsers] = useState<User[] | null>(null)
  const [error, setError] = useState('')
  const pick = () => { setError(''); api.users().then(setUsers).catch((e: Error) => setError(e.message)) }
  const choose = (u: User) => { setUserId(u.id); location.hash = '#/home' }

  return (
    <main className="login">
      <section className="login-card">
        <div className="login-brand"><img className="brand-icon" src="/brand/logo/venfit-favicon-32.svg" width={24} height={24} alt="" />Ven:Fit</div>
        <div>
          <h1>{users ? '로그인할 계정을 골라 주세요' : '채팅으로 끝내는 구매 업무'}</h1>
          <p>{users ? 'VDF디스플레이의 모의 계정이에요.' : '구매요청 등록부터 업체 추천, 견적 비교까지 벤핏이 대화 속에서 도와드려요.'}</p>
        </div>
        {users
          ? (
            <ul>
              {users.map((u) => (
                <li key={u.id}>
                  <button type="button" className="login-user" onClick={() => choose(u)}>
                    <b>{u.name} · {roleName[u.role]}</b>
                    <span>{u.dept}</span>
                  </button>
                </li>
              ))}
            </ul>
          )
          : <button type="button" className="btn btn-pri btn-wide" onClick={pick}>회사 계정으로 로그인</button>}
        {error && <p role="alert" className="err">{error}</p>}
      </section>
    </main>
  )
}

// 실험실 설정은 계정 전환 시 초기화한다.
function Workspace({ sessionId }: { sessionId?: string }) {
  const [me, setMe] = useState<User | null>(null)
  const [sessions, setSessions] = useState<SessionSummary[]>([])
  const pending = useRef<{ id: string; turn: Turn } | null>(null)
  const [open, setOpen] = useState(false)
  const [mode, setMode] = useState<ModelMode>('mock')
  const [error, setError] = useState('')
  const lab = { open, setOpen, mode, setMode }

  // 업체 회신이 새로 붙으면 오른쪽 위 알림. 처음 불러올 때는 띄우지 않음
  const [toasts, setToasts] = useState<Toast[]>([])
  const seen = useRef<Map<string, string> | null>(null)
  useEffect(() => {
    const now = new Map(sessions.map((s) => [s.id, s.notice === 'reply' ? s.noticeText ?? '회신' : '']))
    if (seen.current) {
      const fresh = sessions.filter((s) => now.get(s.id) && now.get(s.id) !== seen.current!.get(s.id))
        .map((s) => ({ id: `${s.id}-${now.get(s.id)}`, title: '업체 회신이 도착했어요', text: `${s.title} · ${s.noticeText ?? ''}`, href: `#/c/${encodeURIComponent(s.id)}` }))
      if (fresh.length) {
        setToasts((t) => [...t, ...fresh])
        fresh.forEach((f) => setTimeout(() => setToasts((t) => t.filter((x) => x.id !== f.id)), 7000))
      }
    }
    if (sessions.length) seen.current = now
  }, [sessions])
  const closeToast = (id: string) => setToasts((t) => t.filter((x) => x.id !== id))

  const latest = useRef(0)
  const refresh = useCallback(() => {
    const n = ++latest.current
    api.sessions().then(list => {
      if (n === latest.current) { setSessions(list); setError('') }
    }).catch(e => { if (n === latest.current) setError(e.message) })
  }, [])

  useEffect(() => {
    let live = true
    const uid = getUserId()
    api.users().then((us) => {
      if (!live) return
      const u = us.find((x) => x.id === uid)
      if (u) setMe(u)
      else logout()
    }).catch((e) => { if (live) setError(e.message) })
    refresh()
    addEventListener('focus', refresh)
    return () => { live = false; removeEventListener('focus', refresh) }
  }, [refresh])

  const onSummary = useCallback((s: SessionSummary) => {
    latest.current++
    setSessions((list) => (list.some((x) => x.id === s.id) ? list.map((x) => (x.id === s.id ? s : x)) : [s, ...list]))
  }, [])

  useEffect(() => {
    if (pending.current?.id !== sessionId) pending.current = null
  }, [sessionId])

  const archive = (s: SessionSummary) => api.archive(s.id, !s.archived).then((sum) => {
    onSummary(sum)
    if (sum.archived && me?.id === getUserId() && location.hash === `#/c/${encodeURIComponent(s.id)}`) {
      location.hash = '#/home'
    }
  }).catch(e => setError(e.message))
  const [busyId, setBusyId] = useState<string>()
  const sidebar: SidebarProps = {
    user: me ?? { name: '', dept: '' },
    onLogout: logout,
    sessions,
    currentId: sessionId,
    busyId,
    onArchive: archive,
  }

  const toastLayer = <>
    <Toasts items={toasts} onClose={closeToast} />
    {error && <div className="lab-alert" role="alert">{error} <button type="button" className="link" onClick={() => location.reload()}>다시 불러오기</button></div>}
  </>
  if (!sessionId) {
    return (
      <>{toastLayer}<Home
        sidebar={sidebar}
        lab={lab}
        onStart={(id, turn) => { pending.current = { id, turn }; refresh(); toChat(id) }}
      /></>
    )
  }
  return (
    <>{toastLayer}<Conversation
      key={sessionId}
      id={sessionId}
      role={me?.role}
      lab={lab}
      sidebar={sidebar}
      stampFromList={sessions.find((s) => s.id === sessionId)?.updatedAt}
      takePending={(id) => {
        const p = pending.current
        if (p?.id !== id) return undefined
        pending.current = null
        return p.turn
      }}
      onSummary={onSummary}
      onBusy={(b) => setBusyId(b ? sessionId : undefined)}
      refresh={refresh}
    /></>
  )
}

export function RealApp({ hash }: { hash: string }) {
  const uid = getUserId()
  const sessionId = hash.match(/^#\/c\/([^?]+)/)?.[1]
  let id: string | undefined
  try { id = sessionId && decodeURIComponent(sessionId) } catch { id = undefined }

  useEffect(() => {
    document.title = 'Ven:Fit · 로컬 실험실'
    if (!uid && hash !== '#/login') location.replace('#/login')
    else if (uid && !id && hash !== '#/home' && hash !== '#/login') location.replace('#/home')
  }, [uid, id, hash])

  if (!uid || hash === '#/login') return <Login />
  return <Workspace sessionId={id || undefined} />
}
