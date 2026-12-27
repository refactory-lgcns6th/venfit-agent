import { useEffect, useRef, useState, type CSSProperties } from 'react'
import { MASCOT, WORDMARK } from './intro-svg'

const HOLD = 1450 // 마스코트·로고가 다 나오고 머무는 시간
const FLY = 750 // 마스코트가 화면 속 자리로 날아가는 시간, 착지 튕김 300ms까지 약 2.5초

const FLAKES = Array.from({ length: 48 }, () => ({
  '--x': `${Math.random() * 100}%`,
  '--s': `${3 + Math.random() * 4}px`,
  '--o': 0.45 + Math.random() * 0.55,
  '--d': `${5 + Math.random() * 5}s`,
  '--delay': `${-Math.random() * 10}s`,
  '--drift': `${(Math.random() * 2 - 1) * 40}px`,
}) as CSSProperties)

// 화면에 보이는 마스코트 중 가장 아래 것(대화면 최근 답, 첫 화면이면 인사 위)
const seat = () => [...document.querySelectorAll<HTMLElement>('#root .ai-mark')].reverse()
  .find((el) => { const r = el.getBoundingClientRect(); return r.width > 0 && r.top >= 0 && r.bottom <= innerHeight }) ?? null

// 서비스 화면에 들어올 때(새로고침·앱 실행·로그인) 한 번 뜨는 인트로: 눈 내리는 배경에서 마스코트·로고가 나오고,
// 서비스 화면이 가운데서 스르륵 나타나는 동안 마스코트가 화면 속 자기 자리로 출근함
export function Intro() {
  const [done, setDone] = useState(() => matchMedia('(prefers-reduced-motion: reduce)').matches)
  const box = useRef<HTMLDivElement>(null)
  const mascot = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (done) return
    const root = document.documentElement
    root.dataset.intro = 'hold'
    let target: HTMLElement | null = null
    const leave = setTimeout(() => {
      const m = mascot.current!
      target = seat()
      const from = m.getBoundingClientRect() // 화면이 움직이기 전에 재야 자리 좌표가 맞음
      const to = target?.getBoundingClientRect()
      box.current!.classList.add('leaving')
      root.dataset.intro = 'enter'
      if (target && to) {
        target.style.visibility = 'hidden'
        const dx = to.left + to.width / 2 - (from.left + from.width / 2)
        const dy = to.top + to.height / 2 - (from.top + from.height / 2)
        const s = to.width / from.width
        m.animate([
          { transform: 'none' },
          { transform: `translate(${dx * 0.45}px, ${dy * 0.45 - 48}px) scale(${(1 + s) / 2})`, offset: 0.45 },
          { transform: `translate(${dx}px, ${dy}px) scale(${s})` },
        ], { duration: FLY, easing: 'cubic-bezier(.45,0,.2,1)', fill: 'forwards' })
      } else {
        m.animate([{ opacity: 1 }, { opacity: 0, transform: 'scale(.7)' }], { duration: 400, easing: 'ease-in', fill: 'forwards' })
      }
    }, HOLD)
    const land = setTimeout(() => {
      if (target) { target.style.visibility = ''; target.animate([{ transform: 'scale(1.25)' }, { transform: 'scale(.92)', offset: 0.55 }, { transform: 'none' }], { duration: 300, easing: 'ease-out' }) }
      delete root.dataset.intro
      setDone(true)
    }, HOLD + FLY)
    return () => { clearTimeout(leave); clearTimeout(land); delete root.dataset.intro; if (target) target.style.visibility = '' }
  }, [done])

  if (done) return null
  return (
    <div className="intro" ref={box} role="img" aria-label="Ven:Fit">
      <div className="intro-bg" aria-hidden="true">
        {FLAKES.map((f, i) => <i key={i} style={f} />)}
      </div>
      <div className="intro-stage">
        <div className="intro-mascot" ref={mascot} dangerouslySetInnerHTML={{ __html: MASCOT }} />
        <div className="intro-brand" dangerouslySetInnerHTML={{ __html: WORDMARK }} />
      </div>
    </div>
  )
}
