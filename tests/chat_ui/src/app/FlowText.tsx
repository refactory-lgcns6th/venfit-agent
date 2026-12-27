import { useEffect, useState } from 'react'

const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches
const TAIL = 8 // 앞쪽 끝에서 점점 옅어지는 글자 수

// 새로 도착한 답을 글자 단위로 흘려 보여 줌(Claude·Gemini 앱처럼 생성되는 느낌). 답은 이미 다 받은 상태라 화면 효과만 냄
export function FlowText({ text, onTick, onDone }: { text: string; onTick?: () => void; onDone?: () => void }) {
  const [n, setN] = useState(() => (reduced() ? text.length : 0))
  useEffect(() => {
    if (n >= text.length) { onDone?.(); return }
    const ms = Math.min(2400, Math.max(500, text.length * 16)) // 짧은 답은 빨리, 긴 답도 2.4초 안에
    const start = performance.now() - (n / text.length) * ms
    let raf = 0
    const step = (t: number) => {
      const next = Math.min(text.length, Math.ceil(((t - start) / ms) * text.length))
      setN(next)
      onTick?.()
      if (next < text.length) raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [text, n >= text.length])

  const tail = [...text.slice(n, n + TAIL)]
  return (
    <>
      <span aria-hidden="true" style={{ whiteSpace: 'pre-line' }}>
        {text.slice(0, n)}
        {n < text.length && tail.map((ch, i) => <span key={n + i} style={{ opacity: 0.55 * (1 - i / TAIL) }}>{ch}</span>)}
      </span>
      <span className="sr-only">{text}</span>
    </>
  )
}
