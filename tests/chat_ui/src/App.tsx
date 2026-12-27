import { useEffect, useState } from 'react'
import { RealApp } from './app/RealApp'
import { Intro } from './app/Intro'
import { getUserId } from './app/api'

const useHash = () => {
  const [hash, setHash] = useState(location.hash)
  useEffect(() => {
    const on = () => setHash(location.hash)
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  return hash
}

// 주소: #/login · #/home · #/c/<세션 id>
export default function App() {
  const hash = useHash()
  // 인트로는 로그인 화면에선 안 띄우고, 로그인해 서비스 화면에 들어올 때(앱 실행·로그아웃 후 다시 로그인)마다 띄움
  const inApp = !!getUserId() && hash !== '#/login'
  return <><RealApp hash={hash} />{inApp && <Intro />}</>
}
