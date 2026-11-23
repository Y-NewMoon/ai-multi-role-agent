import { useState } from 'react'

import HealthBadge from './components/HealthBadge'
import type { ProductLine } from './constants/experts'
import AgentManagePage from './pages/AgentManagePage'
import ChatPage from './pages/ChatPage'
import ConsultPage from './pages/ConsultPage'
import GroupChatPage from './pages/GroupChatPage'
import LorePage from './pages/LorePage'

type Mode = 'consult' | 'single' | 'group' | 'lore' | 'manage'

export default function App() {
  const [mode, setMode] = useState<Mode>('consult')
  /** 消费者入口选中的专家；非空时单人聊天隐藏调试侧栏。 */
  const [consumerAgentId, setConsumerAgentId] = useState<number | null>(null)
  /** 从咨询入口进入后隐藏后台导航；「重新选择」回到入口。 */
  const [consumer, setConsumer] = useState(true)
  /** P2-1：产品线（高考 / 考研），入口与群聊按线隔离。 */
  const [line, setLine] = useState<ProductLine>('gaokao')

  function backToConsult() {
    setConsumer(true)
    setConsumerAgentId(null)
    setMode('consult')
  }

  return (
    <div className="app-root">
      <header className="topbar">
        <div className="topbar-brand">
          <span className="brand-mark">AI</span>
          <span className="brand-text">{consumer ? 'AI 志愿填报' : '多角色扮演'}</span>
        </div>
        {!consumer && (
          <nav className="segmented" aria-label="对话模式">
            <button
              type="button"
              aria-selected={mode === 'single'}
              className={mode === 'single' ? 'seg-btn active' : 'seg-btn'}
              onClick={() => setMode('single')}
            >
              单人对话
            </button>
            <button
              type="button"
              aria-selected={mode === 'group'}
              className={mode === 'group' ? 'seg-btn active' : 'seg-btn'}
              onClick={() => setMode('group')}
            >
              群聊
            </button>
          </nav>
        )}
        {consumer && mode !== 'consult' && (
          <button type="button" className="consult-back" onClick={backToConsult}>
            ← 重新选择
          </button>
        )}
        <HealthBadge />
      </header>
      <div className="disclaimer-bar" role="note">
        本服务是信息整理与策略参考工具，不构成录取承诺、法律意见或填报决定；招生政策、计划、章程、分数线以省考试院和高校当年官方发布为准；填报前请由考生 / 家长 / 持证顾问人工复核。所有演示资料均为构造样例。
      </div>
      {mode === 'consult' && (
        <ConsultPage
          line={line}
          onLineChange={setLine}
          onStart={(agentId) => {
            setConsumer(true)
            setConsumerAgentId(agentId)
            setMode('single')
          }}
          onStartGroup={(nextLine) => {
            setLine(nextLine)
            setConsumer(true)
            setConsumerAgentId(null)
            setMode('group')
          }}
        />
      )}
      {mode === 'single' && (
        <ChatPage initialAgentId={consumerAgentId} hideSidebar={consumer} />
      )}
      {mode === 'group' && (
        <GroupChatPage consumerMode={consumer} presetLine={line} />
      )}
      {mode === 'lore' && <LorePage />}
      {mode === 'manage' && <AgentManagePage />}
    </div>
  )
}
