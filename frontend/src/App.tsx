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
  /** R1：最近一次进入咨询的方向，用于从对话「返回」时直接回到专家档案。 */
  const [lastDirectionKey, setLastDirectionKey] = useState<string | null>(null)

  /** R1：返回专家档案（保留已选方向），而不是重置到第 1 步。 */
  function backToDossier() {
    setConsumerAgentId(null)
    setMode('consult')
  }

  return (
    <div className="app-root">
      <header className="topbar">
        <div className="topbar-brand">
          <span className="brand-mark" aria-hidden="true">
            志
          </span>
          <span className="brand-lockup">
            <span className="brand-text">{consumer ? '志愿咨询台' : '多角色扮演'}</span>
            <span className="brand-sub">{consumer ? '升学决策咨询' : '后台调试与运营'}</span>
          </span>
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
          <button type="button" className="consult-back" onClick={backToDossier}>
            ← 返回
          </button>
        )}
        <HealthBadge />
      </header>
      <div className="disclaimer-bar" role="note">
        <span className="disclaimer-tag">免责声明</span>
        <span className="disclaimer-text">
          本服务是信息整理与策略参考工具，不构成录取承诺、法律意见或填报决定；招生政策、计划、章程、分数线以省考试院和高校当年官方发布为准；填报前请由考生 / 家长 / 持证顾问人工复核。高考数据来自山东省教育招生考试院公开投档表，考研部分为构造样例。
        </span>
      </div>
      {mode === 'consult' && (
        <ConsultPage
          line={line}
          initialDirectionKey={lastDirectionKey}
          onLineChange={setLine}
          onStart={(agentId, directionKey) => {
            setLastDirectionKey(directionKey)
            setConsumer(true)
            setConsumerAgentId(agentId)
            setMode('single')
          }}
          onStartGroup={(nextLine, directionKey) => {
            setLastDirectionKey(directionKey)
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
