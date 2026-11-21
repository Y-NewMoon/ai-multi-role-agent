import type { Agent } from '../api/client'
import { isDemoAgent } from '../constants/demo'
import SkillBadges from './SkillBadges'

interface Props {
  agents: Agent[]
  activeId: number | null
  disabled: boolean
  onSelect: (id: number) => void
}

/** 头像为上传的图片 URL（/static/... 或 http...）时用图片渲染，否则回退首字。 */
function isImageAvatar(avatar: string | null): avatar is string {
  return avatar !== null && (avatar.startsWith('/') || avatar.startsWith('http'))
}

export default function AgentList({ agents, activeId, disabled, onSelect }: Props) {
  const visible = agents.filter((agent) => isDemoAgent(agent.name))
  if (visible.length === 0) {
    return <p className="hint">暂无角色，请到「角色管理」新建。</p>
  }

  return (
    <ul className="agent-list">
      {visible.map((agent) => (
        <li key={agent.id}>
          <button
            type="button"
            className={agent.id === activeId ? 'agent-item active' : 'agent-item'}
            disabled={disabled}
            onClick={() => onSelect(agent.id)}
          >
            {isImageAvatar(agent.avatar) ? (
              <img className="agent-avatar" src={agent.avatar} alt="" />
            ) : (
              <span className="agent-avatar">{agent.name.slice(0, 1)}</span>
            )}
            <span className="agent-text">
              <span className="agent-name">{agent.name}</span>
              <span className="demo-hidden">
                <SkillBadges skills={agent.allowed_skills} />
              </span>
            </span>
          </button>
        </li>
      ))}
    </ul>
  )
}
