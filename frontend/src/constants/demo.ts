/** 演示白名单：单人对话只展示 4 位高考专家、2 位考研专家与需保留的小鱼。 */
export const DEMO_AGENT_NAMES = [
  '文化类主顾问',
  '体育类专家',
  '艺术类专家',
  '批次政策专家',
  '考研择校顾问',
  '考研调剂顾问',
  '小鱼',
]

export function isDemoAgent(name: string): boolean {
  return DEMO_AGENT_NAMES.includes(name)
}
