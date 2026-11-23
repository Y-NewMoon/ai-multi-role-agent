import { useEffect, useMemo, useState } from 'react'

import { listAgents, listLoreDocs, type Agent } from '../api/client'
import {
  directionsOf,
  type DirectionInfo,
  type ProductLine,
} from '../constants/experts'

interface Props {
  onStart: (agentId: number) => void
  onStartGroup: (line: ProductLine) => void
  line: ProductLine
  onLineChange: (line: ProductLine) => void
}

/** P1-1：消费者薄壳。方向 → 专家卡 → 开始咨询，3 次点击。 */
export default function ConsultPage({
  onStart,
  onStartGroup,
  line,
  onLineChange,
}: Props) {
  const [agents, setAgents] = useState<Agent[]>([])
  const [picked, setPicked] = useState<DirectionInfo | null>(null)
  const [step, setStep] = useState<1 | 2>(1)
  const [versions, setVersions] = useState<{ version: number; updatedAt: string } | null>(null)
  const [error, setError] = useState<string | null>(null)

  const directions = directionsOf(line)
  const isKaoyan = line === 'kaoyan'

  useEffect(() => {
    void listAgents()
      .then(setAgents)
      .catch((e: Error) => setError(e.message))
  }, [])

  // 切换产品线时回到第一步，避免沿用另一条线的方向。
  useEffect(() => {
    setPicked(null)
    setStep(1)
  }, [line])

  const agent = useMemo(
    () => (picked === null ? null : agents.find((a) => a.name === picked.agentName) ?? null),
    [agents, picked],
  )

  useEffect(() => {
    if (agent === null) {
      setVersions(null)
      return
    }
    void listLoreDocs(agent.id)
      .then((docs) => {
        if (docs.length === 0) {
          setVersions({ version: 0, updatedAt: '' })
          return
        }
        setVersions({
          version: Math.max(...docs.map((d) => d.version)),
          updatedAt: docs.map((d) => d.updated_at).sort().at(-1) ?? '',
        })
      })
      .catch(() => setVersions(null))
  }, [agent])

  function choose(direction: DirectionInfo) {
    setPicked(direction)
  }

  return (
    <div className="consult-page">
      <div className="segmented line-switch" role="tablist" aria-label="产品线">
        <button
          type="button"
          role="tab"
          aria-selected={line === 'gaokao'}
          className={line === 'gaokao' ? 'seg-btn active' : 'seg-btn'}
          onClick={() => onLineChange('gaokao')}
        >
          高考志愿
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={line === 'kaoyan'}
          className={line === 'kaoyan' ? 'seg-btn active' : 'seg-btn'}
          onClick={() => onLineChange('kaoyan')}
        >
          考研
        </button>
      </div>

      <section className="consult-hero">
        <p className="consult-kicker">
          {isKaoyan ? '考研择校与调剂（构造样例）' : '广东 · 2027 高考志愿（构造样例）'}
        </p>
        <h1>{isKaoyan ? '先核对信息，再决定目标' : '先把规则问清楚，再谈怎么填'}</h1>
        <p className="consult-sub">
          {isKaoyan
            ? '2 位考研顾问，各自只看自己的资料；不承诺上岸，不预测分数线，具体以研招网与招生单位当年公告为准。'
            : '4 位专家，各自只看自己的资料；不承诺录取，不预测分数线，具体政策以官方当年文件为准。'}
        </p>
      </section>

      <ol className="consult-steps" aria-label="咨询步骤">
        <li className={step === 1 ? 'active' : ''}>1 选方向</li>
        <li className={step === 2 ? 'active' : ''}>2 看专家</li>
        <li>3 开始咨询</li>
      </ol>

      {error !== null && <div className="error-bar">{error}</div>}

      {step === 1 && (
        <>
          <div className="direction-grid">
            {directions.map((direction) => (
              <button
                key={direction.key}
                type="button"
                className={picked?.key === direction.key ? 'direction-card active' : 'direction-card'}
                onClick={() => choose(direction)}
              >
                <span className="direction-emoji" aria-hidden="true">
                  {direction.emoji}
                </span>
                <span className="direction-title">{direction.label}</span>
                <span className="direction-summary">{direction.summary}</span>
              </button>
            ))}
          </div>
          <div className="consult-actions">
            <button
              type="button"
              className="consult-primary"
              disabled={picked === null}
              onClick={() => setStep(2)}
            >
              下一步：看专家
            </button>
          </div>
        </>
      )}

      {step === 2 && picked !== null && (
        <>
          <button type="button" className="consult-back" onClick={() => setStep(1)}>
            ← 换个方向
          </button>

          <div className="expert-cards">
            <article className="expert-card">
              <header className="expert-card-head">
                <span className="expert-avatar" aria-hidden="true">
                  {picked.label.slice(0, 1)}
                </span>
                <div>
                  <h2>{picked.agentName}</h2>
                  <p>{picked.label}方向 · 只答本域</p>
                </div>
              </header>

              <dl className="expert-meta">
                <div>
                  <dt>适用方向</dt>
                  <dd>{agent?.domain ?? picked.label}</dd>
                </div>
                <div>
                  <dt>适用省 / 年</dt>
                  <dd>
                    {agent?.province != null && agent?.year != null
                      ? `${agent.province} ${agent.year}`
                      : '—'}
                  </dd>
                </div>
                <div>
                  <dt>管什么</dt>
                  <dd>{picked.scope}</dd>
                </div>
                <div>
                  <dt>不管什么</dt>
                  <dd>{picked.notScope}</dd>
                </div>
                <div>
                  <dt>可推荐专业范围（示例）</dt>
                  <dd>{picked.majors.join('、')}</dd>
                </div>
                <div>
                  <dt>资料版本</dt>
                  <dd>
                    {agent?.data_version != null
                      ? agent.data_version
                      : versions === null
                        ? '读取中…'
                        : versions.version > 0
                          ? `v${versions.version}`
                          : '暂无资料'}
                  </dd>
                </div>
                <div>
                  <dt>更新时间</dt>
                  <dd>
                    {versions === null
                      ? '读取中…'
                      : versions.updatedAt !== ''
                        ? versions.updatedAt.slice(0, 10)
                        : '暂无资料'}
                  </dd>
                </div>
              </dl>

              <p className="expert-disclaimer">
                {isKaoyan
                  ? '信息整理与策略参考，不构成上岸或录取承诺；以研招网与招生单位当年公告为准。'
                  : '信息整理与策略参考，不构成录取承诺；以省考试院与高校当年文件为准。'}
              </p>

              <button
                type="button"
                className="consult-primary"
                disabled={agent === null}
                onClick={() => agent !== null && onStart(agent.id)}
              >
                开始咨询
              </button>
            </article>

            {(isKaoyan || picked.key !== 'batch') && (
              <article className="expert-card group-card">
                <header className="expert-card-head">
                  <span className="expert-avatar" aria-hidden="true">
                    会
                  </span>
                  <div>
                    <h2>{isKaoyan ? '考研双顾问会诊' : '三专家会诊'}</h2>
                    <p>
                      {isKaoyan
                        ? '择校 + 调剂，各说各的本域'
                        : '体育 + 文化 + 批次，各说各的本域'}
                    </p>
                  </div>
                </header>
                <dl className="expert-meta">
                  <div>
                    <dt>管什么</dt>
                    <dd>
                      {isKaoyan
                        ? '择校与专业匹配、调剂资格与流程、材料与时间线'
                        : '体育路径、文化批保底、提前批与特殊类型的资格与时间线'}
                    </dd>
                  </div>
                  <div>
                    <dt>怎么用</dt>
                    <dd>
                      {isKaoyan
                        ? '先发考生情况与问题，两位依次发言，再由主顾问汇总核对清单'
                        : '先发考生情况与问题，三位依次发言，再由主顾问汇总结论卡'}
                    </dd>
                  </div>
                </dl>
                <p className="expert-disclaimer">
                  {isKaoyan
                    ? '结论只给原则、清单与核对项；不承诺上岸或录取。'
                    : '结论卡只给原则、清单与核对项；不承诺录取。'}
                </p>
                <button
                  type="button"
                  className="consult-primary"
                  onClick={() => onStartGroup(line)}
                >
                  {isKaoyan ? '开始双顾问会诊' : '开始会诊'}
                </button>
              </article>
            )}
          </div>
        </>
      )}
    </div>
  )
}
