import { useEffect, useMemo, useRef, useState } from 'react'

import { listAgents, listLoreDocs, type Agent } from '../api/client'
import {
  directionsOf,
  type DirectionInfo,
  type ProductLine,
} from '../constants/experts'

interface Props {
  onStart: (agentId: number, directionKey: string) => void
  onStartGroup: (line: ProductLine, directionKey: string) => void
  line: ProductLine
  onLineChange: (line: ProductLine) => void
  /** R1：从对话返回时直接定位到该方向的专家档案。 */
  initialDirectionKey?: string | null
}

/** P1-1：消费者薄壳。方向 → 专家卡 → 开始咨询，3 次点击。 */
export default function ConsultPage({
  onStart,
  onStartGroup,
  line,
  onLineChange,
  initialDirectionKey = null,
}: Props) {
  const [agents, setAgents] = useState<Agent[]>([])
  const initialPicked =
    initialDirectionKey === null
      ? null
      : (directionsOf(line).find((d) => d.key === initialDirectionKey) ?? null)
  const [picked, setPicked] = useState<DirectionInfo | null>(initialPicked)
  const [step, setStep] = useState<1 | 2>(initialPicked === null ? 1 : 2)
  const [versions, setVersions] = useState<{ version: number; updatedAt: string } | null>(null)
  const [error, setError] = useState<string | null>(null)
  /** 记录上一次产品线，跳过挂载时的重置（否则会覆盖 initialDirectionKey）。 */
  const prevLineRef = useRef(line)

  const directions = directionsOf(line)
  const isKaoyan = line === 'kaoyan'

  useEffect(() => {
    void listAgents()
      .then(setAgents)
      .catch((e: Error) => setError(e.message))
  }, [])

  // 切换产品线时回到第一步，避免沿用另一条线的方向。
  useEffect(() => {
    if (prevLineRef.current === line) return
    prevLineRef.current = line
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
      <div className="consult-bar">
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

        <ol className="consult-steps" aria-label="咨询步骤">
          <li className={step === 1 ? 'active' : ''}>
            <span className="step-num">01</span>选方向
          </li>
          <li className={step === 2 ? 'active' : ''}>
            <span className="step-num">02</span>看专家
          </li>
          <li>
            <span className="step-num">03</span>开始咨询
          </li>
        </ol>
      </div>

      <section className="consult-masthead">
        <div className="consult-hero">
          <p className="consult-kicker">
            <span className="kicker-index">{isKaoyan ? 'No. 02' : 'No. 01'}</span>
            <span>{isKaoyan ? '考研择校与调剂' : '山东 · 2025–2026 高考志愿'}</span>
            <span className="kicker-tag">官方投档表</span>
          </p>
          <h1>{isKaoyan ? '考研择校和调剂' : '高考志愿填报'}</h1>
          <p className="consult-sub">
            {isKaoyan
              ? '2 位考研顾问，各自只看自己的资料；不承诺上岸，不预测分数线，具体以研招网与招生单位当年公告为准。'
              : '4 位专家，各自只看自己的资料；不承诺录取，不预测分数线，具体政策以官方当年文件为准。'}
          </p>
        </div>

        <aside className="consult-note" aria-label="咨询须知">
          <p className="consult-note-title">咨询须知</p>
          <ol>
            <li>先选方向，再看该方向的专家。</li>
            <li>回答只来自该专家的私有资料。</li>
            <li>结论只给原则与核对项，不构成录取或上岸承诺。</li>
          </ol>
          <span className="consult-note-stamp" aria-hidden="true">
            山东 2025–2026 · 官方投档表
          </span>
        </aside>
      </section>

      {error !== null && <div className="error-bar">{error}</div>}

      {step === 1 && (
        <section className="direction-block" aria-label="选择方向">
          <div className="block-head">
            <h2>选择咨询方向</h2>
            <span className="block-meta">
              {directions.length} 个方向 · 各自独立资料
            </span>
          </div>

          <div className="direction-list">
            {directions.map((direction, index) => (
              <button
                key={direction.key}
                type="button"
                aria-pressed={picked?.key === direction.key}
                className={picked?.key === direction.key ? 'direction-card active' : 'direction-card'}
                onClick={() => choose(direction)}
              >
                <span className="direction-num">{String(index + 1).padStart(2, '0')}</span>
                <span className="direction-body">
                  <span className="direction-title-row">
                    <span className="direction-title">{direction.label}</span>
                    <span className="direction-en">{direction.en}</span>
                  </span>
                  <span className="direction-summary">{direction.summary}</span>
                </span>
                <span className="direction-meta">{direction.majors.length} 个专业示例</span>
                <span className="direction-arrow" aria-hidden="true">
                  →
                </span>
              </button>
            ))}
          </div>

          <div className="consult-actions">
            <p className="consult-hint">选择方向后，可查看专家的负责范围、资料版本与可推荐专业。</p>
            <button
              type="button"
              className="consult-primary"
              disabled={picked === null}
              onClick={() => setStep(2)}
            >
              下一步：看专家 <span aria-hidden="true">→</span>
            </button>
          </div>
        </section>
      )}

      {step === 2 && picked !== null && (
        <section className="dossier-wrap" aria-label="专家档案">
          <div className="dossier-toolbar">
            <button type="button" className="consult-back" onClick={() => setStep(1)}>
              ← 换个方向
            </button>
            <span className="dossier-caption">
              专家档案 · {picked.label} · {picked.en}
            </span>
          </div>

          <div className="expert-cards">
            <article className="expert-card">
              <header className="expert-card-head">
                <span className="expert-avatar" aria-hidden="true">
                  {picked.label.slice(0, 1)}
                </span>
                <div className="expert-heading">
                  <p className="expert-kicker">{picked.en} · 只答本域</p>
                  <h2>{picked.agentName}</h2>
                </div>
                <span className="dossier-stamp" aria-hidden="true">
                  官方数据
                  <br />
                  2025–2026
                </span>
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

              <div className="dossier-columns">
                <section className="dossier-block">
                  <h3>负责范围</h3>
                  <p>{picked.scope}</p>
                </section>
                <section className="dossier-block">
                  <h3>不负责</h3>
                  <p>{picked.notScope}</p>
                </section>
                <section className="dossier-block wide">
                  <h3>可推荐专业范围（示例）</h3>
                  <div className="major-tags">
                    {picked.majors.map((major) => (
                      <span key={major} className="major-tag">
                        {major}
                      </span>
                    ))}
                  </div>
                </section>
              </div>

              <p className="expert-disclaimer">
                {isKaoyan
                  ? '信息整理与策略参考，不构成上岸或录取承诺；以研招网与招生单位当年公告为准。'
                  : '信息整理与策略参考，不构成录取承诺；以省考试院与高校当年文件为准。'}
              </p>

              <div className="dossier-actions">
                <button
                  type="button"
                  className="consult-primary"
                  disabled={agent === null}
                  onClick={() => agent !== null && onStart(agent.id, picked.key)}
                >
                  开始咨询 <span aria-hidden="true">→</span>
                </button>
              </div>
            </article>

            {(isKaoyan || picked.key !== 'batch') && (
              <article className="expert-card group-card">
                <header className="expert-card-head">
                  <span className="expert-avatar group-avatar" aria-hidden="true">
                    会
                  </span>
                  <div className="expert-heading">
                    <p className="expert-kicker">
                      Consultation · {isKaoyan ? '2' : '3'} 位专家
                    </p>
                    <h2>{isKaoyan ? '考研双顾问会诊' : '三专家会诊'}</h2>
                  </div>
                </header>

                <p className="group-lead">
                  {isKaoyan
                    ? '择校 + 调剂，各说各的本域。'
                    : '体育 + 文化 + 批次，各说各的本域。'}
                </p>

                <dl className="group-facts">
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

                <div className="dossier-actions">
                  <button
                    type="button"
                    className="consult-primary"
                    onClick={() => onStartGroup(line, picked.key)}
                  >
                    {isKaoyan ? '开始双顾问会诊' : '开始会诊'} <span aria-hidden="true">→</span>
                  </button>
                </div>

                <p className="group-foot">
                  会诊是一个真人 + 多位 AI 专家，不是真人多方在线会议。
                </p>
              </article>
            )}
          </div>
        </section>
      )}
    </div>
  )
}
