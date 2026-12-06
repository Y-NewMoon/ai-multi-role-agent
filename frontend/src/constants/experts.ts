/** P1-1 消费者薄壳：4 个高考方向 + 2 个考研方向的展示信息（高考为山东 2025–2026 官方投档数据）。 */

export type ProductLine = 'gaokao' | 'kaoyan'

export type DirectionKey =
  | 'sport'
  | 'culture'
  | 'art'
  | 'batch'
  | 'kaoyan_select'
  | 'kaoyan_adjust'

export interface DirectionInfo {
  key: DirectionKey
  line: ProductLine
  label: string
  /** 编辑式版面上的英文小标，仅用于展示，不参与业务逻辑。 */
  en: string
  summary: string
  agentName: string
  scope: string
  notScope: string
  majors: string[]
}

export const DIRECTIONS: DirectionInfo[] = [
  {
    key: 'sport',
    line: 'gaokao',
    label: '体育类',
    en: 'Sport',
    summary: '体育统考、综合分、资格与体检、体育志愿',
    agentName: '体育类专家',
    scope: '体育类批次、文化与体育双线、综合分口径、资格体检、体育专业组',
    notScope: '普通类投档细则、艺术类校考、考研',
    majors: ['体育教育', '运动训练', '社会体育指导与管理', '运动人体科学', '休闲体育', '武术与民族传统体育', '运动康复'],
  },
  {
    key: 'culture',
    line: 'gaokao',
    label: '文化类',
    en: 'Academic',
    summary: '普通类批次、投档位次、专业组、调剂征集',
    agentName: '文化类主顾问',
    scope: '普通类批次、平行/顺序志愿、院校专业组、选科限制、调剂与征集',
    notScope: '体育类专项、艺术类校考、考研',
    majors: ['计算机科学与技术', '软件工程', '数据科学与大数据技术', '人工智能', '网络工程', '电子信息工程', '信息管理与信息系统'],
  },
  {
    key: 'art',
    line: 'gaokao',
    label: '艺术类',
    en: 'Art',
    summary: '统考校考、综合分、艺术专业组与征集',
    agentName: '艺术类专家',
    scope: '艺术类批次、统考与校考、综合分、专业组、征集',
    notScope: '体育类、普通类细则、作品集辅导',
    majors: ['视觉传达设计', '环境设计', '产品设计', '数字媒体艺术', '动画', '美术学', '戏剧影视美术设计'],
  },
  {
    key: 'batch',
    line: 'gaokao',
    label: '提前批 / 特殊类型',
    en: 'Policy',
    summary: '军校公安、公费师范、定向、政审体检面试',
    agentName: '批次政策专家',
    scope: '提前批范围、特殊类型资格、政审体检面试、时间线与材料',
    notScope: '具体方向专业训练、院校专业评价、考研',
    majors: ['公费师范', '定向培养', '公安类', '军校类', '强基计划', '综合评价', '高校专项'],
  },
]

/** P2-1：考研线独立方向卡，不与高考共用入口与群。 */
export const KAOYAN_DIRECTIONS: DirectionInfo[] = [
  {
    key: 'kaoyan_select',
    line: 'kaoyan',
    label: '考研择校',
    en: 'Select',
    summary: '目标院校、专业匹配、初试科目与备考时间线',
    agentName: '考研择校顾问',
    scope: '择校维度、专业与科目匹配、复试信息核验、备考时间线',
    notScope: '调剂系统操作、高考志愿、录取承诺',
    majors: ['计算机科学与技术', '软件工程', '电子信息', '应用统计', '新闻传播', '法律（非法学）'],
  },
  {
    key: 'kaoyan_adjust',
    line: 'kaoyan',
    label: '考研调剂',
    en: 'Adjust',
    summary: '调剂资格、信息筛选、系统流程与材料',
    agentName: '考研调剂顾问',
    scope: '调剂基本条件、信息渠道、系统填报、复试与待录取确认',
    notScope: '择校与初试准备、高考志愿、调剂成功承诺',
    majors: ['计算机科学与技术', '软件工程', '电子信息', '材料与化工', '资源与环境', '生物与医药'],
  },
]

export function directionsOf(line: ProductLine): DirectionInfo[] {
  return line === 'kaoyan' ? KAOYAN_DIRECTIONS : DIRECTIONS
}
