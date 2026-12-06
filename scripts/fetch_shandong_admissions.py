"""抓取并整理山东省 2025/2026 夏季高考投档数据（构造演示数据集）。

数据来源：山东省教育招生考试院公开的投档情况表、一分一段表。
- 文化类：普通类常规批第 1 次志愿投档表
- 体育类：体育类常规批第 1 次志愿投档表
- 艺术类：艺术类本科批美术与设计类第 1 次志愿投档表
- 提前批：省属/部属公费师范生与公安、军校公开数据（另行补充）

字段口径：
- min_score：文化类由官方最低位次经当年一分一段表换算；体育/艺术类用官方综合分。
- min_rank：文化类用官方最低位次；体育/艺术类用综合分在当年分段表中的累计人数。
- admission_count：2025 年用官方投档计划数；2026 年官方未公布，按同校同专业 2025 计划数参考，
  并在 source_ref 标注「2026计划数为2025参考值」。

用法：
    .venv\\Scripts\\python.exe scripts\\fetch_shandong_admissions.py
"""

from __future__ import annotations

import csv
import os
import re
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import xlrd

ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / "demo" / "admissions" / "shandong_2025_2026.csv"
LORE_ROOT = ROOT / "demo" / "shandong2025_2026"
CACHE = Path(os.environ.get("TEMP", "/tmp")) / "shandong_admissions"
SOURCE = "山东省教育招生考试院"
UA = {"User-Agent": "Mozilla/5.0"}

FILES = {
    "2025_culture.xls": "https://www.sdzk.cn/Floadup/file/20250719/6388855130412530367357143.xls",
    "2026_culture.xls": "https://www.sdzk.cn/Floadup/file/20260719/6392007688153010366643145.xls",
    "2025_sport.xls": "https://www.sdzk.cn/Floadup/file/20260627/6391815820134354722883598.xls",
    "2026_sport.xls": "https://www.sdzk.cn/Floadup/file/20260718/6391995964513776426374300.xls",
    "2025_art.xls": "https://www.sdzk.cn/Floadup/file/20260627/6391815869478167952701416.xls",
    "2026_art.xls": "https://www.sdzk.cn/Floadup/file/20260718/6391995975293578415308643.xls",
    "2025_culture_seg.xls": "https://www.sdzk.cn/Floadup/file/20250625/6388646133710894671069456.xls",
    "2026_culture_seg.xls": "https://www.sdzk.cn/Floadup/file/20260625/6391799529165570082629463.xls",
    "2025_sport_seg.xls": "https://www.sdzk.cn/Floadup/file/20250627/6388661751798318903839578.xls",
    "2026_sport_seg.xls": "https://www.sdzk.cn/Floadup/file/20260627/6391815529507696693530093.xls",
    "2025_art_seg.xls": "https://www.sdzk.cn/Floadup/file/20250627/6388661803745228631741577.xls",
    "2026_art_seg.xls": "https://www.sdzk.cn/Floadup/file/20260627/6391815522190581334384284.xls",
}

# 文化类：60 所，兼顾顶尖、部属、省属与山东省内院校。
CULTURE_SCHOOLS = [
    "北京大学", "清华大学", "复旦大学", "上海交通大学", "浙江大学", "南京大学",
    "中国科学技术大学", "武汉大学", "华中科技大学", "中山大学", "四川大学",
    "西安交通大学", "哈尔滨工业大学", "北京航空航天大学", "北京理工大学",
    "同济大学", "东南大学", "南开大学", "天津大学", "厦门大学", "山东大学",
    "中南大学", "湖南大学", "吉林大学", "大连理工大学", "华东师范大学",
    "北京师范大学", "中国农业大学", "西北工业大学", "电子科技大学",
    "华南理工大学", "重庆大学", "兰州大学", "东北大学", "中国海洋大学",
    "中国石油大学(华东)", "北京邮电大学", "上海财经大学", "中央财经大学",
    "对外经济贸易大学", "中国政法大学", "北京外国语大学", "上海外国语大学",
    "华东政法大学", "南京航空航天大学", "南京理工大学", "西安电子科技大学",
    "北京科技大学", "华北电力大学", "中国传媒大学", "山东师范大学", "青岛大学",
    "山东科技大学", "济南大学", "青岛科技大学", "山东财经大学", "山东农业大学",
    "曲阜师范大学", "烟台大学", "山东理工大学",
]

SPORT_SCHOOLS = [
    "北京体育大学", "上海体育大学", "山东体育学院", "首都体育学院",
    "天津体育学院", "武汉体育学院", "西安体育学院", "成都体育学院",
    "沈阳体育学院", "广州体育学院", "南京体育学院", "吉林体育学院",
    "哈尔滨体育学院", "河北体育学院", "山东师范大学", "曲阜师范大学",
    "鲁东大学", "聊城大学", "临沂大学", "青岛大学", "济南大学",
    "山东理工大学", "烟台大学", "潍坊学院", "泰山学院",
]

ART_SCHOOLS = [
    "中央美术学院", "中国美术学院", "清华大学", "中国人民大学", "北京师范大学",
    "首都师范大学", "山东艺术学院", "山东工艺美术学院", "山东大学", "青岛大学",
    "山东师范大学", "曲阜师范大学", "聊城大学", "鲁东大学", "临沂大学",
    "济南大学", "山东建筑大学", "青岛理工大学", "齐鲁工业大学", "烟台大学",
    "潍坊学院", "泰山学院", "德州学院", "枣庄学院", "菏泽学院",
]

# 文化类世界书展示优先专业（每校最多 6 个）。
CULTURE_PRIORITY = [
    "计算机科学与技术", "软件工程", "人工智能", "数据科学与大数据技术",
    "电子信息工程", "临床医学", "法学", "汉语言文学", "会计学", "金融学",
    "数学与应用数学", "自动化", "电气工程及其自动化", "机械设计制造及其自动化",
    "英语", "工商管理", "经济学", "口腔医学", "物理学", "化学",
]

EXCLUDE_MAJOR_KEYWORDS = (
    "中外合作", "高校专项", "地方专项", "校企合作", "定向", "预科",
    "少数民族", "非西藏", "内地新疆", "南疆", "边防军人", "专项计划",
)


@dataclass
class Row:
    year: int
    batch: str
    school: str
    major: str
    subject: str
    min_score: int
    min_rank: int | None
    admission_count: int | None
    source_ref: str


def ensure_files() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        path = CACHE / name
        if path.exists() and path.stat().st_size > 0:
            continue
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=90) as resp, path.open("wb") as fh:
            fh.write(resp.read())


def sheet(name: str):
    return xlrd.open_workbook(CACHE / name).sheet_by_index(0)


def split_school(cell: str) -> tuple[str, str]:
    text = str(cell).strip()
    match = re.match(r"([A-Z0-9]{4})\s*(.+)", text)
    if match is None:
        return "", text
    return match.group(1), match.group(2).strip()


def split_major(cell: str) -> tuple[str, str]:
    text = str(cell).strip()
    match = re.match(r"([0-9A-Z]{2,4})\s*(.+)", text)
    if match is None:
        return "", text
    return match.group(1), match.group(2).strip()


def major_base(name: str) -> str:
    return re.sub(r"[（(].*?[)）]", "", name).strip()


def major_norm(name: str) -> str:
    """统一全/半角括号与空白，用于同专业精确匹配。"""
    return re.sub(r"\s+", "", name).replace("（", "(").replace("）", ")")


def prev_index(prev: dict[tuple[str, str], dict]) -> tuple[dict, dict]:
    """按「学校+专业全称」精确索引，并按「学校+专业基名」分桶。"""
    by_major: dict[tuple[str, str], dict] = {}
    buckets: dict[tuple[str, str], list[dict]] = {}
    for item in prev.values():
        by_major[(item["school"], major_norm(item["major"]))] = item
        buckets.setdefault((item["school"], major_base(item["major"])), []).append(item)
    return by_major, buckets


def _common_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def lookup_prev_plan(
    item: dict, by_major: dict, buckets: dict
) -> tuple[int | None, str]:
    """2026 缺计划数时取 2025 参考值。

    优先同专业全称；其次同校唯一基名；再次同校基名相同、且全称互为前缀的唯一最接近项。
    无法唯一确定时返回空，避免把别的专业计划数算到本专业头上。
    """
    exact = by_major.get((item["school"], major_norm(item["major"])))
    if exact is not None and exact["plan"]:
        return exact["plan"], "；计划数为 2025 同专业参考值"
    bucket = buckets.get((item["school"], major_base(item["major"])))
    if not bucket:
        return None, ""
    if len(bucket) == 1 and bucket[0]["plan"]:
        return bucket[0]["plan"], "；计划数为 2025 同专业参考值"
    target = major_norm(item["major"])
    scored: list[tuple[int, dict]] = []
    for cand in bucket:
        name = major_norm(cand["major"])
        if not cand["plan"]:
            continue
        if name.startswith(target) or target.startswith(name):
            scored.append((_common_prefix(name, target), cand))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    if not scored:
        return None, ""
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return None, ""
    return scored[0][1]["plan"], "；计划数为 2025 最接近专业参考值"


def is_regular(major: str) -> bool:
    return not any(key in major for key in EXCLUDE_MAJOR_KEYWORDS)


def load_culture(year: int) -> dict[tuple[str, str], dict]:
    s = sheet(f"{year}_culture.xls")
    out: dict[tuple[str, str], dict] = {}
    for idx in range(2, s.nrows):
        major_code, major = split_major(s.cell_value(idx, 0))
        school_code, school = split_school(s.cell_value(idx, 1))
        if not school_code or not major:
            continue
        if not is_regular(major):
            continue
        if year == 2025:
            plan = s.cell_value(idx, 2)
            rank = s.cell_value(idx, 3)
            subject = ""
        else:
            subject = str(s.cell_value(idx, 2)).strip()
            rank = s.cell_value(idx, 3)
            plan = None
        out[(school_code, major_code or major)] = {
            "school": school,
            "major": major,
            "subject": subject,
            "plan": int(plan) if isinstance(plan, float) and plan > 0 else None,
            "rank": int(rank) if isinstance(rank, float) and rank > 0 else None,
        }
    return out


def load_sport(year: int) -> dict[tuple[str, str], dict]:
    s = sheet(f"{year}_sport.xls")
    out: dict[tuple[str, str], dict] = {}
    for idx in range(2, s.nrows):
        major_code, major = split_major(s.cell_value(idx, 1))
        school_code, school = split_school(s.cell_value(idx, 2))
        if not school_code or not major:
            continue
        if year == 2025:
            plan = s.cell_value(idx, 3)
            score = s.cell_value(idx, 4)
            rank = s.cell_value(idx, 5)
            subject = ""
        else:
            score = s.cell_value(idx, 3)
            subject = str(s.cell_value(idx, 4)).strip()
            plan = None
            rank = None
        out[(school_code, major_code or major)] = {
            "school": school,
            "major": major,
            "subject": subject,
            "plan": int(plan) if isinstance(plan, float) and plan > 0 else None,
            "score": int(round(score)) if isinstance(score, float) and score > 0 else None,
            "rank": int(rank) if isinstance(rank, float) and rank > 0 else None,
        }
    return out


def load_art(year: int) -> dict[tuple[str, str], dict]:
    s = sheet(f"{year}_art.xls")
    out: dict[tuple[str, str], dict] = {}
    for idx in range(2, s.nrows):
        major_code, major = split_major(s.cell_value(idx, 1))
        school_code, school = split_school(s.cell_value(idx, 2))
        if not school_code or not major:
            continue
        if year == 2025:
            plan = s.cell_value(idx, 3)
            score = s.cell_value(idx, 4)
            rank = s.cell_value(idx, 5)
            subject = ""
        else:
            score = s.cell_value(idx, 3)
            subject = str(s.cell_value(idx, 4)).strip()
            plan = None
            rank = None
        out[(school_code, major_code or major)] = {
            "school": school,
            "major": major,
            "subject": subject,
            "plan": int(plan) if isinstance(plan, float) and plan > 0 else None,
            "score": int(round(score)) if isinstance(score, float) and score > 0 else None,
            "rank": int(rank) if isinstance(rank, float) and rank > 0 else None,
        }
    return out


def culture_rank_to_score(year: int) -> list[tuple[int, int]]:
    """返回 [(累计人数, 分数)]，按累计人数升序。"""
    s = sheet(f"{year}_culture_seg.xls")
    pairs: list[tuple[int, int]] = []
    for idx in range(1, s.nrows):
        score = s.cell_value(idx, 0)
        cumulative = s.cell_value(idx, 2)
        if not isinstance(score, float) or not isinstance(cumulative, float):
            continue
        pairs.append((int(cumulative), int(score)))
    pairs.sort()
    return pairs


def score_to_rank(year: int, prefix: str) -> list[tuple[int, int]]:
    """体育/艺术分段表：返回 [(分数, 累计人数)]，按分数降序。"""
    s = sheet(f"{year}_{prefix}_seg.xls")
    pairs: list[tuple[int, int]] = []
    for idx in range(3, s.nrows):
        raw_score = s.cell_value(idx, 0)
        cumulative = s.cell_value(idx, 2)
        try:
            score = int(round(float(str(raw_score).strip())))
        except (TypeError, ValueError):
            continue
        if not isinstance(cumulative, float):
            continue
        pairs.append((score, int(cumulative)))
    pairs.sort(reverse=True)
    return pairs


def rank_to_score(rank: int, table: list[tuple[int, int]]) -> int:
    for cumulative, score in table:
        if cumulative >= rank:
            return score
    return table[-1][1] if table else 0


def score_to_cumulative(score: int, table: list[tuple[int, int]]) -> int | None:
    for row_score, cumulative in table:
        if row_score <= score:
            return cumulative
    return table[-1][1] if table else None


def build_culture(rows: list[Row]) -> None:
    prev = load_culture(2025)
    curr = load_culture(2026)
    seg_2025 = culture_rank_to_score(2025)
    seg_2026 = culture_rank_to_score(2026)
    prev_by_major, prev_buckets = prev_index(prev)
    selected_2025 = select_schools(prev, CULTURE_SCHOOLS)
    selected_2026 = select_schools(curr, CULTURE_SCHOOLS)
    for year, data, seg in ((2025, prev, seg_2025), (2026, curr, seg_2026)):
        for (school_code, _), item in data.items():
            if school_code not in (selected_2025 if year == 2025 else selected_2026):
                continue
            if item["rank"] is None:
                continue
            score = rank_to_score(item["rank"], seg)
            count = item["plan"]
            ref = f"投档表 {year}；分数由一分一段表按最低位次换算"
            if year == 2026 and count is None:
                count, note = lookup_prev_plan(item, prev_by_major, prev_buckets)
                ref += note
            if score <= 0:
                continue
            rows.append(
                Row(
                    year=year,
                    batch="普通类常规批",
                    school=item["school"],
                    major=item["major"],
                    subject=item["subject"],
                    min_score=score,
                    min_rank=item["rank"],
                    admission_count=count,
                    source_ref=ref,
                )
            )


def build_sport(rows: list[Row]) -> None:
    prev = load_sport(2025)
    curr = load_sport(2026)
    seg_2025 = score_to_rank(2025, "sport")
    seg_2026 = score_to_rank(2026, "sport")
    prev_by_major, prev_buckets = prev_index(prev)
    sel_2025 = select_schools(prev, SPORT_SCHOOLS)
    sel_2026 = select_schools(curr, SPORT_SCHOOLS)
    for year, data, seg in ((2025, prev, seg_2025), (2026, curr, seg_2026)):
        for (school_code, _), item in data.items():
            if school_code not in (sel_2025 if year == 2025 else sel_2026):
                continue
            score = item["score"]
            rank = item["rank"] or (score_to_cumulative(score, seg) if score else None)
            if not score or rank is None:
                continue
            count = item["plan"]
            ref = f"投档表 {year}；位次由综合分分段表换算" if year == 2026 else f"投档表 {year}"
            if year == 2026 and count is None:
                count, note = lookup_prev_plan(item, prev_by_major, prev_buckets)
                ref += note
            rows.append(
                Row(year, "体育类常规批", item["school"], item["major"], item["subject"],
                    score, rank, count, ref)
            )


def build_art(rows: list[Row]) -> None:
    prev = load_art(2025)
    curr = load_art(2026)
    seg_2025 = score_to_rank(2025, "art")
    seg_2026 = score_to_rank(2026, "art")
    prev_by_major, prev_buckets = prev_index(prev)
    sel_2025 = select_schools(prev, ART_SCHOOLS)
    sel_2026 = select_schools(curr, ART_SCHOOLS)
    for year, data, seg in ((2025, prev, seg_2025), (2026, curr, seg_2026)):
        for (school_code, _), item in data.items():
            if school_code not in (sel_2025 if year == 2025 else sel_2026):
                continue
            score = item["score"]
            rank = item["rank"] or (score_to_cumulative(score, seg) if score else None)
            if not score or rank is None:
                continue
            count = item["plan"]
            ref = f"投档表 {year}；位次由综合分分段表换算" if year == 2026 else f"投档表 {year}"
            if year == 2026 and count is None:
                count, note = lookup_prev_plan(item, prev_by_major, prev_buckets)
                ref += note
            rows.append(
                Row(year, "艺术类本科批（美术与设计类）", item["school"], item["major"],
                    item["subject"], score, rank, count, ref)
            )


# 提前批：官方不发布投档表，以下为省属公费师范生院校最低分，以及公安/军校公开的
# 面试体检或军检资格线（不是最终录取最低分），在 source_ref 中明确标注。
BATCH_ROWS: list[tuple[int, str, str, int, int | None, str]] = [
    (2025, "山东师范大学", "省属公费师范生（院校最低）", 578, 279, "院校公布的最低分；计划数为院校公布总数"),
    (2025, "曲阜师范大学", "省属公费师范生（院校最低）", 577, 226, "院校公布的最低分；计划数为院校公布总数"),
    (2025, "青岛大学", "省属公费师范生（院校最低）", 587, 48, "院校公布的最低分；计划数为院校公布总数"),
    (2025, "聊城大学", "省属公费师范生（院校最低）", 573, 184, "院校公布的最低分；计划数为院校公布总数"),
    (2025, "鲁东大学", "省属公费师范生（院校最低）", 573, 63, "院校公布的最低分；计划数为院校公布总数"),
    (2026, "山东师范大学", "省属公费师范生（院校最低）", 587, 279, "院校公布的最低分；计划数为 2025 参考值"),
    (2026, "曲阜师范大学", "省属公费师范生（院校最低）", 592, 226, "院校公布的最低分；计划数为 2025 参考值"),
    (2026, "青岛大学", "省属公费师范生（院校最低）", 600, 24, "院校公布的最低分；计划数为 2026 公布数"),
    (2026, "济南大学", "省属公费师范生（院校最低）", 596, 20, "院校公布的最低分；计划数为 2026 公布数"),
    (2026, "聊城大学", "省属公费师范生（院校最低）", 588, 184, "院校公布的最低分；计划数为 2025 参考值"),
    (2026, "中国人民公安大学", "公安学类（面试资格线）", 449, None, "公安院校面试体检资格线，非录取最低分"),
    (2026, "中国人民公安大学", "公安技术类（面试资格线）", 631, None, "公安院校面试体检资格线，非录取最低分"),
    (2026, "中国刑事警察学院", "公安学类（面试资格线）", 546, None, "公安院校面试体检资格线，非录取最低分"),
    (2026, "中国刑事警察学院", "公安技术类（面试资格线）", 534, None, "公安院校面试体检资格线，非录取最低分"),
    (2026, "中国人民警察大学", "公安学类（面试资格线）", 583, None, "公安院校面试体检资格线，非录取最低分"),
    (2026, "南京警察学院", "公安学类（面试资格线）", 568, None, "公安院校面试体检资格线，非录取最低分"),
    (2026, "郑州警察学院", "公安学类（面试资格线）", 540, None, "公安院校面试体检资格线，非录取最低分"),
    (2026, "山东警察学院", "公安学类（面试资格线）", 453, None, "公安院校面试体检资格线，非录取最低分"),
    (2026, "国防科技大学", "物理（军检资格线）", 525, None, "军队院校军检资格线，非录取最低分"),
    (2026, "陆军工程大学", "物理（军检资格线）", 526, None, "军队院校军检资格线，非录取最低分"),
    (2026, "陆军兵种大学", "物理（军检资格线）", 570, None, "军队院校军检资格线，非录取最低分"),
    (2026, "陆军军医大学", "物理和化学（军检资格线）", 530, None, "军队院校军检资格线，非录取最低分"),
    (2026, "海军工程大学", "物理和化学（军检资格线）", 527, None, "军队院校军检资格线，非录取最低分"),
    (2026, "海军航空大学", "物理和化学（军检资格线）", 525, None, "军队院校军检资格线，非录取最低分"),
    (2026, "空军工程大学", "物理和化学（军检资格线）", 525, None, "军队院校军检资格线，非录取最低分"),
    (2026, "空军军医大学", "物理和化学（军检资格线）", 559, None, "军队院校军检资格线，非录取最低分"),
    (2026, "火箭军工程大学", "物理（军检资格线）", 570, None, "军队院校军检资格线，非录取最低分"),
    (2026, "武警工程大学", "物理（军检资格线）", 526, None, "军队院校军检资格线，非录取最低分"),
]


def culture_score_to_cumulative(score: int, table: list[tuple[int, int]]) -> int | None:
    for cumulative, row_score in table:
        if row_score <= score:
            return cumulative
    return table[-1][0] if table else None


def build_batch(rows: list[Row]) -> None:
    segs = {2025: culture_rank_to_score(2025), 2026: culture_rank_to_score(2026)}
    for year, school, major, score, count, ref in BATCH_ROWS:
        rank = culture_score_to_cumulative(score, segs[year])
        if rank is None:
            continue
        batch = "普通类提前批（资格线）" if "资格线" in major else "普通类提前批"
        rows.append(Row(year, batch, school, major, "", score, rank, count, ref))


def select_schools(data: dict[tuple[str, str], dict], names: list[str]) -> set[str]:
    """按院校名匹配该校全部招生代码（同一学校可能有主校区/专项等多个代码）。"""
    codes: set[str] = set()
    for (code, _), item in data.items():
        if any(item["school"].startswith(name) for name in names):
            codes.add(code)
    return codes


def write_csv(rows: list[Row]) -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: (r.batch, r.school, r.major, r.year))
    with OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["province", "year", "batch", "school", "major", "subject",
             "min_score", "min_rank", "admission_count", "source", "source_ref"]
        )
        for row in rows:
            writer.writerow(
                ["山东", row.year, row.batch, row.school, row.major, row.subject,
                 row.min_score, row.min_rank or "", row.admission_count or "",
                 SOURCE, row.source_ref]
            )


def lore_rows(rows: list[Row], batch: str | tuple[str, ...], priority: Iterable[str] | None) -> dict[tuple[str, int], list[Row]]:
    batches = (batch,) if isinstance(batch, str) else batch
    grouped: dict[tuple[str, int], list[Row]] = {}
    for row in rows:
        if row.batch not in batches:
            continue
        grouped.setdefault((row.school, row.year), []).append(row)
    if priority is None:
        return grouped
    trimmed: dict[tuple[str, int], list[Row]] = {}
    for key, items in grouped.items():
        picked = [r for name in priority for r in items if r.major.startswith(name)][:6]
        if not picked:
            picked = items[:4]
        trimmed[key] = picked
    return trimmed


def write_lore(rows: list[Row], folder: str, batch: str | tuple[str, ...], title: str,
               priority: list[str] | None, note: str = "") -> None:
    grouped = lore_rows(rows, batch, priority)
    lines = [
        f"# {title}",
        "",
        f"> 数据来源：{SOURCE}公开投档表与一分一段表，覆盖 2025、2026 年。",
        "> 2026 年官方未公布分专业计划数，表中 2026 计划数为同专业 2025 参考值。",
        "> 回答时须说明年份、省份、批次，不得跨年混用，不承诺录取。",
    ]
    if note:
        lines.append(f"> {note}")
    lines.append("")
    by_school: dict[str, dict[int, list[Row]]] = {}
    for (school, year), items in grouped.items():
        by_school.setdefault(school, {})[year] = sorted(items, key=lambda r: -r.min_score)
    for school in sorted(by_school):
        lines.append(f"## {school}")
        lines.append("")
        lines.append("| 年份 | 学校 | 专业 | 最低分 | 最低位次 | 计划/录取参考 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for year in (2025, 2026):
            for row in by_school[school].get(year, []):
                count = row.admission_count if row.admission_count is not None else "—"
                rank = row.min_rank if row.min_rank is not None else "—"
                lines.append(
                    f"| {year} | {row.school} | {row.major} | {row.min_score} | {rank} | {count} |"
                )
        lines.append("")
    target = LORE_ROOT / folder / "30_admissions.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_files()
    rows: list[Row] = []
    build_culture(rows)
    build_sport(rows)
    build_art(rows)
    build_batch(rows)
    write_csv(rows)
    write_lore(rows, "culture", "普通类常规批", "山东 2025–2026 普通类常规批专业录取数据", CULTURE_PRIORITY)
    write_lore(rows, "sport", "体育类常规批", "山东 2025–2026 体育类常规批专业录取数据", None)
    write_lore(rows, "art", "艺术类本科批（美术与设计类）", "山东 2025–2026 艺术类本科批（美术与设计类）录取数据", None)
    write_lore(
        rows,
        "batch",
        ("普通类提前批", "普通类提前批（资格线）"),
        "山东 2025–2026 普通类提前批数据",
        None,
        note="提前批公费师范为院校公布的最低分；公安/军校为面试体检或军检资格线，不是最终录取最低分。",
    )
    print(f"rows={len(rows)} -> {OUT_CSV}")
    for batch in sorted({r.batch for r in rows}):
        sub = [r for r in rows if r.batch == batch]
        print(batch, "rows", len(sub), "schools", len({r.school for r in sub}),
              "years", sorted({r.year for r in sub}))


if __name__ == "__main__":
    main()
