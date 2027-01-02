# -*- coding: utf-8 -*-
"""车牌字符集与格式规则（按国家独立：CN 中国 / KR 韩国 / JP 日本）。

- CN：中国蓝/黄/绿牌，省份简称 + 字母 + 5~6 位（7/8 位）
- KR：韩国牌，2~3 位数字 + 韩文 + 4 位数字（7/8 位，旧牌可带 2 字地区前缀）
- JP：日本牌，地区名（汉字/假名）+ 2~3 位分类号 + 平假名 + 4 位数字

字符集 index 0 固定为 CTC blank（'#'）；客户端 app/plate_rules.py 与云端
server/label_rules.py 的 PLATE_CHARSETS 必须逐字一致（同一国家共用同一份字符集）。
实际识别用的字符集优先取当前车牌识别模型 meta（charset / chars 字数），
取不到时按 PLATE_COUNTRY 环境变量（安装时写入 .cctv_country）回退。
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 车牌识别（CRNN）边缘模型 meta：云端转换产物会带 charset 字段（各国字符集）
REC_META_PATH = ROOT / "models" / "rknn" / "plate_rec.meta.json"

PLATE_CHARSETS: dict[str, str] = {
    "CN": (
        "#京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新"
        "学警港澳挂使领民航危0123456789ABCDEFGHJKLMNPQRSTUVWXYZ险品"
    ),
    "KR": (
        "#0123456789아바사자가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주하허호"
        "울산대인천광전경기강원충북남제배"
    ),
    "JP": (
        "#0123456789あいうえおかきくけこさすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんヶ"
        "札幌函館旭川室蘭釧路帯広北見青森八戸盛岡宮城仙台平泉秋田山形庄内福島会津郡水土浦ば宇都那須前橋高崎口所沢熊谷千葉銚子成柏習志野"
        "袖東京品練馬足立王多摩神奈横浜相模湘南梨甲府長松本新潟富石金井岐阜飛騨静沼愛知名古屋豊三河重滋賀大阪和兵庫姫良歌鳥取根徳"
        "香媛九州筑佐分鹿児沖縄"
    ),
}

CN_PROVINCES = set("京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新")
CN_SUFFIX = set("挂学警领使港澳")
CN_PLATE_CHINESE = set("京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼港澳台挂学警领使")

PLATE_PATTERNS: dict[str, re.Pattern] = {
    "CN": re.compile(r"^[\u4e00-\u9fa5][A-Z][A-Z0-9]{4,6}$"),
    "KR": re.compile(r"^(?:[가-힣]{2})?\d{2,3}[가-힣]\d{4}$"),
    "JP": re.compile(r"^[\u4e00-\u9fff\u3040-\u30ff]{1,4}\d{2,3}[\u3040-\u309f]\d{4}$"),
}

_COUNTRY_ALIASES = {
    "CN": "CN", "CHN": "CN", "CHINA": "CN",
    "KR": "KR", "KOR": "KR", "KOREA": "KR",
    "JP": "JP", "JPN": "JP", "JAPAN": "JP",
}
_DEFAULT = "CN"

_charset_cache: dict = {"key": None, "chars": ""}


def normalize_country(code: str | None) -> str:
    c = str(code or "").strip().upper()
    return _COUNTRY_ALIASES.get(c, _DEFAULT)


def country() -> str:
    """本机安装时选定的车牌国家（环境变量 PLATE_COUNTRY，默认 CN）。"""
    return normalize_country(os.getenv("PLATE_COUNTRY", ""))


def charset_for(code: str | None = None) -> str:
    return PLATE_CHARSETS.get(normalize_country(code or country()), PLATE_CHARSETS[_DEFAULT])


def pattern_for(code: str | None = None) -> re.Pattern:
    return PLATE_PATTERNS.get(normalize_country(code or rule_country()), PLATE_PATTERNS[_DEFAULT])


def charset_country(charset: str) -> str:
    """字符集对应的国家代码（找不到返回空串）。"""
    for code, cs in PLATE_CHARSETS.items():
        if cs == charset:
            return code
    return ""


def _rec_meta_charset() -> str:
    """读车牌识别模型 meta 选字符集：优先 meta.charset，其次按 chars 字数匹配，最后按国家默认。"""
    try:
        meta = json.loads(REC_META_PATH.read_text(encoding="utf-8")) if REC_META_PATH.is_file() else {}
    except Exception:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    cs = str(meta.get("charset") or "")
    if len(cs) >= 2:
        return cs
    try:
        n = int(meta.get("chars") or 0)
    except (TypeError, ValueError):
        n = 0
    if n > 0:
        hits = [v for v in PLATE_CHARSETS.values() if len(v) == n]
        if len(hits) == 1:
            return hits[0]
    return charset_for()


def active_charset() -> str:
    """当前车牌识别模型使用的字符集（按 meta 文件 mtime 缓存，热更新自动切换）。"""
    try:
        st = REC_META_PATH.stat()
        mtime = (st.st_mtime_ns, st.st_size)
    except OSError:
        mtime = (0, 0)
    key = (mtime, country())
    if _charset_cache["key"] == key and _charset_cache["chars"]:
        return _charset_cache["chars"]
    cs = _rec_meta_charset()
    _charset_cache["key"] = key
    _charset_cache["chars"] = cs
    return cs


def rule_country() -> str:
    """当前应使用的车牌格式规则国家：跟随已加载模型字符集；识别不出字符集时按安装国家。"""
    return charset_country(active_charset()) or country()


def text_ok(text: str, code: str | None = None) -> bool:
    """严格格式校验（按国家）。code 为空时按当前模型字符集对应的国家规则。"""
    c = normalize_country(code) if code else rule_country()
    t = str(text or "")
    if c == "KR":
        return bool(PLATE_PATTERNS["KR"].match(t))
    if c == "JP":
        return bool(PLATE_PATTERNS["JP"].match(t))
    # CN：省份简称 + 字母 + 4~5 位字母数字（7 位普通牌 / 8 位新能源牌）
    if len(t) not in (7, 8):
        return False
    if t[0] not in CN_PROVINCES:
        return False
    if not ("A" <= t[1] <= "Z"):
        return False
    body = t[2:]
    for ch in body:
        if not ("0" <= ch <= "9" or "A" <= ch <= "Z" or ch in CN_SUFFIX):
            return False
    if len(t) == 8 and any(ch in CN_SUFFIX for ch in body):
        return False
    return sum(ch.isdigit() for ch in t) >= 2


def looks_like(text: str, code: str | None = None) -> bool:
    """通用 OCR 兜底形态判断（按国家）：允许缺字/多字的不完整结果，排除车型尾标等噪声。"""
    c = normalize_country(code) if code else rule_country()
    t = str(text or "")
    if text_ok(t, c):
        return True
    if c == "KR":
        if not 6 <= len(t) <= 10:
            return False
        digits = sum(ch.isdigit() for ch in t)
        hangul = sum("가" <= ch <= "힣" for ch in t)
        other = len(t) - digits - hangul
        return digits >= 5 and hangul <= 2 and other == 0
    if c == "JP":
        if not 6 <= len(t) <= 12:
            return False
        digits = sum(ch.isdigit() for ch in t)
        kana = sum("\u3040" <= ch <= "\u30ff" for ch in t)
        kanji = sum("\u4e00" <= ch <= "\u9fff" for ch in t)
        other = len(t) - digits - kana - kanji
        return digits >= 4 and kana >= 1 and other == 0
    # CN（原逻辑）：允许缺省份汉字的局部结果（如 V269桂），排除车型尾标（GLC260）
    if not 5 <= len(t) <= 8:
        return False
    digits = sum(ch.isdigit() for ch in t)
    letters = sum("A" <= ch <= "Z" for ch in t)
    chinese = sum("\u4e00" <= ch <= "\u9fa5" for ch in t)
    if chinese > 1 or digits < 3:
        return False
    if chinese == 1:
        return any(ch in CN_PLATE_CHINESE for ch in t)
    return letters >= 1 and t[0].isalpha() and digits >= 4
