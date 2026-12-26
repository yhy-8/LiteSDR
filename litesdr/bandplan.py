"""Unified ITU Region 3 & China National Radio Frequency Allocation Bandplan (0.5 - 1785 MHz).

Aligned with 《中华人民共和国无线电频率划分规定》 and ITU Region 3 standards.
Covers the full RTL-SDR (R820T2 / R828D / Blog V4) tuning range (0.5 - 1766+ MHz).
Shared by:
1. Frontend live spectrum Bandplan Overlay (`live_canvas.js` + `#hoverTip`)
2. Physical Signal Health Inspector (`signal_inspector.py` Feature 6 prior context)
3. Optional user custom annotations from `settings.json` (`ui.custom_bandplan`)
"""

from __future__ import annotations

from typing import Any, Optional

# Category visual palette hints (frontend maps category -> subtle translucent color)
BANDPLAN_CATEGORIES: dict[str, dict[str, str]] = {
    "broadcast": {"label": "广播电视", "color": "#f59e0b"},
    "air": {"label": "航空通信/导航", "color": "#38bdf8"},
    "amateur": {"label": "业余无线电", "color": "#22c55e"},
    "maritime": {"label": "海事通信", "color": "#06b6d4"},
    "sat": {"label": "卫星/气象/导航", "color": "#a78bfa"},
    "public": {"label": "公众/专网/铁路", "color": "#ec4899"},
    "ism": {"label": "ISM/物联网", "color": "#14b8a6"},
    "land": {"label": "陆地移动/固定", "color": "#64748b"},
    "cellular": {"label": "蜂窝移动通信", "color": "#f97316"},
    "time": {"label": "标准授时", "color": "#eab308"},
    "custom": {"label": "自定义标注", "color": "#e879f9"},
}

# Comprehensive ITU Region 3 & China National Allocation Table (0.5 MHz - 1785 MHz)
# Each entry:
#   start_hz, end_hz: inclusive range in Hz
#   label: full Chinese label (for hover tooltip & inspector)
#   short: compact label (drawn inside the 16px spectrum bar when pixel width >= 44px)
#   mode: typical modulation mode(s)
#   step_hz: standard channel raster in Hz (0 if non-channelized / broadband / pulse)
#   max_bw_hz: typical expected single-channel occupied bandwidth upper bound (for inspector sanity check)
#   category: color/semantic group
#   note: brief standard / practical note
BANDPLAN_SEGMENTS: list[dict[str, Any]] = [
    # ==================== MF & HF (0.5 - 30 MHz) ====================
    {"start_hz": 500_000, "end_hz": 526_500, "label": "海事安全 NAVTEX (518k)", "short": "NAVTEX", "mode": "FSK/CW", "step_hz": 1_000, "max_bw_hz": 4_000, "category": "maritime", "note": "518kHz 国际海事气象/航行警告广播"},
    {"start_hz": 526_500, "end_hz": 1_606_500, "label": "中波广播 MW", "short": "中波MW", "mode": "AM", "step_hz": 9_000, "max_bw_hz": 12_000, "category": "broadcast", "note": "国标9kHz栅格，夜间天波传播远"},
    {"start_hz": 1_606_500, "end_hz": 1_800_000, "label": "中波固定/海事", "short": "MF移动", "mode": "USB/AM", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "maritime", "note": "固定/移动及无线电导航"},
    {"start_hz": 1_800_000, "end_hz": 2_000_000, "label": "业余 160m", "short": "业余160m", "mode": "LSB/CW", "step_hz": 1_000, "max_bw_hz": 4_000, "category": "amateur", "note": "夜间中波业余通联"},
    {"start_hz": 2_000_000, "end_hz": 2_300_000, "label": "海事中波 (2182k遇险)", "short": "海事MF", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 6_000, "category": "maritime", "note": "2182kHz 国际遇险与呼叫"},
    {"start_hz": 2_300_000, "end_hz": 2_495_000, "label": "短波 120m 广播", "short": "120m广播", "mode": "AM", "step_hz": 5_000, "max_bw_hz": 12_000, "category": "broadcast", "note": "热带波段广播"},
    {"start_hz": 2_495_000, "end_hz": 2_505_000, "label": "标准授时 BPM 2.5M", "short": "BPM授时", "mode": "AM", "step_hz": 0, "max_bw_hz": 10_000, "category": "time", "note": "2.5MHz 国家标准时间频率发播"},
    {"start_hz": 2_505_000, "end_hz": 3_200_000, "label": "HF 固定/移动", "short": "HF移动", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "含航空/海事区域移动"},
    {"start_hz": 3_200_000, "end_hz": 3_400_000, "label": "短波 90m 广播", "short": "90m广播", "mode": "AM", "step_hz": 5_000, "max_bw_hz": 12_000, "category": "broadcast", "note": "短波广播"},
    {"start_hz": 3_400_000, "end_hz": 3_500_000, "label": "航空短波 HF", "short": "航空HF", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 6_000, "category": "air", "note": "远程航空移动(R)"},
    {"start_hz": 3_500_000, "end_hz": 3_900_000, "label": "业余 80m", "short": "业余80m", "mode": "LSB/CW", "step_hz": 1_000, "max_bw_hz": 4_000, "category": "amateur", "note": "夜间区域业余通联"},
    {"start_hz": 3_900_000, "end_hz": 4_000_000, "label": "短波 75m 广播", "short": "75m广播", "mode": "AM", "step_hz": 5_000, "max_bw_hz": 12_000, "category": "broadcast", "note": "ITU 3区短波广播"},
    {"start_hz": 4_000_000, "end_hz": 4_438_000, "label": "海事短波 4M", "short": "海事4M", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 6_000, "category": "maritime", "note": "远洋海事语音与气象传真"},
    {"start_hz": 4_438_000, "end_hz": 4_750_000, "label": "HF 固定/航空", "short": "HF固定", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "含 4.65-4.75M 航空移动"},
    {"start_hz": 4_750_000, "end_hz": 4_995_000, "label": "短波 60m 广播", "short": "60m广播", "mode": "AM", "step_hz": 5_000, "max_bw_hz": 12_000, "category": "broadcast", "note": "国内及区域短波广播"},
    {"start_hz": 4_995_000, "end_hz": 5_005_000, "label": "标准授时 BPM 5M", "short": "BPM 5M", "mode": "AM", "step_hz": 0, "max_bw_hz": 10_000, "category": "time", "note": "5MHz 国家标准时间频率发播"},
    {"start_hz": 5_005_000, "end_hz": 5_351_500, "label": "HF 固定/移动", "short": "HF移动", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "固定/移动业务"},
    {"start_hz": 5_351_500, "end_hz": 5_366_500, "label": "业余 60m", "short": "业余60m", "mode": "USB/CW", "step_hz": 1_000, "max_bw_hz": 4_000, "category": "amateur", "note": "WRC-15 业余次要业务"},
    {"start_hz": 5_366_500, "end_hz": 5_900_000, "label": "HF 固定/航空", "short": "HF固定", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "含 5.48-5.73M 航空移动"},
    {"start_hz": 5_900_000, "end_hz": 6_200_000, "label": "短波 49m 广播", "short": "49m广播", "mode": "AM", "step_hz": 5_000, "max_bw_hz": 12_000, "category": "broadcast", "note": "常用国际/国内短波广播"},
    {"start_hz": 6_200_000, "end_hz": 6_525_000, "label": "海事短波 6M", "short": "海事6M", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 6_000, "category": "maritime", "note": "海事移动与气象播报"},
    {"start_hz": 6_525_000, "end_hz": 6_765_000, "label": "航空短波 6M", "short": "航空6M", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 6_000, "category": "air", "note": "远程航空语音/VOLMET"},
    {"start_hz": 6_765_000, "end_hz": 7_000_000, "label": "ISM 6.78M / HF固定", "short": "HF固定", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "6.78MHz ISM 及固定业务"},
    {"start_hz": 7_000_000, "end_hz": 7_200_000, "label": "业余 40m", "short": "业余40m", "mode": "LSB/CW", "step_hz": 1_000, "max_bw_hz": 4_000, "category": "amateur", "note": "最活跃短波业余频段 (7.050M/7.074M FT8)"},
    {"start_hz": 7_200_000, "end_hz": 7_450_000, "label": "短波 41m 广播", "short": "41m广播", "mode": "AM", "step_hz": 5_000, "max_bw_hz": 12_000, "category": "broadcast", "note": "高频活跃短波广播段"},
    {"start_hz": 7_450_000, "end_hz": 8_195_000, "label": "HF 固定/移动", "short": "HF固定", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "含 7.45-7.60M 广播延伸及固定链路"},
    {"start_hz": 8_195_000, "end_hz": 8_815_000, "label": "海事短波 8M", "short": "海事8M", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 6_000, "category": "maritime", "note": "8MHz 远洋海事及气象传真"},
    {"start_hz": 8_815_000, "end_hz": 9_040_000, "label": "航空短波 8M", "short": "航空8M", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 6_000, "category": "air", "note": "跨洋航路/VOLMET (8828/8843k)"},
    {"start_hz": 9_040_000, "end_hz": 9_400_000, "label": "HF 固定业务", "short": "HF固定", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "点对点固定短波通信"},
    {"start_hz": 9_400_000, "end_hz": 9_900_000, "label": "短波 31m 广播", "short": "31m广播", "mode": "AM", "step_hz": 5_000, "max_bw_hz": 12_000, "category": "broadcast", "note": "昼夜皆宜主力短波广播段"},
    {"start_hz": 9_900_000, "end_hz": 9_995_000, "label": "HF 固定业务", "short": "HF固定", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "固定通信"},
    {"start_hz": 9_995_000, "end_hz": 10_005_000, "label": "标准授时 BPM 10M", "short": "BPM 10M", "mode": "AM", "step_hz": 0, "max_bw_hz": 10_000, "category": "time", "note": "10MHz 国家标准时间频率发播"},
    {"start_hz": 10_005_000, "end_hz": 10_100_000, "label": "航空短波 10M", "short": "航空10M", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 6_000, "category": "air", "note": "远程航空移动"},
    {"start_hz": 10_100_000, "end_hz": 10_150_000, "label": "业余 30m", "short": "业余30m", "mode": "CW/数字", "step_hz": 1_000, "max_bw_hz": 3_000, "category": "amateur", "note": "窄带 CW/数字通联"},
    {"start_hz": 10_150_000, "end_hz": 11_175_000, "label": "HF 固定/移动", "short": "HF固定", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "固定与区域移动"},
    {"start_hz": 11_175_000, "end_hz": 11_400_000, "label": "航空短波 11M", "short": "航空11M", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 6_000, "category": "air", "note": "国际航路短波"},
    {"start_hz": 11_400_000, "end_hz": 11_600_000, "label": "HF 固定业务", "short": "HF固定", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "固定通信"},
    {"start_hz": 11_600_000, "end_hz": 12_100_000, "label": "短波 25m 广播", "short": "25m广播", "mode": "AM", "step_hz": 5_000, "max_bw_hz": 12_000, "category": "broadcast", "note": "日间及傍晚主力国际广播"},
    {"start_hz": 12_100_000, "end_hz": 12_230_000, "label": "HF 固定业务", "short": "HF固定", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "固定业务"},
    {"start_hz": 12_230_000, "end_hz": 13_200_000, "label": "海事短波 12M", "short": "海事12M", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 6_000, "category": "maritime", "note": "海事短波移动"},
    {"start_hz": 13_200_000, "end_hz": 13_360_000, "label": "航空短波 13M", "short": "航空13M", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 6_000, "category": "air", "note": "远程航空语音"},
    {"start_hz": 13_360_000, "end_hz": 13_570_000, "label": "ISM 13.56M / 射电天文", "short": "ISM 13.56", "mode": "数字", "step_hz": 0, "max_bw_hz": 20_000, "category": "ism", "note": "13.56MHz RFID/工业ISM"},
    {"start_hz": 13_570_000, "end_hz": 13_870_000, "label": "短波 22m 广播", "short": "22m广播", "mode": "AM", "step_hz": 5_000, "max_bw_hz": 12_000, "category": "broadcast", "note": "日间短波广播"},
    {"start_hz": 13_870_000, "end_hz": 14_000_000, "label": "HF 固定/移动", "short": "HF固定", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "固定通信"},
    {"start_hz": 14_000_000, "end_hz": 14_350_000, "label": "业余 20m", "short": "业余20m", "mode": "USB/CW", "step_hz": 1_000, "max_bw_hz": 4_000, "category": "amateur", "note": "主力远程 DX 业余频段 (14.270M/14.074M)"},
    {"start_hz": 14_350_000, "end_hz": 14_990_000, "label": "HF 固定/移动", "short": "HF固定", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "固定业务"},
    {"start_hz": 14_990_000, "end_hz": 15_010_000, "label": "标准授时 BPM 15M", "short": "BPM 15M", "mode": "AM", "step_hz": 0, "max_bw_hz": 10_000, "category": "time", "note": "15MHz 国家标准时间频率发播"},
    {"start_hz": 15_010_000, "end_hz": 15_100_000, "label": "航空短波 15M", "short": "航空15M", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 6_000, "category": "air", "note": "航空移动"},
    {"start_hz": 15_100_000, "end_hz": 15_800_000, "label": "短波 19m 广播", "short": "19m广播", "mode": "AM", "step_hz": 5_000, "max_bw_hz": 12_000, "category": "broadcast", "note": "日间国际短波广播"},
    {"start_hz": 15_800_000, "end_hz": 17_480_000, "label": "HF 固定/海事", "short": "HF/海事", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "maritime", "note": "含 16.36-17.41M 海事短波"},
    {"start_hz": 17_480_000, "end_hz": 17_900_000, "label": "短波 16m 广播", "short": "16m广播", "mode": "AM", "step_hz": 5_000, "max_bw_hz": 12_000, "category": "broadcast", "note": "日间远程短波广播"},
    {"start_hz": 17_900_000, "end_hz": 18_068_000, "label": "航空短波 17M", "short": "航空17M", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 6_000, "category": "air", "note": "航空移动"},
    {"start_hz": 18_068_000, "end_hz": 18_168_000, "label": "业余 17m", "short": "业余17m", "mode": "USB/CW", "step_hz": 1_000, "max_bw_hz": 4_000, "category": "amateur", "note": "WARC 业余频段"},
    {"start_hz": 18_168_000, "end_hz": 18_900_000, "label": "HF 固定/海事", "short": "HF移动", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "固定/海事移动"},
    {"start_hz": 18_900_000, "end_hz": 19_020_000, "label": "短波 15m 广播", "short": "15m广播", "mode": "AM", "step_hz": 5_000, "max_bw_hz": 12_000, "category": "broadcast", "note": "日间高波段广播"},
    {"start_hz": 19_020_000, "end_hz": 21_000_000, "label": "HF 固定/海事/授时", "short": "HF移动", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "含 20MHz 标准频率授时"},
    {"start_hz": 21_000_000, "end_hz": 21_450_000, "label": "业余 15m", "short": "业余15m", "mode": "USB/CW", "step_hz": 1_000, "max_bw_hz": 4_000, "category": "amateur", "note": "太阳活动高年 DX 主力段"},
    {"start_hz": 21_450_000, "end_hz": 21_850_000, "label": "短波 13m 广播", "short": "13m广播", "mode": "AM", "step_hz": 5_000, "max_bw_hz": 12_000, "category": "broadcast", "note": "日间国际短波广播"},
    {"start_hz": 21_850_000, "end_hz": 24_890_000, "label": "HF 海事/航空/固定", "short": "HF海事", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "maritime", "note": "含 22MHz 海事短波"},
    {"start_hz": 24_890_000, "end_hz": 24_990_000, "label": "业余 12m", "short": "业余12m", "mode": "USB/CW", "step_hz": 1_000, "max_bw_hz": 4_000, "category": "amateur", "note": "WARC 业余频段"},
    {"start_hz": 24_990_000, "end_hz": 25_670_000, "label": "HF 移动/海事", "short": "HF移动", "mode": "USB", "step_hz": 3_000, "max_bw_hz": 10_000, "category": "land", "note": "含 25MHz 标准频率"},
    {"start_hz": 25_670_000, "end_hz": 26_100_000, "label": "短波 11m 广播", "short": "11m广播", "mode": "AM/DRM", "step_hz": 5_000, "max_bw_hz": 12_000, "category": "broadcast", "note": "日间短波/DRM数字广播"},
    {"start_hz": 26_100_000, "end_hz": 26_965_000, "label": "HF 固定/移动", "short": "HF移动", "mode": "AM/NFM", "step_hz": 10_000, "max_bw_hz": 15_000, "category": "land", "note": "无线电控制与固定移动"},
    {"start_hz": 26_965_000, "end_hz": 27_405_000, "label": "CB 民用波段 / ISM 27M", "short": "CB 27M", "mode": "AM/NFM", "step_hz": 10_000, "max_bw_hz": 15_000, "category": "ism", "note": "27.12MHz ISM 及民用遥控/CB"},
    {"start_hz": 27_405_000, "end_hz": 28_000_000, "label": "HF 固定/移动", "short": "HF移动", "mode": "NFM/AM", "step_hz": 10_000, "max_bw_hz": 15_000, "category": "land", "note": "固定/移动业务"},
    {"start_hz": 28_000_000, "end_hz": 29_700_000, "label": "业余 10m", "short": "业余10m", "mode": "USB/NFM", "step_hz": 10_000, "max_bw_hz": 16_000, "category": "amateur", "note": "29.600MHz FM 呼叫及突发 E 层 DX"},
    {"start_hz": 29_700_000, "end_hz": 30_000_000, "label": "固定/移动", "short": "固定移动", "mode": "NFM", "step_hz": 12_500, "max_bw_hz": 16_000, "category": "land", "note": "HF/VHF 过渡段"},

    # ==================== VHF (30 - 300 MHz) ====================
    {"start_hz": 30_000_000, "end_hz": 48_500_000, "label": "VHF 低段移动/微功率", "short": "VHF低段", "mode": "NFM", "step_hz": 12_500, "max_bw_hz": 20_000, "category": "land", "note": "陆地移动及 40.68MHz ISM 微功率"},
    {"start_hz": 48_500_000, "end_hz": 50_000_000, "label": "VHF 电视 DS-1 / 移动", "short": "VHF电视", "mode": "DTMB", "step_hz": 0, "max_bw_hz": 8_000_000, "category": "broadcast", "note": "国标地面电视 1 频道起端"},
    {"start_hz": 50_000_000, "end_hz": 54_000_000, "label": "业余 6m", "short": "业余6m", "mode": "USB/NFM", "step_hz": 12_500, "max_bw_hz": 16_000, "category": "amateur", "note": "魔术波段 (50.110M SSB / 51.0M FM)"},
    {"start_hz": 54_000_000, "end_hz": 72_000_000, "label": "VHF 电视 DS-2~3 / 固定", "short": "VHF电视", "mode": "DTMB", "step_hz": 0, "max_bw_hz": 8_000_000, "category": "broadcast", "note": "国标 VHF 低段广播电视"},
    {"start_hz": 72_000_000, "end_hz": 76_000_000, "label": "航空指点标 / 航模遥控", "short": "75M指点标", "mode": "AM/NFM", "step_hz": 20_000, "max_bw_hz": 20_000, "category": "air", "note": "75MHz 航空指点信标及 72M 遥控"},
    {"start_hz": 76_000_000, "end_hz": 87_000_000, "label": "电视 DS-4~5 / 校园调频", "short": "校园FM/TV", "mode": "WFM/DTMB", "step_hz": 100_000, "max_bw_hz": 220_000, "category": "broadcast", "note": "国标电视 4-5 频道及校园广播"},
    {"start_hz": 87_000_000, "end_hz": 108_000_000, "label": "FM 调频广播", "short": "FM广播", "mode": "WFM", "step_hz": 100_000, "max_bw_hz": 240_000, "category": "broadcast", "note": "国标 87-108MHz 立体声调频广播"},
    {"start_hz": 108_000_000, "end_hz": 117_975_000, "label": "航空导航 VOR/ILS", "short": "航空导航", "mode": "AM", "step_hz": 50_000, "max_bw_hz": 16_000, "category": "air", "note": "甚高频全向信标 VOR / 盲降航向道 ILS"},
    {"start_hz": 117_975_000, "end_hz": 137_000_000, "label": "航空语音 Airband", "short": "航空语音", "mode": "AM", "step_hz": 25_000, "max_bw_hz": 16_000, "category": "air", "note": "塔台/进近/区调/ATIS (121.5M 国际遇险)"},
    {"start_hz": 137_000_000, "end_hz": 138_000_000, "label": "气象卫星 Meteor/NOAA", "short": "气象卫星", "mode": "LRPT/数字", "step_hz": 0, "max_bw_hz": 140_000, "category": "sat", "note": "137.9MHz Meteor-M2 数字云图下行"},
    {"start_hz": 138_000_000, "end_hz": 144_000_000, "label": "VHF 专用移动/空间", "short": "VHF专网", "mode": "NFM", "step_hz": 12_500, "max_bw_hz": 20_000, "category": "land", "note": "专用移动通信及空间操作"},
    {"start_hz": 144_000_000, "end_hz": 148_000_000, "label": "业余 2m", "short": "业余2m", "mode": "NFM/SSB", "step_hz": 12_500, "max_bw_hz": 20_000, "category": "amateur", "note": "145.0M 直频呼叫 · 145.800M ISS 空间站下行"},
    {"start_hz": 148_000_000, "end_hz": 150_050_000, "label": "移动卫星/专用通信", "short": "卫星/专网", "mode": "NFM/数字", "step_hz": 12_500, "max_bw_hz": 25_000, "category": "sat", "note": "低轨移动卫星上行与专用移动"},
    {"start_hz": 150_050_000, "end_hz": 156_000_000, "label": "VHF 专网/陆地移动", "short": "VHF专网", "mode": "NFM", "step_hz": 12_500, "max_bw_hz": 20_000, "category": "land", "note": "专网调度、林业/水利/工业对讲"},
    {"start_hz": 156_000_000, "end_hz": 162_050_000, "label": "海事 VHF / AIS", "short": "海事/AIS", "mode": "NFM/GMSK", "step_hz": 25_000, "max_bw_hz": 25_000, "category": "maritime", "note": "156.8M Ch16 安全 · 161.975/162.025M AIS"},
    {"start_hz": 162_050_000, "end_hz": 167_000_000, "label": "专网调度/水文气象", "short": "水文专网", "mode": "NFM", "step_hz": 12_500, "max_bw_hz": 20_000, "category": "land", "note": "专网对讲及水文遥测"},
    {"start_hz": 167_000_000, "end_hz": 223_000_000, "label": "VHF 电视 DS-6~12 / DAB", "short": "VHF电视/DAB", "mode": "DTMB/DAB", "step_hz": 0, "max_bw_hz": 8_000_000, "category": "broadcast", "note": "国标 VHF 高段数字电视与数字音频广播"},
    {"start_hz": 223_000_000, "end_hz": 235_000_000, "label": "专用无线数传/电力遥测", "short": "230M数传", "mode": "数字/NFM", "step_hz": 25_000, "max_bw_hz": 28_000, "category": "land", "note": "国标 230MHz 电力/工业无线专网"},
    {"start_hz": 235_000_000, "end_hz": 300_000_000, "label": "航空/卫星通信 (UHF Satcom)", "short": "航空/卫通", "mode": "AM/NFM", "step_hz": 25_000, "max_bw_hz": 30_000, "category": "sat", "note": "移动卫星下行及航空移动业务"},

    # ==================== UHF (300 - 1200 MHz) ====================
    {"start_hz": 300_000_000, "end_hz": 328_600_000, "label": "UHF 专用/航空移动", "short": "UHF移动", "mode": "AM/NFM", "step_hz": 25_000, "max_bw_hz": 28_000, "category": "land", "note": "固定/移动与卫星移动"},
    {"start_hz": 328_600_000, "end_hz": 335_400_000, "label": "航空下滑道 ILS", "short": "ILS下滑道", "mode": "AM", "step_hz": 50_000, "max_bw_hz": 20_000, "category": "air", "note": "仪表着陆系统下滑信标"},
    {"start_hz": 335_400_000, "end_hz": 351_000_000, "label": "固定/移动通信", "short": "固定移动", "mode": "NFM", "step_hz": 12_500, "max_bw_hz": 22_000, "category": "land", "note": "专用移动业务"},
    {"start_hz": 351_000_000, "end_hz": 366_000_000, "label": "数字集群 PDT / 政务专网", "short": "PDT集群", "mode": "数字/NFM", "step_hz": 12_500, "max_bw_hz": 20_000, "category": "public", "note": "国标 350MHz 政务/应急数字集群"},
    {"start_hz": 366_000_000, "end_hz": 399_900_000, "label": "专用集群/移动通信", "short": "UHF集群", "mode": "NFM/数字", "step_hz": 12_500, "max_bw_hz": 25_000, "category": "land", "note": "含 380-399.9M 专用集群通信"},
    {"start_hz": 399_900_000, "end_hz": 406_000_000, "label": "气象探空/卫星辅助", "short": "气象探空", "mode": "FSK/数字", "step_hz": 25_000, "max_bw_hz": 30_000, "category": "sat", "note": "400.15-406M 气象气球探空仪 Radiosonde"},
    {"start_hz": 406_000_000, "end_hz": 406_100_000, "label": "国际遇险信标 EPIRB", "short": "遇险信标", "mode": "数字", "step_hz": 0, "max_bw_hz": 100_000, "category": "sat", "note": "Cospas-Sarsat 全球卫星搜救"},
    {"start_hz": 406_100_000, "end_hz": 409_750_000, "label": "UHF 专网对讲/移动", "short": "UHF专网", "mode": "NFM", "step_hz": 12_500, "max_bw_hz": 20_000, "category": "land", "note": "陆地移动及射电天文保护"},
    {"start_hz": 409_750_000, "end_hz": 410_000_000, "label": "公众对讲机 (409M)", "short": "公众对讲", "mode": "NFM", "step_hz": 12_500, "max_bw_hz": 18_000, "category": "public", "note": "国内免执照民用对讲 20 频点 (0.5W)"},
    {"start_hz": 410_000_000, "end_hz": 430_000_000, "label": "UHF 陆地移动/专网", "short": "UHF对讲", "mode": "NFM/DMR", "step_hz": 12_500, "max_bw_hz": 20_000, "category": "land", "note": "商业/物业/工程对讲与数传"},
    {"start_hz": 430_000_000, "end_hz": 433_050_000, "label": "业余 70cm", "short": "业余70cm", "mode": "NFM/SSB", "step_hz": 12_500, "max_bw_hz": 20_000, "category": "amateur", "note": "业余卫星/SSB/直频段"},
    {"start_hz": 433_050_000, "end_hz": 434_790_000, "label": "ISM 433 物联网/遥控", "short": "ISM 433", "mode": "ASK/FSK", "step_hz": 25_000, "max_bw_hz": 60_000, "category": "ism", "note": "433.92M 胎压/气象站/遥控/业余共用"},
    {"start_hz": 434_790_000, "end_hz": 440_000_000, "label": "业余 70cm 中继/直频", "short": "业余70cm", "mode": "NFM/DMR", "step_hz": 12_500, "max_bw_hz": 20_000, "category": "amateur", "note": "438.500M 业余呼叫 · 435-438M 业余卫星"},
    {"start_hz": 440_000_000, "end_hz": 450_000_000, "label": "无线电定位/专用移动", "short": "定位/专网", "mode": "NFM", "step_hz": 12_500, "max_bw_hz": 25_000, "category": "land", "note": "无线电定位与专用通信"},
    {"start_hz": 450_000_000, "end_hz": 457_000_000, "label": "UHF 专网对讲", "short": "UHF专网", "mode": "NFM/DMR", "step_hz": 12_500, "max_bw_hz": 20_000, "category": "land", "note": "陆地移动专网通信"},
    {"start_hz": 457_000_000, "end_hz": 468_000_000, "label": "铁路无线列调/专网", "short": "铁路/专网", "mode": "NFM", "step_hz": 12_500, "max_bw_hz": 20_000, "category": "public", "note": "457/467M 铁路无线列调与调度专网"},
    {"start_hz": 468_000_000, "end_hz": 470_000_000, "label": "专用移动/气象遥测", "short": "专网遥测", "mode": "NFM/FSK", "step_hz": 12_500, "max_bw_hz": 20_000, "category": "land", "note": "专网与遥测链路"},
    {"start_hz": 470_000_000, "end_hz": 510_000_000, "label": "CN470 LoRa / 地面数字电视", "short": "LoRa/DTMB", "mode": "LoRa/DTMB", "step_hz": 200_000, "max_bw_hz": 500_000, "category": "ism", "note": "国标 470-510MHz 物联网表计 LoRaWAN 与 DTV"},
    {"start_hz": 510_000_000, "end_hz": 702_000_000, "label": "UHF 地面数字电视 DTMB", "short": "UHF数字电视", "mode": "DTMB", "step_hz": 0, "max_bw_hz": 8_000_000, "category": "broadcast", "note": "国标 DS-18~36 地面高清电视 (8MHz 信道)"},
    {"start_hz": 702_000_000, "end_hz": 798_000_000, "label": "5G 700M 黄金频段 (n28)", "short": "5G n28", "mode": "5G NR", "step_hz": 0, "max_bw_hz": 30_000_000, "category": "cellular", "note": "中国广电/移动 700MHz 5G 广覆盖"},
    {"start_hz": 798_000_000, "end_hz": 885_000_000, "label": "4G/5G 800M (B5/B26) / 集群", "short": "LTE 800M", "mode": "LTE/NR", "step_hz": 0, "max_bw_hz": 20_000_000, "category": "cellular", "note": "800MHz 蜂窝通信与 800M 数字集群"},
    {"start_hz": 885_000_000, "end_hz": 920_000_000, "label": "移动通信 900M 上行 (B8)", "short": "LTE 900UL", "mode": "LTE/GSM", "step_hz": 200_000, "max_bw_hz": 10_000_000, "category": "cellular", "note": "900MHz 蜂窝上行与铁路 GSM-R"},
    {"start_hz": 920_000_000, "end_hz": 925_000_000, "label": "中国 UHF RFID / 微功率", "short": "RFID 920", "mode": "数字/跳频", "step_hz": 250_000, "max_bw_hz": 250_000, "category": "ism", "note": "国标 920-925MHz 射频识别与物联网"},
    {"start_hz": 925_000_000, "end_hz": 960_000_000, "label": "移动通信 900M 下行 (B8)", "short": "LTE 900DL", "mode": "LTE/GSM", "step_hz": 200_000, "max_bw_hz": 10_000_000, "category": "cellular", "note": "900MHz 蜂窝基站下行与铁路 GSM-R"},
    {"start_hz": 960_000_000, "end_hz": 1_089_000_000, "label": "航空测距 DME / 二次雷达", "short": "航空DME", "mode": "脉冲", "step_hz": 1_000_000, "max_bw_hz": 1_000_000, "category": "air", "note": "航空测距仪 DME 与 1030M 雷达询问"},
    {"start_hz": 1_089_000_000, "end_hz": 1_091_000_000, "label": "ADS-B 飞机应答 (1090M)", "short": "ADS-B", "mode": "脉冲/数字", "step_hz": 0, "max_bw_hz": 2_000_000, "category": "air", "note": "1090MHz 民航广播式自动相关监视"},
    {"start_hz": 1_091_000_000, "end_hz": 1_164_000_000, "label": "航空测距 DME / 导航", "short": "航空DME", "mode": "脉冲", "step_hz": 1_000_000, "max_bw_hz": 1_000_000, "category": "air", "note": "航空无线电导航 DME/TACAN"},
    {"start_hz": 1_164_000_000, "end_hz": 1_215_000_000, "label": "卫星导航 GNSS (L5/北斗B2)", "short": "GNSS L5/B2", "mode": "扩频", "step_hz": 0, "max_bw_hz": 20_000_000, "category": "sat", "note": "1176.45M GPS L5/北斗B2a · 1207.14M 北斗B2b"},

    # ==================== L-Band (1215 - 1785 MHz) ====================
    {"start_hz": 1_215_000_000, "end_hz": 1_240_000_000, "label": "卫星导航 GNSS (GPS L2)", "short": "GNSS L2", "mode": "扩频", "step_hz": 0, "max_bw_hz": 20_000_000, "category": "sat", "note": "1227.60MHz GPS L2 及卫星地球探测"},
    {"start_hz": 1_240_000_000, "end_hz": 1_300_000_000, "label": "业余 23cm / 北斗 B3 导航", "short": "业余23cm", "mode": "NFM/SSB", "step_hz": 25_000, "max_bw_hz": 30_000, "category": "amateur", "note": "1268.52M 北斗B3I · 1296MHz 业余 23cm DX"},
    {"start_hz": 1_300_000_000, "end_hz": 1_350_000_000, "label": "航空一次监视雷达 (L波段)", "short": "航空雷达", "mode": "脉冲", "step_hz": 0, "max_bw_hz": 10_000_000, "category": "air", "note": "民航航路远程一次雷达与无线电定位"},
    {"start_hz": 1_350_000_000, "end_hz": 1_400_000_000, "label": "L波段固定/移动/定位", "short": "L段移动", "mode": "数字", "step_hz": 0, "max_bw_hz": 10_000_000, "category": "land", "note": "固定/移动及无线电定位业务"},
    {"start_hz": 1_400_000_000, "end_hz": 1_427_000_000, "label": "射电天文 / 中性氢 21cm 谱线", "short": "射电氢线", "mode": "射电天文", "step_hz": 0, "max_bw_hz": 5_000_000, "category": "sat", "note": "1420.406MHz 银河系中性氢谱线（全球禁发无源保护）"},
    {"start_hz": 1_427_000_000, "end_hz": 1_452_000_000, "label": "1.4G 无人机链路 / 政务宽带专网", "short": "1.4G专网", "mode": "OFDM/数字", "step_hz": 0, "max_bw_hz": 20_000_000, "category": "public", "note": "含国标 1430-1444MHz 无人机图传与应急专网"},
    {"start_hz": 1_452_000_000, "end_hz": 1_492_000_000, "label": "L波段数字广播 DAB / 移动下行", "short": "L段DAB", "mode": "DAB/LTE", "step_hz": 0, "max_bw_hz": 20_000_000, "category": "broadcast", "note": "L波段数字声音广播与移动补充下行 (SDL)"},
    {"start_hz": 1_492_000_000, "end_hz": 1_518_000_000, "label": "L波段固定/移动业务", "short": "L段固定", "mode": "数字", "step_hz": 0, "max_bw_hz": 10_000_000, "category": "land", "note": "固定与陆地移动无线通信"},
    {"start_hz": 1_518_000_000, "end_hz": 1_559_000_000, "label": "海事卫星 Inmarsat / 卫通下行", "short": "Inmarsat", "mode": "BPSK/QPSK", "step_hz": 2_500, "max_bw_hz": 40_000, "category": "sat", "note": "1537-1545MHz Inmarsat STD-C / AERO 航空卫通下行"},
    {"start_hz": 1_559_000_000, "end_hz": 1_610_000_000, "label": "卫星导航 GNSS (GPS L1/北斗B1)", "short": "GNSS L1/B1", "mode": "扩频", "step_hz": 0, "max_bw_hz": 20_000_000, "category": "sat", "note": "1561.1M 北斗B1I · 1575.42M GPS L1/北斗B1C · 1602M GLONASS"},
    {"start_hz": 1_610_000_000, "end_hz": 1_626_500_000, "label": "铱星 Iridium / 低轨卫星移动", "short": "铱星Iridium", "mode": "QPSK/TDMA", "step_hz": 41_667, "max_bw_hz": 60_000, "category": "sat", "note": "1616-1626.5MHz 铱星 Iridium 突发寻呼与通信"},
    {"start_hz": 1_626_500_000, "end_hz": 1_660_500_000, "label": "海事卫星 Inmarsat 上行 (MSS)", "short": "卫通上行", "mode": "数字", "step_hz": 0, "max_bw_hz": 200_000, "category": "sat", "note": "同步卫星移动通信终端上行频段"},
    {"start_hz": 1_660_500_000, "end_hz": 1_670_000_000, "label": "射电天文 (OH 羟基谱线)", "short": "射电OH线", "mode": "射电天文", "step_hz": 0, "max_bw_hz": 5_000_000, "category": "sat", "note": "1665/1667MHz 星际羟基(OH)射电天文保护段"},
    {"start_hz": 1_670_000_000, "end_hz": 1_710_000_000, "label": "气象卫星 L波段 HRPT (风云/NOAA)", "short": "气象HRPT", "mode": "BPSK/HRPT", "step_hz": 0, "max_bw_hz": 4_000_000, "category": "sat", "note": "1690-1710MHz 风云/NOAA/Meteor 高分辨云图下行"},
    {"start_hz": 1_710_000_000, "end_hz": 1_785_000_000, "label": "4G/5G 1800M 上行 (B3/n3)", "short": "LTE 1800UL", "mode": "LTE/NR", "step_hz": 0, "max_bw_hz": 20_000_000, "category": "cellular", "note": "1710-1785MHz 移动/联通/电信 FDD Band 3 上行"},
]


def normalize_custom_bandplan(raw: Any) -> list[dict[str, Any]]:
    """Validate optional user-defined custom bandplan markers from settings.json."""
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            s_hz = int(item["start_hz"])
            e_hz = int(item["end_hz"])
        except (KeyError, TypeError, ValueError):
            continue
        lo, hi = min(s_hz, e_hz), max(s_hz, e_hz)
        if hi <= lo:
            continue
        label = str(item.get("label") or "").strip()
        if not label:
            continue
        short = str(item.get("short") or label[:8]).strip()
        cat = str(item.get("category") or "custom").strip()
        if cat not in BANDPLAN_CATEGORIES:
            cat = "custom"
        out.append(
            {
                "start_hz": lo,
                "end_hz": hi,
                "label": label,
                "short": short,
                "mode": str(item.get("mode") or "").strip(),
                "step_hz": max(0, int(item.get("step_hz") or 0)),
                "max_bw_hz": max(0, int(item.get("max_bw_hz") or 0)),
                "category": cat,
                "note": str(item.get("note") or "").strip(),
                "custom": True,
            }
        )
    return out


def get_bandplan_segments(custom_segments: Any = None) -> list[dict[str, Any]]:
    """Return built-in ITU R3 / China national bandplan plus any valid user custom entries."""
    segs = [dict(s) for s in BANDPLAN_SEGMENTS]
    custom = normalize_custom_bandplan(custom_segments)
    if custom:
        segs.extend(custom)
    return segs


def lookup_bandplan(freq_hz: float, custom_segments: Any = None) -> Optional[dict[str, Any]]:
    """Find the most specific bandplan segment containing `freq_hz` (custom entries win ties)."""
    f = float(freq_hz)
    best: Optional[dict[str, Any]] = None
    best_key: Optional[tuple[int, int]] = None

    for seg in normalize_custom_bandplan(custom_segments):
        if seg["start_hz"] <= f <= seg["end_hz"]:
            key = (0, seg["end_hz"] - seg["start_hz"])
            if best_key is None or key < best_key:
                best = seg
                best_key = key

    if best is not None:
        return best

    for seg in BANDPLAN_SEGMENTS:
        if seg["start_hz"] <= f <= seg["end_hz"]:
            key = (1, seg["end_hz"] - seg["start_hz"])
            if best_key is None or key < best_key:
                best = seg
                best_key = key
    return best


def infer_default_mode(freq_hz: int) -> str:
    """Infer standard demodulation mode from frequency band (WFM / AM / NFM)."""
    f = int(freq_hz)
    if 87_000_000 <= f <= 108_500_000:
        return "WFM"
    if (108_500_000 < f <= 137_500_000) or f < 30_000_000:
        return "AM"
    return "NFM"


def infer_channel_profile(freq_hz: int) -> tuple[float, float, int, int]:
    """Return `(lo_off_hz, hi_off_hz, sep_hz, snap_hz)` matched to the radio band of `freq_hz`.

    Note: `sep_hz` is set ~70-80% of nominal channel spacing so adjacent channels
    (e.g. 5 kHz HF or 12.5 kHz UHF) are never accidentally merged by FFT bin rounding.
    - HF / MW (<30 MHz): 5 kHz channels -> +-3 kHz window (6 kHz), 3.5 kHz sep, 500 Hz snap
    - FM Broadcast (87~108.5 MHz): wide channels -> +-90 kHz window (180 kHz), 50 kHz sep, 10 kHz snap
    - Airband (108.5~137.5 MHz): 25 kHz AM voice -> +-5 kHz window (10 kHz), 15 kHz sep, 2.5 kHz snap
    - VHF/UHF walkie-talkie / amateur / ISM: 12.5 kHz NFM -> +-6.25 kHz window (12.5 kHz), 10 kHz sep, 2.5 kHz snap
    """
    f = int(freq_hz)
    if f < 30_000_000:
        return -3_000.0, 3_000.0, 3_500, 500
    if 87_000_000 <= f <= 108_500_000:
        return -90_000.0, 90_000.0, 50_000, 10_000
    if 108_500_000 < f <= 137_500_000:
        return -5_000.0, 5_000.0, 15_000, 2_500
    return -6_250.0, 6_250.0, 10_000, 2_500


def infer_fallback_bw(mode: str, freq_hz: Optional[int], default_bw_hz: int) -> int:
    """Return band-aware fallback demodulation bandwidth when adaptive OBW cannot lock."""
    m = str(mode).upper()
    if freq_hz is not None:
        f = int(freq_hz)
        if m == "AM" and f < 30_000_000:
            return 6_000
        if m == "AM" and 108_500_000 < f <= 137_500_000:
            return 10_000
        if m == "WFM" and 87_000_000 <= f <= 108_500_000:
            return 180_000
    return int(default_bw_hz)
