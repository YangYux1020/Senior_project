"""
自動生成《聯邦學習慢性病風險預測系統》20 分鐘專題報告簡報（13 頁：P1～P12 ＋ P13 隱藏備用頁）
- 嚴格依據《三人報告大綱_20分簡報與Demo.md》之版面配置、避重原則與防劇透規範
- 自動產生去劇透遮罩圖（Word_Graph/masked_*.png），不覆蓋原始圖檔
- 產出檔案：聯邦學習慢性病風險預測系統_20分報告簡報.pptx（16:9 寬螢幕）
"""

import os
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

# ==========================================
# 全域視覺色彩與字型規格（醫療科技專業風）
# ==========================================
C_PRIMARY = RGBColor(0x1E, 0x3A, 0x8A)      # 深海藍（主色）
C_PRIMARY_DARK = RGBColor(0x17, 0x25, 0x54) # 深夜藍
C_PRIMARY_LIGHT = RGBColor(0xEF, 0xF6, 0xFF)# 淺藍底
C_INDIGO = RGBColor(0x43, 0x38, 0xCA)       # 靛藍（Personalized FL）
C_INDIGO_BG = RGBColor(0xEE, 0xF2, 0xFF)    # 淺靛藍底
C_TEAL = RGBColor(0x0D, 0x94, 0x88)         # 醫療青（輔色）
C_TEAL_BG = RGBColor(0xF0, 0xFD, 0xFA)      # 淺青底
C_TEAL_TEXT = RGBColor(0x99, 0xF6, 0xE4)    # 深底亮青字
C_AMBER = RGBColor(0xD9, 0x77, 0x06)        # 琥珀橘（重點高亮）
C_AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)     # 淺橘底
C_RED = RGBColor(0xDC, 0x26, 0x26)          # 警示紅
C_RED_BG = RGBColor(0xFE, 0xF2, 0xF2)       # 淺紅底
C_BG_CARD = RGBColor(0xF8, 0xFA, 0xFC)      # 淺灰卡片底
C_BG_SLIDE = RGBColor(0xFF, 0xFF, 0xFF)     # 純白投影片底
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)       # 淺灰邊框
C_BORDER_LIGHT = RGBColor(0xE2, 0xE8, 0xF0) # 極淺分隔線
C_TEXT_DARK = RGBColor(0x0F, 0x17, 0x2A)    # 深黑文字
C_TEXT_BODY = RGBColor(0x33, 0x41, 0x55)    # 內文灰黑
C_TEXT_MUTED = RGBColor(0x64, 0x74, 0x8B)   # 次要灰字
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT_ZH = "Microsoft JhengHei"
FONT_EN = "Segoe UI"
FONT_CODE = "Consolas"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

CHAPTERS = [
    "01 動機與資料工程",
    "02 聯邦架構與調參",
    "03 盲測賦能與 Demo",
    "04 結論與未來展望",
]

OUTPUT_PPTX = "聯邦學習慢性病風險預測系統_20分報告簡報.pptx"


# ==========================================
# 步驟一：防劇透圖片遮罩前處理（Pillow）
# ==========================================
def generate_masked_images():
    """偵測並遮蔽 Word_Graph/02、03、04 上的實測數值，另存為 masked_*.png（不覆蓋原圖）"""
    font_bold = "C:/Windows/Fonts/msjhbd.ttc"
    font_reg = "C:/Windows/Fonts/msjh.ttc"

    def draw_centered(draw, box, text, font, fill):
        x1, y1, x2, y2 = box
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx = x1 + (x2 - x1 - tw) / 2 - tb[0]
        ty = y1 + (y2 - y1 - th) / 2 - tb[1]
        draw.text((tx, ty), text, font=font, fill=fill)

    # 1. masked_02_FedAvg_演算法數學公式.png
    src_02 = os.path.join("Word_Graph", "02_FedAvg_演算法數學公式.png")
    dst_02 = os.path.join("Word_Graph", "masked_02_FedAvg_演算法數學公式.png")
    im2 = Image.open(src_02).convert("RGB")
    d2 = ImageDraw.Draw(im2)
    b2_1 = (1780, 405, 2530, 476)
    d2.rectangle(b2_1, fill=(255, 255, 255))
    draw_centered(d2, b2_1, "Adam 最佳化器 ( 最佳超參數 E*, lr* )", ImageFont.truetype(font_bold, 34), (29, 78, 216))
    b2_2 = (1780, 578, 2530, 648)
    d2.rectangle(b2_2, fill=(255, 255, 255))
    draw_centered(d2, b2_2, "依 int(cid) 排序加權平均 | 誤差待 Demo 揭曉", ImageFont.truetype(font_bold, 32), (180, 83, 9))
    im2.save(dst_02)

    # 2. masked_03_圖2-4_水平聯邦學習系統整體架構圖.png
    src_03 = os.path.join("Word_Graph", "03_圖2-4_水平聯邦學習系統整體架構圖.png")
    dst_03 = os.path.join("Word_Graph", "masked_03_圖2-4_水平聯邦學習系統整體架構圖.png")
    im3 = Image.open(src_03).convert("RGB")
    d3 = ImageDraw.Draw(im3)
    # 上方黃框「0.00e+00」
    b3_1 = (1385, 456, 2505, 507)
    d3.rectangle(b3_1, fill=(255, 251, 235))
    draw_centered(d3, b3_1, "依 int(cid) 嚴格遞增排序聚合 | 零誤差驗證（待 Demo 揭曉）", ImageFont.truetype(font_bold, 34), (180, 83, 9))
    # 左側藍框「E*=2, lr*=0.01」
    b3_2 = (155, 708, 575, 764)
    d3.rectangle(b3_2, fill=(239, 246, 255))
    draw_centered(d3, b3_2, "最佳參數 E*, lr*", ImageFont.truetype(font_bold, 34), (30, 64, 175))
    # 右下紫框 ④「Ep=2, lr=0.001」：寬度從 1894 開始完整覆蓋原文字
    b3_3 = (1894, 1340, 2520, 1404)
    d3.rectangle(b3_3, fill=(238, 242, 255))
    draw_centered(d3, b3_3, "④ Moderate 溫和微調 (Ep*, lrp*)", ImageFont.truetype(font_bold, 34), (67, 56, 202))
    im3.save(dst_03)

    # 3. masked_04_圖2-5_系統四大階段資料流與實驗流程圖.png
    src_04 = os.path.join("Word_Graph", "04_圖2-5_系統四大階段資料流與實驗流程圖.png")
    dst_04 = os.path.join("Word_Graph", "masked_04_圖2-5_系統四大階段資料流與實驗流程圖.png")
    im4 = Image.open(src_04).convert("RGB")
    d4 = ImageDraw.Draw(im4)
    # 階段二右黃框「選定 E*=2, lr*=0.01」
    b4_1 = (1830, 686, 2430, 740)
    d4.rectangle(b4_1, fill=(255, 251, 235))
    draw_centered(d4, b4_1, "選定最佳組合 E*, lr*（待 Demo 揭曉）", ImageFont.truetype(font_reg, 32), (30, 41, 59))
    # 階段三右紅框「36–71 例」「AUC +9.48% | F1 +9.76%」
    d4.rectangle((1830, 998, 2430, 1112), fill=(254, 242, 242))
    draw_centered(d4, (1830, 1000, 2430, 1048), "偏鄉小診所少樣本非對稱情境", ImageFont.truetype(font_reg, 32), (30, 41, 59))
    draw_centered(d4, (1830, 1055, 2430, 1110), "賦能效益待現場 Demo 揭曉", ImageFont.truetype(font_bold, 32), (185, 28, 28))
    # 階段四左灰框「( 0.00e+00 )」
    b4_4 = (135, 1372, 1620, 1424)
    d4.rectangle(b4_4, fill=(241, 245, 249))
    d4.text(
        (139, 1375),
        "整合 check_repro.py 零誤差稽核（待現場揭曉）與真實權重前向傳播推論引擎",
        font=ImageFont.truetype(font_reg, 34),
        fill=(30, 41, 59),
    )
    im4.save(dst_04)

    return dst_02, dst_03, dst_04


# ==========================================
# 通用版面與繪圖輔助函式
# ==========================================
def set_slide_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def set_notes(slide, text):
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


def set_slide_hidden(slide):
    slide._element.set("show", "0")


def style_run(run, size=16, bold=False, color=C_TEXT_BODY, font_name=FONT_ZH):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font_name
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = OxmlElement("a:ea")
        rPr.append(ea)
    ea.set("typeface", font_name)


def add_textbox(slide, left, top, width, height, text="", size=16, bold=False,
                color=C_TEXT_BODY, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP,
                font_name=FONT_ZH, line_spacing=1.2):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    if text:
        r = p.add_run()
        r.text = text
        style_run(r, size=size, bold=bold, color=color, font_name=font_name)
    return tb


def add_rounded_rect(slide, left, top, width, height, fill_color=C_BG_CARD,
                     border_color=C_BORDER, border_pt=1.0, corner=0.05):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.adjustments[0] = corner
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color is not None and border_pt > 0:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def add_rect(slide, left, top, width, height, fill_color, border_color=None, border_pt=0):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color is not None and border_pt > 0:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def add_image_fit(slide, img_path, left, top, max_w, max_h):
    """維持原始長寬比將圖片置中放進指定邊界框內"""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = max_w / max_h
    if ratio > box_ratio:
        w = max_w
        h = max_w / ratio
    else:
        h = max_h
        w = max_h * ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    return slide.shapes.add_picture(img_path, x, y, width=w, height=h)


def add_chrome(slide, title, chapter_idx, page_label, subtitle=None):
    """統一頁首四段導覽列、標題與頁尾頁碼（P2～P13 共用）"""
    set_slide_bg(slide, C_BG_SLIDE)

    # 頂部四段章節進度條
    bar_h = Inches(0.34)
    seg_w = SLIDE_W / 4
    for idx, ch in enumerate(CHAPTERS):
        is_active = (idx == chapter_idx)
        bg_c = C_PRIMARY if is_active else RGBColor(0xF1, 0xF5, 0xF9)
        txt_c = C_WHITE if is_active else C_TEXT_MUTED
        r = add_rect(slide, seg_w * idx, Inches(0), seg_w, bar_h, bg_c, C_WHITE, 0.75)
        tf = r.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = ch
        style_run(run, size=11, bold=is_active, color=txt_c)

    # 標題左側強調色條 + 主標題
    add_rect(slide, Inches(0.55), Inches(0.50), Inches(0.09), Inches(0.46), C_TEAL)
    add_textbox(
        slide, Inches(0.75), Inches(0.46), Inches(9.5), Inches(0.52),
        text=title, size=25, bold=True, color=C_PRIMARY, valign=MSO_ANCHOR.MIDDLE
    )
    if subtitle:
        badge = add_rounded_rect(
            slide, Inches(10.35), Inches(0.54), Inches(2.43), Inches(0.36),
            fill_color=C_PRIMARY_LIGHT, border_color=C_BORDER, border_pt=0.75, corner=0.25
        )
        tf = badge.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = subtitle
        style_run(run, size=11.5, bold=True, color=C_PRIMARY)

    # 標題底線
    add_rect(slide, Inches(0.55), Inches(1.06), Inches(12.23), Inches(0.02), C_BORDER_LIGHT)

    # 頁尾分隔線與頁碼
    add_rect(slide, Inches(0.55), Inches(7.04), Inches(12.23), Inches(0.015), C_BORDER_LIGHT)
    add_textbox(
        slide, Inches(0.55), Inches(7.08), Inches(9.0), Inches(0.30),
        text="聯邦學習慢性病風險預測系統 ｜ 輔仁大學資工系畢業專題 A10 組",
        size=10, color=C_TEXT_MUTED, valign=MSO_ANCHOR.MIDDLE
    )
    add_textbox(
        slide, Inches(10.78), Inches(7.08), Inches(2.0), Inches(0.30),
        text=page_label, size=10.5, bold=True, color=C_PRIMARY,
        align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE
    )


def set_cell_style(cell, text, size=13.5, bold=False, color=C_TEXT_BODY,
                   bg_color=None, align=PP_ALIGN.LEFT, font_name=FONT_ZH):
    if bg_color is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg_color
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.12)
    cell.margin_right = Inches(0.10)
    cell.margin_top = Inches(0.07)
    cell.margin_bottom = Inches(0.07)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = 1.15
    run = p.add_run()
    run.text = text
    style_run(run, size=size, bold=bold, color=color, font_name=font_name)


def set_table_borders(table, border_hex="CBD5E1"):
    for row in table.rows:
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            for edge in ("lnL", "lnR", "lnT", "lnB"):
                existing = tcPr.find(qn(f"a:{edge}"))
                if existing is not None:
                    tcPr.remove(existing)
                ln = OxmlElement(f"a:{edge}")
                ln.set("w", "9525")  # 0.75 pt
                ln.set("cap", "flat")
                ln.set("cmpd", "sng")
                ln.set("algn", "ctr")
                solidFill = OxmlElement("a:solidFill")
                srgbClr = OxmlElement("a:srgbClr")
                srgbClr.set("val", border_hex)
                solidFill.append(srgbClr)
                ln.append(solidFill)
                tcPr.append(ln)


# ==========================================
# 各頁建置函式（P1 ～ P13）
# ==========================================
def build_p1(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_PRIMARY)

    # 現代幾何裝飾背景（深藍漸層感區塊與科技青邊框圓）
    add_rect(slide, Inches(0), Inches(0), Inches(13.333), Inches(0.14), C_TEAL)
    deco_r = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(10.6), Inches(-1.2), Inches(4.2), Inches(4.2))
    deco_r.fill.solid()
    deco_r.fill.fore_color.rgb = C_PRIMARY_DARK
    deco_r.line.color.rgb = C_TEAL
    deco_r.line.width = Pt(1.5)
    deco_l = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(-1.8), Inches(3.8), Inches(3.8), Inches(3.8))
    deco_l.fill.solid()
    deco_l.fill.fore_color.rgb = C_PRIMARY_DARK
    deco_l.line.color.rgb = RGBColor(0x2E, 0x4F, 0xA8)
    deco_l.line.width = Pt(1.2)

    # 頂部專案編號膠囊
    pill = add_rounded_rect(
        slide, Inches(4.05), Inches(0.85), Inches(5.23), Inches(0.46),
        fill_color=C_PRIMARY_DARK, border_color=C_TEAL, border_pt=1.2, corner=0.45
    )
    tf = pill.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "輔仁大學資訊工程學系 畢業專題報告 ｜ CS115-PR-A10"
    style_run(r, size=13, bold=True, color=C_TEAL_TEXT)

    # 主標題 & 英文副標
    add_textbox(
        slide, Inches(0.8), Inches(1.62), Inches(11.73), Inches(0.95),
        text="聯邦學習慢性病風險預測系統", size=42, bold=True,
        color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE
    )
    add_textbox(
        slide, Inches(1.0), Inches(2.58), Inches(11.33), Inches(0.55),
        text="Federated Learning System for Chronic Disease Risk Prediction",
        size=19, bold=False, color=C_TEAL_TEXT, align=PP_ALIGN.CENTER, font_name=FONT_EN
    )

    # 琥珀橘強調短線
    add_rect(slide, Inches(5.86), Inches(3.32), Inches(1.6), Inches(0.06), C_AMBER)

    # 指導教授與組員資訊卡
    info_card = add_rounded_rect(
        slide, Inches(2.55), Inches(3.68), Inches(8.23), Inches(1.38),
        fill_color=C_PRIMARY_DARK, border_color=RGBColor(0x3B, 0x5B, 0xB5), border_pt=1.0, corner=0.12
    )
    tf = info_card.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.space_after = Pt(8)
    r1 = p1.add_run()
    r1.text = "指導教授：費南多 博士（Prof. Fernando Calderon）"
    style_run(r1, size=16.5, bold=True, color=C_WHITE)

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = "專題組員：林恒箴 ・ 楊宇翔 ・ 鄭智嶸（資工四甲）"
    style_run(r2, size=15.5, bold=False, color=RGBColor(0xE2, 0xE8, 0xF0))

    # 底部四段報告主軸導覽條
    nav_items = [
        ("01", "動機與資料工程", "林恒箴 ｜ PPT P1–P5 ＋ 頁面 1", C_TEAL),
        ("02", "聯邦架構與調參", "楊宇翔 ｜ PPT P6–P8 ＋ 頁面 2–3", RGBColor(0x3B, 0x82, 0xF6)),
        ("03", "盲測賦能與 Demo", "鄭智嶸 ｜ app.py 頁面 4–5", C_INDIGO),
        ("04", "結論與未來展望", "楊宇翔 ｜ PPT P9–P12", C_AMBER),
    ]
    start_x = Inches(0.65)
    card_w = Inches(2.85)
    gap = Inches(0.21)
    y_nav = Inches(5.62)
    for i, (num, title, sub, accent) in enumerate(nav_items):
        x = start_x + i * (card_w + gap)
        add_rounded_rect(slide, x, y_nav, card_w, Inches(1.22), fill_color=C_WHITE, border_color=None, corner=0.10)
        add_rect(slide, x, y_nav, card_w, Inches(0.10), accent)
        add_textbox(slide, x + Inches(0.14), y_nav + Inches(0.18), Inches(0.55), Inches(0.40),
                    text=num, size=18, bold=True, color=accent, font_name=FONT_EN)
        add_textbox(slide, x + Inches(0.62), y_nav + Inches(0.20), Inches(2.15), Inches(0.38),
                    text=title, size=15, bold=True, color=C_PRIMARY)
        add_textbox(slide, x + Inches(0.14), y_nav + Inches(0.68), card_w - Inches(0.24), Inches(0.42),
                    text=sub, size=11, color=C_TEXT_MUTED)

    set_notes(slide, """【P1 封面頁】
- 負責講者：林恒箴（講者一）
- 停留時間：00:00 – 00:15（15 秒）
- 口語重點：
  1. 介紹資工四甲 A10 組、指導教授費南多博士、組員林恒箴／楊宇翔／鄭智嶸與專題名稱「聯邦學習慢性病風險預測系統」。
  2. 簡潔帶出今日四大報告主軸：動機與資料工程 → 聯邦架構與調參 → 盲測賦能與 Live Demo → 技術總結與展望。
- 避雷提醒：簡潔破題，不唸動機細節。""")


def build_p2(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(slide, "製作動機與醫療 AI 四大核心瓶頸", 0, "2 / 12", "動機與問題定義")

    # 頂部破題條：資料孤島 → 聯邦學習破局
    banner = add_rounded_rect(
        slide, Inches(0.55), Inches(1.22), Inches(12.23), Inches(0.76),
        fill_color=C_PRIMARY, border_color=None, corner=0.14
    )
    add_textbox(
        slide, Inches(0.72), Inches(1.26), Inches(4.88), Inches(0.68),
        text="醫療痛點：法規嚴禁病歷上傳 → 形成「資料孤島」",
        size=13.5, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE
    )
    arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(5.68), Inches(1.45), Inches(0.54), Inches(0.30))
    arrow.fill.solid()
    arrow.fill.fore_color.rgb = C_AMBER
    arrow.line.fill.background()
    add_textbox(
        slide, Inches(6.32), Inches(1.26), Inches(6.34), Inches(0.68),
        text="聯邦學習破局：各院本地訓練、僅傳權重聚合（病歷不出院）",
        size=13.5, bold=True, color=C_TEAL_TEXT, valign=MSO_ANCHOR.MIDDLE
    )

    # 2x2 四宮格卡片
    cards = [
        ("01", "隱私法規與單院過擬合", C_RED, C_RED_BG,
         "PDPA / GDPR 嚴禁原始病歷跨院共享；各院若採單機訓練（Local-only），因樣本受限容易過擬合，跨院泛化嚴重不足。"),
        ("02", "跨世代 Non-IID 特徵偏移", C_AMBER, C_AMBER_BG,
         "隨人口老化與飲食結構變遷，跨院所與橫跨 20 年之生理指標分佈持續位移（Feature Drift），單一通用模型難以直接套用。"),
        ("03", "城鄉醫療資源高度不均", C_TEAL, C_TEAL_BG,
         "大型醫學中心病歷豐富，偏鄉小診所標註樣本極度稀缺；自行訓練極不穩定，直接套用大醫院模型又易產生偏差。"),
        ("04", "聯邦系統實作工程難題", C_PRIMARY, C_PRIMARY_LIGHT,
         "分散式訓練實作易面臨跨院標準化資料外洩、浮點運算不可重現，以及訓練與微調過程中的模型漂移問題。"),
    ]
    cw = Inches(5.96)
    ch = Inches(1.92)
    gx = Inches(0.31)
    gy = Inches(0.24)
    start_x = Inches(0.55)
    start_y = Inches(2.26)
    for idx, (num, heading, accent, tint, desc) in enumerate(cards):
        col = idx % 2
        row = idx // 2
        x = start_x + col * (cw + gx)
        y = start_y + row * (ch + gy)
        add_rounded_rect(slide, x, y, cw, ch, fill_color=C_BG_CARD, border_color=C_BORDER, border_pt=1.0, corner=0.08)
        add_rect(slide, x, y, Inches(0.12), ch, accent)
        # 編號圓形徽章（歸零內距確保 01~04 單行置中）
        badge = slide.shapes.add_shape(MSO_SHAPE.OVAL, x + Inches(0.28), y + Inches(0.22), Inches(0.54), Inches(0.54))
        badge.fill.solid()
        badge.fill.fore_color.rgb = accent
        badge.line.fill.background()
        tf = badge.text_frame
        tf.margin_left = Inches(0)
        tf.margin_right = Inches(0)
        tf.margin_top = Inches(0)
        tf.margin_bottom = Inches(0)
        tf.word_wrap = False
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = num
        style_run(r, size=14.5, bold=True, color=C_WHITE, font_name=FONT_EN)

        add_textbox(slide, x + Inches(0.92), y + Inches(0.24), cw - Inches(1.10), Inches(0.48),
                    text=heading, size=17.5, bold=True, color=accent, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(slide, x + Inches(0.32), y + Inches(0.84), cw - Inches(0.52), Inches(0.96),
                    text=desc, size=13.8, color=C_TEXT_BODY, line_spacing=1.28)

    # 底部核心目標條
    goal = add_rounded_rect(
        slide, Inches(0.55), Inches(6.48), Inches(12.23), Inches(0.44),
        fill_color=C_TEAL_BG, border_color=C_TEAL, border_pt=1.0, corner=0.25
    )
    tf = goal.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "專題核心原則：「原始病歷不出院、資料不動模型動」—— 同步攻克合規、精準、穩定與偏鄉賦能"
    style_run(r, size=13.5, bold=True, color=C_TEAL)

    set_notes(slide, """【P2 製作動機與醫療 AI 四大核心瓶頸】
- 負責講者：林恒箴（講者一）
- 停留時間：00:15 – 01:00（45 秒）
- 口語重點：
  1. 15 秒破題：醫療 AI 需要大量多樣數據，但法規禁止病歷跨院上傳形成「資料孤島」，故導入聯邦學習落實「原始病歷不出院、資料不動模型動」。
  2. 30 秒依序點出四大核心瓶頸：① 法規與單院過擬合 ② 跨世代 Non-IID 特徵偏移 ③ 城鄉醫療資源不均 ④ 聯邦實作難題（標準化外洩、浮點不可重現、模型漂移）。
- 避雷提醒：點出為何不能直接做集中式與單機訓練，不提前劇透後面實測數據。""")


def build_p3(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(slide, "現有訓練範式比較（表 1-1）", 0, "3 / 12", "方法選型依據")

    rows_data = [
        ["訓練範式", "原始病歷位置", "隱私保護性", "跨院知識共享", "實務限制 ／ 核心優勢"],
        ["集中式訓練\n(Centralized)", "集中上傳至\n中央伺服器", "✗ 外洩風險極高", "✓ 完整共享",
         "違反 PDPA / GDPR 個資法規風險極高，真實醫療場域極難落地。"],
        ["單機獨立訓練\n(Local-only)", "保留於各醫院本地", "✓ 病歷不出院", "✗ 無（資料孤島）",
         "各院零知識共享，樣本稀缺之偏鄉小診所極易嚴重過擬合與效能崩跌。"],
        ["循序接力學習\n(Sequential)", "保留於各醫院本地", "✓ 病歷不出院", "△ 有限度傳遞",
         "依序於不同醫院輪流遷移訓練，容易遺忘早期院區特徵（災難性遺忘）。"],
        ["★ 水平聯邦＋個人化微調\n(Personalized FL｜本系統)", "保留於本地\n（僅傳輸權重）",
         "✓ 最高等級合規", "✓ 全域聚合＋\n    在地微調",
         "原始病歷不出院、跨院共享知識表徵，並兼顧各院病患在地化適應。"],
    ]

    tbl_shape = slide.shapes.add_table(5, 5, Inches(0.55), Inches(1.34), Inches(12.23), Inches(4.52))
    table = tbl_shape.table
    col_widths = [Inches(2.75), Inches(1.95), Inches(1.85), Inches(1.85), Inches(3.83)]
    for i, w in enumerate(col_widths):
        table.columns[i].width = w

    row_heights = [Inches(0.62), Inches(0.92), Inches(0.92), Inches(0.92), Inches(1.14)]
    for i, h in enumerate(row_heights):
        table.rows[i].height = h

    for r_idx, row in enumerate(rows_data):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            if r_idx == 0:
                set_cell_style(cell, val, size=14, bold=True, color=C_WHITE,
                               bg_color=C_PRIMARY, align=PP_ALIGN.CENTER)
            elif r_idx == 4:
                align = PP_ALIGN.LEFT if c_idx in (0, 4) else PP_ALIGN.CENTER
                txt_c = C_INDIGO if c_idx in (0, 2, 3) else C_TEXT_DARK
                set_cell_style(cell, val, size=14, bold=(c_idx in (0, 2, 3, 4)),
                               color=txt_c, bg_color=C_INDIGO_BG, align=align)
            else:
                bg = C_WHITE if r_idx % 2 == 1 else C_BG_CARD
                align = PP_ALIGN.LEFT if c_idx in (0, 4) else PP_ALIGN.CENTER
                txt_c = C_TEXT_BODY
                is_b = (c_idx == 0)
                if "✗" in val:
                    txt_c = C_RED
                    is_b = True
                elif "✓" in val:
                    txt_c = C_TEAL
                    is_b = True
                elif "△" in val:
                    txt_c = C_AMBER
                    is_b = True
                elif c_idx == 0:
                    txt_c = C_TEXT_DARK
                set_cell_style(cell, val, size=13.5, bold=is_b, color=txt_c, bg_color=bg, align=align)

    set_table_borders(table)

    # 底部結論條
    concl = add_rounded_rect(
        slide, Inches(0.55), Inches(6.08), Inches(12.23), Inches(0.76),
        fill_color=C_PRIMARY, border_color=None, corner=0.14
    )
    add_rect(slide, Inches(0.55), Inches(6.08), Inches(0.14), Inches(0.76), C_AMBER)
    add_textbox(
        slide, Inches(0.85), Inches(6.14), Inches(11.75), Inches(0.64),
        text="選型結論：Personalized FL 先跨院協作建立穩健全域基礎模型，再由各院溫和微調適應在地分佈，達成隱私與效能雙贏。",
        size=15, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE
    )

    set_notes(slide, """【P3 現有訓練範式比較（表 1-1）】
- 負責講者：林恒箴（講者一）
- 停留時間：01:00 – 01:40（40 秒）
- 口語重點：
  1. 精簡比較三種既有作法：Centralized（違法規風險）、Local-only（資料孤島，偏鄉易過擬合）、Sequential（災難性遺忘）。
  2. 引出本專題提案 Personalized FL：「原始病歷不出院、知識跨院共享、兼顧在地適應」。
- 避雷提醒：提及偏鄉小診所時點到為止，絕不提前講「5%」或「36～71 筆」實驗設定（留給鄭智嶸在頁面 4 Tab 2 揭曉）。""")


def build_p4(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(slide, "NHANES 資料切分與標籤定義", 0, "4 / 12", "資料工程規格")

    # ---- 左欄：資料集與 68/12/20 切分 ----
    left_card = add_rounded_rect(
        slide, Inches(0.55), Inches(1.26), Inches(6.02), Inches(5.58),
        fill_color=C_BG_CARD, border_color=C_BORDER, border_pt=1.0, corner=0.04
    )
    add_rect(slide, Inches(0.55), Inches(1.26), Inches(6.02), Inches(0.48), C_PRIMARY)
    add_textbox(slide, Inches(0.75), Inches(1.28), Inches(5.6), Inches(0.44),
                text="跨世代醫療資料集與兩階段分層切分", size=16, bold=True,
                color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    # 三張頂部摘要小卡
    stats = [("2003–2023", "橫跨 20 年"), ("10,929 例", "NHANES 樣本"), ("Group 1～5", "5 家獨立機構")]
    sw = Inches(1.76)
    for i, (big, small) in enumerate(stats):
        sx = Inches(0.75) + i * Inches(1.91)
        add_rounded_rect(slide, sx, Inches(1.92), sw, Inches(0.95), fill_color=C_WHITE, border_color=C_BORDER, corner=0.10)
        add_textbox(slide, sx, Inches(1.98), sw, Inches(0.46), text=big, size=18, bold=True,
                    color=C_PRIMARY, align=PP_ALIGN.CENTER, font_name=FONT_EN)
        add_textbox(slide, sx, Inches(2.46), sw, Inches(0.34), text=small, size=11.5,
                    color=C_TEXT_MUTED, align=PP_ALIGN.CENTER)

    # 68% / 12% / 20% 視覺切分條
    add_textbox(slide, Inches(0.75), Inches(3.04), Inches(5.6), Inches(0.34),
                text="各院內部兩階段切分比例（防洩漏＋防抽偏）", size=14, bold=True, color=C_TEXT_DARK)
    bar_x = Inches(0.75)
    bar_y = Inches(3.44)
    total_w = Inches(5.62)
    bar_h = Inches(0.62)
    w68 = total_w * 0.68
    w12 = total_w * 0.12
    w20 = total_w * 0.20

    s1 = add_rect(slide, bar_x, bar_y, w68, bar_h, C_PRIMARY, C_WHITE, 1.0)
    s2 = add_rect(slide, bar_x + w68, bar_y, w12, bar_h, C_TEAL, C_WHITE, 1.0)
    s3 = add_rect(slide, bar_x + w68 + w12, bar_y, w20, bar_h, C_AMBER, C_WHITE, 1.0)
    for shp, lbl in [(s1, "訓練集 68%"), (s2, "12%"), (s3, "測試 20%")]:
        tf = shp.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = lbl
        style_run(r, size=12.5, bold=True, color=C_WHITE)

    add_textbox(slide, bar_x + w68 - Inches(0.15), Inches(4.08), Inches(1.2), Inches(0.28),
                text="▲ 驗證集 12%", size=10.5, bold=True, color=C_TEAL, align=PP_ALIGN.CENTER)

    # 兩點切分原則
    notes_left = [
        ("① 先獨立保留 20% 測試集", "鎖定為最終盲測基準，嚴防超參數調優階段偷看測試答案。"),
        ("② 剩餘 80% 採 stratify 85/15 分層抽樣", "確保各院訓練與驗證集皆穩定維持原始 2 : 1（健康：高風險）真實臨床比例，避免純隨機抽偏。"),
    ]
    for i, (h, d) in enumerate(notes_left):
        ny = Inches(4.48) + i * Inches(1.12)
        add_rounded_rect(slide, Inches(0.75), ny, Inches(5.62), Inches(0.98),
                         fill_color=C_WHITE, border_color=C_BORDER_LIGHT, corner=0.08)
        add_textbox(slide, Inches(0.90), ny + Inches(0.06), Inches(5.32), Inches(0.32),
                    text=h, size=13.5, bold=True, color=C_PRIMARY)
        add_textbox(slide, Inches(0.90), ny + Inches(0.38), Inches(5.32), Inches(0.56),
                    text=d, size=12.2, color=C_TEXT_BODY, line_spacing=1.2)

    # ---- 右欄：DIQ010 標籤定義映射流程 ----
    add_rounded_rect(
        slide, Inches(6.76), Inches(1.26), Inches(6.02), Inches(5.58),
        fill_color=C_BG_CARD, border_color=C_BORDER, border_pt=1.0, corner=0.04
    )
    add_rect(slide, Inches(6.76), Inches(1.26), Inches(6.02), Inches(0.48), C_TEAL)
    add_textbox(slide, Inches(6.96), Inches(1.28), Inches(5.6), Inches(0.44),
                text="二元風險標籤定義（NHANES DIQ010 欄位）", size=16, bold=True,
                color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    # 來源欄位標題框
    src_box = add_rounded_rect(
        slide, Inches(7.05), Inches(1.92), Inches(5.44), Inches(0.54),
        fill_color=C_PRIMARY_LIGHT, border_color=C_PRIMARY, border_pt=1.0, corner=0.15
    )
    tf = src_box.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "原始問卷診斷欄位：DIQ010（糖尿病狀態）"
    style_run(r, size=14, bold=True, color=C_PRIMARY)

    # 三條映射列
    mappings = [
        ("9.0\n不確定 ／ 拒答", RGBColor(0xE2, 0xE8, 0xF0), C_TEXT_MUTED,
         "✗ 予以濾除", "確保訓練標籤純淨無雜訊", C_BG_CARD, C_TEXT_MUTED),
        ("1.0 已確診糖尿病\n＋ 3.0 糖尿病前期", C_RED_BG, C_RED,
         "標籤 1（高風險）", "合併早期預警，涵蓋前期族群", C_RED_BG, C_RED),
        ("2.0\n非糖尿病", C_TEAL_BG, C_TEAL,
         "標籤 0（健康）", "維持真實臨床 2 : 1 健康比例", C_TEAL_BG, C_TEAL),
    ]
    for idx, (l_txt, l_bg, l_col, r_head, r_sub, r_bg, r_col) in enumerate(mappings):
        my = Inches(2.68) + idx * Inches(1.12)
        lb = add_rounded_rect(slide, Inches(7.05), my, Inches(2.20), Inches(0.92),
                              fill_color=l_bg, border_color=l_col, border_pt=1.2, corner=0.10)
        tf = lb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = l_txt
        style_run(r, size=13, bold=True, color=l_col)

        arr = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(9.38), my + Inches(0.32), Inches(0.46), Inches(0.28))
        arr.fill.solid()
        arr.fill.fore_color.rgb = r_col
        arr.line.fill.background()

        rb = add_rounded_rect(slide, Inches(9.96), my, Inches(2.53), Inches(0.92),
                              fill_color=r_bg, border_color=r_col, border_pt=1.4, corner=0.10)
        add_textbox(slide, Inches(10.04), my + Inches(0.10), Inches(2.38), Inches(0.36),
                    text=r_head, size=14.5, bold=True, color=r_col, align=PP_ALIGN.CENTER)
        add_textbox(slide, Inches(10.04), my + Inches(0.48), Inches(2.38), Inches(0.36),
                    text=r_sub, size=11, color=C_TEXT_BODY, align=PP_ALIGN.CENTER)

    # 底部輸入特徵預告條
    feat_note = add_rounded_rect(
        slide, Inches(7.05), Inches(6.08), Inches(5.44), Inches(0.56),
        fill_color=C_WHITE, border_color=C_PRIMARY, border_pt=1.0, corner=0.15
    )
    tf = feat_note.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "共構建 16 維臨床特徵（13 項原始生理 ＋ 3 項衍生指標）"
    style_run(r, size=13, bold=True, color=C_PRIMARY)

    set_notes(slide, """【P4 NHANES 資料切分與標籤定義】
- 負責講者：林恒箴（講者一）
- 停留時間：01:40 – 02:15（35 秒）
- 口語重點：
  1. 採用美國 NHANES 2003–2023 共 10,929 筆糖尿病檢驗數據，依時間切分 Group 1～5 模擬五家獨立醫院。
  2. 標籤定義 DIQ010：濾除 9.0 後，合併確診（1.0）與前期（3.0）為高風險 1，非糖尿病（2.0）為健康 0。
  3. 兩階段切分：先保留 20% 作獨立盲測集，剩餘 80% 以 stratify 85/15 切出訓練與驗證（68%/12%/20%），維持原始 2:1 比例不抽偏。
- 避雷提醒：不放各院筆數長條圖（留給 app.py 頁面 1 Tab 1）、不提偏鄉 5% 設定、不展開 3 項衍生指標公式。""")


def build_p5(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(slide, "無外洩凍結標準化原理", 0, "5 / 12", "防跨院統計外洩")

    # ---- 上半部：紅綠對比架構 ----
    # 左：錯誤示範（全域合併）
    add_rounded_rect(slide, Inches(0.55), Inches(1.28), Inches(5.90), Inches(2.96),
                     fill_color=C_RED_BG, border_color=C_RED, border_pt=1.5, corner=0.06)
    add_rect(slide, Inches(0.55), Inches(1.28), Inches(5.90), Inches(0.48), C_RED)
    add_textbox(slide, Inches(0.75), Inches(1.30), Inches(5.5), Inches(0.44),
                text="✗ 傳統全域標準化：構成跨院資料外洩", size=15.5, bold=True,
                color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    # 左圖示流程
    l_steps = [
        ("五院資料合併", "G1 + G2 + G3 + G4 + G5"),
        ("計算全域 μ, σ", "存取他院統計分佈"),
        ("跨院資訊外洩 ✗", "違反聯邦隱私邊界"),
    ]
    for i, (t, s) in enumerate(l_steps):
        bx = Inches(0.75) + i * Inches(1.90)
        add_rounded_rect(slide, bx, Inches(2.06), Inches(1.66), Inches(1.18),
                         fill_color=C_WHITE, border_color=C_RED, border_pt=1.0, corner=0.10)
        add_textbox(slide, bx + Inches(0.06), Inches(2.18), Inches(1.54), Inches(0.44),
                    text=t, size=13, bold=True, color=C_RED, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(slide, bx + Inches(0.06), Inches(2.64), Inches(1.54), Inches(0.48),
                    text=s, size=10.8, color=C_TEXT_BODY, align=PP_ALIGN.CENTER)
        if i < 2:
            ar = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, bx + Inches(1.70), Inches(2.54), Inches(0.18), Inches(0.20))
            ar.fill.solid()
            ar.fill.fore_color.rgb = C_RED
            ar.line.fill.background()

    add_textbox(slide, Inches(0.75), Inches(3.48), Inches(5.5), Inches(0.58),
                text="合併五院計算全域平均值與標準差，等同於偷看他院病患分佈；若各院各自標準化歸零，則會抹平跨世代差異。",
                size=12, color=C_TEXT_BODY, line_spacing=1.2)

    # 右：正確提案（凍結歷史基準）
    add_rounded_rect(slide, Inches(6.88), Inches(1.28), Inches(5.90), Inches(2.96),
                     fill_color=C_TEAL_BG, border_color=C_TEAL, border_pt=1.5, corner=0.06)
    add_rect(slide, Inches(6.88), Inches(1.28), Inches(5.90), Inches(0.48), C_TEAL)
    add_textbox(slide, Inches(7.08), Inches(1.30), Inches(5.5), Inches(0.44),
                text="✓ 本專題解法：凍結歷史基準 StandardScaler", size=15.5, bold=True,
                color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    r_steps = [
        ("Group 2 訓練集", "2003–2006 早期基準"),
        ("擬合並凍結參數", "鎖定 μ_G2, σ_G2"),
        ("統一發布五院 ✓", "共用同一把尺縮放"),
    ]
    for i, (t, s) in enumerate(r_steps):
        bx = Inches(7.08) + i * Inches(1.90)
        add_rounded_rect(slide, bx, Inches(2.06), Inches(1.66), Inches(1.18),
                         fill_color=C_WHITE, border_color=C_TEAL, border_pt=1.2, corner=0.10)
        add_textbox(slide, bx + Inches(0.06), Inches(2.18), Inches(1.54), Inches(0.44),
                    text=t, size=13, bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(slide, bx + Inches(0.06), Inches(2.64), Inches(1.54), Inches(0.48),
                    text=s, size=10.8, color=C_TEXT_BODY, align=PP_ALIGN.CENTER)
        if i < 2:
            ar = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, bx + Inches(1.70), Inches(2.54), Inches(0.18), Inches(0.20))
            ar.fill.solid()
            ar.fill.fore_color.rgb = C_TEAL
            ar.line.fill.background()

    add_textbox(slide, Inches(7.08), Inches(3.48), Inches(5.5), Inches(0.58),
                text="模擬早期成立之基準院所，僅以 Group 2 訓練集 fit 一次並凍結分發，兼顧絕對隱私隔離與真實特徵位移保留。",
                size=12, color=C_TEXT_BODY, line_spacing=1.2)

    # ---- 下半部：三張核心效益卡 ----
    add_textbox(slide, Inches(0.55), Inches(4.42), Inches(6.0), Inches(0.36),
                text="凍結歷史基準之三大工程效益", size=15.5, bold=True, color=C_PRIMARY)

    benefits = [
        ("① 零跨院資料外洩", C_TEAL,
         "各院完全無須回傳原始均值或方差，徹底杜絕前處理階段的跨院統計資訊洩漏。"),
        ("② 完整保留 Non-IID 位移", C_PRIMARY,
         "五院套用同一組固定線性轉換基準，跨 20 年世代的真實生理特徵偏移完整留存。"),
        ("③ 穩定 BatchNorm1d 統計", C_AMBER,
         "將不同單位體檢數值拉齊至統一數量級，避免小批次訓練梯度與 BN 劇烈波動。"),
    ]
    bw = Inches(3.92)
    for i, (title, accent, body) in enumerate(benefits):
        bx = Inches(0.55) + i * Inches(4.155)
        add_rounded_rect(slide, bx, Inches(4.84), bw, Inches(1.62),
                         fill_color=C_BG_CARD, border_color=C_BORDER, border_pt=1.0, corner=0.08)
        add_rect(slide, bx, Inches(4.84), bw, Inches(0.10), accent)
        add_textbox(slide, bx + Inches(0.18), Inches(5.02), bw - Inches(0.36), Inches(0.40),
                    text=title, size=15.5, bold=True, color=accent)
        add_textbox(slide, bx + Inches(0.18), Inches(5.46), bw - Inches(0.36), Inches(0.92),
                    text=body, size=12.8, color=C_TEXT_BODY, line_spacing=1.25)

    # 底部現場切換提示
    hint = add_rounded_rect(
        slide, Inches(0.55), Inches(6.58), Inches(12.23), Inches(0.38),
        fill_color=C_PRIMARY_LIGHT, border_color=C_PRIMARY, border_pt=0.8, corner=0.25
    )
    tf = hint.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "➔ 接下來切換至 app.py 頁面 1：現場互動探索跨分區樣本量、2:1 比例與跨 20 年 Non-IID 特徵位移"
    style_run(r, size=12, bold=True, color=C_PRIMARY)

    set_notes(slide, """【P5 無外洩凍結標準化原理】
- 負責講者：林恒箴（講者一）
- 停留時間：02:15 – 03:00（45 秒）
- 口語重點：
  1. 點出傳統合併五院計算全域均值／標準差會構成跨院資料外洩。
  2. 解法：僅以 Group 2（2003–2006）訓練集擬合 StandardScaler 並凍結，統一發給五院套用。
  3. 三大效益：零跨院外洩、保留真實 Non-IID 特徵位移、穩定各院本地 BatchNorm1d 訓練統計量。
- 【視窗切換 1（講完本頁立刻執行）】：
  Alt + Tab 切至全螢幕瀏覽器（縮放 90%）→ 點選側邊欄「1. 研究動機與 Non-IID 數據」（03:00 – 06:00，3 分 00 秒）：
  快速帶過頂部 4 張指標卡 → Tab 1 樣本規模 (1,074~3,711) 與 FedAvg 權重 (9.8%~34.0%) → Tab 2 下拉切換 RIDAGEYR / LBXGH / LBXGLU → Tab 3 特徵重要度與熱力圖 → 06:00 交棒楊宇翔。""")


def build_p6(prs, masked_03, masked_04):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(slide, "系統整體架構與實驗流程", 1, "6 / 12", "水平聯邦系統設計")

    # 左右並排雙圖卡片
    panels = [
        (Inches(0.55), Inches(6.00), "水平聯邦學習系統整體架構（圖 2-4）", C_PRIMARY, masked_03),
        (Inches(6.78), Inches(6.00), "系統四大階段資料流與實驗流程（圖 2-5）", C_TEAL, masked_04),
    ]
    for x, w, cap, accent, img_p in panels:
        add_rounded_rect(slide, x, Inches(1.24), w, Inches(5.18),
                         fill_color=C_WHITE, border_color=C_BORDER, border_pt=1.0, corner=0.04)
        add_rect(slide, x, Inches(1.24), w, Inches(0.42), accent)
        add_textbox(slide, x + Inches(0.15), Inches(1.26), w - Inches(0.30), Inches(0.38),
                    text=cap, size=14, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)
        add_image_fit(slide, img_p, x + Inches(0.12), Inches(1.74), w - Inches(0.24), Inches(4.58))

    # 底部架構重點條
    bar = add_rounded_rect(
        slide, Inches(0.55), Inches(6.52), Inches(12.23), Inches(0.42),
        fill_color=C_BG_CARD, border_color=C_BORDER, border_pt=0.9, corner=0.22
    )
    tf = bar.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "Flower + Ray 五節點 20 回合聚合 → 個人化微調 → 封裝 global_model.npz 供前端推論（實測數據將於 app.py 現場揭曉）"
    style_run(r, size=12.5, bold=True, color=C_PRIMARY)

    set_notes(slide, """【P6 系統整體架構與實驗流程】
- 負責講者：楊宇翔（講者二・上段）
- 停留時間：06:00 – 06:50（50 秒）
- 【視窗切換 2-進】：承接林恒箴轉場句後，Alt + Tab 切回 PPT 第 6 頁。
- 口語重點：
  1. 左圖（圖 2-4）：中央伺服器與 Group 1～5 五組跨世代節點透過 Flower + Ray 運作；各院本地以 Adam 更新，僅回傳權重與樣本數（貫徹原始病歷不出院）；經 20 回合聚合與微調後封裝為 global_model.npz。
  2. 右圖（圖 2-5）：快速帶過四大工程階段（凍結標準化 → 兩階段超參掃描 → 獨立盲測與偏鄉賦能 → 封裝部署）。
- 避雷提醒：本頁圖片已完成去劇透遮蔽，口述時切勿提前說出 0.00e+00、E*=2, lr*=0.01 或 +9.48%，也不重講 Group 2 防外洩原理。""")


def build_p7(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(slide, "DiabetesNet 輕量化神經網路", 1, "7 / 12", "PyTorch 模型架構")

    # 左主圖 70%
    img_05 = os.path.join("Word_Graph", "05_圖2-6_DiabetesNet深度神經網路結構圖.png")
    add_rounded_rect(slide, Inches(0.55), Inches(1.28), Inches(8.45), Inches(5.54),
                     fill_color=C_WHITE, border_color=C_BORDER, border_pt=1.0, corner=0.04)
    add_image_fit(slide, img_05, Inches(0.68), Inches(1.40), Inches(8.19), Inches(5.30))

    # 右側三張規格卡 30%
    specs = [
        ("網路拓撲結構", "16 → 64 → 32 → 1", C_PRIMARY, C_PRIMARY_LIGHT,
         "兩組隱藏層皆串接 BatchNorm1d、ReLU 與 Dropout(p=0.2) 穩定收斂與防過擬合；輸出 Logit 經 Sigmoid 轉風險機率。"),
        ("極致輕量參數量", "3,393 可訓練參數", C_TEAL, C_TEAL_BG,
         "全連接層 3,201 參數 ＋ 兩層 BatchNorm1d 仿射參數 192 個，大幅降低跨院通訊負載，適用邊緣醫療設備。"),
        ("訓練與最佳化配置", "BCEWithLogitsLoss + Adam", C_AMBER, C_AMBER_BG,
         "結合 Logit 數值穩定損失函數與自適應梯度最佳化器，確保跨院 Non-IID 環境穩定收斂。"),
    ]
    rx = Inches(9.22)
    rw = Inches(3.56)
    rh = Inches(1.72)
    for i, (label, big, accent, tint, desc) in enumerate(specs):
        ry = Inches(1.28) + i * Inches(1.91)
        add_rounded_rect(slide, rx, ry, rw, rh, fill_color=tint, border_color=accent, border_pt=1.2, corner=0.08)
        add_rect(slide, rx, ry, Inches(0.10), rh, accent)
        add_textbox(slide, rx + Inches(0.20), ry + Inches(0.10), rw - Inches(0.30), Inches(0.30),
                    text=label, size=12, bold=True, color=C_TEXT_MUTED)
        big_sz = 19 if len(big) <= 18 else 14.5
        add_textbox(slide, rx + Inches(0.20), ry + Inches(0.40), rw - Inches(0.30), Inches(0.40),
                    text=big, size=big_sz, bold=True, color=accent, font_name=FONT_EN)
        add_textbox(slide, rx + Inches(0.20), ry + Inches(0.84), rw - Inches(0.30), rh - Inches(0.92),
                    text=desc, size=11.3, color=C_TEXT_BODY, line_spacing=1.22)

    set_notes(slide, """【P7 DiabetesNet 輕量化神經網路】
- 負責講者：楊宇翔（講者二・上段）
- 停留時間：06:50 – 07:35（45 秒）
- 口語重點：
  1. 為適應邊緣醫療設備與降低跨院通訊成本，以 PyTorch 設計輕量化 MLP「DiabetesNet」，結構為 16 → 64 → 32 → 1。
  2. 兩組隱藏層皆串接 BatchNorm1d、ReLU 與 Dropout (p=0.2) 穩定收斂與防過擬合；輸出層 Linear(32→1) 輸出 Logit，推論時經 Sigmoid 轉為風險機率。
  3. 參數量計算：全連接層 3,201 ＋ 兩層 BN 仿射參數 192 ＝ 僅 3,393 個可訓練參數；採 BCEWithLogitsLoss ＋ Adam。""")


def build_p8(prs, masked_02):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(slide, "FedAvg 與零誤差可重現機制", 1, "8 / 12", "聚合演算法與確定性控制")

    # ---- 左欄：FedAvg 公式圖 ＋ 四步通訊迴圈 ----
    lx = Inches(0.55)
    lw = Inches(6.05)
    add_rounded_rect(slide, lx, Inches(1.26), lw, Inches(2.05),
                     fill_color=C_WHITE, border_color=C_BORDER, border_pt=1.0, corner=0.05)
    add_image_fit(slide, masked_02, lx + Inches(0.08), Inches(1.34), lw - Inches(0.16), Inches(1.89))

    add_textbox(slide, lx, Inches(3.44), lw, Inches(0.34),
                text="每回合四步聯邦通訊迴圈（共 20 回合）", size=14.5, bold=True, color=C_PRIMARY)

    loop_steps = [
        ("1", "Server 廣播", "下發全域權重 w^t 與超參數（E, lr, seed）", C_PRIMARY),
        ("2", "Client 本地訓練", "各院重設動態種子並執行 E 週期本地更新", C_TEAL),
        ("3", "權重與 ID 回傳", "僅回傳本地權重、樣本數 n_k 與客戶端 cid", C_INDIGO),
        ("4", "排序加權聚合", "依 int(cid) 嚴格排序後按 n_k / n 加權平均", C_AMBER),
    ]
    for i, (n, head, desc, col) in enumerate(loop_steps):
        sy = Inches(3.84) + i * Inches(0.76)
        add_rounded_rect(slide, lx, sy, lw, Inches(0.64), fill_color=C_BG_CARD, border_color=C_BORDER, corner=0.12)
        b = add_rounded_rect(slide, lx + Inches(0.12), sy + Inches(0.12), Inches(0.40), Inches(0.40),
                             fill_color=col, border_color=None, corner=0.25)
        tf = b.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = n
        style_run(r, size=13, bold=True, color=C_WHITE, font_name=FONT_EN)
        add_textbox(slide, lx + Inches(0.64), sy + Inches(0.12), Inches(1.75), Inches(0.40),
                    text=head, size=13.5, bold=True, color=col, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(slide, lx + Inches(2.38), sy + Inches(0.12), Inches(3.55), Inches(0.40),
                    text=desc, size=12.2, color=C_TEXT_BODY, valign=MSO_ANCHOR.MIDDLE)

    # ---- 右欄：分散式痛點 ＋ 三層零誤差機制 ----
    rx = Inches(6.85)
    rw = Inches(5.93)

    # 痛點警示框
    add_rounded_rect(slide, rx, Inches(1.26), rw, Inches(1.36),
                     fill_color=C_RED_BG, border_color=C_RED, border_pt=1.3, corner=0.08)
    add_textbox(slide, rx + Inches(0.20), Inches(1.34), rw - Inches(0.40), Inches(0.36),
                text="⚠️ 分散式模擬痛點：為何同設定難以重現？", size=14.5, bold=True, color=C_RED)
    add_textbox(slide, rx + Inches(0.20), Inches(1.72), rw - Inches(0.40), Inches(0.84),
                text="浮點數加法不具結合律 (a + b) + c ≠ a + (b + c)，加上 Ray 多執行緒排程回傳順序隨機，導致相同設定跑兩次聚合結果不一致。",
                size=12.5, color=C_TEXT_BODY, line_spacing=1.25)

    add_textbox(slide, rx, Inches(2.76), rw, Inches(0.34),
                text="三層零誤差確定性控制機制", size=14.5, bold=True, color=C_PRIMARY)

    layers = [
        ("第 1 層", "獨立子行程隔離（check_repro.py）", C_PRIMARY, C_PRIMARY_LIGHT,
         "以 subprocess.run 啟動每場模擬，切斷 Python 記憶體與 Ray 狀態殘留。"),
        ("第 2 層", "動態隨機種子排程公式", C_TEAL, C_TEAL_BG,
         "Seed(k, t) = seed + 1000×t + int(cid)，鎖定洗牌與 Dropout 遮罩。"),
        ("第 3 層", "伺服器端 int(cid) 嚴格排序聚合", C_AMBER, C_AMBER_BG,
         "加權平均前強制依客戶端整數 ID 遞增排序，徹底消除浮點加法順序誤差。"),
    ]
    for i, (tag, head, accent, tint, desc) in enumerate(layers):
        ly = Inches(3.16) + i * Inches(1.10)
        add_rounded_rect(slide, rx, ly, rw, Inches(0.98), fill_color=tint, border_color=accent, border_pt=1.1, corner=0.08)
        tg = add_rounded_rect(slide, rx + Inches(0.14), ly + Inches(0.14), Inches(0.88), Inches(0.32),
                              fill_color=accent, border_color=None, corner=0.25)
        tf = tg.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = tag
        style_run(r, size=11, bold=True, color=C_WHITE)

        add_textbox(slide, rx + Inches(1.12), ly + Inches(0.12), rw - Inches(1.26), Inches(0.36),
                    text=head, size=14, bold=True, color=accent, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(slide, rx + Inches(0.18), ly + Inches(0.50), rw - Inches(0.36), Inches(0.44),
                    text=desc, size=12, color=C_TEXT_BODY, line_spacing=1.18)

    # 底部切換提示
    hint = add_rounded_rect(
        slide, rx, Inches(6.48), rw, Inches(0.42),
        fill_color=C_PRIMARY, border_color=None, corner=0.22
    )
    tf = hint.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "➔ 立即切換 app.py 頁面 2→3：現場驗證稽核結果與 50 場調參"
    style_run(r, size=12, bold=True, color=C_WHITE)

    set_notes(slide, """【P8 FedAvg 與零誤差可重現機制】
- 負責講者：楊宇翔（講者二・上段）
- 停留時間：07:35 – 08:30（55 秒）
- 口語重點：
  1. 簡述 FedAvg 依樣本數比例 n_k / n 加權平均及四步通訊迴圈。
  2. 點出分散式痛點：浮點加法不具結合律 (a+b)+c ≠ a+(b+c) ＋ Ray 多執行緒隨機。
  3. 說明三大零誤差機制：① check_repro.py 獨立子行程隔離 ② 動態種子公式 seed + 1000*t + int(cid) ③ 伺服器端 int(cid) 嚴格排序聚合。
- 【視窗切換 2-出（講完本頁立刻執行）】：
  1. Alt + Tab 切至瀏覽器 → 點「2. 聯邦學習架構與可重現性」→ 直接捲動至下半部報 0.00e+00 與 2.51e+00（08:30 – 09:30，1 分鐘；略過頂部表格）。
  2. 點「3. 兩階段超參數調優」→ 展示 50 場掃描、Tab A (E*=2) → Tab B (lr*=0.01)（09:30 – 11:00，1 分 30 秒；切回 Validation AUC 再進 Tab B）。
  3. 結束於頁面 3 不切視窗，直接交棒鄭智嶸操作頁面 4 → 頁面 5（11:00 – 17:40，6 分 40 秒）。""")


def build_p9(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(slide, "核心技術棧與開發環境（表 2-1）", 3, "9 / 12", "軟硬體與工具規格")

    rows_data = [
        ["技術分層", "核心套件 ／ 框架", "版本 ／ 資源規格", "系統職責與用途說明"],
        ["開發語言", "Python", "3.10+ / 3.12", "核心聯邦學習模擬、自動化調參腳本與互動網頁開發"],
        ["聯邦學習模擬", "Flower (flwr) ＋ Ray", "flwr 1.x / Ray 2.x\n(6 CPU｜每節點 2 CPU + 0.2 CUDA)",
         "實現 5 醫療節點水平聯邦協作與分散式計算資源調度"],
        ["深度學習框架", "PyTorch", "2.x（CUDA 加速支援）", "建構輕量化 DiabetesNet 神經網路、本地訓練與前向推論"],
        ["資料與統計管線", "Scikit-learn / Pandas / NumPy", "Parquet 高速存取",
         "資料清理、凍結 StandardScaler 縮放與多維度指標運算"],
        ["前端與視覺化", "Streamlit ＋ Plotly", "五大互動分析模組",
         "打造臨床即時風險預測儀表板、動態對比圖表與 Live Demo"],
    ]

    tbl_shape = slide.shapes.add_table(6, 4, Inches(0.55), Inches(1.36), Inches(12.23), Inches(4.42))
    table = tbl_shape.table
    widths = [Inches(2.15), Inches(2.90), Inches(3.05), Inches(4.13)]
    for i, w in enumerate(widths):
        table.columns[i].width = w
    heights = [Inches(0.58), Inches(0.70), Inches(0.88), Inches(0.74), Inches(0.76), Inches(0.76)]
    for i, h in enumerate(heights):
        table.rows[i].height = h

    for r_idx, row in enumerate(rows_data):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            if r_idx == 0:
                set_cell_style(cell, val, size=14, bold=True, color=C_WHITE,
                               bg_color=C_PRIMARY, align=PP_ALIGN.CENTER)
            else:
                bg = C_WHITE if r_idx % 2 == 1 else C_BG_CARD
                align = PP_ALIGN.CENTER if c_idx in (0, 2) else PP_ALIGN.LEFT
                col = C_PRIMARY if c_idx == 0 else (C_TEAL if c_idx == 1 else C_TEXT_BODY)
                is_b = c_idx in (0, 1)
                fn = FONT_EN if c_idx == 1 else FONT_ZH
                set_cell_style(cell, val, size=13.5, bold=is_b, color=col, bg_color=bg, align=align, font_name=fn)

    set_table_borders(table)

    # 底部技術棧 Logo 條（極簡專業膠囊標籤）
    badges = [
        ("Python 3.12", C_PRIMARY),
        ("Flower 1.x", C_TEAL),
        ("Ray 2.x", C_INDIGO),
        ("PyTorch CUDA", C_AMBER),
        ("Parquet / Sklearn", C_PRIMARY),
        ("Streamlit + Plotly", C_TEAL),
    ]
    bw = Inches(1.90)
    gap = Inches(0.166)
    for i, (txt, col) in enumerate(badges):
        bx = Inches(0.55) + i * (bw + gap)
        shp = add_rounded_rect(slide, bx, Inches(6.08), bw, Inches(0.62),
                               fill_color=C_BG_CARD, border_color=col, border_pt=1.5, corner=0.25)
        tf = shp.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = txt
        style_run(r, size=13, bold=True, color=col, font_name=FONT_EN)

    set_notes(slide, """【P9 核心技術棧與開發環境（表 2-1）】
- 負責講者：楊宇翔（講者二・收尾）
- 停留時間：17:40 – 18:00（20 秒）
- 【視窗切換 4】：承接鄭智嶸 Live Demo 轉場句後，Alt + Tab 切回 PPT 第 9 頁。
- 口語重點：20 秒一口氣快速帶過 Python、Flower 1.x + Ray 2.x（6 CPU、每節點 2 CPUs + 0.2 CUDA）、PyTorch 2.x CUDA、Scikit-learn/Pandas/Parquet 與 Streamlit + Plotly，把時間留給 P10～P12。""")


def build_p10(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(slide, "系統優勢與目前限制（表 3-3）", 3, "10 / 12", "客觀成效與邊界評估")

    # 左欄：系統優勢（醫療青）
    lx = Inches(0.55)
    lw = Inches(5.96)
    add_rounded_rect(slide, lx, Inches(1.28), lw, Inches(5.52),
                     fill_color=C_TEAL_BG, border_color=C_TEAL, border_pt=1.4, corner=0.04)
    add_rect(slide, lx, Inches(1.28), lw, Inches(0.54), C_TEAL)
    add_textbox(slide, lx + Inches(0.22), Inches(1.30), lw - Inches(0.44), Inches(0.50),
                text="✓ 系統三大核心優勢", size=17, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    pros = [
        ("① 最高等級隱私合規性",
         "嚴格貫徹「原始病歷不出院」原則，跨院僅交換模型權重參數，完全契合 PDPA 與 GDPR 醫療法規要求。"),
        ("② 偏鄉少樣本顯著賦能雙贏",
         "在資源極度不均的偏鄉少樣本情境下大幅提升小診所預測能力，同時大型醫學中心效能不受拖累，達成「以大帶小」。"),
        ("③ 臨床可解釋性互動儀表板",
         "整合臨床衍生指標警戒門檻與個別生理特徵邊際影響拆解，毫秒級即時輔助第一線醫師判讀風險主因。"),
    ]
    for i, (head, desc) in enumerate(pros):
        py = Inches(2.02) + i * Inches(1.56)
        add_rounded_rect(slide, lx + Inches(0.22), py, lw - Inches(0.44), Inches(1.38),
                         fill_color=C_WHITE, border_color=C_TEAL, border_pt=0.9, corner=0.08)
        add_textbox(slide, lx + Inches(0.40), py + Inches(0.12), lw - Inches(0.80), Inches(0.38),
                    text=head, size=15.5, bold=True, color=C_TEAL)
        add_textbox(slide, lx + Inches(0.40), py + Inches(0.54), lw - Inches(0.80), Inches(0.76),
                    text=desc, size=13, color=C_TEXT_BODY, line_spacing=1.25)

    # 右欄：目前客觀限制（琥珀橘）
    rx = Inches(6.82)
    rw = Inches(5.96)
    add_rounded_rect(slide, rx, Inches(1.28), rw, Inches(5.52),
                     fill_color=C_AMBER_BG, border_color=C_AMBER, border_pt=1.4, corner=0.04)
    add_rect(slide, rx, Inches(1.28), rw, Inches(0.54), C_AMBER)
    add_textbox(slide, rx + Inches(0.22), Inches(1.30), rw - Inches(0.44), Inches(0.50),
                text="⚠️ 目前兩項客觀限制", size=17, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    cons = [
        ("① 數據集與族群來源單一",
         "目前訓練與驗證資料完全基於美國 NHANES 公開數據集，尚未納入亞洲人種及台灣本土醫療院所之臨床病歷進行外部驗證。"),
        ("② 單機模擬部署環境限制",
         "目前通訊層採單機 Ray 多執行緒引擎模擬五院分散式協作，尚未架設於具真實網路延遲、斷線重連與跨院防火牆之物理網路環境。"),
    ]
    for i, (head, desc) in enumerate(cons):
        cy = Inches(2.14) + i * Inches(2.15)
        add_rounded_rect(slide, rx + Inches(0.22), cy, rw - Inches(0.44), Inches(1.88),
                         fill_color=C_WHITE, border_color=C_AMBER, border_pt=0.9, corner=0.08)
        add_textbox(slide, rx + Inches(0.40), cy + Inches(0.18), rw - Inches(0.80), Inches(0.40),
                    text=head, size=16, bold=True, color=C_AMBER)
        add_textbox(slide, rx + Inches(0.40), cy + Inches(0.66), rw - Inches(0.80), Inches(1.08),
                    text=desc, size=13.5, color=C_TEXT_BODY, line_spacing=1.30)

    add_textbox(slide, rx + Inches(0.22), Inches(6.28), rw - Inches(0.44), Inches(0.36),
                text="※ 上述限制對應之短中長期演進解法將於結尾路線圖（P12）完整展開。",
                size=11.5, bold=True, color=C_AMBER, align=PP_ALIGN.CENTER)

    set_notes(slide, """【P10 系統優勢與目前限制（表 3-3）】
- 負責講者：楊宇翔（講者二・收尾）
- 停留時間：18:00 – 18:40（40 秒）
- 口語重點：
  1. 系統優勢：最高等級隱私合規（PDPA/GDPR）、偏鄉少樣本顯著賦能雙贏、結合衍生指標與特徵拆解的臨床可解釋儀表板。
  2. 目前限制：數據來源僅美籍 NHANES 缺亞洲本土病歷；通訊層目前為單機 Ray 模擬非真實物理跨院網路。
- 避雷提醒：此頁僅客觀點出限制，不搶講 DP-SGD、gRPC、亞洲病歷與 SHAP（全部留到 P12 一次展開）。""")


def build_p11(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(slide, "開發工程問題與解決方案（表 4-1）", 3, "11 / 12", "實作檢討與排除")

    # 欄位標頭
    add_rect(slide, Inches(0.55), Inches(1.32), Inches(3.25), Inches(0.48), C_PRIMARY)
    add_rect(slide, Inches(3.86), Inches(1.32), Inches(3.35), Inches(0.48), C_PRIMARY)
    add_rect(slide, Inches(7.27), Inches(1.32), Inches(5.51), Inches(0.48), C_PRIMARY)
    add_textbox(slide, Inches(0.55), Inches(1.34), Inches(3.25), Inches(0.44),
                text="遭遇工程痛點", size=14.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_textbox(slide, Inches(3.86), Inches(1.34), Inches(3.35), Inches(0.44),
                text="排查根本原因", size=14.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_textbox(slide, Inches(7.27), Inches(1.34), Inches(5.51), Inches(0.44),
                text="系統解決方案", size=14.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    issues = [
        ("① 分散式運算不可重現", "浮點加法非結合律與 Ray 執行緒隨機排程",
         "check_repro.py 獨立子行程 ＋ 動態種子排程 ＋ 伺服器端 int(cid) 嚴格排序聚合。", False),
        ("② 跨分區標準化資料外洩", "合併五院計算全域均值與標準差引發資訊洩漏",
         "設計「單一歷史基準凍結」機制，僅以 Group 2 訓練集擬合 StandardScaler 並凍結發布。", False),
        ("③ 大型醫院個人化漂移", "激進本地微調步長導致大院模型偏離全域流形",
         "改採 Moderate 溫和微調策略，將本地更新約束在全域特徵鄰域內，消除漂移退化。", False),
        ("★ ④ Flower API 棄用與\n     Ray 記憶體殘留",
         "套件跨版本 API 棄用相容性問題，且單行程連續跑數十場實驗產生記憶體殘留污染",
         "封裝標準化 Simulation 執行腳本，每場實驗透過獨立子行程啟動並於跑完即時釋放資源，徹底切斷跨實驗干擾。", True),
    ]

    y_cur = Inches(1.94)
    for idx, (prob, cause, sol, is_hi) in enumerate(issues):
        row_h = Inches(1.56) if is_hi else Inches(1.00)
        bg = C_PRIMARY_LIGHT if is_hi else C_BG_CARD
        border = C_PRIMARY if is_hi else C_BORDER
        b_pt = 2.2 if is_hi else 0.9

        add_rounded_rect(slide, Inches(0.55), y_cur, Inches(12.23), row_h,
                         fill_color=bg, border_color=border, border_pt=b_pt, corner=0.06)
        if is_hi:
            add_rect(slide, Inches(0.55), y_cur, Inches(0.14), row_h, C_AMBER)

        p_col = C_PRIMARY if is_hi else C_TEXT_DARK
        body_col = C_TEXT_DARK if is_hi else C_TEXT_BODY
        sz = 14 if is_hi else 13

        add_textbox(slide, Inches(0.78), y_cur + Inches(0.10), Inches(2.98), row_h - Inches(0.20),
                    text=prob, size=sz + 0.5, bold=True, color=p_col, valign=MSO_ANCHOR.MIDDLE)
        # 分隔箭頭
        a1 = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(3.82), y_cur + row_h / 2 - Inches(0.12), Inches(0.24), Inches(0.24))
        a1.fill.solid()
        a1.fill.fore_color.rgb = C_AMBER if is_hi else C_BORDER
        a1.line.fill.background()

        add_textbox(slide, Inches(4.14), y_cur + Inches(0.10), Inches(2.98), row_h - Inches(0.20),
                    text=cause, size=sz - 0.3, bold=is_hi, color=body_col, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.2)

        a2 = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(7.18), y_cur + row_h / 2 - Inches(0.12), Inches(0.24), Inches(0.24))
        a2.fill.solid()
        a2.fill.fore_color.rgb = C_TEAL if is_hi else C_BORDER
        a2.line.fill.background()

        add_textbox(slide, Inches(7.50), y_cur + Inches(0.10), Inches(5.12), row_h - Inches(0.20),
                    text=sol, size=sz, bold=is_hi, color=(C_PRIMARY if is_hi else C_TEXT_BODY),
                    valign=MSO_ANCHOR.MIDDLE, line_spacing=1.25)

        if is_hi:
            tag = add_rounded_rect(slide, Inches(10.82), y_cur + Inches(0.08), Inches(1.82), Inches(0.30),
                                   fill_color=C_AMBER, border_color=None, corner=0.35)
            tf = tag.text_frame
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = "重點工程實戰"
            style_run(r, size=10.5, bold=True, color=C_WHITE)

        y_cur += row_h + Inches(0.16)

    set_notes(slide, """【P11 開發工程問題與解決方案（表 4-1）】
- 負責講者：楊宇翔（講者二・收尾）
- 停留時間：18:40 – 19:10（30 秒）
- 口語重點：
  1. 前三項（不可重現、標準化外洩、大醫院個人化漂移）一句話快速收斂帶過。
  2. 聚焦高亮的第 4 列「Flower API 棄用與 Ray 記憶體殘留」：連續跑數十場實驗易因套件版本與記憶體殘留污染環境，透過封裝標準化腳本並以獨立子行程即時釋放資源徹底解決。""")


def build_p12(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(slide, "短中長期未來展望與致謝", 3, "12 / 12", "系統演進藍圖")

    # 三階段橫向箭頭路線圖
    stages = [
        ("短期規劃", "強化數學級隱私防護", "導入差分隱私（DP-SGD）", C_TEAL, C_TEAL_BG,
         "• 於本地端梯度更新階段導入梯度裁剪與可控高斯雜訊（Gaussian Noise）。\n• 進一步防範惡意節點透過模型權重進行逆向重構與成員推斷攻擊。"),
        ("中期規劃", "邁向真實跨院與本土驗證", "gRPC 實體跨院 ＋ 亞洲本土病歷", C_PRIMARY, C_PRIMARY_LIGHT,
         "• 由單機 Ray 模擬擴展至 Flower 原生 gRPC 搭配 TLS 憑證加密跨院部署。\n• 引入台灣及亞洲本土醫療院所病歷進行外部驗證，檢驗跨種族泛化力。"),
        ("長期規劃", "多病症共病與深度解釋", "多慢性病聯合預測 ＋ SHAP", C_AMBER, C_AMBER_BG,
         "• 擴展至高血壓、心血管疾病與糖尿病併發症等多慢性病共病聯合風險預測。\n• 結合 SHAP 提供深度個案層級歸因解釋，深化臨床輔助決策信賴度。"),
    ]

    cw = Inches(3.74)
    ch = Inches(3.86)
    gap = Inches(0.505)
    y_top = Inches(1.42)
    for i, (phase, sub, tech, accent, tint, desc) in enumerate(stages):
        x = Inches(0.55) + i * (cw + gap)
        add_rounded_rect(slide, x, y_top, cw, ch, fill_color=tint, border_color=accent, border_pt=1.5, corner=0.06)
        add_rect(slide, x, y_top, cw, Inches(0.58), accent)
        add_textbox(slide, x + Inches(0.18), y_top + Inches(0.06), Inches(1.4), Inches(0.46),
                    text=phase, size=17, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(slide, x + Inches(1.52), y_top + Inches(0.08), cw - Inches(1.68), Inches(0.44),
                    text=sub, size=12, bold=True, color=C_WHITE, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE)

        # 核心技術膠囊
        pill = add_rounded_rect(slide, x + Inches(0.18), y_top + Inches(0.76), cw - Inches(0.36), Inches(0.56),
                                fill_color=C_WHITE, border_color=accent, border_pt=1.1, corner=0.18)
        tf = pill.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = tech
        style_run(r, size=13.5, bold=True, color=accent)

        # 說明內文
        add_textbox(slide, x + Inches(0.20), y_top + Inches(1.48), cw - Inches(0.40), Inches(2.22),
                    text=desc, size=13, color=C_TEXT_BODY, line_spacing=1.38)

        # 連接箭頭
        if i < 2:
            arr = slide.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW,
                x + cw + Inches(0.08), y_top + Inches(1.70), Inches(0.34), Inches(0.44)
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = accent
            arr.line.fill.background()

    # 底部致謝橫幅
    thanks = add_rounded_rect(
        slide, Inches(0.55), Inches(5.56), Inches(12.23), Inches(1.30),
        fill_color=C_PRIMARY, border_color=None, corner=0.10
    )
    add_rect(slide, Inches(0.55), Inches(5.56), Inches(12.23), Inches(0.08), C_TEAL)
    add_textbox(
        slide, Inches(0.80), Inches(5.70), Inches(11.73), Inches(0.58),
        text="感謝聆聽 ｜ 敬請指教 Q&A", size=26, bold=True, color=C_WHITE,
        align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE
    )
    add_textbox(
        slide, Inches(0.80), Inches(6.30), Inches(11.73), Inches(0.44),
        text="隱私合規 ・ 精準預測 ・ 零誤差穩定 ・ 偏鄉賦能　｜　輔仁大學資工系 A10 組（林恒箴 ・ 楊宇翔 ・ 鄭智嶸）",
        size=13.5, bold=False, color=C_TEAL_TEXT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE
    )

    set_notes(slide, """【P12 短中長期未來展望與致謝】
- 負責講者：楊宇翔（講者二・收尾）
- 停留時間：19:10 – 20:00（50 秒）
- 口語重點：
  1. 短期：導入差分隱私（DP-SGD）抵禦權重逆向重構攻擊。
  2. 中期：擴展至跨院 gRPC 加密部署並引入亞洲本土病歷做外部驗證。
  3. 長期：擴展至高血壓、心血管等共病聯合預測，並結合 SHAP 提供深度個案解釋。
  4. 總結致謝：首尾呼應「隱私合規、精準預測、零誤差穩定、偏鄉賦能」，準時於 20:00 結束，正式進入 10 分鐘教授 Q&A。
- 【Q&A 備忘】：答辯時可隨時 Alt + Tab 切回已預熱之 app.py 頁面 1～5 用圖表回應；若教授詢問特定特徵代碼，可手動跳至隱藏備用頁 P13。""")


def build_p13_hidden(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_hidden(slide)
    add_chrome(slide, "【隱藏備用頁】Demo 預錄備案與 16 維臨床特徵清單", 2, "備用頁 / APPENDIX", "正常簡報自動跳過")

    # 左欄：頁面 5 Live Demo 2 分鐘預錄影片佔位框
    lx = Inches(0.55)
    lw = Inches(4.55)
    box = add_rounded_rect(slide, lx, Inches(1.28), lw, Inches(5.54),
                           fill_color=C_PRIMARY_DARK, border_color=C_TEAL, border_pt=2.0, corner=0.05)
    add_rect(slide, lx, Inches(1.28), lw, Inches(0.48), C_TEAL)
    add_textbox(slide, lx + Inches(0.16), Inches(1.30), lw - Inches(0.32), Inches(0.44),
                text="🎥 頁面 5 Live Demo 預錄備案短片", size=14.5, bold=True,
                color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    # 播放圖示與操作指引
    play_bg = slide.shapes.add_shape(MSO_SHAPE.OVAL, lx + Inches(1.72), Inches(2.35), Inches(1.10), Inches(1.10))
    play_bg.fill.solid()
    play_bg.fill.fore_color.rgb = C_PRIMARY
    play_bg.line.color.rgb = C_TEAL_TEXT
    play_bg.line.width = Pt(2.0)
    tf = play_bg.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "▶"
    style_run(r, size=30, bold=True, color=C_WHITE)

    add_textbox(slide, lx + Inches(0.30), Inches(3.66), lw - Inches(0.60), Inches(0.66),
                text="【請於 PowerPoint 手動嵌入 2 分鐘預錄短片】\n插入 → 視訊 → 此裝置（覆蓋本區即可）",
                size=13, bold=True, color=C_TEAL_TEXT, align=PP_ALIGN.CENTER, line_spacing=1.35)

    add_rounded_rect(slide, lx + Inches(0.25), Inches(4.56), lw - Inches(0.50), Inches(2.00),
                     fill_color=RGBColor(0x1E, 0x29, 0x3B), border_color=RGBColor(0x47, 0x55, 0x69), corner=0.08)
    add_textbox(slide, lx + Inches(0.40), Inches(4.68), lw - Inches(0.80), Inches(1.80),
                text="建議預錄操作步驟：\n1. 點選「載入健康標準案例」（綠色低風險）\n2. 調高 LBXGH > 6.8%、LBXGLU > 140\n3. 展示衍生警戒卡、風險儀表板與各院對比\n4. 隨機抽樣真實 NHANES 案例驗證",
                size=11.5, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.32)

    # 右欄：06_16維臨床特徵工程清單表.png
    rx = Inches(5.32)
    rw = Inches(7.46)
    img_06 = os.path.join("Word_Graph", "06_16維臨床特徵工程清單表.png")
    add_rounded_rect(slide, rx, Inches(1.28), rw, Inches(5.54),
                     fill_color=C_WHITE, border_color=C_BORDER, border_pt=1.0, corner=0.04)
    add_image_fit(slide, img_06, rx + Inches(0.10), Inches(1.36), rw - Inches(0.20), Inches(5.38))

    set_notes(slide, """【P13 隱藏備用頁（Hidden Slide）】
- 正常簡報播放時將自動跳過本頁。
- 用途 1（突發備援）：若現場環境異常或 Streamlit 無法啟動，直接跳至本頁播放預錄之頁面 5 Live Demo 2 分鐘短片。
- 用途 2（Q&A 查閱）：若教授於答辯時詢問特定 NHANES 臨床代碼（如 LBXSGTSI、URXUMA、GH_GLU_Interact 等），可直接切出右側 16 維特徵工程清單表佐證。""")


# ==========================================
# 主程式進入點
# ==========================================
def main():
    print("[1/3] 執行防劇透圖片前處理（生成 Word_Graph/masked_*.png）...")
    masked_02, masked_03, masked_04 = generate_masked_images()

    print("[2/3] 建立 16:9 簡報與 13 頁投影片（含講者備忘錄）...")
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    build_p1(prs)
    build_p2(prs)
    build_p3(prs)
    build_p4(prs)
    build_p5(prs)
    build_p6(prs, masked_03, masked_04)
    build_p7(prs)
    build_p8(prs, masked_02)
    build_p9(prs)
    build_p10(prs)
    build_p11(prs)
    build_p12(prs)
    build_p13_hidden(prs)

    print(f"[3/3] 儲存簡報檔案：{OUTPUT_PPTX}")
    prs.save(OUTPUT_PPTX)
    print(f"完成！共產出 {len(prs.slides)} 頁投影片（P1～P12 ＋ P13 隱藏備用頁）。")


if __name__ == "__main__":
    main()
