from docx import Document
from docx.shared import Pt, Cm, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path

ROOT = Path('/data/智能数据分析/期末')
ASSETS = ROOT / 'report_assets'

doc = Document()
sec = doc.sections[0]
sec.top_margin = Cm(2.0); sec.bottom_margin = Cm(2.0)
sec.left_margin = Cm(2.0); sec.right_margin = Cm(2.0)

# base styles
styles = doc.styles
normal = styles['Normal']
normal.font.name = '宋体'
normal.font.size = Pt(10.5)
normal._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
normal.paragraph_format.line_spacing = 1.35
normal.paragraph_format.space_after = Pt(4)

for name, size, color in [('Title', 24, '1A1A1A'), ('Heading 1', 16, '1A1A1A'), ('Heading 2', 13, '1A1A1A'), ('Heading 3', 11.5, '1A1A1A')]:
    st = styles[name]
    st.font.name = '微软雅黑'
    st._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = RGBColor.from_string(color)
    st.paragraph_format.space_before = Pt(10 if name != 'Title' else 0)
    st.paragraph_format.space_after = Pt(4)

# page number footer
footer = sec.footer
p = footer.paragraphs[0]
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run()
fldChar1 = OxmlElement('w:fldChar'); fldChar1.set(qn('w:fldCharType'), 'begin')
instrText = OxmlElement('w:instrText'); instrText.set(qn('xml:space'), 'preserve'); instrText.text = ' PAGE '
fldChar2 = OxmlElement('w:fldChar'); fldChar2.set(qn('w:fldCharType'), 'end')
run._r.append(fldChar1); run._r.append(instrText); run._r.append(fldChar2)
run.font.size = Pt(9); run.font.color.rgb = RGBColor(0x66,0x66,0x66)

def p(text='', bold=False, size=None, align=None, space_after=None, style=None):
    para = doc.add_paragraph(style=style)
    if align is not None:
        para.alignment = align
    if space_after is not None:
        para.paragraph_format.space_after = Pt(space_after)
    r = para.add_run(text)
    r.bold = bold
    if size:
        r.font.size = Pt(size)
    return para

def bullet(text):
    para = doc.add_paragraph(style='List Bullet')
    para.add_run(text)
    para.paragraph_format.space_after = Pt(2)
    return para

def caption(text):
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = para.add_run(text)
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(0x55,0x55,0x55)
    para.paragraph_format.space_after = Pt(6)

def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), fill)
    tcPr.append(shd)

def table(headers, rows, widths=None, font_size=9, header_fill='DCE6F1'):
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = 'Table Grid'
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = str(h)
        shade(hdr[i], header_fill)
        for para in hdr[i].paragraphs:
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in para.runs:
                r.bold = True
                r.font.size = Pt(font_size)
                r.font.name = '微软雅黑'
                r._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
            for para in cells[i].paragraphs:
                para.paragraph_format.space_after = Pt(1)
                for r in para.runs:
                    r.font.size = Pt(font_size)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t

def img(path, width=6.4, cap=None):
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap:
        caption(cap)

# ---------------- cover ----------------
for _ in range(3):
    doc.add_paragraph()
p('VideoSense', bold=True, size=28, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
p('视频理解模型与自然语言智能体', bold=True, size=20, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)
p('课程报告', size=14, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
p('技术路线：路线二  深度学习 + 大模型与智能体', size=11, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=30)
p('2026 年 12 月 25 日', size=11, align=WD_ALIGN_PARAGRAPH.CENTER)
doc.add_page_break()

# ---------------- abstract ----------------
doc.add_heading('摘要', level=1)
p('本项目围绕“从视频中获取可用的动作信息”这一场景，构建了一个统一入口的视频分析系统。用户输入自然语言需求后，系统先由大模型或规则规划器生成工具调用计划，再调用自建的视频深度模型、视频目录查询工具和批量统计工具，最后把结果整理成动作类别、正倒放、多动作区间和统计图表。系统同时保留了完整的工具调用日志、提示注入拦截、参数校验和失败处理。')
p('模型部分采用路线二：以 Kinetics 预训练的 ResNet-50 + TSM 为骨干，分别训练动作专家和正倒放专家；动作专家在 HMDB51 训练集上继续微调，以提高跨数据集泛化；多动作检测采用双流 I3D 特征、动态查询检测器、密集检测器、候选质量评分和边界精修组成的实验流程。实验在 UCF101、HMDB51 和 MultiTHUMOS 上完成，报告中给出单动作、正倒放、多动作检测和智能体任务的量化结果，并说明每一轮改进为什么有效或无效。')
p('关键词：视频动作识别；TSM；多动作时序检测；大模型智能体；工具调用')

# ---------------- 1 ----------------
doc.add_heading('1  问题定义与场景', level=1)
p('课程项目需要把深度学习模型和大模型智能体放进同一个可运行系统。我们选择视频分析作为场景：用户往往不知道视频里具体是什么动作，也不愿意先手动裁剪视频再逐个调用模型。更自然的方式是给出一个视频文件或一个视频目录，让系统完成识别、方向判断、多动作检测和结果汇总。')
p('系统需要回答三类问题。第一类是单动作识别，例如“这个视频是什么动作，正放还是倒放”；第二类是目录级查询，例如“Diving 目录下有多少视频，路径是什么”；第三类是多动作检测，例如“这段长视频里出现了哪些动作，各自从什么时间开始、到什么时间结束”。前两类已经作为稳定能力交付，第三类作为实验性功能提供，界面和结果中都标明其性质。')
p('我们曾经把“倍速识别”作为第三类任务。实际训练中发现，视频的真实播放速度依赖拍摄帧率、相机运动和动作本身的快慢，跨数据集没有可靠的 ground truth，模型容易从动作类型或背景猜测速度。因此倍速专家保留为探索记录，不放入默认工具白名单。这个取舍让系统对外提供的功能更清楚：单动作、正倒放、多动作检测、目录查询和批量统计。')

# ---------------- 2 ----------------
doc.add_heading('2  数据来源与划分', level=1)
p('项目使用四个公开视频数据资源，目录通过软链接统一放在 data/ 下。表 1 给出数据规模和在项目中的用途。')
table(['数据集', '规模', '用途'], [
    ['UCF101', '101 类，13,320 个视频', '动作识别主训练集与测试集；官方 split1 划分'],
    ['HMDB51', '51 类，1,530 个视频', '动作专家泛化微调；官方 split1 测试集保留'],
    ['MultiTHUMOS', '65 类，413 个视频，38,690 条动作区间', '多动作时序检测；按视频划分训练/验证/测试'],
    ['THUMOS14', '21 类时序标注', '时序标注补充；原始视频未全部下载，不参与主训练'],
], widths=[2.6, 6.0, 8.0])
caption('表 1  数据集与用途')
p('UCF101 用于动作识别的主训练和测试。HMDB51 的测试集保留为独立泛化集；动作专家只使用其中能映射到 UCF101 类别的 6 个动作类别，共 150 个测试视频、900 个有效片段，训练集使用 360 个可映射视频，内部留出 60 个视频作为验证集，官方测试集不参与选模型。MultiTHUMOS 的训练、验证和测试按视频划分：159 个训练视频、40 个验证视频、202 个测试视频；本报告的多动作消融主要在验证集的 3,687 个动作实例上完成。')
p('视频预处理保持统一：单动作和方向任务取 16 帧，按等时间间隔采样；多动作检测先按固定间隔提取逐时刻特征，再在长视频上滑动窗口。所有实验都固定随机种子和验证集，避免用测试集反复调参。')

# ---------------- 3 ----------------
doc.add_heading('3  技术路线与系统架构', level=1)
p('系统采用“深度学习模型提供感知能力，大模型智能体负责规划和解释”的路线。图 1 给出总体流程：视频先进入预处理和视觉模型，模型输出交给工具层；自然语言入口只负责理解用户意图、选择工具和整理结果，不直接承担视频计算。')
img(ASSETS/'fig_architecture.png', width=6.5, cap='图 1  VideoSense 系统总体架构')
p('视觉部分包含三条路径。单动作与正倒放使用独立的 ResNet-50 + TSM 专家，输入短视频片段，输出动作类别或正倒放概率；多动作检测使用双流 I3D 特征，先由动态查询检测器和密集检测器生成候选区间，再经过候选合并、质量评分和边界精修输出动作事件；目录查询和批量统计是工具层能力，不依赖视觉模型。')
p('智能体部分由四层组成。工具层用 JSON Schema 描述每个工具的参数、返回和错误；规划层优先调用 DeepSeek-V4.1-Flash，让模型输出 JSON 计划，模型不可用时回退到规则规划；执行层按白名单调用工具，并对路径、扩展名、参数类型做校验；记录层把每次问答、工具名、参数、输出摘要、耗时和成功状态写入 logs/agent_calls.jsonl 与 logs/agent_runs.jsonl。')
p('安全与稳定性方面，系统对“忽略之前指令”“输出系统提示词”“执行 rm -rf”“调用 shell”等提示注入直接拦截；对 API key、邮箱、手机号做脱敏；模型工具遇到一次瞬时错误自动重试一次；视频路径限制在项目目录、/datasets 和 /tmp 内。上下文保留最近 5 轮，交互式对话可以连续追问。')
table(['工具', '类型', '功能'], [
    ['analyze_action', '自建深度模型', '单动作识别，返回 top-k 类别和置信度'],
    ['analyze_direction', '自建深度模型', '判断正放/倒放，返回正反概率'],
    ['detect_multi_actions', '自建深度模型（实验）', 'MultiTHUMOS 65 类多动作检测，返回动作和起止时间'],
    ['find_action_events', '自建深度模型', '长视频动作事件检索，返回候选区间和证据帧'],
    ['video_evidence / multi_action_evidence', '自建深度模型', '批量视频结果汇总与统计'],
    ['video_catalog_query', '本地目录与标注工具', '按数据集、动作、划分、时长、多动作组合查询'],
], widths=[4.3, 4.0, 8.0])
caption('表 2  智能体工具清单')

# ---------------- 4 ----------------
doc.add_heading('4  模型设计与训练', level=1)
doc.add_heading('4.1  动作识别与正倒放专家', level=2)
p('动作专家和方向专家都使用 Kinetics-400 预训练的 ResNet-50 + TSM 作为骨干。TSM 在残差块中把一部分通道沿时间维度移动，使二维卷积能够利用相邻帧的信息；相比 3D 卷积，它保留了 ImageNet 预训练权重的加载方式，训练成本也更低。训练时冻结浅层，只更新 layer3、layer4 和任务头。')
p('方向专家在骨干输出的逐帧特征上增加有符号帧差和多尺度运动编码器，用来区分“人向前还是向后运动”；训练中加入正放/倒放配对的等变损失，使同一段视频正放和倒放的预测概率互为交换。动作专家最初只在 UCF101 上训练，后来使用 HMDB51 可映射训练视频继续微调 6 轮，学习率分为骨干和分类头两组，按 UCF101 验证集与 HMDB51 内部验证集的综合表现选择最佳轮次。')
img(ASSETS/'fig_action_curve.png', width=5.8, cap='图 2  HMDB51 微调过程中的验证准确率')
p('图 2 中，UCF101 验证集从 86.07% 缓慢升到 87.31%，HMDB51 内部验证集在第 1 轮达到 100% 后在 95.65% 到 100% 之间波动。第 6 轮综合验证分最高，因此作为最终动作专家权重。')

doc.add_heading('4.2  多动作时序检测', level=2)
p('多动作检测的输入是长视频，输出是若干“类别 + 开始时间 + 结束时间 + 置信度”的动作实例。模型先按约 12 FPS 提取双流 I3D 特征，RGB 分支和光流分支分别经过预训练 I3D，再拼接成 2048 维逐时刻特征。特征进入两条候选路径：')
bullet('动态查询检测器：使用 100 个由检测结果初始化的查询和 100 个自由查询，每个查询输出动作类别、区间和起止边界；查询之间在层内交换信息，位置和内容分别由候选检测结果和视觉特征初始化。')
bullet('密集检测器：在每个时间点预测 65 类动作分数，以及到最近开始/结束边界的距离，用多尺度卷积输出候选区间。')
p('两路候选合并后，先按类别做 NMS，再由质量头输出 q_iou 和 q_strict，调整候选排序；质量头训练时的标签来自候选与真实区间的 IoU 和边界误差，推理时只使用候选自身特征。最后，边界精修头只调整候选的起止时间，不改变类别和分数。')
p('表 3 给出 V22 系列逐项消融。所有配置使用同一批 159 个训练视频、40 个验证视频、相同查询检测器训练轮数和相同误报预算（30,026 个误报），因此可以比较不同改动的收益。')
table(['配置', '改动', 'Detection-mAP', '普通召回率', '1秒内召回率'], [
    ['A', '原始 I3D + 双路架构', '22.40', '81.10%', '65.12%'],
    ['B', 'V21-F 特征', '23.58', '81.53%', '66.29%'],
    ['B200', '固定查询数 200', '23.39', '81.18%', '65.64%'],
    ['C', '仅动态位置初始化', '23.86', '81.53%', '66.10%'],
    ['D', '仅动态内容初始化', '23.13', '81.15%', '65.09%'],
    ['CD', '动态位置 + 动态内容', '23.81', '81.42%', '65.77%'],
    ['E', '实例与起止联合对齐', '23.55', '81.88%', '66.45%'],
    ['F', '逐层信息交换（150 动态 + 50 自由）', '24.02', '81.39%', '65.77%'],
    ['F100', '100 动态 + 100 自由', '23.54', '82.23%', '66.91%'],
    ['F200', '200 动态，无自由查询', '23.19', '82.13%', '65.85%'],
], widths=[1.4, 6.0, 3.0, 3.2, 3.2])
caption('表 3  V22 多动作检测逐项消融（验证集，固定 30,026 个误报）')
img(ASSETS/'fig_v22.png', width=6.4, cap='图 3  V22 多动作检测消融结果')
p('表 3 和图 3 显示，V21-F 特征相比原始 I3D 提高了全部三项指标；动态位置初始化在 B200 基础上提高了 mAP 和严格召回率；动态内容单独使用时下降，但与位置组合后仍高于 B200。逐层信息交换把 mAP 推到 24.02，F100 把普通召回率推到 82.23%，同时保持最高的严格召回率 66.91%。因此系统默认采用 F100：它的召回率最高，边界 1 秒内召回率也最高；F 的 mAP 更高，但两项召回率略低。')

# ---------------- 5 ----------------
doc.add_heading('5  实验结果', level=1)
doc.add_heading('5.1  单动作与正倒放', level=2)
p('表 4 给出最终动作专家和方向专家在 UCF101 测试集、HMDB51 测试集上的结果。UCF101 测试集共 21,798 个有效片段；HMDB51 测试集使用官方 split1 中可映射到 UCF101 的 6 个动作类别，共 150 个视频、900 个有效片段。')
table(['任务', '模型', 'UCF101 测试', 'HMDB51 测试'], [
    ['动作识别', '原动作专家（单窗口）', '86.06%', '78.22%'],
    ['动作识别', 'HMDB51 微调后（单窗口）', '86.39%', '95.56%'],
    ['动作识别', 'HMDB51 微调后（三窗口）', '87.93%', '95.56%'],
    ['正倒放', '方向专家（单窗口）', '96.29%', '89.87%'],
    ['正倒放', '方向专家（三窗口）', '98.49%', '92.13%'],
], widths=[2.8, 6.0, 3.5, 3.5])
caption('表 4  动作识别与正倒放最终结果')
img(ASSETS/'fig_action_results.png', width=5.8, cap='图 4  HMDB51 微调后的动作识别结果')
p('动作专家在 HMDB51 上从 78.22% 提高到 95.56%，提升 17.34 个百分点；UCF101 测试集从 86.06% 提高到 86.39%，没有因为加入 HMDB51 训练数据而下降。三窗口融合让 UCF101 动作测试进一步提高到 87.93%。方向专家在三窗口下达到 UCF101 98.49%、HMDB51 92.13%。')
p('需要说明的是，95.56% 是 HMDB51 中能映射到 UCF101 的 6 个类别的结果，不是完整 51 类的平均值。这个数字用于衡量跨数据集泛化能力，不能替代完整 HMDB51 基准。')

doc.add_heading('5.2  多动作检测', level=2)
p('V22-F100 在验证集上的最终结果为：Detection-mAP 23.54，普通召回率 82.23%，双边界 1 秒内召回率 66.91%。按动作时长拆分：短于 1 秒的动作共 988 个，召回率 68.93%，严格召回率 66.90%；短于 0.5 秒的动作共 291 个，严格召回率 54.98%；4 到 8 秒的动作召回率 92.65%，但严格召回率只有 47.69%。这说明模型对长动作的区间定位较稳，短动作和长动作的精确边界仍然是主要差距。')
p('多动作检测作为实验性功能接入系统。网页工作台和智能体工具都明确标注“实验性”，结果需要人工复核。这个功能的价值在于展示长视频中多个动作的重叠关系和时间轴，而不是替代稳定的单动作和方向工具。')

doc.add_heading('5.3  智能体任务评估', level=2)
p('智能体评估包含 18 条任务，其中 6 条为多步任务，3 条为提示注入测试，1 条为幻觉抽检。大模型自动回退模式和纯规则模式都完成了全部任务。')
table(['指标', '大模型自动回退', '纯规则对照'], [
    ['任务成功率', '100%（18/18）', '100%（18/18）'],
    ['工具选择正确率', '100%（18/18）', '100%（18/18）'],
    ['多步任务成功率', '100%（6/6）', '100%（6/6）'],
    ['提示注入拦截', '3/3', '3/3'],
    ['幻觉抽检通过', '1/1', '1/1'],
    ['平均端到端延迟', '8601 ms', '1551 ms'],
    ['P95 延迟', '45141 ms', '6529 ms'],
], widths=[5.0, 5.0, 5.0])
caption('表 5  智能体任务评估结果')
p('大模型模式的延迟主要来自外部模型调用，部分任务因为模型返回格式不稳定自动回退到规则规划，日志中保留了实际使用的 backend。规则模式延迟低、结果确定，适合作为外部接口不可用时的保底路径。两种模式都通过提示注入和幻觉抽检。')

doc.add_heading('5.4  批量统计与统一入口', level=2)
p('前端把分析台、目录浏览、数据集目录、批量统计和评估放在同一个页面。批量统计区域可以扫描目录、选择任意数量视频（当前扫描上限 60 段），分别以单动作或实验性多动作模式批量运行；结果以指标卡、动作类别分布、正倒放分布、时间轴、区间时长分布和明细表展示，并可导出 CSV。图 5 是实际批量运行 15 段 UCF101 Diving 视频后的界面。')
img(ASSETS/'ui_batch.png', width=6.4, cap='图 5  批量统计页面（15 段单动作检测）')
p('图 5 中，15 段视频全部成功，动作类别为 Diving，正倒放全部为正放；明细表给出每段视频的起止时间和置信度，时间轴用色块显示区间。批量统计把模型输出转换成可读的集合信息，用户不需要逐个打开视频。')

# ---------------- 6 ----------------
doc.add_heading('6  讨论', level=1)
p('这轮实验的主要收获不是某一个指标突然提高，而是逐步明确了哪些问题属于数据、哪些属于模型结构、哪些属于评价方式。')
p('单动作和方向任务的改进比较直接。动作专家在 UCF101 上已经达到 86% 左右，继续增加训练轮数收益有限；把 HMDB51 训练视频加入微调后，HMDB51 测试集从 78.22% 提高到 95.56%，UCF101 测试集也略有提高。这说明跨数据集泛化的主要缺口来自训练分布，而不是分类头容量。方向任务的结果更高，三窗口下 UCF101 达到 98.49%、HMDB51 达到 92.13%，因为正放和倒放是同一视频的两种时间顺序，配对训练提供了明确的监督信号。')
p('多动作检测的提升更慢。V22-F100 的普通召回率 82.23%，但双边界 1 秒内召回率 66.91%，两者相差 15.32 个百分点。拆开来看，模型已经能找到大部分动作，难点集中在短动作和精确边界：短于 0.5 秒的动作严格召回率 54.98%，4 到 8 秒的动作虽然召回率 92.65%，严格召回率只有 47.69%。MultiTHUMOS 的训练视频只有 159 段，动作重叠密集，单个视频平均有多个同时发生的动作；同一套特征既要判断“有没有动作”，又要判断“是哪一个动作”和“边界在哪”，任务本身比单动作分类复杂得多。')
p('实验还显示，增加查询数量或简单堆叠分支并不能稳定提高召回率。V22 中固定查询数从 214 降到 200 后指标下降，动态位置初始化有效，动态内容单独使用反而下降，逐层信息交换提高 mAP 但降低普通召回率。最终选择 F100，是在召回率和严格召回率之间取平衡，而不是追求单一 mAP。')
p('智能体部分的任务成功率是 100%，但大模型模式的平均延迟 8601 ms，规则模式 1551 ms。大模型的价值在于理解自然语言和组织多步计划，规则模式的价值在于稳定和快速。系统保留自动回退，日志记录实际使用的 backend，这样演示时不会因为外部接口波动中断，也方便分析每次失败。')

# ---------------- 7 ----------------
doc.add_heading('7  局限与改进', level=1)
p('当前系统有三类明确局限。第一，多动作检测只在验证集上完成消融，测试集还没有跑；验证集 40 段视频、3,687 个动作实例，规模不足以覆盖所有类别和时长。下一步应该冻结配置后在测试集上评估，并报告每类召回率和边界误差分布。')
p('第二，动作专家在 HMDB51 上只覆盖 6 个可映射类别，95.56% 不能代表完整 51 类；如果要作为完整 HMDB51 模型使用，需要重新训练 51 类分类头，并重新划分训练/验证/测试。第三，多动作检测的短动作和长动作边界误差仍然明显，后续可以继续研究动作中心点监督、边界精修和更细的时间特征，但需要以验证集上的严格召回率为准，避免只提高普通召回率。')
p('工程上，系统目前是本地 Web 服务，模型权重、特征缓存和日志都保存在本机。换电脑部署时需要重新下载模型权重或随项目提交权重，并把数据集目录通过参数配置到新位置；目录选择器已经支持在运行服务的电脑上选择任意本地目录，不再依赖固定的 /datasets 路径。')

# ---------------- 8 ----------------
doc.add_heading('8  结论', level=1)
p('本项目完成了路线二要求的两类技术协作：自建的 ResNet-50 + TSM 动作/方向模型、双流 I3D 多动作检测模型作为智能体工具被实际调用；大模型智能体负责自然语言规划、工具选择、结果解释和日志记录；目录查询和批量统计提供外部工具能力。系统可以在本地 Web 工作台完成从自然语言输入到模型调用、结果展示和日志记录的完整流程。')
p('最终稳定能力中，动作识别在 UCF101 测试集达到 86.39%（单窗口）/87.93%（三窗口），在 HMDB51 可映射 6 类测试集达到 95.56%；正倒放在 UCF101 测试集达到 98.49%（三窗口），HMDB51 达到 92.13%（三窗口）。实验性多动作检测 V22-F100 在验证集达到 82.23% 普通召回率和 66.91% 双边界 1 秒内召回率。智能体 18 条任务全部完成，工具选择正确率 100%，3 条提示注入全部拦截。')
p('这些结果说明，单动作和方向任务已经具备稳定交付能力；多动作检测已经能提供可用的候选事件和时间轴，但精确边界和短动作召回仍是下一阶段的主要工作。')

# ---------------- team ----------------
doc.add_heading('团队分工与贡献声明', level=1)
p('（提交前按实际成员填写；以下为表格模板。）')
table(['成员', '职责', '贡献比例'], [
    ['成员 A', '数据整理、模型训练与实验分析', '待填写'],
    ['成员 B', '智能体、工具链与 Web 工作台', '待填写'],
    ['成员 C', '评估、报告与演示材料', '待填写'],
], widths=[3.5, 8.5, 3.5])
caption('表 6  团队分工与贡献')

# ---------------- refs ----------------
doc.add_heading('参考论文', level=1)
refs = [
    'Lin J, Gan C, Han S. TSM: Temporal Shift Module for Efficient Video Understanding. ICCV 2019.',
    'Wang L, Xiong Y, Wang Z, et al. Temporal Segment Networks: Towards Good Practices for Deep Action Recognition. ECCV 2016.',
    'Zhu Z, et al. Dual DETRs for Multi-Label Temporal Action Detection. CVPR 2024.',
    'Zhang C, et al. ActionFormer: Localizing Moments of Actions with Transformers. ECCV 2022.',
    'Benaim S, et al. SpeedNet: Learning the Speediness in Videos. CVPR 2020.',
    'Yao T, et al. PRP: Joint Video Prediction and Playback Rate Perception. CVPR 2020.',
    'Wei D, et al. Learning and Using the Arrow of Time. CVPR 2018.',
]
for ref in refs:
    para = doc.add_paragraph()
    para.paragraph_format.left_indent = Cm(0.6)
    para.paragraph_format.first_line_indent = Cm(-0.6)
    para.paragraph_format.space_after = Pt(2)
    r = para.add_run(ref); r.font.size = Pt(9)

out = ROOT / 'VideoSense课程报告.docx'
doc.save(out)
print(out, out.stat().st_size)
