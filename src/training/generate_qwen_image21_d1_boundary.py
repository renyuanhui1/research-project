#!/usr/bin/env python3
"""Methodology-Driven External 8-Class Multi-Angle D0/D1/D2 Counterfactual Triplet Generator (Qwen-Image-2.1, v3).

Strictly external (zero UE source images, fresh seed 202612223).
Features:
1. 8 target classes: fixed_wing (60% fighter jets + 40% civil aircraft), helicopter, tower,
   building_hangar, vessel, crane, vehicle, runway.
2. Full 3-axis viewpoint diversity (zero single-angle monotony):
   - 3 pitches: nadir (84-90 deg), high_oblique (64-72 deg), oblique_58 (56-63 deg)
   - 6 orientations: horiz_right, horiz_left, vert_up, vert_down, diag_ur, diag_ul
   - 3 scales: high_far (24-34% width), midrange_30m (38-50% width), near_10m (58-74% width)
3. FrostLab visual grading methodology:
   - Parallel pixel-locked D0->D1 and D0->D2 edits from identical D0 reference (never chained)
   - Instant-readable D1 (localized structural puncture/tear/metal-curl + light-gray/dark-cavity
     contrast, 1 primary + decaying secondary traces) strictly preserving overall integrity
   - Unmistakable structural-failure D2 (curled thin shell, aligned ribs/beams, dark cavity,
     consistent ground debris with tight contact shadows)
   - Zero '无人机' / '拍摄机身' hallucination triggers; zero sky/horizon in any view.
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime
import hashlib
import json
import random
import time
import traceback
from pathlib import Path
from typing import Any

DEFAULT_MODEL_DIR = Path("/data/ryh2025/local/models/Qwen-Image-2.1")
DEFAULT_OUT_DIR = Path("/data/ryh2025/research-project/datasets/20261222_qwen_img21_d1_boundary_480")

COMMON_STYLE = (
    "高空航空摄影实景照片，纯向下俯视镜头，画面四边完全被连绵的地面或水面铺满，无天空、无地平线、无云层。"
    "干净克制的哑光三维实景写实材质与自然日光斜阴影，纹理清晰、边缘利落，无刺眼反光、无滤镜特效；"
    "无文字、无水印、无红框箭头、无拼图边框。输出完整不透明彩色照片。"
)

SHARED_EDIT_LOCK = (
    "基于输入照片进行局部写实编辑。严格锁定原图的相机位置、俯角视角、视场角、画幅、目标在画面中的中心位置与尺寸、"
    "原有朝向、天气、太阳方向、曝光、白平衡、原始涂装和识别标记。"
    "除指定受损区域及其必要的投影、接触区域外，背景建筑、相邻设施、地面或水面纹理与标线保持完全不变。"
    "保持原图的清晰度、材质颗粒和透视关系。表现事故发生后的静态外观，火焰已经熄灭，无明火、无浓烟遮挡。"
    "避免规则圆形黑斑、避免泥黄色厚涂污渍、避免贴纸边缘、避免悬空穿模、避免重复部件。"
)

D1_GUARD = (
    "严格呈现清晰可辨的轻度局部毁伤：受损部位的破口、撕裂翻卷、亮灰金属露底与深暗破口内部必须形成强烈明暗反差，"
    "即使缩小到缩略图也能在半秒内一眼指明损伤位置；同时保持目标整体轮廓、主承重骨架与主要部件连接完整连续，"
    "绝不发生整段主翼、吊臂或尾梁折断脱落、整层坍塌或大面积贯穿解体，绝不出现大块落地残骸。"
)

D2_GUARD = (
    "呈现明确的重度结构毁伤：围绕选定主部位发生重大结构断裂、大块缺失或明显塌陷错位，"
    "断口外层薄壳剧烈卷曲、向内可见方向一致的断肋或钢梁与深色大空腔，灰黑烟染集中在断面与凹处并向原漆自然过渡；"
    "地面或近处残件与原位缺失部分外形、厚度、涂装一一对应，最低点贴地并带紧密接触阴影，绝不出现原件完整与残件重复并存；"
    "其余主体结构与识别特征仍可辨认出目标类别。"
)

PITCH_SPECS = {
    "nadir": "采用约84度至90度正上方垂直俯视角度拍摄，镜头垂直向下正对目标顶面平面，呈现标准航拍正射顶视图，几乎不露侧立面，画面四边完全为地面或水面。",
    "high_oblique": "采用约64度至72度高俯角斜向下俯拍，以目标顶面为主、同时清晰带出少量一侧立面立体感，画面四边完全被地面或水面填满，绝无天空与地平线。",
    "oblique_58": "采用约56度至63度较高斜俯角向下俯拍，清楚呈现目标顶面与一侧立面结构，机位显著高于目标顶部，画面四边全部为地面或水面，绝不低角度平拍、绝无天空。",
}

ORIENTATIONS = [
    ("horiz_right", "主体长轴呈水平横向摆放，主朝向指向画面右侧。"),
    ("horiz_left", "主体长轴呈水平横向摆放，主朝向指向画面左侧。"),
    ("vert_up", "主体长轴呈竖直纵向摆放，主朝向指向画面正上方；目标适当缩小居中，顶端与底端距画面上下边界各留出至少22%宽阔地面或水面，绝不裁切。"),
    ("vert_down", "主体长轴呈竖直纵向摆放，主朝向指向画面正下方；目标适当缩小居中，顶端与底端距画面上下边界各留出至少22%宽阔地面或水面，绝不裁切。"),
    ("diag_ur", "主体呈对角斜向摆放，主朝向指向画面右上方，目标四角距画面四边留出充足连绵环境，绝不裁切。"),
    ("diag_ul", "主体呈对角斜向摆放，主朝向指向画面左上方，目标四角距画面四边留出充足连绵环境，绝不裁切。"),
]

SCALES = {
    "high_far": "镜头位于较高空远距拍摄，目标完整清晰居中，主体占画面宽度的约24%至34%，四周被非常开阔连绵的停机坪、码头地面或水面环绕。",
    "midrange_30m": "镜头位于约25至35米中距高空拍摄，目标完整清晰居中，主体占画面宽度的约38%至50%，四周留有充足连绵地面或水面环境，四边绝不贴边或裁切。",
    "near_10m": "镜头位于约10至14米低空抵近拍摄，目标清晰放大居中，主体占画面宽度的约58%至74%，四周保留适度地面或水面环境，清晰呈现表面蒙皮、接缝、窗框、桨叶、吊臂或屋面细节。",
}

LIGHTINGS = [
    "晴朗上午自然斜射日光，柔和中等长度斜阴影，低反光哑光质感，色温自然中性。",
    "晴朗午后清晰日光，清晰柔和地面投影，漫反射表面细节丰富，无刺眼高光。",
    "薄云柔光白天，明暗过渡平稳，暗部阴影通透可读，材质层次清晰。",
    "清朗通透海滨日光，柔和定向斜影，水泥地面与金属漆面呈真实哑光。",
]

# Fixed-wing variants: 6 fighter jets (60%) + 4 civil aircraft (40%) -> exact 12:8 split for 20 groups!
FIXED_WING_FIGHTER_VARIANTS = [
    ("fighter_stealth_twin", "一架浅灰与深灰迷彩涂装双发双垂尾隐身重型喷气战斗机，菱形主翼、金色座舱盖，机翼与垂尾线条锐利，停放在机场停机位。"),
    ("fighter_air_sup", "一架蓝灰色涂装双发双垂尾常规布局制空喷气战斗机，后掠主翼与双平尾清晰，前起落架稳固停放在混凝土停机坪。"),
    ("fighter_delta_single", "一架中灰色涂装单发三角翼喷气战斗机，单垂尾与尖锐机鼻清晰，机翼下无挂弹，停放在停机位。"),
    ("fighter_tactical_dark", "一架深灰绿色战术哑光涂装双发多用途战斗轰炸机，双垂尾外倾，机身宽厚平整，停放在停机坪。"),
    ("fighter_light_gray", "一架银灰色涂装单发边条翼轻型喷气战斗机，单垂尾与气泡座舱盖清晰，静停在混凝土停机位。"),
    ("fighter_naval_gray", "一架海军浅灰双色涂装双发重型舰载喷气战斗机，平展主翼、双斜垂尾，停放在机场水泥停机坪。"),
]

FIXED_WING_CIVIL_VARIANTS = [
    ("civil_bizjet_white", "一架白色带浅蓝细条纹的民用双发公务喷气机，T型尾翼，前三点起落架平稳停放在停机坪。"),
    ("civil_light_blue", "一架浅蓝色高翼单发民用轻型螺旋桨飞机，平直主翼宽阔清晰，机头带螺旋桨，停放在停机坪。"),
    ("civil_light_yellow", "一架明黄色与白色双色涂装民用轻型通航螺旋桨飞机，高单翼结构清晰，静停在停机坪。"),
    ("civil_turboprop_gray", "一架灰白色涂装中型民用双发涡桨支线客机，平直机翼与后掠垂尾完整，停放在停机位。"),
]

CATEGORY_SPECS: dict[str, dict[str, Any]] = {
    "fixed_wing": {
        "cn": "固定翼飞机",
        "variants": [v for _, v in FIXED_WING_FIGHTER_VARIANTS] + [v for _, v in FIXED_WING_CIVIL_VARIANTS],
        "variant_tags": [t for t, _ in FIXED_WING_FIGHTER_VARIANTS] + [t for t, _ in FIXED_WING_CIVIL_VARIANTS],
        "backgrounds": [
            "整洁的浅灰色水泥停机坪，有清晰的混凝土分块接缝与黄色中线，四周宽阔无天空。",
            "军民合用机场开阔浅灰混凝土停机区，地面带白色停机框线与淡淡轮胎使用痕迹，无天空。",
            "机场外场停机坪，浅灰水泥板面带清晰伸缩缝，远角可见少量修剪绿草坪边缘，无天空。",
            "大型机场平整硬化停机坪，表面细腻哑光带黄白引导标线，四周视野开阔无杂乱遮挡，无天空。",
        ],
        "d1_edits": [
            (
                "对画面左侧主翼中段及机背做清晰明显的轻度局部毁伤编辑："
                "左侧主翼上表面中段破开一处明确的不规则穿孔撕裂破口（约占单侧机翼宽度的四分之一），"
                "破口边缘金属蒙皮剧烈向上撕裂翻卷、露出深暗翼内空腔与亮银灰金属断面，周围伴清晰灰黑烧蚀擦痕；"
                "同时机背中段有一条清晰的局部破口与撕裂凹槽。左侧主翼从翼根至翼尖仍连续连接不断离，右侧主翼、机头、尾翼与起落架保持完好。"
            ),
            (
                "对画面右侧主翼外中段及机背做清晰明显的轻度局部毁伤编辑："
                "右侧主翼中段偏外侧出现清晰醒目的不规则撕裂穿孔破口与边缘向上卷曲变形（约占单翼宽度的四分之一，"
                "翻卷边缘露亮银灰金属底色、破口内部深暗并伴灰黑擦伤），邻近机背整流罩有一处明显压凹掉漆与短暗缝。"
                "右侧机翼外端仍保持连接未折断，左侧机翼、机头与尾翼保持完整连续。"
            ),
            (
                "对飞机前机身靠近座舱后方及一侧翼根做清晰明显的轻度局部毁伤编辑："
                "前机身背部靠近座舱后缘出现一处清晰明显的局部破洞凹陷（蒙皮撕裂翻边露亮银灰底漆与深暗破口凹槽、周边有灰黑烧蚀痕），"
                "相邻一侧翼根上表面有一道清晰的撕裂刮擦与局部蒙皮翘起，座舱盖一角出现明显裂纹。"
                "整机双翼、机鼻、尾翼与起落架主体结构保持完整连续。"
            ),
            (
                "对飞机一侧水平尾翼外段及后机背做清晰明显的轻度局部毁伤编辑："
                "一侧水平尾翼外缘出现清晰明显的局部崩缺与撕裂折皱（约占单侧平尾三分之一面积，断茬露亮银灰金属底色与深暗裂缝、伴灰黑擦痕），"
                "相邻后机身背部有一处清晰压凹与剥漆露底。双主翼、垂尾、前机身与起落架完全完好连续。"
            ),
        ],
        "d2_edits": [
            (
                "对画面左侧主翼及中段机背做重度结构编辑："
                "左侧外翼大段折断离位，原位清楚缺失，翼根留有剧烈卷曲断口并露出方向一致的断裂翼肋与深黑内腔；"
                "同时中段机背大面积塌陷烧穿露内部骨架与明显灰黑烟染过渡；一块与缺失段外形涂装吻合的残翼斜靠在停机坪地面，贴地端带紧密接触阴影。"
                "右侧机翼、机头与尾翼仍可辨认。"
            ),
            (
                "对飞机中段机身及双侧翼根做重度结构编辑："
                "机身中段顶面连同翼根连接区大面积塌陷贯通烧穿，外层蒙皮剧烈撕裂卷曲、内部清楚露出成排断裂机身隔框与深黑大空腔，"
                "破损周边呈不均匀灰黑烧蚀烟染向原漆过渡，机旁停机坪散落少数对应涂装的撕裂残片并带紧密接触阴影。机鼻、外翼与尾翼轮廓仍可辨认。"
            ),
            (
                "对飞机尾段及后机身做重度结构编辑："
                "后机身在尾翼前方彻底折断塌落，尾段连同垂尾与平尾歪斜砸落在停机坪地面，断口薄壳卷曲露内部纵梁与深黑内腔，"
                "触地处有紧密接触阴影与少量碎片，前机身与双主翼仍可清楚辨认。"
            ),
            (
                "对画面右侧外翼及前机身一侧做重度结构编辑："
                "右侧外翼在中段彻底折断下垂并连同残段斜搭地面，断口剧烈扭曲露断肋与深黑空腔，地面对应残件带紧密接触阴影；"
                "相邻右侧机身蒙皮大块撕裂焦黑塌陷。左侧主翼、机头与垂尾仍可辨认。"
            ),
        ],
    },
    "helicopter": {
        "cn": "直升机",
        "variants": [
            "一架白蓝双色涂装民用单发直升机，四片深炭黑色主旋翼笔直展开，带尾桨与滑橇起落架。",
            "一架红白双色涂装救援型双发直升机，四片深黑色主旋翼展开，弧形驾驶舱风挡玻璃清晰。",
            "一架浅灰与深蓝双色通用直升机，四片深炭黑主旋翼，细长尾梁与水平安定面清晰。",
            "一架军灰哑光涂装多用途中型运输直升机，四片深黑色主旋翼，轮式起落架平稳停放。",
            "一架明黄与黑色双色涂装搜救直升机，四片深黑主旋翼笔直完整，停放在停机位。",
        ],
        "backgrounds": [
            "开阔的浅灰色混凝土通用机场停机坪，表面有自然分块接缝与白色十字停机标线，无天空。",
            "民用机场水泥停机坪，地面带清晰伸缩缝与白色引导标线，四周宽阔平整，无天空。",
            "滨海机场水泥停机坪，表面有轻微自然使用痕迹与伸缩缝，远角带一角绿草坪，无天空。",
        ],
        "d1_edits": [
            (
                "仅对直升机前景一侧的单片主旋翼末端及机舱顶部一处做清晰克制的轻度局部毁伤编辑："
                "仅该单片深色主旋翼外端约四分之一处发生明确向上折弯并单侧边缘撕裂缺口，受光折面露出鲜明亮银灰复合材料底层并紧贴深暗折缝，"
                "桨根仍牢固连接于桨毂；同时机舱顶部中后部破开一处清晰的局部凹陷破口（带银灰翻卷边、深暗内部与灰黑擦痕）。"
                "其余三片主旋翼必须保持完全笔直、完整、无焦黑无缺损，尾梁、尾桨、驾驶舱与起落架完全完好。"
            ),
            (
                "仅对直升机前部驾驶舱风挡及机头上方做清晰克制的轻度局部毁伤编辑："
                "驾驶舱正面一侧一块大风挡玻璃明显碎空成黑洞、周围窗框轻度变形，机头上方蒙皮出现清晰的凹陷撕裂破口（带亮银灰金属翻边、"
                "深暗裂槽与局部灰黑擦痕），相邻舱门上方有一道清晰短刮擦露底漆。"
                "全部四片主旋翼保持完全笔直完整无损，尾梁、尾桨与起落架保持完整连续。"
            ),
            (
                "仅对直升机尾梁中段一侧及后机背做清晰克制的轻度局部毁伤编辑："
                "尾梁中段上侧蒙皮破开一处清晰的局部压凹与撕裂破口（翻边露亮银灰金属底色、紧贴深暗破口凹槽与灰黑擦痕），"
                "尾梁整体轴线保持连续笔直未折断；相邻后机背有一处清晰凹痕掉漆。"
                "全部四片主旋翼、驾驶舱主体、尾桨与起落架保持完全完好。"
            ),
        ],
        "d2_edits": [
            (
                "对直升机主旋翼及机舱主体做重度结构编辑："
                "一片主旋翼从近桨毂处大段折断离位，对应长度的深黑色断裂桨叶斜落在机旁地面并带紧密接触阴影；"
                "同时机舱顶部与前驾驶舱大面积塌陷贯通烧穿，外层蒙皮剧烈卷曲、露出内部断裂隔框与深黑大空腔，周边有灰黑烧蚀烟染过渡。"
                "其余旋翼、尾梁与直升机轮廓仍可辨认。"
            ),
            (
                "对直升机尾梁及后机身做重度结构编辑："
                "尾梁在中后段彻底折断并连同尾桨一起塌落斜靠在停机坪地面，断口蒙皮卷曲露内部纵梁与深暗空腔，落地尾段带紧密接触阴影；"
                "相邻后机身大面积塌陷撕裂并伴灰黑烧蚀过渡。前机舱、旋翼毂与起落架仍可辨认。"
            ),
            (
                "对直升机中前舱与起落架做重度结构编辑："
                "机舱顶盖与一侧舱体大面积塌陷撕裂露内部骨架与深黑空腔，前滑橇/起落架折断导致机体明显向一侧倾斜歪倒，"
                "机旁地面散落两三块对应涂装的撕裂残板并带紧密接触阴影，整体仍可辨认为直升机。"
            ),
        ],
    },
    "tower": {
        "cn": "机场塔台",
        "variants": [
            "一座白色圆柱混凝土机场空管塔台，顶部为八角形深色玻璃指挥控制室、外圈护栏和白色屋顶球形雷达罩，底部带白色方形裙房；镜头远高于塔顶向下高俯拍，画面全由地面铺满无天空。",
            "一座浅灰白色方柱现代民用机场塔台，顶部为宽大倾斜玻璃指挥层、平屋顶通信天线和护栏，底座规整；镜头远高于塔顶向下高俯拍，画面全由地面铺满无天空。",
            "一座米白与灰蓝配色机场指挥塔台，上层为环绕式玻璃观察室与金属檐口，塔身立面简洁；镜头远高于塔顶向下高俯拍，画面全由地面铺满无天空。",
            "一座浅灰色八角混凝土柱机场塔台，顶部带悬挑深蓝玻璃指挥室与白色平台栏杆；镜头远高于塔顶向下高俯拍，画面全由地面铺满无天空。",
        ],
        "backgrounds": [
            "机场核心区宽阔平整的浅灰色混凝土广场，有清晰方格伸缩缝与白色标线，画面四边全部为地面，无天空。",
            "民用机场机坪一侧开阔水泥地坪，表面有自然分块接缝与淡色车道线，四边全部为地面，无天空。",
            "机场场务区平整浅灰水泥广场，远处边缘带少量修剪草坪与平整滑行道，四边全部为地面，无天空。",
        ],
        "d1_edits": [
            (
                "对塔台顶部指挥室屋面一角及下方窗带做清晰明显的轻度局部毁伤编辑："
                "塔台屋顶边缘一角破开一处明显的混凝土崩缺与塌陷破洞（约占屋顶面积的八分之一），露出亮灰粗糙混凝土断面、金属檐口撕裂翻卷与深暗洞槽，"
                "周边带清晰灰黑烟痕；紧邻下方连续三至四扇指挥室玻璃明显碎空成黑洞、窗框歪斜变形、外圈栏杆明显折弯。"
                "整个指挥室主体保持水平端正，其余大半屋顶、雷达罩与下方塔身柱体保持完整稳固。"
            ),
            (
                "对塔台控制室一侧转角屋檐及观察窗做清晰明显的轻度局部毁伤编辑："
                "控制室一角屋檐明显撕裂崩缺并翻卷露亮银灰金属茬口，下方连续四扇玻璃窗明显碎空成深暗破洞、窗框弯曲变形，"
                "屋面边缘有一处清晰的压凹裂纹与灰黑擦痕；塔台屋顶大部、控制室主结构与塔身支撑完全保持端正连续。"
            ),
            (
                "对塔台顶部屋面中边缘及栏杆平台做清晰明显的轻度局部毁伤编辑："
                "指挥室屋顶一侧边缘破开清晰的局部洞口并露浅灰混凝土碎边与深暗缝隙，下方一段外圈金属护栏明显撞弯断裂，"
                "相邻两三扇观察窗玻璃碎裂发黑；其余屋顶、主体控制室框架与塔身立面保持完全完好。"
            ),
        ],
        "d2_edits": [
            (
                "对塔台顶部指挥室一侧屋面及上层窗带做重度结构编辑："
                "近半侧屋顶连同上层窗带大面积向内坍塌缺失，塌落边缘清晰露出扭曲断裂的钢梁架、破碎混凝土断面与深黑内部大空腔，"
                "周边呈明显灰黑烟染过渡；下方裙房屋顶及地面散落多块对应混凝土和金属落料并带紧密接触阴影。下层塔身立面仍完整可辨认。"
            ),
            (
                "对塔台上层控制室结构做重度结构编辑："
                "控制室半侧承重结构坍塌下垂，大面积玻璃窗带与屋面彻底碎裂缺失，露出断裂楼板、倾斜钢架与深暗空腔，"
                "塔基周边地面落有对应瓦砾残块与紧密接触阴影；塔身柱体仍可辨认。"
            ),
        ],
    },
    "building_hangar": {
        "cn": "机库与厂房建筑",
        "variants": [
            "一座蓝绿色波纹金属板大型单层机场机库，浅灰人字坡金属屋顶带规则矩形白色天窗，正面滑动机库门整齐完整。",
            "一座红褐色波纹钢墙面、浅灰色斜坡金属屋顶的港口工业仓储厂房，长方形体量规整，高窗排列整齐。",
            "一座浅灰蓝色彩钢板拱形屋顶机场机库，结构规整清爽，周围为平整混凝土场坪。",
            "一座米黄色墙体、灰蓝人字坡金属屋面的码头维修厂房，屋脊笔直、建筑轮廓简洁清晰。",
            "一座深灰色工业仓储厂房，浅橙褐色波纹钢人字屋顶带白色天窗，四周墙体规整。",
        ],
        "backgrounds": [
            "平整宽阔的浅灰色混凝土机场机坪硬化场地，地面有清晰分块接缝与白色标线，四边全部为地面，无天空无其他破损建筑干扰。",
            "开阔的港口工业区水泥硬化场地，地面整洁有淡淡车辙与标线，四周留白充足，四边全部为地面，无天空。",
            "机场机库区平整水泥场坪，边缘隐约可见整洁草地与平滑车道，四边全部为地面，无天空。",
        ],
        "d1_edits": [
            (
                "对建筑屋顶一侧坡面做清晰明显的轻度局部毁伤编辑："
                "屋顶靠一侧坡面破开一个清晰醒目的不规则锯齿状破洞（约占整面屋顶面积的10%至14%），"
                "破洞边缘波纹钢板剧烈撕裂向上翻卷、露出亮银灰金属底色与深黑内部阴影及一两根局部檩条，破洞周边伴清晰灰黑烧蚀擦痕；"
                "相邻屋脊处有明显压凹褶皱。其余约85%的屋面瓦楞板、屋脊线、四周墙体、大门与主体框架保持完全完整连续。"
            ),
            (
                "对厂房屋顶靠檐口一侧及上墙角部做清晰明显的轻度局部毁伤编辑："
                "屋面靠檐口处破开一处明显的局部塌陷破洞（占屋顶约10%至12%，彩钢板撕裂翻卷露亮灰金属茬口与深暗破口内部，带清晰灰黑烟痕），"
                "紧邻墙面上缘局部压凹撕裂掉漆露灰底；建筑绝大部分屋顶、主体承重钢架、四周墙体与门窗保持完整连续。"
            ),
            (
                "对机库/厂房一侧山墙上角及屋顶边缘做清晰明显的轻度局部毁伤编辑："
                "一侧屋脊端头与檐口交界处破开清晰不规则局部洞口（约占屋面10%面积，金属板撕裂翘起露亮灰金属与深暗洞腔、伴灰黑擦伤），"
                "建筑其余主体屋面、承重柱网、墙体与大门保持完整稳固。"
            ),
        ],
        "d2_edits": [
            (
                "对建筑屋顶中段及一侧承重墙做重度结构编辑："
                "屋顶大面积（超过三分之一）向内剧烈塌陷穿孔，大片波纹金属板扭曲撕裂坠入室内，清楚露出成排扭曲断裂的钢桁架与大面积深黑建筑内腔，"
                "相邻一侧上墙体明显坍塌缺损，周边呈明显灰黑烟染过渡，室内与墙脚堆有对应金属板瓦砾与紧密接触阴影。其余墙体与厂房轮廓仍可辨认。"
            ),
            (
                "对厂房半侧屋面与山墙做重度结构编辑："
                "建筑一端近半侧屋顶连同檐口梁架彻底坍塌下坠，山墙上段断裂缺失、露出室内深黑大空腔与歪斜钢梁，"
                "大量塌落彩钢板与碎料堆叠在破口下方并投下紧密阴影，另一半建筑墙体与屋面仍可辨认。"
            ),
        ],
    },
    "vessel": {
        "cn": "港口船只",
        "variants": [
            "一艘红黑船体配白色上层驾驶台的港口工作拖船，甲板缆桩与护栏整洁，停泊在深蓝绿色港口水域。",
            "一艘白灰涂装中型沿海工作艇，流线型船艏与深色驾驶舱玻璃清晰，停泊在蓝绿色港池水面。",
            "一艘深绿与锈红船壳的平底内河货运驳船，长方形货舱盖完整整齐，停泊在港口平静水面。",
            "一艘白色船体带深蓝饰条的港口巡逻/交通艇，甲板与驾驶舱线条利落，停泊在蓝绿色港池水面。",
            "一艘灰蓝色中型沿海渔船/引航艇，白色驾驶室与后甲板清晰，停泊在平静深青色港池水面。",
        ],
        "backgrounds": [
            "平静的深蓝绿色港池水面，表面有细腻柔和自然微浪纹，画面四边完全被水面铺满（远角可带一角浅灰混凝土码头边），无天空无地平线。",
            "开阔的近岸蓝绿色平静海水，自然日光在水面呈柔和漫反射无刺眼耀斑，船体四周水面宽阔，四边全部为水面，无天空无地平线。",
            "民用港口内港平静深青色水域，一侧留出简洁的浅灰混凝土顺岸码头边缘，无天空无地平线。",
        ],
        "d1_edits": [
            (
                "对船艏一侧舷墙及相邻前甲板做清晰明显的轻度局部毁伤编辑："
                "该侧船舷钢板出现一处清晰醒目的剧烈向内撞凹与不规则撕裂破口（破口边缘船漆撕裂卷边、露出亮银灰金属内壁与深暗破口内部，"
                "周边伴清晰灰黑烧蚀擦痕，相邻一段甲板护栏明显撞弯折皱），同时驾驶台侧面两扇舷窗玻璃明显碎裂发黑。"
                "全船吃水水线平稳端正，船体大轮廓、上层驾驶台主体与其余大半甲板保持完整连续。"
            ),
            (
                "对船舯一侧船舷与驾驶舱角部做清晰明显的轻度局部毁伤编辑："
                "驾驶舱前侧两块大挡风玻璃明显碎空成深黑破洞、上方顶棚边角撕裂凹陷并带灰黑烟痕，"
                "相邻一侧船舷中段出现清晰明显的撞凹撕裂破口（边缘亮灰金属翻卷、内部深暗并伴大片擦伤掉漆）；"
                "全船水线平稳，船艏、船艉与主船体结构保持完整连续。"
            ),
            (
                "对船体中后段甲板/货舱盖一角做清晰明显的轻度局部毁伤编辑："
                "甲板或货舱盖一角破开一处清晰的不规则撕裂凹陷破口（约占单块舱盖面积的五分之一，钢板翻卷露亮银灰金属茬口与深暗破口内部，"
                "周边带明显灰黑擦伤），紧邻船舷护栏弯折一小段；船体主壳、驾驶台与水线保持完全端正连续。"
            ),
        ],
        "d2_edits": [
            (
                "对船体中前段及上层建筑做重度结构编辑："
                "船体前中段大面积塌陷撕裂贯通破损，船壳钢板剧烈卷曲缺失、露出内部断裂船体肋骨与深黑舱室大空腔，"
                "上层驾驶台明显倾斜坍塌、半侧结构碎裂，破口周边呈明显灰黑烧蚀烟染过渡，船体因重损呈现轻微侧倾姿态。船艉与船只类别仍可辨认。"
            ),
            (
                "对船体中后段及舱口做重度结构编辑："
                "中后段甲板与舱口大块结构彻底坍塌破穿，外层船壳剧烈撕裂卷曲、露出内部成排船肋与深黑大船舱空腔，"
                "一侧船舷大段缺损并导致船体明显倾斜下沉，断面周边带明显灰黑烧蚀过渡，船艏轮廓仍可辨认。"
            ),
        ],
    },
    "crane": {
        "cn": "港口吊装车",
        "variants": [
            "一辆黄黑双色涂装港口轮式移动汽车吊车，底盘支腿稳固展开，粗壮的黄色金属箱形伸缩吊臂斜置于车体上方，停放在开阔码头混凝土面。",
            "一辆橙白双色涂装港口轮胎式重型起重吊装车，带有旋转上车驾驶室、尾部配重块与长条橙色金属伸缩吊臂，停放在宽阔港口混凝土坪。",
            "一辆蓝黄双色涂装港口移动式起重吊车，多轴轮式底盘清晰，粗壮金属伸缩吊臂收放于车顶，停放在码头混凝土面。",
            "一辆红白双色涂装港口全地面轮式起重机，驾驶室与长吊臂轮廓清晰，停放在开阔水泥作业坪。",
        ],
        "backgrounds": [
            "开阔的港口浅灰色混凝土码头作业坪，表面有自然分块伸缩缝与白色安全标线，画面四边完全为混凝土坪与一角深蓝港池水面，无天空无地平线。",
            "现代民用港口宽阔水泥堆场通道，地面平整带清晰标线，周边留白充足，四边全部为地面，无天空。",
            "海港货运码头平整浅灰水泥岸壁，地面带淡淡车辙与黄白标线，四边全部为地面，无天空。",
        ],
        "d1_edits": [
            (
                "对吊装车金属伸缩吊臂中段及上车侧面护罩做清晰明显的轻度局部毁伤编辑："
                "金属伸缩吊臂中段上表面出现一处清晰醒目的局部压瘪凹陷与钢板撕裂破口（破口约占吊臂宽度的三分之一，金属边缘向外翻卷露亮银灰金属断面、"
                "内部呈深暗凹槽并伴清晰灰黑烧蚀擦痕），同时上车侧后部发动机护罩明显撞凹破洞并大片掉漆露亮灰底漆。"
                "吊臂整体仍从根部至臂头连续伸展未折断落地，底盘、轮胎、支腿与驾驶室保持完整稳固。"
            ),
            (
                "对吊装车旋转上车驾驶室后侧及吊臂根部做清晰明显的轻度局部毁伤编辑："
                "上车侧后部金属护板明显撞瘪撕裂出一处清晰破洞（边缘金属卷曲露亮灰底色、内部深暗并带灰黑烟痕），"
                "驾驶室侧窗玻璃明显碎裂发黑，吊臂根部侧面有一道清晰的撕裂凹槽与明显掉漆；吊臂全长、车体主架与轮轴保持完整连续。"
            ),
        ],
        "d2_edits": [
            (
                "对吊装车伸缩吊臂及转台做重度结构编辑："
                "伸缩吊臂在中段彻底折断并大段歪斜折落砸在车体一侧的码头混凝土面上（明显偏离原车体轴线），"
                "原位断口钢板剧烈卷曲露内部箱梁肋板与深暗空腔，砸落臂段与原吊臂颜色宽度完全一致，触地端带紧密接触阴影和地面擦痕；"
                "转台部位严重扭曲撕裂并带灰黑烧蚀烟染。车体底盘与轮胎仍可辨认。"
            ),
            (
                "对吊装车上车主体与吊臂根部做重度结构编辑："
                "上车驾驶室与转台根部发生严重结构撕裂塌陷，侧护板大块撕裂脱落露变形机件与黑洞内腔，吊臂根部彻底折断向车侧倾倒触地，"
                "车旁码头地面散落几块对应涂装的撕裂护板并带紧密接触阴影。底盘与轮胎仍可辨认。"
            ),
        ],
    },
    "vehicle": {
        "cn": "港口与机场车辆",
        "variants": [
            "一辆白色带浅灰货厢的港口中型厢式货运卡车，车头驾驶室与矩形车厢规整，停放在混凝土码头坪。",
            "一辆深蓝色民用四门皮卡车，前引擎盖与后货斗线条清晰，停放在机场/港口水泥停车位。",
            "一辆红白双色涂装机场/港口消防应急救援卡车，车顶装备箱整齐，停放在平整混凝土场坪。",
            "一辆银灰色民用SUV越野车，车身轮廓利落，停放在带白色停车线的浅灰水泥地面。",
            "一辆黄色工程牵引平板车/机场地勤保障车，前驾驶室与后部平台清晰，停放在水泥作业坪。",
        ],
        "backgrounds": [
            "平整宽阔的浅灰色混凝土港口作业坪，带清晰白色停车标线与伸缩缝，四边全部为地面，无天空。",
            "民用机场地勤区浅灰水泥停放区，地面有自然砖缝与黄白标线，周边留白充足，无天空。",
            "开阔的港口码头沥青与混凝土交界道路，标线清晰无杂乱遮挡，四边全部为地面，无天空。",
        ],
        "d1_edits": [
            (
                "对车辆前部引擎盖/车头一角及前风挡做清晰明显的轻度局部毁伤编辑："
                "车头一侧引擎盖与翼子板明显向内撞凹撕裂出清晰破口（金属板翻卷露亮银灰底色、内部呈深暗凹缝并伴清晰灰黑擦伤），"
                "前挡风玻璃一侧明显碎裂发黑，前保险杠局部歪斜；车辆主体车厢、车顶、其余车身与四个车轮保持完整稳固不塌陷。"
            ),
            (
                "对车辆车顶/货厢一侧边缘做清晰明显的轻度局部毁伤编辑："
                "车厢或车顶靠一侧边缘破开一处清晰的局部凹陷撕裂破口（占顶面约六分之一，金属皮翻卷露亮灰断面与深暗破口内部、周边有灰黑擦痕），"
                "相邻侧车门有一道清晰刮擦压凹；整车轮廓、车头驾驶室与轮轴保持完整正常。"
            ),
        ],
        "d2_edits": [
            (
                "对车辆驾驶室与车厢主体做重度结构编辑："
                "车辆中前部车顶与驾驶室大面积剧烈塌陷压扁烧穿，车壳钢板扭曲撕裂、露出内部焦黑变形框架与深黑空腔，"
                "车门或车厢侧板大块脱落斜落在车旁地面并带紧密接触阴影，前轮歪斜爆裂，周边呈灰黑烧蚀过渡。车辆基本轮廓仍可辨认。"
            ),
            (
                "对车辆货厢与后车身做重度结构编辑："
                "后部车厢或货斗大面积坍塌撕裂解体，金属厢板卷曲缺失露内部断裂骨架与深黑空腔，车旁地面散落对应颜色的碎裂车板与紧密阴影，"
                "车体向一侧明显倾斜；车头轮廓仍可辨认。"
            ),
        ],
    },
    "runway": {
        "cn": "机场跑道道面",
        "variants": [
            "一段宽阔笔直的深灰色沥青机场起降跑道全宽区段，中央带清晰白色虚线中线与两侧白色边线，道面平整连续，跑道两侧为开阔修剪绿草地。",
            "一段浅灰色混凝土分块铺装的机场主跑道全宽区段，纵横伸缩缝与白色跑道中线、边线清晰整齐，两侧为平整浅绿草坪道肩。",
            "一段深灰沥青机场联络滑行道与跑道全宽区段，中央带醒目黄色中线与两侧标线，路面平整无损，两侧为开阔绿草地。",
        ],
        "backgrounds": [
            "机场跑道两侧连绵平整的修剪绿草地与浅灰道肩，画面四边完全由跑道铺面与两侧草坪填满，绝无天空与地平线。",
            "开阔机场飞行区绿色草坪与平整水泥道肩，道面全宽居中贯穿画面，四边全部为地面，无天空。",
        ],
        "d1_edits": [
            (
                "对跑道区段中段偏一侧路面做清晰明显的轻度局部毁伤编辑："
                "跑道宽阔铺面的局部位置出现一至两处清晰可见的浅表层剥落小坑（每处坑径很小、总受损面积仅占整段跑道可见面积的极小比例），"
                "坑边露出亮浅灰破碎水泥/沥青崩边与深暗浅坑影，并从坑缘向外延伸出几条清晰变细的深色分支裂缝，少量碎碴散在坑边；"
                "跑道绝大部分（超过95%）铺面与白色/黄色标线依然保持平整连续，跑道全宽轮廓完整。"
            ),
            (
                "对跑道区段板边与中线旁局部做清晰明显的轻度局部毁伤编辑："
                "中线旁局部路面出现一处清晰的混凝土板角破损浅坑与浅层剥落露骨料，带清晰亮灰崩边、深暗细分支裂缝和少量灰黑擦痕，"
                "标线仅在局部轻微磨损；其余大片跑道铺面完全平整连续。"
            ),
        ],
        "d2_edits": [
            (
                "对同一跑道全宽区段做重度结构毁伤编辑："
                "跑道中段出现三至四处尺度不同、间距不规则的深大弹坑与横向断裂破口（主破口宽度显著，坑壁陡峭并露出深暗土基与粗灰碎石基层），"
                "主破口周围混凝土/沥青板块明显向上翻起错台，粗分支裂缝沿板缝剧烈延伸，白色/黄色跑道标线在深坑缺失处彻底中断错位，"
                "大量破碎道面块集中在破口边缘并带紧密接触阴影，外围保留部分原始跑道边界以供辨认跑道形态。"
            ),
            (
                "对跑道全宽区段做重度横向断沟与大坑编辑："
                "跑道中部被一条明显的宽大不规则坍塌断沟与两个相邻深坑截断，坑底深暗露碎石基层、边缘板块翘起塌陷形成强烈高差阴影，"
                "跑道中线与边线在破损处完全断裂，破口周边堆积破碎沥青/混凝土块与灰黑焦痕，两侧草坪边缘仍可清晰辨认出跑道结构。"
            ),
        ],
    },
}


def stamp() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def sha1_short(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def atomic_write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _balanced_cycle(pool: list[Any], n: int, rng: random.Random) -> list[Any]:
    out: list[Any] = []
    while len(out) < n:
        chunk = list(pool)
        rng.shuffle(chunk)
        out.extend(chunk)
    return out[:n]


def build_requests(
    groups_per_cat: int,
    seed: int,
    categories: list[str] | None,
    width: int,
    height: int,
    output_resolution: int,
    steps: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    cats = categories or list(CATEGORY_SPECS.keys())
    params_sig = f"w{width}_h{height}_r{output_resolution}_s{steps}_v3"

    rows: list[dict[str, Any]] = []
    cov: dict[str, Any] = {}

    for cat in cats:
        spec = CATEGORY_SPECS[cat]
        n = groups_per_cat

        # Variant sequence: for fixed_wing enforce exact 60% fighter / 40% civil!
        if cat == "fixed_wing":
            n_fighter = round(n * 0.60)
            n_civil = n - n_fighter
            f_idxs = _balanced_cycle(list(range(len(FIXED_WING_FIGHTER_VARIANTS))), n_fighter, rng)
            c_idxs = _balanced_cycle(
                list(range(len(FIXED_WING_FIGHTER_VARIANTS), len(spec["variants"]))), n_civil, rng
            )
            var_seq = f_idxs + c_idxs
            rng.shuffle(var_seq)
        else:
            var_seq = _balanced_cycle(list(range(len(spec["variants"]))), n, rng)

        bg_seq = _balanced_cycle(list(range(len(spec["backgrounds"]))), n, rng)
        light_seq = _balanced_cycle(list(range(len(LIGHTINGS))), n, rng)

        # Pitch sequence: runway favors nadir + high_oblique; others balance all 3 pitches!
        if cat == "runway":
            pitch_pool = ["nadir", "high_oblique"]
            ori_pool = [("horiz_right", ORIENTATIONS[0][1]), ("diag_ur", ORIENTATIONS[4][1]), ("diag_ul", ORIENTATIONS[5][1])]
            scale_pool = ["high_far", "midrange_30m", "midrange_30m"]
        else:
            pitch_pool = ["nadir", "high_oblique", "oblique_58"]
            ori_pool = ORIENTATIONS
            scale_pool = ["high_far", "midrange_30m", "midrange_30m", "near_10m"]

        pitch_seq = _balanced_cycle(pitch_pool, n, rng)
        ori_seq = _balanced_cycle(ori_pool, n, rng)
        scale_seq = _balanced_cycle(scale_pool, n, rng)
        d1_seq = _balanced_cycle(list(range(len(spec["d1_edits"]))), n, rng)
        d2_seq = _balanced_cycle(list(range(len(spec["d2_edits"]))), n, rng)

        cat_cov = {
            "groups": n,
            "pitches": dict(Counter(pitch_seq)),
            "scales": dict(Counter(scale_seq)),
            "orientations": dict(Counter(o[0] for o in ori_seq)),
        }
        if cat == "fixed_wing":
            n_f = sum(1 for vi in var_seq if vi < len(FIXED_WING_FIGHTER_VARIANTS))
            cat_cov["fighter_groups"] = n_f
            cat_cov["civil_groups"] = n - n_f
        cov[cat] = cat_cov

        for g in range(n):
            var_idx = var_seq[g]
            bg_idx = bg_seq[g]
            light_idx = light_seq[g]
            pitch_key = pitch_seq[g]
            ori_key, ori_desc = ori_seq[g]
            scale_key = scale_seq[g]
            d1_idx = d1_seq[g]
            d2_idx = d2_seq[g]

            gid = f"d1v3_{cat}_g{g + 1:02d}"
            d0_id = f"{gid}_D0"
            d0_prompt = (
                f"{COMMON_STYLE}"
                f"{PITCH_SPECS[pitch_key]}"
                f"{SCALES[scale_key]}"
                f"{ori_desc}"
                f"{LIGHTINGS[light_idx]}"
                f"画面中央的主体目标为：{spec['variants'][var_idx]}"
                f"目标完全完好无损，所有结构部件齐全连续，无任何破损、凹陷、裂纹、缺件或异常焦痕。"
                f"周边环境为：{spec['backgrounds'][bg_idx]}"
            )
            d0_sha1 = sha1_short(d0_prompt)
            base_seed = rng.randint(100000, 99999999)
            vtag = spec["variant_tags"][var_idx] if "variant_tags" in spec else f"v{var_idx}"

            rows.append(
                {
                    "id": d0_id,
                    "group_id": gid,
                    "category": cat,
                    "category_cn": spec["cn"],
                    "variant_idx": var_idx,
                    "variant_tag": vtag,
                    "bg_idx": bg_idx,
                    "light_idx": light_idx,
                    "pitch": pitch_key,
                    "orientation": ori_key,
                    "scale": scale_key,
                    "grade": "D0",
                    "mode": "text_to_image",
                    "reference_id": None,
                    "seed": base_seed,
                    "file": f"images/{cat}/{d0_id}.png",
                    "prompt": d0_prompt,
                    "prompt_sha1": d0_sha1,
                    "ref_prompt_sha1": None,
                    "params_sig": params_sig,
                    "status": "pending",
                }
            )

            for grade, edit_body, guard, tpl_idx, seed_off in (
                ("D1", spec["d1_edits"][d1_idx], D1_GUARD, d1_idx, 101),
                ("D2", spec["d2_edits"][d2_idx], D2_GUARD, d2_idx, 202),
            ):
                rid = f"{gid}_{grade}"
                edit_prompt = f"{SHARED_EDIT_LOCK}{edit_body}{guard}"
                rows.append(
                    {
                        "id": rid,
                        "group_id": gid,
                        "category": cat,
                        "category_cn": spec["cn"],
                        "variant_idx": var_idx,
                        "variant_tag": vtag,
                        "bg_idx": bg_idx,
                        "light_idx": light_idx,
                        "pitch": pitch_key,
                        "orientation": ori_key,
                        "scale": scale_key,
                        "damage_template_idx": tpl_idx,
                        "grade": grade,
                        "mode": "reference_edit",
                        "reference_id": d0_id,
                        "seed": base_seed + seed_off,
                        "file": f"images/{cat}/{rid}.png",
                        "prompt": edit_prompt,
                        "prompt_sha1": sha1_short(edit_prompt),
                        "ref_prompt_sha1": d0_sha1,
                        "params_sig": params_sig,
                        "status": "pending",
                    }
                )

    # Interleave across categories by group index so early progress covers all 8 classes!
    by_gid: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_gid.setdefault(r["group_id"], []).append(r)
    ordered: list[dict[str, Any]] = []
    for g in range(groups_per_cat):
        for cat in cats:
            ordered.extend(by_gid[f"d1v3_{cat}_g{g + 1:02d}"])
    return ordered, cov


def stitch_triplet_sheets(out_dir: Path, rows: list[dict[str, Any]], max_sheets: int = 0) -> list[Path]:
    from PIL import Image, ImageDraw

    groups: dict[str, dict[str, dict[str, Any]]] = {}
    order: list[str] = []
    for r in rows:
        if r.get("status") != "complete":
            continue
        gid = r["group_id"]
        if gid not in groups:
            order.append(gid)
            groups[gid] = {}
        groups[gid][r["grade"]] = r

    saved: list[Path] = []
    per_sheet = 8
    tile_w, tile_h, hdr_h, pad = 420, 240, 26, 10
    for s_idx in range(0, len(order), per_sheet):
        if max_sheets and len(saved) >= max_sheets:
            break
        chunk = order[s_idx : s_idx + per_sheet]
        W = 3 * tile_w + 4 * pad
        H = len(chunk) * (tile_h + hdr_h + pad) + pad
        canvas = Image.new("RGB", (W, H), (22, 24, 28))
        draw = ImageDraw.Draw(canvas)
        for r_i, gid in enumerate(chunk):
            y0 = pad + r_i * (tile_h + hdr_h + pad)
            gdict = groups[gid]
            sample = next(iter(gdict.values()))
            lbl = f"{gid} | {sample['variant_tag']} | {sample['pitch']} | {sample['orientation']} | {sample['scale']}"
            draw.text((pad, y0 + 5), lbl, fill=(235, 238, 244))
            for c_i, grade in enumerate(("D0", "D1", "D2")):
                rec = gdict.get(grade)
                if not rec:
                    continue
                x0 = pad + c_i * (tile_w + pad)
                im = Image.open(out_dir / rec["file"]).convert("RGB").resize((tile_w, tile_h))
                canvas.paste(im, (x0, y0 + hdr_h))
                col = {"D0": (34, 139, 34), "D1": (210, 140, 0), "D2": (195, 45, 45)}[grade]
                draw.rectangle([x0 + 6, y0 + hdr_h + 6, x0 + 54, y0 + hdr_h + 28], fill=col)
                draw.text((x0 + 16, y0 + hdr_h + 11), grade, fill=(255, 255, 255))
        p = out_dir / f"triplet_sheet_{s_idx // per_sheet + 1:02d}.jpg"
        canvas.save(p, quality=90)
        saved.append(p)
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--groups-per-cat", type=int, default=20)
    ap.add_argument("--categories", type=str, default="")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--output-resolution", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=202612223)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
    rows, cov = build_requests(
        args.groups_per_cat, args.seed, cats, args.width, args.height, args.output_resolution, args.steps
    )
    # Sanity check: ensure no '无人机' hallucination trigger anywhere
    bad_prompts = [r["id"] for r in rows if "无人机" in r["prompt"]]
    assert not bad_prompts, f"Hallucination trigger found in {bad_prompts[:5]}"

    for cat in (cats or list(CATEGORY_SPECS.keys())):
        (out_dir / "images" / cat).mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "generation_requests.json", rows)
    atomic_write_json(out_dir / "coverage_stats.json", cov)
    print(f"D1_V3_PLAN groups={len(rows)//3} total_images={len(rows)}", flush=True)
    print("COVERAGE_STATS", json.dumps(cov, ensure_ascii=False), flush=True)
    if args.dry_run:
        return

    manifest_path = out_dir / "manifest.json"
    existing: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file() and not args.overwrite:
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing = {r["id"]: r for r in prev.get("records", [])}

    valid_d0: set[str] = set()
    for r in rows:
        if r["grade"] != "D0":
            continue
        old = existing.get(r["id"])
        if old and (out_dir / r["file"]).is_file() and old.get("status") == "complete" and old.get("prompt_sha1") == r["prompt_sha1"] and old.get("params_sig") == r["params_sig"]:
            r.update(old)
            valid_d0.add(r["group_id"])
    for r in rows:
        if r["grade"] == "D0" or r["group_id"] not in valid_d0:
            continue
        old = existing.get(r["id"])
        if old and (out_dir / r["file"]).is_file() and old.get("status") == "complete" and old.get("prompt_sha1") == r["prompt_sha1"] and old.get("ref_prompt_sha1") == r["ref_prompt_sha1"] and old.get("params_sig") == r["params_sig"]:
            r.update(old)

    completed_init = sum(1 for r in rows if r["status"] == "complete")
    print(f"D1_V3_RESUME already_complete={completed_init}/{len(rows)}", flush=True)
    if completed_init < len(rows):
        import torch
        from PIL import Image
        from diffusers import QwenImage21Pipeline
        from transformers import Qwen3VLForConditionalGeneration

        t_load = time.time()
        model_dir = Path(args.model_dir)
        encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            model_dir / "text_encoder", dtype=torch.bfloat16, local_files_only=True, use_kernels=False, attn_implementation="sdpa"
        )
        pipe = QwenImage21Pipeline.from_pretrained(model_dir, text_encoder=encoder, dtype=torch.bfloat16, local_files_only=True)
        pipe.to("cuda")
        pipe.vae.enable_tiling()
        pipe.set_progress_bar_config(disable=True)
        print(f"QWEN_IMAGE21_READY load_s={round(time.time()-t_load,2)} mem_gb={round(torch.cuda.memory_allocated()/1e9,2)}", flush=True)

        t_run = time.time()
        for current in rows:
            if current["status"] == "complete":
                continue
            tick = time.time()
            kwargs: dict[str, Any] = {
                "prompt": current["prompt"],
                "width": args.width,
                "height": args.height,
                "output_resolution": args.output_resolution,
                "num_inference_steps": args.steps,
                "true_cfg_scale": 1,
                "generator": torch.Generator("cpu").manual_seed(int(current["seed"])),
            }
            if current["reference_id"]:
                ref = next(r for r in rows if r["id"] == current["reference_id"])
                kwargs["image"] = Image.open(out_dir / ref["file"]).convert("RGBA")

            image = pipe(**kwargs).images[0]
            image.save(out_dir / current["file"])
            elapsed = round(time.time() - tick, 2)
            current.update(
                status="complete",
                elapsed_s=elapsed,
                size=list(image.size),
                completed_at=stamp(),
                origin="local_model_generation" if current["mode"] == "text_to_image" else "local_model_reference_edit",
            )
            done_n = sum(1 for r in rows if r["status"] == "complete")
            atomic_write_json(
                manifest_path,
                {
                    "status": "complete" if done_n == len(rows) else "in_progress",
                    "batch": "d1_boundary_v3_480",
                    "completed": done_n,
                    "total": len(rows),
                    "source_ue_images": False,
                    "records": rows,
                    "updated_at": stamp(),
                },
            )
            if done_n % 24 == 0 or done_n == len(rows):
                print(
                    f"D1_V3_PROGRESS {done_n}/{len(rows)} last={current['id']} elapsed_s={elapsed} total_min={(time.time()-t_run)/60:.1f}",
                    flush=True,
                )

    sheets = stitch_triplet_sheets(out_dir, rows)
    print(f"D1_V3_SHEETS count={len(sheets)}", flush=True)
    print("D1_V3_DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"D1_V3_ERROR: {e}\n{traceback.format_exc()}", flush=True)
        raise
