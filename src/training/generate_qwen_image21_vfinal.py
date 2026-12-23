#!/usr/bin/env python3
"""Flagship Unified External Multi-Scale Damage Dataset Generator (vFinal R3 Diverse-BG, 1,050 images).

Strictly external (zero UE source images, fresh seed 202612181).
Key features:
1. Decoupled `variants` (target appearance) x `backgrounds` (6 distinct realistic aerial
   environments per category = 42 background scenes) x 6 daylight conditions, independently
   shuffled per axis -> 350/350 (100%) unique combinations across 1,050 images.
2. Preserves ALL R2/R3 joint-review fixes (Gemini + Codex gpt-6.3-astra high):
   - Elevated camera heights + explicit width & vertical-margin guards (zero border clipping)
   - Pixel-locked `edit_prompt` (zero camera rotation/zoom drift between D0/D1/D2)
   - Strict landlocked airport surfaces for hangar/runway/aircraft/tower (zero water/raised slab)
   - Cascade-invalidation resume guard (`prompt_sha1` + `ref_prompt_sha1` + `params_sig` + `seed`)
   - Unmistakable localized D1 vs clean structural-failure D2 across all 7 categories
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
DEFAULT_OUT_DIR = Path("/data/ryh2025/research-project/datasets/20261216_qwen_img21_vfinal/full_1050_divbg")

COMMON_STYLE = (
    "高空航拍实景照片，画面完全被目标顶面与周围连绵地面或水面填满，画面中不出现天空、地平线或拍摄机身。"
    "干净清爽的三维实景建模航拍质感，表面材质与漆色自然真实、边缘利落；"
    "无文字、无水印、无红框箭头、无拼图。输出完整不透明彩色照片。"
)

PITCH_SPECS = {
    "nadir": {
        "label": "正俯视",
        "desc": (
            "采用约84度至90度正上方垂直俯视角度拍摄，镜头垂直向下正对目标顶面平面，"
            "呈现标准航拍正射顶视图，几乎不露目标侧立面，无明显透视倾斜。"
        ),
    },
    "high_oblique": {
        "label": "高斜俯(65°)",
        "desc": "采用约62度至72度高俯角斜向下俯视拍摄，以目标顶面为主、同时可见少量一侧立面。",
    },
    "oblique_55": {
        "label": "高斜俯(55°)",
        "desc": "采用约54度至62度较高俯角向下俯视拍摄，机位明显高于目标顶部，以俯视顶面为主、仅带出适度侧面，绝不低机位平视。",
    },
}

ORIENTATION_VARIANTS = [
    ("horiz_right", "主体长轴呈水平横向摆放，主朝向指向画面右侧。"),
    ("horiz_left", "主体长轴呈水平横向摆放，主朝向指向画面左侧。"),
    ("vert_up", "主体长轴呈竖直纵向摆放，主朝向指向画面正上方；目标显著缩小居中，顶端与底端距画面上下边界各留出至少25%宽阔地面或水面环境，严禁靠近或裁切上下边界。"),
    ("vert_down", "主体长轴呈竖直纵向摆放，主朝向指向画面正下方；目标显著缩小居中，顶端与底端距画面上下边界各留出至少25%宽阔地面或水面环境，严禁靠近或裁切上下边界。"),
    ("diag_ur", "主体呈对角斜向摆放，主朝向指向画面右上方，目标四角距画面四边留出充足连绵周边环境，绝不裁切。"),
    ("diag_ul", "主体呈对角斜向摆放，主朝向指向画面左上方，目标四角距画面四边留出充足连绵周边环境，绝不裁切。"),
]

SCALE_SPECS = {
    "high_far": {
        "label": "高空远俯(85m)",
        "camera_desc": (
            "高空约90至130米广视野标准镜头远距航拍，无鱼眼畸变、线条笔直，机位极高、视野极其开阔，"
            "画面中央单一主目标非常小巧完整地居中，其最大尺寸仅占画面宽度的约12%至18%且不超过画面高度的32%，"
            "目标上下左右四侧均被大面积连绵真实的周边地面或水面环境完整填满（四周环境占比超过80%），严禁拉近特写或贴边裁切。"
        ),
    },
    "midrange_30m": {
        "label": "高空中距(40m)",
        "camera_desc": (
            "高空约45至65米标准镜头航拍，无广角畸变、线条笔直，机位明显抬高、视野宽广，"
            "完整主目标小巧清晰地居中，最大尺寸占画面宽度的约18%至28%、同时严格不超过画面高度的48%，"
            "目标上下左右四侧均保留非常宽阔完整的周边地面或水面环境（上下各留至少25%真实地景），绝不顶边、绝不裁切、绝不拉近。"
        ),
    },
    "midnear_20m": {
        "label": "中高俯拍(28m)",
        "camera_desc": (
            "高空约30至42米标准镜头航拍，无畸变，机位高出目标顶部很多，"
            "完整主目标居中且最大尺寸占画面宽度的约24%至34%、同时严格不超过画面高度的58%，"
            "目标上下左右四侧均保留宽裕完整的周边地面或水面环境（上下各留至少20%真实地景），绝不顶满画幅或裁切任何屋顶边角。"
        ),
    },
}

LIGHTING_VARIANTS = [
    "晴朗高角度白天日光，清晰紧凑的接地阴影，色彩通透干净。",
    "明亮多云柔和白天散射光，无过重死黑阴影，屋面、金属与水泥材质层次分明。",
    "下午偏斜暖白天日光，结构檐口与破口边缘投影立体修长，色调温和真实。",
    "清晨清亮微斜自然日光，地面明暗对比清爽利落，材质纹理锐利。",
    "沿海晴朗通透自然光，色彩还原真实，表面反光与阴影自然柔和。",
    "略带干燥秋日清透日光，表面细节清晰无过曝，阴影轮廓利落。",
]

CATEGORY_SPECS: dict[str, dict[str, Any]] = {
    "building": {
        "cn": "建筑物",
        "variants": [
            "两层浅黄色外墙配深灰色人字形坡屋顶与砖红小烟囱的欧式民居",
            "深灰色波纹金属大跨度双坡屋顶工业仓库",
            "两层浅灰米白平屋顶商业小楼，屋顶带规整女儿墙与白色条纹",
            "蓝白相间工业彩钢板两层厂房，浅灰平缓波纹屋顶带白色采光条带",
            "浅米色抹灰外墙配红褐瓦或深灰瓦双坡屋顶住宅楼，规整白框小窗",
            "单层深绿波纹顶矩形储物仓库，带规整装卸雨棚",
        ],
        "backgrounds": [
            "四周为大片浅灰混凝土港区装卸堆场、货运通道与远处零星堆放的彩色集装箱边角（纯陆地场坪）",
            "位于沿海密集小镇街区中，周围是浅灰石板/柏油街道、人行道、停放的小汽车与四周边角错落的邻屋屋顶",
            "周边为连绵起伏的绿草坡、点缀几棵深绿乔木灌木与自然弯曲的浅灰水泥小路",
            "坐落于港口工业区深灰色风化沥青场地与灰白混凝土装卸平台之间，一侧可见停车格白线与围墙",
            "四周为干燥浅褐黄土碎石空地、稀疏枯黄草丛与一条双车道灰色沥青公路",
            "位于靠海滨陆地混凝土码头广场上，建筑稳固建于宽阔浅灰混凝土地面，画面极远一角边缘略见防波堤与蓝绿港池水面",
        ],
        "D0_clean": (
            "建筑完全完好：整片坡屋顶或平屋顶板材与瓦片平整连续，屋脊、女儿墙、外墙与正常烟囱完好无损，无破洞、无缺口、无塌陷。"
        ),
        "D0_hard_neg": (
            "建筑完全完好，但带有真实航拍常见视觉干扰：屋面波纹接缝明显、屋檐与烟囱投下较深阴影、屋顶带有规整白色采光带或深色通风设备。"
            "全部屋面、屋脊与墙体均封闭连续，没有任何破洞、撕裂或塌陷。"
        ),
        "D1_list": [
            (
                "仅对屋顶主面偏一侧做一处清晰醒目的局部结构破洞（轻度毁伤D1刻度，外墙和周边保持干净）："
                "在屋顶单侧坡面或平顶内侧明显破开一个不规则破洞（约占整片屋顶面积的16%至24%），瓦片或屋面板撕裂掀翻，清楚露出下方木椽或钢檩条与深色室内空腔，"
                "其余76%至84%的屋顶、屋脊和四面外墙完整直立。"
            ),
            (
                "仅对屋顶一角向屋面内部延伸做一处清晰醒目的局部塌缺（轻度毁伤D1刻度，不可只划伤极小边缘，其余墙体屋面保持干净）："
                "从屋顶一角檐口向屋面内侧破开一块占整片屋面约16%至24%的明显不规则大缺口，破损的瓦片/钢板与局部梁架清晰可见并露室内暗腔，"
                "其余超过76%屋面与承重外墙完整连续。"
            ),
            (
                "仅对屋顶靠近长边中段向内做一处清晰局部凹陷撕裂（轻度毁伤D1刻度，建筑主体保持干净完整）："
                "屋面一侧中段破开一处占屋顶面积约17%至25%的清晰塌陷破洞，边缘铁皮或瓦片翻卷，露出局部椽条与室内暗腔，"
                "其余超过75%屋面和四面承重外墙完好连续。"
            ),
        ],
        "D2_list": [
            (
                "仅对屋顶做干净克制的大面积结构掀开（实景D2刻度，外墙和周边地面保持干净清爽、无烟熏污渍）："
                "将屋顶其中一整个坡面或中央约48%至58%的瓦片整齐剥离缺失，露出下方排列有自然破损参差感的浅木色木椽、断裂横梁与室内空间，"
                "另一侧坡屋顶、屋脊和四面外墙依然完整干净直立。"
            ),
            (
                "对屋顶做干净克制的大面积塌空缺失（实景D2刻度，外墙底框与地面保持干净清爽、无烟熏污渍）："
                "建筑屋顶中央及一侧约52%至66%的屋面板彻底缺失敞开，大范围裸露内部水泥地板、室内隔墙与局部弯折横梁，"
                "建筑四面外墙主体轮廓依然清晰直立。"
            ),
        ],
    },
    "vessel": {
        "cn": "船只",
        "variants": [
            "黑红配色钢壳渔船，甲板上有深灰舱盖、白色驾驶室和橙黄色船载吊臂",
            "蓝白船壳沿海拖网渔船，船尾开放甲板带渔网设施、白色驾驶楼与烟囱",
            "白色玻璃钢小型快艇，带双白色舷外机与简洁驾驶台",
            "白灰配色港务工作船，带矩形白色封闭驾驶舱、栏杆与后甲板",
            "白色近海小型渔船，带后甲板护栏与白色驾驶楼",
            "深灰蓝船壳港务巡逻工作船，带橙色救生设施与白色驾驶楼",
        ],
        "backgrounds": [
            "停泊在开阔清澈蓝绿色带细腻波纹的港口水面中央，四周为大片均匀海水",
            "紧靠在灰色混凝土码头岸壁或木板栈桥一侧的深蓝绿港池水域，码头边缘有系缆桩与水泥铺装",
            "停泊在靠近灰色块石防波堤与海岸乱石浅滩一侧的蓝绿色港池海面上",
            "搁浅停靠在宽阔平坦的浅褐黄色干沙滩上，远侧边缘可见湿润浅沙潮汐水线",
            "停泊在深海军蓝色略带风浪波纹的宽阔港湾水面上，远侧可见少量港口浮标与水面尾迹",
            "停放在船厂灰白色混凝土斜坡船台/干船坞水泥坪上，四周为规整水泥船台地面与系船轨",
        ],
        "D0_clean": (
            "船只完全完好：船壳、船舷、甲板、白色驾驶室、栏杆、吊臂与双舷外机全部连续完整，船体平正，无破洞、无变形、无撕裂。"
        ),
        "D0_hard_neg": (
            "船只完全完好，但甲板带有真实正常装备与阴影：甲板上整齐放置黑色绳索、绞盘、深色防滑舱盖、橙色吊臂与驾驶楼阴影，"
            "船舷有轻微海水水线痕迹。船体、甲板与驾驶室结构完全封闭完整，没有任何破口、折断或坍塌。"
        ),
        "D1_list": [
            (
                "仅对后甲板做清晰显眼的局部结构破损（轻度毁伤D1刻度，保留船体干净涂装，即使高空俯拍也能一眼看清破口）："
                "在船体后甲板中央破开一个宽大明显的深色不规则塌陷破洞（约占甲板面积的24%至32%），边缘钢板撕裂卷起并露出下方深灰舱内肋骨与空腔，"
                "船只整体平正、驾驶室与其余70%船体完好连贯。"
            ),
            (
                "仅对驾驶室顶棚做清晰显眼的局部结构破损（轻度毁伤D1刻度，保留船体干净涂装，俯拍清晰可见）："
                "白色驾驶室顶棚一侧破开一块醒目不规则大缺口（约占驾驶室顶面28%至36%），露出内部深灰舱架与参差断边，"
                "船只保持平正完整，其余大部分船身与甲板完好无损。"
            ),
            (
                "仅对前甲板与单侧船舷做清晰醒目的局部撞裂破洞（轻度毁伤D1刻度，不可只做细小边线，保留船体原有干净涂装）："
                "前甲板靠一侧船舷处明显向内撞裂破开一块宽大深色不规则缺口（占可见甲板面积约22%至30%），船舷护栏断裂并露出内部舱室肋板与灰暗空腔，"
                "船体平正未倾斜，驾驶室、对侧船舷与其余72%船体完好连续。"
            ),
        ],
        "D2_list": [
            (
                "对驾驶室与中段甲板做干净克制的较大结构破损（实景D2刻度，保持船身原有鲜明漆色与清澈水面、无烧灼发黑）："
                "驾驶室顶棚与舱壁大块塌陷掀开、中段甲板与单侧船舷出现占甲板约48%至58%的宽大撕裂凹陷破口并露出舱内钢架，"
                "船首、船尾和外船壳轮廓仍清晰保持原有涂装。"
            ),
            (
                "对整船上部结构做干净克制的严重破损变形（实景D2刻度，保持船体原有干净白/红/蓝漆色、无烟熏发黑）："
                "船体中段明显扭曲开裂、驾驶室整个顶盖掀翻缺失露内部座椅与支架、大片甲板与舷墙断裂外翻，旁边散落少量断裂木板条。"
            ),
        ],
    },
    "vehicle": {
        "cn": "车辆",
        "variants": [
            "白色封闭厢式货车",
            "深蓝色四门轿车",
            "白色双排座皮卡车，敞开后货斗轮廓清晰",
            "黄色大型工程自卸卡车，宽大黄色货斗与黑色粗轮胎",
            "深蓝色城市SUV汽车，车顶与前后窗轮廓规整",
            "橙黄色小型厢式轻卡，驾驶室与货厢轮廓清晰",
        ],
        "backgrounds": [
            "停在宽阔浅灰色水泥港口堆场空地上，远侧边缘可见整齐码放的红蓝彩色集装箱与工业仓库墙边（全陆地混凝土场坪，无水面桥梁）",
            "停在大片灰色水泥停车场白色停车格内，周围宽阔路面远端零星停放着几辆其他颜色小汽车",
            "停在沿海小镇浅灰柏油街道中央，道路两侧为人行道、行道树冠与镇区民居屋顶边角",
            "停在宽阔灰色双车道柏油公路上，路旁为绿草地与零星灌木树木",
            "停在干燥浅褐黄沙土碎石海岸土路与稀疏黄绿草坡空地上（全陆地，无水面）",
            "停在深灰色带白线的机场/工业区宽阔沥青联络道路与水泥装卸院坪上（四周全为陆地路面与草坪，无水面桥梁）",
        ],
        "D0_clean": (
            "车辆完全完好：车顶、引擎盖、货厢、车门、风挡玻璃全部规整连续，四轮平稳着地，无凹陷、无破洞、无倾斜。"
        ),
        "D0_hard_neg": (
            "车辆完全完好，但带有真实俯拍常见细节：车窗玻璃深色反光、车顶行李架/敞开皮卡货斗内阴影明显、车身旁有斜向接地黑影与停车格白线。"
            "整车外板、车顶与玻璃均完好无损，绝无破口、碎裂或翻覆。"
        ),
        "D1_list": [
            (
                "仅对车顶或货厢顶面做清晰显眼的局部破损（轻度毁伤D1刻度，车身漆面保持干净、四轮端正着地）："
                "车顶或货厢顶部中央破开一个不规则撕裂凹陷破洞（约占车顶/货厢顶面积的20%至28%），撕裂翘起的金属铁皮边缘下露出灰暗车内座椅或底板结构（不要画成纯黑圆贴片），"
                "车辆四轮平稳着地、车头驾驶室与车身主体框架保持完整端正。"
            ),
            (
                "仅对引擎盖与车头前部做清晰醒目的局部撞损（轻度毁伤D1刻度，车身漆面保持干净、四轮端正着地）："
                "车辆引擎盖前半部与前风挡一角明显向内撞凹撕裂开一处宽大缺口，露出灰暗扭曲的发动机舱局部构件，旁落一块脱落引擎盖/车门板件，"
                "车辆四轮正常着地，驾驶室主体与后部车身/货斗完好规整。"
            ),
            (
                "仅对后部货斗与车尾做清晰醒目的局部撕裂破损（轻度毁伤D1刻度，不可只做微小划痕，整车四轮着地端正直立）："
                "车辆后部货斗底板及一侧栏板/车尾顶盖明显破开一大块凹折撕裂缺口（约占后部货斗/车尾俯视面积的30%至40%），变形断裂金属板与内部车架清晰可见，"
                "车头引擎盖、驾驶室与前部车身保持完整端正。"
            ),
        ],
        "D2_list": [
            (
                "保持原车辆干净的车身漆面、四轮着地状态与干净路面不变，仅对车顶与驾驶室/货厢做干净克制的大面积结构塌陷（实景D2刻度，绝无碎渣满地、绝无熏黑）："
                "将车顶与车厢/货厢约50%至60%的顶板和框架大面积破开塌陷缺失（范围明显大于D1单处局部破口，露出干净的车厢内部灰色空腔与弯折内壁），"
                "前后车轮与路面保持干净清爽。"
            ),
            (
                "保持原车辆干净的车身漆面与干净路面不变，制造干净克制的整车侧翻状态（实景D2刻度，车身整体规整、无爆炸碎裂、路面干净）："
                "将这辆车干干净净地向一侧90度完全侧翻倒在原位置路面上，清楚露出整洁的底盘大梁、车底桥架与一排明显朝向一侧悬空的黑色轮胎，"
                "车身漆面与框架基本保持原样，仅车顶边缘有轻微挤压凹陷，路面干净无碎渣。"
            ),
        ],
    },
    "aircraft": {
        "cn": "飞机",
        "variants": [
            "浅灰色F-22猛禽隐身战斗机，双发外倾双垂尾与菱形梯形机翼清晰",
            "深灰色F-35隐身战斗机，单发大喷口、外倾双垂尾与清晰菱形主翼",
            "浅灰色F-15重型战斗机，双发双直立垂尾与大型后掠机翼",
            "浅灰色F-16轻型战斗机，单发单垂尾、气泡座舱与后掠三角翼",
            "浅灰色A-10攻击机，宽大平直长机翼、后机身两侧高置双发动机短舱与H形双垂尾特征鲜明",
            "蓝白灰数码迷彩Su-57隐身战斗机，宽扁升力体机身与外倾双垂尾清晰",
            "灰白迷彩Su-35重型战斗机，双发长机身、大后掠主翼与双直立垂尾",
            "灰白涂装MiG-29战斗机，双发边条翼与微外倾双垂尾清晰",
        ],
        "backgrounds": [
            "停在大片浅灰色混凝土分块停机坪上，地面有清晰黄色停机引导线、水泥板接缝与远侧绿草坪边（纯陆地机场）",
            "停在深灰色风化沥青停机坪上，带有白色与黄色停机位标线、轻微黑色胎痕与远端服务车道（纯陆地机场）",
            "停在半敞开式浅灰混凝土防爆掩体坪/机堡前停机位上，周围为厚实水泥停机坪与黄绿机场草地（纯陆地机场）",
            "停在带有深浅修补色差的老旧浅灰水泥滑行道交汇处停机坪上，四周开阔可见红白安全线与干黄绿草坪",
            "停在机场机库前方宽阔水泥坪上，远端边缘可见机库门前标线与机场勤务通道（画面中央只有这一架飞机）",
            "停在机场分散停机坪的浅灰混凝土圆形/矩形停机位上，四周被大面积枯黄与青绿交织的机场草坪包围（绝无水面）",
        ],
        "D0_clean": (
            "飞机完全完好：左右主翼、机身、封闭座舱盖、双发尾喷口、平尾与垂尾全部连接完整，浅灰或迷彩蒙皮平整，停放端正无破损。"
        ),
        "D0_hard_neg": (
            "飞机完全完好，但带有真实停机坪服役纹理：机身有清晰的检修口盖分缝线、发动机尾喷口尾部有自然暗灰色金属做旧阴影、"
            "机身与机翼在地面投下明显深色斜影。全部机翼、机身、座舱与尾翼均完整连续，绝无破口、弯折或缺失。"
        ),
        "D1_list": [
            (
                "制造一处面积足够醒目、即使中远距俯拍也一眼可见的局部机翼/机背破口（轻度毁伤D1刻度，蒙皮保持干净浅灰/迷彩无烧黑）："
                "在单侧主翼中部或后机身背部破开一个宽大清晰的不规则撕裂大洞（约占单侧机翼面积的22%至32%，内部露出清晰灰色肋梁与深色暗腔，边缘金属翻卷），"
                "另一侧主翼、机头、座舱盖、翼根主梁与尾翼均保持完整端正连接。"
            ),
            (
                "制造一处中远距俯拍也能一眼清晰分辨的局部机头或尾翼整块缺损（轻度毁伤D1刻度，不可只做细小划痕，机身其余部分干净完整）："
                "飞机机头雷达罩前半段整块撕裂缺失并露出明显深灰内部雷达天线与支架（或单侧整片水平尾翼齐根断裂缺失、仅留参差断口），"
                "而左右两片完整主翼、座舱盖与中段机身依然端正完整停在机坪上。"
            ),
            (
                "制造一处一眼清晰可见的单侧主翼外段翼尖缺损（轻度毁伤D1刻度，全机涂装干净、主体对称完整）："
                "仅在一侧主翼外端约四分之一翼尖及后缘处出现明显整齐参差的撕裂缺失（清楚露出内部灰色翼肋与翼梁断口），"
                "机身、座舱盖、另一侧完整主翼及全部尾翼保持直立完好。"
            ),
        ],
        "D2_list": [
            (
                "制造一眼明确的干净主翼向上弯折卷曲变形（实景D2刻度，全机浅灰/迷彩蒙皮和地面保持干净整洁、无任何发黑污渍）："
                "使飞机一侧主翼在翼中段明显向上80至90度剧烈折弯卷曲折叠翘起，折弯处金属蒙皮撕裂露翼梁，同时机背出现局部塌陷，"
                "整机停在原停机坪上，浅灰涂装干净清晰但主翼承力结构已明显折断失效。"
            ),
            (
                "制造一眼明确的干净座舱与中前机身塌陷破损（实景D2刻度，全机蒙皮和地面保持干净、无发黑污渍）："
                "飞机座舱盖完全破碎塌陷缺失、前中段机身顶部大面积凹空露出宽大深灰内部驾驶舱与框架，同时一侧主翼外段断裂错位落在旁边停机坪上，"
                "其余机身轮廓仍清晰保持原浅灰或迷彩涂装。"
            ),
            (
                "制造一眼明确的干净单侧主翼根部折断或机身中段结构断裂（实景D2刻度，全机涂装与地面保持干净无烧黑）："
                "飞机一侧主翼从翼根连接处明显折断下垂塌落在停机坪上（或机身中后段明显弯折断裂开裂），露出内部灰色机身框架，"
                "整机涂装保持原样干净，无火焰浓烟。"
            ),
        ],
    },
    "hangar": {
        "cn": "机库",
        "variants": [
            "大型深灰褐色平缓双坡屋顶矩形机库，屋顶中央有清晰主脊梁与浅色网格分缝",
            "灰白色大跨度拱形金属屋顶飞机机库，端墙灰白规整",
            "大片深灰彩钢缓坡屋顶矩形双联维修机库",
            "浅灰褐色金属板屋顶方正机库，屋面有规整纵向接缝",
            "浅蓝灰配色平缓波纹屋顶大型机场维修机库，门楣宽大规整",
        ],
        "backgrounds": [
            "坐落于内陆机场大片浅灰混凝土停机坪与连绵绿草坪之间，前方有黄色滑行引导线（四周全为陆地，绝无水面或海岸）",
            "坐落于内陆机场深灰色沥青滑行道与宽阔水泥维修坪旁，一侧可见黄色服务车道与少量远端停放的地面保障小车（绝无水面）",
            "坐落于内陆机场干枯黄绿相间秋冬季草坪与浅灰水泥联络道交叉口旁，四周开阔平缓（绝无水面或水体）",
            "位于内陆机场维修区大片连续灰白混凝土场坪中央，远侧边缘可见相邻辅助建筑屋顶与停车位白线（全陆地无水面）",
            "位于内陆机场停机坪与带零星绿树绿化带的机场外环柏油路之间，地面水泥板分缝清晰（全陆地无水面）",
            "坐落于带深浅风化色差的老旧混凝土停机坪与浅褐土质道肩草地之间，视野开阔（绝无任何水面或海岸）",
        ],
        "D0_clean": (
            "机库完全完好：整片灰褐色、浅蓝灰或灰白色金属屋顶面板平整封闭，屋脊与侧墙结构连续完整，无任何破洞、屋板缺失或钢架外露。"
        ),
        "D0_hard_neg": (
            "机库完全完好，但大面积屋顶带有真实风化与拼接纹理：屋面金属板有均匀的浅褐色锈斑色差、清晰规则的屋顶接缝线和轻微旧化痕迹。"
            "整个屋顶板材完全封闭连续，没有任何穿孔、塌陷或露出的内部空腔。"
        ),
        "D1_list": [
            (
                "仅对机库屋顶单侧主屋面做一处克制但清晰醒目的局部破洞（轻度毁伤D1刻度，严禁大面积揭顶，屋面和地面保持干净）："
                "在机库屋顶偏一侧内侧破开一块清晰可见的局部不规则破洞（约占整片屋顶面积的15%至22%），缺失屋板下清楚露出局部笔直完整的钢桁架细梁与下方水泥地，"
                "其余78%至85%屋顶面板、中央主屋脊、承重立柱与四周墙体完全封闭平整。"
            ),
            (
                "仅对机库屋顶靠近端墙一侧向屋面内部做一处清晰醒目的局部破洞（轻度毁伤D1刻度，不可只划伤极小边角、严禁超过四分之一屋顶）："
                "屋顶靠端墙内侧破开一块占整片屋顶约16%至23%的明显破洞，清楚露出局部未断裂的钢檩条与内部灰色机坪地面，"
                "其余超过77%的大片屋顶板材与整体钢架结构完整连续无塌陷。"
            ),
        ],
        "D2_list": [
            (
                "将机库屋面板做干净克制的大面积缺失与桁架折断处理（实景D2刻度，屋架与室内地面保持干净浅灰/钢色、无黑灰脏污）："
                "机库屋顶中央及一侧约50%至62%的屋面板大面积缺失敞开，露出下方大范围裸露的钢桁架且其中多根主钢梁明显弯折断裂下垂，"
                "下方干净明亮的室内水泥地面与黄色标线大面积暴露，四周端墙轮廓仍清晰可见。"
            ),
            (
                "将机库中段大半跨屋顶做干净结构垮塌处理（实景D2刻度，钢梁和地面保持干净清爽、无黑灰污渍）："
                "机库屋顶中段约55%至68%的屋面板彻底揭开缺失，主屋脊梁与多根横向钢桁架断裂塌落至机库水泥地面上，"
                "两侧剩余外墙与少量屋顶端板仍清晰直立。"
            ),
        ],
    },
    "tower": {
        "cn": "塔台",
        "variants": [
            "白灰色圆柱混凝土塔身配亮青蓝色多边形玻璃控制室的管制塔台，塔顶盖宽阔醒目",
            "白色八角混凝土塔身配蓝白相间控制舱玻璃窗带的空中交通管制塔台",
            "白灰立柱配深蓝金属檐口宽大玻璃指挥舱的现代塔台，塔顶灰白平屋盖清晰可见",
            "浅灰白色方柱塔身配青蓝色双层玻璃观察控制舱的管制塔台",
        ],
        "backgrounds": [
            "位于内陆机场大片绿草坪与浅灰水泥停机坪交界处，四周留出宽裕地面与草坪（全陆地无水面）",
            "坐落于内陆机场深灰色沥青联络道、白色停车格小型停车场与低矮浅灰航站楼附房旁（全陆地无水面）",
            "坐落于内陆机场干黄与青绿相间的秋冬季草坪、浅灰巡场公路与带黄色标线的滑行道旁（全陆地无水面）",
            "位于内陆机场宽阔浅灰混凝土广场中央，周边有规整水泥分缝、绿化灌木花坛与机场服务道路（全陆地无水面）",
            "坐落于带零星行道绿树的机场入口柏油环道与大片停机坪之间，视野开阔（全陆地无水面）",
            "位于机场大片深灰沥青坪与浅灰水泥坪交汇区域，远侧可见清晰黄色滑行引导线与绿草边（全陆地无水面）",
        ],
        "D0_clean": (
            "塔台完全完好：顶部青蓝色/蓝白金属控制室屋盖平整封闭，四周深色玻璃观察窗与白框完整，白色混凝土塔身立柱与底层附房完好无损。"
        ),
        "D0_hard_neg": (
            "塔台完全完好，但带有真实俯拍光影细节：控制室蓝色檐口与立柱在下方地面投下明显深色投影，玻璃窗呈现深色反光与规整窗格竖条，"
            "塔顶有规整小天线设备。顶盖、窗带与塔身完全连续封闭，绝无缺口破损。"
        ),
        "D1_list": [
            (
                "仅对塔台顶部控制室顶盖内侧做一处清晰醒目的穿孔破洞（轻度毁伤D1刻度，不可只做细小边线，白塔身保持洁净，俯拍一眼可见）："
                "控制室屋顶盖偏一侧破开一块占顶面约22%至30%的明显不规则破洞，清楚露出内部浅灰顶棚骨架与深色控制室暗腔，"
                "其余70%至78%顶盖、大部分玻璃窗带与白色混凝土塔身完整洁白。"
            ),
            (
                "仅对塔台顶部控制室一角屋盖与相邻玻璃窗做清晰醒目的局部缺口（轻度毁伤D1刻度，白塔身保持洁净）："
                "控制室顶盖边缘一角向顶面内部破开占顶面约22%至30%的缺口变形，相邻一面玻璃窗框局部破碎露暗腔，"
                "其余超过70%控制室顶盖、其余窗带和白塔身完好无损。"
            ),
        ],
        "D2_list": [
            (
                "对顶部控制室做干净克制的较大结构破损（实景D2刻度，白塔身与地面保持洁净无黑渍）："
                "塔台顶部青蓝色控制室顶盖掀开缺失约50%至60%，相邻两到三面玻璃窗框破损敞开露出干净的室内浅色地板与立柱，"
                "其余半边顶盖和下部白色混凝土塔身依然完整洁白直立。"
            ),
            (
                "对控制室大半屋盖与外廊做干净结构缺失（实景D2刻度，塔身与地面保持干净无黑渍）："
                "塔台控制室超过58%的顶盖与一侧围护壁板大块断裂缺失、室内指挥台和混凝土柱大范围裸露，白色塔身依然洁白直立于地面上。"
            ),
        ],
    },
    "runway": {
        "cn": "跑道",
        "variants": [
            "贯穿整张画面两端的宽阔机场浅灰色混凝土主跑道，道面带清晰中线虚线、边线、规整水泥板分缝与淡淡黑色胎痕，道面完全空旷无任何飞机车辆",
            "贯穿整张画面两端的机场浅灰色混凝土滑行道，道面中央有清晰黄色引导实线与两侧红边线，道面完全空旷无任何飞机车辆",
            "贯穿整张画面两端的机场深灰色沥青主跑道段，带有醒目跑道中心虚线、瞄准点标块与道肩边线，道面完全空旷无任何飞机车辆",
            "贯穿整张画面两端的机场浅灰色水泥主跑道接地段，带有跑道入口斑马标线、深色飞机轮胎接地擦痕与伸缩缝，道面完全空旷无任何飞机车辆",
        ],
        "backgrounds": [
            "整幅航拍照片四周与四角全部被连绵饱满的翠绿色机场草坪填满，跑道表面与两侧绿草地完全齐平无缝相接",
            "整幅航拍照片四周与四角全部被连绵的秋冬季枯黄色与橄榄绿交织机场草地填满，跑道与两侧干草土地完全齐平无缝相接",
            "整幅航拍照片四周与四角全部被连绵的浅褐黄干土与稀疏草丛机场大地填满，跑道与两侧土草地面完全齐平无缝相接",
            "整幅航拍照片四周与四角全部被深灰色沥青道肩、细窄巡场土路及外侧连绵绿草地完全填满，道面与周围地面完全齐平",
            "整幅航拍照片四周与四角全部被连绵深绿机场草坪与远侧一条平行的浅灰水泥滑行道完全填满，道面与草坪完全齐平",
            "整幅航拍照片四周与四角全部被深浅交织的机场天然草坡与零星低矮深绿灌木丛完全填满，跑道与两侧草地完全齐平",
        ],
        "D0_clean": (
            "跑道道面完全完好空旷：水泥或沥青表面平整连续贯穿画面两端，与两侧地面完全齐平，白色或黄色标线清晰完整，无任何弹坑、碎裂或塌陷，道面上没有任何飞机或车辆。"
        ),
        "D0_hard_neg": (
            "跑道道面完全完好空旷，但带有真实机场使用纹理：道面上有明显的黑色飞机轮胎接地橡胶摩擦痕迹、规整的纵向和横向水泥伸缩缝与自然干湿色差，两侧紧邻齐平草地。"
            "整个道面完全平整连续贯穿画面两端，绝无凹坑、碎裂坑洞或隆起，道面上没有任何飞机或车辆。"
        ),
        "D1_list": [
            (
                "仅在跑道道面中央偏一侧制造一处清晰的局部浅弹坑（轻度毁伤D1刻度，坑底干净灰褐）："
                "形成一个清晰的圆形灰褐色凹陷浅坑（直径约占跑道宽度的14%至22%），坑底略凹陷，坑缘周边辐射出清晰细裂纹与少量灰白碎水泥渣，"
                "其余78%以上道面平整完好，道面与两侧地面关系保持不变。"
            ),
            (
                "仅在跑道水泥板接缝旁制造一处清晰的局部道面碎裂剥落浅坑（轻度毁伤D1刻度）："
                "形成一处占道宽约15%至22%的不规则浅坑与放射状裂纹，露浅灰褐碎石层，主标线大部分保持连续，道面空旷无车辆飞机。"
            ),
        ],
        "D2_list": [
            (
                "在跑道中央压着中线制造实景刻度的跑道大型重度弹坑（克制真实、坑底干净浅灰褐，范围明显大于D1单处小坑）："
                "形成一个横向占跑道宽度约38%至48%的宽大深凹弹坑，坑内为浅灰褐色碎水泥块与浅土层，坑口边缘有明显辐射裂缝和翻起水泥块，彻底切断中线，其余道面平整干净。"
            ),
            (
                "在跑道中央沿中线紧邻制造实景刻度的双弹坑重度破损（克制真实、无烧黑，明显大于D1单坑）："
                "沿跑道中线连续出现两个明显的大型浅灰褐色凹陷弹坑（合计影响约45%至55%道面有效宽度），坑间混凝土板断裂错位并伴随辐射裂纹，彻底切断标线。"
            ),
        ],
    },
}


def stamp() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def sha1_short(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def balanced_axis_sequence(items: list[Any], n: int, rng: random.Random) -> list[Any]:
    out: list[Any] = []
    while len(out) < n:
        chunk = list(items)
        rng.shuffle(chunk)
        out.extend(chunk)
    return out[:n]


def build_requests(
    groups_per_cat: int,
    base_seed: int,
    categories: list[str] | None = None,
    width: int = 1344,
    height: int = 768,
    output_resolution: int = 1024,
    steps: int = 40,
    model_name: str = "Qwen-Image-2.1",
    d0_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cats = categories if categories else list(CATEGORY_SPECS.keys())
    params_sig = sha1_short(f"{model_name}_{width}x{height}_out{output_resolution}_s{steps}")

    scale_pool = ["midrange_30m"] * 9 + ["midnear_20m"] * 6 + ["high_far"] * 5
    pitch_pool = ["nadir", "high_oblique", "oblique_55"]
    coverage_stats: dict[str, Any] = {}

    for ci, cat in enumerate(cats):
        spec = CATEGORY_SPECS[cat]
        variants = spec["variants"]
        backgrounds = spec["backgrounds"]
        n = groups_per_cat

        seq_var = balanced_axis_sequence(list(range(len(variants))), n, random.Random(base_seed + ci * 997 + 11))
        seq_bg = balanced_axis_sequence(list(range(len(backgrounds))), n, random.Random(base_seed + ci * 997 + 17))
        seq_pitch = balanced_axis_sequence(pitch_pool, n, random.Random(base_seed + ci * 997 + 23))
        seq_ori = balanced_axis_sequence(ORIENTATION_VARIANTS, n, random.Random(base_seed + ci * 997 + 37))
        if n == 3:
            seq_scale = ["high_far", "midrange_30m", "midnear_20m"]
        elif n <= 2:
            seq_scale = ["midrange_30m", "midnear_20m"][:n]
        else:
            seq_scale = balanced_axis_sequence(scale_pool, n, random.Random(base_seed + ci * 997 + 53))
        seq_hn = balanced_axis_sequence([False, True], n, random.Random(base_seed + ci * 997 + 71))
        seq_light = balanced_axis_sequence(LIGHTING_VARIANTS, n, random.Random(base_seed + ci * 997 + 89))
        seq_d1 = balanced_axis_sequence(list(range(len(spec["D1_list"]))), n, random.Random(base_seed + ci * 997 + 101))
        seq_d2 = balanced_axis_sequence(list(range(len(spec["D2_list"]))), n, random.Random(base_seed + ci * 997 + 131))

        combos: set[tuple[Any, ...]] = set()
        for g in range(n):
            var_idx = seq_var[g]
            bg_idx = seq_bg[g]
            pitch_key = seq_pitch[g]
            ori_key, ori_desc = seq_ori[g]
            scale_key = seq_scale[g]
            use_hard_neg = seq_hn[g]
            lighting = seq_light[g]
            d1_idx = seq_d1[g]
            d2_idx = seq_d2[g]
            if cat == "vehicle" and var_idx == 0:
                d2_idx = 0

            combos.add((var_idx, bg_idx, pitch_key, ori_key, scale_key, use_hard_neg, d1_idx, d2_idx))

            pitch_desc = PITCH_SPECS[pitch_key]["desc"]
            scale_desc = SCALE_SPECS[scale_key]["camera_desc"]
            variant = variants[var_idx]
            bg_desc = backgrounds[bg_idx]

            gid = f"vf3_{cat}_g{g + 1:02d}_bg{bg_idx}_{pitch_key}_{ori_key}_{scale_key}"
            seed0 = base_seed + ci * 10000 + g * 100
            d0_id = f"{gid}_D0"
            d0_prompt = (
                f"{COMMON_STYLE}{pitch_desc}{scale_desc}{ori_desc}{lighting}"
                f"拍摄主体：{variant}。周边环境：{bg_desc}。"
                f"{spec['D0_hard_neg'] if use_hard_neg else spec['D0_clean']}"
            )
            d0_sha1 = sha1_short(d0_prompt)
            rows.append(
                {
                    "id": d0_id,
                    "group_id": gid,
                    "category": cat,
                    "category_cn": spec["cn"],
                    "variant_idx": var_idx,
                    "bg_idx": bg_idx,
                    "pitch": pitch_key,
                    "requested_pitch": pitch_key,
                    "orientation": ori_key,
                    "scale": scale_key,
                    "requested_scale": scale_key,
                    "grade": "D0",
                    "hard_negative": use_hard_neg,
                    "mode": "text_to_image",
                    "reference_id": None,
                    "seed": seed0,
                    "file": f"images/{cat}/{d0_id}.png",
                    "prompt": d0_prompt,
                    "prompt_sha1": d0_sha1,
                    "ref_prompt_sha1": d0_sha1,
                    "params_sig": params_sig,
                    "status": "pending",
                }
            )
            if d0_only:
                continue
            for gi, (grade, d_idx) in enumerate((("D1", d1_idx), ("D2", d2_idx)), start=1):
                rid = f"{gid}_{grade}"
                dmg_desc = spec[f"{grade}_list"][d_idx]
                edit_prompt = (
                    f"严格保持输入参考图像的相机机位、拍摄俯角、构图取景范围、目标位置朝向、光照阴影与周边地面/水面背景像素级一致，"
                    f"绝不旋转、缩放、平移镜头或重绘背景；仅对图中主体的指定部位做如下物理结构编辑：{dmg_desc}"
                    f"其余所有未提及区域与周边环境保持完全不变，无文字、无水印、无边框。"
                )
                rows.append(
                    {
                        "id": rid,
                        "group_id": gid,
                        "category": cat,
                        "category_cn": spec["cn"],
                        "variant_idx": var_idx,
                        "bg_idx": bg_idx,
                        "pitch": pitch_key,
                        "requested_pitch": pitch_key,
                        "orientation": ori_key,
                        "scale": scale_key,
                        "requested_scale": scale_key,
                        "grade": grade,
                        "hard_negative": False,
                        "damage_template_idx": d_idx,
                        "mode": "reference_edit",
                        "reference_id": d0_id,
                        "seed": seed0 + gi * 17,
                        "file": f"images/{cat}/{rid}.png",
                        "prompt": edit_prompt,
                        "prompt_sha1": sha1_short(edit_prompt),
                        "ref_prompt_sha1": d0_sha1,
                        "params_sig": params_sig,
                        "status": "pending",
                    }
                )

        coverage_stats[cat] = {
            "groups": n,
            "unique_full_combos": len(combos),
            "backgrounds": dict(Counter(seq_bg)),
            "scales": dict(Counter(seq_scale)),
            "pitches": dict(Counter(seq_pitch)),
            "hard_neg": dict(Counter(seq_hn)),
        }

    by_gid: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_gid.setdefault(r["group_id"], []).append(r)
    ordered_rows: list[dict[str, Any]] = []
    for g in range(groups_per_cat):
        for cat in cats:
            prefix = f"vf3_{cat}_g{g + 1:02d}_"
            for gid, grp in by_gid.items():
                if gid.startswith(prefix):
                    ordered_rows.extend(grp)
                    break

    return ordered_rows, coverage_stats


def stitch_bg_diversity_sheet(out_dir: Path, rows: list[dict[str, Any]]) -> Path:
    """Stitch D0-only background diversity grid (one row per category, columns = distinct backgrounds)."""
    from PIL import Image, ImageDraw

    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r.get("status") == "complete" and r["grade"] == "D0":
            by_cat.setdefault(r["category"], []).append(r)
    cats = sorted(by_cat.keys())
    ncols = max((len(v) for v in by_cat.values()), default=1)
    tile_w, tile_h = 460, 264
    hdr_h, pad = 28, 10
    W = ncols * tile_w + (ncols + 1) * pad
    H = len(cats) * (tile_h + hdr_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for r_idx, cat in enumerate(cats):
        y0 = pad + r_idx * (tile_h + hdr_h + pad)
        for c_idx, rec in enumerate(by_cat[cat]):
            x0 = pad + c_idx * (tile_w + pad)
            lbl = f"{cat.upper()} bg{rec['bg_idx']} var{rec['variant_idx']} {rec['pitch']} {rec['scale']}"
            draw.text((x0 + 4, y0 + 6), lbl, fill=(235, 235, 240))
            im = Image.open(out_dir / rec["file"]).convert("RGB").resize((tile_w, tile_h))
            canvas.paste(im, (x0, y0 + hdr_h))
    out_p = out_dir / "bg_diversity_sheet.jpg"
    canvas.save(out_p, quality=92)
    return out_p


def stitch_pilot_sheets(out_dir: Path, rows: list[dict[str, Any]]) -> list[Path]:
    from PIL import Image, ImageDraw

    if all(r["grade"] == "D0" for r in rows if r.get("status") == "complete"):
        return [stitch_bg_diversity_sheet(out_dir, rows)]

    groups: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        if r.get("status") == "complete":
            groups.setdefault(r["group_id"], {})[r["grade"]] = r

    ordered_gids = sorted(groups.keys(), key=lambda gid: (groups[gid]["D0"]["category"], gid))
    sheets_spec = [
        ("pilot_r3_airport.jpg", [g for g in ordered_gids if groups[g]["D0"]["category"] in ("aircraft", "hangar", "tower", "runway")]),
        ("pilot_r3_harbor.jpg", [g for g in ordered_gids if groups[g]["D0"]["category"] in ("building", "vessel", "vehicle")]),
    ]
    tile_w, tile_h = 520, 298
    hdr_h, pad = 32, 10
    saved: list[Path] = []
    for fname, gids in sheets_spec:
        if not gids:
            continue
        W = 3 * tile_w + 4 * pad
        H = len(gids) * (tile_h + hdr_h + pad) + pad
        canvas = Image.new("RGB", (W, H), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)
        for row_idx, gid in enumerate(gids):
            y0 = pad + row_idx * (tile_h + hdr_h + pad)
            gmap = groups[gid]
            s0 = gmap["D0"]
            row_label = f"{s0['category'].upper()} | {gid} | var={s0['variant_idx']} | bg={s0['bg_idx']} | hn={s0['hard_negative']}"
            draw.text((pad + 4, y0 + 8), row_label, fill=(235, 235, 240))
            for col_idx, grade in enumerate(("D0", "D1", "D2")):
                x0 = pad + col_idx * (tile_w + pad)
                rec = gmap.get(grade)
                if not rec:
                    continue
                im = Image.open(out_dir / rec["file"]).convert("RGB").resize((tile_w, tile_h))
                canvas.paste(im, (x0, y0 + hdr_h))
                badge_col = {"D0": (34, 139, 34), "D1": (210, 140, 0), "D2": (195, 45, 45)}[grade]
                draw.rectangle([x0 + 6, y0 + hdr_h + 6, x0 + 60, y0 + hdr_h + 30], fill=badge_col)
                draw.text((x0 + 18, y0 + hdr_h + 12), grade, fill=(255, 255, 255))
        out_p = out_dir / fname
        canvas.save(out_p, quality=92)
        saved.append(out_p)
    return saved


def run_generation(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
    rows, cov = build_requests(
        args.groups_per_cat,
        args.seed,
        categories=cats,
        width=args.width,
        height=args.height,
        output_resolution=args.output_resolution,
        steps=args.steps,
        model_name=Path(args.model_dir).name,
        d0_only=args.d0_only,
    )
    for cat in (cats or list(CATEGORY_SPECS.keys())):
        (out_dir / "images" / cat).mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.json"
    status_path = out_dir / "generation_status.json"
    atomic_write_json(out_dir / "generation_requests.json", rows)
    atomic_write_json(out_dir / "coverage_stats.json", cov)
    print("COVERAGE_STATS", json.dumps(cov, ensure_ascii=False), flush=True)

    if args.dry_run:
        return

    existing: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file() and not args.overwrite:
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing = {r["id"]: r for r in prev.get("records", [])}

    valid_d0_groups: set[str] = set()
    for r in rows:
        if r["grade"] != "D0":
            continue
        old = existing.get(r["id"])
        if (
            old
            and (out_dir / r["file"]).is_file()
            and old.get("status") == "complete"
            and old.get("prompt_sha1") == r["prompt_sha1"]
            and old.get("params_sig") == r["params_sig"]
            and old.get("seed") == r["seed"]
        ):
            r.update(old)
            valid_d0_groups.add(r["group_id"])
    for r in rows:
        if r["grade"] == "D0" or r["group_id"] not in valid_d0_groups:
            continue
        old = existing.get(r["id"])
        if (
            old
            and (out_dir / r["file"]).is_file()
            and old.get("status") == "complete"
            and old.get("prompt_sha1") == r["prompt_sha1"]
            and old.get("ref_prompt_sha1") == r["ref_prompt_sha1"]
            and old.get("params_sig") == r["params_sig"]
            and old.get("seed") == r["seed"]
        ):
            r.update(old)

    total = len(rows)
    completed_init = sum(1 for r in rows if r["status"] == "complete")
    print(f"VFINAL_R3_PLAN total={total} already_complete={completed_init} res={args.width}x{args.height} steps={args.steps}", flush=True)
    if completed_init < total:
        import torch
        from PIL import Image
        from diffusers import QwenImage21Pipeline
        from transformers import Qwen3VLForConditionalGeneration

        atomic_write_json(status_path, {"status": "loading_model", "completed": completed_init, "total": total, "updated_at": stamp()})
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

        generated = 0
        for current in rows:
            if current["status"] == "complete":
                continue
            if args.limit and generated >= args.limit:
                break
            tick = time.time()
            completed_now = sum(1 for r in rows if r["status"] == "complete")
            atomic_write_json(
                status_path,
                {"status": "generating", "id": current["id"], "completed": completed_now, "total": total, "updated_at": stamp()},
            )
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
            completed_after = sum(1 for r in rows if r["status"] == "complete")
            atomic_write_json(
                manifest_path,
                {
                    "status": "complete" if completed_after == total else "in_progress",
                    "batch": "vfinal_r3_divbg",
                    "completed": completed_after,
                    "total": total,
                    "source_ue_images": False,
                    "records": rows,
                    "updated_at": stamp(),
                },
            )
            generated += 1
            if completed_after % 15 == 0 or completed_after == total:
                print(f"VFINAL_R3_PROGRESS {completed_after}/{total} last={current['id']} elapsed_s={elapsed}", flush=True)

    completed_final = sum(1 for r in rows if r["status"] == "complete")
    atomic_write_json(status_path, {"status": "complete" if completed_final == total else "partial", "completed": completed_final, "total": total, "updated_at": stamp()})
    if args.stitch_sheets:
        sheets = stitch_pilot_sheets(out_dir, rows)
        print("VFINAL_R3_SHEETS", [str(s) for s in sheets], flush=True)
    print(f"VFINAL_R3_DONE {completed_final}/{total}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups-per-cat", type=int, default=50)
    ap.add_argument("--categories", type=str, default="")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--output-resolution", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=202612181)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--stitch-sheets", action="store_true")
    ap.add_argument("--d0-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    try:
        run_generation(args)
    except Exception as e:
        err_p = Path(args.out_dir) / "generation_error.json"
        err_p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(err_p, {"status": "failed", "error": str(e), "traceback": traceback.format_exc(), "updated_at": stamp()})
        raise


if __name__ == "__main__":
    main()
