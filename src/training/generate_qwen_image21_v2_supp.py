#!/usr/bin/env python3
"""V2 Targeted External Synthetic Dataset Supplement Generator (Qwen-Image-2.1).

Strictly pure-external (zero UE images, zero RescueNet images; fresh seed 202612179).
Specifically targets the three failure modes diagnosed from the 104-target UE error audit
and the 202-instance RescueNet real-UAV baseline:
  1. `cluttered_bg`: Post-disaster cluttered surroundings (fallen trees, scattered wood/rubble,
     storm debris around the target) while the central primary target itself is intact (D0) or
     only locally damaged (D1), breaking the V1 shortcut "nearby debris => D2".
  2. `oblique_closeup`: 35-48 deg oblique UAV perspectives and mid-near / closeup framings
     (target occupying 45-80% of frame width, including partial closeups) with explicit D1
     local-damage anchors so closeup views of minor damage are not inflated to D2.
  3. `boundary_cal`: Clean structural D1 vs D2 boundary contrasts (e.g., local hangar roof hole
     <22% = D1 vs half-roof stripped rafters / folded main wing / major collapse = D2).
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path
import random
import time
import traceback
from typing import Any


DEFAULT_MODEL_DIR = Path("/data/ryh2025/local/models/Qwen-Image-2.1")
DEFAULT_OUT_DIR = Path("/data/ryh2025/research-project/datasets/20261217_qwen_img21_v2_supp/full_504")

COMMON_STYLE = (
    "真实无人机低空航拍实景照片，画质清晰自然，材质纹理、屋面瓦片、金属蒙皮与光影过渡真实可信，"
    "画面中不出现天空、地平线或拍摄无人机机身；无文字、无水印、无红框箭头、无拼图。输出完整不透明彩色照片。"
)

TRACK_PITCH_SCALE: dict[str, list[tuple[str, str, str, str]]] = {
    "cluttered_bg": [
        (
            "nadir_75",
            "采用约72度至85度高俯角航拍，清晰完整呈现画面正中央单一主目标的顶面轮廓及其周围大片地面或水面环境。",
            "mid_40",
            "无人机中空约25至40米航拍，画面正中央单一主目标完整居中、约占画面宽度的28%至42%且四周保留宽裕周边环境，绝不裁切中央主目标。",
        ),
        (
            "oblique_45",
            "采用约40度至50度无人机中斜俯角向下拍摄，同时清晰展现中央主目标的顶面与一侧立面结构，绝不平视。",
            "near_55",
            "无人机中近距约15至25米航拍，画面正中央单一主目标清晰完整居中、约占画面宽度的38%至52%，四周可见丰富周边灾后地面或水面环境。",
        ),
    ],
    "oblique_closeup": [
        (
            "oblique_45",
            "采用约38度至48度无人机经典45度中斜俯角向下拍摄，立体清晰展现主目标顶面与侧立面细节，绝不出现天空或地平线。",
            "near_full",
            "无人机中近距约10至16米斜俯抵近拍摄，画面正中央单一主目标较大且完整居中，占画面宽度的48%至66%、高度的50%至72%，周边仍可见一圈清晰地面或水面环境。",
        ),
        (
            "oblique_45_close",
            "采用约42度至52度无人机高位斜俯角向下抵近拍摄，机位显著高于目标顶部，画面四角完全被目标与地面/水面填满，绝不平视、绝不出现任何天空、云朵或地平线。",
            "closeup_part",
            "无人机近距约8至12米高位俯拍局部全景，主目标占据画幅大部分区域（占宽约62%至80%），主体一端或外缘可自然延伸出画面边缘，但目标核心主体结构与关键部位清晰居中展示，画面中无天空或地平线。",
        ),
    ],
    "boundary_cal": [
        (
            "oblique_45",
            "采用约40度至50度无人机中斜俯角拍摄，完整清晰呈现目标整体结构比例与受损占比，绝不出现天空或地平线。",
            "near_full",
            "无人机中近距约12至20米航拍，完整主目标清晰居中，占画面宽度的42%至60%，四周留出清晰连绵地面或水面背景，便于准确判断受损占整体结构的比例。",
        ),
        (
            "high_oblique_60",
            "采用约55度至68度高斜俯角拍摄，以目标顶面为主并带出部分侧立面，整体结构比例一目了然。",
            "mid_40",
            "无人机中距约22至35米航拍，完整主目标清晰居中，占画面宽度的32%至46%，四周留出充足真实周边地景。",
        ),
    ],
}

ORIENTATION_VARIANTS = [
    ("horiz_right", "主体长轴大致呈水平横向或微斜摆放，主朝向偏向右侧。"),
    ("horiz_left", "主体长轴大致呈水平横向或微斜摆放，主朝向偏向左侧。"),
    ("diag_ur", "主体呈自然对角斜向摆放，主朝向指向右上方。"),
    ("diag_ul", "主体呈自然对角斜向摆放，主朝向指向左上方。"),
]

LIGHTING_VARIANTS = [
    "晴朗白天自然日光，接地阴影清晰自然，屋面金属与混凝土纹理锐利。",
    "明亮多云柔和散射日光，无死黑阴影，材质结构与边缘轮廓清晰可辨。",
    "下午偏斜暖白天日光，结构檐口与表面起伏具有真实立体阴影。",
    "清晨清亮自然日光，色彩真实干净，细节对比分明无过曝。",
]

CLUTTERED_BACKGROUNDS: dict[str, list[str]] = {
    "building": [
        "背景为飓风过后的真实沿海居民区地面：中央完好或局部受损主建筑四周的草地和泥地上散落着大量断裂木板、倒伏枯树、杂乱树枝与白色碎屑残骸，但这些杂物全部位于主建筑之外的周边空地上",
        "背景为风暴侵袭后的港口社区：中央主建筑四周堆满被风吹散的破碎棚板、扭曲铁皮、倾倒灌木和杂乱泥沙淤积物，远角可见零星受损杂物堆，中央主建筑本身结构边界清晰独立",
        "背景为灾后滨水居民区：中央主建筑紧邻泥泞水道与杂乱木栈道，周围地面布满冲上岸的断裂木材、杂草和散落杂物碎片，但中央主建筑本体清晰独立居中",
        "背景为强风后的郊区院落与柏油路：中央主建筑周围地面散落大量倒伏树干、零碎建材与泥土杂物，四周道路旁堆满风灾残枝，中央主建筑独立居中易于分辨",
    ],
    "vessel": [
        "背景为风暴过后的浑浊浅绿港池水面与凌乱码头：中央主船只周围水面漂浮着零星断裂木板、缠绕缆绳与杂乱浮木，一侧码头堆满散落渔网杂物，中央船只本身独立居中",
        "背景为退潮后的灾后沙滩与石岸：中央主船只停靠或搁浅在布满漂流木、破碎木箱、海草与碎石杂物的滩涂上，周边凌乱但中央船只轮廓独立清晰",
    ],
    "vehicle": [
        "背景为风暴后的灾后城镇街道与泥泞堆场：中央主车辆周围路面上散落大量折断树枝、破碎木片、吹落的彩钢板碎块与泥沙积水，但这些杂物都在车外地面上，中央车辆本身清晰居中",
        "背景为台风后的露天停车场与港区场坪：中央主车辆周边水泥地上散落杂乱货箱碎片、倾倒围栏与风吹垃圾，远处停有几辆普通小车，中央主车辆独立居中",
    ],
    "aircraft": [
        "背景为强风过后的机场停机坪边缘：中央主飞机停在风化水泥停机坪上，周边远处草坪和道肩散落些许断枝、吹翻的勤务锥桶与杂物碎片，但停机坪中央的飞机主体轮廓独立清晰",
    ],
    "hangar": [
        "背景为强风后的老旧内陆机场维修区：中央主飞机库四周水泥地与道肩草坪散落些许吹落的铁皮碎片、倒伏路牌与散乱建材杂物（全陆地无水面），中央机库主体清晰居中",
    ],
    "tower": [
        "背景为强风后的内陆机场场坪：中央主塔台下方草地与水泥广场散落折断树枝、吹倒的围挡与杂乱建材碎片（全陆地无水面），中央塔台独立居中清晰",
    ],
    "runway": [
        "背景为强风后的机场跑道与两侧草坪：跑道两侧草地与道肩散落不少折断树枝、杂草团和吹落的轻质碎屑，但贯穿画面的跑道道面本身宽阔清晰、与两侧草地齐平",
    ],
}

CLEAN_BACKGROUNDS: dict[str, list[str]] = {
    "building": [
        "四周为浅灰混凝土港区装卸场坪与远处零星集装箱边角",
        "位于沿海小镇浅灰柏油街道与绿草庭院之间，周边自然平整",
        "四周为连绵绿草坡与浅灰水泥小路，环境干净真实",
        "坐落于港口工业区深灰沥青场地与停车格白线旁",
    ],
    "vessel": [
        "停泊在清澈蓝绿色带细腻波纹的港口水面中央",
        "紧靠灰色混凝土码头岸壁或木质栈桥一侧的港池水面",
        "停泊在靠近灰色块石防波堤的深蓝绿港湾水面",
        "停靠在宽阔平坦的浅褐黄色干沙滩海岸旁",
    ],
    "vehicle": [
        "停在宽阔浅灰色水泥港口堆场或露天停车场白色停车格内（单车居中清晰）",
        "停在沿海小镇浅灰柏油街道中央，路旁有人行道与草地",
        "停在深灰色带白线的机场/工业区宽阔沥青联络道路上",
        "停在干燥浅褐沙土碎石路与绿草空地旁",
    ],
    "aircraft": [
        "停在大片浅灰色混凝土分块停机坪上，地面有清晰黄色停机引导线与水泥板接缝",
        "停在深灰色风化沥青停机坪上，带有白色与黄色标线及轻微黑色胎痕",
        "停在老旧浅灰水泥滑行道交汇停机坪上，远侧可见机场绿草坪",
    ],
    "hangar": [
        "坐落于内陆机场大片浅灰混凝土停机坪与绿草坪之间（全陆地无水面）",
        "坐落于内陆机场深灰色沥青滑行道与宽阔水泥维修坪旁（全陆地无水面）",
        "位于内陆机场维修区连续灰白混凝土场坪中央（全陆地无水面）",
    ],
    "tower": [
        "位于内陆机场大片绿草坪与浅灰水泥停机坪交界处（全陆地无水面）",
        "坐落于内陆机场深灰沥青联络道与低矮航站附房旁（全陆地无水面）",
    ],
    "runway": [
        "贯穿整幅画面的机场浅灰色混凝土跑道，两侧紧邻齐平翠绿草坪",
        "贯穿整幅画面的机场深灰色沥青滑行道/跑道，两侧紧邻齐平黄绿草地",
    ],
}

CATEGORY_SPECS: dict[str, dict[str, Any]] = {
    "building": {
        "cn": "建筑物",
        "variants": [
            "两层浅黄色外墙配深灰色人字形坡屋顶与砖红小烟囱的欧式坡顶民居",
            "浅米白外墙配银灰色金属坡屋顶的沿海单层/两层独立住宅",
            "浅灰白外墙配深灰平屋顶与女儿墙的现代两层商业小楼",
            "红褐瓦双坡屋顶浅米色外墙居民住宅楼，白框门窗规整",
            "蓝白相间彩钢板工业小仓库，浅灰缓坡波纹金属屋顶",
        ],
        "D0_desc": (
            "中央主建筑本体100%完全完好：整片屋顶瓦片或金属屋面板平整密封连续，屋脊、檐口、女儿墙与四面外墙完好无损，"
            "绝无任何破洞、掀瓦、露梁或塌陷（哪怕周边地面存在散落残骸或倒伏树木，中央主建筑屋顶与外墙依然崭新完好）。"
        ),
        "D1_list": [
            (
                "仅对中央主建筑屋顶一侧做克制的局部轻度破损（严格轻度毁伤D1刻度，即使近景拍摄也清楚显示主体大部分完好）："
                "在屋顶单侧局部区域剥落或破开一小块不规则缺口（仅占整片屋顶面积约10%至18%），露出少量木板/局部檩条或局部小暗腔，"
                "其余82%至90%的大片屋顶瓦片、完整屋脊与四面承重外墙全部保持平整完整直立。"
            ),
            (
                "仅对中央主建筑屋顶檐口局部边角做克制的局部破损（严格轻度毁伤D1刻度，绝不扩大成半边揭顶）："
                "屋顶一角局部缺失约12%至18%的瓦片或屋面板，可见局部小块破口和翘起边缘，"
                "建筑其余超过82%的屋顶主体、屋脊与全部外墙结构完好连续无塌陷。"
            ),
        ],
        "D2_list": [
            (
                "对中央主建筑屋顶做明确的大面积揭顶结构重损（严格重度毁伤D2刻度）："
                "将屋顶整整一整个大坡面或中央超过50%至65%的瓦片与屋面板大面积彻底剥离缺失，大范围裸露出下方成排的木质梁架/木椽与室内空腔，"
                "局部横梁断裂参差，体现明显的整体屋盖重度破坏。"
            ),
            (
                "对中央主建筑做明确的严重塌陷解体（严格重度毁伤D2刻度）："
                "建筑超过60%的屋顶与承重墙体严重垮塌碎裂，室内格局与断裂梁柱大面积暴露，主体失去完整房屋结构形态。"
            ),
        ],
    },
    "aircraft": {
        "cn": "飞机",
        "variants": [
            "浅灰色F-22猛禽隐身战斗机，外倾双垂尾与菱形梯形主翼清晰",
            "深灰色F-35隐身战斗机，单发喷口与外倾双垂尾清晰",
            "浅灰色F-15重型战斗机，双直立垂尾与大型后掠主翼",
            "浅灰色F-16轻型战斗机，单垂尾气泡座舱与三角后掠翼",
            "蓝白灰数码迷彩Su-57战斗机，宽扁机身与双垂尾",
            "灰白迷彩Su-35战斗机，双发长机身与双直立垂尾",
        ],
        "D0_desc": (
            "飞机主体100%完全完好：左右主翼、机身、封闭座舱盖、双发尾喷口、平尾与垂尾全部对称完整连续，"
            "正常检修口盖线、迷彩涂装色块与发动机尾喷口自然暗灰金属做旧均属正常外观，绝无任何破口、撕裂、弯折或缺失。"
        ),
        "D1_list": [
            (
                "仅在飞机单侧尾翼或机翼外端制造一处克制的局部撕裂缺损（严格轻度毁伤D1刻度，哪怕近景特写也明确属于局部轻损）："
                "仅在一片垂尾后缘、单侧水平尾翼边缘或一侧主翼翼尖外端出现一小块不规则蒙皮撕裂缺口（占该翼面不到25%，占整机极小比例），露出少量内部灰暗翼肋，"
                "而整个机身主体、座舱盖、主翼根部承力梁、对侧机翼与大部分尾翼全部完整连续对齐。"
            ),
            (
                "仅在飞机单侧机翼表面或机背局部制造一处克制的局部蒙皮破洞（严格轻度毁伤D1刻度，绝不把机翼折断或把机身打散）："
                "在单侧主翼中部蒙皮或机背局部撕裂出一处边缘参差的局部破洞（宽度不超过单翼展长的20%），露出局部灰色筋条，"
                "其余整机结构、机翼主梁、座舱盖与全部尾翼均端正直立完好。"
            ),
        ],
        "D2_list": [
            (
                "制造干净明确的主翼承力结构严重折断卷曲（严格重度毁伤D2刻度，保持机翼与机身原有浅灰/迷彩干净涂装、无烟熏发黑）："
                "飞机一侧主翼从翼中段至翼根剧烈向上或向内折断卷曲约80度，主翼承力结构明显断开扭曲，折断处金属蒙皮撕裂露灰色翼梁，整机丧失完整翼面结构。"
            ),
            (
                "制造明确的座舱与前中机身大面积塌陷破损（严格重度毁伤D2刻度，无明火浓烟）："
                "飞机座舱盖完全破碎塌空、前中段机身大面积凹陷断裂露出宽大深暗内部框架，同时一侧主翼或尾部主结构严重折断错位。"
            ),
        ],
    },
    "vehicle": {
        "cn": "车辆",
        "variants": [
            "深蓝色四门轿车",
            "白色封闭厢式货车",
            "白色双排座皮卡车",
            "黄色大型工程自卸卡车",
            "深灰色城市SUV汽车",
        ],
        "D0_desc": (
            "中央主车辆本体100%完全完好：车顶、引擎盖、货厢、车门、风挡玻璃全部规整连续，四轮平稳着地，"
            "正常车窗反光与接地阴影自然，绝无破洞、凹陷或翻覆（哪怕周边地面散落树枝或杂物，中央车辆本身完好无损）。"
        ),
        "D1_list": [
            (
                "仅对车辆局部面板做克制的轻度破损（严格轻度毁伤D1刻度，整车四轮着地主体端正）："
                "仅在引擎盖一角、车顶局部或后货斗一侧出现一处面积约15%至22%的局部撞凹破口或金属撕裂缺口，"
                "整车四轮平稳着地、驾驶室主体框架、车门与超过80%车身外观保持规整完整。"
            ),
            (
                "仅对车顶局部小区域做克制的凹陷破洞（严格轻度毁伤D1刻度，绝不将整个车顶掀空）："
                "车顶偏一侧出现一小块局部凹陷破口（约占车顶面积15%至22%），露出少量内部灰暗衬板，"
                "车头引擎盖、前后风挡框架、四面车身与四轮均完整端正。"
            ),
        ],
        "D2_list": [
            (
                "制造明确的整车严重结构垮塌（严格重度毁伤D2刻度）："
                "车辆整个车顶与驾驶室/货厢超过55%大面积塌陷破碎缺失，车门脱落扭曲，内部座椅与底盘骨架大面积裸露，主体车架严重变形失稳。"
            ),
            (
                "制造明确的整车90度完全侧翻或四轮朝天翻覆（严格重度毁伤D2刻度）："
                "整辆车在原地完全向一侧90度翻倒在路面上，清晰露出底盘大梁、车桥与一排悬空轮胎，车身侧面与顶棚有明显挤压变形。"
            ),
        ],
    },
    "vessel": {
        "cn": "船只",
        "variants": [
            "黑红配色钢壳沿海渔船，带白色驾驶室与橙黄色船载吊臂",
            "白灰配色港务工作船，带矩形白色封闭驾驶舱与后甲板",
            "白色玻璃钢小型快艇，带双白色舷外机与开放式驾驶台",
            "蓝白船壳拖网渔船，带开放式后甲板与白色驾驶楼",
        ],
        "D0_desc": (
            "中央主船只本体100%完全完好：船壳、船舷、甲板、白色驾驶室、栏杆、吊臂与舷外机全部连续完整平正，"
            "甲板上正常的绞盘、缆绳与舱盖均属正常装备，绝无破口、塌陷或断裂。"
        ),
        "D1_list": [
            (
                "仅对船只驾驶室顶棚或单侧船舷做清晰醒目的局部破损（严格轻度毁伤D1刻度，即使中远俯拍也能一眼看出破口，同时整船主体完好）："
                "在船只驾驶室顶棚一侧或船舷后甲板处破开一处清晰醒目的不规则暗色缺口（约占甲板/顶棚面积16%至24%），钢板/木板边缘撕裂翘起并露出内部暗灰舱架，"
                "船体整体平正连续，其余78%以上船壳、甲板与驾驶室主体保持完整。"
            ),
            (
                "仅对后甲板局部做清晰醒目的局部破洞（严格轻度毁伤D1刻度，整船平正完整）："
                "后甲板中央偏一侧破开一块清晰不规则深色局部破口（占甲板约18%至25%），边缘翻卷露出舱内肋骨，"
                "驾驶舱、船首、两侧船壳与大部分甲板结构完整连续。"
            ),
        ],
        "D2_list": [
            (
                "制造干净克制的船体上部与甲板大面积结构重损（严格重度毁伤D2刻度，保持船身原有清晰涂装、无火焰浓烟与大面积黑渍）："
                "驾驶室顶盖与舱壁大半塌陷掀翻、中段甲板与船舷出现超过50%的大面积断裂塌空并暴露内部舱架，船体明显扭曲变形。"
            ),
        ],
    },
    "hangar": {
        "cn": "机库",
        "variants": [
            "大型深灰褐色平缓双坡屋顶矩形飞机机库，带中央主脊梁",
            "灰白色大跨度拱形金属屋顶大型飞机机库",
            "深灰彩钢板大跨度双联机场维修机库",
        ],
        "D0_desc": (
            "大型机库本体100%完全完好：整片大跨度金属屋顶面板平整连续封闭，屋脊、接缝与四周侧墙完好无损，"
            "正常屋面风化色差与分缝线不算损伤，绝无任何破洞或钢架外露。"
        ),
        "D1_list": [
            (
                "仅在大跨度机库屋顶局部制造一处克制的单一破洞（严格轻度毁伤D1刻度，周围大面积屋顶依然完整封闭）："
                "在广阔机库屋顶偏一侧破开一处占整座机库屋顶面积约14%至24%的局部不规则破洞，洞口内可见笔直完整的局部钢桁架梁与下方室内机坪地面，"
                "其余超过76%的大片屋顶面板、主屋脊与四周端墙全部完整封闭无垮塌。"
            ),
        ],
        "D2_list": [
            (
                "对机库屋顶做明确的大面积掀翻垮塌（严格重度毁伤D2刻度）："
                "机库屋顶超过55%至75%的大半跨屋面板彻底剥离消失，几乎整片大跨度内部钢桁架与多处断裂扭曲主梁大面积裸露，下方大片机坪水泥地面与散落碎片清晰可见。"
            ),
        ],
    },
    "tower": {
        "cn": "塔台",
        "variants": [
            "白灰色圆柱混凝土塔身配亮青蓝色多边形玻璃控制室的机场管制塔台",
            "白色八角混凝土塔身配蓝白相间玻璃指挥舱的管制塔台",
        ],
        "D0_desc": (
            "机场管制塔台100%完全完好：顶部控制室屋盖平整封闭，四周玻璃窗带与蓝白金属檐口连续完整，白色塔身洁净直立，绝无缺口、破洞或碎裂。"
        ),
        "D1_list": [
            (
                "仅对塔台顶部控制室一角屋盖或单面玻璃窗做克制的局部破损（严格轻度毁伤D1刻度）："
                "控制室屋顶一角或单面玻璃窗框出现占顶面/窗带约15%至22%的局部破口，其余近80%控制室顶盖、窗带与白色混凝土塔身完整洁白。"
            ),
        ],
        "D2_list": [
            (
                "对塔台顶部控制室做明确的大面积顶盖掀翻与窗带破损（严格重度毁伤D2刻度）："
                "塔台控制室超过55%的屋盖大块掀翻缺失、多面玻璃窗与外廊严重破损敞开，内部结构大范围裸露。"
            ),
        ],
    },
    "runway": {
        "cn": "跑道",
        "variants": [
            "贯穿画面的机场浅灰色混凝土主跑道，带清晰白色中线虚线与边线，道面空旷无飞机车辆",
            "贯穿画面的机场浅灰色混凝土滑行道，带清晰黄色引导实线与伸缩缝，道面空旷无飞机车辆",
        ],
        "D0_desc": (
            "跑道道面100%完全完好空旷：水泥或沥青道面平整连续，标线清晰，正常轮胎橡胶擦痕与伸缩缝不算损伤，绝无任何弹坑、裂洞或塌陷。"
        ),
        "D1_list": [
            (
                "仅在跑道一侧道面制造一处较小的局部浅坑（严格轻度毁伤D1刻度）："
                "在跑道道面偏一侧出现一个直径仅占跑道宽度约12%至18%的局部浅凹碎裂坑，周边有少量细裂纹，主标线与其余82%以上道面平整完好。"
            ),
        ],
        "D2_list": [
            (
                "在跑道中央压着中线制造大型深凹贯穿弹坑（严格重度毁伤D2刻度）："
                "在跑道正中形成一个横向占跑道宽度约40%至55%的宽大深凹塌陷弹坑，坑内布满破碎混凝土块与深灰土石、周围辐射多条粗裂缝，彻底切断跑道中线导致跑道失效。"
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


def track_schedule_for_category(cat: str, n: int) -> list[str]:
    """Allocate targeted V2 tracks according to each category's diagnosed error modes."""
    if n == 3:
        return ["cluttered_bg", "oblique_closeup", "boundary_cal"]
    if cat in ("building", "vehicle", "vessel"):
        # Strong anti-clutter coverage for RescueNet + oblique closeups + boundary calibration
        pool = ["cluttered_bg"] * 4 + ["oblique_closeup"] * 4 + ["boundary_cal"] * 2
    elif cat == "aircraft":
        # Heavy oblique closeup D1 coverage (fixes 5x aircraft D1->D2 closeup inflation) + boundary
        pool = ["oblique_closeup"] * 6 + ["boundary_cal"] * 3 + ["cluttered_bg"] * 1
    else:
        # hangar, tower, runway: oblique closeup + boundary calibration + light clutter
        pool = ["oblique_closeup"] * 4 + ["boundary_cal"] * 4 + ["cluttered_bg"] * 2
    out: list[str] = []
    while len(out) < n:
        out.extend(pool)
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
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cats = categories if categories else list(CATEGORY_SPECS.keys())
    params_sig = sha1_short(f"v2supp_{model_name}_{width}x{height}_out{output_resolution}_s{steps}")
    coverage_stats: dict[str, Any] = {}

    for ci, cat in enumerate(cats):
        spec = CATEGORY_SPECS[cat]
        variants = spec["variants"]
        n = groups_per_cat
        tracks = track_schedule_for_category(cat, n)

        seq_var = balanced_axis_sequence(list(range(len(variants))), n, random.Random(base_seed + ci * 991 + 11))
        seq_ori = balanced_axis_sequence(ORIENTATION_VARIANTS, n, random.Random(base_seed + ci * 991 + 29))
        seq_light = balanced_axis_sequence(LIGHTING_VARIANTS, n, random.Random(base_seed + ci * 991 + 47))
        seq_d1 = balanced_axis_sequence(list(range(len(spec["D1_list"]))), n, random.Random(base_seed + ci * 991 + 71))
        seq_d2 = balanced_axis_sequence(list(range(len(spec["D2_list"]))), n, random.Random(base_seed + ci * 991 + 97))
        rng_bg = random.Random(base_seed + ci * 991 + 131)

        track_cnt: Counter[str] = Counter()
        scale_cnt: Counter[str] = Counter()
        pitch_cnt: Counter[str] = Counter()

        for g in range(n):
            track = tracks[g]
            ps_choices = TRACK_PITCH_SCALE[track]
            pitch_key, pitch_desc, scale_key, scale_desc = ps_choices[g % len(ps_choices)]
            var_idx = seq_var[g]
            ori_key, ori_desc = seq_ori[g]
            lighting = seq_light[g]
            d1_idx = seq_d1[g]
            d2_idx = seq_d2[g]

            bg_pool = CLUTTERED_BACKGROUNDS[cat] if track == "cluttered_bg" else CLEAN_BACKGROUNDS[cat]
            bg_idx = g % len(bg_pool) if n <= len(bg_pool) else rng_bg.randrange(len(bg_pool))
            bg_desc = bg_pool[bg_idx]
            variant = variants[var_idx]

            track_cnt[track] += 1
            scale_cnt[scale_key] += 1
            pitch_cnt[pitch_key] += 1

            gid = f"v2s_{cat}_g{g + 1:02d}_{track}_{pitch_key}_{scale_key}"
            seed0 = base_seed + ci * 10000 + g * 100
            d0_id = f"{gid}_D0"
            if cat == "runway":
                runway_cam = (
                    "采用约72度至88度高俯角近垂直向下航拍宽阔空旷的机场跑道段，镜头朝向地面，跑道平整贯穿画面对角或两端，"
                    "画面上下左右四个边角全部被连绵草坪与跑道道面填满，与两侧草地完全齐平无缝相接，严禁低视角透视、严禁出现任何天空、云朵、地平线、机身或停放在跑道上的物体。"
                )
                d0_prompt = (
                    f"{COMMON_STYLE}{runway_cam}{lighting}"
                    f"画面内容：{variant}。周边环境：{bg_desc}。"
                    f"{spec['D0_desc']}跑道表面绝对空旷，禁止在跑道上绘制任何集装箱、机身、车辆、设备或立体障碍物。"
                )
            else:
                d0_prompt = (
                    f"{COMMON_STYLE}{pitch_desc}{scale_desc}{ori_desc}{lighting}"
                    f"拍摄中央主目标：{variant}。周边环境：{bg_desc}。"
                    f"{spec['D0_desc']}"
                )
            d0_sha1 = sha1_short(d0_prompt)
            rows.append({
                "id": d0_id,
                "group_id": gid,
                "track": track,
                "category": cat,
                "category_cn": spec["cn"],
                "variant_idx": var_idx,
                "bg_idx": bg_idx,
                "pitch": pitch_key,
                "orientation": ori_key,
                "scale": scale_key,
                "grade": "D0",
                "allow_partial_framing": scale_key == "closeup_part",
                "cluttered_bg": track == "cluttered_bg",
                "mode": "text_to_image",
                "reference_id": None,
                "seed": seed0,
                "file": f"images/{cat}/{d0_id}.png",
                "prompt": d0_prompt,
                "prompt_sha1": d0_sha1,
                "ref_prompt_sha1": d0_sha1,
                "params_sig": params_sig,
                "status": "pending",
            })

            for gi, (grade, d_idx) in enumerate((("D1", d1_idx), ("D2", d2_idx)), start=1):
                rid = f"{gid}_{grade}"
                dmg_desc = spec[f"{grade}_list"][d_idx]
                edit_prompt = (
                    f"严格保持输入参考图像的相机机位、拍摄俯角、构图取景范围、目标位置朝向、光照阴影与周边地面/水面环境像素级一致，"
                    f"绝不旋转、缩放、平移镜头或改动周边背景；仅对画面中央主目标本体做如下物理结构编辑：{dmg_desc}"
                    f"其余所有未提及区域与周边环境保持完全不变，无文字、无水印、无边框。"
                )
                rows.append({
                    "id": rid,
                    "group_id": gid,
                    "track": track,
                    "category": cat,
                    "category_cn": spec["cn"],
                    "variant_idx": var_idx,
                    "bg_idx": bg_idx,
                    "pitch": pitch_key,
                    "orientation": ori_key,
                    "scale": scale_key,
                    "grade": grade,
                    "allow_partial_framing": scale_key == "closeup_part",
                    "cluttered_bg": track == "cluttered_bg",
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
                })

        coverage_stats[cat] = {
            "groups": n,
            "tracks": dict(track_cnt),
            "scales": dict(scale_cnt),
            "pitches": dict(pitch_cnt),
        }

    # Interleave across categories by group index so partial progress covers all categories
    by_gid: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_gid.setdefault(r["group_id"], []).append(r)
    ordered_rows: list[dict[str, Any]] = []
    for g in range(groups_per_cat):
        for cat in cats:
            prefix = f"v2s_{cat}_g{g + 1:02d}_"
            for gid, grp in by_gid.items():
                if gid.startswith(prefix):
                    ordered_rows.extend(grp)
                    break

    return ordered_rows, coverage_stats


def stitch_pilot_sheets(out_dir: Path, rows: list[dict[str, Any]]) -> list[Path]:
    from PIL import Image, ImageDraw

    groups: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        if r.get("status") == "complete":
            groups.setdefault(r["group_id"], {})[r["grade"]] = r

    ordered_gids = sorted(groups.keys(), key=lambda gid: (groups[gid]["D0"]["track"], groups[gid]["D0"]["category"], gid))
    sheets_spec = [
        ("pilot_v2_cluttered.jpg", [g for g in ordered_gids if groups[g]["D0"]["track"] == "cluttered_bg"]),
        ("pilot_v2_oblique_closeup.jpg", [g for g in ordered_gids if groups[g]["D0"]["track"] == "oblique_closeup"]),
        ("pilot_v2_boundary_cal.jpg", [g for g in ordered_gids if groups[g]["D0"]["track"] == "boundary_cal"]),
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
            row_label = f"{s0['track'].upper()} | {s0['category'].upper()} | {gid} | pitch={s0['pitch']} scale={s0['scale']}"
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
    )
    for cat in (cats or list(CATEGORY_SPECS.keys())):
        (out_dir / "images" / cat).mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.json"
    status_path = out_dir / "generation_status.json"
    atomic_write_json(out_dir / "generation_requests.json", rows)
    atomic_write_json(out_dir / "coverage_stats.json", cov)
    print("V2_SUPP_COVERAGE", json.dumps(cov, ensure_ascii=False), flush=True)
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
    print(f"V2_SUPP_PLAN total={total} already_complete={completed_init} res={args.width}x{args.height} steps={args.steps}", flush=True)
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
        print(f"QWEN_IMAGE21_READY load_s={round(time.time()-t_load, 2)} mem_gb={round(torch.cuda.memory_allocated()/1e9, 2)}", flush=True)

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
                    "batch": "v2_supp",
                    "completed": completed_after,
                    "total": total,
                    "source_ue_images": False,
                    "source_rescuenet_images": False,
                    "records": rows,
                    "updated_at": stamp(),
                },
            )
            generated += 1
            if completed_after % 9 == 0 or completed_after == total:
                print(f"V2_SUPP_PROGRESS {completed_after}/{total} last={current['id']} elapsed_s={elapsed}", flush=True)

    completed_final = sum(1 for r in rows if r["status"] == "complete")
    atomic_write_json(status_path, {"status": "complete" if completed_final == total else "partial", "completed": completed_final, "total": total, "updated_at": stamp()})
    if args.stitch_sheets:
        sheets = stitch_pilot_sheets(out_dir, rows)
        print("V2_SUPP_SHEETS", [str(s) for s in sheets], flush=True)
    print(f"V2_SUPP_DONE {completed_final}/{total}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups-per-cat", type=int, default=3)
    ap.add_argument("--categories", type=str, default="")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--output-resolution", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=202612179)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--stitch-sheets", action="store_true")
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
