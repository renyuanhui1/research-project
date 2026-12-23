#!/usr/bin/env python3
"""Batch-2 external multi-scale high-oblique/nadir damage generator (630 images).

Strictly external (zero UE images, fresh seed 202612159, distinct directory full_v2).
Specifically engineered from Batch-1 30m_crop diagnostics to:
1. Increase 30m mid-range share (53%) while keeping high pitch (>=52°) and 6 orientations;
2. Greatly diversify fine/localized D1 morphologies (horizontal/vertical tail missing,
   nose damage, wingtip/edge tears, vessel hull/deck edge breaches, forklift/compact cars,
   tower cornice notch, flat-roof commercial corner breach) to cut D1->D0 misses;
3. Eliminate runway floating-slab/water/white-backdrop artifacts by enforcing continuous
   full-frame runway extending off both edges flanked by green airfield grass.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import time
import traceback
from pathlib import Path
from typing import Any


DEFAULT_MODEL_DIR = Path("/data/ryh2025/local/models/Qwen-Image-2.1")
DEFAULT_OUT_DIR = Path("/data/ryh2025/research-project/datasets/20261215_qwen_img21_multiscale/full_v2")

COMMON_STYLE = (
    "高空航拍实景照片，画面完全被目标顶面与周围连绵地面或水面填满，画面中不出现天空、地平线或拍摄机身。"
    "均匀清亮的白天自然日光，干净清爽的三维实景建模航拍质感，表面材质与漆色干净整洁、边缘利落；"
    "无文字、无水印、无红框箭头、无拼图。输出完整不透明彩色照片。"
)

PITCH_SPECS = {
    "nadir": {
        "label": "正俯视",
        "desc": "采用约82度至90度近垂直正上方俯视角度拍摄，正对目标正顶面，完全无侧面透视倾斜，呈现标准航拍正射顶视图。",
    },
    "high_oblique": {
        "label": "高斜俯",
        "desc": "采用约60度至70度高俯角斜向下俯视拍摄，以目标顶面为主、同时可见少量一侧立面。",
    },
    "oblique_55": {
        "label": "高斜俯(55°)",
        "desc": "采用约52度至60度较高俯角向下俯视拍摄，机位明显高于目标顶部，以俯视顶面为主、仅带出适度侧面，绝不低机位平视。",
    },
}

ORIENTATION_VARIANTS = [
    ("horiz_right", "主体长轴呈水平横向摆放，主朝向指向画面右侧。"),
    ("horiz_left", "主体长轴呈水平横向摆放，主朝向指向画面左侧。"),
    ("vert_up", "主体长轴呈竖直纵向摆放，主朝向指向画面正上方。"),
    ("vert_down", "主体长轴呈竖直纵向摆放，主朝向指向画面正下方。"),
    ("diag_ur", "主体呈对角斜向摆放，主朝向指向画面右上方。"),
    ("diag_ul", "主体呈对角斜向摆放，主朝向指向画面左上方。"),
]

SCALE_SPECS = {
    "high_far": {
        "label": "高空远俯(60m)",
        "camera_desc": (
            "高空约65至90米标准镜头远距航拍，无畸变、线条笔直，视野极其开阔，"
            "画面中央主目标占画面宽度的约14%至22%，四周超过78%为连绵的该场景专属地面或水面环境。"
        ),
    },
    "midrange_30m": {
        "label": "高空中距(30m)",
        "camera_desc": (
            "高空约30至45米标准镜头航拍，无畸变、线条笔直，机位高、视野宽广，"
            "完整目标居中占画面宽度的约22%至34%，四周保留宽阔周边环境背景。"
        ),
    },
    "midnear_20m": {
        "label": "中高俯拍(20m)",
        "camera_desc": (
            "高空约18至26米标准镜头航拍，无畸变，机位明显高于目标顶部，"
            "完整目标居中占画面宽度的约30%至42%，四周保留宽裕地面或水面留白。"
        ),
    },
}

LIGHTING_VARIANTS = [
    "均匀晴朗白天日光，清晰适度的斜向接地阴影。",
    "明亮柔和白天散射光，屋面、金属与水泥材质层次分明。",
    "高角度自然日光，表面明暗干净清透，色彩还原真实。",
    "略偏斜白天日光，结构檐口与破口边缘投影立体清晰。",
]

CATEGORY_SPECS: dict[str, dict[str, Any]] = {
    "building": {
        "cn": "建筑物",
        "variants": [
            "沿海街区两层浅灰白平屋顶商业楼，屋顶四周有规整浅色女儿墙与商铺雨棚，周边为平缓绿草地与灰白街道",
            "海港工业区深灰黑色大跨度波纹金属双坡屋顶仓库，灰色混凝土地面、浅灰道路与绿草地包围",
            "海港小镇两层浅黄外墙深灰人字形坡屋顶民居，带砖红小烟囱与周边零星邻屋及弯曲水泥路",
            "港区蓝白相间工业彩钢板厂房，浅灰平缓波纹屋顶带规整白色采光条，四周为水泥场地与草坪",
            "沿海小镇浅灰外墙红褐瓦双坡屋顶二层住宅楼，规整窗格与周围草坪街道",
            "码头旁单层深绿波纹顶矩形储物仓库，带门前灰色混凝土装卸空地与绿草地",
        ],
        "D0_clean": (
            "建筑完全完好：整片屋顶板材与瓦片平整连续，女儿墙、屋脊、外墙与门窗完好无损，无任何破洞、缺口或塌陷。"
        ),
        "D0_hard_neg": (
            "建筑完全完好，但带有真实航拍正常视觉细节：屋面波纹分缝线清晰、屋檐与小烟囱投下深色阴影、屋顶带规整采光条或通风罩。"
            "全部屋面与墙体完全封闭连续，没有任何破洞或撕裂。"
        ),
        "D1_list": [
            (
                "仅对平屋顶或坡屋顶一角做清晰明显的局部结构破损（轻度毁伤D1刻度，外墙和周边保持干净）："
                "在屋顶一角与女儿墙/檐口交界处明显塌缺破开一块不规则破口（约占整片屋面面积的14%至22%），露出局部断裂板材与深色室内暗腔，"
                "其余80%屋顶和四面外墙依然完整直立。"
            ),
            (
                "仅对深色波纹屋顶一侧靠近屋脊处做清晰局部破损（轻度毁伤D1刻度，其余屋面保持干净）："
                "屋顶单侧破开一个边缘参差清晰的不规则洞口（约占整片屋面面积的15%至24%），露出下方浅色木椽或钢檩条与暗腔，"
                "另一侧坡面与其余绝大部分屋面完整连续。"
            ),
            (
                "仅对屋顶边缘局部做清晰凹陷撕裂破损（轻度毁伤D1刻度，建筑主体保持干净完整）："
                "建筑屋面靠近长边一侧出现一处明显局部塌陷缺口（约占屋顶面积的16%至25%），边缘瓦片/铁皮卷曲外翻，"
                "其余超过75%的屋面与四面承重外墙保持连续完好。"
            ),
        ],
        "D2_list": [
            (
                "仅对屋顶做干净克制的大面积结构掀开（实景D2刻度，外墙和地面保持干净清爽、无烟熏污渍）："
                "将屋顶其中一整个坡面或中央约45%至55%的瓦片整齐剥离缺失，露出下方排列规整的浅木色木椽与屋架横梁及室内空间，"
                "另一侧坡屋顶与四面外墙依然完整干净直立。"
            ),
            (
                "对仓库或平顶楼屋顶做干净克制的大面积塌空缺失（实景D2刻度，外墙底框与地面保持干净清爽、无烟熏污渍）："
                "建筑屋顶约50%至65%的屋面板彻底缺失敞开，大范围裸露内部空旷水泥地板、室内隔墙与断裂横梁，四面外墙轮廓依然清晰直立。"
            ),
        ],
    },
    "vessel": {
        "cn": "船只",
        "variants": [
            "停泊在蓝绿色带柔和波纹港口水面、靠近木板码头的黑红配色钢壳渔船，带白色驾驶楼与橙黄色起重吊臂",
            "停泊在蓝绿色港池水面的白色近海小型渔船/快艇，带后甲板、白色驾驶舱与船尾双舷外机",
            "搁浅停在平坦浅褐黄色干沙滩上的白色玻璃钢工作艇，带矩形白色封闭驾驶室与后甲板",
            "停在蓝绿色海面上的蓝白船壳双层拖网渔船，后甲板宽阔清晰、带白色驾驶楼与栏杆",
            "停在浅褐黄色干沙滩岸边上的深红黑配色钢壳拖网渔船，带黄色烟囱、驾驶室与甲板绞盘",
            "停泊在蓝绿港口水面防波堤旁的深灰蓝船壳港务工作船，带橙色救生设施与白色驾驶楼",
        ],
        "D0_clean": (
            "船只完全完好：船壳、船舷、甲板、驾驶室、栏杆、吊臂与舷外机全部连续完整，船体平正，无任何破洞、凹陷或撕裂。"
        ),
        "D0_hard_neg": (
            "船只完全完好，但甲板带有真实正常装备与阴影：整齐放置黑色绳索、深色防滑甲板垫、绞盘、橙色吊臂与驾驶楼斜影。"
            "船体、甲板与驾驶室结构完全封闭连续，绝无任何破洞或坍塌。"
        ),
        "D1_list": [
            (
                "仅对后甲板或船舱做清晰显眼的局部结构破损（轻度毁伤D1刻度，保持船体干净原涂装，30米俯拍一眼清晰可见）："
                "船体后甲板中央或偏一侧明显破开一个清晰的深黑色不规则塌陷洞口（约占甲板面积的22%至30%），钢板边缘撕裂卷起露深黑舱内空腔，"
                "船身平正、驾驶室与其余72%船体完好连贯。"
            ),
            (
                "仅对驾驶室顶棚一侧做清晰局部破损（轻度毁伤D1刻度，保持船身原涂装干净）："
                "白色驾驶室顶棚偏一侧破开一块清晰醒目的深色不规则缺口（约占驾驶室顶面25%至35%），露出内部舱架与断边，"
                "船只保持平正完整，船壳与前后甲板完好无损。"
            ),
            (
                "仅对单侧船舷中段做清晰撞凹撕裂破损（轻度毁伤D1刻度，保留船体干净原漆色）："
                "船只单侧船舷中部向内明显撞凹并撕裂开一处占局部20%至28%的清晰破口与折弯变形，旁边甲板局部翘起，"
                "另一侧船舷、船首船尾与驾驶室保持完整平正。"
            ),
        ],
        "D2_list": [
            (
                "对驾驶室与中段甲板做干净克制的较大结构破损（实景D2刻度，保持船身原有鲜明漆色与清澈水面/沙滩、无烧灼发黑）："
                "驾驶室顶棚与舱壁大块塌陷掀开、中段甲板与单侧船舷出现占甲板约45%至55%的宽大撕裂凹陷破口并露出舱内钢架，"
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
            "停在大片灰色水泥停车场白色车位内的深蓝色四门轿车，周围整齐停放着几辆其他颜色完好小汽车与皮卡",
            "停在灰色双车道沥青公路上、路旁为绿草地与欧式民居的白色封闭厢式货车",
            "停在绿草地旁浅灰弯曲水泥路上的白色双排座皮卡车，敞开后货斗轮廓清晰",
            "停在灰色公路与草坪交界处的黄色大型工程自卸卡车，宽大黄色货斗与黑色粗轮胎",
            "停在灰色水泥码头场地上的黄黑配色小型工业叉车，前方双货叉与黑色防滚顶架清晰，旁边有货棚边缘",
            "停在灰色水泥停车场或道路旁的深蓝色城市SUV汽车，车顶与前后窗轮廓规整",
        ],
        "D0_clean": (
            "车辆完全完好：车顶、引擎盖、货厢、车门、风挡玻璃或叉车货架全部规整连续，四轮平稳着地，无凹陷、无破洞、无倾斜。"
        ),
        "D0_hard_neg": (
            "车辆完全完好，但带有真实俯拍常见细节：车窗玻璃深色反光、货斗内阴影明显、车身旁有斜向接地黑影与白色车位线。"
            "整车外板、车顶与玻璃均完好无损，绝无破口或翻覆。"
        ),
        "D1_list": [
            (
                "仅对车顶或货厢顶做清晰局部破损（轻度毁伤D1刻度，车身漆面保持干净）："
                "车顶或白色货厢顶部中央破开一个清晰的深色不规则洞口（约占车顶面积的20%至30%），顶板边缘撕裂翘起露出车内暗腔，"
                "车辆四轮平稳着地、车头与车身主体轮廓完整端正。"
            ),
            (
                "仅对引擎盖与单侧车门做清晰局部撞损（轻度毁伤D1刻度，车身漆面保持干净）："
                "车辆前部引擎盖与前风挡一侧明显撞凹撕裂开一口子，旁落一两块原色脱落车门板件，"
                "车辆四轮正常着地，车顶与后半车身完好规整。"
            ),
            (
                "仅对后货斗或车顶一侧做清晰局部凹裂破损（轻度毁伤D1刻度，保持干净漆面）："
                "车辆后部货厢边缘或叉车顶部护架一侧明显撞弯断裂并破开一处局部缺口，旁落一两块小部件，"
                "整车依然平稳直立、主体车架完好。"
            ),
        ],
        "D2_list": [
            (
                "保持原车辆干净的车身漆面、规整车头驾驶室、四轮着地状态与干净灰色路面严格不变，仅对车顶/货厢做干净克制的较大破损（实景D2刻度，绝无碎渣满地、绝无熏黑）："
                "将车厢或车身顶部约45%至55%的顶板整齐破开塌陷缺失（范围明显大于D1单处小洞，露出干净的车内灰色空腔与座椅），"
                "车头驾驶室、前后车轮及左右两侧厢壁主体依然规整干净直立，路面保持干净。"
            ),
            (
                "保持原车辆干净的车身漆面与干净灰色路面严格不变，制造干净克制的整车侧翻状态（实景D2刻度，车身整体规整、无爆炸碎裂、路面干净）："
                "将这辆车干干净净地向一侧90度完全侧翻倒在道路或停车场地面上，清楚露出整洁的底盘大梁、车底桥架与一排明显朝向一侧悬空的黑色轮胎，"
                "车身漆面与框架基本保持原样，仅车顶边缘有轻微挤压凹陷，路面干净无碎渣。"
            ),
        ],
    },
    "aircraft": {
        "cn": "飞机",
        "variants": [
            "停在机场大片浅灰色混凝土停机坪（带清晰黄色停机引导线与水泥板接缝）上的浅灰色F-22猛禽隐身战斗机，双发外倾双垂尾与菱形机翼清晰",
            "停在浅灰混凝土停机坪黄色标线旁的深灰色F-35隐身战斗机，单发大喷口、外倾双垂尾与清晰菱形主翼",
            "停在机场灰色混凝土停机位上的浅灰色F-15重型战斗机，双发双直立垂尾与大型后掠机翼，旁边可见绿草坪边缘",
            "停在浅灰混凝土机坪黄色标线内的浅灰色F-16轻型战斗机，单发单垂尾、气泡座舱与后掠三角翼",
            "停在机场水泥停机坪上的浅灰色A-10攻击机，宽大平直长机翼、后机身两侧高置双发动机短舱与H形双垂尾特征鲜明",
            "停在浅灰混凝土停机坪上的蓝白灰数码迷彩Su-57隐身战斗机，宽扁升力体机身与外倾双垂尾清晰",
            "停在机场浅灰混凝土机坪上的灰白迷彩Su-35重型战斗机，双发长机身、大后掠主翼与双直立垂尾",
            "停在机场水泥停机坪黄色标线内的灰白涂装MiG-29战斗机，双发边条翼与微外倾双垂尾清晰",
        ],
        "D0_clean": (
            "飞机完全完好：左右主翼、机身、封闭座舱盖、双发尾喷口、平尾与垂尾全部连接完整，浅灰或迷彩蒙皮平整，停放端正无破损。"
        ),
        "D0_hard_neg": (
            "飞机完全完好，但带有真实停机坪服役纹理：机身有清晰的检修口盖分缝线、发动机尾喷口附近有自然暗灰色金属阴影、"
            "机身与机翼在浅灰水泥坪上投下明显深色斜影。全部机翼、机身、座舱与尾翼均完整连续，绝无破口、弯折或缺失。"
        ),
        "D1_list": [
            (
                "制造一处清晰明确、30米俯拍一眼可见的局部机翼/机背破口（实景D1刻度，蒙皮保持干净浅灰/迷彩无烧黑）："
                "在单侧主翼中部或后机身背部破开一个清晰的深色不规则撕裂洞口（尺寸约占单侧机翼面积的22%至30%，露出内部灰色翼肋骨架），"
                "另一侧主翼、机头、座舱盖、翼根主梁与尾翼均保持完整端正。"
            ),
            (
                "制造一处一眼清晰可见的局部机头雷达罩破损（实景D1刻度，机身其余部分干净完整）："
                "飞机机头前端雷达罩明显撞裂破损缺失一角，清楚露出内部深灰色雷达天线支架与参差断边，"
                "而左右两片主翼、座舱、中后机身与全部尾翼依然完整端正停在机坪上。"
            ),
            (
                "制造一处一眼清晰可见的单侧尾翼缺损（实景D1刻度，机身与双主翼完全干净完整）："
                "飞机左侧水平尾翼（或单侧垂直尾翼）从根部明显断裂缺失，断口清晰可见少量金属断边且旁边水泥坪散落一小片断尾，"
                "而整架机身、机头座舱、左右两片完整主翼和另一侧尾翼均保持端正完整。"
            ),
            (
                "制造一处一眼清晰可见的单侧翼尖/机翼后缘局部破损（实景D1刻度，整机蒙皮干净）："
                "飞机右侧主翼外段后缘撕裂缺损一大块（约占该翼面20%至28%，露出内部灰色翼梁断边），"
                "机身主体、座舱、左侧完整主翼与尾翼均完好连接。"
            ),
        ],
        "D2_list": [
            (
                "制造一眼明确的干净主翼折弯加机背大破损（实景D2刻度，全机浅灰/迷彩蒙皮和地面保持干净整洁、无任何发黑污渍）："
                "使飞机一侧主翼在翼中段明显向上90度折弯卷曲折叠翘起，同时座舱后方机背大面积塌陷敞开露出灰色内部框架，"
                "整机停在原停机坪上，涂装干净清晰但主结构已明显失效。"
            ),
            (
                "制造一眼明确的干净座舱与中前机身大面积塌陷（实景D2刻度，全机蒙皮和水泥地面保持干净、无发黑污渍）："
                "飞机座舱盖破碎缺失、前中段机身顶部大面积塌陷凹空露出宽大深灰内部机舱框架，同时一侧主翼外段断裂错位落在旁边停机坪上，"
                "其余机身轮廓仍清晰保持原浅灰或迷彩涂装。"
            ),
        ],
    },
    "hangar": {
        "cn": "机库",
        "variants": [
            "机场浅灰停机坪旁的大型深灰褐色平缓双坡屋顶矩形机库，屋顶中央有清晰黑色主脊梁与浅色网格分缝，两侧为水泥跑道与绿草地",
            "机场停机坪边的灰白色大跨度拱形金属屋顶飞机机库，端墙灰白规整，前方为带黄色标线的混凝土机坪",
            "机场维修区大片深灰彩钢缓坡屋顶矩形双联机库，周围是灰色联络道、黄色滑行线与绿草地",
            "大型机场浅灰褐色金属板屋顶方正机库，屋面有规整纵向接缝，四周为开阔水泥停机坪与草坪",
        ],
        "D0_clean": (
            "机库完全完好：整片灰褐色或灰白色金属屋顶面板平整封闭，屋脊与侧墙结构连续完整，无任何破洞、屋板缺失或钢架外露。"
        ),
        "D0_hard_neg": (
            "机库完全完好，但大面积屋顶带有真实风化与拼接纹理：屋面金属板有均匀的浅褐色风化色差与清晰规则的屋顶接缝线。"
            "整个屋顶板材完全封闭连续，没有任何穿孔、塌陷或露出的内部空腔。"
        ),
        "D1_list": [
            (
                "仅对机库屋顶做一处清晰的局部破口（实景D1刻度，屋面和地面保持干净）："
                "在机库屋顶一侧破开一块清晰可见的不规则洞口（约占整片屋顶面积的14%至24%），缺失屋板下清楚露出局部钢桁架梁与下方水泥地面，"
                "其余76%至86%屋顶面板与主结构完整封闭。"
            ),
            (
                "仅对机库屋顶靠近端墙边缘做一处局部破口（实景D1刻度，其余屋面保持干净）："
                "屋顶靠大门一侧破开一块占整片屋顶约15%至24%的清晰缺口，露出局部钢梁和内部机坪黄线，其余大片屋顶完整平顺。"
            ),
        ],
        "D2_list": [
            (
                "将机库屋面板做干净克制的大块缺失处理（实景D2刻度，屋架与室内地面保持干净浅灰/钢色、无黑灰脏污）："
                "机库屋顶中央及一侧约45%至60%的灰褐色屋面板整齐缺失敞开，清楚露出下方笔直规整的浅灰钢桁架横梁与干净明亮的室内水泥地面及标线，"
                "四周外墙、端墙与其余40%至55%屋面板依然平整完好。"
            ),
            (
                "将机库两侧对称大片屋面板做干净缺失处理（实景D2刻度，钢梁和地面保持干净清爽、无黑灰污渍）："
                "机库屋顶中段约55%至70%的屋面板完全揭开缺失，清晰露出纵横交错的干净金属桁架主梁、一根局部弯折的钢梁和下方完整干净的机库水泥停机坪，"
                "四周墙体端墙依然规整直立。"
            ),
        ],
    },
    "tower": {
        "cn": "塔台",
        "variants": [
            "高空俯视视角下位于机场大片绿草坪与灰色水泥停机坪交界处的白灰色圆柱混凝土塔身配亮青蓝色多边形玻璃控制室的管制塔台，塔顶盖面积宽阔醒目、底部带浅灰小附房",
            "高空俯视视角下位于机场开阔停机坪旁的白色八角混凝土塔身配蓝白相间控制舱玻璃窗带的空中交通管制塔台，四周是大片绿草地与灰白跑道联络道",
            "高空俯视视角下位于机场大片灰色水泥地与草坪间的白灰立柱配深蓝金属檐口宽大玻璃指挥舱的现代塔台，塔顶灰白平屋盖清晰可见",
            "高空俯视视角下位于机场内浅灰白色方柱塔身配青蓝色双层玻璃观察控制舱的管制塔台，周围可见大面积停机坪道路与绿色草坪",
        ],
        "D0_clean": (
            "塔台完全完好：顶部青蓝色/蓝白金属控制室屋盖平整封闭，四周深色玻璃观察窗与白框完整，白色混凝土塔身立柱与底层附房完好无损。"
        ),
        "D0_hard_neg": (
            "塔台完全完好，但带有真实俯拍光影细节：控制室蓝色檐口与立柱在下方绿草坪和水泥地上投下明显深色投影，玻璃窗呈现深色反光与规整窗格竖条，"
            "塔顶有规整小天线设备。顶盖、窗带与塔身完全连续封闭，绝无缺口破损。"
        ),
        "D1_list": [
            (
                "仅对塔台顶部控制室做一处清晰局部破损（实景D1刻度，白塔身保持洁净）："
                "控制室顶盖边缘一侧与相邻玻璃窗带明显破损缺口变形（约占控制室顶部与外围面积的18%至26%），露出局部撕裂蓝白边与内部深色暗腔，"
                "其余74%至82%控制室顶盖、窗带与白色混凝土塔身依然完整洁白。"
            ),
            (
                "仅对控制室屋顶一侧做清晰穿孔破损（实景D1刻度，白塔身保持洁净）："
                "塔台蓝色顶盖偏一侧破开一块占顶面约20%至28%的深色不规则破洞，边缘金属卷起并露出内部暗腔骨架，其余顶盖、全部玻璃窗带和白塔身完好无损。"
            ),
        ],
        "D2_list": [
            (
                "对顶部控制室做干净克制的较大结构破损（实景D2刻度，白塔身与草地保持洁净无黑渍）："
                "塔台顶部青蓝色控制室顶盖大片撕裂掀开缺失约45%至55%（边缘金属板明显不规则弯折翘起），相邻两到三面玻璃窗框破损敞开露出破碎断裂的室内顶梁与控制台，"
                "其余半边青蓝顶盖和下部白色混凝土塔身依然完整洁白直立。"
            ),
            (
                "对控制室大半屋盖与外廊做干净结构缺失（实景D2刻度，塔身与地面保持干净无黑渍）："
                "塔台控制室超过55%的顶盖与一侧蓝色围护壁板大块不规则断裂缺失、内部断裂梁架和室内空间大范围裸露，白色塔身依然洁白直立于草坪水泥坪上。"
            ),
        ],
    },
    "runway": {
        "cn": "跑道",
        "variants": [
            "机场宽阔的浅灰色混凝土主跑道道面沿画面完整贯通并延伸至画面两侧边缘之外，带有清晰白色中线虚线、跑道边线与淡淡胎痕，跑道两侧紧邻连绵大片深绿色机场草坪，绝无任何水面或空白背景",
            "机场浅灰色混凝土滑行道沿画面完整贯通并延伸出画面两端边界，道面中央有清晰黄色引导实线与红白边线，两侧为连绵绿色草地与水泥停机坪，道面空旷无飞机车辆、绝无水面或空白背景",
            "机场深灰色沥青跑道段沿画面完整贯通延伸至画幅边缘之外，带有醒目白色跑道中心线与道肩标线，两侧紧邻广阔机场绿草地与联络道，道面空旷无任何飞机车辆、绝无水面或空白背景",
            "机场宽阔浅灰色水泥滑行道沿画面贯通延伸出画幅两端，带清晰黄色引导中线与规整水泥板块接缝，两侧是连绵水泥道肩与绿色机场草坪，道面空旷干净、绝无水面或空白背景",
        ],
        "D0_clean": (
            "跑道道面完全完好空旷：水泥或沥青表面平整连续，白色或黄色标线清晰完整，无任何弹坑、碎裂或塌陷，道面上没有任何飞机、车辆或无人机。"
        ),
        "D0_hard_neg": (
            "跑道道面完全完好空旷，但带有真实机场使用纹理：道面上有明显的黑色飞机轮胎接地橡胶摩擦痕迹、规整的纵向和横向水泥伸缩缝与自然干湿色差。"
            "整个道面完全平整连续，绝无凹坑、碎裂坑洞或隆起，道面上没有任何飞机或车辆。"
        ),
        "D1_list": [
            (
                "保持跑道贯通延伸出画面边界与两侧绿草坪严格不变，道面空旷无飞机车辆，仅制造一处清晰的局部浅弹坑（实景D1刻度，坑底干净灰褐）："
                "在道面中央偏一侧形成一个清晰的圆形灰褐色凹陷浅坑（直径约占跑道宽度的15%至22%），坑缘周边辐射出清晰黑色细裂纹与少量灰白碎水泥渣，其余78%以上道面平整完好。"
            ),
            (
                "保持跑道贯通延伸出画面边界与两侧绿草坪严格不变，道面空旷无飞机车辆，制造一处清晰的局部道面碎裂剥落坑（实景D1刻度）："
                "跑道水泥板接缝旁出现一处占道宽约16%至24%的不规则浅坑与放射状裂纹，露浅灰褐碎石层，主标线大部分保持连续。"
            ),
        ],
        "D2_list": [
            (
                "保持跑道贯通延伸出画面边界与两侧绿草坪严格不变，道面空旷无飞机车辆，制造实景刻度的跑道重度弹坑（克制真实、坑底干净浅灰褐）："
                "在跑道中央压着白色或黄色中线形成一个中等偏大的清晰凹陷弹坑（直径横向占跑道宽度的约34%至44%），坑内为浅灰褐色碎水泥块与浅土层，"
                "坑口边缘有清晰的辐射裂缝和翘起水泥碎片，切断中线，其余道面平整干净。"
            ),
            (
                "保持跑道贯通延伸出画面边界与两侧绿草坪严格不变，道面空旷无飞机车辆，制造实景刻度的双弹坑重度破损（克制真实、无烧黑）："
                "跑道中央沿中线紧邻出现两个明显的中型浅灰褐色凹陷弹坑（合计影响约42%至52%道面有效宽度），坑间混凝土板断裂错位并伴随辐射裂纹，切断标线。"
            ),
        ],
    },
}


def stamp() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def build_requests(groups_per_cat: int, base_seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    pitch_cycle = ["nadir", "high_oblique", "oblique_55"]
    # Batch-2 focuses heavily on 30m (8/15 = 53.3%), 20m (4/15 = 26.7%), 60m (3/15 = 20.0%)
    scale_cycle = ["midrange_30m"] * 8 + ["midnear_20m"] * 4 + ["high_far"] * 3
    cats = list(CATEGORY_SPECS.keys())

    for g in range(groups_per_cat):
        for ci, cat in enumerate(cats):
            spec = CATEGORY_SPECS[cat]
            variants = spec["variants"]
            pitch_key = pitch_cycle[(g + ci * 2) % len(pitch_cycle)]
            ori_key, ori_desc = ORIENTATION_VARIANTS[(g * 5 + ci + 1) % len(ORIENTATION_VARIANTS)]
            scale_key = scale_cycle[(g + ci) % len(scale_cycle)]
            pitch_desc = PITCH_SPECS[pitch_key]["desc"]
            scale_desc = SCALE_SPECS[scale_key]["camera_desc"]
            variant = variants[(g + ci) % len(variants)]
            lighting = LIGHTING_VARIANTS[(ci + g + 1) % len(LIGHTING_VARIANTS)]
            # 40% hard-negative D0 in Batch-2 (Batch-1 already has 60%) to avoid overly conservative D1->D0
            use_hard_neg = (g % 5) in (0, 3)

            gid = f"b2_{cat}_g{g + 1:02d}_{pitch_key}_{ori_key}_{scale_key}"
            seed0 = base_seed + ci * 10000 + g * 100
            d0_id = f"{gid}_D0"
            d0_prompt = (
                f"{COMMON_STYLE}{pitch_desc}{scale_desc}{ori_desc}{lighting}"
                f"拍摄主体：{variant}。"
                f"{spec['D0_hard_neg'] if use_hard_neg else spec['D0_clean']}"
            )
            rows.append(
                {
                    "id": d0_id,
                    "group_id": gid,
                    "category": cat,
                    "category_cn": spec["cn"],
                    "pitch": pitch_key,
                    "orientation": ori_key,
                    "scale": scale_key,
                    "grade": "D0",
                    "hard_negative": use_hard_neg,
                    "mode": "text_to_image",
                    "reference_id": None,
                    "seed": seed0,
                    "file": f"images/{cat}/{d0_id}.png",
                    "prompt": d0_prompt,
                    "status": "pending",
                }
            )
            for gi, grade in enumerate(("D1", "D2"), start=1):
                rid = f"{gid}_{grade}"
                dmg_list = spec[f"{grade}_list"]
                if cat == "vehicle" and grade == "D2":
                    # Avoid pure rollover on boxy white van (variant index 1)
                    dmg_desc = dmg_list[0] if ((g + ci) % len(variants)) == 1 else dmg_list[(g + ci) % len(dmg_list)]
                else:
                    dmg_desc = dmg_list[(g + ci) % len(dmg_list)]
                edit_prompt = (
                    f"{COMMON_STYLE}{pitch_desc}{scale_desc}"
                    f"参考输入图像中的同一{spec['cn']}与周边环境，保持拍摄俯角、目标朝向、距离尺度、主体原始干净涂装颜色与地面/水面背景严格一致。"
                    f"{dmg_desc}"
                )
                rows.append(
                    {
                        "id": rid,
                        "group_id": gid,
                        "category": cat,
                        "category_cn": spec["cn"],
                        "pitch": pitch_key,
                        "orientation": ori_key,
                        "scale": scale_key,
                        "grade": grade,
                        "hard_negative": False,
                        "mode": "reference_edit",
                        "reference_id": d0_id,
                        "seed": seed0 + gi * 17,
                        "file": f"images/{cat}/{rid}.png",
                        "prompt": edit_prompt,
                        "status": "pending",
                    }
                )
    return rows


def run_generation(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_requests(args.groups_per_cat, args.seed)
    for cat in CATEGORY_SPECS:
        (out_dir / "images" / cat).mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.json"
    status_path = out_dir / "generation_status.json"
    atomic_write_json(out_dir / "generation_requests.json", rows)

    existing: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing = {r["id"]: r for r in prev.get("records", [])}
    for r in rows:
        if r["id"] in existing and (out_dir / r["file"]).is_file() and existing[r["id"]].get("status") == "complete":
            r.update(existing[r["id"]])

    total = len(rows)
    completed_init = sum(1 for r in rows if r["status"] == "complete")
    print(f"BATCH2_PLAN total={total} already_complete={completed_init} res={args.width}x{args.height} steps={args.steps}", flush=True)
    if completed_init == total:
        print("BATCH2_ALL_COMPLETE", flush=True)
        return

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
                "batch": "batch2",
                "completed": completed_after,
                "total": total,
                "source_ue_images": False,
                "records": rows,
                "updated_at": stamp(),
            },
        )
        generated += 1
        if completed_after % 20 == 0 or completed_after == total:
            print(f"BATCH2_PROGRESS {completed_after}/{total} last={current['id']} elapsed_s={elapsed}", flush=True)

    completed_final = sum(1 for r in rows if r["status"] == "complete")
    atomic_write_json(status_path, {"status": "complete" if completed_final == total else "partial", "completed": completed_final, "total": total, "updated_at": stamp()})
    print(f"BATCH2_DONE {completed_final}/{total}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups-per-cat", type=int, default=30)
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--output-resolution", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=202612159)
    ap.add_argument("--limit", type=int, default=0)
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
