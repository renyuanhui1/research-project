#!/usr/bin/env python3
"""External multi-scale & multi-viewpoint damage dataset generator (v4) using Qwen-Image-2.1.

Strictly external (zero UE source images). Combines:
- 3 camera pitch regimes: near-nadir (-80°~-90°), high-oblique (-55°~-68°), oblique-45 (-40°~-50°)
- 6 target orientations (horizontal L/R, vertical up/down, two diagonals)
- 3 physical distance scales (midrange_30m, midnear_10m, close_5m)
- Clean, calibrated D0 (with realistic hard negatives) / D1 (clearly visible localized) /
  D2 (unmistakable structural failure without Hollywood black burn rubble) with multiple
  per-category damage morphologies for full-scale diversity.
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
DEFAULT_OUT_DIR = Path("/data/ryh2025/research-project/datasets/20261215_qwen_img21_multiscale_v4")

COMMON_STYLE = (
    "高空航拍实景照片，画面完全被目标顶面与周围地面或水面填满，画面中不出现天空、地平线或拍摄机身。"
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
        "desc": "采用约58度至68度高俯角斜向下俯视拍摄，以目标顶面为主、同时可见少量一侧立面。",
    },
    "oblique_45": {
        "label": "高斜俯(55°)",
        "desc": "采用约52度至60度较高俯角向下俯视拍摄，明显高于目标顶部，以俯视目标顶面为主、仅带出适度一侧立面，绝不低机位平视。",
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
            "高空约70至100米标准镜头远距航拍，无鱼眼畸变、线条笔直，机位极高、视野极其开阔，"
            "画面中央的单一主目标仅占画面宽度的约12%至20%（小巧清晰地位于画面正中），"
            "画面超过80%面积是极其宽广的该目标专属周边环境（不出现与场景无关的水面或建筑），严禁拉近特写。"
        ),
    },
    "midrange_30m": {
        "label": "高空中距(30m)",
        "camera_desc": (
            "高空约35至50米标准镜头航拍，无广角畸变、线条笔直，机位高、视野宽广，目标完整位于画面中央且仅占画面宽度的约20%至30%，"
            "四周保留非常宽阔的周边环境背景，绝不拉近怼脸。"
        ),
    },
    "midnear_10m": {
        "label": "中高俯拍(20m)",
        "camera_desc": (
            "高空约20至30米标准镜头航拍，无畸变，机位明显高于目标顶部，完整目标居中仅占画面宽度的约26%至38%，"
            "目标四周保留宽裕完整的地面或水面留白，绝不低机位贴脸。"
        ),
    },
}

LIGHTING_VARIANTS = [
    "均匀晴朗白天日光，清晰适度的斜向接地阴影。",
    "明亮柔和白天散射光，屋面、金属与水泥材质层次分明。",
    "高角度自然日光，表面明暗干净清透，色彩还原真实。",
    "略偏斜白天日光，结构檐口与破口边缘投影立体清晰。",
]

# Each category provides multiple D1 & D2 clean structural damage morphologies so
# 630 full samples do not collapse into one repetitive defect pattern.
CATEGORY_SPECS: dict[str, dict[str, Any]] = {
    "building": {
        "cn": "建筑物",
        "variants": [
            "海港小镇两层浅黄色外墙配深灰色人字形坡屋顶与砖红小烟囱的欧式民居，四周为平缓绿草地与浅灰弯曲水泥路，旁边可见零星邻屋屋顶",
            "海港工业区深灰色波纹金属大跨度双坡屋顶仓库，灰色混凝土地面、浅灰公路与绿草地包围",
            "沿海街区两层浅灰米白平屋顶商业小楼，屋顶有规整女儿墙与白色条纹，周围是绿草地和水泥街区路面",
            "港区蓝白相间工业彩钢板两层厂房，浅灰平缓波纹屋顶带白色采光条带，四周为草坪与水泥场地",
            "小镇浅米色抹灰外墙配深灰瓦面双坡屋顶住宅楼，规整白框小窗，周边是绿草坡与灰色双向道路",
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
                "仅对屋顶做清晰明显的局部结构破损（轻度毁伤D1刻度，外墙和周边保持干净）："
                "在屋顶一侧明显破开一个不规则破洞（约占整片屋顶面积的18%至26%），瓦片或屋面板撕裂掀翻，清楚露出下方木屋架条与深色室内空腔，"
                "其余74%至82%的屋顶、屋脊和四面外墙完整直立。"
            ),
            (
                "仅对屋顶一角做清晰明显的局部结构破损（轻度毁伤D1刻度，其余墙体屋面保持干净）："
                "屋顶靠近檐口一角破开一块占整片屋面约18%至25%的不规则缺口，女儿墙或檐口边缘局部断裂塌缺并露出内部梁架，"
                "其余绝大部分屋面与承重外墙完整连续。"
            ),
        ],
        "D2_list": [
            (
                "仅对屋顶做干净克制的大面积结构掀开（实景D2刻度，外墙和周边地面保持干净清爽、无烟熏污渍）："
                "将屋顶其中一整个坡面或中央约45%至55%的瓦片整齐剥离缺失，露出下方排列规整的浅木色木椽与屋架横梁及室内空间，"
                "另一侧坡屋顶、屋脊和四面外墙依然完整干净直立。"
            ),
            (
                "对屋顶做干净克制的大面积塌空缺失（实景D2刻度，外墙底框与地面保持干净清爽、无烟熏污渍）："
                "建筑屋顶中央及一侧约50%至65%的屋面板彻底缺失敞开，大范围裸露内部空旷水泥地板、室内隔墙与断裂横梁，"
                "建筑四面外墙主体轮廓依然清晰直立。"
            ),
        ],
    },
    "vessel": {
        "cn": "船只",
        "variants": [
            "停泊在蓝绿色带细腻波纹港口水面上的黑红配色钢壳渔船，甲板上有深灰舱盖、白色驾驶室和橙黄色船载吊臂，紧邻灰色木质或水泥码头",
            "停在蓝绿色海面上的蓝白船壳沿海拖网渔船，船尾开放甲板带渔网设施、白色驾驶楼与烟囱",
            "停靠在平坦浅褐黄色干沙滩上的白色玻璃钢小型快艇，带双白色舷外机与简洁驾驶台",
            "停靠在浅褐黄色沙滩岸边或蓝绿港池内的白灰配色工作船，带矩形白色封闭驾驶舱、栏杆与后甲板",
            "停泊在蓝绿色港池水面、靠近木板码头的白色小型渔船，带后甲板护栏与白色驾驶楼",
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
                "仅对甲板做清晰显眼的局部结构破损（轻度毁伤D1刻度，保留船体干净涂装，即使高空远俯也能一眼看清破口）："
                "在船体后甲板中央破开一个宽大明显的深黑色不规则塌陷破洞（约占甲板面积的25%至32%），边缘钢板撕裂卷起并露出下方深黑舱内空腔，"
                "船只整体平正、驾驶室与其余70%船体完好连贯。"
            ),
            (
                "仅对驾驶室或船舷做清晰显眼的局部结构破损（轻度毁伤D1刻度，保留船体干净涂装，远俯也清晰可见）："
                "白色驾驶室顶棚一侧破开一块醒目深色不规则大缺口（约占驾驶室顶面28%至35%），露出内部深色舱架与断边，"
                "船只保持平正完整，其余大部分船身与甲板完好无损。"
            ),
        ],
        "D2_list": [
            (
                "对驾驶室与中段甲板做干净克制的较大结构破损（实景D2刻度，保持船身原有鲜明漆色与清澈水面、无烧灼发黑）："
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
            "停在灰色双车道沥青公路上、路旁为平缓绿草地与欧式民居的白色封闭厢式货车",
            "停在大片灰色水泥停车场白色车位内的深蓝色四门轿车，周围整齐停放着几辆其他颜色小汽车与皮卡",
            "停在绿草地旁浅灰弯曲水泥路上的白色双排座皮卡车，敞开后货斗轮廓清晰",
            "停在灰色公路与草坪交界处的黄色大型工程自卸卡车，宽大黄色货斗与黑色粗轮胎",
            "停在灰色水泥停车场或道路旁的深蓝色城市SUV汽车，车顶与前后窗轮廓规整",
        ],
        "D0_clean": (
            "车辆完全完好：车顶、引擎盖、货厢、车门、风挡玻璃全部规整连续，四轮平稳着地，无凹陷、无破洞、无倾斜。"
        ),
        "D0_hard_neg": (
            "车辆完全完好，但带有真实俯拍常见细节：车窗玻璃深色反光、车顶行李架/货斗内阴影明显、车身旁有斜向接地黑影与停车格白线。"
            "整车外板、车顶与玻璃均完好无损，绝无破口、碎裂或翻覆。"
        ),
        "D1_list": [
            (
                "仅对车顶做清晰显眼的局部破损（轻度毁伤D1刻度，车身漆面保持干净）："
                "车顶或白色货厢顶部中央破开一个清晰的深色不规则洞口（约占车顶面积的20%至30%），顶板边缘撕裂翘起露出车内暗腔，"
                "车辆四轮平稳着地、车头驾驶室与车身主体轮廓保持完整端正。"
            ),
            (
                "仅对引擎盖或车顶前部做清晰局部撞损（轻度毁伤D1刻度，车身漆面保持干净）："
                "车辆引擎盖与前风挡一侧明显向内撞凹撕裂开一口子，旁落一两块脱落车门/引擎盖板件，"
                "车辆四轮正常着地，车厢主体与后部车身完好规整。"
            ),
        ],
        "D2_list": [
            (
                "保持原车辆干净的车身漆面、规整车头驾驶室、四轮着地状态与干净灰色路面严格不变，仅对车顶/货厢做干净克制的较大破损（实景D2刻度，绝无碎渣满地、绝无熏黑）："
                "仅将车厢顶部约45%至55%的顶板整齐破开塌陷缺失（范围明显大于D1单处小洞，露出干净的车厢内部灰色空腔与少量凹陷内壁），"
                "车头驾驶室、挡风玻璃、前后车轮及左右两侧厢壁主体依然规整干净直立，路面保持干净。"
            ),
            (
                "保持原车辆干净的车身漆面与干净灰色路面严格不变，制造干净克制的整车侧翻状态（实景D2刻度，车身整体规整、无爆炸碎裂、路面干净）："
                "将这辆车干干净净地向一侧90度完全侧翻倒在道路上，清楚露出整洁的底盘大梁、车底桥架与一排明显朝向一侧悬空的黑色轮胎，"
                "车身漆面与框架基本保持原样，仅车顶边缘有轻微挤压凹陷，路面干净无碎渣。"
            ),
        ],
    },
    "aircraft": {
        "cn": "飞机",
        "variants": [
            "停在机场大片浅灰色混凝土停机坪（带清晰黄色停机引导线与水泥板接缝）上的浅灰色F-22猛禽隐身战斗机，双发外倾双垂尾与菱形梯形机翼清晰",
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
            "飞机完全完好，但带有真实停机坪服役纹理：机身有清晰的检修口盖分缝线、发动机尾喷口尾部有自然暗灰色金属做旧阴影、"
            "机身与机翼在浅灰水泥坪上投下明显深色斜影。全部机翼、机身、座舱与尾翼均完整连续，绝无破口、弯折或缺失。"
        ),
        "D1_list": [
            (
                "制造一处面积足够醒目、即使中远距俯拍也一眼可见的局部机身/机翼破口（实景D1刻度，蒙皮保持干净浅灰/迷彩无烧黑）："
                "在单侧主翼中部或后机身背部破开一个宽大清晰的不规则撕裂大洞（尺寸约占单侧机翼面积的25%至35%，内部露出清晰灰色肋梁与深色暗腔，边缘金属翻卷），"
                "另一侧主翼、机头、座舱盖、翼根主梁与尾翼均保持完整端正连接。"
            ),
            (
                "制造一处一眼清晰可见的局部机头或尾翼构件缺损（实景D1刻度，机身其余部分干净完整）："
                "飞机机头雷达罩大块破损凹陷撕裂露出内部灰色雷达支架（或单侧水平尾翼彻底断裂缺失、仅留参差断根），"
                "而左右两片主翼、座舱与中段机身依然端正完整停在机坪上。"
            ),
        ],
        "D2_list": [
            (
                "制造一眼明确的干净主翼折弯加机背大破损（实景D2刻度，全机浅灰/迷彩蒙皮和地面保持干净整洁、无任何发黑污渍）："
                "使飞机一侧主翼在翼中段明显向上90度折弯卷曲折叠翘起，同时座舱后方机背大面积塌陷敞开露出灰色内部框架，"
                "整机停在原停机坪上，浅灰涂装干净清晰但主结构已明显失效。"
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
            "大型军民机场浅灰褐色金属板屋顶方正机库，屋面有规整纵向接缝，四周为开阔水泥停机坪",
        ],
        "D0_clean": (
            "机库完全完好：整片灰褐色或灰白色金属屋顶面板平整封闭，屋脊与侧墙结构连续完整，无任何破洞、屋板缺失或钢架外露。"
        ),
        "D0_hard_neg": (
            "机库完全完好，但大面积屋顶带有真实风化与拼接纹理：屋面金属板有均匀的浅褐色锈斑色差、清晰规则的屋顶接缝线和轻微旧化痕迹。"
            "整个屋顶板材完全封闭连续，没有任何穿孔、塌陷或露出的内部空腔。"
        ),
        "D1_list": [
            (
                "仅对机库屋顶做一处清晰的局部破口（实景D1刻度，屋面和地面保持干净）："
                "在机库屋顶一侧破开一块清晰可见的不规则大洞（约占整片屋顶面积的16%至26%），缺失屋板下清楚露出局部钢桁架梁与下方水泥地面，"
                "其余74%至84%屋顶面板与主结构完整封闭。"
            ),
            (
                "仅对机库屋顶靠近端墙边缘做一处局部破口（实景D1刻度，其余屋面保持干净）："
                "屋顶靠大门一侧破开一块占整片屋顶约18%至26%的缺口，露出局部钢梁和内部机坪黄线，其余大片屋顶完整平顺。"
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
            "高空俯视视角下位于机场大片草坪与灰色水泥停机坪交界处的白灰色圆柱混凝土塔身配亮青蓝色多边形玻璃控制室的管制塔台，塔顶盖面积宽阔醒目、底部带浅灰小附房",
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
                "控制室顶盖边缘一侧与相邻玻璃窗带明显破损缺口变形（约占控制室顶部与外围面积的20%至28%），露出局部撕裂蓝白边与内部暗腔，"
                "其余72%至80%控制室顶盖、窗带与白色混凝土塔身依然完整洁白。"
            ),
            (
                "仅对控制室屋顶一侧做清晰穿孔破损（实景D1刻度，白塔身保持洁净）："
                "塔台蓝色顶盖偏一侧破开一块占顶面约20%至28%的不规则破洞，露出内部浅色室内顶棚骨架，其余顶盖、全部玻璃窗带和白塔身完好无损。"
            ),
        ],
        "D2_list": [
            (
                "对顶部控制室做干净克制的较大结构破损（实景D2刻度，白塔身与草地保持洁净无黑渍）："
                "塔台顶部青蓝色控制室顶盖掀开缺失约45%至55%，相邻两到三面玻璃窗框破损敞开露出干净的室内浅色地板与立柱，"
                "其余半边青蓝顶盖、大部分窗框和下部白色混凝土塔身依然完整洁白直立。"
            ),
            (
                "对控制室大半屋盖与外廊做干净结构缺失（实景D2刻度，塔身与地面保持干净无黑渍）："
                "塔台控制室超过55%的顶盖与一侧蓝色围护壁板大块断裂缺失、室内指挥台和混凝土柱大范围裸露，白色塔身依然洁白直立于草坪水泥坪上。"
            ),
        ],
    },
    "runway": {
        "cn": "跑道",
        "variants": [
            "机场宽阔的浅灰色混凝土主跑道道面，带有清晰白色中线虚线、边线、规整水泥板分缝与淡淡黑色胎痕，两侧边缘可见绿草坪",
            "机场浅灰色混凝土滑行道，道面中央有清晰黄色引导实线与两侧红白边线，干净无任何飞机或车辆",
            "机场深灰色沥青跑道段，带有醒目白色跑道中心线与道肩标线，道面空旷干净，绝无任何飞机或车辆",
            "机场浅灰色水泥联络滑行道，带清晰的黄色中心引导线与水泥板伸缩缝，两侧为干净草坪或水泥围墙，道面完全空旷无物",
        ],
        "D0_clean": (
            "跑道道面完全完好空旷：水泥或沥青表面平整连续，白色或黄色标线清晰完整，无任何弹坑、碎裂或塌陷，道面上没有任何飞机或车辆。"
        ),
        "D0_hard_neg": (
            "跑道道面完全完好空旷，但带有真实机场使用纹理：道面上有明显的黑色飞机轮胎接地橡胶摩擦痕迹、规整的纵向和横向水泥伸缩缝与自然干湿色差。"
            "整个道面完全平整连续，绝无凹坑、碎裂坑洞或隆起，道面上没有任何飞机或车辆。"
        ),
        "D1_list": [
            (
                "道面空旷无任何飞机或车辆，仅制造一处清晰的局部浅弹坑（实景D1刻度，坑底干净灰褐）："
                "在道面中央偏一侧形成一个清晰的圆形灰褐色凹陷浅坑（直径约占跑道宽度的15%至22%），坑底略凹陷，坑缘周边辐射出清晰黑色细裂纹与少量灰白碎水泥渣，"
                "其余78%以上道面平整完好。"
            ),
            (
                "道面空旷无任何飞机或车辆，制造一处清晰的局部道面碎裂剥落坑（实景D1刻度）："
                "跑道水泥板接缝旁出现一处占道宽约16%至24%的不规则浅坑与放射状裂纹，露浅灰褐碎石层，主标线大部分保持连续。"
            ),
        ],
        "D2_list": [
            (
                "道面空旷无任何飞机或车辆，制造实景刻度的跑道重度弹坑（克制真实、坑底干净浅灰褐）："
                "在跑道中央压着白色或黄色中线形成一个中等偏大的清晰凹陷弹坑（直径横向占跑道宽度的约32%至42%），坑内为浅灰褐色碎水泥块与浅土层，"
                "坑口边缘有几条清晰的辐射裂缝和少量翘起水泥碎片，切断中线，其余道面平整干净。"
            ),
            (
                "道面空旷无任何飞机或车辆，制造实景刻度的双弹坑重度破损（克制真实、无烧黑）："
                "跑道中央沿中线紧邻出现两个明显的中型浅灰褐色凹陷弹坑（合计影响约40%至50%道面有效宽度），坑间混凝土板断裂错位并伴随辐射裂纹，切断标线。"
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


def build_requests(mode: str, groups_per_cat: int, base_seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    if mode == "check_v4":
        # Fast 9-image (3 groups x 3 grades) high-altitude wide-framing verification
        check_plan = [
            ("vehicle",  "high_oblique", "midrange_30m", 0, 0, 0, 0),  # 30m high-oblique white van
            ("aircraft", "nadir",        "high_far",     1, 1, 0, 0),  # 60m nadir camo jet on wide apron
            ("building", "oblique_45",   "high_far",     0, 4, 0, 0),  # 60m oblique house in wide town
        ]
        for idx, (cat, pitch_key, scale_key, var_idx, ori_idx, d1_idx, d2_idx) in enumerate(check_plan):
            spec = CATEGORY_SPECS[cat]
            ori_key, ori_desc = ORIENTATION_VARIANTS[ori_idx]
            pitch_desc = PITCH_SPECS[pitch_key]["desc"]
            scale_desc = SCALE_SPECS[scale_key]["camera_desc"]
            variant = spec["variants"][var_idx % len(spec["variants"])]
            lighting = LIGHTING_VARIANTS[idx % len(LIGHTING_VARIANTS)]
            use_hard_neg = cat in ("aircraft", "building")
            gid = f"v4chk_{cat}_{idx+1:02d}_{pitch_key}_{ori_key}_{scale_key}"
            seed0 = base_seed + idx * 100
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
            for gi, (grade, d_idx) in enumerate((("D1", d1_idx), ("D2", d2_idx)), start=1):
                rid = f"{gid}_{grade}"
                dmg_list = spec[f"{grade}_list"]
                dmg_desc = dmg_list[d_idx % len(dmg_list)]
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

    # Full mode (default 7 cats x 30 groups x 3 grades = 630 images)
    # Round-robin across categories by group index g so any --limit (e.g. 90 = 30 groups)
    # evenly covers all 7 categories, all 3 pitches, all 6 orientations, and all 3 scales,
    # and seamlessly resumes to 630 in the same directory without regenerating anything.
    pitch_cycle = ["nadir", "high_oblique", "oblique_45"]
    scale_cycle = ["high_far"] * 5 + ["midrange_30m"] * 6 + ["midnear_10m"] * 4
    cats = list(CATEGORY_SPECS.keys())

    for g in range(groups_per_cat):
        for ci, cat in enumerate(cats):
            spec = CATEGORY_SPECS[cat]
            variants = spec["variants"]
            pitch_key = pitch_cycle[(g + ci) % len(pitch_cycle)]
            ori_key, ori_desc = ORIENTATION_VARIANTS[(g * 5 + ci) % len(ORIENTATION_VARIANTS)]
            scale_key = scale_cycle[(g + ci) % len(scale_cycle)]
            pitch_desc = PITCH_SPECS[pitch_key]["desc"]
            scale_desc = SCALE_SPECS[scale_key]["camera_desc"]
            variant = variants[g % len(variants)]
            lighting = LIGHTING_VARIANTS[(ci + g) % len(LIGHTING_VARIANTS)]
            use_hard_neg = (g % 5) in (0, 2, 4)

            gid = f"{cat}_g{g + 1:02d}_{pitch_key}_{ori_key}_{scale_key}"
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
                    dmg_desc = dmg_list[0] if (g % len(variants)) == 0 else dmg_list[(g + ci) % len(dmg_list)]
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


def make_contact_sheets_paged(out_dir: Path, rows: list[dict[str, Any]], sheet_prefix: str, per_sheet: int = 10) -> list[Path]:
    completed_gids = []
    seen = set()
    by_gid: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        if r.get("status") != "complete":
            continue
        gid = r["group_id"]
        by_gid.setdefault(gid, {})[r["grade"]] = r
        if gid not in seen:
            seen.add(gid)
            completed_gids.append(gid)
    full_gids = [g for g in completed_gids if all(k in by_gid[g] for k in ("D0", "D1", "D2"))]
    paths: list[Path] = []
    for page_idx in range(0, len(full_gids), per_sheet):
        chunk_gids = full_gids[page_idx : page_idx + per_sheet]
        chunk_rows = [by_gid[g][k] for g in chunk_gids for k in ("D0", "D1", "D2")]
        p_num = page_idx // per_sheet + 1
        p = out_dir / f"{sheet_prefix}_p{p_num:02d}.jpg"
        make_contact_sheet(
            out_dir,
            chunk_rows,
            p,
            f"Qwen-Image-2.1 External Dataset Page {p_num} (Groups {page_idx + 1}-{page_idx + len(chunk_gids)}/{len(full_gids)})",
        )
        paths.append(p)
    return paths


def make_contact_sheet(out_dir: Path, rows: list[dict[str, Any]], sheet_path: Path, title_text: str) -> None:
    from PIL import Image, ImageDraw, ImageFont

    groups: list[tuple[str, dict[str, dict[str, Any]]]] = []
    by_gid: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        if r["group_id"] not in by_gid:
            by_gid[r["group_id"]] = {}
            groups.append((r["group_id"], by_gid[r["group_id"]]))
        by_gid[r["group_id"]][r["grade"]] = r

    # If many groups, sample evenly up to 14 rows for visual audit
    if len(groups) > 14:
        step = max(1, len(groups) // 14)
        groups = groups[::step][:14]

    tw, th = 560, 320
    pad = 16
    header_h = 46
    label_h = 30
    cols = 3
    w = pad + cols * (tw + pad)
    h = header_h + pad + len(groups) * (th + label_h + pad)
    canvas = Image.new("RGB", (w, h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)

    font_path = None
    for cand in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(cand).is_file():
            font_path = cand
            break
    font_title = ImageFont.truetype(font_path, 22) if font_path else ImageFont.load_default()
    font_lbl = ImageFont.truetype(font_path, 15) if font_path else ImageFont.load_default()

    draw.text((pad, 10), title_text, fill=(15, 23, 42), font=font_title)

    for ri, (gid, gmap) in enumerate(groups):
        y0 = header_h + pad + ri * (th + label_h + pad)
        for ci, grade in enumerate(("D0", "D1", "D2")):
            x0 = pad + ci * (tw + pad)
            rec = gmap.get(grade)
            if not rec:
                continue
            img_p = out_dir / rec["file"]
            if img_p.is_file():
                im = Image.open(img_p).convert("RGB")
                im.thumbnail((tw, th), Image.Resampling.LANCZOS)
                ox = x0 + (tw - im.width) // 2
                oy = y0 + label_h + (th - im.height) // 2
                canvas.paste(im, (ox, oy))
            hn = " [HN]" if rec.get("hard_negative") else ""
            sec = f" {rec.get('elapsed_s', '?')}s" if rec.get("elapsed_s") else ""
            title = f"{rec['category']} | {rec.get('pitch','')} {rec.get('orientation','')} {rec['scale']} | {grade}{hn}{sec}"
            color = (22, 101, 52) if grade == "D0" else ((180, 83, 9) if grade == "D1" else (185, 28, 28))
            draw.rectangle([x0, y0, x0 + tw, y0 + label_h], fill=(226, 232, 240))
            draw.text((x0 + 6, y0 + 6), title, fill=color, font=font_lbl)

    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(sheet_path, quality=90)


def run_generation(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_requests(args.mode, args.groups_per_cat, args.seed)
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
    print(f"PLAN mode={args.mode} total={total} already_complete={completed_init} res={args.width}x{args.height} steps={args.steps}", flush=True)

    if completed_init == total:
        print("ALL_COMPLETE_SKIP_LOAD", flush=True)
        if args.contact_sheet:
            make_contact_sheet(out_dir, rows, out_dir / args.contact_sheet, f"Qwen-Image-2.1 v4 ({args.mode}) Sample Sheet")
        return

    import torch
    import transformers
    import diffusers
    from PIL import Image
    from diffusers import QwenImage21Pipeline
    from transformers import Qwen3VLForConditionalGeneration

    atomic_write_json(
        status_path,
        {"status": "loading_model", "completed": completed_init, "total": total, "updated_at": stamp()},
    )
    print("LOADING_QWEN_IMAGE21", flush=True)
    t_load = time.time()
    model_dir = Path(args.model_dir)
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir / "text_encoder",
        dtype=torch.bfloat16,
        local_files_only=True,
        use_kernels=False,
        attn_implementation="sdpa",
    )
    pipe = QwenImage21Pipeline.from_pretrained(
        model_dir,
        text_encoder=encoder,
        dtype=torch.bfloat16,
        local_files_only=True,
    )

    device_mode = "cuda_resident"
    if args.offload:
        pipe.enable_model_cpu_offload(gpu_id=0)
        device_mode = "cpu_offload"
    else:
        try:
            pipe.to("cuda")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            pipe.enable_model_cpu_offload(gpu_id=0)
            device_mode = "cpu_offload_fallback"

    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    load_s = round(time.time() - t_load, 2)
    mem_gb = round(torch.cuda.memory_allocated() / 1e9, 2)
    print(f"QWEN_IMAGE21_READY mode={device_mode} load_s={load_s} mem_gb={mem_gb}", flush=True)

    run_config = {
        "model_dir": str(model_dir),
        "mode": args.mode,
        "device_mode": device_mode,
        "resolution": [args.width, args.height],
        "output_resolution": args.output_resolution,
        "num_inference_steps": args.steps,
        "true_cfg_scale": 1,
        "planned_images": total,
        "source_ue_images": False,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "diffusers": diffusers.__version__,
        "started_at": stamp(),
    }
    atomic_write_json(out_dir / "run_config.json", run_config)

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
            {
                "status": "generating",
                "id": current["id"],
                "completed": completed_now,
                "total": total,
                "device_mode": device_mode,
                "gpu_mem_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
                "updated_at": stamp(),
            },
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

        print(f"GENERATE {current['id']} ({completed_now + 1}/{total})", flush=True)
        try:
            image = pipe(**kwargs).images[0]
        except torch.cuda.OutOfMemoryError:
            if device_mode == "cuda_resident":
                print("OOM_ON_RESIDENT_FALLBACK_TO_OFFLOAD", flush=True)
                torch.cuda.empty_cache()
                pipe.to("cpu")
                torch.cuda.empty_cache()
                pipe.enable_model_cpu_offload(gpu_id=0)
                device_mode = "cpu_offload_oom_fallback"
                image = pipe(**kwargs).images[0]
            else:
                raise

        image.save(out_dir / current["file"])
        elapsed = round(time.time() - tick, 2)
        peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        current.update(
            status="complete",
            elapsed_s=elapsed,
            size=list(image.size),
            mode_saved=image.mode,
            device_mode=device_mode,
            peak_gpu_gb=peak_gb,
            completed_at=stamp(),
            origin="local_model_generation" if current["mode"] == "text_to_image" else "local_model_reference_edit",
        )
        completed_after = sum(1 for r in rows if r["status"] == "complete")
        atomic_write_json(
            manifest_path,
            {
                "status": "complete" if completed_after == total else "in_progress",
                "mode": args.mode,
                "device_mode": device_mode,
                "completed": completed_after,
                "total": total,
                "source_ue_images": False,
                "records": rows,
                "updated_at": stamp(),
            },
        )
        generated += 1
        if device_mode != "cuda_resident":
            gc.collect()
            torch.cuda.empty_cache()
        print(f"IMAGE_COMPLETE {current['id']} elapsed_s={elapsed} size={list(image.size)} peak_gb={peak_gb}", flush=True)

    completed_final = sum(1 for r in rows if r["status"] == "complete")
    final_status = "complete" if completed_final == total else "partial"
    atomic_write_json(
        status_path,
        {
            "status": final_status,
            "completed": completed_final,
            "total": total,
            "device_mode": device_mode,
            "updated_at": stamp(),
        },
    )
    if args.contact_sheet:
        if args.mode == "full":
            stem = Path(args.contact_sheet).stem
            saved = make_contact_sheets_paged(out_dir, rows, stem, per_sheet=10)
            for sp in saved:
                print(f"CONTACT_SHEET_SAVED {sp}", flush=True)
        else:
            sheet_p = out_dir / args.contact_sheet
            make_contact_sheet(out_dir, rows, sheet_p, f"Qwen-Image-2.1 v4 ({args.mode}) Sample Sheet")
            print(f"CONTACT_SHEET_SAVED {sheet_p}", flush=True)
    print(f"RUN_{final_status.upper()} {completed_final}/{total}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check_v4", "full"], default="check_v4")
    ap.add_argument("--groups-per-cat", type=int, default=30)
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--output-resolution", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=202612154)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--contact-sheet", type=str, default="v4_check_contact_sheet.jpg")
    args = ap.parse_args()
    try:
        run_generation(args)
    except Exception as e:
        err_p = Path(args.out_dir) / "generation_error.json"
        err_p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            err_p,
            {"status": "failed", "error": str(e), "traceback": traceback.format_exc(), "updated_at": stamp()},
        )
        raise


if __name__ == "__main__":
    main()
