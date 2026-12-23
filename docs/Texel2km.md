# Texel Survey 2 km

用 UE 5.2 打开原来的 `D:\Program Files\Epic Games\Project_5.2\project_520\project_520.uproject`。在内容浏览器里，Survey 机场关卡位于 `SurveyAirport/Maps/TexelAirfield2kmCivil`，Survey 港口关卡位于 `SurveyHarbor/Maps/Oudeschild2kmCivil`。地理底图来源为 PDOK 2025_orthoHR、AHN、Kadaster BGT 和 3DBAG（TU Delft、3DGI），目标及损伤为模拟内容。

工程的 `Content/SurveyAirport` 和 `Content/SurveyHarbor` 各有本场景的关卡、模型、材质及贴图。`SourceArt` 存放导入源文件，`Captures` 存放最终采集样本，均使用相同的场景子目录名。

关闭正在运行的仿真后，可用原工程目录的 `CaptureTexelSurvey.cmd` 依次采集两场景，结果位于 WSL 仓库的 `runs/demo` 下带时间的子目录。

[目标清单](../configs/missions/texel_survey90.json)包含每张地图的 45 个目标。[采集说明与样本](../runs/demo/20261216-texel-survey/README.md)记录了定点采集和短程飞行的区别。

