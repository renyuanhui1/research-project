"""Write contact sheets and validate source images before publishing."""
from PIL import Image,ImageStat,ImageDraw,ImageFont
from pathlib import Path
import json,sys
root=Path(sys.argv[1])
font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",15)
rows=json.loads((root/"catalog.json").read_text())
for prefix in ["TXA","TXH"]:
    items=[r for r in rows if r["target_id"].startswith(prefix)]
    items.sort(key=lambda r:(r["category"],r["severity"],r["index"]))
    choice={}
    for r in items:
        choice.setdefault((r["category"],r["severity"]),r)
    for subset,label,cols,width in [(items,"all",3,224),(list(choice.values()),"sample",1,416)]:
        height=width*3//4
        span=width*3+12
        canvas=Image.new("RGB",(cols*span,((len(subset)+cols-1)//cols)*(height+29)),(22,28,33))
        draw=ImageDraw.Draw(canvas)
        for i,row in enumerate(subset):
            x,y=(i//(len(subset)//cols))*span,(i%(len(subset)//cols))*(height+29)
            key=row["target_id"]
            for j,view in enumerate(("near","30m","45m")):
                img=Image.open(root/"Images"/f"{key}_{view}.png").convert("RGB")
                assert max(ImageStat.Stat(img).stddev)>4, (key,view)
                canvas.paste(img.resize((width,height)),(x+j*(width+2),y+24))
            draw.text((x+4,y+2),key+"    "+row["severity"]+"       Near    /    30 m    /    45 m",font=font)
        canvas.save(root/f"{prefix}_{label}.jpg",quality=94)
        if label=="all":
            canvas.thumbnail((1392,1940))
            canvas.save(root/f"{prefix}_review.jpg",quality=91)
        else:
            canvas.thumbnail((945,2280))
            canvas.save(root/f"{prefix}_preview.jpg",quality=93)
