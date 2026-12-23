"""Create review sheets from the actual front-camera frames."""
from pathlib import Path
import json,sys
from PIL import Image,ImageDraw,ImageFont

out=Path(sys.argv[1])
font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",18)
for site in ("airport","harbor"):
    path=out/site
    if not (path/"frames.jsonl").exists():continue
    rows=[json.loads(line) for line in (path/"frames.jsonl").read_text().splitlines()]
    subjects=sorted((r for r in rows if r["view"]=="near"),key=lambda r:(r["variant"],r["severity"],r["target_id"]))
    im=Image.new("RGB",(2880,((len(subjects)+2)//3)*304),(25,29,36))
    for i,row in enumerate(subjects):
        key=row["target_id"]
        x,y=(i%3)*960,(i//3)*304
        ImageDraw.Draw(im).text((x+4,y+3),f"{key}    {row['severity']}     {row['variant']}       Far  /  Near",font=font)
        for j,v in enumerate(("far","near")):
            with Image.open(path/key/(v+".jpg")) as frame:
                frame.draft("RGB",(478,269))
                im.paste(frame.resize((478,269)),(x+480*j,y+29))
    im.save(out/(site+".jpg"),quality=95)
    im.thumbnail((1000,1584))
    im.save(out/(site+"_preview.jpg"),quality=92)

# Each row compares different actors from the same model family.
families=[
    ("airport","Aircraft",(10,9,5)),
    ("airport","Hangar",(9,7,5)),
    ("harbor","Vessel",(8,2,12)),
    ("harbor","Crane",(1,2,3)),
]
examples=[]
for site,category,ids in families:
    prefix="TXA" if site=="airport" else "TXH"
    paths=[out/site/f"{prefix}_{category}_{n:03d}"/"near.jpg" for n in ids]
    if all(p.is_file() for p in paths):
        examples.append(paths)
if examples:
    board=Image.new("RGB",(2160,len(examples)*448),(25,29,36))
    draw=ImageDraw.Draw(board)
    label=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",24)
    for i,paths in enumerate(examples):
        for grade,path in enumerate(paths):
            x,y=720*grade,448*i
            draw.text((x+10,y+4),f"D{grade}    {path.parent.name}",font=label)
            with Image.open(path) as frame:
                board.paste(frame.resize((716,403),Image.Resampling.LANCZOS),(x,y+38))
    board.save(out/"damage.jpg",quality=96)
