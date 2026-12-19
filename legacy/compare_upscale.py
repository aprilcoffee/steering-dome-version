from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
T=480; f=ImageFont.load_default(20)
sheet=Image.new("RGB",(T*4,(T+30)*4),"white"); d=ImageDraw.Draw(sheet)
for y,(m,g) in enumerate([("sana","0100"),("sana","0720"),("sdxl","0100"),("sdxl","0720")]):
    for x,k in enumerate(["lanczos","s0.3"]):
        p=Path(f"out/upscale/{m}_{g}_5120_{k}.png"); im=Image.open(p)
        im.save(p.with_suffix(".jpg"),quality=93)
        Y=y*(T+30)
        sheet.paste(im.resize((T,T),Image.LANCZOS),(x*2*T,Y+30))
        sheet.paste(im.crop((2320,2320,2800,2800)),((x*2+1)*T,Y+30))
        d.text((x*2*T+6,Y+3),f"{m} gen {g} {'Lanczos' if x==0 else 'model re-read 0.3'}",fill="black",font=f)
        d.text(((x*2+1)*T+6,Y+3),"1:1 crop",fill="black",font=f)
sheet.save("out/upscale_compare.jpg",quality=92)
