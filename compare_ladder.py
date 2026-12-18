from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
T=400; f=ImageFont.load_default(18)
cols=[("Lanczos","out/upscale/{m}_{g}_5120_lanczos.png"),("ladder 0.5","out/ladder/{m}_{g}_s0.5_5120_2.png"),("ladder 0.7","out/ladder/{m}_{g}_s0.7_5120_2.png")]
s=Image.new("RGB",(T*6,(T+28)*4),"white"); d=ImageDraw.Draw(s)
for y,(m,g) in enumerate([("sana","0100"),("sana","0720"),("sdxl","0100"),("sdxl","0720")]):
    for x,(n,p) in enumerate(cols):
        p=Path(p.format(m=m,g=g)); im=Image.open(p).convert("RGB"); Y=y*(T+28)
        if "ladder" in str(p): im.save(p.with_suffix(".jpg"),quality=93)
        s.paste(im.resize((T,T),Image.LANCZOS),(2*x*T,Y+28)); s.paste(im.crop((2360,2360,2760,2760)),((2*x+1)*T,Y+28))
        d.text((2*x*T+5,Y+3),f"{m} {g} {n}",fill="black",font=f); d.text(((2*x+1)*T+5,Y+3),"1:1 crop",fill="black",font=f)
s.save("out/ladder_compare.jpg",quality=92)
