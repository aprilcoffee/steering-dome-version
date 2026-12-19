from PIL import Image, ImageDraw, ImageFont
T=340; g=[50,100,200,350,500,720]; f=ImageFont.load_default(18)
m=Image.open("out/dome/mask_1024.png"); s=Image.new("RGB",(T*len(g),(T+26)*4)); d=ImageDraw.Draw(s)
for y,(k,t,n) in enumerate([("sana","1min","cut afterwards"),("sana","circle","circle in loop"),("sdxl","1min","cut afterwards"),("sdxl","circle","circle in loop")]):
    for x,i in enumerate(g):
        im=Image.open(f"out/{k}_1024_s0.5_{t}/{i:04d}.png").convert("RGB"); im.paste(m,(0,0),m)
        s.paste(im.resize((T,T),Image.LANCZOS),(x*T,y*(T+26)+26)); d.text((x*T+6,y*(T+26)+3),f"{k} {i} {n}",fill="white",font=f)
s.save("out/dome/circle_compare.jpg",quality=92)
