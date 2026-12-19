from PIL import Image
T=480; g=[50,100,200,350,720]
m=Image.open("out/dome/mask_1024.png"); s=Image.new("RGB",(T*len(g),T*2))
for y,k in enumerate(["sana","sdxl"]):
    for x,n in enumerate(g):
        im=Image.open(f"out/{k}_1024_s0.5_1min/{n:04d}.png").convert("RGB"); im.paste(m,(0,0),m)
        s.paste(im.resize((T,T),Image.LANCZOS),(x*T,y*T))
s.save("out/dome/sheet.jpg",quality=92)
