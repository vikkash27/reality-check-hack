"""Render the converted native meshes and show the original mixed-scene policy observations."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image,ImageDraw,ImageFont


def make(sources,mixed,output):
    import mujoco as mj
    asset=json.loads((sources/"assets.json").read_text())
    canvas=Image.new("RGB",(1008,825),(249,248,245))
    draw=ImageDraw.Draw(canvas)
    def font(size):
        for name in ("Arial.ttf","DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(name,size)
            except OSError:
                pass
        return ImageFont.load_default()
    draw.text((20,12),"Project Sim transfer probe",font=font(30),fill="#20262b")
    draw.text((20,52),"Full-resolution upstream meshes rendered in MuJoCo",font=font(17),fill="#424b52")
    for i,item in enumerate(asset["parts"]):
        is_bolt=item["sidecar"]["part"]["kind"]=="bolt"
        rgba="0.91 0.92 0.92 1" if is_bolt else "0.887 0.789 0.434 1"
        root=ET.fromstring('<mujoco><asset/><worldbody><light pos=".15 -.20 .25" dir="-.3 .4 -1"/><body name="part"/></worldbody></mujoco>')
        ET.SubElement(root.find("asset"),"mesh",name="specimen",file=str((sources/(item["key"]+".obj")).resolve()))
        ET.SubElement(root.find("worldbody/body"),"geom",type="mesh",mesh="specimen",rgba=rgba)
        model=mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
        data=mj.MjData(model);mj.mj_forward(model,data)
        cam=mj.MjvCamera();cam.azimuth=115;cam.elevation=-24;cam.distance=.19 if is_bolt else .135;cam.lookat[:]=[0,0,0]
        with mj.Renderer(model,height=200,width=472) as renderer:
            renderer.update_scene(data,camera=cam)
            view=Image.fromarray(renderer.render())
        x=20+i*496
        canvas.paste(view,(x,82))
        label="M27 × 80 aluminium bolt" if is_bolt else "M30 brass washer"
        draw.text((x,291),label,font=font(22),fill="#20262b")
        draw.text((x,321),f'{item["sidecar"]["mass_kg"]*1000:.1f} g   |   {item["triangles"]:,} triangles',font=font(16),fill="#424b52")
    draw.text((20,361),"Same mixed reset, three camera inputs",font=font(21),fill="#20262b")
    trio=Image.open(mixed/"bolt.jpg")
    canvas.paste(trio.crop((0,0,960,180)),(24,394))
    for i,role in enumerate(("Wrist","Left","Right")):
        draw.text((25+320*i,578),role,font=font(15),fill="#424b52")
    draw.text((20,610),"Changing the requested part changes the goal image",font=font(20),fill="#20262b")
    # Show left-camera goals only, both at identical native image scale.
    for i,k in enumerate(("bolt","washer")):
        source=Image.open(mixed/(k+".jpg"))
        canvas.paste(source.crop((320,182,640,362)),(24+i*482,638))
        draw.text((350+i*482,653),k.capitalize(),font=font(17),fill="#20262b")
        draw.text((350+i*482,680),"to tray",font=font(15),fill="#424b52")
    canvas.save(output,quality=85,optimize=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("sources","mixed","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    make(a.sources,a.mixed,a.output)
