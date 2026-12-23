"""Blender 3.6: convert CityJSON and AHN to local editable objects + independent FBXs."""
import json
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector, geometry

root = Path(sys.argv[-1])


def material(name):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    if name.startswith("T_"):
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(folder/(name+".jpg")))
        node.image.pack()
    elif name == "Water":
        nodes.get("Principled BSDF").inputs["Base Color"].default_value = (.025,.14,.17,1)
        return mat
    else:
        node = nodes.new("ShaderNodeVertexColor")
        node.layer_name = "Tint"
    mat.node_tree.links.new(node.outputs[0], nodes.get("Principled BSDF").inputs["Base Color"])
    return mat


def write(name, group, verts, faces, tags, colors=None):
    m = bpy.data.meshes.new(name)
    center = Vector([(min(col)+max(col))/2 for col in zip(*verts)])
    center.z = min(v[2] for v in verts)
    m.from_pydata([Vector(v)-center for v in verts], [], faces)
    slots = list(dict.fromkeys(tags))
    for key in slots:
        m.materials.append(material(key))
    m.polygons.foreach_set("material_index",[slots.index(t) for t in tags])
    m.update()
    m.uv_layers.new()
    tint = m.color_attributes.new(name="Tint",type="BYTE_COLOR",domain="CORNER") if colors else None
    uv = m.uv_layers.active
    for face in m.polygons:
        for i in face.loop_indices:
            x,y,z = verts[m.loops[i].vertex_index]
            if group == "Backdrop":
                uv.data[i].uv = (x/8192+.5,y/8192+.5)
            elif group == "Ground":
                uv.data[i].uv = ((x-center.x)/tile_size+.5,(y-center.y)/tile_size+.5)
            else:
                uv.data[i].uv = (x/4,y/4) if abs(face.normal.z)>.5 else (
                    (y if abs(face.normal.x)>.7 else x)/4,z/4)
            if colors:
                tint.data[i].color = (*colors[face.index],1)
    ob = bpy.data.objects.new(name,m)
    groups[group].objects.link(ob)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.export_scene.fbx(filepath=str(folder/"fbx"/(name+".fbx")), use_selection=True,
        axis_forward="-Y",axis_up="Z",mesh_smooth_type="FACE",add_leaf_bones=False,
        path_mode="STRIP",colors_type="SRGB")
    ob.select_set(False)
    ob.location = center
    catalog.append(dict(name=name,group=group,xyz=[center.x,-center.y,center.z],slots=slots))


def building(feat,transform):
    key = next(k for k,v in feat["CityObjects"].items() if v["type"]=="Building")
    name = "BAG_"+key.split(".")[-1]
    if name in seen:
        return
    seen.add(name)
    origin = plan["origin"]+[0]
    pts = [Vector([v[i]*transform["scale"][i]+(transform["translate"][i]-origin[i])
                  for i in range(3)]) for v in feat["vertices"]]
    if not pts or max(max(abs(p.x),abs(p.y)) for p in pts)>half:
        return
    rng = random.Random(name)
    wall = rng.choice([(.55,.52,.46),(.32,.18,.11),(.42,.43,.39),(.25,.29,.27),(.56,.48,.34)])
    roof = rng.choice([(.095,.11,.115),(.18,.19,.2),(.14,.16,.17),(.27,.29,.30)])
    verts,faces,tags,colors = [],[],[],[]
    def face(ring, tag, color):
        if len(ring)<3 or geometry.normal(ring).length<.1:
            return
        faces.append(tuple(range(len(verts),len(verts)+len(ring))))
        verts.extend(ring)
        tags.append(tag)
        colors.append(color)
    low = min(p.z for p in pts)
    for part in feat["CityObjects"].values():
        solid = next((g for g in part.get("geometry",[]) if g["lod"]=="2.2"),None)
        if not solid:
            continue
        for surface in solid["boundaries"][0]:
            rings = [[pts[i] for i in r] for r in surface]
            ring = rings[0]
            normal = geometry.normal(ring)
            top = normal.z>.2
            surface_tag = "Roof" if top else "Plaster"
            flat = [p for r in rings for p in r]
            for tri in geometry.tessellate_polygon(rings):
                face([flat[i] for i in tri], surface_tag, roof if top else wall)
            if abs(normal.z)>.05:
                continue
            # Recess-colored panels, frames and plinths are synthetic facade details.
            for a,b in zip(ring,ring[1:]+ring[:1]):
                if max(a.z,b.z)>low+.12 or abs(a.z-b.z)>.05:
                    continue
                d = b-a
                length = d.length
                if length<.02:
                    continue
                d.normalize()
                up = Vector((0,0,1))
                face([b,a,a-up*1.4,b-up*1.4],"Plaster",wall)
                if length < 3.8:
                    continue
                height = min((p.z-low for p in ring if p.z>low+.12),default=0)
                if height < 2.6:
                    continue
                bays = max(1,int(length/3.4))
                for floor in range(max(1,int(height/3))):
                    for i in range(bays):
                        mid = a+d*length*(i+.5)/bays+up*(floor*3)
                        for pad,dist,tag,tone in ((.1,.035,"Paint",(.65,.64,.6)),(0,.05,"Glass",(.075,.14,.17))):
                            face([mid+d*u+up*v+normal*dist for u,v in
                                  [(-.83-pad,.93-pad),(.83+pad,.93-pad),(.83+pad,2.25+pad),(-.83-pad,2.25+pad)]],tag,tone)
    if faces:
        write(name,"Buildings",verts,faces,tags,colors)


for folder in sorted(root.glob("*/plan.json")):
    plan = json.loads(folder.read_text())
    folder = folder.parent
    (folder/"fbx").mkdir(exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    for k in ("lat","lon","origin","crs"):
        scene[k] = plan[k]
    groups = {}
    tile_size = plan.get("tile_size",512)
    backdrop = (folder/("T_"+plan["name"]+"_Far.jpg")).exists()
    for key in ("Ground","Buildings","Water","Backdrop","Bank"):
        if key=="Backdrop" and not backdrop:
            continue
        groups[key] = bpy.data.collections.new(key)
        scene.collection.children.link(groups[key])
    catalog,seen = [],set()
    half = plan["width"]//2
    terrain = json.loads((folder/"terrain.json").read_text())
    grid = terrain["heights"]
    verts, faces = [], []
    for side in range(4 if backdrop else 0):
        for j in range(len(grid)-1):
            for k, radius in ((j,half),(j,4096),(j+1,4096),(j+1,half)):
                x,y = radius,(k*4-half)*radius/half
                for _ in range(side):
                    x,y = -y,x
                z = grid[int((y+half)/4)][int((x+half)/4)] if radius==half else -3
                verts.append((x,y,z))
            faces.append(tuple(range(len(verts)-4,len(verts))))
    if backdrop:
        write("Far_"+plan["name"],"Backdrop",verts,faces,["T_"+plan["name"]+"_Far"]*len(faces))
    if (folder/"bank.json").exists():
        verts,faces = [],[]
        for ring in json.loads((folder/"bank.json").read_text()):
            if len(ring)==3 and geometry.normal([Vector(v) for v in ring]).z<0:
                ring.reverse()
            faces.append(tuple(range(len(verts),len(verts)+len(ring))))
            verts.extend(ring)
        write("QuayEdge","Bank",verts,faces,["Apron"]*len(faces))
    step = terrain["step"]
    assert tile_size % step == 0 and len(grid)==2*half//step+1
    side = tile_size//step+1
    for tile in plan["tiles"]:
        x,y = tile["x"],tile["y"]
        verts = [(x+step*i,y+step*j,grid[(y+half)//step+j][(x+half)//step+i])
                 for j in range(side) for i in range(side)]
        faces = [(n,n+1,n+side+1,n+side) for n in range(side*(side-1)) if n%side<side-1]
        mat = Path(tile["file"]).stem
        write("Land_"+mat[2:],"Ground",verts,faces,[mat]*len(faces))
    if terrain["water"]:
        tris = terrain["water"]
        verts = [(x,y,0) for t in tris for x,y in t]
        faces = [tuple(range(i,i+3)) if geometry.normal([Vector(v) for v in verts[i:i+3]]).z>0
                 else (i,i+2,i+1) for i in range(0,len(verts),3)]
        write("BGT_Water","Water",verts,faces,["Water"]*len(faces))
    for page in plan["pages"]:
        data = json.loads((folder/page).read_text())
        for feat in data["features"]:
            building(feat,data["metadata"]["transform"])
    assert len(catalog)>20
    for area in bpy.context.screen.areas:
        if area.type=="VIEW_3D":
            view = area.spaces.active
            view.clip_end = 10000
            view.clip_start = .1
            view.region_3d.view_location = (0,0,0)
            view.region_3d.view_distance = plan["width"]*1.15
            view.overlay.show_floor = False
            view.shading.color_type = "TEXTURE"
    (folder/"objects.json").write_text(json.dumps(catalog,indent=2))
    bpy.ops.wm.save_as_mainfile(filepath=str(folder/(plan["name"]+".blend")))
    print("TEXEL_SAVED",folder,len(catalog))
