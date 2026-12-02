"""Build larger, connected static aircraft damage; preserve the ten D0 assets.

Blender --factory-startup --disable-autoexec --python SCRIPT -- OLD OUT [MODEL ...]
Input is the project's own cold-verified D0 blend library, never a downloaded script.
The art-direction labels are not calibrated engineering damage predictions.
"""
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import airport_local_aircraft as skin

# Normalized coordinates: longitudinal X (nose positive), lateral Y.
# Shape and affected side vary across families, not merely the number of holes.
PLANS = {
    'f-22': dict(wing_x=-.10, chord=.37, side=1, d1='wing', d2_angle=82),
    'f-16': dict(wing_x=-.08, chord=.31, side=-1, d1='back', d2_angle=96, raised_back_lip=True),
    'a-10': dict(wing_x=-.01, chord=.22, side=1, d1='wing', d2_angle=72),
    'mig-29': dict(wing_x=-.11, chord=.31, side=-1, d1='wing', d2_angle=88),
    'su-35': dict(wing_x=-.11, chord=.32, side=1, d1='tail', d2_angle=103),
    'su-57': dict(wing_x=-.08, chord=.36, side=-1, d1='back', d2_angle=76),
    'f-15': dict(wing_x=-.08, chord=.28, side=-1, d1='wing', d2_angle=94),
    'f-35': dict(wing_x=-.09, chord=.29, side=1, d1='wing', d2_angle=84),
}


def smooth(lo, hi, value):
    t = max(0., min(1., (value-lo)/(hi-lo)))
    return t*t*(3-2*t)


def deform(obj, size, plan, grade):
    """Continuous rolled hinge through upper/lower shell, not detached triangles."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    half = size.y/2
    side = plan['side'] * (1 if grade == 'D1' else -1)
    mode = plan['d1'] if grade == 'D1' else 'wing'
    hinge = half*(.60 if grade == 'D1' else .34)
    wing_x = plan['wing_x']*size.x
    chord = plan['chord']*size.x
    # Only subdivide the broad bend band; retain the rest of the source topology.
    for _ in range(2):
        edges = [e for e in bm.edges if e.calc_length()>.23 and any(
            side*v.co.y > hinge-.7 and abs(v.co.x-wing_x)<chord*.60 and v.co.z>.65
            for v in e.verts)] if mode == 'wing' else []
        if not edges:
            break
        bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
    changed, max_shift, weighted_center, total = 0, 0., Vector(), 0.
    for v in bm.verts:
        p = v.co.copy()
        if p.z < .65:  # landing gear and original contact surface remain untouched
            continue
        if mode == 'wing':
            d = side*p.y-hinge
            xmask = 1-smooth(chord*.43, chord*.64, abs(p.x-wing_x))
            weight = smooth(-.45,.65,d)*xmask
            if weight <= 0:
                continue
            # Integrate a curved hinge, then keep the outer panel approximately
            # rigid. A gradual transition avoids a flat clipping plane.
            angle = math.radians(36 if grade=='D1' else plan['d2_angle'])
            band = .75 if grade=='D1' else 1.1
            t = max(0.,d)
            roll = min(t,band)
            theta = angle*roll/band
            across = band/angle*math.sin(theta) + max(0.,t-band)*math.cos(angle)
            rise = band/angle*(1-math.cos(theta)) + max(0.,t-band)*math.sin(angle)
            target = p.copy()
            target.y = side*(hinge+across)
            target.z += rise
            target.x += (.12 if grade=='D1' else -.28)*smooth(0,half-hinge,t)*math.sin(p.x*1.2)
            # Broad folds near the curved hinge; no vertex-wise random spikes.
            target.z += (.16 if grade=='D1' else .30)*math.exp(-((d-.35)/.65)**2)*math.sin((p.x-wing_x)*3.1)
            v.co = p.lerp(target,weight)
        elif mode == 'back':
            # Broad upper-fuselage shell collapse with a visible asymmetric shoulder.
            wx, wy = .15*size.x, .17*size.y
            r = math.hypot((p.x+.04*size.x)/wx, (p.y-side*.045*size.y)/wy)
            top = smooth(size.z*.24,size.z*.45,p.z)
            weight = (1-smooth(.6,1.2,r))*top
            v.co.z -= .88*weight
            v.co.y += side*.50*weight
            v.co.x -= .20*weight
            if plan.get('raised_back_lip'):
                # Connected outer shoulder rises beside the recessed opening.
                # Use a broad smooth fold, not dark paint or detached shards.
                along=1-smooth(.14*size.x,.23*size.x,abs(p.x+.04*size.x))
                shoulder=math.exp(-((side*p.y-.105*size.y)/(.060*size.y))**2)
                lift=along*shoulder*top
                v.co.z+=1.45*lift
                v.co.y+=side*.40*lift
                v.co.x+=.18*lift
        else:
            # Connected rear-body and tail lean, not a tiny tip kink.
            weight = (1-smooth(-.30*size.x,-.15*size.x,p.x))*smooth(1.,2.3,p.z)
            v.co.y += side*1.30*weight
            v.co.z -= .45*weight
            v.co.x += .28*weight
        shift = (v.co-p).length
        if shift>.015:
            changed += 1
            max_shift = max(max_shift,shift)
            weighted_center += v.co*shift
            total += shift
    assert changed>50 and max_shift>(.6 if grade=='D1' else 2.), (mode,changed,max_shift)
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    return dict(deformation=mode,side=side,modified_vertices=changed,max_displacement_m=max_shift,
                inspection_local_m=list(weighted_center/total))


def openings(size, plan, grade):
    side = plan['side']*(1 if grade=='D1' else -1)
    # Wide, coherent tear in retained skin adjacent to the rolled wing root.
    # It is a secondary cue; the outer-wing silhouette carries the distant cue.
    if grade=='D1' and plan['d1']=='back':
        return [((-.04 if plan.get('raised_back_lip') else -.025)*size.x,
                 side*(.025 if plan.get('raised_back_lip') else .045)*size.y,
                 (.16 if plan.get('raised_back_lip') else .125)*size.x,
                 (.125 if plan.get('raised_back_lip') else .105)*size.y,1.7)]
    if grade=='D1' and plan['d1']=='tail':
        return [(-.24*size.x,side*.12*size.y,.095*size.x,.095*size.y,2.4)]
    return [(plan['wing_x']*size.x,side*(.25 if grade=='D1' else .16)*size.y,
             (.115 if grade=='D1' else .155)*size.x,
             (.080 if grade=='D1' else .12)*size.y, .9+side)]


def rupture(obj,size,plan,grade,recipes):
    """Keep the real boundary topology; never project many loops onto one rim."""
    patches=openings(size,plan,grade)
    shells={i for i,mat in enumerate(obj.data.materials)
            if 'airframe' in recipes.get(mat.name,{}).get('original_material','').lower()}
    assert shells
    bm=bmesh.new()
    bm.from_mesh(obj.data)
    skin.refine(bm,patches,shells)
    original=skin.surface_tree(bm,shells)
    ceiling=max(v.co.z for v in bm.verts)+1
    # Local ray heights distinguish thin wings from a tall canopy or fin.
    roofs=[]
    for x,y,rx,ry,phase in patches:
        z=skin.skin_z(original,x,y,ceiling)
        assert z is not None
        roofs.append(z)
    removed=[]
    for f in bm.faces:
        if f.material_index not in shells:continue
        p=f.calc_center_median()
        k=min(range(len(patches)),key=lambda i:skin.patch_radius(p,patches[i]))
        if skin.patch_radius(p,patches[k])<.82:
            top=skin.skin_z(original,p.x,p.y,ceiling)
            if top is not None and p.z>top-.08:
                removed.append(f)
    assert len(removed)>40
    # Recess the actual removed surface, rather than putting a rectangular
    # sample grid under a curved/thin wing (which protruded as a sawtooth skirt).
    old_vertices=list({v for f in removed for v in f.verts})
    old_index={v:i for i,v in enumerate(old_vertices)}
    liner_points=[v.co.copy() for v in old_vertices]
    liner_faces=[[old_index[v] for v in f.verts] for f in removed]
    bordering={e for f in removed for e in f.edges}
    bmesh.ops.delete(bm,geom=removed,context='FACES')
    boundary=[e for e in bordering if e.is_valid and e.is_boundary]
    # Do not force irregular, disconnected mesh loops onto a common ellipse:
    # that was what produced long spikes and overlapping narrow triangles.
    moved=0
    for v in bm.verts:
        if not any(f.material_index in shells for f in v.link_faces):continue
        p=v.co.copy()
        k=min(range(len(patches)),key=lambda i:skin.patch_radius(p,patches[i]))
        r=skin.patch_radius(p,patches[k])
        if not .65<r<1.6:continue
        top=skin.skin_z(original,p.x,p.y,ceiling)
        if top is None or p.z<top-.20:continue
        x,y,rx,ry,phase=patches[k]
        a=math.atan2((p.y-y)/ry,(p.x-x)/rx)
        fall=math.exp(-((r-.98)/.28)**2)
        v.co.z+=fall*(.11+.14*math.sin(2*a+phase))
        moved+=1
    slot=skin.metal_material(obj,obj.name+'_ExposedEdge',recipes)
    mat=bpy.data.materials.new(obj.name+'_InnerLiner')
    mat.use_nodes=True
    bsdf=mat.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value=(.12,.13,.13,1)
    bsdf.inputs['Metallic'].default_value=.35
    bsdf.inputs['Roughness'].default_value=.7
    recipes[mat.name]=dict(color=[.12,.13,.13,1],metallic=.35,roughness=.7,two_sided=True)
    inner_slot=len(obj.data.materials)
    obj.data.materials.append(mat)
    # A thin wing has little cavity depth. Keep backing inside its actual shell;
    # deeper fuselage openings may expose a more recessed surface.
    depth=.07 if plan['d1']=='wing' or grade=='D2' else .28
    verts=[]
    for old_v,p in zip(old_vertices,liner_points):
        current=old_v.co.copy() if old_v.is_valid else p
        verts.append(bm.verts.new(current-Vector((0,0,depth))))
    for face in liner_faces:
        f=bm.faces.new([verts[i] for i in face])
        f.material_index=inner_slot
    connected=0
    for edge in boundary:
        a,b=edge.verts
        if a in old_index and b in old_index:
            f=bm.faces.new((a,b,verts[old_index[b]],verts[old_index[a]]))
            f.material_index=slot
            connected+=1
    assert connected==len(boundary),'Liner must share every retained tear boundary'
    lining=len(liner_faces)
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    # Only a few connected strips, no vertex-wise random flaps.
    flaps=skin.attached_flaps(obj,patches,shells,slot,scale=.8 if grade=='D1' else 1.2)
    wear=skin.surface_wear(obj,patches,roofs,shells,grade,recipes)
    obj['damage_patches_json']=json.dumps(patches)
    return dict(morphology='wide_connected_tear_with_rolled_assembly',physical_validation=False,
        removed_faces=len(removed),boundary_edges=len(boundary),skin_modified_vertices=moved,
        attached_skin_flaps=flaps,inner_lining_faces=lining,wear_vertices=wear,
        local_skin_heights_m=roofs,opening_envelope_m=[[p[2]*2,p[3]*2] for p in patches],
        damage_patch_local_m=[list(p[:2]) for p in patches])


def preview(obj,size,out):
    """Fast textured whole-object inspection; final acceptance uses UE cameras."""
    scene=bpy.context.scene
    scene.render.engine='BLENDER_WORKBENCH'
    scene.display.shading.light='STUDIO'
    scene.display.shading.color_type='TEXTURE'
    scene.display.shading.show_shadows=True
    scene.display.shading.show_cavity=True
    scene.display.shading.cavity_type='BOTH'
    scene.render.resolution_x=1100
    scene.render.resolution_y=850
    scene.render.resolution_percentage=100
    cam=bpy.data.objects.new('ReviewCamera',bpy.data.cameras.new('ReviewCamera'))
    scene.collection.objects.link(cam)
    scene.camera=cam
    cam.data.type='ORTHO'
    cam.data.ortho_scale=max(size.x,size.y)*1.3
    aim=Vector((0,0,size.z*.55))
    for label,offset in [('top',(0,-.001,40)),('oblique',(22,-26,27)),('reverse',(-22,26,27))]:
        cam.location=aim+Vector(offset)
        cam.rotation_euler=(aim-cam.location).to_track_quat('-Z','Y').to_euler()
        scene.render.filepath=str(out/(obj.name+'_'+label+'.png'))
        bpy.ops.render.render(write_still=True)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(out/(obj.name+'.blend')))


def build(old,out,selected,grades=('D1','D2')):
    out.mkdir(parents=True,exist_ok=True)
    old_rows=json.loads((old/'local-aircraft-geometry.json').read_text())
    old_recipes=json.loads((old/'fighter-materials.json').read_text())
    record_path=out/'local-aircraft-geometry.json'
    material_path=out/'fighter-materials.json'
    rows=json.loads(record_path.read_text()) if record_path.exists() else [r for r in old_rows if r['severity']=='D0']
    recipes=json.loads(material_path.read_text()) if material_path.exists() else dict(old_recipes)
    sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # Copy, do not re-export, the intact controls and their images.
    for r in old_rows:
        if r['severity']=='D0':
            for ext in ('.fbx','.blend','_overview.png','_top.png','_detail.png'):
                dest=out/(r['replacement']+ext)
                if not dest.exists(): shutil.copy2(old/dest.name,dest)
    texture_names={r[key] for r in old_recipes.values()
                   for key in ('texture','normal','metallic_roughness') if r.get(key)}
    for filename in texture_names:
        file=old/filename
        if not (out/file.name).exists(): shutil.copy2(file,out/file.name)
    for slug in selected:
        source_row=next(r for r in old_rows if r['model']==slug and r['severity']=='D0')
        base=source_row['replacement']
        for grade in grades:
            name=base[:-2]+grade
            done=next((r for r in rows if r['replacement']==name),None)
            if done and done.get('visibility_generator_sha256')==sha and all((out/(name+ext)).exists() for ext in ('.fbx','.blend','_top.png','_oblique.png','_reverse.png')):
                print('VISIBILITY_SKIP',name,flush=True)
                continue
            bpy.ops.wm.open_mainfile(filepath=str(old/(base+'.blend')),load_ui=False,use_scripts=False)
            obj=bpy.data.objects[base]
            for other in list(bpy.context.scene.objects):
                if other!=obj: bpy.data.objects.remove(other,do_unlink=True)
            obj.name=name
            # Use independent material names but keep original texture bytes/UVs.
            own={}
            for mat in obj.data.materials:
                previous=mat.name
                key=previous.replace(base,name)
                recipe=dict(old_recipes[previous])
                # Keep D0 image filenames: copied controls and damaged variants
                # share original maps, not brightness-coded damage labels.
                mat.name=key
                own[mat.name]=recipe
            size=Vector(source_row['dimensions_m'])
            # Tear the original shell first; deform liner, lips and retained skin
            # together, so nothing is left floating at the old wing position.
            evidence=rupture(obj,size,PLANS[slug],grade,own)
            evidence.update(deform(obj,size,PLANS[slug],grade))
            evidence['revision']='aircraft_visibility_20261202'
            evidence['physical_validation']=False
            evidence['damaged_parts']=(['主翼','翼根蒙皮'] if evidence['deformation']=='wing'
                else ['机背蒙皮','机身上部'] if evidence['deformation']=='back' else ['尾部','机背蒙皮'])
            evidence['description']=('局部组件明显翘曲或压溃，并有宽幅撕口与相连翻边，主体连续。' if grade=='D1'
                else '单侧主翼大段卷折并改变整机轮廓，翼根宽幅撕裂，内衬与翻边随组件连续变形。')
            obj['damage_evidence_json']=json.dumps(evidence)
            obj.data.update()
            low,high=skin.limits([v.co for v in obj.data.vertices])
            assert abs(low.z)<.04 and all(math.isfinite(c) for v in obj.data.vertices for c in v.co)
            assert obj.data.uv_layers and obj.data.color_attributes.get('DamageWear')
            bpy.ops.object.select_all(action='DESELECT')
            obj.select_set(True)
            bpy.context.view_layer.objects.active=obj
            bpy.ops.export_scene.fbx(filepath=str(out/(name+'.fbx')),use_selection=True,
                axis_forward='-Y',axis_up='Z',object_types={'MESH'},bake_anim=False,
                mesh_smooth_type='FACE',add_leaf_bones=False)
            preview(obj,Vector(high-low),out)
            row=dict(source_row, replacement=name,severity=grade,evidence=evidence,
                dimensions_m=list(high-low),bounds_min_m=list(low),bounds_max_m=list(high),
                visibility_generator_sha256=sha,fbx_sha256=hashlib.sha256((out/(name+'.fbx')).read_bytes()).hexdigest(),
                imported_into_ue=False,appearance_approved=False)
            rows=[r for r in rows if r['replacement']!=name]+[row]
            recipes.update(own)
            for path,data in ((record_path,rows),(material_path,recipes)):
                temp=path.with_suffix('.tmp')
                temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
                temp.replace(path)
            print('VISIBILITY_COMPLETE',name,json.dumps(evidence,ensure_ascii=False),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('models',nargs='*',choices=tuple(PLANS))
    parser.add_argument('--grades',nargs='+',choices=('D1','D2'),default=['D1','D2'])
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    build(args.old,args.out,args.models or list(PLANS),args.grades)
