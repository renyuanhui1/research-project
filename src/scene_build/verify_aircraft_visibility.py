"""Independent Blender/FBX readback for enlarged aircraft damage candidates."""
import hashlib
import json
import math
import sys
from pathlib import Path
import bpy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(old,folder,output):
    rows=json.loads((folder/'local-aircraft-geometry.json').read_text(encoding='utf8'))
    assert len(rows)==24 and len({r['replacement'] for r in rows})==24
    results=[]
    for row in rows:
        name=row['replacement']
        if row['severity']=='D0':
            for ext in ('.fbx','.blend','_overview.png','_top.png','_detail.png'):
                assert sha(old/(name+ext))==sha(folder/(name+ext)),(name,'D0 changed')
            continue
        bpy.ops.wm.open_mainfile(filepath=str(folder/(name+'.blend')),load_ui=False,use_scripts=False)
        obj=bpy.data.objects[name]
        mesh=obj.data
        assert mesh.uv_layers and all(slot.material for slot in obj.material_slots)
        assert all(math.isfinite(c) for v in mesh.vertices for c in v.co)
        evidence=json.loads(obj['damage_evidence_json'])
        assert evidence==row['evidence']
        assert evidence['modified_vertices']>50
        assert evidence['max_displacement_m']>(.6 if row['severity']=='D1' else 2.)
        assert min(evidence['opening_envelope_m'][0])>1.4
        assert evidence['inner_lining_faces']>0
        assert mesh.color_attributes.get('DamageWear')
        images=[i for i in bpy.data.images if i.source=='FILE']
        assert len(images)==3 and all(i.packed_file for i in images)
        blend_vertices=len(mesh.vertices)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=str(folder/(name+'.fbx')))
        objects=[o for o in bpy.context.scene.objects if o.type=='MESH']
        assert len(objects)==1
        imported=objects[0]
        points=[imported.matrix_world@v.co for v in imported.data.vertices]
        dims=[max(p[j] for p in points)-min(p[j] for p in points) for j in range(3)]
        assert all(abs(a-b)<.01 for a,b in zip(dims,row['dimensions_m'])),(name,dims,row['dimensions_m'])
        assert abs(min(p.z for p in points))<.04
        assert imported.data.uv_layers and imported.data.color_attributes
        assert sha(folder/(name+'.fbx'))==row['fbx_sha256']
        results.append(dict(name=name,severity=row['severity'],fbx_sha256=row['fbx_sha256'],
            blend_vertices=blend_vertices,fbx_vertices=len(imported.data.vertices),dimensions_m=dims,
            packed_images=3,max_displacement_m=evidence['max_displacement_m'],
            physical_validation=False,flight_validated=False))
        print('VISIBILITY_COLD_VERIFIED',name,flush=True)
    output.write_text(json.dumps(dict(verified=len(results),intact_controls_unchanged=8,
        checks=results,appearance_accepted=False),indent=2),encoding='utf8')


if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    verify(*map(Path,args))
