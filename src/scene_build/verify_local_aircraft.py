"""Cold-open Blender and FBX appearance assets; write independent evidence."""
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
import bpy


def main(folder, output):
    rows = json.loads((folder/'local-aircraft-geometry.json').read_text())
    assert len(rows)==24
    checks, families = [], {}
    for row in rows:
        name = row['replacement']
        bpy.ops.wm.open_mainfile(filepath=str(folder/(name+'.blend')),load_ui=False,use_scripts=False)
        obj = bpy.data.objects[name]
        assert obj.data.uv_layers and all(s.material for s in obj.material_slots)
        images = [i for i in bpy.data.images if i.source=='FILE']
        assert len(images)==3 and all(i.packed_file and tuple(i.size)==(1024,1024) for i in images),name
        assert all(math.isfinite(c) for v in obj.data.vertices for c in v.co),name
        digest = hashlib.sha256()
        for v in obj.data.vertices:
            digest.update(struct.pack('<fff',*v.co))
        for p in obj.data.polygons:
            digest.update(struct.pack('<'+'I'*len(p.vertices),*p.vertices))
        geometry_hash = digest.hexdigest()
        families.setdefault(row['model'],set()).add(geometry_hash)
        if row['severity']!='D0':
            evidence=json.loads(obj['damage_evidence_json'])
            assert evidence['inner_lining_faces']>0 and evidence['modified_vertices']>25
            assert obj.data.color_attributes.get('DamageWear')
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=str(folder/(name+'.fbx')))
        parts=[o for o in bpy.context.scene.objects if o.type=='MESH']
        assert len(parts)==1 and parts[0].data.uv_layers,name
        mesh=parts[0].data
        points=[parts[0].matrix_world@v.co for v in mesh.vertices]
        dimensions=[max(p[j] for p in points)-min(p[j] for p in points) for j in range(3)]
        assert all(abs(a-b)<.01 for a,b in zip(dimensions,row['dimensions_m'])),(name,dimensions)
        colors=mesh.color_attributes
        if row['severity']!='D0':
            assert colors and max(d.color[0] for d in colors[0].data)>.1,name
        outputs={}
        for ext in ('.blend','.fbx','_overview.png','_top.png','_detail.png'):
            p=folder/(name+ext)
            assert p.exists() and p.stat().st_size>1000,p
            outputs[p.name]=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        checks.append(dict(name=name,model=row['model'],severity=row['severity'],
                           source_sha256=row['source_sha256'],generator_sha256=row['generator_sha256'],
                           blend_geometry_sha256=geometry_hash,packed_images=3,fbx_vertices=len(mesh.vertices),
                           fbx_uv_layers=len(mesh.uv_layers),fbx_color_attributes=len(colors),outputs=outputs))
        print('COLD_VERIFIED',name,flush=True)
    assert len(families)==8 and all(len(v)==3 for v in families.values())
    output.write_text(json.dumps(dict(verified=24,distinct_geometry_per_family=True,
                      checks=checks,appearance_only=True),indent=2),encoding='utf8')
    print('COLD_VERIFIED_ALL 24',flush=True)


if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    main(Path(args[0]),Path(args[1]))
