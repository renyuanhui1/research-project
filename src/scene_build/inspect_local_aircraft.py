"""Inspect local GLBs in Blender without executing their embedded scripts."""
import json
import sys
from pathlib import Path
import bpy
from mathutils import Vector

source, output = map(Path, sys.argv[sys.argv.index('--') + 1:])
rows = []
for slug in ('f-22', 'f-16', 'a-10', 'mig-29', 'su-35', 'su-57', 'f-15', 'f-35'):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source / (slug + '.glb')))
    parts = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    points = [o.matrix_world @ v.co for o in parts for v in o.data.vertices]
    low = [min(v[i] for v in points) for i in range(3)]
    high = [max(v[i] for v in points) for i in range(3)]
    rows.append(dict(slug=slug, low=low, high=high,
                     objects=[dict(name=o.name, size=list(o.dimensions)) for o in parts],
                     uv=all(bool(o.data.uv_layers) for o in parts),
                     images=[dict(name=i.name, size=list(i.size)) for i in bpy.data.images]))
output.write_text(json.dumps(rows, indent=2), encoding='utf8')
