"""Reuse the texture-aware importer without touching the reference levels."""
import sys,json
from pathlib import Path
import unreal as u
out=Path(__file__).parent
sys.path.insert(0,str(out))
import harbor_library_import as pbr
pbr.base="/Game/TexelStudioV5/Library"
for key in sorted({row["asset"] for row in json.loads((out/"fleet.json").read_text())}):
    pbr.model(out/"raw"/key/"model.gltf")
    u.log("STUDIO_OK library "+key)
    u.SystemLibrary.collect_garbage()
u.log("STUDIO_OK PBR complete")
