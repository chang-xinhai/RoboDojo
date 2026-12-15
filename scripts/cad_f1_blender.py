"""F1 blind quarter-turn fixture. Run blender --background --python scripts/cad_f1_blender.py.

Construction is in mm to keep CSG well conditioned. Bake to Z-up metres exactly
once. Origin of the fairing is the midpoint between bore mouths. The two boss
origins are their mounting faces. The stud's free end is along local +Z.
"""
from math import asin, cos, pi, sin, sqrt
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from pxr import Gf, Usd, UsdGeom, UsdShade

ROOT = Path(__file__).resolve().parents[1] / "assets"
USD, OBJ = ROOT / "usd", ROOT / "meshes"
TAU = 2 * pi

# Linear light. Every finish is a self-contained Preview Surface, including the
# strand pattern on the hose. There are no external images to relocate.
FINISHES = {
    "Rosso": ((.48, .006, .014), .42, .20, .58),
    "Candy": ((.73, .012, .009), .33, .21, .52),
    "Oxblood": ((.175, .003, .009), .39, .26, .42),
    "Carbon": ((.014, .018, .024), .36, .37, .21),
    "Twill": ((.036, .044, .058), .48, .34, .21),
    "Ice": ((.83, .86, .87), .19, .23, .25),
    "Signal": ((1., .28, .008), .28, .24, .28),
    "Anodic": ((.042, .056, .075), .79, .31, .12),
    "Gunmetal": ((.115, .148, .196), .84, .29, .1),
    "Black": ((.007, .009, .013), .12, .51, 0),
    "Nickel": ((.61, .66, .72), .93, .21, .09),
    "Cut": ((.84, .88, .92), .95, .14, .09),
    "Ti": ((.48, .51, .56), .88, .26, .12),
    "Flutes": ((.185, .21, .25), .86, .31, 0),
    "Copper": ((.73, .285, .09), .93, .24, .18),
    "Hose": ((.92, .048, .004), .10, .24, .45),
    "Braid": ((.33, .36, .39), .92, .23, .27),
}


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    units = bpy.context.scene.unit_settings
    units.system, units.scale_length = "METRIC", 1.0
    for name, (color, metal, rough, coat) in FINISHES.items():
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        mat.diffuse_color = (*color, 1)
        shader = mat.node_tree.nodes.get("Principled BSDF")
        for key, value in (("Base Color", (*color, 1)), ("Metallic", metal),
                           ("Roughness", rough), ("Coat Weight", coat), ("Coat Roughness", .11)):
            shader.inputs[key].default_value = value


def edit(obj, bevel=0, triangulate=False):
    """Orient each connected surface consistently, preserving authored sharp edges."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    if triangulate:
        # Exact CSG can split a cardinal extremum at sin(pi) and 0.
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    if bevel:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=3, affect="EDGES")
    if triangulate:
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bm.normal_update()
    for e in bm.edges:
        e.smooth = e.calc_face_angle(pi) < .49
    for face in bm.faces:
        face.smooth = True
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return obj


def solid(name, verts, faces, finishes, bevel=0):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if isinstance(finishes, str):
        finishes = [finishes] * len(faces)
    for mat in dict.fromkeys(finishes):
        mesh.materials.append(bpy.data.materials[mat])
    for face, mat in zip(mesh.polygons, finishes, strict=True):
        face.material_index = mesh.materials.find(mat)
    return edit(obj, bevel)


def paint(obj, poly, name):
    if obj.data.materials.find(name) < 0:
        obj.data.materials.append(bpy.data.materials[name])
    poly.material_index = obj.data.materials.find(name)


def csg(obj, tool, operation="DIFFERENCE"):
    mod = obj.modifiers.new("Machine", "BOOLEAN")
    mod.operation, mod.object, mod.solver = operation, tool, "EXACT"
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(tool, do_unlink=True)
    if not obj.data.polygons:
        raise ValueError(f"CSG failed on {obj.name}")
    return edit(obj)


def loft(name, rings, finish, closed=False):
    """Consecutive oriented sections. A cyclic profile makes a true annulus."""
    n = len(rings[0])
    verts = [v for ring in rings for v in ring]
    faces, colors = [], []

    def add(face, i, j):
        faces.append(face)
        colors.append(finish(i, j) if callable(finish) else finish)

    for i in range(len(rings) if closed else len(rings)-1):
        a, b = i*n, (i+1)*n % len(verts)
        for j in range(n):
            k = (j+1) % n
            add((a+j, a+k, b+k, b+j), i, j)
    if not closed:
        add(tuple(reversed(range(n))), -1, 0)
        add(tuple(range(len(verts)-n, len(verts))), len(rings)-1, 0)
    return solid(name, verts, faces, colors)


def box(name, center, size, finish, bevel=.25):
    rings = [[(center[0]+a*size[0]/2, center[1]+b*size[1]/2, center[2]+s*size[2]/2)
              for a, b in [(-1,-1),(1,-1),(1,1),(-1,1)]] for s in (-1,1)]
    return edit(loft(name, rings, finish), bevel)


def turned(name, profile, finish, center=(0,0,0), axis=2, n=96, closed=False):
    """(axial position, circumradius) sections, +X/+Y/+Z by cyclic permutation."""
    rings = []
    for t, r in profile:
        ring = []
        for j in range(n):
            p = (t, r*cos(TAU*j/n), r*sin(TAU*j/n))
            ring.append(tuple(center[k]+p[(k-axis) % 3] for k in range(3)))
        rings.append(ring)
    return loft(name, rings, finish, closed)


def screw(center, axis=2, radius=5, depth=3.5):
    # Real broached socket with a recessed black floor.
    r, d = radius, depth
    obj = turned("SocketCap", [(0,r-.2),(.2,r),(d-.3,r),(d,r-.3)], "Nickel", center, axis, 48)
    csg(obj, turned("Broach", [(d-.35,r*.51),(d+1,r*.51)], "Black", center, axis, 6))
    for p in obj.data.polygons:
        if abs(p.center[axis]-center[axis]-d+.35) < .01:
            paint(obj, p, "Black")
    return obj


def boss(hexagon):
    r = 12/sqrt(3) if hexagon else 6.4
    obj = turned("HexDrive" if hexagon else "RoundBlank",
                 [(0,r-.15),(.15,r),(6.18,r),(6.5,r-.32)],
                 lambda i,j: "Cut" if i in (0,2) else "Nickel", axis=0, n=6 if hexagon else 96)
    return obj


def fastener():
    # Grip centre is the grasp frame. A 14.5 guide rides the 16 bore. At full
    # insertion the thinner neck passes the 8 mm throat and the T clears its back.
    sections = [(-18,15.7),(-17.7,16),(-16.2,16),(-16,15.8),(-15.5,15.8),(-15.3,16)]
    for z in range(-12,13,3):
        sections.extend([(z-.85,16),(z-.48,15.62),(z+.48,15.62),(z+.85,16)])
    sections.extend([(15.3,16),(15.5,15.8),(16,15.8),(16.2,16),(17.7,16),(18,15.7),
                     (18,6.75),(27.7,6.75),(28,7.25),(35.3,7.25),(35.6,6.95),
                     (35.6,3.5),(39.75,3.5),(40,3.25)])

    def finish(i, j):
        if i < 0 or i == len(sections)-1:
            return "Ti"
        (z0,r0),(z1,r1) = sections[i:i+2]
        if r0 == r1 == 15.8:
            return "Copper"
        if r0 == r1 == 15.62:
            return "Flutes"
        if r0 != r1:
            return "Cut"
        return "Ti" if z0 < 18 else "Nickel"

    obj = turned("QuickTurn", sections, finish, n=96)
    # Integrate the lugs into the pin. Leave the last .2 mm as a pilot nose.
    csg(obj, box("CrossPin", (0,0,38.9), (2.4,18,1.8), "Nickel", .16), "UNION")
    for p in obj.data.polygons:
        x,y,z = p.center
        if z > 37.95 and abs(y) > 3.48:
            paint(obj, p, "Cut")
    return obj


def brake():
    # Successive transverse sections preserve the OD even on the eased return.
    # The braid is real interleaved face assignment, not texture file references.
    sections = []
    for i in range(-504,505):
        y = i*0.2
        t = min(1, max(0, (abs(y)-72)/28))
        x = -5*t*t*(3-2*t)
        slope = -np.sign(y)*30*t*(1-t)/28
        sections.append((y,x,slope,4,"Hose"))
    dies = [(100.8,4.95,"Copper"),(101,5.15,"Copper"),(102,5.15,"Nickel"),
            (102.25,5.4,"Nickel"),(103,5.4,"Flutes"),(103.3,5.15,"Nickel"),
            (104.2,5.15,"Nickel"),(104.5,5.4,"Nickel"),(109.5,5.4,"Nickel"),
            (109.8,5.15,"Flutes"),(110.7,5.15,"Nickel"),(111,5.4,"Nickel"),
            (112.7,5.4,"Nickel"),(113,5.1,"Copper"),(113,4,"Copper"),(119,4,"Nickel")]
    for y,r,m in dies:
        sections.insert(0,(-y,-5,0,r,m))
        sections.append((y,-5,0,r,m))
    n = 64
    rings = []
    for y,x,slope,r,_ in sections:
        dr = r/sqrt(1+slope*slope)
        rings.append([(x+dr*cos(TAU*j/n),y-slope*dr*cos(TAU*j/n),r*sin(TAU*j/n)) for j in range(n)])

    def braid(i,j):
        if not len(dies) <= i < len(sections)-len(dies)-1:
            return sections[i][4]
        u,v = (2*j+i) % 16,(2*j-i) % 16
        if u < 3 or v < 3:
            return "Cut" if (u < 3) ^ (j//4 % 2 == 0) else "Braid"
        return "Signal" if u == 9 else "Hose"

    hose = loft("StainlessOverbraid", rings, braid)
    # Banjo bolts and captive copper crush washers share a machined shoulder.
    for s in (-1,1):
        end = turned("Banjo", [(-12,6.9),(-11.6,7.3),(-10.6,7.3),(-10.6,7.5),(-.2,7.5),
                               (.1,7.2),(.1,6.5),(1.1,6.5),(1.1,5.4),(4,5.4),(4.3,5.1)],
                     "Nickel", (0,s*123,0), 0, 64)
        csg(hose, end, "UNION")
    for p in hose.data.polygons:
        x,y,z = p.center
        if abs(y) > 115.4:
            paint(hose,p,"Copper" if x < -10.6 or .1 < x < 1.1 else "Nickel")
    return hose


def key_ring(x,cy,r):
    """Round bore plus two narrow through-keyways for an 18 x 2.4 T-bar."""
    a = asin(1.6/r)
    upper = [(9.6,1.6)]+[(r*cos(t),r*sin(t)) for t in np.linspace(a,pi-a,41)]+[(-9.6,1.6)]
    return [(x,cy+y,z) for y,z in upper+[(-y,-z) for y,z in upper]]


def pierce(obj, cy):
    csg(obj, box("Receiver", (8.65,cy,0),(5.7,26,26),"Gunmetal",.25), "UNION")
    # Keyway walls are continuous through both the countersink and the backplate.
    # Cutting the two shoulders separately avoids zero-width loft faces.
    for profile in [[(-1,9),(0,9),(1,8),(6,8)], [(5.95,4),(7.7,4)]]:
        csg(obj, loft("KeyReamer", [key_ring(x,cy,r) for x,r in profile], "Black"))
    csg(obj, box("TurningChamber", (9,cy,0),(2.8,20,20),"Black",0))
    return obj


def skin_x(y):
    u = max(0,abs(y)-48)/96
    return 24*u*u, 6*sqrt(1+(.5*u)**2)


def crown(y):
    return np.interp(y, [-144,-100,-70,-52,66,78,144], [129.5,129.5,64,18.2,18.2,4,4])


def shell():
    # Negative-Y spine carries the cantilevered visor. The scallop on +Y
    # admits the palm above the receiver rail, with a finger on either side.
    ys = sorted({*range(-144,145,6),-100,-70,-52,94})
    rings = []
    for y in ys:
        x,t = skin_x(y)
        rings.append([(x,y,-110),(x+t,y,-110),(x+t,y,crown(y)),(x,y,crown(y))])
    panel = loft("Monocoque", rings, "Rosso")
    for cy in (-28,28):
        pierce(panel,cy)
    for p in panel.data.polygons:
        x,y,z = p.center
        dy = abs(abs(y)-28)
        if abs(y) < 47 and abs(z)<14 and dy<14:
            if x>=5.99:
                paint(panel,p,"Black" if dy<10.1 and abs(z)<10.1 else "Gunmetal")
            elif x>.001 and x<5.99:
                paint(panel,p,"Cut" if x<1 else "Anodic")
        if p.normal.x>.97 and x>=5.99:
            paint(panel,p,"Carbon")
        if abs(p.normal.z)>.7 and (abs(z)>14 or dy>14):
            paint(panel,p,"Oxblood")
    return panel


def livery():
    # Thin co-curved applique. Each boundary is defined on the same mould
    # stations as the skin. A pair of swept highlights follows the lower chine.
    for s in (-1,1):
        for j,(lo,hi,mat) in enumerate([(0,20,"Carbon"),(20,22,"Ice"),(24,25,"Signal"),
                                         (26,30,"Oxblood"),(34,35,"Candy")]):
            rings = []
            for k in range(0,145,6):
                y = s*k
                x,_ = skin_x(y)
                base = -110+38*(k/144)**1.65
                z0 = -109.9 if j == 0 else base+lo
                z1 = base+hi
                rings.append([(x-.09,y,z0),(x-.025,y,z0),(x-.025,y,z1),(x-.09,y,z1)])
            loft("Chine",rings,mat)
        # Machined bezel on the painted side. Flush relief is below 0.1 mm.
        turned("FlushSeat", [(-.08,10.2),(-.08,12.8),(0,12.8),(0,10.2)],
               "Gunmetal", (0,28*s,0), 0, closed=True)
        turned("Witness", [(-.09,11.6),(-.09,11.95),(-.08,11.95),(-.08,11.6)],
               "Cut", (0,28*s,0), 0, closed=True)
        # Swept side intakes and the three satin vanes beneath the headlight line.
        for j in range(4):
            rings = []
            for k in range(36+6*j,133-6*j,6):
                x,_ = skin_x(k)
                u = (k-36)/96
                mid = -56+37*u-7*sin(pi*u)
                h = .6+14*sin(pi*u)**.78
                z = mid if j==0 else mid+(j-2)*h*.47
                w = h if j==0 else .35+h*.044
                a,b = (.14,.02) if j==0 else (.32,.14)
                rings.append([(x-a,k*s,z-w),(x-b,k*s,z-w),(x-b,k*s,z+w),(x-a,k*s,z+w)])
            loft("Intake",rings,["Black","Twill","Gunmetal","Twill"][j])

    # Slash graphics on the tall outboard rib, with a narrow safety pinstripe.
    for y0,width,mat in [(-144,12,"Carbon"),(-131,3,"Ice"),(-127,1,"Signal"),(-125,7,"Oxblood")]:
        rings = []
        for y in sorted({y0,y0+width+30,*[k for k in range(-144,-60,6) if y0<k<y0+width+30]}):
            lo = max(-6,-6+(y-y0-width)*4.35)
            hi = min(124.5,-5.7+(y-y0)*4.35)
            x = np.interp(y, list(range(-144,-59,6)),[skin_x(k)[0] for k in range(-144,-59,6)])
            rings.append([(x-.1,y,lo),(x-.02,y,lo),(x-.02,y,hi),(x-.1,y,hi)])
        loft("Flash",rings,mat)
    box("LipHighlight",(-.06,0,131.4),(.12,298,1.3),"Candy",.04)


def fairing():
    panel = shell()
    parts = [panel]
    for s in (-1,1):
        high = 129.5 if s<0 else -39
        side = box("Return", (79,s*147,(high-110)/2), (110,6,high+110), "Rosso", .38)
        for k in range(3):
            csg(side,box("Louvers",(67+18*k,s*150,-67),(11,.6,3),"Carbon",.08))
        for p in side.data.polygons:
            x,y,z = p.center
            if y*s<144.1 or x>133.7 or (abs(z+67)<1.6 and y*s<149.99):
                paint(side,p,"Carbon")
        parts.append(side)
        # Saddle for the banjo eye. Follow the curved back surface.
        rings = []
        for y in [114,120,126,132]:
            x,t = skin_x(y)
            rings.append([(x+t,s*y,-53),(33,s*y,-53),(33,s*y,-37),(x+t,s*y,-37)])
        parts.append(loft("HoseSaddle",rings,"Anodic"))
    parts.append(box("SunBlade",(45,0,132.25),(90,300,5.5),"Carbon",.38))
    parts.append(box("TrailingEdge",(112,141,132.25),(44,18,5.5),"Carbon",.31))
    parts.append(box("RearStay",(126,147,45.25),(16,6,168.5),"Oxblood",.35))
    # A short dark return covers both D405 entrance pupils near the top of
    # the rail. Its footprint ends before the lateral hand opening.
    rings = []
    for y in (-48,48,54,60,66):
        x = sum(skin_x(y))
        rings.append([(x,y,14),(10,y,14),(10,y,18.1),(x,y,18.1)])
    parts.append(loft("LightTrap",rings,"Carbon"))
    return parts


def stand():
    box("Bench_Plate", (55,0,-154), (150,300,12), "Anodic", .4)
    for s in (-1,1):
        # 125 x 250 mm bolt pattern on the 25 mm grid.
        for x in (0,125):
            screw((x,125*s,-148))
        box("Riser", (38,100*s,-129),(68,24,38),"Gunmetal",.32)
        for x in (12,64):
            for side in (-1,1):
                box("Riser", (x,100*s+12.1*side,-129),(6,.2,37.4),"Anodic",.06)
        screw((94,s*100,-148),radius=4,depth=3)
    box("Bench_RedIndex",(-20.04,0,-154),(.08,74,1.1),"Candy",0)


def tray():
    box("MagneticBase",(0,0,3),(106,140,6),"Gunmetal",.4)
    for s in (-1,1):
        box("Rail",(0,68*s,9),(106,4,6),"Anodic",.28)
        box("Rail",(51*s,0,9),(4,132,6),"Anodic",.28)
    turned("Keeper", [(6,12),(6,22.7),(6.3,23),(29,23),(29,22.8),(31,22.8),(31,12)],
           lambda i,j: ["Anodic","Cut","Anodic","Cut","Copper","Black","Gunmetal"][i],closed=True)
    for r,mat in [(28,"Signal"),(30,"Nickel")]:
        turned("Datum", [(6,r),(6,r+.45),(6.07,r+.45),(6.07,r)],mat,closed=True)


def validate(obj):
    """Check each oriented component using bmesh after final triangulation."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    bad = sum(not e.is_manifold or not e.is_contiguous for e in bm.edges)
    assert not bad and all(v.is_manifold for v in bm.verts), (obj.name,bad)
    assert all(f.calc_area()>1e-10 for f in bm.faces), obj.name
    volume = bm.calc_volume(signed=True)
    assert volume>0, (obj.name,volume)
    bm.free()
    return volume


def write_mesh(name, objects):
    path = OBJ / f"f1_{name}.obj"
    volume = 0
    count = 0
    with path.open("w",encoding="ascii") as stream:
        stream.write("# RoboExact F1 | metres | Z up\n")
        for obj in objects:
            volume += validate(obj)
            mesh = obj.data
            for v in mesh.vertices:
                stream.write("v %.10f %.10f %.10f\n" % tuple(v.co*.001))
            for p in mesh.polygons:
                stream.write("f %d %d %d\n" % tuple(i+count+1 for i in p.vertices))
            count += len(mesh.vertices)
    print(f"F1 {name}: {count} vertices, non_manifold_edges=0, outward, {volume:.3f} mm^3")


def check_usd(path, expected):
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    assert str(root.GetPath()) == "/Asset"
    assert UsdGeom.GetStageUpAxis(stage)=="Z" and UsdGeom.GetStageMetersPerUnit(stage)==1
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=False)
    bounds = cache.ComputeWorldBound(root).ComputeAlignedRange()
    actual = np.array([bounds.GetMin(),bounds.GetMax()])*1000
    np.testing.assert_allclose(actual, expected, atol=.002)
    materials = [p for p in stage.Traverse() if p.IsA(UsdShade.Material)]
    assert len(materials)>=2
    layer = stage.GetRootLayer()
    assert not layer.GetExternalReferences()
    data = layer.ExportToString()
    assert not any(t in data for t in ("@/", "@file:", "/Users/", "/home/", "/private/", "C:\\"))
    assert "UsdPreviewSurface" in data
    print(f"{path.name}: {len(materials)} PBR finishes, mm {actual.round(3).tolist()}")


def receiver_variants(path):
    # The captive anti-turn key belongs in the dummy chamber only. No feature
    # on the visible side of either seat changes with this variant.
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    variants = root.GetVariantSets().AddVariantSet("true_slot")
    for index, y in enumerate((28,-28)):
        variants.AddVariant(str(index))
        variants.SetVariantSelection(str(index))
        with variants.GetVariantEditContext():
            key = UsdGeom.Cube.Define(stage, "/Asset/Stop")
            key.CreateSizeAttr(1)
            key.AddTranslateOp().Set(Gf.Vec3d(.0084,y*.001,.0091))
            key.AddScaleOp().Set(Gf.Vec3f(.0016,.004,.0018))
            key.CreateDisplayColorAttr([(.007,.009,.013)])
    variants.SetVariantSelection("0")
    stage.GetRootLayer().Save()


def export(name, parts=(), obj_name=None):
    objects = list(bpy.context.scene.objects)
    for obj in objects:
        edit(obj,triangulate=True)
    if parts:
        write_mesh(obj_name or name, parts)
    points = np.array([tuple(v.co) for ob in objects for v in ob.data.vertices])
    expected = [points.min(0),points.max(0)]
    for obj in objects:
        obj.data.transform(Matrix.Scale(.001,4))
        obj.data.update()
    path = USD/f"f1_{name}.usd"
    status = bpy.ops.wm.usd_export(
        filepath=str(path), selected_objects_only=False, export_animation=False,
        export_normals=True, export_uvmaps=True, export_materials=True,
        generate_preview_surface=True, generate_materialx_network=False,
        export_textures_mode="KEEP", relative_paths=True, convert_orientation=False,
        root_prim_path="/Asset", meters_per_unit=1., export_lights=False, export_cameras=False)
    assert status=={"FINISHED"}
    if name=="fairing_assembly":
        receiver_variants(path)
    check_usd(path,expected)


def main():
    for folder in (USD,OBJ):
        folder.mkdir(parents=True,exist_ok=True)
    for name,make in (("hex_boss",lambda:boss(True)), ("dummy_boss",lambda:boss(False)),
                      ("fastener_stud",fastener), ("brake_line",brake)):
        reset()
        export(name,[make()])
    reset()
    tray()
    export("parts_tray")
    reset()
    parts = fairing()
    livery()
    stand()
    export("fairing_assembly",parts,"fairing_wall")
    print("F1 export verified")


if __name__ == "__main__":
    main()
