"""
LEGO Rock Band character importer (EXPERIMENTAL), and a general LEGO Rock Band milo mesh
importer.

LEGO Rock Band runs on Rock Band 2's engine, so most of its files read with the RB2 code:
the containers (DirectoryMeta 25), RndMesh 34, RndMat 47, the clothing texture slots
(target / diffuse_tex / two_color), OutfitConfig and the prefabs.dta schema. What differs:

  * The skeleton is the LEGO minifig rig, not RB2's bone_* rig: Hips > Spine > Spine1 >
    Neck > Head > Hat, the arms down to Left/RightWeapon, the legs down to *ToeBase, and
    Instrument_Joint under Hips (all named '<bone>.mesh'). Every outfit milo carries a
    full copy; miniupperpart_resource adds Peg (under Head) and hangs Hat from it.

  * Body parts come from three shared resource milos. An item milo (AjamesHead, a chest,
    a pair of legs) is usually textures only, and names its resource through the root
    directory's subdir (minihead/minihead_resource.milo), retargeting the resource's
    placeholder materials (dummy_face.mat, dummy_head.mat ...) to its own textures:

        heads   minihead_resource       Head0, Eye/Brow/Mouth_Blend0, Glasses
        torso   miniupperpart_resource  Torso0, Left/RightArm0, Left/RightHand0
        legs    minilowerpart_resource  UpperTorso0, Left/RightLeg0-2

  * Vertices are stored in each mesh's OWN space. Every skinned mesh satisfies
    inverse-bind x bone world = mesh world exactly, and only Head0 and the hands sit at
    identity - the torso is at z 22.65, the legs at +-3.92 / 6.7 and so on. So every
    mesh is put through its stored world transform here (skinned ones too), which is
    what the game's skinning amounts to.

  * Real morph targets. RndMeshBlend (rev 1) blends absolute shapes of its mesh; in the
    retail files the shapes live in an RndMeshAnim whose position key i is shape i (key 0
    == the mesh's own vertices; the mouth's default is key 27, which is also its stored
    mesh). They come in as shape keys. BlendShapesDriver face.bdrv maps 65 viseme /
    expression indices to mouth, eye and brow shapes; its tables are kept on the
    armature ('lrb_face_blendmaps') for the lipsync preview later.

  * Textures: RndTex 11 with an extra u32 before the path, and RndBitmap 2 laid out like
    revision 1 (see texture_importer.parse_tex).

Research notes: the project's research/lrb_characters_and_blendshapes.md.
"""

import json
import os
import re
import struct
import time

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from .io import read_milo_container_body
from .utilities import _log
from . import mesh_importer as mi
from . import rb2_creator_textures as cc
from . import rb2_character_importer as rb2
from . import lrb_textures as lt


# ---------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------

# Categories whose items are geometry (or name a resource milo that is).
MESH_PARTS = ('heads', 'torso', 'legs', 'hair', 'hats', 'wrists', 'glasses')
# Face print parts: textures for the face decal meshes, applied after the head.
FACE_PARTS = ('eyes', 'mouth', 'brow', 'beard')
INSTRUMENT_PARTS = ('guitar', 'bass', 'drum', 'mic')
# Where a part's geometry comes from when its milo names no resource milo.
RESOURCE_FALLBACK = {
    'heads': 'minihead_resource',
    'torso': 'miniupperpart_resource',
    'legs': 'minilowerpart_resource',
}
# Prefab instrument -> the outfit category it plays.
_PLAYED = {'guitar': 'guitar', 'bass': 'bass', 'drum': 'drum', 'drums': 'drum',
           'vocals': 'mic', 'vocal': 'mic', 'mic': 'mic'}
_NONE_ITEMS = re.compile(r'^(none|no_.*)$', re.IGNORECASE)

MILO_EXTS = ('.milo_xbox', '.milo_ps3', '.milo_wii', '.milo')


def lrb_root(context):
    addon = context.preferences.addons.get(__package__)
    path = getattr(addon.preferences, 'lrb_extracted_dir', "") if addon else ""
    path = bpy.path.abspath(path) if path else ""
    return path.rstrip("\\/") if path else ""


# ---------------------------------------------------------------------------------------
# DTB (binary DataArray) files: the dump keeps most .dta as gen/*.dtb
# ---------------------------------------------------------------------------------------

def _crypt_round(key):
    """One step of the DTB cipher's generator (32-bit signed arithmetic, C division)."""
    q = int(key / 0x1F31D)                      # truncates toward zero, like C
    ret = (key - q * 0x1F31D) * 0x41A7 - q * 0xB14
    ret = ((ret + 0x80000000) & 0xFFFFFFFF) - 0x80000000
    if ret <= 0:
        ret += 0x7FFFFFFF
    return ret


def decrypt_dtb(data):
    key = struct.unpack_from('<i', data, 0)[0]
    out = bytearray(len(data) - 4)
    for i in range(len(out)):
        key = _crypt_round(key)
        out[i] = data[4 + i] ^ (key & 0xFF)
    return bytes(out)


_DTB_TEXT = {2, 3, 4, 5, 7, 0x12, 0x20, 0x21, 0x22, 0x23, 0x25}
_DTB_TREE = {0x10, 0x11, 0x13}


class _DtbError(Exception):
    pass


def _dtb_parse(b, header):
    """Root array of an unencrypted DTB (version byte 1), with `header` bytes per array
    header (u16 count + line [+ id])."""
    def node(o, depth):
        if depth > 128:
            raise _DtbError("nested too deep")
        t = struct.unpack_from('<I', b, o)[0]; o += 4
        if t == 0:
            return struct.unpack_from('<i', b, o)[0], o + 4
        if t == 1:
            return struct.unpack_from('<f', b, o)[0], o + 4
        if t in _DTB_TEXT:
            n = struct.unpack_from('<I', b, o)[0]
            if n > 65536 or o + 4 + n > len(b):
                raise _DtbError("bad text length")
            text = b[o + 4:o + 4 + n].decode('latin-1')
            return (rb2.DtaString(text) if t == 0x12 else text), o + 4 + n
        if t in _DTB_TREE:
            return array(o, depth + 1)
        if t in (6, 8, 9, 0x24):
            return None, o + 4
        raise _DtbError(f"unknown node type {t:#x}")

    def array(o, depth):
        n = struct.unpack_from('<H', b, o)[0]
        o += header
        out = []
        for _ in range(n):
            v, o = node(o, depth)
            if v is not None:
                out.append(v)
        return out, o

    if not b or b[0] != 1:
        raise _DtbError("not a version-1 DTB")
    tree, end = array(1, 0)
    if end != len(b):
        raise _DtbError("trailing data")
    return tree


def read_dtb(path):
    with open(path, 'rb') as f:
        raw = f.read()
    for data in (raw, None):
        if data is None:
            try:
                data = decrypt_dtb(raw)
            except Exception:
                break
        for header in (10, 6):
            try:
                return _dtb_parse(data, header)
            except (_DtbError, struct.error):
                continue
    raise _DtbError(f"couldn't read {os.path.basename(path)} as a DTB")


def read_data_file(path):
    """Nested lists from a .dta (text) or .dtb (binary, encrypted or not)."""
    if path.lower().endswith('.dtb'):
        return read_dtb(path)
    return rb2.parse_dta(rb2._read_text(path))


def _walk_lists(tree):
    stack = [tree]
    while stack:
        x = stack.pop()
        if isinstance(x, list):
            yield x
            stack.extend(reversed(x))


# ---------------------------------------------------------------------------------------
# Prefabs, outfitloader and the locale
# ---------------------------------------------------------------------------------------

def load_prefabs(path):
    """{name: character dict} from prefabs.dta / prefabs.dtb (RB2's schema)."""
    if not path.lower().endswith('.dtb'):
        return rb2.parse_prefabs(path)
    chars = {}
    for top in read_dtb(path):
        if isinstance(top, list) and top and top[0] == 'prefab':
            for entry in top[1:]:
                if isinstance(entry, list) and entry and isinstance(entry[0], str):
                    chars[entry[0]] = rb2._character_from_entry(entry, entry[0])
    return chars


_CACHE = {}


def _cached(path, loader):
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    key = (loader.__name__, path)
    hit = _CACHE.get(key)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        value = loader(path)
    except Exception as e:
        _log(f"LRB character: couldn't read {path}: {e}")
        value = None
    _CACHE[key] = (mtime, value)
    return value


_DATA_FILES = {}      # root -> (built at, {lowercase file name: [paths]})


def _data_files(root):
    """{lowercase file name: [paths]} for every .dta / .dtb under the dump."""
    if not root or not os.path.isdir(root):
        return {}
    hit = _DATA_FILES.get(root)
    if hit and time.time() - hit[0] < 120:
        return hit[1]
    found = {}
    for r, _dirs, files in os.walk(root):
        for f in files:
            low = f.lower()
            if low.endswith(('.dta', '.dtb')):
                found.setdefault(low, []).append(os.path.join(r, f))
    _DATA_FILES[root] = (time.time(), found)
    return found


def _find_data_file(stem, near_path, root):
    """stem.dta / stem.dtb beside the prefabs file first, then anywhere in the dump."""
    near = os.path.dirname(os.path.abspath(near_path)) if near_path else ""
    for d in (near, os.path.dirname(near) if near else ""):
        for ext in ('.dta', '.dtb'):
            for name in (stem + ext,):
                p = os.path.join(d, name) if d else ""
                if p and os.path.isfile(p):
                    return p
    files = _data_files(root)
    for ext in ('.dta', '.dtb'):
        paths = files.get(stem + ext)
        if paths:
            return sorted(paths, key=len)[0]
    return None


def parse_outfit_catalog(path):
    """{category: {item: {field: value}}} from outfitloader.dta(b), every type merged."""
    cats = {}
    for lst in _walk_lists(read_data_file(path)):
        if not (lst and lst[0] == 'category'):
            continue
        for cat in lst[1:]:
            if not (isinstance(cat, list) and cat and isinstance(cat[0], str)):
                continue
            items = cats.setdefault(cat[0], {})
            for sub in cat[1:]:
                if isinstance(sub, list) and sub and sub[0] == 'outfits':
                    for it in sub[1:]:
                        if isinstance(it, list) and it and isinstance(it[0], str):
                            items[it[0]] = {f[0]: (f[1] if len(f) > 1 else None)
                                            for f in it[1:]
                                            if isinstance(f, list) and f
                                            and isinstance(f[0], str)}
    return cats


def find_locale_files(near_path, root):
    """The English locale: locale*.dta / .dtb beside the prefabs file, then the ones in the
    dump, English ('eng') folders first."""
    found = []
    near = os.path.dirname(os.path.abspath(near_path)) if near_path else ""
    if near and os.path.isdir(near):
        for f in sorted(os.listdir(near)):
            if f.lower().startswith('locale') and f.lower().endswith(('.dta', '.dtb')):
                found.append(os.path.join(near, f))
    picks = []
    for name, paths in _data_files(root).items():
        if name.startswith('locale'):
            picks.extend(paths)

    def rank(p):
        parts = [x.lower() for x in os.path.normpath(p).split(os.sep)]
        eng = any(x in ('eng', 'en', 'english') for x in parts)
        foreign = any(x in ('fre', 'deu', 'ger', 'ita', 'spa', 'esl', 'fra', 'jpn')
                      for x in parts)
        return (not eng, foreign, p.lower().endswith('.dtb'), len(p))
    for p in sorted(picks, key=rank):
        parts = [x.lower() for x in os.path.normpath(p).split(os.sep)]
        if any(x in ('fre', 'deu', 'ger', 'ita', 'spa', 'esl', 'fra', 'jpn') for x in parts):
            continue
        if p not in found:
            found.append(p)
    return found


def parse_locale(path):
    """{token: text} from a locale file's (token "text") entries."""
    out = {}
    for lst in _walk_lists(read_data_file(path)):
        if len(lst) >= 2 and isinstance(lst[0], str) and isinstance(lst[1], str) \
                and not isinstance(lst[0], rb2.DtaString):
            out.setdefault(lst[0], str(lst[1]))
    return out


def display_names(prefabs, near_path, root, explicit=""):
    """{prefab: display name}. The locale is searched for prefab_<name> and <name>; with
    no hit the character is named after its head (heads carry the character's name as
    their ui_name: LanceHead -> Quentin_Lance), through the locale when it has that token."""
    locale = {}
    paths = [explicit] if explicit else find_locale_files(near_path, root)
    for p in paths:
        got = _cached(p, parse_locale)
        if got:
            for k, v in got.items():
                locale.setdefault(k, v)
    catalog = {}
    ol = _find_data_file('outfitloader', near_path, root)
    if ol:
        catalog = _cached(ol, parse_outfit_catalog) or {}
    heads = {k.lower(): v for k, v in catalog.get('heads', {}).items()}
    names = {}
    for key, pf in (prefabs or {}).items():
        disp = locale.get(f"prefab_{key}") or locale.get(key)
        if not disp and key.lower().startswith('lego_'):
            # The band's placeholder slots (lego_guitar ...) wear a named character's head.
            head = next((item for cat, item, _c in pf['outfit'] if cat == 'heads'), None)
            ui = heads.get((head or "").lower(), {}).get('ui_name')
            if isinstance(ui, str) and ui and ui.lower() != 'no_blends':
                disp = locale.get(ui) or ui.replace('_', ' ')
        if not disp:
            # Most LRB prefab keys are names already: Mothership_Q, 'Mini Figg'.
            disp = key.replace('_', ' ')
        names[key] = disp
    return names


# ---------------------------------------------------------------------------------------
# Blend shapes: RndMeshBlend, RndMeshAnim, BlendShapesDriver
# ---------------------------------------------------------------------------------------

def _u32(b, o):
    return struct.unpack_from('>I', b, o)[0]


def _sym(b, o, max_len=512):
    n = _u32(b, o)
    if n > max_len or o + 4 + n > len(b):
        raise ValueError("bad symbol")
    s = b[o + 4:o + 4 + n]
    if not all(32 <= c < 127 for c in s):
        raise ValueError("unprintable symbol")
    return s.decode('latin-1'), o + 4 + n


def _object_header(b, o):
    """Hmx::Object as LRB writes it: u32 2, type symbol, u32, u8."""
    if _u32(b, o) != 2:
        raise ValueError("not an object header")
    _t, o = _sym(b, o + 4)
    return o + 5


def _chunks(body):
    marker = b'\xAD\xDE\xAD\xDE'
    starts, i = [0], 0
    while True:
        j = body.find(marker, i)
        if j < 0:
            break
        starts.append(j + 4)
        i = j + 4
    return [body[a:b - 4] for a, b in zip(starts, starts[1:])]


def _parse_meshblend(c):
    if _u32(c, 0) != 1:
        raise ValueError("not MeshBlend rev 1")
    o = _object_header(c, 4)
    mesh, o = _sym(c, o)
    owner, o = _sym(c, o)
    anim, o = _sym(c, o)
    n = _u32(c, o); o += 4
    if n > 1024:
        raise ValueError("bad input count")
    inputs = []
    for _ in range(n):
        s, o = _sym(c, o)
        inputs.append(s)
    nw = _u32(c, o); o += 4
    if nw > 4096 or o + 4 * nw != len(c):
        raise ValueError("weights don't end the object")
    weights = list(struct.unpack_from(f'>{nw}f', c, o))
    if not mesh.endswith('.mesh'):
        raise ValueError("no target mesh")
    return dict(mesh=mesh, owner=owner, anim=anim, inputs=inputs, weights=weights)


def _parse_meshanim_points(c, nverts):
    """[[(x, y, z) per vertex] per key, in frame order] from an RndMeshAnim, or None. The
    position keys start right after the header; the vertex count of the target mesh
    pins the spot (the header's anim block isn't documented for this revision)."""
    for s in range(17, min(len(c) - 8, 96)):
        k = _u32(c, s)
        if not (0 < k < 4096 and _u32(c, s + 4) == nverts):
            continue
        o = s + 4
        keys = []
        try:
            for _ in range(k):
                n = _u32(c, o); o += 4
                if n != nverts:
                    raise ValueError
                flat = struct.unpack_from(f'>{n * 3}f', c, o); o += n * 12
                frame = struct.unpack_from('>f', c, o)[0]; o += 4
                keys.append((frame, [flat[i:i + 3] for i in range(0, n * 3, 3)]))
        except (ValueError, struct.error):
            continue
        keys.sort(key=lambda kv: kv[0])
        return [pts for _f, pts in keys]
    return None


def _parse_bdrv(c):
    if _u32(c, 0) != 1:
        raise ValueError("not BlendShapesDriver rev 1")
    o = 4
    slots = []
    for _ in range(3):
        target, o = _sym(c, o)
        n = _u32(c, o); o += 4
        if n > 4096:
            raise ValueError("bad blendmap")
        slots.append((target, list(struct.unpack_from(f'>{n}i', c, o))))
        o += 4 * n
    _object_header(c, o)
    return slots


def read_blend_data(body, entries):
    """{'blends': {name: meshblend}, 'anims': {name: chunk}, 'driver': [(target, map)]}"""
    want_blend = [n for t, n in entries if t == 'MeshBlend']
    want_anim = [n for t, n in entries if t == 'MeshAnim']
    has_driver = any(t == 'BlendShapesDriver' for t, _n in entries)
    out = dict(blends={}, anims={}, driver=[])
    if not (want_blend or want_anim or has_driver):
        return out
    for c in _chunks(body):
        if len(c) < 16:
            continue
        if want_blend and len(c) < 65536:
            try:
                mb = _parse_meshblend(c)
                name = mb['owner'] if mb['owner'] in want_blend else None
                if name is None:
                    stem = mb['mesh'][:-len('.mesh')]
                    name = next((n for n in want_blend if n.startswith(stem + '.')), None)
                if name:
                    out['blends'][name] = mb
                    continue
            except (ValueError, struct.error):
                pass
        if want_anim:
            # Its keys owner (itself) is the symbol that ends the object.
            for n in want_anim:
                tail = struct.pack('>I', len(n)) + n.encode('latin-1')
                if c.endswith(tail) and n not in out['anims']:
                    out['anims'][n] = c
                    break
            else:
                pass
        if has_driver and not out['driver'] and len(c) < 65536:
            try:
                out['driver'] = _parse_bdrv(c)
            except (ValueError, struct.error):
                pass
    return out


# ---------------------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------------------

def _xform_points(points, w):
    M = mi._m4(w)
    return [tuple(px * M[0][j] + py * M[1][j] + pz * M[2][j] + M[3][j] for j in range(3))
            for px, py, pz in points]


def _to_mesh_world(m):
    """Puts a mesh's vertices (and normals) through its stored world transform - LRB
    stores them in the mesh's own space, skinned meshes included."""
    w = m.get('world_xfm')
    if w is None or mi._is_identity(mi._m4(w), tol=1e-6):
        return None
    rows = [w[0:3], w[3:6], w[6:9]]
    ninv = mi._inv4([list(r) + [0.0] for r in rows] + [[0.0, 0.0, 0.0, 1.0]])
    pts = _xform_points([v['co'] for v in m['verts']], w)
    for v, p in zip(m['verts'], pts):
        v['co'] = p
        nx, ny, nz = v['normal']
        if nx == 0.0 and ny == 0.0 and nz == 0.0:
            continue
        n = [nx * ninv[j][0] + ny * ninv[j][1] + nz * ninv[j][2] for j in range(3)]
        ln = sum(x * x for x in n) ** 0.5 or 1.0
        v['normal'] = tuple(x / ln for x in n)
    return w


def _milo_path(base_dir, ref):
    """A referenced milo ('minihead/minihead_resource') next to a file, any extension."""
    for ext in MILO_EXTS:
        p = os.path.normpath(os.path.join(base_dir, ref + ext))
        if os.path.isfile(p):
            return p
        gen = os.path.normpath(os.path.join(base_dir, os.path.dirname(ref), 'gen',
                                            os.path.basename(ref) + ext))
        if os.path.isfile(gen):
            return gen
    return None


def find_resource_near(path, max_up=3):
    """For a milo without meshes: the *_resource milo it names, found relative to it or in
    the folders around it (no dump folder needed - used by the plain mesh importer)."""
    try:
        has_mesh, refs = rb2.milo_refs(path)
    except Exception:
        return None
    if has_mesh:
        return None
    res = [r for r in refs if r.lower().endswith('_resource')]
    d = os.path.dirname(os.path.abspath(path))
    for r in res:
        for base in (d, os.path.dirname(d)):
            p = _milo_path(base, r)
            if p:
                return p
    names = {os.path.basename(r).lower() for r in res}
    up = d
    for _ in range(max_up):
        for rr, _dirs, files in os.walk(up):
            if rr[len(up):].count(os.sep) > 3:
                continue
            for f in files:
                stem = rb2._strip_ext(f)[0]
                if stem in names:
                    return os.path.join(rr, f)
        parent = os.path.dirname(up)
        if parent == up:
            break
        up = parent
    return None


def import_lrb_milo(context, path, armature=None, scope="", shape_keys=True,
                    exclude_lod=True, report=None):
    """Imports one LRB milo's meshes into the active collection. Returns (objects,
    face blendmaps or [])."""
    report = report if report is not None else []
    with open(path, 'rb') as f:
        body = read_milo_container_body(f.read())
    _rev, _dt, _dn, entries = mi._read_dir_entries(body)
    try:
        _dn, meshes, failed = mi.parse_rb2_meshes(path, allow_zero_normals=True)
    except mi.MeshImportError as e:
        report.append(f"{os.path.basename(path)}: {e}")
        return [], []
    for where, why in failed:
        report.append(f"{os.path.basename(path)}: {where} skipped ({why})")

    blend = read_blend_data(body, entries) if shape_keys else dict(blends={}, anims={},
                                                                  driver=[])
    by_mesh = {mb['mesh']: (bn, mb) for bn, mb in blend['blends'].items()}
    source = path + (f"|{scope}" if scope else "")
    bones = set(armature.data.bones.keys()) if armature is not None else set()

    objs = []
    for m in meshes:
        if m.get('is_helper'):
            continue
        if exclude_lod and (m.get('is_lod') or m.get('is_shadow')):
            continue
        n_verts = len(m['verts'])
        base_pts = [v['co'] for v in m['verts']]       # mesh space, before the transform
        world = _to_mesh_world(m)
        if not m.get('bone_names'):
            m['rigid_parent'] = m.get('trans_parent', '')
        obj = mi.build_mesh_object(context, m, armature, source=source)
        obj["lrb_source"] = os.path.basename(path)
        if world is not None:
            obj["lrb_mesh_world"] = [float(x) for x in world]
        if not m.get('bone_names') and m.get('rigid_parent') and armature is not None \
                and m['rigid_parent'] not in bones:
            _log(f"    '{m['name']}': hangs from '{m['rigid_parent']}', not a bone - static")
        objs.append(obj)

        hit = by_mesh.get(m['name'])
        if not hit:
            continue
        bname, mb = hit
        pts = None
        if mb['anim'] and mb['anim'] in blend['anims']:
            pts = _parse_meshanim_points(blend['anims'][mb['anim']], n_verts)
        if not pts:
            if mb['inputs']:
                report.append(f"{bname}: shapes from input meshes aren't supported yet")
            elif mb['anim']:
                report.append(f"{bname}: shapes in '{mb['anim']}' unreadable")
            continue
        _add_shape_keys(obj, bname, pts, mb['weights'], world, base_pts)

    if blend['driver']:
        _log(f"    face driver: " + ", ".join(f"{t} ({len(mp)} entries)"
                                               for t, mp in blend['driver']))
    return objs, blend['driver']


def _add_shape_keys(obj, blend_name, shapes, weights, world, base_pts):
    """Shape key i = shape i of the blend, absolute positions. The basis is the mesh as
    stored; the game shows the weighted average of the shapes (sum w_i shape_i / sum w_i),
    which the key values reproduce exactly for a single active shape."""
    stem = blend_name.rsplit('.', 1)[0]
    stem = re.sub(r'_?Blend\d*$', '', stem) or stem
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    matches = None
    for i, pts in enumerate(shapes):
        if len(pts) != len(obj.data.vertices):
            continue
        if matches is None and max(max(abs(a - b) for a, b in zip(p, q))
                                   for p, q in zip(pts, base_pts)) < 1e-5:
            matches = i
        wp = _xform_points(pts, world) if world is not None else pts
        sk = obj.shape_key_add(name=f"{stem} {i:02d}", from_mix=False)
        sk.data.foreach_set("co", [c for p in wp for c in p])
        sk.value = float(weights[i]) if i < len(weights) else 0.0
    obj["lrb_meshblend"] = blend_name
    obj["lrb_blend_default"] = int(max(range(len(weights)), key=lambda k: weights[k])) \
        if weights else -1
    _log(f"    '{obj.name}': {len(shapes)} shape key(s) from {blend_name}"
         + (f" (stored shape = key {matches})" if matches is not None else ""))


# ---------------------------------------------------------------------------------------
# Textures
# ---------------------------------------------------------------------------------------

def load_lrb_palettes(context, pal_path):
    """LEGO Rock Band's palettes into the LRB store (lrb_textures) - separate from the
    RB2 creator's. Returns a warning, or ''."""
    return lt.load_palette_milo(context, pal_path)


def _materials_of(objs):
    mats = []
    for o in objs:
        for slot in getattr(o, 'material_slots', ()):
            if slot.material is not None and slot.material not in mats:
                mats.append(slot.material)
    return mats


def dress(context, milo, chain, mesh_src, mats, colors=None, only_targets=None,
          warnings=None):
    """Builds `mats` from the item milo's texture slots, falling back to the slots of the
    milos behind it (its resource milo's own materials: the LegoShine overlays). Returns
    the names of the targets dressed."""
    warnings = warnings if warnings is not None else []
    try:
        info = cc.read_texture_milo(milo)
    except Exception as e:
        warnings.append(f"textures in {os.path.basename(milo)} unreadable ({e})")
        return set()
    res_slots = {}
    res_mats = {}
    for src in [c for c in (chain or []) if c != milo] + (
            [mesh_src] if mesh_src and mesh_src not in (chain or []) else []):
        if src == milo:
            continue
        try:
            res = cc.read_texture_milo(src)
        except Exception as e:
            _log(f"    textures in {os.path.basename(src)} unreadable: {e}")
            continue
        for sl in res.slots:
            if any(sl.get(k) for k in cc._TEX_KEYS):
                res_slots.setdefault(sl['target'], sl)
            if sl.get('from_mat'):
                res_mats.setdefault(sl['target'], sl)
        for n, t in res.texs.items():
            if cc._has_pixels(t) and not cc._has_pixels(info.texs.get(n)):
                info.texs[n] = t
    # An item milo only retargets textures; the Mat itself (blend mode, colour, specular)
    # is in the resource milo. AjamesHead's dummy_face.mat is alpha-blended there (the face
    # print is a decal over the head) - without this it would draw as an opaque patch.
    _texture_keys = set(cc._TEX_KEYS) | {'target', 'placeholders', 'placeholder_names'}
    for sl in info.slots:
        mat = res_mats.get(sl['target'])
        if mat and not sl.get('from_mat'):
            for k, v in mat.items():
                if k not in _texture_keys:
                    sl.setdefault(k, v)
    # Clothing composited at runtime: diffuse_tex names an empty '<name>_comp.tex' render
    # target (all zero in the file) that the game fills from custom_diffuse_tex - the art,
    # whose alpha selects the palette colour (0 = the art's own colour, 1 = colour 2).
    # That is RB2's two-colour rule with colour 1 left white, so the art is dressed as the
    # diffuse directly.
    for sl in info.slots:
        custom = sl.get('custom_diffuse_tex')
        if not (isinstance(custom, str) and custom and cc._has_pixels(info.texs.get(custom))):
            continue
        cur = sl.get('diffuse_tex') or ''
        tex = info.texs.get(cur)
        if (not cur or cur.lower().endswith('_comp.tex') or not cc._has_pixels(tex)
                or not tex['data'].strip(b'\0')):
            _log(f"    {sl['target']}: {cur or '(none)'} is composited at runtime - "
                 f"dressed from {custom}")
            sl['diffuse_tex'] = custom
    # Decals (the face prints on dummy_face.mat) are alpha-blended with z-mode 2: depth
    # tested but never written, so their transparent pixels hide nothing. Blender's blended
    # mode lets them occlude - Mouth_Blend0's clear skin-area faces cut a line through the
    # lips. Dithered (alpha as coverage, with depth) draws them as the game does.
    for sl in info.slots:
        if sl.get('blend') in (cc.BLEND_SRC_ALPHA, cc.BLEND_PREMULT) and sl.get('z_mode') == 2:
            sl['alpha_cut'] = True
    by_target = {sl['target']: sl for sl in info.slots}
    jobs = []
    for m in mats:
        base = m.get("milo_material") or cc._base_name(m.name)
        if only_targets is not None and base not in only_targets:
            continue
        sl = by_target.get(base)
        if sl is None and base in res_slots:
            sl = res_slots[base]
            info.slots.append(sl)
            by_target[base] = sl
        if sl is None:
            continue
        jobs.append((m, sl))
    if not jobs:
        return set()
    _done, warn = lt.dress_jobs(context, info, jobs, milo, choice_indices=colors)
    warnings.extend(warn)
    return {sl['target'] for _m, sl in jobs}


# ---------------------------------------------------------------------------------------
# Character
# ---------------------------------------------------------------------------------------

def _bone_count(path):
    try:
        return len(mi.read_file_bones(path))
    except Exception:
        return 0


def resolve_part(root, category, item, gender):
    """(item milo, mesh milo or None, chain) for one prefab part."""
    milo = rb2.find_milo(root, item, category, gender)
    if milo is None:
        return None, None, []
    try:
        mesh_src, chain = rb2.resolve_part_milos(root, milo, category, gender, item)
    except Exception as e:
        _log(f"    {category}: couldn't follow '{item}' ({e})")
        mesh_src, chain = None, [milo]
    if mesh_src is None and category in RESOURCE_FALLBACK:
        mesh_src = rb2.find_milo(root, RESOURCE_FALLBACK[category], category, gender) \
            or rb2.find_milo(root, RESOURCE_FALLBACK[category])
        if mesh_src and mesh_src not in chain:
            chain.append(mesh_src)
    return milo, mesh_src, chain


def build_character(op, context, root, key, pf, title):
    gender = pf['gender']
    warnings, skipped = [], []
    _log(f"===== LRB character (experimental): {key} '{title}' ({gender}) =====")

    coll = rb2._new_collection(context, title)
    coll["lrb_prefab"] = key
    coll["lrb_instrument"] = pf['instrument']
    coll["lrb_height"] = pf['height']
    coll["lrb_weight"] = pf['weight']

    played = _PLAYED.get(pf['instrument'].lower(), '')
    parts = []
    face_parts = []
    glasses_item = None
    for category, item, colors in pf['outfit']:
        if category == 'glasses':
            glasses_item = item
        if category in INSTRUMENT_PARTS:
            if op.instruments == 'NONE' or (op.instruments == 'PLAYED'
                                            and category != played):
                continue
        if _NONE_ITEMS.match(item):
            continue
        if category in FACE_PARTS:
            face_parts.append((category, item, colors))
            continue
        if category not in MESH_PARTS and category not in INSTRUMENT_PARTS:
            skipped.append(f"{category} ({item})")
            continue
        milo, mesh_src, chain = resolve_part(root, category, item, gender)
        if milo is None and category in RESOURCE_FALLBACK:
            # Keep the minifig whole: the bare body part, with its placeholder textures.
            milo = rb2.find_milo(root, RESOURCE_FALLBACK[category], category, gender)
            if milo is not None:
                mesh_src, chain = milo, [milo]
                warnings.append(f"{category}: '{item}' not found in the dump - using the "
                                f"bare {RESOURCE_FALLBACK[category]}")
        if milo is None:
            warnings.append(f"{category}: '{item}' not found in the dump")
            _log(f"  {category}: '{item}' NOT FOUND")
            continue
        parts.append(dict(category=category, item=item, colors=colors, milo=milo,
                          mesh_src=mesh_src, chain=chain))
        _log(f"  {category}: {item} -> "
             + (f"meshes from {os.path.basename(mesh_src)}" if mesh_src else "no meshes")
             + (f", textures from {os.path.basename(milo)}" if mesh_src != milo else ""))

    # Armature: the minifig rig, from the part milo with the most bones (the upper body's
    # adds Peg), then whatever the others add.
    armature = None
    if op.armature == 'ACTIVE':
        a = context.view_layer.objects.active
        armature = a if a is not None and a.type == 'ARMATURE' else None
        if armature is None:
            warnings.append("no armature selected - meshes imported without one")
    elif op.armature == 'BUILD':
        srcs = []
        for p in parts:
            if p['mesh_src'] and p['mesh_src'] not in srcs:
                srcs.append(p['mesh_src'])
        ranked = sorted(srcs, key=_bone_count, reverse=True)
        if ranked and _bone_count(ranked[0]):
            try:
                armature = rb2.build_master_armature(context, ranked[0], f"{title} rig")
                armature["lrb_prefab"] = key
                for s in ranked[1:]:
                    added = mi.add_file_bones(context, armature, mi.read_file_bones(s))
                    if added:
                        _log(f"  armature: + {', '.join(n for n, _p in added)} from "
                             f"{os.path.basename(s)}")
                _log(f"  armature: minifig rig from {os.path.basename(ranked[0])} "
                     f"({len(armature.data.bones)} bones)")
            except Exception as e:
                warnings.append(f"couldn't build the rig: {e}")
                armature = None
        else:
            warnings.append("no part milo carries the minifig rig")

    # Palettes, before anything is dressed: the ones the parts' milos reference
    # (char/<gender>/outfits/colorpalettes.milo), not RB2's leftover colorpalettes.
    if op.load_textures:
        milos = []
        for p in parts:
            for m in (p['mesh_src'], p['milo']):
                if m and m not in milos:
                    milos.append(m)
        w = lt.load_palettes_from(context, lt.palette_candidates(root, milos))
        if w:
            warnings.append(w)

    # per character, so two copies of one prefab don't share (and recolour) materials
    scope = f"lrb:{key}" + (f":{armature.name}" if armature is not None else "")
    imported = {}            # mesh milo -> objects
    all_objs = []
    dressed = {}             # material -> category that dressed it
    for p in parts:
        category, item = p['category'], p['item']
        objs = []
        if p['mesh_src']:
            if p['mesh_src'] in imported:
                objs = imported[p['mesh_src']]
            else:
                report = []
                try:
                    objs, driver = import_lrb_milo(
                        context, p['mesh_src'], armature, scope=scope,
                        shape_keys=op.shape_keys, report=report)
                except Exception as e:
                    objs, driver = [], []
                    warnings.append(f"{category}: meshes from "
                                    f"'{os.path.basename(p['mesh_src'])}' failed ({e})")
                warnings.extend(f"{category}: {r}" for r in report)
                imported[p['mesh_src']] = objs
                if driver and armature is not None:
                    armature["lrb_face_blendmaps"] = json.dumps(
                        {t: mp for t, mp in driver})
                for o in objs:
                    o["lrb_part"] = category
                    o["lrb_item"] = item
                all_objs.extend(objs)
            _log(f"    {len(objs)} mesh(es)")
        if op.load_textures:
            mats = _materials_of(objs) if objs else _materials_of(all_objs)
            done = dress(context, p['milo'], p['chain'], p['mesh_src'], mats,
                         colors=p['colors'], warnings=warnings)
            for t in done:
                dressed.setdefault(t, category)

    # Hair (.hair) and collision volumes from every part milo read above.
    if armature is not None and getattr(op, 'import_hair', True):
        from .char_physics_importer import apply_from_milo
        seen = set()
        for p in parts:
            for m in (p['mesh_src'], p['milo'], *(p.get('chain') or ())):
                if m and m not in seen:
                    seen.add(m)
                    apply_from_milo(armature, m)

    # Face prints (eyes / mouth / brow / beard): only onto face materials no head texture
    # has claimed - a character head prints its whole face itself.
    for category, item, colors in face_parts:
        if not op.load_textures:
            break
        milo = rb2.find_milo(root, item, category, gender)
        if milo is None:
            _log(f"  {category}: '{item}' not found - skipped")
            continue
        mats = [m for m in _materials_of(all_objs)
                if (m.get("milo_material") or cc._base_name(m.name)) not in dressed]
        done = dress(context, milo, [milo], None, mats, colors=colors,
                     warnings=warnings)
        _log(f"  {category}: {item} -> "
             + (", ".join(sorted(done)) if done else "nothing left to dress (the head's "
                                                     "own face print is kept)"))
        for t in done:
            dressed.setdefault(t, category)

    # Glasses: the head always carries a Glasses mesh; it shows only when glasses are worn.
    if glasses_item is None or _NONE_ITEMS.match(glasses_item or ""):
        for o in all_objs:
            if o.name.lower().startswith('glasses'):
                o.hide_set(True)
                o.hide_render = True
                _log(f"  '{o.name}': hidden (no glasses)")

    skipped.append(f"proportions (height {pf['height']}, weight {pf['weight']})")
    if pf['has_tattoo']:
        skipped.append("tattoos")
    _log(f"  not supported yet, skipped: {', '.join(skipped)}")
    for w in warnings:
        _log(f"  WARNING: {w}")
    n_parts = sum(1 for p in parts if imported.get(p['mesh_src']) or not p['mesh_src'])
    msg = (f"Imported '{title}' ({key}): {len(all_objs)} mesh(es) from {n_parts} part(s)"
           + (f"; {len(warnings)} warning(s), see the log" if warnings else ""))
    _log(f"===== {msg} =====")
    if armature is not None:
        rb2._activate(context, armature)
    return msg, warnings


# ---------------------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------------------

def _resolve_key(want, prefabs, names):
    want = want.strip()
    if want.lower().startswith('prefab_'):
        want = want[len('prefab_'):]
    if want in prefabs:
        return want
    low = {k.lower(): k for k in prefabs}
    if want.lower() in low:
        return low[want.lower()]
    for key, disp in names.items():
        if disp.lower() == want.lower() and key in prefabs:
            return key
    return None


class IMPORT_OT_lrb_character(bpy.types.Operator, ImportHelper):
    """(Experimental) Import a whole LEGO Rock Band character - the minifig rig, its parts,
    hair, textures, colours and face shape keys - from the game's prefabs.dta and the
    dump folder set in the add-on's preferences"""
    bl_idname = "import_scene.lrb_character"
    bl_label = "Import LEGO Rock Band Character (Experimental)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ""
    filter_glob: StringProperty(default="*.dta;*.dtb", options={'HIDDEN'})

    character: StringProperty(
        name="Character",
        description="The prefab's name (lego_guitar) or its display name")
    allow_unselectable: BoolProperty(
        name="Allow Non-Selectable",
        description="Also import prefabs the game doesn't offer (selectable 0)",
        default=False)
    armature: EnumProperty(
        name="Armature",
        items=(('BUILD', "Minifig Rig", "Build the minifig rig from the parts' own bones"),
               ('ACTIVE', "Selected Armature", "Use the selected armature"),
               ('NONE', "None", "Import the meshes without an armature")),
        default='BUILD')
    instruments: EnumProperty(
        name="Instruments",
        items=(('PLAYED', "Played Instrument", "Only the instrument the prefab plays"),
               ('ALL', "All", "Every instrument the prefab owns (they share one joint)"),
               ('NONE', "None", "No instruments")),
        default='PLAYED')
    shape_keys: BoolProperty(
        name="Face Shape Keys",
        description="Import the mouth, eye, brow and hand blend shapes as shape keys",
        default=True)
    load_textures: BoolProperty(
        name="Load Textures and Colours",
        description="Dress every part with its textures and its (colors a b)",
        default=True)
    import_hair: BoolProperty(
        name="Import Hair & Collisions",
        description="Set up the parts' CharHair (.hair) files in the armature's Rock Band "
                    "Hair Setup (physics values, strands, hookup flags) and put their "
                    "CharCollide volumes, with their collision flags, on the bones - how "
                    "the official minifig was set up",
        default=True)
    locale_file: StringProperty(
        name="Locale File", subtype='FILE_PATH',
        description="Optional locale file with the characters' names. The English locale "
                    "is found automatically beside the prefabs file or in the dump")

    def draw(self, context):
        layout = self.layout
        root = lrb_root(context)
        box = layout.box()
        box.label(text="Experimental", icon='EXPERIMENTAL')
        if not root or not os.path.isdir(root):
            box.label(text="Set the LEGO Rock Band dump", icon='ERROR')
            box.label(text="folder in the add-on's preferences")
        else:
            box.label(text=os.path.basename(root) or root, icon='FILE_FOLDER')
        layout.prop(self, "character")
        layout.prop(self, "allow_unselectable")
        layout.prop(self, "armature")
        layout.prop(self, "instruments")
        layout.prop(self, "shape_keys")
        layout.prop(self, "load_textures")
        layout.prop(self, "import_hair")
        layout.prop(self, "locale_file")

        path = self.filepath
        if path and os.path.isfile(path) and path.lower().endswith(('.dta', '.dtb')):
            prefabs = _cached(path, load_prefabs)
            if prefabs:
                names = display_names(prefabs, path, root,
                                      bpy.path.abspath(self.locale_file)
                                      if self.locale_file else "")
                box = layout.box()
                box.label(text="Selectable characters:" if not self.allow_unselectable
                          else "Characters:")
                col = box.column(align=True)
                for key, pf in prefabs.items():
                    if not pf['selectable'] and not self.allow_unselectable:
                        continue
                    col.label(text=f"{key}  -  {names.get(key, '?')}")

    def execute(self, context):
        root = lrb_root(context)
        if not root or not os.path.isdir(root):
            self.report({'ERROR'}, "Set 'LEGO Rock Band Dump' in the Milo Toolset add-on "
                                   "preferences first")
            return {'CANCELLED'}
        prefabs = _cached(self.filepath, load_prefabs)
        if not prefabs:
            self.report({'ERROR'}, "No (prefab ...) characters found - is this LEGO Rock "
                                   "Band's prefabs.dta?")
            return {'CANCELLED'}
        names = display_names(prefabs, self.filepath, root,
                              bpy.path.abspath(self.locale_file) if self.locale_file else "")
        key = _resolve_key(self.character, prefabs, names)
        if key is None:
            self.report({'ERROR'}, f"No character '{self.character}' in this file (use its "
                                   f"prefab name, e.g. lego_guitar, or its display name)")
            return {'CANCELLED'}
        pf = prefabs[key]
        if not pf['selectable'] and not self.allow_unselectable:
            self.report({'ERROR'}, f"'{key}' isn't selectable - enable 'Allow "
                                   f"Non-Selectable' to import it anyway")
            return {'CANCELLED'}
        if context.view_layer.objects.active and context.object \
                and context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        msg, warnings = build_character(self, context, root, key, pf,
                                        names.get(key, key))
        self.report({'WARNING'} if warnings else {'INFO'}, msg)
        return {'FINISHED'}


class IMPORT_OT_lrb_meshes(bpy.types.Operator, ImportHelper):
    """Import the meshes of a LEGO Rock Band milo - with the minifig bones it carries, its
    textures and its blend shapes as shape keys. A texture-only item milo (a head, a
    chest) brings in the resource milo it names, dressed with its own textures"""
    bl_idname = "import_scene.lrb_meshes"
    bl_label = "Import LEGO Rock Band Milo"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".milo_xbox"
    filter_glob: StringProperty(default="*.milo_xbox;*.milo_ps3;*.milo_wii;*.milo",
                                options={'HIDDEN'})

    armature: EnumProperty(
        name="Armature",
        items=(('AUTO', "Selected or From File", "Use the selected armature, or build "
                "one from the file's bones"),
               ('FILE', "From File", "Build an armature from the file's bones"),
               ('NONE', "None", "Import the meshes without an armature")),
        default='AUTO')
    shape_keys: BoolProperty(name="Blend Shapes as Shape Keys", default=True)
    load_textures: BoolProperty(name="Load Textures", default=True)
    exclude_lod: BoolProperty(name="Skip LOD / Shadow Meshes", default=True)
    import_hair: BoolProperty(
        name="Import Hair & Collisions", default=True,
        description="Set up the milo's CharHair (.hair) files in the armature's Rock Band "
                    "Hair Setup and put its CharCollide volumes, with their flags, on the "
                    "bones")

    def execute(self, context):
        path = self.filepath
        if context.object and context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        mesh_src = path
        try:
            _rev, _dt, _dn, entries = mi._read_dir_entries(
                read_milo_container_body(open(path, 'rb').read()))
        except Exception as e:
            self.report({'ERROR'}, f"Not a milo this importer can read: {e}")
            return {'CANCELLED'}
        if not any(t == 'Mesh' for t, _n in entries):
            res = find_resource_near(path)
            if res is None:
                self.report({'ERROR'}, "No meshes in this milo, and the resource milo it "
                                       "names wasn't found near it")
                return {'CANCELLED'}
            mesh_src = res
            _log(f"LRB milo: {os.path.basename(path)} has no meshes - using "
                 f"{os.path.relpath(res, os.path.dirname(path))}")

        armature = None
        active = context.view_layer.objects.active
        if self.armature == 'AUTO' and active is not None and active.type == 'ARMATURE':
            armature = active
            mi.add_file_bones(context, armature, mi.read_file_bones(mesh_src))
        elif self.armature in ('AUTO', 'FILE') and mi.read_file_bones(mesh_src):
            name = os.path.splitext(os.path.basename(path))[0]
            armature = rb2.build_master_armature(context, mesh_src, f"{name} rig")

        report = []
        objs, driver = import_lrb_milo(context, mesh_src, armature,
                                       scope=os.path.basename(path),
                                       shape_keys=self.shape_keys,
                                       exclude_lod=self.exclude_lod, report=report)
        if driver and armature is not None:
            armature["lrb_face_blendmaps"] = json.dumps({t: mp for t, mp in driver})
        warnings = list(report)
        if self.load_textures and objs:
            if not any(p in lt.palettes(context) for p in lt.LRB_PALETTES):
                w = lt.load_palettes_from(context, lt.palette_candidates(
                    None, [mesh_src, path]))
                if w:
                    warnings.append(w)
            dress(context, path, [path, mesh_src], mesh_src, _materials_of(objs),
                  warnings=warnings)
        if armature is not None and self.import_hair:
            from .char_physics_importer import apply_from_milo
            for m in dict.fromkeys((mesh_src, path)):
                apply_from_milo(armature, m)
        for w in warnings:
            _log(f"  WARNING: {w}")
        if armature is not None:
            rb2._activate(context, armature)
        msg = f"Imported {len(objs)} mesh(es) from {os.path.basename(mesh_src)}" + (
            f"; {len(warnings)} warning(s), see the log" if warnings else "")
        self.report({'WARNING'} if warnings else {'INFO'}, msg)
        return {'FINISHED'}


# ---------------------------------------------------------------------------------------
# Lipsync preview (BlendShapesDriver face.bdrv)
# ---------------------------------------------------------------------------------------
#
# How LEGO Rock Band plays lipsync (default.xex, see the research doc section 4f):
#
#   * Only the vocalist sings. Its face.bdrv plays the song milo's 'song.lipsync'
#     (CharLipSync, the usual Rock Band format: 30 fps, weights byte/255, each stored
#     frame lists only the visemes that changed, held until the next change).
#   * PlayBack::Set ramps a change stored at frame k LINEARLY from the old value at time
#     k/30 to the new one at (k+1)/30. So the weights at Blender frame start+k are the
#     state after stored frames 0..k-1, linear in between - not CONSTANT steps.
#   * Each poll, per slot (mouth / eye / brow): zero the RndMeshBlend's weights, add every
#     viseme's weight to weights[blendmap[i]] (i = the viseme's POSITION in the song's
#     list; several visemes can add to one shape), then blend. Eye and brow come from the
#     lipsync too, so mouth activity dilutes them.
#   * RndMeshBlend: shapes whose weight is within +-0.01 are skipped, and the result is
#     sum(w_s * shape_s) / sum(w_s). With nothing above the threshold no vertex is
#     written, so the mesh keeps its last pose.
#   * Shape keys are absolute shapes over a basis equal to one of them, so key value
#     w_s / sum(w) reproduces the normalised blend exactly, mixes included.
#   * A playing CharClip with <clip>_<Mouth|Eye|Brow>_Blend0.blendanim switches that slot
#     off in the driver for its duration; its blendanim owns the weights.

# The viseme order of a retail LEGO Rock Band song.lipsync (letsdance), which is the order
# face.bdrv's 65-entry blendmaps are indexed by. Matching by name through it keeps songs
# with another order or a shorter table (custom songs often have 36) on the right shapes.
LRB_VISEMES = (
    'Cage_hi', 'Oat_hi', 'Size_hi', 'Ox_hi', 'exp_spazz_tongueout_front_01', 'Fave_lo',
    'exp_banger_roar_01', 'exp_dramatic_happy_eyesopen_01', 'Earth_hi', 'Told_lo',
    'Bump_lo', 'Eat_lo', 'Neutral_hi', 'Roar_hi', 'exp_spazz_snear_intense_01',
    'Brow_openmouthed', 'exp_rocker_slackjawed_01', 'exp_rocker_teethgrit_happy_01',
    'exp_spazz_tongueout_side_01', 'exp_dramatic_pouty_01', 'exp_spazz_eyesclosed_01',
    'exp_rocker_bassface_cool_01', 'exp_rocker_shout_eyesopen_01',
    'exp_rocker_shout_eyesclosed_01', 'Church_lo', 'New_hi',
    'exp_rocker_teethgrit_pained_01', 'Wet_hi', 'exp_rocker_smile_intense_01',
    'exp_rocker_soloface_01', 'Cage_lo', 'Though_hi', 'Wide_eyed',
    'exp_spazz_snear_mellow_01', 'Brow_up', 'Oat_lo', 'Size_lo', 'Ox_lo', 'Squint',
    'exp_banger_slackjawed_01', 'If_hi', 'Earth_lo', 'exp_banger_oohface_01',
    'Brow_dramatic', 'exp_rocker_bassface_aggressive_01', 'exp_dramatic_mouthopen_01',
    'Neutral_lo', 'Roar_lo', 'exp_rocker_smile_mellow_01', 'Fave_hi', 'Told_hi',
    'Brow_aggressive', 'New_lo', 'Blink', 'Bump_hi', 'Wet_lo', 'Brow_pouty', 'Brow_down',
    'Eat_hi', 'Though_lo', 'exp_dramatic_happy_eyesclosed_01', 'exp_banger_teethgrit_01',
    'Church_hi', 'If_lo', 'exp_rocker_shout_quick_01',
)
_LRB_VISEME_INDEX = {v.lower(): i for i, v in enumerate(LRB_VISEMES)}
LRB_LIPSYNC_FPS = 30.0
_LRB_BLEND_EPS = 0.01          # RndMeshBlend skips |w| < 0.01


class LRBLipsyncError(Exception):
    pass


def read_lrb_lipsync(path):
    """(parsed lipsync, source name). Reads a bare .lipsync, or the CharLipSync in a song
    milo (preferring 'song.lipsync')."""
    from . import lipsync_importer as ls
    if path.lower().endswith('.lipsync'):
        return ls.parse_lipsync(path), os.path.basename(path)
    with open(path, 'rb') as f:
        body = read_milo_container_body(f.read())
    try:
        _rev, _dt, _dn, entries = mi._read_dir_entries(body)
    except Exception as e:
        raise LRBLipsyncError(f"not a readable milo ({e})")
    chunks = _chunks(body)
    named = [(i, n) for i, (t, n) in enumerate(entries) if t == 'CharLipSync']
    if not named:
        raise LRBLipsyncError("this milo has no CharLipSync (song.lipsync) in it")
    named.sort(key=lambda x: x[1].lower() != 'song.lipsync')
    errors = []
    for i, n in named:
        # Chunk 0 is the directory itself; object i follows as chunk i + 1.
        if i + 1 >= len(chunks):
            continue
        try:
            return ls._parse_lipsync_body(chunks[i + 1]), n
        except Exception as e:
            errors.append(f"{n}: {e}")
    raise LRBLipsyncError("couldn't read the lipsync: " + "; ".join(errors or ["no data"]))


def _rigged_to(obj, arm):
    return obj.parent is arm or any(m.type == 'ARMATURE' and m.object is arm
                                    for m in obj.modifiers)


def lrb_face_targets(arm):
    """[(blend target, blendmap, mesh object or None)] from the armature's face.bdrv
    tables, in the driver's slot order."""
    try:
        maps = json.loads(arm.get("lrb_face_blendmaps", "") or "{}")
    except (TypeError, ValueError):
        maps = {}
    out = []
    for target, bm in maps.items():
        obj = next((o for o in bpy.data.objects
                    if o.type == 'MESH' and o.get("lrb_meshblend") == target
                    and o.data.shape_keys is not None and _rigged_to(o, arm)), None)
        out.append((target, [int(x) for x in bm], obj))
    return out


def _slot_stem(target):
    stem = target.rsplit('.', 1)[0]
    return re.sub(r'_?Blend\d*$', '', stem) or stem


def lrb_lipsync_fractions(parsed, blendmap, mapping='NAME', default_shape=-1):
    """Per-shape key values for one face slot: ({shape: [value at k]}, k = 0..frames),
    with value at k = the game's blend share after stored frames 0..k-1. Also returns the
    song visemes the slot couldn't place."""
    visemes = parsed['visemes']
    frames = parsed['frames']
    if mapping == 'NAME':
        src = [_LRB_VISEME_INDEX.get(v.lower()) for v in visemes]
    else:
        src = list(range(len(visemes)))
    shape_of = [blendmap[j] if j is not None and 0 <= j < len(blendmap) else None
                for j in src]
    unplaced = [v for v, s in zip(visemes, shape_of) if s is None]
    n = len(frames)
    vals = {}

    def col(s):
        c = vals.get(s)
        if c is None:
            c = vals[s] = [0.0] * (n + 1)
        return c

    cur = [0.0] * len(visemes)
    live = set()
    prev = {default_shape: 1.0} if default_shape >= 0 else {}
    for k in range(n + 1):
        if k:
            for idx, wb in frames[k - 1]:
                if 0 <= idx < len(cur):
                    cur[idx] = wb / 255.0
                    if cur[idx]:
                        live.add(idx)
                    else:
                        live.discard(idx)
            weights = {}
            for i in live:
                s = shape_of[i]
                if s is not None:
                    weights[s] = weights.get(s, 0.0) + cur[i]
            active = {s: w for s, w in weights.items() if abs(w) >= _LRB_BLEND_EPS}
            total = sum(active.values())
            if abs(total) > 1e-9:
                prev = {s: w / total for s, w in active.items()}
            # else: nothing written - the mesh keeps its last pose
        for s, v in prev.items():
            col(s)[k] = v
    return vals, unplaced


def _linear_points(values):
    """Indices where a piecewise-linear curve through `values` changes slope."""
    n = len(values)
    if n <= 2:
        return list(range(n))
    keep = [0]
    for k in range(1, n - 1):
        if abs((values[k] - values[k - 1]) - (values[k + 1] - values[k])) > 1e-6:
            keep.append(k)
    keep.append(n - 1)
    return keep


def bake_lrb_lipsync(context, arm, parsed, song, mapping='NAME', frame_start=1,
                     keep_clip_faces=True):
    """Bakes the lipsync into one shape-key Action per face mesh:
    'LRB_LIPSYNC_<song>_<mesh>'. Returns (actions made, notes)."""
    from .viseme_importer import _get_or_create_channelbag
    notes = []
    targets = lrb_face_targets(arm)
    if not targets:
        raise LRBLipsyncError(
            f"'{arm.name}' has no face blend tables - import the minifig with the LEGO "
            f"Rock Band character importer (Face Shape Keys on) first")
    scene = context.scene
    fps = scene.render.fps / max(scene.render.fps_base, 1e-6)
    step = fps / LRB_LIPSYNC_FPS
    made = 0
    reported_unplaced = False
    for target, bm, obj in targets:
        stem = _slot_stem(target)
        if obj is None:
            notes.append(f"{target}: no mesh with its shape keys on '{arm.name}' - "
                         f"skipped")
            continue
        key = obj.data.shape_keys
        ad = key.animation_data
        cur_act = ad.action if ad is not None else None
        if keep_clip_faces and cur_act is not None and cur_act.name.startswith("CLIP_"):
            notes.append(f"{stem}: '{obj.name}' plays clip face animation "
                         f"'{cur_act.name}' - left as is (the game hands this part of "
                         f"the face to the clip)")
            continue
        default = int(obj.get("lrb_blend_default", -1))
        vals, unplaced = lrb_lipsync_fractions(parsed, bm, mapping, default)
        if unplaced and not reported_unplaced:
            reported_unplaced = True
            notes.append(f"{len(unplaced)} song viseme(s) have no LEGO face entry and "
                         f"add nothing: {', '.join(unplaced[:8])}"
                         + (" ..." if len(unplaced) > 8 else ""))
        kbs = key.key_blocks
        blocks = {}
        missing = []
        for s in sorted(vals):
            kb = kbs.get(f"{stem} {s:02d}")
            if kb is None:
                missing.append(s)
            else:
                blocks[s] = kb
        if missing:
            notes.append(f"{stem}: no shape key for shape(s) "
                         f"{', '.join(map(str, missing))} - left out")
        action_name = f"LRB_LIPSYNC_{song}_{stem}"
        old = bpy.data.actions.get(action_name)
        if old is not None:
            bpy.data.actions.remove(old)
        action = bpy.data.actions.new(action_name)
        action["lrb_lipsync_song"] = song
        action["lrb_lipsync_mesh"] = obj.name
        slot = action.slots.new(id_type='KEY', name=key.name)
        bag = _get_or_create_channelbag(action, slot)
        n_keys = 0
        for s, kb in blocks.items():
            values = vals[s]
            idx = _linear_points(values)
            fc = bag.fcurves.new(f'key_blocks["{kb.name}"].value', index=0)
            fc.group = bag.groups.get(stem) or bag.groups.new(stem)
            fc.keyframe_points.add(len(idx))
            co = []
            for k in idx:
                co += (frame_start + k * step, values[k])
            fc.keyframe_points.foreach_set("co", co)
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
            fc.update()
            n_keys += len(idx)
        # Every other shape weighs 0 for the whole song (the importer leaves the blend's
        # default shape at 1.0).
        for kb in kbs[1:]:
            if kb.name not in {b.name for b in blocks.values()} and kb.value != 0.0:
                fc = bag.fcurves.new(f'key_blocks["{kb.name}"].value', index=0)
                fc.group = bag.groups.get(stem) or bag.groups.new(stem)
                kp = fc.keyframe_points.insert(frame_start, 0.0, options={'FAST'})
                kp.interpolation = 'CONSTANT'
        if ad is None:
            ad = key.animation_data_create()
        ad.action = action
        try:
            ad.action_slot = slot
        except (AttributeError, TypeError):
            pass
        made += 1
        notes.append(f"{stem}: {len(blocks)} shape(s), {n_keys} key(s) -> {action_name}")
    arm["lrb_lipsync_song"] = song
    return made, notes


class POSE_OT_bake_lrb_lipsync_preview(bpy.types.Operator, ImportHelper):
    """Bake a LEGO Rock Band song's lipsync onto the selected minifig's face shape keys,
    the way the game's face.bdrv plays it (vocalist only in game)"""
    bl_idname = "pose.bake_lrb_lipsync_preview"
    bl_label = "Bake Lego Lipsync Preview"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".milo_xbox"
    filter_glob: StringProperty(
        default="*.milo_xbox;*.milo_ps3;*.milo_wii;*.milo;*.lipsync", options={'HIDDEN'})

    mapping: EnumProperty(
        name="Viseme Mapping",
        description="How the song's visemes find their face.bdrv entries",
        items=[
            ('NAME', "By Name",
             "Match visemes by name through LEGO Rock Band's own viseme order. Songs "
             "from other games or custom songs with another order still drive the right "
             "shapes"),
            ('POSITION', "By Position (exact game behaviour)",
             "Use each viseme's position in the song, as the game does. A song whose "
             "order differs from LEGO Rock Band's will pull the wrong faces, as in game"),
        ],
        default='NAME',
    )
    frame_start: bpy.props.IntProperty(
        name="Start Frame", default=1, description="Frame the song's first frame lands on")
    keep_clip_faces: BoolProperty(
        name="Keep Clip Face Animation", default=True,
        description="Leave a face mesh alone while its shape keys play a CharClip's "
                    "blendanim Action (CLIP_*), as the game hands that part of the face "
                    "to the clip")
    set_scene_range: BoolProperty(
        name="Set Scene Frame Range", default=True,
        description="Set the scene's frame range to cover the song")

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'ARMATURE'

    def execute(self, context):
        arm = context.active_object
        if not arm.get("lrb_face_blendmaps"):
            self.report({'ERROR'},
                        "The active armature has no LEGO face tables. Import the minifig "
                        "with the LEGO Rock Band character importer (Face Shape Keys on) "
                        "first")
            return {'CANCELLED'}
        try:
            parsed, src = read_lrb_lipsync(self.filepath)
        except Exception as e:
            self.report({'ERROR'}, f"Couldn't read lipsync: {e}")
            return {'CANCELLED'}
        base = os.path.basename(self.filepath)
        song = base.split('.', 1)[0]
        n = len(parsed['frames'])
        _log(f"===== LEGO lipsync bake: '{song}' ({src}) onto '{arm.name}' =====")
        _log(f"  {len(parsed['visemes'])} viseme(s), {n} frame(s) "
             f"({n / LRB_LIPSYNC_FPS:.1f}s at 30 fps), mapping {self.mapping}")
        if self.mapping == 'POSITION' and [v.lower() for v in parsed['visemes']] != \
                [v.lower() for v in LRB_VISEMES]:
            _log("  NOTE: this song's viseme order differs from LEGO Rock Band's, so "
                 "positional mapping pulls other faces - as the game would")
        t0 = time.time()
        try:
            made, notes = bake_lrb_lipsync(context, arm, parsed, song, self.mapping,
                                           self.frame_start, self.keep_clip_faces)
        except LRBLipsyncError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        for note in notes:
            _log(f"  {note}")
        scene = context.scene
        fps = scene.render.fps / max(scene.render.fps_base, 1e-6)
        if self.set_scene_range and made:
            scene.frame_start = self.frame_start
            scene.frame_end = self.frame_start + int(round(n * fps / LRB_LIPSYNC_FPS))
        if abs(fps - LRB_LIPSYNC_FPS) > 0.01:
            _log(f"  NOTE: the scene runs at {fps:g} fps; keys were spaced to match, but "
                 f"30 fps lines up exactly with the game")
        _log(f"===== {made} face mesh(es) baked in {time.time() - t0:.1f}s =====")
        if not made:
            self.report({'WARNING'}, "Nothing baked - see the log")
            return {'CANCELLED'}
        self.report({'INFO'}, f"Baked '{song}' lipsync onto {made} face mesh(es)")
        return {'FINISHED'}


_classes = (
    IMPORT_OT_lrb_character,
    IMPORT_OT_lrb_meshes,
    POSE_OT_bake_lrb_lipsync_preview,
)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
