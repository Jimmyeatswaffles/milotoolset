"""
Hair (.hair / CharHair) and collision (CharCollide) import for character milos.

Every character importer (Rock Band 3, Rock Band 2, LEGO Rock Band, and the GDRB / TBRB
mesh importers) calls apply_from_milo() on the milos it reads, so an imported character
arrives with:

  * Its CharHair files in the armature's Rock Band Hair Setup panel - one .hair file per
    CharHair entry with the file's physics values (stiffness, torsion, inertia, gravity,
    weight, friction, min/max slack, simulate) and every strand: its bones root-first, its
    starting angle and its collision hookup flags. That's what retail hair looks like, as a
    starting point for custom hair.
  * Its CharCollide volumes on the bones' Rock Band Collision Setup panels, with their
    collision-group flags - the bits a strand's hookup flags are tested against. Volumes a
    skeleton import already put on a bone are left as they are (the panel holds one volume
    per bone).

CharHair revisions differ between the games (RB2 / LRB / TBRB / GDRB are older than RB3's
11) in a few optional fields - min/max slack, a point's outer radius and side length, an
unused vector, the strand hookup flags, the simulate flag and the wind object. The field
gates CharHair.cs gives for revision 11 are tried first; if a file doesn't end exactly on
its object with those, the other combinations are tried and the one that lands exactly on
the end is used. A file nothing fits is skipped with a note in the log rather than guessed.
"""

import math
import struct

import bpy

from .utilities import _log

MILO_END_MARKER = b'\xAD\xDE\xAD\xDE'


class _ParseError(Exception):
    pass


class _R:
    def __init__(self, data, p=0):
        self.d = data
        self.p = p

    def need(self, n):
        if self.p + n > len(self.d):
            raise _ParseError("ran past the object")

    def u32(self):
        self.need(4)
        v = struct.unpack_from('>I', self.d, self.p)[0]
        self.p += 4
        return v

    def i32(self):
        self.need(4)
        v = struct.unpack_from('>i', self.d, self.p)[0]
        self.p += 4
        return v

    def f32(self):
        self.need(4)
        v = struct.unpack_from('>f', self.d, self.p)[0]
        self.p += 4
        if not math.isfinite(v) or abs(v) > 1e7:
            raise _ParseError("implausible float")
        return v

    def floats(self, n):
        return [self.f32() for _ in range(n)]

    def boolean(self):
        self.need(1)
        v = self.d[self.p]
        if v not in (0, 1):
            raise _ParseError("not a bool")
        self.p += 1
        return bool(v)

    def sym(self, max_len=256):
        n = self.u32()
        if n > max_len:
            raise _ParseError("implausible string length")
        self.need(n)
        s = self.d[self.p:self.p + n]
        if not all(32 <= c < 127 for c in s):
            raise _ParseError("unprintable string")
        self.p += n
        return s.decode('latin-1')


_DA_WORD = {0, 1, 6, 8, 9, 36}
_DA_TEXT = {2, 3, 4, 5, 7, 18, 32, 33, 34, 35, 37}
_DA_TREE = {16, 17, 19}


def _skip_data_array(c, p, header, depth=0):
    """Steps over a binary DataArray (an object's property tree): a node count, a line
    number, a u16 field (header 8) or not (header 6), then the typed nodes."""
    if depth > 32:
        raise _ParseError("property tree nested implausibly deep")
    count = struct.unpack_from('>h', c, p)[0]
    if not 0 <= count <= 4096:
        raise _ParseError("implausible property node count")
    p += header
    for _ in range(count):
        t = struct.unpack_from('>I', c, p)[0]
        p += 4
        if t in _DA_WORD:
            p += 4
        elif t in _DA_TEXT:
            p += 4 + struct.unpack_from('>I', c, p)[0]
        elif t in _DA_TREE:
            p = _skip_data_array(c, p, header, depth + 1)
        elif t == 20:
            p += 4 + abs(struct.unpack_from('>i', c, p)[0])
        else:
            raise _ParseError(f"unknown property node type {t}")
        if p > len(c):
            raise _ParseError("property tree runs past the object")
    return p


def _object_header_end(c):
    """Offset past the entry's revision and its Hmx::Object header: the object revision,
    type, has-tree flag, the property tree if present, then the note."""
    r = _R(c, 4)
    obj_rev = r.u32() & 0xFFFF
    r.sym()                                           # type
    has_tree = r.boolean()
    if not has_tree:
        if obj_rev > 0:
            r.sym()                                   # note
        return r.p
    for header in (8, 6):
        try:
            q = _skip_data_array(c, r.p, header)
            rr = _R(c, q)
            if obj_rev > 0:
                rr.sym()
            return rr.p
        except (_ParseError, struct.error, IndexError):
            pass
    raise _ParseError("couldn't step over the object's property tree")


def _strip_marker(c):
    return c[:-4] if c.endswith(MILO_END_MARKER) else c


# ---------------------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------------------

def milo_entries(path):
    """[(type, name, bytes)] for every entry of a milo, nested directories included."""
    from .io import read_milo_container_body
    with open(path, 'rb') as f:
        body = read_milo_container_body(f.read())
    try:
        from .mesh_importer import walk_milo_entries
        return [(t, n, body[s:e]) for _d, _p, t, n, s, e in walk_milo_entries(body)]
    except Exception as e1:
        try:
            from .rb2_creator_textures import walk_milo
            objs, _metas = walk_milo(body)
            return [(t, n, body[a:z]) for _d, t, n, a, z in objs]
        except Exception as e2:
            raise _ParseError(f"couldn't walk the milo ({e1}; {e2})")


# ---------------------------------------------------------------------------------------
# CharHair
# ---------------------------------------------------------------------------------------

def _gates(rev):
    """CharHair.cs's field gates (as write_char_hair follows them at revision 11)."""
    return dict(slack=rev > 8, outer=rev > 1,
                side=(2 if rev < 9 else 1) if rev >= 8 else 0,
                unk=rev > 9, hookup=rev > 2)


def _variants(rev):
    first = _gates(rev)
    yield first
    for slack in (True, False):
        for hookup in (True, False):
            for outer in (True, False):
                for side in (1, 0, 2):
                    for unk in (True, False):
                        v = dict(slack=slack, outer=outer, side=side, unk=unk, hookup=hookup)
                        if v != first:
                            yield v


def _parse_hair_variant(c, p0, v):
    r = _R(c, p0)
    h = {}
    for k in ('stiffness', 'torsion', 'inertia', 'gravity', 'weight', 'friction'):
        h[k] = r.f32()
    if v['slack']:
        h['min_slack'], h['max_slack'] = r.f32(), r.f32()
    else:
        h['min_slack'] = h['max_slack'] = 0.0
    n = r.u32()
    if n > 512:
        raise _ParseError("implausible strand count")
    strands = []
    for _ in range(n):
        st = dict(root=r.sym(), angle=r.f32())
        npts = r.u32()
        if npts > 512:
            raise _ParseError("implausible point count")
        pts = []
        for _ in range(npts):
            pt = dict(pos=r.floats(3), bone=r.sym(), length=r.f32(), radius=r.f32())
            pt['outer_radius'] = r.f32() if v['outer'] else -1.0
            if v['side'] == 2:
                r.boolean()
            pt['side_length'] = r.f32() if v['side'] else -1.0
            if v['unk']:
                r.floats(3)
            pts.append(pt)
        st['points'] = pts
        st['base_mat'] = r.floats(9)
        st['root_mat'] = r.floats(9)
        st['hookup_flags'] = r.i32() if v['hookup'] else 0
        strands.append(st)
    h['strands'] = strands
    # the tail: simulate (bool), then the wind object (symbol) - either may be absent
    rest = len(c) - r.p
    h['simulate'], h['wind'] = True, ""
    if rest == 0:
        return h
    if rest == 1:
        h['simulate'] = r.boolean()
        return h
    save = r.p
    try:
        h['simulate'] = r.boolean()
        h['wind'] = r.sym()
        if r.p == len(c):
            return h
    except _ParseError:
        pass
    r.p = save
    h['simulate'] = True
    try:
        h['wind'] = r.sym()
        if r.p == len(c):
            return h
    except _ParseError:
        pass
    raise _ParseError(f"{rest} byte(s) left after the strands")


def parse_char_hair(chunk):
    """A CharHair entry's data -> dict with the physics values, 'simulate', 'wind',
    'revision' and 'strands' [{root, angle, hookup_flags, points [{bone, length, radius,
    outer_radius, side_length, pos}], base_mat, root_mat}]."""
    c = _strip_marker(chunk)
    if len(c) < 16:
        raise _ParseError("too short")
    rev = struct.unpack_from('>I', c, 0)[0] & 0xFFFF
    if not 0 < rev <= 20:
        raise _ParseError(f"revision {rev} isn't a CharHair revision")
    p0 = _object_header_end(c)
    last = None
    for v in _variants(rev):
        try:
            h = _parse_hair_variant(c, p0, v)
        except (_ParseError, struct.error) as e:
            last = e
            continue
        h['revision'] = rev
        h['layout'] = v
        return h
    raise _ParseError(f"revision {rev}: no known layout fits ({last})")


# ---------------------------------------------------------------------------------------
# CharCollide
# ---------------------------------------------------------------------------------------

def _rotation_ok(m):
    rows = [m[0:3], m[3:6], m[6:9]]
    lens = [sum(x * x for x in row) ** 0.5 for row in rows]
    if not all(0.01 < ln < 100 for ln in lens) or max(lens) - min(lens) > 1e-3 * max(lens):
        return False
    for i in range(3):
        for j in range(i + 1, 3):
            if abs(sum(a * b for a, b in zip(rows[i], rows[j]))) > 1e-3 * lens[i] * lens[j]:
                return False
    return True


def _trans_tail(c, start):
    """(local 12 floats, parent, offset after the parent) of the embedded RndTrans, found by
    its structure (two transform matrices, constraint, target, preserve-scale, parent) so
    the Trans revision - which differs between games - doesn't matter."""
    for o in range(start, min(len(c) - 109, start + 160)):
        try:
            local = struct.unpack_from('>12f', c, o)
            world = struct.unpack_from('>12f', c, o + 48)
        except struct.error:
            return None
        if not all(math.isfinite(x) and abs(x) < 1e5 for x in local + world):
            continue
        if not (_rotation_ok(local) and _rotation_ok(world)):
            continue
        r = _R(c, o + 96)
        try:
            if r.u32() > 16:
                continue
            r.sym(128)
            r.boolean()
            parent = r.sym(128)
        except _ParseError:
            continue
        return local, parent, r.p
    return None


def parse_char_collide(chunk):
    """A CharCollide entry's data -> dict(parent, shape, radius0, radius1, length0, length1,
    flags, mesh_y_bias, revision)."""
    c = _strip_marker(chunk)
    rev = struct.unpack_from('>I', c, 0)[0] & 0xFFFF
    if not 0 < rev <= 7:
        raise _ParseError(f"revision {rev} isn't a supported CharCollide revision")
    p = _object_header_end(c)
    got = _trans_tail(c, p)
    if got is None:
        raise _ParseError("no embedded transform found")
    _local, parent, q = got
    r = _R(c, q)
    shape = r.u32()
    if shape > 4:
        raise _ParseError(f"implausible shape {shape}")
    out = dict(parent=parent, shape=shape, revision=rev, mesh_y_bias=False)
    out['radius0'] = r.f32()
    out['length0'] = r.f32() if rev > 4 else 0.0
    out['length1'] = r.f32() if rev > 2 else 0.0
    out['flags'] = r.i32() if rev > 1 else 0
    if rev > 3:
        r.f32()                                   # current radius 0
    out['radius1'] = out['radius0']
    if rev > 5:
        out['radius1'] = r.f32()
        r.floats(3)                               # current radius 1, lengths 0 / 1
        try:
            r.floats(12)                          # unknown transform
            r.sym(128)                            # deform mesh
            r.need(8 * 16 + 20)
            r.p += 8 * 16 + 20                    # 8 CharCollideStructs, sha1
            if r.p < len(c):
                out['mesh_y_bias'] = r.boolean()
        except _ParseError:
            pass                                  # the volume itself is already read
    return out


# ---------------------------------------------------------------------------------------
# Reading a milo
# ---------------------------------------------------------------------------------------

def read_physics(path):
    """([(entry name, hair dict)], [(entry name, collide dict)], [notes]) for one milo."""
    hairs, colls, notes = [], [], []
    for etype, ename, data in milo_entries(path):
        if etype == 'CharHair':
            try:
                hairs.append((ename, parse_char_hair(data)))
            except (_ParseError, struct.error) as e:
                notes.append(f"CharHair '{ename}' not read: {e}")
        elif etype == 'CharCollide':
            try:
                colls.append((ename, parse_char_collide(data)))
            except (_ParseError, struct.error) as e:
                notes.append(f"CharCollide '{ename}' not read: {e}")
    return hairs, colls, notes


# ---------------------------------------------------------------------------------------
# Applying to an armature
# ---------------------------------------------------------------------------------------

_PHYSICS = ('stiffness', 'torsion', 'inertia', 'gravity', 'weight', 'friction',
            'min_slack', 'max_slack')


def apply_hair(armature, name, h, source=""):
    """Puts one CharHair into the armature's Rock Band Hair Setup as a .hair file (replacing
    a file of the same name, so importing a part twice doesn't duplicate it). Returns
    (strand count, bones the armature lacks)."""
    hair = armature.data.gltfmilo_hair
    base = name[:-5] if name.lower().endswith('.hair') else name
    f = None
    for i, x in enumerate(hair.files):
        if x.name == base:
            f, idx = x, i
            break
    if f is None:
        f = hair.files.add()
        idx = len(hair.files) - 1
    f.strands.clear()
    f.name = base
    f.export = True
    f.hair_flags = 0                 # the strands carry their own hookup flags
    for k in _PHYSICS:
        setattr(f, k, float(h.get(k, getattr(f, k))))
    f.simulate = bool(h.get('simulate', True))
    f["milo_source"] = source
    f["milo_revision"] = int(h.get('revision', 0))
    if h.get('wind'):
        f["milo_wind"] = h['wind']
    missing = set()
    bones = armature.data.bones
    for i, st in enumerate(h['strands']):
        s = f.strands.add()
        names = [pt['bone'] for pt in st['points']]
        s.name = f"Strand {i + 1}" + (f" ({names[0]})" if names else "")
        s.angle = float(st.get('angle', 0.0))
        s.hookup_flags = max(0, int(st.get('hookup_flags', 0)))
        for bn in names:
            s.bones.add().name = bn
            if bn not in bones:
                missing.add(bn)
        # reference values the panel doesn't edit (collision radii per point)
        s["milo_root"] = st.get('root', "")
        s["milo_point_radius"] = [float(pt.get('radius', 0.0)) for pt in st['points']]
        s["milo_point_outer_radius"] = [float(pt.get('outer_radius', -1.0))
                                        for pt in st['points']]
    f.active_strand_index = 0
    hair.active_file_index = idx
    hair.enabled = True
    return len(h['strands']), missing


def apply_collide(armature, name, c, overwrite=False):
    """Puts one CharCollide on its parent bone's Rock Band Collision Setup. Returns 'applied',
    'kept' (the bone already holds a volume) or 'missing' (no such bone)."""
    from .physics_exporter import COLL_SHAPE_TO_INT
    bone = armature.data.bones.get(c['parent'])
    if bone is None:
        return 'missing'
    coll = getattr(bone, 'gltfmilo_collision', None)
    if coll is None:
        return 'missing'
    if coll.enabled and not overwrite:
        return 'kept'
    int_to_shape = {v: k for k, v in COLL_SHAPE_TO_INT.items()}
    coll.enabled = True
    coll.shape = int_to_shape.get(c['shape'], 'sphere')
    coll.radius0 = c['radius0']
    coll.radius1 = c.get('radius1', c['radius0'])
    coll.length0 = min(c['length0'], c['length1'])
    coll.length1 = max(c['length0'], c['length1'])
    coll.flags = max(0, int(c['flags']))
    coll.mesh_y_bias = bool(c.get('mesh_y_bias', False))
    bone["milo_collide_name"] = name
    return 'applied'


def apply_from_milo(armature, path, hair=True, collisions=True, log_prefix="  "):
    """Reads a milo's CharHair and CharCollide entries onto the armature. Never raises:
    problems go to the log. Returns (hair files, collision volumes) applied."""
    import os
    if armature is None or armature.type != 'ARMATURE' or not path:
        return 0, 0
    try:
        hairs, colls, notes = read_physics(path)
    except Exception as e:
        _log(f"{log_prefix}hair / collisions: couldn't read {os.path.basename(path)} ({e})")
        return 0, 0
    for n in notes:
        _log(f"{log_prefix}{n}")
    n_hair = n_coll = 0
    src = os.path.basename(path)
    if hair:
        for name, h in hairs:
            try:
                count, missing = apply_hair(armature, name, h, src)
            except Exception as e:
                _log(f"{log_prefix}hair '{name}': not set up ({e})")
                continue
            n_hair += 1
            _log(f"{log_prefix}hair '{name}' (CharHair rev {h['revision']}): {count} "
                 f"strand(s) -> Rock Band Hair Setup"
                 + (f"; {len(missing)} bone(s) not on the armature "
                    f"({', '.join(sorted(missing)[:6])}{' ...' if len(missing) > 6 else ''})"
                    if missing else ""))
    if collisions and colls:
        res = {}
        for name, c in colls:
            try:
                got = apply_collide(armature, name, c)
            except Exception as e:
                got = 'failed'
                _log(f"{log_prefix}collision '{name}': {e}")
            res.setdefault(got, []).append(name)
        n_coll = len(res.get('applied', ()))
        _log(f"{log_prefix}collisions from {src}: {n_coll} applied"
             + (f", {len(res['kept'])} kept (bone already has one)" if res.get('kept') else "")
             + (f", {len(res['missing'])} skipped (bone missing)" if res.get('missing') else ""))
    return n_hair, n_coll
