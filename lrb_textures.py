"""
LEGO Rock Band textures and colours: materials, palettes and the material panel.

Kept apart from the Rock Band 2 character-creator system on purpose. LRB reads the same
file formats (ColorPalette, OutfitConfig rev 3, the clothing texture slots), and those
readers are shared from rb2_creator_textures, but the colours live in their own scene store
('lrb_palettes'), their own material settings (Material.lrbcc) and their own panel, so a
scene with both games never mixes RB2's palettes into a minifig or the other way round.

How an LRB item is coloured (established on McQueen's chest and legs, see the project's
research/lrb_characters_and_blendshapes.md):

    custom_diffuse_tex   the art; its alpha selects the palette colour
    cfg choice           (default index, palette for colour 1, palette for colour 2) -
                         lego_full.pal on colour 2 for both McQueen items

    colour = diffuse x mix(colour 1, colour 2, alpha)     colour 1 = the Mat's colour
                                                           (white) when no cfg drives it

The game composites that into '<item>_comp.tex' at runtime; here it is the node group
'LRB Two Color', kept as a single node between the diffuse image and the shader so a
later "bake colours into the texture" step only has to render that node's output.

Decals (the face print on dummy_face.mat) are alpha-blended with z-mode 2 - depth tested,
never written - so they are drawn dithered: Blender's blended mode lets their transparent
pixels hide what is behind them (the line through Mouth_Blend0's lips).
"""

import json
import os

import bpy
from bpy.props import (BoolProperty, EnumProperty, IntProperty, PointerProperty,
                       StringProperty)

from .utilities import _log
from . import rb2_creator_textures as cc
from . import texture_importer as ti


GROUP_NAME = "LRB Two Color"
GROUP_VERSION = 1
STORE_KEY = "lrb_palettes"
STORE_SOURCE_KEY = "lrb_palettes_source"
LRB_PALETTES = ('lego_full.pal', 'lego_primary.pal')

BLEND_OPAQUE, BLEND_ADD, BLEND_SRC_ALPHA, BLEND_PREMULT = 1, 2, 3, 7
ZMODE_TRANSPARENT = 2

NODE_DIFFUSE = "LRB_Diffuse"
NODE_GROUP = "LRB_TwoColor"
NODE_BSDF = "LRB_BSDF"


# ---------------------------------------------------------------------------------------
# Palette store
# ---------------------------------------------------------------------------------------

_PAL = {'key': None, 'data': {}, 'names': []}
_ENUM = {}
_PREVIEWS = None


def _scene(context=None):
    context = context or bpy.context
    return getattr(context, 'scene', None)


def palettes(context=None):
    """{palette name: [[r, g, b] sRGB 0..1, ...]} stored on the scene."""
    scn = _scene(context)
    raw = scn.get(STORE_KEY, "") if scn is not None else ""
    if raw != _PAL['key']:
        try:
            data = json.loads(raw) if raw else {}
        except ValueError:
            data = {}
        _PAL.update(key=raw, data=data, names=sorted(data))
        _ENUM.clear()
    return _PAL['data']


def palette_names(context=None):
    palettes(context)
    return _PAL['names']


def store_palettes(scene, pals, source):
    scene[STORE_KEY] = json.dumps(pals)
    scene[STORE_SOURCE_KEY] = source or ""
    _PAL['key'] = None
    _ENUM.clear()


_MILO_EXTS = ('.milo_xbox', '.milo_ps3', '.milo_wii', '.milo')
_PAL_REF_RE = None


def palette_refs(milo_path):
    """Palette milos a milo's root directory names, resolved to files. LRB's items name the
    LEGO palettes relatively - fender_stratacaster '../colorpalettes.milo', the body and head
    resources '../../colorpalettes.milo' - which from char/<gender>/outfits/<category>/(...)
    all land on char/<gender>/outfits/colorpalettes.milo. The colorpalettes milo elsewhere
    in the dump is Rock Band 2's leftover set (cloth_dulled, denim, drum_* ...)."""
    global _PAL_REF_RE
    import re
    if _PAL_REF_RE is None:
        _PAL_REF_RE = re.compile(rb'([A-Za-z0-9_\-./]*palette[A-Za-z0-9_\-]*)\.milo',
                                 re.IGNORECASE)
    try:
        meta = cc._read_milo(milo_path)[3]
    except Exception:
        return []
    base = os.path.dirname(os.path.abspath(milo_path))
    if os.path.basename(base).lower() == 'gen':       # dumps keep files in gen/ folders
        base = os.path.dirname(base)
    out = []
    for m in _PAL_REF_RE.finditer(meta):
        ref = m.group(1).decode('latin-1')
        ref = re.sub(r'^[^A-Za-z0-9_./]+', '', ref)
        target = os.path.normpath(os.path.join(base, ref))
        d, name = os.path.split(target)
        for folder in (d, os.path.join(d, 'gen')):
            for ext in _MILO_EXTS:
                p = os.path.join(folder, name + ext)
                if os.path.isfile(p) and p not in out:
                    out.append(p)
    return out


def palette_candidates(root=None, milos=()):
    """Palette milos to try, best first: the ones the given milos reference, then every
    milo with 'palette' in its name in the dump, then any colorpalettes near the milos."""
    out = []
    for m in milos:
        for p in palette_refs(m):
            if p not in out:
                out.append(p)
    if root and os.path.isdir(root):
        from . import rb2_character_importer as rb2
        index = rb2.milo_index(root)
        for name in sorted(index):
            if 'palette' in name:
                for p in index[name]:
                    if p not in out:
                        out.append(p)
    for m in milos:
        p = cc.find_palette_milo(m)
        if p and p not in out:
            out.append(p)
    return out


def load_palettes_from(context, candidates):
    """Loads the first candidate that holds the LEGO palettes. Returns a warning, or ''."""
    tried = []
    for path in candidates:
        try:
            pals = cc.read_palette_milo(path)
        except Exception as e:
            tried.append(f"{path} (unreadable: {e})")
            continue
        if any(p in pals for p in LRB_PALETTES):
            return load_palette_milo(context, path)
        tried.append(f"{path} ({len(pals)} palettes, no LEGO ones)")
    for t in tried:
        _log(f"  LRB palettes: skipped {t}")
    if not candidates:
        return ("no colour palettes milo found - expected char/<gender>/outfits/"
                "colorpalettes.milo; set it in the LEGO Rock Band Texture panel")
    return ("none of the palette milos found holds lego_full.pal / lego_primary.pal "
            "(see the log) - set the right one in the LEGO Rock Band Texture panel")


def find_palette_milo(root=None, near=None):
    """The first palette milo candidate (kept for callers wanting one path)."""
    c = palette_candidates(root, [near] if near else [])
    return c[0] if c else None


def load_palette_milo(context, path):
    """Reads a palettes milo into the LRB store. Returns a warning, or ''."""
    if not path or not os.path.isfile(path):
        return ("colour palettes milo not found - set it in the material's LEGO Rock Band "
                "Texture panel; item colours stay white until then")
    try:
        pals = cc.read_palette_milo(path)
    except Exception as e:
        return f"couldn't read palettes from {os.path.basename(path)}: {e}"
    scn = _scene(context)
    store_palettes(scn, pals, path)
    st = getattr(scn, 'lrbcc', None)
    if st is not None:
        st["palette_milo"] = path               # without re-triggering the update
    _log(f"  LRB palettes: {len(pals)} from {path}: {', '.join(sorted(pals))}")
    missing = [p for p in LRB_PALETTES if p not in pals]
    if missing:
        return (f"{os.path.basename(path)} has no {', '.join(missing)} - is it LEGO Rock "
                f"Band's palettes milo?")
    return ""


def _srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def palette_color(context, palette, index):
    cols = palettes(context).get(palette)
    if not cols:
        return None
    return cols[max(0, min(int(index), len(cols) - 1))]


# ---------------------------------------------------------------------------------------
# Node group and material
# ---------------------------------------------------------------------------------------

def _sock(sockets, identifier, fallback_index):
    for s in sockets:
        if s.identifier == identifier:
            return s
    return sockets[fallback_index]


def _mix(nodes, blend, x, y):
    n = nodes.new('ShaderNodeMix')
    n.data_type = 'RGBA'
    n.blend_type = blend
    n.location = (x, y)
    return n


def ensure_group():
    """Color = Diffuse x mix(Color 1, Color 2, Diffuse Alpha x Use Color 2)."""
    ng = bpy.data.node_groups.get(GROUP_NAME)
    if ng is not None and ng.get("lrb_version") == GROUP_VERSION:
        return ng
    if ng is None:
        ng = bpy.data.node_groups.new(GROUP_NAME, 'ShaderNodeTree')
    ng.interface.clear()
    ng.nodes.clear()

    def sock(name, kind, default, in_out='INPUT'):
        it = ng.interface.new_socket(name=name, in_out=in_out, socket_type=kind)
        if default is not None:
            it.default_value = default
        if kind == 'NodeSocketFloat':
            it.min_value, it.max_value = 0.0, 1.0
        return it

    sock("Diffuse", 'NodeSocketColor', (1.0, 1.0, 1.0, 1.0))
    sock("Diffuse Alpha", 'NodeSocketFloat', 0.0)
    sock("Color 1", 'NodeSocketColor', (1.0, 1.0, 1.0, 1.0))
    sock("Color 2", 'NodeSocketColor', (1.0, 1.0, 1.0, 1.0))
    sock("Use Color 2", 'NodeSocketFloat', 0.0)
    sock("Color", 'NodeSocketColor', None, 'OUTPUT')

    nodes, links = ng.nodes, ng.links
    gin = nodes.new('NodeGroupInput'); gin.location = (-650, 0)
    gout = nodes.new('NodeGroupOutput'); gout.location = (350, 0)

    sel = nodes.new('ShaderNodeMath'); sel.operation = 'MULTIPLY'; sel.location = (-400, 150)
    sel.use_clamp = True
    links.new(gin.outputs["Diffuse Alpha"], sel.inputs[0])
    links.new(gin.outputs["Use Color 2"], sel.inputs[1])

    pick = _mix(nodes, 'MIX', -150, 120)
    links.new(sel.outputs[0], _sock(pick.inputs, 'Factor_Float', 0))
    links.new(gin.outputs["Color 1"], _sock(pick.inputs, 'A_Color', 6))
    links.new(gin.outputs["Color 2"], _sock(pick.inputs, 'B_Color', 7))

    tint = _mix(nodes, 'MULTIPLY', 100, 0)
    _sock(tint.inputs, 'Factor_Float', 0).default_value = 1.0
    links.new(gin.outputs["Diffuse"], _sock(tint.inputs, 'A_Color', 6))
    links.new(_sock(pick.outputs, 'Result_Color', 2), _sock(tint.inputs, 'B_Color', 7))
    links.new(_sock(tint.outputs, 'Result_Color', 2), gout.inputs["Color"])
    ng["lrb_version"] = GROUP_VERSION
    return ng


def _input(node, *names):
    for n in names:
        s = node.inputs.get(n)
        if s is not None:
            return s
    return None


def _set_render_method(mat, mode):
    """mode: 'OPAQUE', 'DITHERED' or 'BLENDED' (Blender 4.2+ names, older ones fallback)."""
    legacy = {'OPAQUE': 'OPAQUE', 'DITHERED': 'HASHED', 'BLENDED': 'BLEND'}[mode]
    for attr, value in (('surface_render_method', 'DITHERED' if mode == 'OPAQUE' else mode),
                        ('blend_method', legacy)):
        try:
            setattr(mat, attr, value)
            break
        except (AttributeError, TypeError):
            continue
    if mode == 'BLENDED':
        for attr in ('use_transparency_overlap', 'show_transparent_back'):
            if hasattr(mat, attr):
                try:
                    setattr(mat, attr, False)
                except (AttributeError, TypeError):
                    pass
                break


def _roughness(power):
    """A Blinn-Phong exponent as a Principled roughness (rough enough for plastic)."""
    try:
        p = float(power)
    except (TypeError, ValueError):
        return 0.35
    if p <= 0:
        return 0.6
    return max(0.08, min(0.8, (2.0 / (p + 2.0)) ** 0.5))


def build_material(mat, slot, diffuse_img):
    """(Re)builds an LRB material: Image -> LRB Two Color -> Principled -> Output, with
    the blend mode the Mat asks for."""
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    nodes, links = nt.nodes, nt.links

    out = nodes.new('ShaderNodeOutputMaterial'); out.location = (600, 0)
    bsdf = nodes.new('ShaderNodeBsdfPrincipled'); bsdf.location = (250, 0)
    bsdf.name = NODE_BSDF
    grp = nodes.new('ShaderNodeGroup'); grp.location = (0, 0)
    grp.node_tree = ensure_group()
    grp.name = NODE_GROUP
    grp.label = "LEGO Colours"

    base = slot.get('mat_color') or (1.0, 1.0, 1.0, 1.0)
    base_lin = tuple(_srgb_to_linear(c) for c in base[:3])
    mat["lrb_base_color"] = list(base_lin)
    grp.inputs["Color 1"].default_value = (*base_lin, 1.0)
    grp.inputs["Color 2"].default_value = (1.0, 1.0, 1.0, 1.0)

    tex = None
    if diffuse_img is not None:
        tex = nodes.new('ShaderNodeTexImage'); tex.location = (-350, 0)
        tex.name = NODE_DIFFUSE
        tex.image = diffuse_img
        links.new(tex.outputs['Color'], grp.inputs["Diffuse"])
        links.new(tex.outputs['Alpha'], grp.inputs["Diffuse Alpha"])

    blend = slot.get('blend', BLEND_OPAQUE)
    mat["lrb_blend"] = int(blend) if blend is not None else BLEND_OPAQUE
    color_out = grp.outputs["Color"]
    links.new(color_out, _input(bsdf, 'Base Color'))
    rough = _input(bsdf, 'Roughness')
    if rough is not None:
        rough.default_value = _roughness(slot.get('specular_power'))

    if blend == BLEND_ADD:
        # Additive overlays (the *_LegoShine.mat highlights): emission over transparency.
        add = nodes.new('ShaderNodeAddShader'); add.location = (400, -150)
        tr = nodes.new('ShaderNodeBsdfTransparent'); tr.location = (250, -300)
        em = nodes.new('ShaderNodeEmission'); em.location = (250, -420)
        links.new(color_out, em.inputs['Color'])
        links.new(tr.outputs[0], add.inputs[0])
        links.new(em.outputs[0], add.inputs[1])
        links.new(add.outputs[0], out.inputs['Surface'])
        _set_render_method(mat, 'BLENDED')
    else:
        links.new(bsdf.outputs[0], out.inputs['Surface'])
        alpha = _input(bsdf, 'Alpha')
        if blend in (BLEND_SRC_ALPHA, BLEND_PREMULT) and alpha is not None:
            a = float(base[3]) if len(base) > 3 else 1.0
            if tex is not None:
                mul = nodes.new('ShaderNodeMath'); mul.operation = 'MULTIPLY'
                mul.location = (0, -250)
                mul.inputs[1].default_value = a
                links.new(tex.outputs['Alpha'], mul.inputs[0])
                links.new(mul.outputs[0], alpha)
                if tex.image is not None:
                    tex.image.alpha_mode = 'STRAIGHT'
            else:
                alpha.default_value = a
            _set_render_method(mat, 'DITHERED' if slot.get('z_mode') == ZMODE_TRANSPARENT
                               or slot.get('alpha_cut') else 'BLENDED')
        else:
            if tex is not None and tex.image is not None:
                tex.image.alpha_mode = 'CHANNEL_PACKED'   # alpha is the colour selector
            _set_render_method(mat, 'OPAQUE')
    return grp


def apply_colors(mat, context=None):
    """Pushes the panel's colour picks into the material's LRB Two Color node."""
    pg = getattr(mat, 'lrbcc', None)
    nt = mat.node_tree
    node = nt.nodes.get(NODE_GROUP) if nt else None
    if pg is None or node is None:
        return
    if not pg.uses1:
        base = mat.get("lrb_base_color")
        if base is not None and len(base) == 3:
            node.inputs["Color 1"].default_value = (*base, 1.0)
    for ch in (1, 2):
        if not getattr(pg, f"uses{ch}"):
            continue
        rgb = palette_color(context, getattr(pg, f"sel_palette{ch}"),
                            getattr(pg, f"sel_index{ch}"))
        if rgb is not None:
            node.inputs[f"Color {ch}"].default_value = (
                *[_srgb_to_linear(c) for c in rgb], 1.0)
    node.inputs["Use Color 2"].default_value = 1.0 if pg.uses2 else 0.0


def dress_jobs(context, info, jobs, milo_path, choice_indices=None):
    """Builds [(material, slot)] from one milo's textures (rb2_creator_textures'
    MiloTextures). choice_indices: the prefab's (colors a b), one per cfg choice. Returns
    (dressed material names, [warnings])."""
    warnings = []
    choices = info.choices
    if choices and not palettes(context):
        warnings.append("no LRB palettes loaded - colours left white")
    images = {}

    def image(name):
        if not name:
            return None
        tex = info.texs.get(name)
        if not cc._has_pixels(tex) or tex.get('render_target'):
            _log(f"    '{name}' has no pixels in {os.path.basename(milo_path)}")
            return None
        if name not in images:
            try:
                images[name] = ti.build_image(name, tex, 'diffuse')
            except Exception as e:
                _log(f"    couldn't decode '{name}': {e}")
                images[name] = None
        return images[name]

    done = []
    for m, sl in jobs:
        build_material(m, sl, image(sl.get('diffuse_tex')))
        chans = cc.channels_for(sl['target'], choices)
        pg = m.lrbcc
        pg.loaded = True
        pg.source = milo_path
        pg.target = sl['target']
        pg.cfg = ", ".join(info.cfgs)
        pg.uses1 = 1 in chans
        pg.uses2 = 2 in chans
        desc = []
        for ch in (1, 2):
            pal, default, k = chans.get(ch, ("", 0, -1))
            idx = default
            if pal and choice_indices and 0 <= k < len(choice_indices):
                idx = int(choice_indices[k])
            pg[f"cfg_palette{ch}"] = pal
            pg[f"cfg_index{ch}"] = default
            pg[f"sel_palette{ch}"] = pal
            pg[f"sel_index{ch}"] = idx
            if pal:
                desc.append(f"colour {ch} = {pal}[{idx}]")
                if palettes(context) and pal not in palettes(context):
                    warnings.append(f"'{m.name}': palette '{pal}' isn't loaded")
        m["milo_material"] = sl['target']
        apply_colors(m, context)
        # the Rock Band Material Export Settings panel, as the other importers fill it
        cc.fill_export_settings(m, sl, dict(diffuse=image(sl.get('diffuse_tex'))))
        done.append(m.name)
        _log(f"    '{m.name}' <- {sl['target']}: {sl.get('diffuse_tex') or 'no texture'}"
             + (f", {', '.join(desc)}" if desc else ", no colour options")
             + {BLEND_SRC_ALPHA: ", decal", BLEND_PREMULT: ", decal",
                BLEND_ADD: ", additive"}.get(sl.get('blend'), ""))
    return done, warnings


# ---------------------------------------------------------------------------------------
# Material settings (the colour pickers)
# ---------------------------------------------------------------------------------------

def _icon_for(palette, index, rgb):
    if _PREVIEWS is None:
        return 0
    key = f"{palette}:{index}:{rgb[0]:.4f},{rgb[1]:.4f},{rgb[2]:.4f}"
    pv = _PREVIEWS.get(key)
    if pv is None:
        pv = _PREVIEWS.new(key)
        px = [rgb[0], rgb[1], rgb[2], 1.0]
        pv.icon_size = (16, 16)
        pv.icon_pixels_float = px * 256
        pv.image_size = (64, 64)
        pv.image_pixels_float = px * 4096
    return pv.icon_id


def _palette_items(self, context):
    names = palette_names(context)
    key = ('palettes', tuple(names))
    if key not in _ENUM:
        if names:
            _ENUM[key] = [(n, n.rsplit('.', 1)[0], f"{len(palettes(context)[n])} colours", i)
                          for i, n in enumerate(names)]
        else:
            _ENUM[key] = [('NONE', "(no palettes loaded)", "", 0)]
    return _ENUM[key]


def _color_items(palette, context=None):
    key = ('colors', palette)
    if key not in _ENUM:
        cols = palettes(context).get(palette)
        if cols:
            items = []
            for i, c in enumerate(cols):
                hexv = '#%02X%02X%02X' % tuple(int(round(v * 255)) for v in c)
                items.append((str(i), str(i), f"{palette} [{i}] {hexv}",
                              _icon_for(palette, i, c), i))
            _ENUM[key] = items
        else:
            _ENUM[key] = [('0', "-", "", 0, 0)]
    return _ENUM[key]


def _palette_accessors(ch):
    def get(self):
        names = palette_names()
        name = getattr(self, f"sel_palette{ch}")
        return names.index(name) if name in names else 0

    def set_(self, value):
        names = palette_names()
        if 0 <= value < len(names):
            self[f"sel_palette{ch}"] = names[value]
            if getattr(self, f"sel_index{ch}") >= len(palettes()[names[value]]):
                self[f"sel_index{ch}"] = 0
            apply_colors(self.id_data)
    return get, set_


def _color_accessors(ch):
    def items(self, context):
        return _color_items(getattr(self, f"sel_palette{ch}"), context)

    def get(self):
        cols = palettes().get(getattr(self, f"sel_palette{ch}"))
        i = getattr(self, f"sel_index{ch}")
        return i if cols and 0 <= i < len(cols) else 0

    def set_(self, value):
        self[f"sel_index{ch}"] = value
        apply_colors(self.id_data)
    return items, get, set_


_pg1, _ps1 = _palette_accessors(1)
_pg2, _ps2 = _palette_accessors(2)
_ci1, _cg1, _cs1 = _color_accessors(1)
_ci2, _cg2, _cs2 = _color_accessors(2)


class LRBMaterialSettings(bpy.types.PropertyGroup):
    loaded: BoolProperty(default=False)
    source: StringProperty(name="Texture Milo")
    target: StringProperty(name="Milo Material")
    cfg: StringProperty(name="Outfit Config")
    uses1: BoolProperty(default=False)
    uses2: BoolProperty(default=False)
    cfg_palette1: StringProperty()
    cfg_palette2: StringProperty()
    cfg_index1: IntProperty(default=0)
    cfg_index2: IntProperty(default=0)
    sel_palette1: StringProperty()
    sel_palette2: StringProperty()
    sel_index1: IntProperty(default=0, min=0)
    sel_index2: IntProperty(default=0, min=0)
    palette1: EnumProperty(name="Palette", items=_palette_items, get=_pg1, set=_ps1,
                           description="Palette for colour 1")
    palette2: EnumProperty(name="Palette", items=_palette_items, get=_pg2, set=_ps2,
                           description="Palette for colour 2")
    color1: EnumProperty(name="Color 1", items=_ci1, get=_cg1, set=_cs1,
                         description="Colour 1 - where the texture's alpha is black")
    color2: EnumProperty(name="Color 2", items=_ci2, get=_cg2, set=_cs2,
                         description="Colour 2 - where the texture's alpha is white")


def _palette_milo_update(self, context):
    path = bpy.path.abspath(self.palette_milo) if self.palette_milo else ""
    if not path or not os.path.isfile(path):
        return
    w = load_palette_milo(context, path)
    if w:
        _log(f"LRB palettes: {w}")
    for mat in bpy.data.materials:
        pg = getattr(mat, 'lrbcc', None)
        if pg is not None and pg.loaded:
            apply_colors(mat, context)


class LRBSceneSettings(bpy.types.PropertyGroup):
    palette_milo: StringProperty(
        name="Color Palettes Milo", subtype='FILE_PATH', update=_palette_milo_update,
        description="LEGO Rock Band's colorpalettes milo (lego_full.pal, lego_primary.pal "
                    "...). Found in the dump automatically by the character importer")


# ---------------------------------------------------------------------------------------
# Operators and panel
# ---------------------------------------------------------------------------------------

class MATERIAL_OT_lrb_reset_colors(bpy.types.Operator):
    """Put this material's colours back to its outfit config defaults"""
    bl_idname = "material.lrb_reset_colors"
    bl_label = "Reset to Defaults"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        m = getattr(context, 'material', None)
        return m is not None and m.lrbcc.loaded

    def execute(self, context):
        m = context.material
        pg = m.lrbcc
        for ch in (1, 2):
            pg[f"sel_palette{ch}"] = getattr(pg, f"cfg_palette{ch}")
            pg[f"sel_index{ch}"] = getattr(pg, f"cfg_index{ch}")
        apply_colors(m, context)
        return {'FINISHED'}


class MATERIAL_OT_lrb_reload_palettes(bpy.types.Operator):
    """Reload the colour palettes milo and recolour every LEGO Rock Band material"""
    bl_idname = "material.lrb_reload_palettes"
    bl_label = "Reload Palettes"

    def execute(self, context):
        st = context.scene.lrbcc
        path = bpy.path.abspath(st.palette_milo) if st.palette_milo else ""
        w = load_palette_milo(context, path)
        if w:
            self.report({'WARNING'}, w)
        n = 0
        for mat in bpy.data.materials:
            if getattr(mat, 'lrbcc', None) is not None and mat.lrbcc.loaded:
                apply_colors(mat, context)
                n += 1
        if not w:
            self.report({'INFO'}, f"{len(palettes(context))} palette(s), {n} material(s) "
                                  f"recoloured")
        return {'FINISHED'}


class MATERIAL_PT_lrb_texture(bpy.types.Panel):
    bl_label = "LEGO Rock Band Texture"
    bl_idname = "MATERIAL_PT_lrb_texture"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        m = getattr(context, 'material', None)
        return m is not None and getattr(m, 'lrbcc', None) is not None and m.lrbcc.loaded

    def draw(self, context):
        layout = self.layout
        m = context.material
        pg = m.lrbcc
        col = layout.column(align=True)
        col.label(text=f"Milo material: {pg.target}", icon='MATERIAL')
        col.label(text=f"From: {os.path.basename(pg.source)}"
                  + (f"   Config: {pg.cfg}" if pg.cfg else ""), icon='FILE')

        row = layout.row(align=True)
        row.prop(context.scene.lrbcc, "palette_milo", text="Palettes")
        row.operator("material.lrb_reload_palettes", text="", icon='FILE_REFRESH')
        if not palettes(context):
            layout.label(text="No palettes loaded", icon='ERROR')

        if not (pg.uses1 or pg.uses2):
            layout.label(text="No colour options (the texture's own colours)", icon='INFO')
            return
        box = layout.box()
        split = box.split()
        for ch in (1, 2):
            c = split.column()
            c.label(text=f"Color {ch}")
            if not getattr(pg, f"uses{ch}"):
                c.label(text="Material colour" if ch == 1 else "Not used")
                continue
            c.prop(pg, f"palette{ch}", text="")
            c.template_icon_view(pg, f"color{ch}", show_labels=True, scale=4.0,
                                 scale_popup=2.5)
            c.label(text=f"Index {getattr(pg, f'sel_index{ch}')} "
                         f"(default {getattr(pg, f'cfg_index{ch}')})")
        layout.operator("material.lrb_reset_colors", icon='LOOP_BACK')


_classes = (
    LRBMaterialSettings,
    LRBSceneSettings,
    MATERIAL_OT_lrb_reset_colors,
    MATERIAL_OT_lrb_reload_palettes,
    MATERIAL_PT_lrb_texture,
)


def register():
    global _PREVIEWS
    import bpy.utils.previews
    _PREVIEWS = bpy.utils.previews.new()
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.Material.lrbcc = PointerProperty(type=LRBMaterialSettings)
    bpy.types.Scene.lrbcc = PointerProperty(type=LRBSceneSettings)


def unregister():
    global _PREVIEWS
    del bpy.types.Scene.lrbcc
    del bpy.types.Material.lrbcc
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
    if _PREVIEWS is not None:
        bpy.utils.previews.remove(_PREVIEWS)
        _PREVIEWS = None
    _ENUM.clear()
