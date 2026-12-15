bl_info = {
    "name": "Milo Toolset",
    "author": "jimmyeatwaffles",
    "version": (0, 9, 0),
    "blender": (5, 2, 0),
    "location": "File > Export > Milo Scene (.milo)",
    "description": "3D model exporter for Harmonix games using the milo archive format. "
                   "Based on the gltfmilo CLI program by ihatecompvir.",
    "category": "Import-Export",
}

import os
import math as _math

import bpy
import bpy.utils.previews
from bpy.props import (
    StringProperty,
    BoolProperty,
    EnumProperty,
    IntProperty,
    FloatProperty,
    FloatVectorProperty,
    PointerProperty,
    CollectionProperty,
)
from bpy_extras.io_utils import ExportHelper, ImportHelper

from .utilities import *
from .io import *
from .physics_exporter import *
from .texture_exporter import *
from .skeleton_exporter import *
from .model_exporter import *
from .rb2_exporter import *
from .gh2_exporter import *
from .viseme_importer import *
from .viseme_exporter import *
from .mesh_importer import *
from .dc_mesh_importer import IMPORT_OT_dc_meshes, IMPORT_OT_dc3_meshes
from .gdrb_venue_importer import IMPORT_OT_gdrb_venue
from .anim_importer import *
from .cam_importer import *
from .gh2_lipsync import *
from .dc_clip_importer import *
from .dc_routine_importer import *
from .gdrb_clip_exporter import *
from .rb3_clip_exporter import EXPORT_OT_rb3_clip_inject
from .dc3_boomy_exporter import EXPORT_OT_dc3_boomy_clips
from .lipsync_importer import *
from . import rb2_creator_textures
from . import rb2_character_importer
from . import rb2_proportions
from . import rb3_proportions
from . import rb3_face
from . import rb3_textures
from . import rb3_character_importer
from . import rb3_shader
from . import lrb_textures
from . import lrb_character_importer

# `import *` skips names starting with underscore, so anything private that this file
# calls directly (rather than through a public wrapper) has to be imported explicitly.
from .utilities import _log, _resolve_stock_reference_armature
from .io import _build_armature_from_skeleton, _milo_to_blender_matrix
from .gh2_exporter import (
    GH2DonorError, GH2_MAX_BONES_PER_MESH, extract_gh2_dir_body,
    split_mesh_by_bone_limit, build_gh2_character_milo_bytes,
    verify_gh2_milo_bytes, build_gh2_injected_milo_bytes, check_gh2_references,
    build_gh2_reverse_donor_milo_bytes, check_gh2_all_references,
    check_gh2_root_bones, GH2_OPTIONAL_DONOR_TYPES,
    write_gh2_rnd_mat, write_gh2_rnd_tex, build_gh2_texture_blocks,
    write_gh2_rnd_mesh, write_gh2_rnd_trans, write_gh2_group,
    write_gh2_instrument_dir, build_gh2_instrument_milo_bytes,
    GH2_INSTRUMENT_RIG_BONES, GH2_GUITAR_BODY_FRAME,
)
from .physics_exporter import _hair_bone_names, hair_profile_for_game, HAIR_EXPORT_GAMES
from .skeleton_exporter import _read_skeleton_milo_trans, _trans_world_translation


# =====================================================================================
# Custom icons (game/console thumbnails + the export menu icon)
#
# Loaded into a bpy.utils.previews collection at register() time - the icon_id numbers
# it hands out are only valid once that's happened, which is why the Platform/Game
# EnumProperty items below are built by FUNCTIONS (_milo_platform_items/_milo_game_items)
# rather than static tuples: a static tuple is evaluated once at class-definition time
# (i.e. at addon import, before register() runs), so it could never see real icon ids.
#
# Icon files live in this addon's icons/ folder. A couple of provided icons (RB1, GH2,
# GDRB) aren't wired to any game/console yet - those games don't have export/import
# support in this plugin yet, so the icons just sit here unused until that lands.
# =====================================================================================

_ICON_FILES = {
    'RB3': "RB3.jpg",
    'DC1': "DC1.png",
    'DC2': "DC2.png",      # not shipped yet - drop a DC2.png in icons/ and it's used
    'DC3': "DC3.png",
    'RB2': "RB2.jpg",
    'TBRB': "TBRB.jpg",
    'LRB': "LRB.jpg",      # LEGO Rock Band; LRB.png also works (see _register_icons)
    'PS3': "PS3.png",
    'XBOX360': "x360.png",
    'MILO_EXPORT': "miloexportandinporticon.png",
    # Provided, but not yet wired to a game/console - no export/import path exists for
    # these yet. Kept here so they're one line away from use once support is added.
    'RB1': "RB1.jpg",
    'GH2': "GH2.png",
    'GDRB': "GDRB.jpg",
}

_preview_collections = {}


def _register_icons():
    icons_dir = os.path.join(os.path.dirname(__file__), "icons")
    pcoll = bpy.utils.previews.new()
    for key, filename in _ICON_FILES.items():
        path = os.path.join(icons_dir, filename)
        if not os.path.exists(path):
            # The same name with another image extension (LRB.png for LRB.jpg).
            stem = os.path.splitext(filename)[0]
            for ext in ('.png', '.jpg', '.jpeg'):
                alt = os.path.join(icons_dir, stem + ext)
                if os.path.exists(alt):
                    path = alt
                    break
        if os.path.exists(path):
            pcoll.load(key, path, 'IMAGE')
        else:
            _log(f"Milo Toolset: icon '{filename}' not found in icons/ - '{key}' will "
                 f"show the default blank icon instead")
    _preview_collections["main"] = pcoll


def _unregister_icons():
    for pcoll in _preview_collections.values():
        bpy.utils.previews.remove(pcoll)
    _preview_collections.clear()





MAT_BLEND_ITEMS = (
    ('kBlendDest', "Dest", ""),
    ('kBlendSrc', "Src", "Default - opaque/cutout materials"),
    ('kBlendAdd', "Add", ""),
    ('kBlendSrcAlpha', "Src Alpha", "Standard alpha blending"),
    ('kBlendSrcAlphaAdd', "Src Alpha Add", ""),
    ('kBlendSubtract', "Subtract", ""),
    ('kBlendMultiply', "Multiply", ""),
    ('kPreMultAlpha', "Premultiplied Alpha", ""),
)


MAT_ZMODE_ITEMS = (
    ('kZModeDisable', "Disable", ""),
    ('kZModeNormal', "Normal", "Default"),
    ('kZModeTransparent', "Transparent", ""),
    ('kZModeForce', "Force", ""),
    ('kZModeDecal', "Decal", ""),
)


MAT_SHADER_VARIATION_ITEMS = (
    ('kShaderVariationNone', "None", "Default - no special shader variation"),
    ('kShaderVariationSkin', "Skin", "Skin shading variation"),
    ('kShaderVariationHair', "Hair", "Hair shading variation"),
)


MAT_VERSION_ITEMS = (
    ('AUTO', "Auto (match the export's game)",
     "Written at the revision of whatever game the export targets"),
    ('REV_68', "Rev 68 (Rock Band 3, Dance Central 1)",
     "RndMat revision 68 - the flat material Rock Band 3 and Dance Central 1 load"),
    ('REV_70', "Rev 70 (Dance Central 3)",
     "RndMat revision 70 with Dance Central 3's MetaMaterial (.mmat) template"),
    ('REV_55', "Rev 55 (The Beatles: Rock Band)",
     "RndMat revision 55 - The Beatles: Rock Band milos (and its loose song assets)"),
    ('REV_47', "Rev 47 (Rock Band 2)",
     "RndMat revision 47 - Rock Band 2. No rim lighting, shader variation, refraction or "
     "environment map at this revision"),
    ('REV_28_TBRB', "Rev 28 (TBRB custom song assets)",
     "RndMat revision 28 as used for The Beatles: Rock Band custom song loose assets - a "
     "reduced field set"),
    ('REV_28_GH2', "Rev 28 (Guitar Hero II)",
     "RndMat revision 28 as Guitar Hero II writes it - the same reduced field set as "
     "the TBRB rev-28 option (blend, base color, lighting flags, z-mode, alpha cut, "
     "textures, specular, emissive, cull)"),
)

# Which settings each revision actually writes (see the matching writer in
# texture_exporter / rb2_exporter / gh2_exporter). 'AUTO' shows everything.
_MAT_ALL_FIELDS = ('blend', 'base_color', 'pre_lit', 'intensify', 'use_environment',
                   'z_mode', 'alpha_cut', 'alpha_threshold', 'textures', 'tex_wrap',
                   'specular_rgb', 'specular_power', 'emissive_multiplier',
                   'environment_map', 'cull', 'de_normal', 'anisotropy',
                   'normal_detail_strength', 'rim_rgb', 'rim_power', 'shader_variation',
                   'meta_material', 'refract')
# Rev-68-only controls (Rock Band 3 / Dance Central 1): the environment-map flags, per-pixel
# lighting, and the Rock Band 3 preview shader.
_MAT_RB3_FIELDS = {'environment_map_flags', 'per_pixel_lit', 'color_adjust', 'rb3_shader'}
MAT_VERSION_FIELDS = {
    'AUTO': set(_MAT_ALL_FIELDS) | _MAT_RB3_FIELDS,
    'REV_68': (set(_MAT_ALL_FIELDS) - {'meta_material'}) | _MAT_RB3_FIELDS,
    'REV_70': set(_MAT_ALL_FIELDS),
    'REV_55': set(_MAT_ALL_FIELDS) - {'environment_map', 'refract', 'meta_material'},
    'REV_47': set(_MAT_ALL_FIELDS) - {'environment_map', 'refract', 'meta_material',
                                      'rim_rgb', 'rim_power', 'shader_variation'},
    'REV_28_TBRB': {'blend', 'base_color', 'pre_lit', 'intensify', 'use_environment',
                    'z_mode', 'alpha_cut', 'textures', 'tex_wrap', 'specular_rgb',
                    'specular_power', 'emissive_multiplier', 'cull'},
    # GH2 writes the same rev-28 field list as TBRB (see gh2_exporter.write_gh2_rnd_mat).
    'REV_28_GH2': {'blend', 'base_color', 'pre_lit', 'intensify', 'use_environment',
                   'z_mode', 'alpha_cut', 'textures', 'tex_wrap', 'specular_rgb',
                   'specular_power', 'emissive_multiplier', 'cull'},
}

MAT_TEXWRAP_ITEMS = (
    ('kTexWrapClamp', "kTexWrapClamp", "Clamp UVs to the texture's edge pixels"),
    ('kTexWrapRepeat', "kTexWrapRepeat", "Tile the texture (default)"),
    ('kTexBorderBlack', "kTexBorderBlack", "Outside 0-1 UV reads black"),
    ('kTexBorderWhite', "kTexBorderWhite", "Outside 0-1 UV reads white"),
    ('kTexWrapMirror', "kTexWrapMirror",
     "Tile the texture, mirroring every other repeat. Present in Rock Band 3's enum; "
     "whether older games' shaders honour it hasn't been verified"),
)


def material_version_problems(materials, accepted):
    """[(material name, chosen label)] for materials whose Material Version is set to a
    revision the export can't write (anything other than Auto or one of `accepted`)."""
    labels = {k: n for k, n, _d in MAT_VERSION_ITEMS}
    out = []
    for m in materials:
        st = getattr(m, 'gltfmilo_settings', None)
        v = getattr(st, 'material_version', 'AUTO') if st is not None else 'AUTO'
        if v != 'AUTO' and v not in accepted:
            out.append((m.name, labels.get(v, v)))
    return out


def report_material_version_problems(op, materials, accepted, game_label):
    """Logs and reports a material/game revision mismatch. True when the export must stop."""
    bad = material_version_problems(materials, accepted)
    if not bad:
        return False
    for name, label in bad:
        _log(f"  ERROR: material '{name}' is set to {label}, which {game_label} doesn't "
             f"load")
    names = ", ".join(f"'{n}'" for n, _l in bad[:5]) + (" ..." if len(bad) > 5 else "")
    op.report({'ERROR'}, f"{len(bad)} material(s) are set to a Material Version {game_label} "
                         f"can't use: {names}. Set them to Auto or to {game_label}'s "
                         f"revision (Material Properties > Rock Band Material Export "
                         f"Settings)")
    return True


def _rb3_settings_changed(self, context):
    """Keeps a material's Rock Band 3 preview shader in step with its export settings."""
    mat = self.id_data
    if isinstance(mat, bpy.types.Material) and mat.get(rb3_shader.MAT_KEY):
        rb3_shader.sync_rb3_material(mat)


def _rb3_shader_toggled(self, context):
    mat = self.id_data
    if not isinstance(mat, bpy.types.Material):
        return
    if self.rb3_shader:
        rb3_shader.enable_rb3_shader(mat)
        _push_rb3_environment(getattr(context.scene, 'gltfmilo_rb3_preview', None)
                              if context is not None and context.scene is not None else None)
    else:
        rb3_shader.disable_rb3_shader(mat)


class GltfMiloMaterialSettings(bpy.types.PropertyGroup):
    material_version: EnumProperty(
        update=_rb3_settings_changed,
        name="Material Version",
        description="Which RndMat revision this material is exported at. Material "
                     "revisions are not interchangeable between games; the export stops "
                     "with an error if a material is set to one the target game can't "
                     "load. Auto writes the export game's own revision",
        items=MAT_VERSION_ITEMS,
        default='AUTO',
    )
    tex_wrap: EnumProperty(
        name="Texture Mapping Mode",
        description="RndMat.texWrap - how UVs outside 0-1 sample the textures",
        items=MAT_TEXWRAP_ITEMS,
        default='kTexWrapRepeat',
    )
    blend: EnumProperty(
        update=_rb3_settings_changed,
        name="Blend Mode",
        description="RndMat.blend - how to blend this material's poly into the screen",
        items=MAT_BLEND_ITEMS,
        default='kBlendSrc',
    )
    base_color: FloatVectorProperty(
        update=_rb3_settings_changed,
        name="Base Color",
        description="RndMat.color - base material color",
        subtype='COLOR',
        size=4,
        min=0.0, max=1.0,
        default=(1.0, 1.0, 1.0, 1.0),
    )
    pre_lit: BoolProperty(
        update=_rb3_settings_changed,
        name="Pre-Lit",
        description="RndMat.preLit - use vertex color and alpha for base or ambient. For "
                    "Rock Band 3 (rev 68), Pre-Lit on with Use Environment off - the default - "
                    "is written as the lit setup every retail RB3 character uses "
                    "(useEnviron on, preLit off); any other combination is written as set",
        default=True,
    )
    intensify: BoolProperty(
        update=_rb3_settings_changed,
        name="Intensify Base Color",
        description="RndMat.intensify - boosts (doubles) the base color, pushing bright "
                     "materials further into the venue's bloom range. This is the trick "
                     "RB3's neon-sign guitar uses on its bulbs: every untextured bulb "
                     "material has this enabled on top of a bright base color and Pre-Lit, "
                     "which is what makes them read as glowing neon rather than just brightly "
                     "lit. Pair with Pre-Lit + a bright base color + no diffuse texture",
        default=False,
    )
    use_environment: BoolProperty(
        update=_rb3_settings_changed,
        name="Use Environment",
        description="RndMat.useEnviron - modulate with environment ambient and lights. "
                    "In Rock Band 3 a material without it is unlit (no cube, no specular). "
                    "See Pre-Lit for how the default pair is written",
        default=False,
    )
    z_mode: EnumProperty(
        name="Z-Buffer Mode",
        description="RndMat.zMode - how to read and write the z-buffer",
        items=MAT_ZMODE_ITEMS,
        default='kZModeNormal',
    )
    alpha_cut: BoolProperty(
        update=_rb3_settings_changed,
        name="Alpha Cut",
        description="RndMat.alphaCut - cut zero-alpha pixels from the z-buffer",
        default=False,
    )
    alpha_threshold: IntProperty(
        update=_rb3_settings_changed,
        name="Alpha Threshold",
        description="RndMat.alphaThreshold - alpha level below which gets cut (0-255)",
        min=0, max=255,
        default=0,
    )
    diffuse_tex: PointerProperty(
        update=_rb3_settings_changed,
        name="Diffuse Texture",
        description="RndMat.diffuseTex - base texture map, modulated with color and alpha",
        type=bpy.types.Image,
    )
    normal_tex: PointerProperty(
        update=_rb3_settings_changed,
        name="Normal Map",
        description="RndMat.normalMap - texture map that defines lighting normals",
        type=bpy.types.Image,
    )
    specular_tex: PointerProperty(
        update=_rb3_settings_changed,
        name="Specular Map",
        description="RndMat.specularMap - texture map for specular color and power",
        type=bpy.types.Image,
    )
    emissive_tex: PointerProperty(
        update=_rb3_settings_changed,
        name="Emissive Map",
        description="RndMat.emissiveMap - map for self illumination",
        type=bpy.types.Image,
    )
    specular_rgb: FloatVectorProperty(
        update=_rb3_settings_changed,
        name="Specular RGB",
        description="RndMat.specularRGB - color to use when not driven by a specular map",
        subtype='COLOR',
        size=3,
        min=0.0, max=1.0,
        default=(0.255, 0.255, 0.255),
    )
    specular_power: FloatProperty(
        update=_rb3_settings_changed,
        name="Specular Power",
        description="RndMat.specularPower - power to use when not driven by a specular map",
        default=0.0,
    )
    emissive_multiplier: FloatProperty(
        update=_rb3_settings_changed,
        name="Emissive Multiplier",
        description="RndMat.emissiveMultiplier - multiplier applied to emission",
        default=1.0,
    )
    environment_map: BoolProperty(
        update=_rb3_settings_changed,
        name="Environment Map?",
        description='RndMat.environMap - when enabled, uses the game\'s base cube map '
                     '("instruments.cube") for reflections. No support yet for custom '
                     'cube maps',
        default=False,
    )
    cull: BoolProperty(
        update=_rb3_settings_changed,
        name="Cull (Backface)",
        description="RndMat.cull - cull backfaces of this material's polygons "
                     "(equivalent to the CLI tool's !DoubleSided). On by default, as on "
                     "retail character materials; turn off for double-sided surfaces",
        default=True,
    )
    de_normal: EnumProperty(
        update=_rb3_settings_changed,
        name="De-Normal",
        description="RndMat.deNormal - stored as a float, but only -1, 0, or 1 are "
                     "meaningful values, so it's exposed as a 3-way choice here",
        items=(
            ('-1', "-1", ""),
            ('0', "0", ""),
            ('1', "1", ""),
        ),
        default='0',
    )
    anisotropy: FloatProperty(
        name="Anisotropy",
        description="RndMat.anisotropy",
        default=0.0,
    )
    normal_detail_strength: FloatProperty(
        update=_rb3_settings_changed,
        name="Normal Detail Strength",
        description="RndMat.normalDetailStrength",
        default=0.0,
    )
    rim_rgb: FloatVectorProperty(
        update=_rb3_settings_changed,
        name="Rim RGB",
        description="RndMat.rimRGB - rim lighting color",
        subtype='COLOR',
        size=3,
        min=0.0, max=1.0,
        default=(0.0, 0.0, 0.0),
    )
    rim_power: FloatProperty(
        update=_rb3_settings_changed,
        name="Rim Power",
        description="RndMat.rimPower - rim lighting falloff power",
        default=4.0,
    )
    shader_variation: EnumProperty(
        update=_rb3_settings_changed,
        name="Shader Variation",
        description="RndMat.shaderVariation - special shading path (skin/hair)",
        items=MAT_SHADER_VARIATION_ITEMS,
        default='kShaderVariationNone',
    )
    environment_map_falloff: BoolProperty(
        name="Environment Map Falloff",
        description="RndMat.environMapFalloff (Rock Band 3) - fade the reflection in towards "
                    "grazing angles: it's scaled by 1 - (normal . view), so surfaces facing "
                    "the camera show almost none of it",
        default=False,
        update=_rb3_settings_changed,
    )
    environment_map_specmask: BoolProperty(
        name="Environment Map Spec Mask",
        description="RndMat.environMapSpecMask (Rock Band 3) - scale the reflection by the "
                    "specular map's alpha. Only has an effect when there's a specular map",
        default=False,
        update=_rb3_settings_changed,
    )
    per_pixel_lit: BoolProperty(
        name="Per-Pixel Lighting",
        description="RndMat.perPixelLit (Rock Band 3) - light every pixel. Off, the game "
                    "falls back to vertex lighting and drops the normal map, specular map, "
                    "detail normal map and rim light",
        default=True,
        update=_rb3_settings_changed,
    )
    color_adjust: BoolProperty(
        name="Color Adjust",
        description="RndMat.colorAdjust (Rock Band 3) - let the lighting environment's colour "
                    "transform (hue, saturation, contrast, brightness, levels) recolour this "
                    "material. Only has an effect in environments with colour adjust enabled",
        default=False,
        update=_rb3_settings_changed,
    )
    rb3_shader: BoolProperty(
        name="Rock Band 3 Shader",
        description="Preview this material with Rock Band 3's own material shading, rebuilt "
                    "from the game's shaders and lit by the scene (HDRI, lamps): specular, "
                    "rim, environment map, skin and hair behaviour and the environment's "
                    "colour adjust, driven by the settings below. The material's existing "
                    "nodes are kept and come back when this is turned off. Doesn't change "
                    "what's exported",
        default=False,
        update=_rb3_shader_toggled,
    )
    meta_material: StringProperty(
        name="MetaMaterial (DC3)",
        description="Dance Central 3 only. The .mmat material template this material derives "
                     "from - it drives the actual shading path, so picking the right one matters. "
                     "DC3 resolves it by name against the game's own globally-loaded template "
                     "library (it is NOT shipped inside your character milo) and pulls default/"
                     "forced property values from it. Templates retail Emilia uses, by surface: "
                     "skin/body/face -> 'char_basic_skin.mmat' (or 'char_basic_skin_rim.mmat' for "
                     "rim lighting); clothing -> 'char_basic_rim.mmat'; hair -> "
                     "'char_basic_hair.mmat'; eyes/teeth -> 'char_basic_skin_nospec.mmat'. AVOID "
                     "'char_basic_color.mmat' on a visible surface - it is a flat self-lit color "
                     "template and renders the character as a uniform glowing color instead of a "
                     "properly lit, textured surface. Ignored for RB3 and DC1, which use the flat "
                     "rev-68 material format",
        default=DC3_DEFAULT_META_MATERIAL,
    )

    # --- Refract settings (own collapsible sub-panel in the UI) ---
    refract_enabled: BoolProperty(
        name="Refract Enabled",
        description="RndMat.refractEnabled - enable screen-space refraction for this material",
        default=False,
    )
    refract_strength: FloatProperty(
        name="Refract Strength",
        description="RndMat.refractStrength - how strongly the material refracts",
        default=0.0,
    )
    refract_normal_map: PointerProperty(
        name="Refract Normal Map",
        description="RndMat.refractNormalMap - normal map that drives refraction "
                     "distortion (separate from the main Normal Map)",
        type=bpy.types.Image,
    )


class MATERIAL_OT_gltfmilo_gh2_defaults(bpy.types.Operator):
    """Sets this material's non-texture values to what the Guitar Hero II exporter wrote
    before these options were exposed (an opaque retail character body material).
    Textures and texture mapping are left alone"""
    bl_idname = "material.gltfmilo_gh2_defaults"
    bl_label = "Load GH2 Character Defaults"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return getattr(context, 'material', None) is not None

    def execute(self, context):
        s = context.material.gltfmilo_settings
        s.blend = 'kBlendSrc'
        s.base_color = (1.0, 1.0, 1.0, 1.0)
        s.pre_lit = True
        s.intensify = False
        s.use_environment = True
        s.z_mode = 'kZModeNormal'
        s.alpha_cut = False
        s.specular_rgb = (0.0, 0.0, 0.0)
        s.specular_power = 40.0
        s.emissive_multiplier = 1.0
        s.cull = True
        return {'FINISHED'}


class MATERIAL_OT_gltfmilo_autodetect_textures(bpy.types.Operator):
    """Scans this material's node tree for a Principled BSDF (or an imported material's
    Milo Character Shader node) and fills the texture slots above from whatever Image
    Texture nodes feed its Base Color, Normal, Specular, and Emission inputs."""
    bl_idname = "material.gltfmilo_autodetect_textures"
    bl_label = "Auto-Detect Textures From Nodes"
    bl_options = {'REGISTER', 'UNDO'}

    @staticmethod
    def _trace_image(socket):
        """Walk backward from a shader input socket through Reroute/Normal Map
        nodes (and, as a fallback, any other single-input node) to find the
        Image Texture node feeding it."""
        if socket is None or not socket.is_linked:
            return None
        node = socket.links[0].from_node
        visited = set()
        while node is not None and id(node) not in visited:
            visited.add(id(node))
            if node.type == 'TEX_IMAGE':
                return node.image
            if node.type == 'REROUTE':
                in0 = node.inputs[0] if node.inputs else None
                node = in0.links[0].from_node if (in0 and in0.is_linked) else None
                continue
            if node.type == 'NORMAL_MAP':
                color_in = node.inputs.get('Color')
                node = color_in.links[0].from_node if (color_in and color_in.is_linked) else None
                continue
            # Fallback: follow the first linked input on any other node type
            next_node = None
            for inp in node.inputs:
                if inp.is_linked:
                    next_node = inp.links[0].from_node
                    break
            node = next_node
        return None

    def execute(self, context):
        mat = context.material
        if mat is None or mat.node_tree is None:
            self.report({'WARNING'}, "This material has no node tree to scan.")
            return {'CANCELLED'}

        settings = mat.gltfmilo_settings

        # Materials imported from GDRB/TBRB use the shared "Milo Character Shader" group
        # (texture_importer) rather than a Principled BSDF; read its texture inputs.
        milo_group = next((n for n in mat.node_tree.nodes
                           if n.type == 'GROUP' and n.node_tree is not None
                           and n.node_tree.get("milo_shader_version") is not None), None)
        if milo_group is not None:
            found = []
            for sock_name, attr, label in (("Diffuse", 'diffuse_tex', "Diffuse"),
                                           ("Normal Map", 'normal_tex', "Normal"),
                                           ("Specular Map", 'specular_tex', "Specular"),
                                           ("Emissive", 'emissive_tex', "Emissive")):
                img = self._trace_image(milo_group.inputs.get(sock_name))
                if img:
                    setattr(settings, attr, img)
                    found.append(label)
            if found:
                self.report({'INFO'}, f"Auto-detected: {', '.join(found)}")
            else:
                self.report({'WARNING'}, "No image textures connected to the Milo "
                                         "Character Shader node.")
            return {'FINISHED'}

        principled = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if principled is None:
            self.report({'WARNING'}, "No Principled BSDF node found in this material.")
            return {'CANCELLED'}

        found = []

        img = self._trace_image(principled.inputs.get('Base Color'))
        if img:
            settings.diffuse_tex = img
            found.append("Diffuse")

        img = self._trace_image(principled.inputs.get('Normal'))
        if img:
            settings.normal_tex = img
            found.append("Normal")

        # "Specular Tint" is where the CLI tool's own convention plugs a specular
        # map in (confirmed against a real rig) - check that before "IOR Level"/
        # the older pre-4.0 "Specular" input name
        specular_input = (principled.inputs.get('Specular Tint')
                           or principled.inputs.get('Specular IOR Level')
                           or principled.inputs.get('Specular'))
        img = self._trace_image(specular_input)
        if img:
            settings.specular_tex = img
            found.append("Specular")

        emission_input = principled.inputs.get('Emission Color') or principled.inputs.get('Emission')
        img = self._trace_image(emission_input)
        if img:
            settings.emissive_tex = img
            found.append("Emissive")

        if found:
            self.report({'INFO'}, f"Auto-detected: {', '.join(found)}")
        else:
            self.report({'WARNING'}, "No connected image textures found on the Principled BSDF.")
        return {'FINISHED'}


def _rb3_environment_changed(self, context):
    _push_rb3_environment(self)


def _push_rb3_environment(st):
    """Sends the scene's Rock Band 3 environment (ambient, colour adjust) to the shared
    node group every RB3-shaded material reads."""
    if st is None:
        return
    xfm = rb3_shader.build_color_xfm(
        st.hue, st.saturation, st.lightness, st.contrast, st.brightness,
        tuple(st.in_lo), tuple(st.in_hi), tuple(st.out_lo), tuple(st.out_hi))
    rb3_shader.push_environment(ambient=tuple(st.ambient), color_xfm=xfm,
                                color_adjust_on=st.use_color_adjust)


def _rb3_pct(name, desc):
    return FloatProperty(name=name, description=desc, default=0.0, soft_min=-100.0,
                         soft_max=100.0, subtype='PERCENTAGE', update=_rb3_environment_changed)


def _rb3_level(name, desc, default):
    return FloatVectorProperty(name=name, description=desc, subtype='COLOR', size=3,
                               soft_min=0.0, soft_max=1.0, default=default,
                               update=_rb3_environment_changed)


class GltfMiloRB3PreviewSettings(bpy.types.PropertyGroup):
    """The scene-wide part of Rock Band 3's lighting environment (RndEnviron) that the
    preview shader can show: the ambient colour, and the colour transform materials with
    Color Adjust pick up. Lighting itself comes from the scene (HDRI, lamps)."""
    ambient: FloatVectorProperty(
        name="Ambient",
        description="RndEnviron.ambientColor - added on top of the lighting on every lit RB3 "
                    "surface (texture x colour x ambient), in the game's display values. "
                    "Black leaves the lighting to the scene",
        subtype='COLOR', size=3, min=0.0, soft_max=1.0, default=(0.0, 0.0, 0.0),
        update=_rb3_environment_changed)
    use_color_adjust: BoolProperty(
        name="Environment Color Adjust",
        description="RndEnviron.useColorAdjust - apply the colour transform below to every "
                    "material with Color Adjust on. Off, those materials are drawn as is, "
                    "as in an RB3 venue whose environment doesn't use it",
        default=False, update=_rb3_environment_changed)
    hue: FloatProperty(
        name="Hue",
        description="Rotates the colours (degrees). RB3 blends each channel into the next "
                    "in 120-degree steps, so in-between hues come out somewhat brighter",
        default=0.0, soft_min=-180.0, soft_max=180.0, update=_rb3_environment_changed)
    saturation: _rb3_pct("Saturation", "Percent; -100 is greyscale (an equal-weight "
                                       "average of the channels)")
    lightness: _rb3_pct("Lightness", "Percent; positive fades towards white, negative "
                                     "towards black")
    contrast: _rb3_pct("Contrast", "Percent, around mid-grey")
    brightness: _rb3_pct("Brightness", "Percent; adds brightness/200 to every channel")
    in_lo: _rb3_level("In Low", "Levels - input black point, per channel", (0.0, 0.0, 0.0))
    in_hi: _rb3_level("In High", "Levels - input white point, per channel", (1.0, 1.0, 1.0))
    out_lo: _rb3_level("Out Low", "Levels - output black point, per channel", (0.0, 0.0, 0.0))
    out_hi: _rb3_level("Out High", "Levels - output white point, per channel", (1.0, 1.0, 1.0))


class SCENE_OT_gltfmilo_rb3_standard_view(bpy.types.Operator):
    """Set the scene's view transform to Standard (look None, exposure 0, gamma 1). The
    Rock Band 3 shader works out its colours the way the game does, which only shows
    through unaltered with the Standard transform"""
    bl_idname = "scene.gltfmilo_rb3_standard_view"
    bl_label = "Use Standard View Transform"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        vs = context.scene.view_settings
        vs.view_transform = 'Standard'
        try:
            vs.look = 'None'
        except TypeError:
            pass
        vs.exposure = 0.0
        vs.gamma = 1.0
        return {'FINISHED'}


class MATERIAL_OT_gltfmilo_rb3_shader_all(bpy.types.Operator):
    """Turn the Rock Band 3 shader on or off for every material exported as Rock Band 3
    (Material Version Auto or Rev 68)"""
    bl_idname = "material.gltfmilo_rb3_shader_all"
    bl_label = "Rock Band 3 Shader On All"
    bl_options = {'REGISTER', 'UNDO'}

    enable: BoolProperty(default=True, options={'HIDDEN'})

    def execute(self, context):
        n = 0
        for m in bpy.data.materials:
            st = getattr(m, 'gltfmilo_settings', None)
            if st is None or st.material_version not in ('AUTO', 'REV_68'):
                continue
            if m.library is not None:
                continue
            if st.rb3_shader != self.enable:
                st.rb3_shader = self.enable
                n += 1
        self.report({'INFO'}, f"Rock Band 3 shader {'on' if self.enable else 'off'} for "
                              f"{n} material(s)")
        return {'FINISHED'}


def _draw_rb3_preview(layout, context, settings):
    box = layout.box()
    head = box.row(align=True)
    head.prop(settings, "rb3_shader", toggle=True, icon='SHADING_RENDERED')
    on = head.operator("material.gltfmilo_rb3_shader_all", text="", icon='CHECKMARK')
    on.enable = True
    off = head.operator("material.gltfmilo_rb3_shader_all", text="", icon='X')
    off.enable = False
    if not settings.rb3_shader:
        return
    scene = context.scene
    st = scene.gltfmilo_rb3_preview
    if scene.view_settings.view_transform != 'Standard':
        col = box.column(align=True)
        col.label(text="Colours match the game best with the Standard view transform",
                  icon='INFO')
        col.operator("scene.gltfmilo_rb3_standard_view", icon='RESTRICT_VIEW_OFF')
    col = box.column(align=True)
    col.label(text="Scene Environment (shared by every material)", icon='WORLD')
    col.prop(st, "ambient")
    sub = box.column(align=True)
    sub.prop(st, "use_color_adjust")
    if st.use_color_adjust:
        for name in ("hue", "saturation", "lightness", "contrast", "brightness"):
            sub.prop(st, name)
        grid = sub.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        for name in ("in_lo", "in_hi", "out_lo", "out_hi"):
            grid.prop(st, name)
        if not settings.color_adjust:
            sub.label(text="This material's Color Adjust is off", icon='INFO')


class MATERIAL_PT_gltfmilo_settings(bpy.types.Panel):
    bl_label = "Rock Band Material Export Settings"
    bl_idname = "MATERIAL_PT_gltfmilo_settings"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        return context.material is not None

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        settings = context.material.gltfmilo_settings
        fields = MAT_VERSION_FIELDS.get(settings.material_version, MAT_VERSION_FIELDS['AUTO'])

        layout.prop(settings, "material_version")
        if 'rb3_shader' in fields:
            _draw_rb3_preview(layout, context, settings)
        if settings.material_version == 'REV_28_GH2':
            box = layout.box()
            box.label(text="Every value below is written to the GH2 .mat", icon='INFO')
            box.operator("material.gltfmilo_gh2_defaults", icon='LOOP_BACK')

        def prop(target, name):
            if name in fields:
                target.prop(settings, name)

        for name in ("blend", "base_color", "pre_lit", "intensify", "use_environment",
                     "z_mode", "alpha_cut", "alpha_threshold"):
            prop(layout, name)

        if 'textures' in fields:
            box = layout.box()
            box.label(text="Textures", icon='TEXTURE')
            row = box.row(align=True)
            row.label(text="Diffuse")
            row.template_ID(settings, "diffuse_tex", open="image.open")
            row = box.row(align=True)
            row.label(text="Normal Map")
            row.template_ID(settings, "normal_tex", open="image.open")
            row = box.row(align=True)
            row.label(text="Specular")
            row.template_ID(settings, "specular_tex", open="image.open")
            row = box.row(align=True)
            row.label(text="Emissive")
            row.template_ID(settings, "emissive_tex", open="image.open")
            box.operator("material.gltfmilo_autodetect_textures", icon='VIEWZOOM')
            sub = box.column()
            sub.use_property_split = True
            prop(sub, "tex_wrap")

        for name in ("specular_rgb", "specular_power", "emissive_multiplier",
                     "environment_map"):
            prop(layout, name)
        if 'environment_map_flags' in fields and settings.environment_map:
            sub = layout.column()
            sub.prop(settings, "environment_map_falloff")
            sub.prop(settings, "environment_map_specmask")

        advanced = [n for n in ("cull", "per_pixel_lit", "color_adjust", "de_normal",
                                "anisotropy",
                                "normal_detail_strength",
                                "rim_rgb", "rim_power", "shader_variation", "meta_material")
                    if n in fields]
        if advanced:
            box = layout.box()
            box.label(text="Advanced", icon='MODIFIER')
            for name in advanced:
                box.prop(settings, name)


class MATERIAL_PT_gltfmilo_refract(bpy.types.Panel):
    """Refract settings - a separate, collapsed-by-default sub-panel so the
    (rarely-used, easily-misunderstood) screen-space refraction options don't
    clutter the main material settings or confuse users."""
    bl_label = "Refract Settings"
    bl_idname = "MATERIAL_PT_gltfmilo_refract"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "material"
    bl_parent_id = "MATERIAL_PT_gltfmilo_settings"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        mat = context.material
        if mat is None:
            return False
        v = mat.gltfmilo_settings.material_version
        return 'refract' in MAT_VERSION_FIELDS.get(v, MAT_VERSION_FIELDS['AUTO'])

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        settings = context.material.gltfmilo_settings

        layout.prop(settings, "refract_enabled")
        layout.prop(settings, "refract_strength")
        row = layout.row(align=True)
        row.label(text="Refract Normal Map")
        row.template_ID(settings, "refract_normal_map", open="image.open")


class GltfMiloHairBoneItem(bpy.types.PropertyGroup):
    """One bone in a strand's ordered root-to-tip chain."""
    name: StringProperty(name="Bone")


class GltfMiloHairStrand(bpy.types.PropertyGroup):
    """One hair strand - an ordered chain of bones (root first) plus per-strand
    starting-flip angle. Physics params live on the armature-level settings, matching
    the .hair format (they're global to the CharHair asset, not per-strand)."""
    name: StringProperty(name="Strand Name", default="Strand")
    angle: FloatProperty(
        name="Angle",
        description="CharHair.Strand.angle - starting flip angle in degrees",
        default=0.0,
    )
    hookup_flags: IntProperty(
        name="Hookup Flags",
        description="CharHair.Strand.hookup_flags - a collision-group BITMASK. This strand's "
                     "points collide with a CharCollide volume only if this value shares at "
                     "least one bit with that volume's 'Collision Group Flags' "
                     "(hookup_flags & collide.flags != 0). Set this to the OR of the group "
                     "bits of every collision volume you want this strand to bump against. "
                     "e.g. 63 (= 1+2+4+8+16+32) collides with volumes in groups 1 through 6. "
                     "If 0 (and the .hair file's Hair Flags are 0), this strand collides "
                     "with nothing. The file's Hair Flags are added to this on export",
        default=1, min=0,
    )
    bones: CollectionProperty(type=GltfMiloHairBoneItem)


HAIR_PHYSICS_KEYS = ('simulate', 'stiffness', 'torsion', 'inertia', 'gravity', 'weight',
                     'friction', 'min_slack', 'max_slack')


class GltfMiloHairFile(bpy.types.PropertyGroup):
    """One CharHair (.hair) file: its own strands and physics settings. An armature can
    export several (e.g. one for the hair, one for a coat tail)."""
    name: StringProperty(
        name="File Name",
        description="Exported as <name>.hair. Leave empty to use the milo's own name "
                     "(what a single .hair was always called)",
        default="")
    export: BoolProperty(
        name="Export",
        description="Include this .hair file in the export",
        default=True)
    hair_flags: IntProperty(
        name="Hair Flags",
        description="A collision-group bitmask applied to every strand in this .hair "
                     "file: it's OR-ed into each strand's own Hookup Flags when exported. "
                     "A strand collides with a CharCollide volume when the result shares a "
                     "bit with the volume's 'Collision Group Flags' - e.g. 63 (= 1+2+4+8+16"
                     "+32) collides with groups 1 to 6. 0 leaves the strands' own flags as "
                     "they are",
        default=0, min=0)
    simulate: BoolProperty(
        name="Simulate Physics?",
        description="CharHair.simulate - run the hair/cloth physics simulation",
        default=True,
    )
    stiffness: FloatProperty(name="Stiffness", description="CharHair.stiffness - stiffness of each strand", default=0.1)
    torsion: FloatProperty(name="Torsion", description="CharHair.torsion - rotational stiffness of each strand", default=0.1)
    inertia: FloatProperty(name="Inertia", description="CharHair.inertia - inertia of the hair, zero means none", default=0.65)
    gravity: FloatProperty(name="Gravity", description="CharHair.gravity - gravity of the hair, one is normal", default=1.0)
    weight: FloatProperty(name="Weight", description="CharHair.weight - weight of the hair, one is normal", default=0.5)
    friction: FloatProperty(name="Friction", description="CharHair.friction - hair friction against each other", default=0.0)
    min_slack: FloatProperty(name="Min Slack", description="CharHair.minSlack - if using sides, how far in it could go", default=0.0)
    max_slack: FloatProperty(name="Max Slack", description="CharHair.maxSlack - if using sides, how far out it could go", default=0.0)
    strands: CollectionProperty(type=GltfMiloHairStrand)
    active_strand_index: IntProperty(default=0)


class GltfMiloHairSettings(bpy.types.PropertyGroup):
    """Armature-level hair setup: the list of .hair files this armature exports. The
    physics values and `strands` here are the single-file layout from before multiple
    .hair files; they're still exported as-is until moved into a file (Add Hair File)."""
    enabled: BoolProperty(
        name="Export CharHair (.hair) for this Armature",
        description="When on (and 'Export Hair Physics' is enabled in the exporter), "
                     "embeds the .hair files listed below",
        default=False,
    )
    files: CollectionProperty(type=GltfMiloHairFile)
    active_file_index: IntProperty(default=0)

    # pre-multi-file layout (one .hair per armature)
    simulate: BoolProperty(
        name="Simulate Physics?",
        description="CharHair.simulate - run the hair/cloth physics simulation",
        default=True,
    )
    stiffness: FloatProperty(name="Stiffness", description="CharHair.stiffness - stiffness of each strand", default=0.1)
    torsion: FloatProperty(name="Torsion", description="CharHair.torsion - rotational stiffness of each strand", default=0.1)
    inertia: FloatProperty(name="Inertia", description="CharHair.inertia - inertia of the hair, zero means none", default=0.65)
    gravity: FloatProperty(name="Gravity", description="CharHair.gravity - gravity of the hair, one is normal", default=1.0)
    weight: FloatProperty(name="Weight", description="CharHair.weight - weight of the hair, one is normal", default=0.5)
    friction: FloatProperty(name="Friction", description="CharHair.friction - hair friction against each other", default=0.0)
    min_slack: FloatProperty(name="Min Slack", description="CharHair.minSlack - if using sides, how far in it could go", default=0.0)
    max_slack: FloatProperty(name="Max Slack", description="CharHair.maxSlack - if using sides, how far out it could go", default=0.0)
    strands: CollectionProperty(type=GltfMiloHairStrand)
    active_strand_index: IntProperty(default=0)


def hair_file_label(hair_file, index):
    """How a hair file is shown in the UI: its export name, or the milo-name default."""
    if hair_file.name.strip():
        return f"{hair_file.name.strip()}.hair"
    return "<milo name>.hair" if index == 0 else f"<milo name>_{index + 1}.hair"


def _active_hair_file(hair):
    if 0 <= hair.active_file_index < len(hair.files):
        return hair.files[hair.active_file_index]
    return None


def _new_hair_file(hair):
    """Adds a hair file. The first one takes over a pre-multi-file setup (its strands
    and physics values), so nothing authored before is lost."""
    first = len(hair.files) == 0
    f = hair.files.add()
    if first:
        f.name = ""
        if len(hair.strands):
            for key in HAIR_PHYSICS_KEYS:
                setattr(f, key, getattr(hair, key))
            for old in hair.strands:
                st = f.strands.add()
                st.name, st.angle, st.hookup_flags = old.name, old.angle, old.hookup_flags
                for b in old.bones:
                    st.bones.add().name = b.name
            hair.strands.clear()
            hair.active_strand_index = 0
    else:
        f.name = f"hair_{len(hair.files)}"
    hair.active_file_index = len(hair.files) - 1
    return f


def _selected_bone_names(context, armature_obj):
    """Returns the set of selected bone names, working across Blender modes. As of
    Blender 5.0 the `.select` attribute was removed from Bone (the object/pose-mode
    rest datablock), so iterating `armature_obj.data.bones` and reading `b.select`
    raises AttributeError. The mode-appropriate context selection lists are the
    supported way to read selection:
      - Pose mode:   context.selected_pose_bones (each has a .name)
      - Edit mode:   context.selected_bones / context.selected_editable_bones
      - Object mode: nothing is "selected" at the bone level; fall back to any pose
                     bones flagged, else empty.
    We collect just the NAMES here (never holding bone pointers across a mode switch,
    per Blender's own guidance) and resolve them against data.bones afterwards for the
    parent/child chain walk."""
    names = set()

    # Prefer whichever context list is populated for the current mode.
    for attr in ("selected_pose_bones", "selected_bones", "selected_editable_bones"):
        seq = getattr(context, attr, None)
        if seq:
            for b in seq:
                # Only keep bones that belong to THIS armature (context lists can span
                # multiple selected armatures).
                name = getattr(b, "name", None)
                if name and name in armature_obj.data.bones:
                    names.add(name)
            if names:
                return names

    return names


def _ordered_bones_from_selection(context, armature_obj):
    """Given an armature with some bones selected (in pose or edit mode), returns the
    selected bones (as data.bones entries) ordered root-first along their parent chain.
    Raises ValueError if the selection isn't a single connected chain (a strand must be
    one linear chain - the engine walks TransChildren().front() from the root, i.e. a
    single path)."""
    selected_set = _selected_bone_names(context, armature_obj)
    if not selected_set:
        raise ValueError(
            "No bones selected. Enter Pose or Edit mode and select the bones of a "
            "single hair strand first."
        )

    bones = armature_obj.data.bones
    selected = [bones[name] for name in selected_set]

    roots = [b for b in selected if (b.parent is None or b.parent.name not in selected_set)]
    if len(roots) != 1:
        raise ValueError(
            f"Selection has {len(roots)} root bones - a strand must be a single "
            f"connected chain with exactly one root (a bone whose parent is unselected)."
        )

    ordered = []
    current = roots[0]
    while current is not None:
        ordered.append(current)
        sel_children = [c for c in current.children if c.name in selected_set]
        if len(sel_children) > 1:
            raise ValueError(
                f"Bone '{current.name}' has {len(sel_children)} selected children - "
                f"a strand must be a single linear chain, not a branching tree."
            )
        current = sel_children[0] if sel_children else None

    if len(ordered) != len(selected):
        raise ValueError(
            "Selected bones don't form one connected chain - some selected bones "
            "aren't part of the root's parent chain."
        )
    return ordered


class ARMATURE_OT_gltfmilo_create_hair_strand(bpy.types.Operator):
    """Create a hair strand from the currently selected armature bones. The bones must
    form a single connected chain (one root, no branching); they're recorded root-first
    so the exporter knows the physics bone order and parenting chain."""
    bl_idname = "armature.gltfmilo_create_hair_strand"
    bl_label = "Create Hair Strand from Selected Bones"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return obj is not None and obj.type == 'ARMATURE'

    def execute(self, context):
        armature_obj = context.object
        try:
            ordered = _ordered_bones_from_selection(context, armature_obj)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        hair = armature_obj.data.gltfmilo_hair
        hair_file = _active_hair_file(hair) or _new_hair_file(hair)
        strand = hair_file.strands.add()
        strand.name = f"Strand {len(hair_file.strands)}"
        for bone in ordered:
            item = strand.bones.add()
            item.name = bone.name
        hair_file.active_strand_index = len(hair_file.strands) - 1

        used = {b.name: hair_file_label(f, i) for i, f in enumerate(hair.files)
                for st in f.strands if st != strand for b in st.bones}
        clash = [b.name for b in ordered if b.name in used]
        msg = (f"Added '{strand.name}' to {hair_file_label(hair_file, hair.active_file_index)} "
               f"from {len(ordered)} bone(s): {' -> '.join(b.name for b in ordered)}")
        if clash:
            self.report({'WARNING'}, msg + f". Already used by another strand: "
                                           f"{', '.join(clash)}")
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'}


class ARMATURE_OT_gltfmilo_remove_hair_strand(bpy.types.Operator):
    """Remove the selected hair strand."""
    bl_idname = "armature.gltfmilo_remove_hair_strand"
    bl_label = "Remove Hair Strand"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.object
        if obj is None or obj.type != 'ARMATURE':
            return False
        f = _active_hair_file(obj.data.gltfmilo_hair)
        return f is not None and len(f.strands) > 0

    def execute(self, context):
        f = _active_hair_file(context.object.data.gltfmilo_hair)
        idx = f.active_strand_index
        if 0 <= idx < len(f.strands):
            f.strands.remove(idx)
            f.active_strand_index = max(0, idx - 1)
        return {'FINISHED'}


class ARMATURE_OT_gltfmilo_add_hair_file(bpy.types.Operator):
    """Add a .hair file to this armature's hair setup. Strands created from selected bones
    go into the active file"""
    bl_idname = "armature.gltfmilo_add_hair_file"
    bl_label = "Add Hair File"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return obj is not None and obj.type == 'ARMATURE'

    def execute(self, context):
        hair = context.object.data.gltfmilo_hair
        had_legacy = len(hair.files) == 0 and len(hair.strands) > 0
        f = _new_hair_file(hair)
        if had_legacy:
            self.report({'INFO'}, f"Moved the existing {len(f.strands)} strand(s) into "
                                  f"{hair_file_label(f, 0)}")
        return {'FINISHED'}


class ARMATURE_OT_gltfmilo_remove_hair_file(bpy.types.Operator):
    """Remove the selected .hair file and its strands"""
    bl_idname = "armature.gltfmilo_remove_hair_file"
    bl_label = "Remove Hair File"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (obj is not None and obj.type == 'ARMATURE'
                and _active_hair_file(obj.data.gltfmilo_hair) is not None)

    def execute(self, context):
        hair = context.object.data.gltfmilo_hair
        idx = hair.active_file_index
        hair.files.remove(idx)
        hair.active_file_index = max(0, min(idx, len(hair.files) - 1))
        return {'FINISHED'}


class ARMATURE_OT_gltfmilo_select_hair_bones(bpy.types.Operator):
    """Select this .hair file's bones in Pose mode, to see which bones it drives"""
    bl_idname = "armature.gltfmilo_select_hair_bones"
    bl_label = "Select Bones"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (obj is not None and obj.type == 'ARMATURE' and obj.mode == 'POSE'
                and _active_hair_file(obj.data.gltfmilo_hair) is not None)

    def execute(self, context):
        obj = context.object
        f = _active_hair_file(obj.data.gltfmilo_hair)
        names = {b.name for st in f.strands for b in st.bones}
        for pb in obj.pose.bones:
            sel = pb.name in names
            for target in (pb, getattr(pb, 'bone', None)):
                if target is not None and hasattr(target, 'select'):
                    try:
                        target.select = sel
                    except (AttributeError, TypeError):
                        pass
        self.report({'INFO'}, f"Selected {len(names)} bone(s)")
        return {'FINISHED'}


class DATA_UL_gltfmilo_hair_files(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "export", text="")
        row.label(text=hair_file_label(item, index), icon='FILE')
        n_bones = sum(len(st.bones) for st in item.strands)
        row.label(text=f"{len(item.strands)} strand(s), {n_bones} bone(s)")


class DATA_UL_gltfmilo_hair_strands(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.label(text=item.name, icon='STRANDS')
        row.label(text=f"{len(item.bones)} bone(s)")


def _hair_bone_owners(hair):
    """{bone name: [(file label, strand name)]} across every .hair file of an armature."""
    owners = {}
    for i, f in enumerate(hair.files):
        for st in f.strands:
            for b in st.bones:
                owners.setdefault(b.name, []).append((hair_file_label(f, i), st.name))
    return owners


class DATA_PT_gltfmilo_hair(bpy.types.Panel):
    bl_label = "Rock Band Hair Setup"
    bl_idname = "DATA_PT_gltfmilo_hair"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "data"

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == 'ARMATURE'

    def draw(self, context):
        layout = self.layout
        arm = context.object
        hair = arm.data.gltfmilo_hair

        layout.prop(hair, "enabled")
        col = layout.column()
        col.enabled = hair.enabled
        col.label(text="Exported with Rock Band 3 and Dance Central 1 only", icon='INFO')

        if len(hair.files) == 0 and len(hair.strands):
            warn = col.box()
            warn.label(text=f"{len(hair.strands)} strand(s) from the single-file setup",
                       icon='ERROR')
            warn.label(text="They still export as one .hair. Add Hair File moves them")
            warn.label(text="into the list below so more files can be added.")

        # --- .hair files ---
        col.label(text=".hair Files", icon='FILE')
        row = col.row()
        row.template_list("DATA_UL_gltfmilo_hair_files", "", hair, "files",
                          hair, "active_file_index", rows=3)
        side = row.column(align=True)
        side.operator("armature.gltfmilo_add_hair_file", icon='ADD', text="")
        side.operator("armature.gltfmilo_remove_hair_file", icon='REMOVE', text="")

        hair_file = _active_hair_file(hair)
        if hair_file is None:
            col.operator("armature.gltfmilo_create_hair_strand", icon='ADD')
            col.label(text="Creating a strand also creates the first .hair file")
            return

        box = col.box()
        box.prop(hair_file, "name")
        box.prop(hair_file, "hair_flags")

        # --- strands of the active file ---
        col.operator("armature.gltfmilo_create_hair_strand", icon='ADD')
        row = col.row()
        row.template_list("DATA_UL_gltfmilo_hair_strands", "", hair_file, "strands",
                          hair_file, "active_strand_index", rows=3)
        side = row.column(align=True)
        side.operator("armature.gltfmilo_remove_hair_strand", icon='REMOVE', text="")

        if 0 <= hair_file.active_strand_index < len(hair_file.strands):
            strand = hair_file.strands[hair_file.active_strand_index]
            box = col.box()
            box.prop(strand, "name")
            box.prop(strand, "angle")
            box.prop(strand, "hookup_flags")
            if hair_file.hair_flags:
                box.label(text=f"Exported hookup flags: "
                               f"{strand.hookup_flags | hair_file.hair_flags} "
                               f"(with the file's Hair Flags)", icon='INFO')

        # --- every bone this .hair file drives, read live from its strands ---
        owners = _hair_bone_owners(hair)
        idx = hair.active_file_index
        bones_box = col.box()
        head = bones_box.row()
        head.label(text=f"Bones in {hair_file_label(hair_file, idx)} (root -> tip)",
                   icon='BONE_DATA')
        head.operator("armature.gltfmilo_select_hair_bones", text="", icon='RESTRICT_SELECT_OFF')
        if not hair_file.strands:
            bones_box.label(text="No strands yet - select a bone chain and click Create")
        for si, st in enumerate(hair_file.strands):
            active = si == hair_file.active_strand_index
            bones_box.label(text=st.name, icon='STRANDS' if not active else 'RIGHTARROW')
            sub = bones_box.column(align=True)
            for b in st.bones:
                missing = b.name not in arm.data.bones
                shared = len(owners.get(b.name, ())) > 1
                r = sub.row()
                r.alert = missing or shared
                note = "  (not in this armature)" if missing else \
                    ("  (also in another strand)" if shared else "")
                r.label(text=f"    {b.name}{note}",
                        icon='ERROR' if (missing or shared) else 'BONE_DATA')

        # --- physics, per file ---
        col.separator()
        box = col.box()
        box.label(text=f"Physics Settings ({hair_file_label(hair_file, idx)})", icon='PHYSICS')
        for key in HAIR_PHYSICS_KEYS:
            box.prop(hair_file, key)
        box.label(text="Wind: world.wind (fixed)", icon='FORCE_WIND')


def _on_milo_type_update(self, context):
    """When the user switches export Type, set sensible per-type defaults for the
    armature/hair toggles so they don't have to remember to tick them. Instruments
    need their bone rig embedded (that's what makes a guitar load and hold correctly),
    so armature export defaults ON for them; hair physics is enabled by default too so
    it can be experimented with on instruments. Switching away from instrument doesn't
    force anything back off - the user stays in control after the initial nudge."""
    if self.milo_type == 'instrument':
        self.export_armature = True
        self.export_hair = True


def _milo_icon_id(key):
    """Look up a loaded custom icon's id by key, falling back to 0 (no icon) if the
    icon wasn't found/loaded - e.g. running before register() or if a source image is
    missing from the icons/ folder."""
    pcoll = _preview_collections.get("main")
    if pcoll is not None and key in pcoll:
        return pcoll[key].icon_id
    return 0


def _milo_platform_items(self, context):
    """Dynamic EnumProperty items for Platform, with per-console icons. Built as a
    function (rather than a static tuple) because the custom icon ids from
    bpy.utils.previews are only known once register() has loaded them - see
    _milo_icon_id. String literals below are safe to return fresh each call (Blender's
    known dynamic-enum gotcha is about NOT fabricating new strings per call; these are
    constants baked into the function, so their identity is stable)."""
    return (
        ('xbox360', "Xbox 360", "Export for Xbox 360", _milo_icon_id('XBOX360'), 0),
        ('ps3', "PS3", "Export for PlayStation 3 (different vertex packing, no texture "
         "byte-swap, and BC1 normal maps - otherwise identical to Xbox)",
         _milo_icon_id('PS3'), 1),
    )


def _tbrb_vertex_format(platform):
    """vertex_format for collect_mesh_entries on the TBRB export paths, chosen per console
    so the two consoles stay separate.

    Xbox 360 -> 'uncompressed'. TBRB writes the plain revision-34 vertex
    (write_tbrb_rnd_mesh), whose bone indices pair with the weights in natural order.
    The default 'compressed' setting applied the RB3 packed-vertex rule of REVERSING the
    four bone indices on Xbox, so every weight drove the wrong bone (spiky, torn meshes
    in-game). Confirmed by byte-diffing an Xbox TBRB export against the working PS3 one:
    the bone indices were the only difference, stored back to front.

    PS3 -> 'compressed', i.e. exactly what this path passed before the fix. PS3 was
    already correct (natural index order) and is in-game verified, so its output is
    left byte-for-byte unchanged."""
    return 'uncompressed' if platform == 'xbox360' else 'compressed'


def _milo_game_items(self, context):
    """Dynamic EnumProperty items for Game, with per-game icons (see
    _milo_platform_items for why this is a function). Dance Central 3 has no icon
    supplied yet, so it falls back to Blender's default blank enum icon (icon id 0)."""
    return (
        ('rb3', "Rock Band 3", "Currently the most thoroughly tested path",
         _milo_icon_id('RB3'), 0),
        ('dc1', "Dance Central 1", "EXPERIMENTAL. DC1 uses byte-identical format "
         "revisions to RB3 (DirectoryMeta 28 / Mesh 38 / Mat 68 / Tex 11 / "
         "CharCollide 7), so the same asset writers are used. Xbox 360 only. "
         "Everything is written flat into the milo root - the game resolves objects "
         "by name (ObjectDir::FindObject checks its own entries before recursing into "
         "subdirectories), so the subdirectory layout real DC1 files use is a "
         "load-time sharing optimisation rather than a requirement",
         _milo_icon_id('DC1'), 1),
        ('dc3', "Dance Central 3", "EXPERIMENTAL. Same asset writers as DC1/RB3, but the "
         "container's DirectoryMeta is written at revision 32 (with the extra rev-32 "
         "header byte) so it is revision-consistent with a DC3 CharClipSet. Use a DC3 "
         "donor to copy that game's win/intro animation clips - injecting them into a "
         "rev-28 (DC1) container instead makes DC3 misread the clips and crash. Xbox 360 "
         "only", _milo_icon_id('DC3'), 2),
        ('rb2', "Rock Band 2", "EXPERIMENTAL, PS3 only. Meshes + Trans bones. RB2 uses its "
         "own revision set (DirectoryMeta 25 / ObjectDir 20 / Character 12 / Mesh 34), "
         "all byte-verified against a retail PS3 milo. Mesh 34 is the uncompressed "
         "80-byte-vertex format - the same one TBRB uses - so skinning data is written "
         "as plain floats with no packing. Materials are written at RB2's own revision "
         "47, which is NOT interchangeable with any other game's",
         _milo_icon_id('RB2'), 3),
        ('tbrb', "The Beatles: Rock Band", "Not yet implemented", _milo_icon_id('TBRB'), 4),
        ('gh2', "Guitar Hero 2", "EXPERIMENTAL, Xbox 360 only. Rigged meshes + Trans "
         "bones. GH2 is the odd one out in this addon: its object body is "
         "LITTLE-ENDIAN (every other supported game is big-endian) and it uses its own "
         "older revision set (DirectoryMeta 25 / ObjectDir 17 / Character 10 / Mesh 28), "
         "all byte-verified against a retail Xbox 360 milo. Mesh 28 stores plain float32 "
         "vertices with a FOUR-bone palette per mesh, so meshes are automatically split "
         "to fit that limit on export. Characters need a donor GH2 milo for the "
         "character directory body; instruments (Type=Instrument) are built entirely "
         "from the scene with no donor",
         _milo_icon_id('GH2'), 5),
    )


class EXPORT_OT_milo_scene(bpy.types.Operator, ExportHelper):
    """Export the current scene to a Milo (.milo) file"""
    bl_idname = "export_scene.milo"
    bl_label = "Export Milo Scene"
    bl_options = {'PRESET'}

    filename_ext = ".milo_xbox"
    filter_glob: StringProperty(
        default="*.milo_xbox;*.milo_ps3;*.milo",
        options={'HIDDEN'},
    )

    platform: EnumProperty(
        name="Platform",
        description="Target console for the exported Milo file",
        items=_milo_platform_items,
        default=0,
    )

    game: EnumProperty(
        name="Game",
        description="Target game / revision set",
        items=_milo_game_items,
        default=0,
    )

    donor_mode: EnumProperty(
        name="Donor Mode",
        description="What to do with the donor milo",
        items=(
            ('inject_meshes', "Inject Meshes Into Donor",
             "Rebuild the DONOR milo with its meshes replaced by the Blender meshes, "
             "leaving everything else byte-for-byte untouched (directory body, LOD lists, "
             "CharClipSet animations, materials, textures, bones, collision, hair). The "
             "output is the donor with new geometry - materials are NOT exported, so mesh "
             "material references should match the donor's existing material names"),
            ('charclipset', "Copy CharClipSet Only",
             "Build the milo from scratch as usual, but copy the CharClipSet (animation "
             "clip set) verbatim out of the donor as entry 0"),
        ),
        default='inject_meshes',
    )

    gh2_donor_mode: EnumProperty(
        name="GH2 Donor Mode",
        description="How the donor milo is used for a Guitar Hero 2 export",
        items=(
            ('reverse', "Reverse Donor (Build From Blender)",
             "Build the milo from the Blender scene - your bones, your meshes, your "
             "LOD groups - and borrow ONLY the special entries this addon can't author "
             "yet (the CharDriver, IK chains, eye/twist/servo bones, lipsync servo, "
             "outfit loader). Anything those specials reference is pulled across "
             "automatically, so nothing can dangle. This is the path toward a fully "
             "donor-free export: as more writers land, less gets borrowed"),
            ('inject', "Inject Into Donor (Swap Meshes Only)",
             "Rebuild the DONOR milo with its geometry replaced by yours, leaving "
             "everything else byte-for-byte untouched. The most conservative option - "
             "the output is that character with your meshes - and the one already "
             "confirmed working in-game"),
        ),
        default='reverse',
    )

    gh2_omit_groups: BoolProperty(
        name="Omit LOD Groups (Test)",
        description="EXPERIMENT. Skip writing the lod0.grp / lod1.grp / shadow Group "
                     "entries entirely, to find out whether GH2 actually needs them. "
                     "Leaves the directory body naming groups that don't exist, which "
                     "is normally the exact dangling-reference crash this exporter "
                     "guards against - so the reference checks are told to expect "
                     "these specific names to be missing rather than being disabled. "
                     "Off by default; turn it on only for a deliberate test",
        default=False,
    )

    donor_milo: StringProperty(
        name="Donor Milo",
        description="Path to a real donor milo. For Dance Central (DC1/DC3) this supplies "
                     "the CharClipSet or is rebuilt with your meshes; for Guitar Hero 2 it "
                     "supplies the BandCharacter directory body, which holds character "
                     "behaviour config that cannot be derived from a Blender scene and so "
                     "is REQUIRED for GH2. Path to a real DC1 or DC3 character "
                     "milo to use as the donor. What gets taken from it depends on Donor "
                     "Mode above (DC3 supports CharClipSet copy only). The CharClipSet "
                     "extractor auto-detects the donor's revision (DC1 = 28, DC3 = 32). "
                     "Leave empty to export a fresh milo with no donor data",
        subtype='FILE_PATH',
        default="",
    )

    milo_type: EnumProperty(
        name="Type",
        description="Intended use of the exported Milo directory",
        items=(
            ('character', "Character", "Implemented, but not yet verified against a real "
             "reference file the way the static mesh path was - test carefully"),
            ('venue', "Venue", "Not yet implemented (needs RndGroup support)"),
            ('instrument', "Instrument", "For guitars/basses/etc. Uses the "
             "colorpalettes.milo shared subdir (not the character skeleton). The engine "
             "also expects the instrument's animation bone rig (bone_target_*, "
             "bone_pos_string*, spot_neck_fret*, etc.) to be present - export those from "
             "your guitar armature. Selecting this auto-enables armature + hair export"),
            ('custom_song_asset', "Custom Song Asset",
             "The Beatles: Rock Band ONLY. Instead of building a milo, export each mesh/"
             "material/texture as a LOOSE standalone .mesh, .mat and .tex file into the "
             "chosen folder. TBRB custom songs can load these from an 'extras' folder and "
             "wire them into the world at runtime via song.dta scripting (set_trans_parent, "
             "add_object, set diffuse_tex...). Use the per-object 'Milo Object > Trans "
             "Parent' setting to bake a bone parent into the .mesh so it rides an existing "
             "in-game object without a set_trans_parent call. No container, no LOD groups, "
             "no subdirectory references - just the raw assets"),
            ('other', "Other", "Plain RndDir - the most thoroughly validated path"),
        ),
        default='other',
        update=_on_milo_type_update,
    )

    instrument_type: EnumProperty(
        name="Instrument",
        description="Which instrument this milo is, for Type=Instrument. This selects the "
                     "OutfitConfig (.cfg) name the game looks up when you select the item - "
                     "it MUST match or the customize/color panel hard-crashes on select. "
                     "Confirmed from the RB3 decomp (GetConfigNameFromAssetType) and by "
                     "byte-diffing real vanilla instruments: guitar->guitar.cfg, "
                     "bass->bass.cfg, drum->drum.cfg, mic->mic.cfg, keyboard->keyboard.cfg",
        items=(
            ('guitar', "Guitar", "Emits guitar.cfg"),
            ('bass', "Bass", "Emits bass.cfg"),
            ('drum', "Drums", "Emits drum.cfg"),
            ('mic', "Microphone", "Emits mic.cfg"),
            ('keyboard', "Keyboard", "Emits keyboard.cfg"),
        ),
        default='guitar',
    )

    tbrb_target: EnumProperty(
        name="TBRB Milo",
        description="The Beatles: Rock Band splits a character across THREE milos - a "
                     "skeleton milo (bones + collision), a base head/hands milo, and an "
                     "outfit+hair milo. This picks which one to export",
        items=(
            ('skeleton', "Skeleton (bones + collision)",
             "Export <beatle>_skeleton.milo - the Trans bone hierarchy taken from the export "
             "armature plus any CharCollide (.coll) volumes. This is the piece the original "
             "glTFMilo CLI never exported. IMPLEMENTED and byte-verified against a real PS3 "
             "george_skeleton"),
            ('meshes', "Meshes (head+hands / outfit)",
             "Export the mesh milo: meshes + materials + textures, written flat with no LOD "
             "groups. Meshes are written at revision 33 (glTFMilo's target, confirmed working "
             "in-game) rather than retail's 36 - Harmonix loaders read older mesh revisions, "
             "and rev 33 stores tangents as plain floats so the RB3 flat-normal-map bug "
             "cannot occur. Export the skeleton milo separately and install both"),
        ),
        default='skeleton',
    )

    tbrb_beatle: EnumProperty(
        name="Beatle",
        description="Which Beatle this skeleton is for. This ONLY sets the output file name "
                     "(<beatle>_skeleton) - the skeleton content comes from your export "
                     "armature regardless. Pick 'Custom' to keep whatever name you typed",
        items=(
            ('george', "George", "Output george_skeleton"),
            ('john', "John", "Output john_skeleton"),
            ('paul', "Paul", "Output paul_skeleton"),
            ('ringo', "Ringo", "Output ringo_skeleton"),
            ('custom', "Custom (keep typed name)",
             "Use the filename you typed in the dialog instead of forcing <beatle>_skeleton"),
        ),
        default='george',
    )

    rb2_bone_export: EnumProperty(
        name="RB2 Bones",
        description="Which armature bones become Trans entries in the RB2 milo",
        items=(
            ('all', "All bones (self-contained)",
             "Write every bone on the armature. The milo then carries the complete "
             "skeleton its own meshes skin against, with no external dependency - which "
             "is what you want for a first load test, because nothing can go wrong by "
             "referencing a bone that turns out not to exist"),
            ('custom', "Custom bones only",
             "Skip bones whose names match the shared Harmonix base skeleton and emit "
             "only custom ones, relying on a resource milo to supply the rest. Smaller, "
             "but it only works if the subdir below actually provides those bones - the "
             "retail RB2 clothing milo does exactly this"),
        ),
        default='all',
    )

    rb2_subdir_milo: StringProperty(
        name="RB2 Resource Milo",
        description="Optional subdirectory path written into the RB2 ObjectDir, e.g. "
                    "'blankhoodie/blankhoodie_resource.milo'. Retail clothing milos carry "
                    "one of these to pull in the shared skeleton. Leave blank for a "
                    "self-contained milo that needs no external reference",
        default="",
    )

    rb2_outfit_slot: EnumProperty(
        name="RB2 Outfit Slot",
        description="Character-creator slot this RB2 character milo is meant for. The slot "
                    "decides how the item name (= file name = root name = parent name of "
                    "every mesh and top-level bone) is formed, because RB2's prefab file "
                    "cache treats torso/legs/feet names containing '_' as a two-file "
                    "<base>_<variant>.milo + <base>/<base>_resource.milo outfit",
        items=(
            ('torso', "Torso (full body)",
             "Single self-contained milo for char/<gender>/outfits/torso/gen/. The name is "
             "lowercased, a trailing '_resource' is dropped and any remaining underscores "
             "are removed (maxpayne_resource -> maxpayne). This is the setup that loads "
             "a full custom character from the torso slot with every other slot 'none'"),
            ('legs', "Legs",
             "Same naming rule as Torso (legs is also subject to the '_' resource rule)"),
            ('feet', "Feet",
             "Same naming rule as Torso (feet is also subject to the '_' resource rule)"),
            ('other', "Hair / hat / other",
             "Keep the file name as typed. Hair, hats and the other slots are loaded as a "
             "single milo regardless of underscores"),
        ),
        default='torso',
    )

    rb2_force_mat_defaults: BoolProperty(
        name="Force RB2 Material Defaults",
        description="Write the render-tuning material fields with the values observed in "
                    "a retail RB2 material instead of the Blender UI's defaults. The UI "
                    "was authored against RB3's much newer shader model, and those "
                    "defaults are already known to render a TBRB character solid black; "
                    "RB2's shader path is older still and has no verified custom material "
                    "yet. Blend, Z-mode, base color and all texture names still come from "
                    "the authored material either way - only lighting/specular tuning is "
                    "overridden. Turn this off to A/B test your own values",
        default=True,
    )

    tbrb_mesh_kind: EnumProperty(
        name="Mesh Milo Kind",
        description="Which kind of mesh milo to write. This sets the subdirectory references, "
                     "which differ: an outfit milo points at the base head/hands milo plus a "
                     "shared outfit milo (and inherits the skeleton through them), while a "
                     "head/hands milo points at the skeleton milo directly",
        items=(
            ('outfit', "Outfit", "References base head/hands milo + shared outfit milo"),
            ('headhands', "Head / Hands", "References the skeleton milo directly"),
        ),
        default='outfit',
    )

    tbrb_base_milo: StringProperty(
        name="Base Head/Hands Milo",
        description="Outfit only: relative path to the base head/hands milo this outfit sits "
                     "on. Retail cavern02 uses '../george_headhands_short.milo'. Leave empty "
                     "to default to '../george_headhands_long.milo'",
        default="../george_headhands_long.milo",
    )

    tbrb_share_milo: StringProperty(
        name="Shared Outfit Milo",
        description="Outfit only: relative path to the shared outfit milo. Retail cavern02 "
                     "uses '../../shared/outfit/cavern02_share.milo'. Leave empty to omit it",
        default="",
    )

    tbrb_test_hardcode_subdirs: BoolProperty(
        name="TEST: Missing Sub Directory Theory",
        description="Isolation test. When on, ignores the fields above and writes the EXACT "
                     "two subdirectories from the retail cavern02 outfit milo "
                     "(../george_headhands_short.milo and "
                     "../../shared/outfit/cavern02_share.milo). Lets you confirm whether the "
                     "missing/wrong subdirs were the crash without changing anything else",
        default=False,
    )

    tbrb_skeleton_milo: StringProperty(
        name="Skeleton Milo Name",
        description="Name of the companion skeleton milo this mesh milo references as its "
                     "subdirectory. Retail george_headhands_long points at "
                     "'george_skeleton.milo', and that reference is how the mesh milo's bone "
                     "names resolve at runtime. Leave empty to derive it from the Beatle "
                     "dropdown (<beatle>_skeleton.milo)",
        default="",
    )

    tbrb_armature: StringProperty(
        name="Skeleton Armature",
        description="Name of the armature object to build the skeleton from. Leave empty to "
                     "use the active object (or the scene's only armature). Set this when the "
                     "scene holds more than one rig - the exporter refuses to merge armatures, "
                     "because merging de-duplicates by bone name and lets a stale rig silently "
                     "shadow the live one",
        default="",
    )

    tbrb_standard_collisions: BoolProperty(
        name="Retail Head/Neck Collisions",
        description="Emit the four collision volumes the retail TBRB skeleton ships "
                     "(face.coll, forehead.coll, head.coll, neck.coll) as byte-exact copies "
                     "of george's, including their local transforms. Hair and cloth in the "
                     "outfit milo collide against these BY NAME, so a skeleton without them "
                     "is missing something the rest of the character expects. This is "
                     "separate from the per-bone Rock Band Collision Setup panel because TBRB puts "
                     "THREE volumes on bone_head.mesh, which the one-volume-per-bone UI "
                     "can't express. Turn off to use your own per-bone volumes instead",
        default=True,
    )

    tbrb_repair_degenerate_bones: BoolProperty(
        name="Repair Collapsed Driver Bones",
        description="When exporting a TBRB skeleton, detect non-deforming driver bones "
                     "(spot_*, *-crease, head_lookat) that imported collapsed onto the "
                     "armature origin and restore their rest transform from a reference "
                     "skeleton milo. Some retargeted GLB rigs stack these helper bones on one "
                     "identical wrong transform, which drags the face skin in-game (mouth/cheek "
                     "pull) and breaks the look-at. Only bones whose OWN world position is the "
                     "origin AND that the reference places off-origin are touched - bones you "
                     "moved on purpose are never overridden. Needs a Reference Skeleton Milo set",
        default=True,
    )

    tbrb_reference_skeleton_milo: StringProperty(
        name="Reference Skeleton Milo",
        description="Path to a pristine retail skeleton milo (e.g. the vanilla "
                     "george_skeleton.milo_ps3) used ONLY as the authoritative rest for "
                     "collapsed driver bones when 'Repair Collapsed Driver Bones' is on. The "
                     "mesh geometry, weights, and every bone you positioned still come from your "
                     "armature; this file just supplies correct positions for the origin-"
                     "collapsed helper bones. Leave empty to skip the repair",
        subtype='FILE_PATH',
        default="",
    )

    outfit_config: StringProperty(name="Outfit Config", subtype='FILE_PATH', default="")
    ignore_tex_size_limits: BoolProperty(
        name="Ignore Texture Size Limits",
        description="When off (default), textures are downscaled to fit within 512x512 "
                     "before export, matching the original CLI tool's behavior - this saves "
                     "space and console memory on real hardware. Turn this on to export "
                     "textures at up to 2048x2048 instead of 512x512 (2048 is a hard engine "
                     "limit, not a style choice - textures larger than that crash the game "
                     "regardless of platform, so this will still downscale anything bigger "
                     "than 2048x2048). Large textures near that ceiling can also take a "
                     "noticeably long time to compress during export.",
        default=False,
    )
    only_selected: BoolProperty(
        name="Selected Objects Only",
        description="Export only the currently selected mesh objects. If nothing is "
                     "selected, the whole scene is exported as usual",
        default=False,
    )
    bone_axis_correction: EnumProperty(
        name="Bone Axis Correction (experimental)",
        description="Rotates every bone's local frame by a fixed amount before computing "
                     "its skin offset. This is a debugging aid, not a real setting - if a "
                     "skinned mesh follows its bone correctly but is rotated by a clean "
                     "90/180 degrees, that points to a bone-local axis convention mismatch "
                     "rather than a position bug, and this lets you test corrections quickly "
                     "without re-rigging in Blender first. NOTE: reset to 'None' as the "
                     "default - the old -90 X default was tuned against the global Z-up/"
                     "Y-up conversion this version removes, so it no longer applies as a "
                     "starting point and needs to be re-tested from scratch if needed at all",
        items=(
            ('none', "None", ""),
            ('x90', "+90 X", ""),
            ('xneg90', "-90 X", ""),
            ('y90', "+90 Y", ""),
            ('yneg90', "-90 Y", ""),
            ('z90', "+90 Z", ""),
            ('zneg90', "-90 Z", ""),
        ),
        default='none',
    )
    offset_multiply_order: EnumProperty(
        name="Bone Offset Multiply Order (experimental)",
        description="The decompiled game engine's own SetBone() and glTFMilo's C# "
                     "implementation disagree on the multiply order for computing each "
                     "bone's skin offset matrix. 'Mesh First' (the default) matches the "
                     "decompiled engine; 'Bone First' matches glTFMilo's own CLI tool. "
                     "If skinned meshes deform incorrectly, try switching this alongside "
                     "the Bone Axis Correction above",
        items=(
            ('mesh_first', "Mesh First (engine order)", ""),
            ('bone_first', "Bone First (glTFMilo order)", ""),
        ),
        default='mesh_first',
    )
    export_armature: BoolProperty(
        name="Export Character Armature (Experimental)",
        description="Writes every armature bone as a real top-level Trans entry in the "
                     "milo, instead of relying purely on RB3's external shared-armature "
                     "system. Debugging aid for testing whether custom characters need "
                     "their own embedded skeleton. Only applies to Type=Character",
        default=False,
    )
    stock_rest_offsets: BoolProperty(
        name="Bind Offsets To Stock Rest (Experimental)",
        description="Compute each mesh's bone offset matrices against a pristine "
                     "reference copy of the base RB3 skeleton, instead of the deform "
                     "armature you actually rigged to. RB3 always skins against the "
                     "fixed shared skeleton, so if you moved or rotated bones to fit "
                     "your character's proportions, offsets taken from your edited rig "
                     "make the mesh deform wildly in-game. This keeps the REST pose "
                     "correct no matter how you edited the rig; the tradeoff is mild "
                     "animation drift (bones pivot about their stock positions), like "
                     "the GHWT Definitive Edition mod. Leave OFF if every bone is still "
                     "at its stock rest - it makes no difference then. Type=Character only",
        default=False,
    )
    reference_armature: StringProperty(
        name="Stock Reference Armature",
        description="Name of the pristine, UNEDITED base-skeleton armature to read stock "
                     "bone rest transforms from (for 'Bind Offsets To Stock Rest'). Keep "
                     "it at the same world transform as your deform rig. Leave blank to "
                     "auto-detect: an armature named like a reference "
                     "('stock'/'reference'/'_ref'), or the one armature in the scene that "
                     "deforms no mesh",
        default="",
    )
    hide_head: BoolProperty(
        name="Hide Head? (Experimental)",
        description="Embeds a CharMeshHide asset in the milo with its top-level "
                     "HIDE_HEAD flag set (the same field MiloEditor's own 'Hide Head' "
                     "checkbox edits) and an empty hides list. UNTESTED IN RB3: "
                     "searching the RB3 Wii decompilation (DarkRTA/rb3) turns up no "
                     "code anywhere that reads this flag - only RB4, a different "
                     "engine, is known to use head-hiding accessories. This option "
                     "exists to test on real hardware/Xenia whether RB3 secretly "
                     "honors it after all, or whether it's a vestigial field from "
                     "shared Milo tooling that RB3 never consumes. Only applies to "
                     "Type=Character",
        default=False,
    )
    export_hair: BoolProperty(
        name="Export Hair Physics (.hair) (Experimental)",
        description="Embeds the CharHair (.hair) files of every armature that has "
                     "'Export CharHair' enabled in its Rock Band Hair Setup (in the "
                     "armature Data properties). Rock Band 3 and Dance Central 1 only: "
                     "the .hair writer is revision 11, which is what those two games use; "
                     "other games' .hair revisions haven't been checked. Format is "
                     "confirmed against MiloLib and the RB3 decomp. Applies to "
                     "Type=Character and Instrument",
        default=False,
    )
    export_tangents: BoolProperty(
        name="Export Vertex Tangents",
        description="Writes real per-vertex tangents instead of zeros. Normal maps need a "
                     "tangent basis (TBN); with zero tangents the basis is degenerate and "
                     "the normal map collapses back to the geometric normal, so surfaces "
                     "render FLAT - which is why normal maps appeared to do nothing while "
                     "specular maps (which don't need tangents) worked fine. The engine will "
                     "NOT generate tangents itself at RB3's mesh revision (38): the "
                     "decompiled engine only auto-generates them for revision < 30, so they "
                     "must be supplied in the file. Confirmed working in-game on Xbox 360 "
                     "(fabric wrinkles reappear). Leave ON; turn off only to A/B compare "
                     "against the old flat output. Also adds the tangent to the vertex dedup "
                     "key, which can raise the vertex count slightly at UV seams. PS3 NOTE: "
                     "the PS3 tangent format (11-11-10) has no W, so per-vertex handedness "
                     "isn't stored there - detail may invert on mirrored UV islands",
        default=True,
    )
    tbrb_force_mat_defaults: BoolProperty(
        name="Force TBRB Material Defaults (testing)",
        description="TBRB only. The Blender material UI defaults were authored for Rock "
                     "Band 3; several of those values render a TBRB character solid black "
                     "even though the .mat file is structurally correct. When ON, the "
                     "render-affecting material fields (cull, specular power, point lights, "
                     "color adjust, rim lighting, secondary specular) are overridden on "
                     "export with byte-verified known-good TBRB values, so you can confirm "
                     "the material writer itself works without hand-syncing every field in "
                     "the UI. Texture names, base color, blend mode and z-mode still come "
                     "from your material. This is a temporary testing switch - once the UI "
                     "exposes proper TBRB material values it can be turned off. Has no "
                     "effect on non-TBRB exports",
        default=True,
    )
    dc1_generate_mipmaps: BoolProperty(
        name="Generate Mipmaps (DC1)",
        description="Writes a full mip chain (down to a 16px smaller dimension, matching "
                     "every real DC1 texture - confirmed by byte-parsing retail emilia01) "
                     "for every texture instead of a single base level. Dance Central 1 "
                     "requires this for ATI2/BC5 normal "
                     "maps: a vanilla DC1 normal map ships a mip chain, and DC1 renders a "
                     "mip-less ATI2/DXN surface BLACK - the exact 'character turns black when "
                     "a normal map is present' bug. RB3 renders single-level ATI2 normal maps "
                     "fine, and DXT1/DXT5 (diffuse/spec) render mip-less on both, so this is "
                     "DC1-specific. Leave ON for DC1; turn OFF only to A/B confirm that the "
                     "mip chain is what fixes the black rendering. Has no effect for RB3",
        default=True,
    )
    dc3_force_mat_defaults: BoolProperty(
        name="Force DC3 Material Defaults",
        description="Dance Central 3 only. DC3 uses its own rev-70 material format (a "
                     "RndMat/BaseMaterial/MetaMaterial hierarchy) rather than the flat rev-68 "
                     "material RB3 and DC1 share - this is why a custom character with a normal "
                     "map renders solid black on DC3 even though the same export works on DC1. "
                     "The dedicated DC3 material writer fixes the format; this switch additionally "
                     "snaps the two render-affecting fields whose RB3 UI defaults are inverted "
                     "relative to DC3 (Pre-Lit and Use Environment) to the values every retail "
                     "Emilia material uses (prelit OFF, use-environment ON). Texture names, base "
                     "color, blend, z-mode, specular, rim and the MetaMaterial name still come "
                     "from your material. Leave ON unless you are deliberately hand-authoring "
                     "these bits. Has no effect on non-DC3 exports",
        default=True,
    )
    custom_song_texture_format: EnumProperty(
        name="Texture Format",
        description="TBRB Custom Song Asset only. Which loose file format textures are "
                     "written in",
        items=(
            ('tex', "Compiled .tex", "Write the compiled RndTex binary format directly, "
             "same as every other export path - the loose file is a ready-to-load .tex"),
            ('png', "Source .png", "Write a plain, uncompressed .png of the (resized) "
             "image instead of a compiled .tex. Matches the custom-song compiler's "
             "expected input: it takes loose .png source files and does its own PNG -> "
             ".tex conversion when it packages the song, so this skips this exporter's "
             "own DXT/BCn compression and just hands over the source image. Materials "
             "still reference the texture by its eventual '.tex' name, since that's what "
             "the finished, compiled asset the compiler produces will be called"),
        ),
        default='png',
    )
    custom_song_mat_revision: EnumProperty(
        name="Material Revision",
        description="TBRB Custom Song Asset only. Which RndMat revision loose .mat files "
                     "are written at",
        items=(
            ('rev28', "Revision 28 (proven for custom songs)",
             "Older, simpler material format - diffuse/normal/specular map support only, "
             "no rim lighting/environment map/refraction. Byte-verified against a real "
             "reference material confirmed to load correctly through the custom-song "
             "'extras' folder pipeline. Recommended until revision 55 is confirmed working "
             "through that same pipeline"),
            ('rev55', "Revision 55 (matches vanilla game data)",
             "The same material format every other TBRB export path in this plugin uses, "
             "and byte-verified field-for-field against a real vanilla PS3 instrument "
             "material dumped from inside an actual retail milo - but NOT yet confirmed to "
             "load through the loose custom-song 'extras' folder pipeline itself. Supports "
             "rim lighting, environment map and refraction on top of diffuse/normal/"
             "specular"),
        ),
        default='rev28',
    )
    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        box = layout.box()
        box.label(text="Target", icon='CONSOLE')
        box.prop(self, "platform")
        box.prop(self, "game")
        box.prop(self, "milo_type")
        if self.milo_type == 'instrument' and self.game != 'gh2':
            box.prop(self, "instrument_type")
        if self.milo_type == 'custom_song_asset':
            if self.game != 'tbrb':
                box.label(text="Custom Song Asset is TBRB-only - set Game to TBRB.",
                          icon='ERROR')
            else:
                sub = box.box()
                sub.label(text="Loose asset export (no milo)", icon='FILE_BLANK')
                sub.label(text="Writes .mesh/.mat/.tex into the chosen folder for the",
                          icon='INFO')
                sub.label(text="custom-song 'extras' + song.dta workflow.")
                sub.label(text="Set per-mesh parent in Object Properties > Milo Object.",
                          icon='INFO')
                sub.prop(self, "custom_song_mat_revision")
                if self.custom_song_mat_revision == 'rev28':
                    sub.label(text="Materials written at rev 28 - diffuse/normal/specular",
                              icon='INFO')
                    sub.label(text="map only, matches a confirmed-working reference file.")
                else:
                    sub.label(text="Materials written at rev 55 - matches vanilla game",
                              icon='INFO')
                    sub.label(text="data, but unconfirmed through this loose-file pipeline.")
                sub.prop(self, "custom_song_texture_format")
                if self.custom_song_texture_format == 'png':
                    sub.label(text="Textures written as loose .png source files - the",
                              icon='INFO')
                    sub.label(text="song compiler converts these to .tex at package time.")
                else:
                    sub.label(text="Textures written as compiled .tex (default, matches",
                              icon='INFO')
                    sub.label(text="every other export path).")
        if self.game == 'gh2':
            sub = box.box()
            sub.label(text="Guitar Hero 2 (experimental)", icon='ARMATURE_DATA')
            if self.platform != 'xbox360':
                sub.label(text="GH2 is Xbox 360 only - set Platform to Xbox 360.",
                          icon='ERROR')
            if self.milo_type == 'instrument':
                sub.label(text="Instrument: built from the scene, no donor needed.",
                          icon='INFO')
                sub.label(text="Writes bones, meshes, materials, textures and the")
                sub.label(text="lod0 / lod1 / shadow.grp groups.")
                if not self.export_armature:
                    sub.label(text="Export Armature is off - the game needs the guitar",
                              icon='ERROR')
                    sub.label(text="rig (bone_pos_guitar, spot_neck_fret01-20, ...).")
                sub.label(text="Shadow: meshes named shadow* go into shadow.grp.",
                          icon='INFO')
            else:
                sub.prop(self, "gh2_donor_mode")
                sub.prop(self, "donor_milo")
            if self.milo_type != 'instrument' and not self.donor_milo:
                sub.label(text="A donor GH2 milo is REQUIRED.", icon='ERROR')
            if self.milo_type != 'instrument' and self.gh2_donor_mode == 'reverse':
                sub.label(text="Bone names must match the donor's rig - its", icon='INFO')
                sub.label(text="drivers/IK reference bones by name.")
                sub.prop(self, "gh2_omit_groups")
                if self.gh2_omit_groups:
                    sub.label(text="Test build: directory will name 3 groups that",
                              icon='ERROR')
                    sub.label(text="won't exist. May not load.")
            if self.milo_type != 'instrument':
                sub.label(text="Meshes auto-split to GH2's 4-bone-per-mesh limit.",
                          icon='INFO')

        if self.game in ('dc1', 'dc3'):
            sub = box.box()
            label = "Dance Central 1" if self.game == 'dc1' else "Dance Central 3"
            sub.label(text=f"{label} (experimental)", icon='ARMATURE_DATA')
            sub.prop(self, "dc1_generate_mipmaps")
            if not self.dc1_generate_mipmaps:
                sub.label(text="Mip-less ATI2 normal maps render BLACK in DC1.", icon='ERROR')
            sub.prop(self, "donor_milo")
            if self.game == 'dc3':
                sub.label(text="Container written at rev 32 to match DC3 clips.", icon='INFO')
                sub.prop(self, "dc3_force_mat_defaults")
                sub.label(text="DC3 uses its own rev-70 material format (fixes black",
                          icon='INFO')
                sub.label(text="normal-mapped surfaces). Set each material's MetaMaterial")
                sub.label(text="(.mmat) in Material Properties. Default char_basic_skin;")
                sub.label(text="clothing=char_basic_rim, hair=char_basic_hair,")
                sub.label(text="eyes/teeth=char_basic_skin_nospec.")
                sub.label(text="Avoid char_basic_color - it glows flat (no lighting).",
                          icon='ERROR')
                if not self.export_tangents:
                    sub.label(text="Tangents OFF - normal maps will be flat.", icon='ERROR')
                if self.donor_milo:
                    sub.label(text="Copies the DC3 donor's CharClipSet (win/intro anims).",
                              icon='INFO')
            elif self.donor_milo:
                sub.prop(self, "donor_mode")
                if self.donor_mode == 'inject_meshes':
                    sub.label(text="Output = donor with its meshes swapped for yours.",
                              icon='INFO')
                    sub.label(text="Name Blender objects to match donor mesh names.",
                              icon='INFO')
                else:
                    sub.label(text="Fresh milo + donor's CharClipSet as entry 0.",
                              icon='INFO')

        if self.game == 'rb2':
            sub = box.box()
            sub.label(text="Rock Band 2 (PS3 only)", icon='ARMATURE_DATA')
            if self.milo_type == 'character':
                sub.prop(self, "rb2_outfit_slot")
                if self.rb2_outfit_slot in RB2_SINGLE_FILE_SLOTS:
                    item = rb2_outfit_item_name(self.filepath, self.rb2_outfit_slot)
                    sub.label(text=f"Item name: '{item}' -> char/<gender>/outfits/"
                                   f"{self.rb2_outfit_slot}/gen/{item}.milo_ps3",
                              icon='INFO')
            sub.prop(self, "rb2_bone_export")
            sub.prop(self, "rb2_subdir_milo")
            sub.prop(self, "rb2_force_mat_defaults")
            if not self.rb2_force_mat_defaults:
                sub.label(text="RB3-authored UI defaults may render black on RB2's shader "
                               "path.", icon='INFO')
            if self.rb2_bone_export == 'custom' and not self.rb2_subdir_milo.strip():
                sub.label(text="Custom-only bones with no resource milo will leave base "
                               "bones unresolved.", icon='ERROR')
            sub.label(text="Mesh 34 / Mat 47 / Tex 10 - RB2's own revisions.", icon='INFO')
            if self.platform != 'ps3':
                sub.label(text="Set Platform to PS3 - RB2 isn't testable on Xenia.",
                          icon='ERROR')

        if self.game == 'tbrb' and self.milo_type != 'custom_song_asset':
            sub = box.box()
            sub.label(text="The Beatles: Rock Band (PS3 first)", icon='ARMATURE_DATA')
            sub.prop(self, "tbrb_target")
            if self.tbrb_target == 'skeleton':
                sub.prop(self, "tbrb_beatle")
                sub.prop(self, "tbrb_armature")
                sub.prop(self, "tbrb_standard_collisions")
                sub.prop(self, "tbrb_repair_degenerate_bones")
                if self.tbrb_repair_degenerate_bones:
                    sub.prop(self, "tbrb_reference_skeleton_milo")
                    if not self.tbrb_reference_skeleton_milo:
                        sub.label(text="Set a vanilla skeleton milo to enable the repair.",
                                  icon='ERROR')
                    else:
                        sub.label(text="Collapsed driver bones (spot_*/crease/lookat) restored "
                                       "from it.", icon='INFO')
                sub.label(text="Every bone in that armature is exported, weighted or not.",
                          icon='INFO')
                sub.label(text="Bones come from the export armature; missing retail bones "
                               "are reported.", icon='INFO')
                if self.platform != 'ps3':
                    sub.label(text="Start with PS3 - TBRB isn't testable on Xenia/360 yet.",
                              icon='INFO')
            else:
                sub.prop(self, "tbrb_mesh_kind")
                if self.tbrb_mesh_kind == 'outfit':
                    sub.prop(self, "tbrb_base_milo")
                    sub.prop(self, "tbrb_share_milo")
                else:
                    sub.prop(self, "tbrb_beatle")
                    sub.prop(self, "tbrb_skeleton_milo")
                sub.prop(self, "tbrb_test_hardcode_subdirs")
                sub.label(text="Flat milo: meshes + materials + textures, no LOD groups.",
                          icon='INFO')
                sub.label(text="sphereBase is set to bone_pelvis.mesh (matches retail).",
                          icon='INFO')
                if not self.export_tangents:
                    sub.label(text="Tangents OFF - normal maps will be flat.", icon='ERROR')

        box = layout.box()
        box.label(text="Scene", icon='SCENE_DATA')
        box.prop(self, "only_selected")

        box = layout.box()
        box.label(text="Materials & Textures", icon='MATERIAL')
        box.prop(self, "ignore_tex_size_limits")
        box.prop(self, "export_tangents")
        if self.export_tangents and self.platform == 'ps3':
            box.label(text="PS3: no per-vertex handedness (mirrored UVs may invert)",
                      icon='INFO')
        if self.game == 'tbrb':
            box.prop(self, "tbrb_force_mat_defaults")
            if self.tbrb_force_mat_defaults:
                box.label(text="TBRB render values forced; UI material fields partly ignored.",
                          icon='INFO')

        box = layout.box()
        box.label(text="Character", icon='ARMATURE_DATA')
        box.prop(self, "outfit_config")
        box.prop(self, "bone_axis_correction")
        row = box.row()
        row.enabled = (self.milo_type in ('character', 'instrument'))
        row.prop(self, "export_armature")
        if self.game in ('dc1', 'dc3'):
            row.enabled = False
            box.label(text="Dance Central always exports the full armature (no shared "
                           "skeleton).", icon='INFO')
        row = box.row()
        row.enabled = (self.milo_type == 'character')
        row.prop(self, "hide_head")
        row = box.row()
        row.enabled = (self.milo_type in ('character', 'instrument')
                       and self.game in HAIR_EXPORT_GAMES)
        row.prop(self, "export_hair")
        if self.game not in HAIR_EXPORT_GAMES:
            box.label(text=".hair export is Rock Band 3 / Dance Central 1 only", icon='INFO')
        row = box.row()
        row.enabled = (self.milo_type == 'character')
        row.prop(self, "stock_rest_offsets")
        row = box.row()
        row.enabled = (self.milo_type == 'character' and self.stock_rest_offsets)
        row.prop(self, "reference_armature")

    def _collect_armatures(self, context):
        """Return {name: armature_object} for every armature in the export scope. Unlike
        the mesh path (which infers armatures from mesh Armature modifiers), a skeleton-only
        export may have no meshes at all, so armature objects are gathered directly."""
        if self.only_selected and context.selected_objects:
            objs = context.selected_objects
        else:
            objs = context.scene.objects
        return {o.name: o for o in objs if o.type == 'ARMATURE'}

    def _export_gh2(self, context):
        """Guitar Hero 2 (Xbox 360) export path - see gh2_exporter.py.

        Lives here as a Game branch of the one Milo Scene exporter rather than as its
        own File > Export entry, so GH2 sits in the same Game dropdown as every other
        supported game instead of being the odd one out in a different menu.

        Two GH2-specific constraints are enforced up front rather than deep in the
        writer, so the user gets a clear message instead of a malformed file:

          * Xbox 360 only. GH2 never shipped on PS3; there is a PS2 port, but PS2 milos
            are a different container/endianness story entirely and aren't supported.
          * A donor milo is required - the BandCharacter directory body holds character
            behaviour config (the retail bytes contain gameplay strings like "guitarist"
            and "in_solo") that can't be derived from a Blender scene.

        Meshes are split to GH2's four-bone-per-mesh palette limit automatically; see
        split_mesh_by_bone_limit for why that isn't optional.
        """
        if self.platform != 'xbox360':
            self.report({'ERROR'},
                        "Guitar Hero 2 is Xbox 360 only - GH2 never shipped on PS3. "
                        "Set Platform to Xbox 360.")
            return {'CANCELLED'}
        if self.milo_type == 'instrument':
            return self._export_gh2_instrument(context)
        if not self.donor_milo:
            self.report({'ERROR'},
                        "GH2 export needs a donor milo (any retail GH2 Xbox 360 "
                        "character) to supply the BandCharacter directory body.")
            return {'CANCELLED'}

        donor_abspath = bpy.path.abspath(self.donor_milo)
        try:
            _dt, _dn, dir_body = extract_gh2_dir_body(donor_abspath)
        except GH2DonorError as e:
            _log(f"GH2 EXPORT FAILED (donor): {e}")
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        except Exception as e:
            _log(f"GH2 EXPORT FAILED (donor): {e}")
            self.report({'ERROR'}, f"Couldn't read the donor milo: {e}")
            return {'CANCELLED'}

        candidates = (context.selected_objects
                      if context.selected_objects else context.scene.objects)
        mesh_objs = [o for o in candidates if o.type == 'MESH']
        if not mesh_objs:
            self.report({'ERROR'}, "No mesh objects to export "
                                    "(select the character meshes, or the armature).")
            return {'CANCELLED'}

        armature_obj = None
        for o in mesh_objs:
            for mod in o.modifiers:
                if mod.type == 'ARMATURE' and mod.object is not None:
                    armature_obj = mod.object
                    break
            if armature_obj:
                break
        if armature_obj is None:
            armature_obj = next((o for o in candidates if o.type == 'ARMATURE'), None)
        if armature_obj is None:
            self.report({'ERROR'},
                        "No armature found - a GH2 character needs a rig. Give the "
                        "meshes an Armature modifier, or select the armature too.")
            return {'CANCELLED'}

        root_name = armature_obj.name

        _log(f"===== Exporting GH2 character '{root_name}' =====")
        bone_entries, inv_bind = _collect_gh2_bones(armature_obj)
        _log(f"  armature '{armature_obj.name}': {len(bone_entries)} bone(s)")

        depsgraph = context.evaluated_depsgraph_get()
        identity = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)

        # Author real Mat/Tex entries from the Blender materials. Reverse-donor mode
        # consumes these directly; inject mode keeps the donor's own materials, since
        # its whole premise is leaving everything except geometry untouched.
        material_entries = []
        mat_name_by_material = {}
        if self.gh2_donor_mode == 'reverse':
            gh2_mats = {s.material for o in mesh_objs for s in o.material_slots
                        if s.material is not None}
            if report_material_version_problems(self, gh2_mats, {'REV_28_GH2'},
                                                "Guitar Hero II"):
                return {'CANCELLED'}
            try:
                material_entries, mat_name_by_material = _collect_gh2_materials(
                    mesh_objs, max_tex_size=512,
                    ignore_tex_size_limits=self.ignore_tex_size_limits)
            except Exception as e:
                _log(f"  WARNING: material/texture export failed ({e}) - meshes will "
                     f"reference no material.")

        mesh_entries = []
        truncated_total = 0
        unknown_bone_names = set()

        for obj in mesh_objs:
            try:
                vertices, faces = _collect_gh2_mesh_data(obj, depsgraph)
            except Exception as e:
                _log(f"  WARNING: couldn't read mesh '{obj.name}': {e} - skipped.")
                continue
            if not faces:
                _log(f"  NOTE: '{obj.name}' has no faces - skipped.")
                continue

            # Drop weights naming something that isn't a bone on this armature, so a
            # stray vertex group can't become a bogus palette entry the game then
            # fails to resolve.
            for v in vertices:
                kept = [(b, w) for (b, w) in v["weights"] if b in inv_bind]
                for (b, _w) in v["weights"]:
                    if b not in inv_bind:
                        unknown_bone_names.add(b)
                total = sum(w for _b, w in kept)
                v["weights"] = ([(b, w / total) for (b, w) in kept]
                                if total > 1e-6 else [])

            # Prefer the material we just authored for this object's first slot; fall
            # back to the imported gh2_material tag (which names a DONOR material, so
            # it only resolves in inject mode or when the closure borrows it).
            mat_name = ""
            slots = [m for m in obj.data.materials if m is not None]
            if slots:
                mat_name = mat_name_by_material.get(slots[0].name, "")
            if not mat_name:
                mat_name = obj.get('gh2_material') or ""
            if isinstance(mat_name, str) and "," in mat_name:
                # An imported merged object stashes every .mat its pieces used; with
                # materials unimplemented, take the first rather than emit a name that
                # is really a list.
                mat_name = mat_name.split(",")[0].strip()

            chunks = split_mesh_by_bone_limit(vertices, faces)
            for i, (cverts, cfaces, cbones) in enumerate(chunks):
                if len(cbones) > GH2_MAX_BONES_PER_MESH:
                    truncated_total += 1
                palette = [(bn, _matrix_to_gh2_m12(inv_bind[bn]))
                           for bn in cbones if bn in inv_bind]
                entry_name = (f"{root_name}.mesh" if (len(chunks) == 1
                                                       and len(mesh_objs) == 1)
                              else f"{root_name}.{len(mesh_entries) + 1}.mesh")
                mesh_entries.append((entry_name, identity, identity, root_name,
                                     cverts, cfaces, palette, mat_name))
            _log(f"  '{obj.name}': {len(vertices)} vert(s), {len(faces)} tri(s) "
                 f"-> {len(chunks)} GH2 chunk(s)")

        if not mesh_entries:
            self.report({'ERROR'}, "Nothing exportable - every mesh was empty or "
                                    "unreadable (see the system console).")
            return {'CANCELLED'}

        # Inject into the donor rather than building a fresh milo. A GH2 directory
        # body is not self-contained - it names lod0.grp / lod1.grp / main.drv /
        # shadow directly - so a from-scratch milo holding only Trans + Mesh leaves
        # those dangling and the character crashes on the loading screen while
        # resolving them. Injection keeps the donor's entry table, drivers, materials,
        # textures, groups and skeleton intact and swaps only the geometry.
        borrowed = {}
        expected_missing = set()
        if self.gh2_donor_mode == 'reverse':
            # Author everything we can from the scene; borrow only the specials.
            # The LOD groups are authored here rather than borrowed precisely because
            # they name OUR meshes - a borrowed group would list the donor's, and the
            # meshes would exist but never draw.
            all_mesh_names = [e[0] for e in mesh_entries]
            drop_types = GH2_OPTIONAL_DONOR_TYPES
            if self.gh2_omit_groups:
                # Deliberate experiment - see the property description. The directory
                # body still names these, so they're declared expected-missing below
                # rather than the checks being switched off wholesale.
                #
                # 'Group' must also be added to drop_types, not just left unauthored:
                # the closure resolves the directory's group references by borrowing
                # them from the donor, which silently reinstates the groups AND drags
                # in every donor mesh they list. Omitting has to be explicit.
                groups = []
                drop_types = tuple(GH2_OPTIONAL_DONOR_TYPES) + ('Group',)
                expected_missing = {'lod0.grp', 'lod1.grp', 'shadow'}
            else:
                groups = [('lod0.grp', all_mesh_names),
                          ('lod1.grp', all_mesh_names),
                          ('shadow', [])]
            try:
                data, borrowed = build_gh2_reverse_donor_milo_bytes(
                    donor_abspath, mesh_entries, bone_entries, groups,
                    extra_entries=material_entries, drop_types=drop_types)
            except GH2DonorError as e:
                _log(f"GH2 EXPORT FAILED (reverse donor): {e}")
                self.report({'ERROR'}, str(e))
                return {'CANCELLED'}
            except Exception as e:
                _log(f"GH2 EXPORT FAILED (reverse donor): {e}")
                self.report({'ERROR'}, f"Failed while building from Blender: {e}")
                return {'CANCELLED'}
        else:
            chunks = [(verts, faces, palette)
                      for (_n, _l, _w, _p, verts, faces, palette, _m) in mesh_entries]
            try:
                data = build_gh2_injected_milo_bytes(donor_abspath, chunks)
            except GH2DonorError as e:
                _log(f"GH2 EXPORT FAILED (inject): {e}")
                self.report({'ERROR'}, str(e))
                return {'CANCELLED'}
            except Exception as e:
                _log(f"GH2 EXPORT FAILED (inject): {e}")
                self.report({'ERROR'}, f"Failed while injecting into the donor: {e}")
                return {'CANCELLED'}

        ok, msg = verify_gh2_milo_bytes(data)
        if not ok:
            _log(f"GH2 EXPORT FAILED (verify): {msg}")
            self.report({'ERROR'}, f"Built milo failed verification, nothing written: "
                                    f"{msg}")
            return {'CANCELLED'}
        _log(f"  verify: {msg}")

        # Separate from the structural check above, and the one that would have caught
        # the first loading-screen crash: every object landing on its terminator says
        # nothing about whether the names inside them resolve.
        ok, msg = check_gh2_references(data, expected_missing)
        if not ok:
            _log(f"GH2 EXPORT FAILED (references): {msg}")
            self.report({'ERROR'}, f"Milo has unresolvable references, nothing "
                                    f"written: {msg}")
            return {'CANCELLED'}
        _log(f"  references: {msg}")

        ok, msg = check_gh2_all_references(data, expected_missing)
        if not ok:
            _log(f"GH2 EXPORT FAILED (deep references): {msg}")
            self.report({'ERROR'}, f"Milo has unresolvable references, nothing "
                                    f"written: {msg}")
            return {'CANCELLED'}
        _log(f"  deep references: {msg}")

        ok, msg = check_gh2_root_bones(data)
        if not ok:
            _log(f"GH2 EXPORT FAILED (root bones): {msg}")
            self.report({'ERROR'}, f"Milo has unparented root bones, nothing written: "
                                    f"{msg}")
            return {'CANCELLED'}
        _log(f"  root bones: {msg}")

        try:
            with open(self.filepath, 'wb') as f:
                f.write(data)
        except Exception as e:
            self.report({'ERROR'}, f"Couldn't write '{self.filepath}': {e}")
            return {'CANCELLED'}

        summary = (f"Exported GH2 character '{root_name}': {len(bone_entries)} bone(s), "
                   f"{len(mesh_entries)} mesh chunk(s), {len(data)} bytes")
        if material_entries:
            nmat = sum(1 for t, _n, _b in material_entries if t == 'Mat')
            ntex = sum(1 for t, _n, _b in material_entries if t == 'Tex')
            summary += f"; wrote {nmat} material(s) + {ntex} texture(s)"
        if borrowed:
            summary += (f"; borrowed {sum(borrowed.values())} donor special(s) "
                        f"({', '.join(f'{k} x{v}' for k, v in sorted(borrowed.items()))})")
        warnings = []
        if unknown_bone_names:
            ex = ", ".join(sorted(unknown_bone_names)[:3])
            warnings.append(f"{len(unknown_bone_names)} vertex group(s) don't name a "
                            f"bone on '{armature_obj.name}' and were ignored ({ex})")
        if truncated_total:
            warnings.append(f"{truncated_total} chunk(s) had weights truncated to the "
                            f"{GH2_MAX_BONES_PER_MESH}-bone limit")
        if warnings:
            full = summary + ". " + "; ".join(warnings)
            _log(f"===== DONE WITH WARNINGS: {full} =====")
            self.report({'WARNING'}, full)
        else:
            _log(f"===== SUCCESS: {summary} =====")
            self.report({'INFO'}, summary)
        return {'FINISHED'}

    def _export_gh2_instrument(self, context):
        """Guitar Hero 2 instrument (guitar / bass) export, built entirely from the
        scene - no donor.

        A GH2 instrument milo is a plain `Character` directory (not `BandCharacter`)
        whose body references nothing but its LOD groups, its shadow group and its own
        name, so unlike a character there is no behaviour config to borrow. Layout and
        values decoded from retail flyingv_v2.milo_xbox - see the instrument block in
        gh2_exporter.py.

        What is written, in retail order:
          * Tex / Mat   from each material's export settings (same path as characters).
          * Mesh        one RIGID mesh per Blender object, no bone palette, parented
                        through its own RndTrans to a bone (or to another exported
                        mesh), exactly like retail guitar.mesh -> bone_pos_guitar.mesh
                        and strings.mesh -> guitar.mesh. The vertices are re-expressed in
                        a fixed frame relative to that parent, NOT in the Blender
                        object's own space - see "Mesh frame" below.

        Mesh frame. The first in-game test showed why this matters: the guitar played
        correctly but sat diagonally in the guitar-select menu. The export had kept
        each Blender object's own space, and an object at the origin means vertices in
        pelvis space (diagonal) with the tilt carried in the mesh's local transform.
        In play that composes back fine, but the menu evidently shows the meshes by
        their own frame, not through the play rig. Retail stores guitar.mesh upright in
        its own space (neck along +Z) with a fixed local frame under bone_pos_guitar -
        GH2_GUITAR_BODY_FRAME. So a mesh under bone_pos_guitar.mesh gets that exact
        local transform and its vertices are baked into it; under any other parent the
        local transform is identity and the vertices are baked into the parent's
        frame. World placement is unchanged, and an imported retail guitar round-trips
        to its original vertices.
          * Group       lod0 / lod1 listing every non-shadow mesh (lod1 hidden, as in
                        retail), shadow.grp listing meshes whose name starts "shadow".
          * Trans       every armature bone when Export Armature is on (the default for
                        Type=Instrument). Root bones parent onto the directory.

        The directory is named after the output file (flyingv_v2.milo_xbox ->
        "flyingv_v2"), because the game opens the milo by that name.
        """
        import os

        root_name = os.path.basename(self.filepath)
        for ext in ('.milo_xbox', '.milo'):
            if root_name.lower().endswith(ext):
                root_name = root_name[:-len(ext)]
                break
        root_name = root_name or "instrument"

        candidates = (context.selected_objects
                      if (self.only_selected and context.selected_objects)
                      else context.scene.objects)
        mesh_objs = [o for o in candidates if o.type == 'MESH']
        if not mesh_objs:
            self.report({'ERROR'}, "No mesh objects to export.")
            return {'CANCELLED'}

        armature_obj = None
        for o in mesh_objs:
            for mod in o.modifiers:
                if mod.type == 'ARMATURE' and mod.object is not None:
                    armature_obj = mod.object
                    break
            if armature_obj is None and o.parent is not None and o.parent.type == 'ARMATURE':
                armature_obj = o.parent
            if armature_obj:
                break
        if armature_obj is None:
            armature_obj = next((o for o in candidates if o.type == 'ARMATURE'), None)
        if armature_obj is None:
            armature_obj = next((o for o in context.scene.objects
                                 if o.type == 'ARMATURE'), None)

        _log(f"===== Exporting GH2 instrument '{root_name}' =====")
        warnings = []

        # --- bones ---
        bone_entries = []
        bone_world = {}
        if self.export_armature:
            if armature_obj is None:
                self.report({'ERROR'},
                            "Export Armature is on but no armature was found. Import or "
                            "build the guitar rig, or turn Export Armature off.")
                return {'CANCELLED'}
            raw_bones, _inv = _collect_gh2_bones(armature_obj)
            for (bn, local12, world12, parent) in raw_bones:
                # Retail roots (bone_pelvis.mesh) parent onto the directory itself.
                bone_entries.append((bn, local12, world12, parent or root_name))
            bone_world = {b.name: armature_obj.matrix_world @ b.matrix_local
                          for b in armature_obj.data.bones}
            missing_rig = [b for b in GH2_INSTRUMENT_RIG_BONES if b not in bone_world]
            _log(f"  armature '{armature_obj.name}': {len(bone_entries)} bone(s)")
            if missing_rig:
                ex = ", ".join(missing_rig[:4])
                _log(f"  WARNING: {len(missing_rig)} standard GH2 guitar rig bone(s) "
                     f"missing: {', '.join(missing_rig)}")
                warnings.append(f"{len(missing_rig)} guitar rig bone(s) missing "
                                f"({ex}{' ...' if len(missing_rig) > 4 else ''})")
        else:
            _log("  Export Armature is OFF - no Trans bones written.")
            warnings.append("no bones exported (Export Armature off) - the game "
                            "expects the guitar rig")
            # bone_world stays empty: with no Trans written, a mesh parented to a
            # bone would dangle, so meshes parent onto the directory instead.

        # --- materials & textures ---
        gh2_mats = {s.material for o in mesh_objs for s in o.material_slots
                    if s.material is not None}
        if report_material_version_problems(self, gh2_mats, {'REV_28_GH2'},
                                            "Guitar Hero II"):
            return {'CANCELLED'}
        try:
            material_entries, mat_name_by_material = _collect_gh2_materials(
                mesh_objs, max_tex_size=512,
                ignore_tex_size_limits=self.ignore_tex_size_limits)
        except Exception as e:
            _log(f"  WARNING: material/texture export failed ({e}) - meshes will "
                 f"reference no material.")
            warnings.append("materials/textures failed - see the system console")
            material_entries, mat_name_by_material = [], {}

        # --- meshes ---
        used_names = set(bone_world)
        entry_name_by_obj = {}
        import re as _re
        for obj in mesh_objs:
            # "greenday_resource.mesh.001" -> "greenday_resource.mesh", not
            # "greenday_resource.mesh.001.mesh"; duplicates get _2, _3 below.
            stem = _re.sub(r'\.\d{3}$', '', obj.name)
            if stem.lower().endswith('.mesh'):
                stem = stem[:-5]
            base = f"{sanitize_milo_name(stem)}.mesh"
            name = base
            n = 2
            while name in used_names:
                name = f"{base[:-5]}_{n}.mesh"
                n += 1
            used_names.add(name)
            entry_name_by_obj[obj.name] = name
        obj_by_entry = {v: k for k, v in entry_name_by_obj.items()}

        default_parent = ('bone_pos_guitar.mesh' if 'bone_pos_guitar.mesh' in bone_world
                          else root_name)

        def resolve_parent(obj):
            """Parent entry name for `obj`. Order: a Blender bone parent, the imported
            gh2_parent tag (a bone, another exported mesh, or the directory), a single
            fully-weighted vertex group, then bone_pos_guitar.mesh (the retail body's
            parent)."""
            if (obj.parent is not None and obj.parent.type == 'ARMATURE'
                    and obj.parent_type == 'BONE' and obj.parent_bone in bone_world):
                return obj.parent_bone
            tag = obj.get('gh2_parent')
            if isinstance(tag, str) and tag:
                if tag in bone_world or tag == root_name:
                    return tag
                if tag in obj_by_entry and obj_by_entry[tag] != obj.name:
                    return tag
            bone_groups = [g.name for g in obj.vertex_groups if g.name in bone_world]
            if len(bone_groups) == 1:
                return bone_groups[0]
            if default_parent in bone_world:
                return default_parent
            return root_name

        from mathutils import Matrix as _Matrix, Vector
        body_frame = _milo_to_blender_matrix(GH2_GUITAR_BODY_FRAME)
        identity4 = _Matrix.Identity(4)
        parent_of = {entry_name_by_obj[o.name]: resolve_parent(o) for o in mesh_objs}
        export_world = {}            # entry name -> world matrix as written

        def local_frame(parent_name):
            return body_frame if parent_name == 'bone_pos_guitar.mesh' else identity4

        def world_of_entry(name, seen=()):
            """World matrix an entry is WRITTEN with (bones from the armature, meshes
            from their parent's written world @ their fixed local frame)."""
            if name in bone_world:
                return bone_world[name]
            if name in export_world:
                return export_world[name]
            if name not in parent_of or name in seen:
                return identity4         # directory root, or a parent cycle
            parent = parent_of[name]
            wm = world_of_entry(parent, seen + (name,)) @ local_frame(parent)
            export_world[name] = wm
            return wm

        depsgraph = context.evaluated_depsgraph_get()
        alpha_blends = {'kBlendSrcAlpha', 'kBlendSrcAlphaAdd', 'kPreMultAlpha'}
        mesh_objects = []          # (type, name, bytes)
        main_meshes, shadow_meshes = [], []
        first_main_mat = ""
        multi_bone = []

        for obj in mesh_objs:
            name = entry_name_by_obj[obj.name]
            try:
                vertices, faces = _collect_gh2_mesh_data(obj, depsgraph,
                                                         world_space=False)
            except Exception as e:
                _log(f"  WARNING: couldn't read mesh '{obj.name}': {e} - skipped.")
                continue
            if not faces:
                _log(f"  NOTE: '{obj.name}' has no faces - skipped.")
                continue
            if len({b for v in vertices for b, _w in v["weights"]
                    if b in bone_world}) > 1:
                multi_bone.append(obj.name)
            for v in vertices:
                v["weights"] = []          # rigid - placement comes from the parent

            parent_name = parent_of[name]
            local = local_frame(parent_name)
            world = world_of_entry(name)
            # Re-express the object-space vertices in the written frame - see "Mesh
            # frame" in the docstring. World placement is exactly what Blender shows.
            to_frame = world.inverted() @ obj.matrix_world
            nrm = to_frame.to_3x3().inverted().transposed()
            for v in vertices:
                co = to_frame @ Vector((v["x"], v["y"], v["z"]))
                n = (nrm @ Vector((v["nx"], v["ny"], v["nz"]))).normalized()
                v["x"], v["y"], v["z"] = co.x, co.y, co.z
                v["nx"], v["ny"], v["nz"] = n.x, n.y, n.z

            mat_name = ""
            mat = next((m for m in obj.data.materials if m is not None), None)
            if mat is not None:
                mat_name = mat_name_by_material.get(mat.name, "")

            draw_order = obj.get('gh2_draw_order')
            if draw_order is None:
                st = getattr(mat, 'gltfmilo_settings', None) if mat is not None else None
                draw_order = 0.1 if (st is not None and st.blend in alpha_blends) else 0.0

            is_shadow = name.lower().startswith('shadow')
            is_fire = name == 'guitar_fire.mesh'
            w = MiloWriter(big_endian=False)
            write_gh2_rnd_mesh(w, name, _matrix_to_gh2_m12(local),
                               _matrix_to_gh2_m12(world), parent_name,
                               vertices, faces, [], mat_name=mat_name,
                               showing=not is_fire, draw_order=float(draw_order),
                               mutable=63 if is_fire else 0)
            mesh_objects.append(('Mesh', name, bytes(w.buf)))
            (shadow_meshes if is_shadow else main_meshes).append(name)
            if not is_shadow and not first_main_mat:
                first_main_mat = mat_name
            _log(f"  '{obj.name}' -> '{name}': {len(vertices)} vert(s), "
                 f"{len(faces)} tri(s), parent '{parent_name}', mat '{mat_name or '-'}'"
                 f"{', drawOrder ' + format(draw_order, 'g') if draw_order else ''}")

        if not main_meshes:
            self.report({'ERROR'}, "Nothing exportable - no non-shadow mesh had any "
                                    "faces (see the system console).")
            return {'CANCELLED'}

        # Retail ships a hidden, mutable 'guitar_fire.mesh'. Nothing here is known to
        # look it up by name, but a blank stub costs nothing and keeps any such lookup
        # resolving - the same reasoning the character path uses for the donor's eyes.
        if 'guitar_fire.mesh' not in main_meshes:
            fire_parent = ('guitar.mesh' if 'guitar.mesh' in main_meshes
                           else default_parent)
            fire_local = local_frame(fire_parent)
            fire_world = world_of_entry(fire_parent) @ fire_local
            w = MiloWriter(big_endian=False)
            write_gh2_rnd_mesh(w, 'guitar_fire.mesh', _matrix_to_gh2_m12(fire_local),
                               _matrix_to_gh2_m12(fire_world), fire_parent,
                               [], [], [], mat_name=first_main_mat, showing=False,
                               mutable=63)
            mesh_objects.append(('Mesh', 'guitar_fire.mesh', bytes(w.buf)))
            main_meshes.append('guitar_fire.mesh')
            _log(f"  added blank hidden 'guitar_fire.mesh' stub (parent "
                 f"'{fire_parent}'), as retail ships one")

        # --- groups (retail: lod0 shown, lod1 hidden, shadow.grp shown) ---
        group_objects = []
        for gname, members, showing in (('lod0', main_meshes, True),
                                         ('lod1', main_meshes, False),
                                         ('shadow.grp', shadow_meshes, True)):
            w = MiloWriter(big_endian=False)
            write_gh2_group(w, gname, members, anim_frame=0.0, anim_flag=0,
                            showing=showing)
            group_objects.append(('Group', gname, bytes(w.buf)))

        # --- bones ---
        trans_objects = []
        for (bn, local12, world12, parent) in bone_entries:
            w = MiloWriter(big_endian=False)
            write_gh2_rnd_trans(w, local12, world12, parent, standalone=True)
            trans_objects.append(('Trans', bn, bytes(w.buf)))

        dir_w = MiloWriter(big_endian=False)
        write_gh2_instrument_dir(dir_w, root_name)

        entries = (list(material_entries) + mesh_objects + group_objects
                   + trans_objects)
        try:
            data = build_gh2_instrument_milo_bytes(root_name, entries, bytes(dir_w.buf))
        except Exception as e:
            _log(f"GH2 INSTRUMENT EXPORT FAILED (build): {e}")
            self.report({'ERROR'}, f"Failed while building the milo: {e}")
            return {'CANCELLED'}

        for label, check in (("verify", verify_gh2_milo_bytes),
                             ("references", check_gh2_references),
                             ("deep references", check_gh2_all_references)):
            ok, msg = check(data)
            if not ok:
                _log(f"GH2 INSTRUMENT EXPORT FAILED ({label}): {msg}")
                self.report({'ERROR'}, f"Built milo failed the {label} check, nothing "
                                        f"written: {msg}")
                return {'CANCELLED'}
            _log(f"  {label}: {msg}")
        if bone_entries:
            ok, msg = check_gh2_root_bones(data)
            if not ok:
                _log(f"GH2 INSTRUMENT EXPORT FAILED (root bones): {msg}")
                self.report({'ERROR'}, f"Milo has unparented root bones, nothing "
                                        f"written: {msg}")
                return {'CANCELLED'}
            _log(f"  root bones: {msg}")

        try:
            with open(self.filepath, 'wb') as f:
                f.write(data)
        except Exception as e:
            self.report({'ERROR'}, f"Couldn't write '{self.filepath}': {e}")
            return {'CANCELLED'}

        nmat = sum(1 for t, _n, _b in material_entries if t == 'Mat')
        ntex = sum(1 for t, _n, _b in material_entries if t == 'Tex')
        summary = (f"Exported GH2 instrument '{root_name}': {len(bone_entries)} bone(s), "
                   f"{len(mesh_objects)} mesh(es), {nmat} material(s), {ntex} "
                   f"texture(s), {len(data)} bytes")
        if multi_bone:
            warnings.append(f"{len(multi_bone)} mesh(es) were weighted to several bones "
                            f"but GH2 instrument meshes are rigid - exported following "
                            f"one parent each ({', '.join(multi_bone[:3])})")
        if warnings:
            full = summary + ". " + "; ".join(warnings)
            _log(f"===== DONE WITH WARNINGS: {full} =====")
            self.report({'WARNING'}, full)
        else:
            _log(f"===== SUCCESS: {summary} =====")
            self.report({'INFO'}, summary)
        return {'FINISHED'}


    def _export_rb2(self, context):
        """Rock Band 2 export: one Character milo holding Trans bones + weighted meshes.

        PS3 only for now, and that restriction is real rather than cautious: RB2 does not
        run on Xenia, so an Xbox 360 build could not be tested, and the bone/weight
        pairing order is the kind of thing that looks perfect at bind pose and only goes
        wrong once the character animates. Better to ship one verified target.

        Materials (RndMat 47) and textures (RndTex 10) are written. Mat 47 is NOT a
        near-copy of any other game's material - see write_rb2_rnd_mat for the nine
        revision gates that differ from TBRB's 55 alone. Tex 10 is genuinely identical to
        TBRB's, so that writer is reused unchanged.
        """
        import os

        if self.platform != 'ps3':
            self.report({'ERROR'},
                        "Rock Band 2 export is PS3 only for now - set Platform to PS3. "
                        "(RB2 doesn't run on Xenia, so the 360 path can't be verified.)")
            return {'CANCELLED'}
        if self.milo_type == 'custom_song_asset':
            self.report({'ERROR'},
                        "Type=Custom Song Asset is for The Beatles: Rock Band only.")
            return {'CANCELLED'}

        base, ext = os.path.splitext(self.filepath)
        rb2_slot = self.rb2_outfit_slot if self.milo_type == 'character' else 'other'
        if rb2_slot in RB2_SINGLE_FILE_SLOTS:
            # The outfit loader opens <slot dir>/<item>.milo and DirLoader names the root
            # after that file, so file name, root name and the parent of every mesh /
            # top-level Trans must all be the same underscore-free item name. With a '_'
            # the prefab cache also demands <base>/<base>_resource.milo and the item
            # falls back to the previous outfit (or none).
            typed = os.path.basename(base)
            item = rb2_outfit_item_name(self.filepath, rb2_slot)
            self.filepath = os.path.join(os.path.dirname(base), item + '.milo_ps3')
            if item != typed:
                _log(f"  RB2 {rb2_slot} item: renamed '{typed}' -> '{item}' (no underscores, "
                     f"no '_resource', lowercase) so the game loads it as one milo.")
        else:
            self.filepath = base + '.milo_ps3'
        root_name = os.path.splitext(os.path.basename(self.filepath))[0]

        _log(f"===== Starting RB2 export: '{root_name}' -> {self.filepath} =====")
        if rb2_slot in RB2_SINGLE_FILE_SLOTS:
            _log(f"  Install as char/<gender>/outfits/{rb2_slot}/gen/{root_name}.milo_ps3 "
                 f"(directly in {rb2_slot}/gen, not a subfolder) and reference it as "
                 f"'{root_name}' in the prefab/outfit list. No {rb2_slot}.cfg is needed - "
                 f"the game null-checks it.")
        _log("  Revisions: DirectoryMeta 25, ObjectDir 20, Character 12, RndDir 10, "
             "Mesh 34, Trans 9 (all byte-verified against retail PS3).")
        _log("  Mat revision 47, Tex revision 10 - RB2's own material revision, which "
             "differs from TBRB's 55 in nine separately-gated places.")

        sub_dirs = []
        resource_milo = (self.rb2_subdir_milo or "").strip()
        if resource_milo:
            sub_dirs = [resource_milo]
            _log(f"  ObjectDir subdir: {resource_milo}")
            if rb2_slot in RB2_SINGLE_FILE_SLOTS:
                _log(f"  NOTE: the subdir path is resolved relative to "
                     f"char/<gender>/outfits/{rb2_slot}/ - e.g. the shared palettes are "
                     f"'../../../colorpalettes.milo'. A path copied from a retail "
                     f"<base>/<base>_resource.milo was written for a file one folder deeper "
                     f"and will not resolve. Leave it blank for a self-contained item.")
        else:
            _log("  ObjectDir subdir: none (self-contained milo).")

        # --- Meshes -----------------------------------------------------------------
        # vertex_format='uncompressed' is what routes the rev-34 decisions: natural
        # bone/weight pairing and handedness in the vertex dedup key. See
        # collect_mesh_entries' docstring for why that is separate from `platform`.
        _log("--- Meshes ---")
        try:
            entries, materials_by_name, armatures_used = collect_mesh_entries(
                context, root_name, only_selected=self.only_selected,
                bone_axis_correction=self.bone_axis_correction,
                offset_multiply_order=self.offset_multiply_order,
                stock_reference_armature=None,
                platform='ps3',
                include_tangents=self.export_tangents,
                vertex_format='uncompressed')
        except BoneLimitExceeded as e:
            details = "; ".join(f"'{n}': {c} bones (max {MAX_BONES_PER_MESH})"
                                for n, c in e.offenders)
            _log(f"EXPORT FAILED: bone limit exceeded - {details}")
            self.report({'ERROR'},
                        f"Export blocked - exceeds the {MAX_BONES_PER_MESH}-bone-per-mesh "
                        f"limit: {details}. Split the offending mesh(es).")
            return {'CANCELLED'}
        except ValueError as e:
            _log(f"EXPORT FAILED: {e}")
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        if not entries:
            _log("EXPORT FAILED: no mesh objects found.")
            self.report({'ERROR'}, "No mesh objects found to export.")
            return {'CANCELLED'}

        # --- Bones ------------------------------------------------------------------
        _log("--- Bones (Trans) ---")
        bone_trans_entries = []
        if not armatures_used:
            _log("  No armature is bound to any exported mesh - writing a static milo "
                 "with no Trans entries and no skin weights.")
            self.report({'WARNING'},
                        "No armature found on the exported meshes - the milo will be "
                        "static (no bones, no skinning).")
        elif self.rb2_bone_export == 'all':
            if len(armatures_used) > 1:
                names = ", ".join(sorted(armatures_used))
                _log(f"EXPORT FAILED: meshes are bound to {len(armatures_used)} armatures "
                     f"({names}).")
                self.report({'ERROR'},
                            f"Meshes are bound to {len(armatures_used)} different armatures "
                            f"({names}). Bind them all to one rig - merging skeletons would "
                            f"silently drop bones.")
                return {'CANCELLED'}
            armature_obj = next(iter(armatures_used.values()))
            try:
                bone_trans_entries = build_all_bone_trans_entries(
                    armature_obj, root_name, label="RB2 skeleton")
            except ValueError as e:
                _log(f"EXPORT FAILED: {e}")
                self.report({'ERROR'}, str(e))
                return {'CANCELLED'}
        else:
            bone_trans_entries = build_armature_trans_entries(
                armatures_used, root_name, skip_skeleton_bones=True,
                label="RB2 custom bones")

        bone_trans_entries.sort(key=lambda e: e[0])

        # Every bone a mesh's bone list names must resolve at runtime. When the milo is
        # self-contained (no resource milo) an unresolved name has nothing to fall back
        # on, so check it here rather than letting it surface as a load failure.
        exported_bones = {b[0] for b in bone_trans_entries}
        referenced = set()
        for entry in entries:
            for (bone_name, _xfm) in entry[6]:
                referenced.add(bone_name)
        unresolved = sorted(referenced - exported_bones)
        if unresolved:
            if resource_milo:
                _log(f"  {len(unresolved)} bone(s) referenced by meshes are not in this "
                     f"milo and must come from '{resource_milo}': "
                     f"{', '.join(unresolved[:8])}"
                     f"{' ...' if len(unresolved) > 8 else ''}")
            else:
                _log(f"  WARNING: {len(unresolved)} bone(s) are referenced by mesh bone "
                     f"lists but are NOT exported and there is no resource milo to supply "
                     f"them:")
                for n in unresolved:
                    _log(f"    - {n}")
                self.report({'WARNING'},
                            f"{len(unresolved)} mesh-referenced bone(s) are missing from "
                            f"the milo (e.g. {unresolved[0]}). Switch RB2 Bones to "
                            f"'All bones', or set a resource milo. See the console.")
        else:
            _log(f"  All {len(referenced)} mesh-referenced bone(s) resolve within this milo.")

        # --- Materials & textures ---------------------------------------------------
        # Retail RB2 textures cap at 512 and bottom their mip chains out at a 16px
        # smaller dimension (RB2_TEX_MIP_FLOOR), the same as TBRB. Mips are forced on:
        # every retail texture ships a full chain, and a mip-less compressed surface is
        # a known cause of black/garbage rendering on these older Harmonix shader paths.
        _log("--- Materials & Textures ---")
        if report_material_version_problems(self, materials_by_name.values(), {'REV_47'},
                                            "Rock Band 2"):
            return {'CANCELLED'}
        materials, textures, _texture_images = gather_materials_and_textures(
            materials_by_name, max_tex_size=512,
            ignore_tex_size_limits=self.ignore_tex_size_limits,
            platform='ps3', generate_mips=True,
            mip_floor=RB2_TEX_MIP_FLOOR)
        for (mname, _msettings) in materials:
            _log(f"  Mat '{mname}' (revision {RB2_MAT_REVISION})")
        for (tname, tw, th, enc, bpp, _blk, nmips) in textures:
            _log(f"  Tex '{tname}': {tw}x{th} bpp={bpp} enc={enc} mipMaps={nmips}")
        if not materials:
            _log("  No materials on the exported meshes - geometry will render untextured.")
        if self.rb2_force_mat_defaults:
            _log("  RB2 material defaults are FORCED (retail render values). Blend, Z-mode, "
                 "base color and texture names still come from the authored material.")
        else:
            _log("  RB2 material defaults are OFF - every field comes from the Blender "
                 "material UI, which was authored against RB3's newer shader model.")

        # --- Write ------------------------------------------------------------------
        _log("--- Writing RB2 container ---")
        data = build_rb2_mesh_milo_bytes(
            root_name, entries, bone_trans_entries,
            materials=materials, textures=textures,
            sub_dirs=sub_dirs, sphere_base=None,
            write_tangents=self.export_tangents,
            platform='ps3',
            force_rb2_mat_defaults=self.rb2_force_mat_defaults)

        ok, detail = verify_rb2_milo_bytes(data)
        if ok:
            _log(f"  Structure check PASSED: {detail}")
        else:
            _log(f"  STRUCTURE CHECK FAILED: {detail}")
            self.report({'ERROR'},
                        f"The milo failed its own structure check ({detail}) - it was NOT "
                        f"written. This is an exporter bug; please report it.")
            return {'CANCELLED'}

        with open(self.filepath, 'wb') as f:
            f.write(data)

        total_verts = sum(len(e[4]) for e in entries)
        total_faces = sum(len(e[5]) for e in entries)
        summary = (f"Exported RB2 milo '{root_name}': {len(entries)} mesh(es), "
                   f"{len(bone_trans_entries)} bone(s), {len(materials)} material(s), "
                   f"{len(textures)} texture(s), {total_verts} verts, {total_faces} tris "
                   f"-> {self.filepath} ({len(data)} bytes)")
        if rb2_slot in RB2_SINGLE_FILE_SLOTS:
            summary += (f". Install in outfits/{rb2_slot}/gen/ and use item name "
                        f"'{root_name}'")
        _log(f"===== SUCCESS: {summary} =====")
        self.report({'INFO'}, summary)
        return {'FINISHED'}

    def _export_tbrb_meshes(self, context):
        """Export a TBRB MESH milo: meshes + materials + textures, flat (no LOD groups).
        The companion skeleton milo must be exported separately and installed alongside -
        this milo's only subdir reference points at it, and that's how bone names resolve."""
        import os

        base, ext = os.path.splitext(self.filepath)
        if self.platform == 'ps3':
            ext = '.milo_ps3'
        elif ext.lower() != '.milo_xbox':
            ext = '.milo_xbox'
        self.filepath = base + ext
        root_name = os.path.splitext(os.path.basename(self.filepath))[0]

        skeleton_milo = (self.tbrb_skeleton_milo or "").strip()
        if not skeleton_milo:
            skeleton_milo = f"{self.tbrb_beatle}_skeleton.milo" \
                if self.tbrb_beatle != 'custom' else "george_skeleton.milo"

        # Resolve the subdirectory list by milo kind. An OUTFIT milo references the base
        # head/hands milo + a shared outfit milo (and inherits the skeleton transitively);
        # a HEAD/HANDS milo references the skeleton milo directly. sphereBase is a real bone
        # in every retail mesh milo (bone_pelvis.mesh), never the project name.
        sphere_base = "bone_pelvis.mesh"
        if self.tbrb_test_hardcode_subdirs:
            # Isolation test: emit the EXACT subdirs from the retail cavern02 outfit milo,
            # so "are the subdirs the crash?" can be answered without any other variable.
            sub_dirs = ["../george_headhands_short.milo",
                        "../../shared/outfit/cavern02_share.milo"]
            _log("  TEST MODE: hardcoding retail cavern02 subdirs "
                 "(../george_headhands_short.milo, ../../shared/outfit/cavern02_share.milo).")
        elif self.tbrb_mesh_kind == 'outfit':
            base_milo = (self.tbrb_base_milo or "").strip() or "../george_headhands_long.milo"
            share_milo = (self.tbrb_share_milo or "").strip()
            sub_dirs = [base_milo] + ([share_milo] if share_milo else [])
            _log(f"  Outfit subdirs: {sub_dirs}")
        else:
            sub_dirs = [skeleton_milo]
            _log(f"  Head/hands subdir: {sub_dirs}")

        _log(f"===== Starting TBRB MESH export: '{root_name}' -> {self.filepath} "
             f"(platform={self.platform}, kind={self.tbrb_mesh_kind}) =====")
        _log(f"  sphereBase='{sphere_base}'")
        if self.platform != 'ps3':
            _log("  NOTE: PS3 is the verified TBRB target so far.")

        _log("--- Meshes ---")
        try:
            entries, materials_by_name, armatures_used = collect_mesh_entries(
                context, root_name, only_selected=self.only_selected,
                bone_axis_correction=self.bone_axis_correction,
                offset_multiply_order=self.offset_multiply_order,
                stock_reference_armature=None,
                platform=self.platform,
                include_tangents=self.export_tangents,
                vertex_format=_tbrb_vertex_format(self.platform))
        except BoneLimitExceeded as e:
            details = "; ".join(f"'{n}': {c} bones (max {MAX_BONES_PER_MESH})"
                                 for n, c in e.offenders)
            _log(f"EXPORT FAILED: bone limit exceeded - {details}")
            self.report({'ERROR'},
                        f"Export blocked - exceeds the {MAX_BONES_PER_MESH}-bone-per-mesh "
                        f"limit (this crashes the game): {details}.")
            return {'CANCELLED'}
        except ValueError as e:
            _log(f"EXPORT FAILED: {e}")
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        if not entries:
            _log("EXPORT FAILED: no mesh objects found.")
            self.report({'ERROR'}, "No mesh objects found to export.")
            return {'CANCELLED'}

        if not self.export_tangents:
            _log("  WARNING: tangents are DISABLED. At mesh revision 33 tangents are plain "
                 "floats and are written correctly, so there's no reason to turn them off "
                 "here - normal maps will render FLAT without them.")

        _log("--- Materials & Textures ---")
        # mip_floor=16: every retail TBRB texture bottoms out at a 16px smaller dimension,
        # never 4. generate_mips is forced on - retail ships full chains for every texture.
        if report_material_version_problems(self, materials_by_name.values(), {'REV_55'},
                                            "The Beatles: Rock Band"):
            return {'CANCELLED'}
        materials, textures, _texture_images = gather_materials_and_textures(
            materials_by_name, max_tex_size=512,
            ignore_tex_size_limits=self.ignore_tex_size_limits,
            platform=self.platform, generate_mips=True,
            mip_floor=TBRB_TEX_MIP_FLOOR)
        for (tname, tw, th, enc, bpp, _blk, nmips) in textures:
            _log(f"  Tex '{tname}': {tw}x{th} bpp={bpp} enc={enc} mipMaps={nmips}")

        _log("--- Writing mesh container ---")
        data = build_tbrb_mesh_milo_bytes(
            root_name, entries, materials, textures,
            skeleton_milo_name=skeleton_milo,
            platform=self.platform, write_tangents=self.export_tangents,
            sub_dirs=sub_dirs, sphere_base=sphere_base,
            force_tbrb_mat_defaults=self.tbrb_force_mat_defaults)

        with open(self.filepath, 'wb') as f:
            f.write(data)

        total_verts = sum(len(e[4]) for e in entries)
        total_faces = sum(len(e[5]) for e in entries)
        summary = (f"Exported TBRB mesh milo '{root_name}': {len(entries)} mesh(es), "
                   f"{len(materials)} material(s), {len(textures)} texture(s), "
                   f"{total_verts} verts, {total_faces} tris -> {self.filepath} "
                   f"({len(data)} bytes)")
        _log(f"===== SUCCESS: {summary} =====")
        self.report({'INFO'}, summary)
        return {'FINISHED'}

    def _export_tbrb_custom_song_assets(self, context):
        """Export loose standalone .mesh / .mat / .tex files (no milo container).

        The TBRB custom-song community loads models by dropping loose milo assets into an
        'extras' folder that the packaging tool mounts into $world, then wiring them in with
        song.dta scripting (set_trans_parent onto a bone, add_object into a draw group,
        set diffuse_tex to rebind textures). This export produces exactly those loose files:
        one .mesh per Blender mesh, one .mat per material, one .tex per texture, each a
        complete standalone asset (revision + body + 0xADDEADDE), written into the folder the
        user picked in the export dialog. No directory container, no LOD groups, no subdir
        references - the packaging tool and the DTA do the assembly.

        Assets are written at the TBRB revisions (mesh 34, mat 55, tex 10) so they match what
        a TBRB milo carries and load the same way when mounted. The per-object 'Milo Object >
        Trans Parent' setting is honoured: if set, that mesh's RndTrans parentObj is baked to
        the named in-game bone (e.g. bone_piano_base.mesh), so the asset rides that bone the
        instant it loads without the DTA needing a set_trans_parent call."""
        import os

        out_dir = os.path.dirname(self.filepath)
        if not out_dir:
            out_dir = os.getcwd()

        _log(f"===== Starting TBRB CUSTOM SONG ASSET export (loose files) -> {out_dir} "
             f"(platform={self.platform}) =====")
        if self.platform != 'ps3':
            _log("  NOTE: PS3 is the verified TBRB target so far.")

        _log("--- Meshes ---")
        # root_name is only used as the default Trans parent for meshes with no per-object
        # override. For a loose asset there is no milo root dir to parent to, so default to
        # empty - a mesh with no explicit parent stays unparented until the DTA wires it in,
        # exactly like the community's existing set_trans_parent workflow. A per-object Trans
        # Parent override (e.g. bone_piano_base.mesh) replaces this.
        loose_root = ""
        try:
            entries, materials_by_name, armatures_used = collect_mesh_entries(
                context, loose_root, only_selected=self.only_selected,
                bone_axis_correction=self.bone_axis_correction,
                offset_multiply_order=self.offset_multiply_order,
                stock_reference_armature=None,
                platform=self.platform,
                include_tangents=self.export_tangents,
                vertex_format=_tbrb_vertex_format(self.platform))
        except BoneLimitExceeded as e:
            details = "; ".join(f"'{n}': {c} bones (max {MAX_BONES_PER_MESH})"
                                 for n, c in e.offenders)
            _log(f"EXPORT FAILED: bone limit exceeded - {details}")
            self.report({'ERROR'},
                        f"Export blocked - exceeds the {MAX_BONES_PER_MESH}-bone-per-mesh "
                        f"limit (this crashes the game): {details}.")
            return {'CANCELLED'}
        except ValueError as e:
            _log(f"EXPORT FAILED: {e}")
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        if not entries:
            _log("EXPORT FAILED: no mesh objects found.")
            self.report({'ERROR'}, "No mesh objects found to export.")
            return {'CANCELLED'}

        if not self.export_tangents:
            _log("  WARNING: tangents are DISABLED - normal maps will render FLAT.")

        _log("--- Materials & Textures ---")
        if report_material_version_problems(self, materials_by_name.values(),
                                            {'REV_55', 'REV_28_TBRB'},
                                            "a TBRB custom song asset"):
            return {'CANCELLED'}
        materials, textures, texture_images = gather_materials_and_textures(
            materials_by_name, max_tex_size=512,
            ignore_tex_size_limits=self.ignore_tex_size_limits,
            platform=self.platform, generate_mips=True,
            mip_floor=TBRB_TEX_MIP_FLOOR)

        # --- write each asset as its own loose file ---
        written = []

        def _safe_filename(name):
            # Entry names already carry the extension (.mesh/.mat/.tex) and are sanitized to
            # milo-symbol-safe characters, which are also filesystem-safe. Guard anyway.
            return name.replace("/", "_").replace("\\", "_")

        _log("--- Writing loose assets ---")
        # Textures first (materials reference them by name; order on disk doesn't matter to
        # the game, but writing them first keeps the log readable).
        write_png = (self.custom_song_texture_format == 'png')
        for (tname, tw, th, enc, bpp, blk, nmips) in textures:
            if write_png:
                # Source .png: hand the compiled-name entry a .png extension instead, and
                # write real image bytes via Blender's own PNG writer rather than this
                # exporter's compiled RndTex/DXT format. The .mat still references
                # '<name>.tex' (unchanged) - that's the name the song compiler's own
                # PNG -> .tex conversion is expected to produce.
                png_name = tname[:-4] + ".png" if tname.lower().endswith(".tex") else tname + ".png"
                path = os.path.join(out_dir, _safe_filename(png_name))
                image = texture_images.get(tname)
                if image is None:
                    _log(f"  Tex  '{tname}': FAILED - no source image found for PNG export, "
                         f"skipping.")
                    self.report({'WARNING'}, f"Could not export '{tname}' as PNG - "
                                              f"source image not found.")
                    continue
                pw, ph = export_texture_as_png(image, path, max_size=512,
                                                ignore_size_limits=self.ignore_tex_size_limits)
                written.append(path)
                _log(f"  Tex  '{tname}': {pw}x{ph} -> '{os.path.basename(path)}' (png, "
                     f"{os.path.getsize(path)} bytes)")
            else:
                w = MiloWriter(big_endian=True)
                write_tbrb_rnd_tex(w, tw, th, enc, bpp, blk,
                                    external_path="", platform=self.platform, num_mips=nmips)
                path = os.path.join(out_dir, _safe_filename(tname))
                with open(path, 'wb') as f:
                    f.write(w.buf)
                written.append(path)
                _log(f"  Tex  '{tname}': {tw}x{th} bpp={bpp} enc={enc} mipMaps={nmips} "
                     f"-> {len(w.buf)} bytes")

        default_rev28 = (self.custom_song_mat_revision == 'rev28')
        for (mat_entry_name, settings) in materials:
            w = MiloWriter(big_endian=True)
            # A material's own Material Version wins over the export option.
            version = settings.get('material_version', 'AUTO')
            use_rev28_mat = (version == 'REV_28_TBRB' or
                             (version == 'AUTO' and default_rev28))
            if use_rev28_mat:
                write_tbrb_custom_song_rnd_mat(w, settings, standalone=True)
            else:
                write_tbrb_rnd_mat(w, settings, standalone=True,
                                    force_tbrb_defaults=self.tbrb_force_mat_defaults)
            path = os.path.join(out_dir, _safe_filename(mat_entry_name))
            with open(path, 'wb') as f:
                f.write(w.buf)
            written.append(path)
            rev_note = "rev 28" if use_rev28_mat else "rev 55"
            _log(f"  Mat  '{mat_entry_name}' ({rev_note}): -> {len(w.buf)} bytes")

        for (entry_name, local_xfm, world_xfm, parent_obj, vertices, faces,
             bone_transforms, mat_name, needs_ao_calc) in entries:
            w = MiloWriter(big_endian=True)
            write_tbrb_rnd_mesh(w, entry_name, local_xfm, world_xfm, parent_obj,
                                 vertices, faces, mat_name=mat_name,
                                 bone_transforms=bone_transforms,
                                 force_white_vertex_color=needs_ao_calc,
                                 write_tangents=self.export_tangents)
            path = os.path.join(out_dir, _safe_filename(entry_name))
            with open(path, 'wb') as f:
                f.write(w.buf)
            written.append(path)
            parent_note = f", parent '{parent_obj}'" if parent_obj else ", no parent (wire in via DTA)"
            _log(f"  Mesh '{entry_name}': {len(vertices)} verts, {len(faces)} tris"
                 f"{parent_note} -> {len(w.buf)} bytes")

        summary = (f"Exported {len(entries)} loose .mesh, {len(materials)} .mat, "
                   f"{len(textures)} .tex file(s) -> {out_dir}")
        _log(f"===== SUCCESS: {summary} =====")
        self.report({'INFO'}, summary)
        return {'FINISHED'}

    def _resolve_tbrb_armature(self, context):
        """Resolve EXACTLY ONE armature to build the skeleton from, and say which.

        A skeleton milo is one skeleton. Silently merging every armature in the scene is how
        bones go missing: the merge de-duplicates by name, so a stale `Armature_old` sitting
        in the file can shadow the live rig's bones. Preference order is explicit name ->
        active object -> selected -> the scene's only armature. Anything ambiguous is an
        error the user resolves, not a guess.

        Returns (armature_object, error_message)."""
        scene_arms = [o for o in context.scene.objects if o.type == 'ARMATURE']
        if not scene_arms:
            return None, ("No armature found in the scene. A TBRB skeleton milo is built "
                          "from an armature's bones.")

        wanted = (self.tbrb_armature or "").strip()
        if wanted:
            for o in scene_arms:
                if o.name == wanted:
                    return o, None
            return None, (f"Armature '{wanted}' not found. Available: "
                          f"{', '.join(o.name for o in scene_arms)}")

        active = getattr(context.view_layer.objects, "active", None)
        if active is not None and active.type == 'ARMATURE':
            return active, None

        selected = [o for o in getattr(context, "selected_objects", []) or []
                    if o.type == 'ARMATURE']
        if len(selected) == 1:
            return selected[0], None
        if len(selected) > 1:
            return None, (f"{len(selected)} armatures selected. Select just one, make it "
                          f"active, or name it in 'Skeleton Armature'.")

        if len(scene_arms) == 1:
            return scene_arms[0], None
        return None, (f"The scene has {len(scene_arms)} armatures "
                      f"({', '.join(o.name for o in scene_arms)}). Make the one you want "
                      f"active, or name it in 'Skeleton Armature' - merging them would "
                      f"silently drop bones.")

    def _export_tbrb(self, context):
        """The Beatles: Rock Band export dispatch. Currently only the SKELETON milo
        (bones + collision) is implemented; the mesh milo is the next phase."""
        import os

        if self.platform not in ('xbox360', 'ps3'):
            self.report({'ERROR'}, "TBRB export supports Platform = PS3 (preferred) or "
                                    "Xbox 360.")
            return {'CANCELLED'}

        # Custom Song Asset export produces loose .mesh/.mat/.tex files regardless of the
        # TBRB Milo (skeleton/meshes) selector - it never builds a container.
        if self.milo_type == 'custom_song_asset':
            return self._export_tbrb_custom_song_assets(context)

        if self.tbrb_target == 'meshes':
            return self._export_tbrb_meshes(context)

        # Normalize output extension to the platform, then apply the Beatle filename.
        base, ext = os.path.splitext(self.filepath)
        if self.platform == 'ps3':
            ext = '.milo_ps3'
        elif ext.lower() not in ('.milo_xbox',):
            ext = '.milo_xbox'
        if self.tbrb_beatle != 'custom':
            base = os.path.join(os.path.dirname(base), f"{self.tbrb_beatle}_skeleton")
        self.filepath = base + ext
        root_name = os.path.splitext(os.path.basename(self.filepath))[0]

        _log(f"===== Starting TBRB SKELETON export: '{root_name}' -> {self.filepath} "
             f"(platform={self.platform}, beatle={self.tbrb_beatle}) =====")
        if self.platform != 'ps3':
            _log("  NOTE: exporting for Xbox 360, but TBRB isn't testable on Xenia/360 yet - "
                 "PS3 is the verified target.")

        armature_obj, err = self._resolve_tbrb_armature(context)
        if armature_obj is None:
            _log(f"EXPORT FAILED: {err}")
            self.report({'ERROR'}, err)
            return {'CANCELLED'}
        armatures_used = {armature_obj.name: armature_obj}
        _log(f"Skeleton armature: '{armature_obj.name}'")

        _log("--- Skeleton bones (Trans) ---")
        # EVERY bone, unconditionally. A skeleton milo IS the skeleton: unweighted driver and
        # facial bones (creases, footik, head_lookat, eyes) are resolved by name at runtime and
        # a missing one crashes on song start.
        try:
            bone_trans_entries = build_all_bone_trans_entries(
                armature_obj, root_name, label="TBRB skeleton")
        except ValueError as e:
            _log(f"EXPORT FAILED: {e}")
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        # Sort alphabetically to match how the retail skeleton is laid out (order is
        # name-resolved at runtime, so this is convention/tidiness, not correctness).
        bone_trans_entries.sort(key=lambda e: e[0])
        if not bone_trans_entries:
            _log("EXPORT FAILED: armature has no bones to export.")
            self.report({'ERROR'}, "The armature has no bones to export.")
            return {'CANCELLED'}

        # --- Bone completeness check against the retail skeleton -------------------
        # A skeleton milo missing bones LOADS FINE and then crashes once a song starts,
        # because the animation/look-at systems resolve driver bones by name and the retail
        # meshes' inverse-bind matrices are baked against the full bone set. Warn loudly.
        exported_bone_names = {b[0] for b in bone_trans_entries}
        missing_bones = sorted(TBRB_REFERENCE_SKELETON_BONES - exported_bone_names)
        if missing_bones:
            _log(f"  WARNING: {len(missing_bones)} bone(s) present in the retail TBRB "
                 f"skeleton are MISSING from this armature:")
            for n in missing_bones:
                _log(f"    - {n}")
            _log("  Missing driver bones (footik / head_lookat / eyes) are a known cause of "
                 "a crash on song start. Re-import the armature so it carries every bone.")
            self.report({'WARNING'},
                        f"{len(missing_bones)} retail bone(s) missing from the armature "
                        f"(e.g. {', '.join(missing_bones[:3])}) - this commonly crashes on "
                        f"song start. See the system console for the full list.")
        else:
            _log("  Bone check: armature contains every bone the retail TBRB skeleton has.")
        extra_bones = sorted(exported_bone_names - TBRB_REFERENCE_SKELETON_BONES)
        # A bone whose name is one ".mesh" away from a retail bone is almost always a typo,
        # not a custom bone. It's a silent double failure: the vertex group (named with the
        # suffix) never binds to the bone, AND the exported Trans has a name nothing in the
        # game looks up - so the bone is effectively still missing.
        suffix_typos = [n for n in extra_bones
                        if f"{n}.mesh" in TBRB_REFERENCE_SKELETON_BONES]
        if suffix_typos:
            _log(f"  WARNING: {len(suffix_typos)} bone(s) look like they are missing the "
                 f"'.mesh' suffix:")
            for n in suffix_typos:
                _log(f"    - '{n}'  should probably be  '{n}.mesh'")
            _log("  Rename these in Blender. As-is the vertex group (which DOES carry the "
                 "suffix) won't bind to the bone, and the game won't find the bone either.")
            self.report({'WARNING'},
                        f"{len(suffix_typos)} bone(s) appear to be missing the '.mesh' "
                        f"suffix (e.g. '{suffix_typos[0]}' -> '{suffix_typos[0]}.mesh'). "
                        f"See the system console.")
        other_extra = [n for n in extra_bones if n not in suffix_typos]
        if other_extra:
            _log(f"  NOTE: {len(other_extra)} bone(s) are not in the retail skeleton "
                 f"(custom bones are fine, but typos here silently do nothing): "
                 f"{', '.join(other_extra)}")

        # --- Repair origin-collapsed driver bones from a reference skeleton ---------
        if self.tbrb_repair_degenerate_bones and self.tbrb_reference_skeleton_milo:
            ref_path = bpy.path.abspath(self.tbrb_reference_skeleton_milo)
            _log(f"--- Collapsed-bone repair (reference: {ref_path}) ---")
            reference_trans = _read_skeleton_milo_trans(ref_path)
            if not reference_trans:
                _log("  WARNING: could not parse the reference skeleton milo (wrong file, "
                     "compressed, or non-PS3). No repair applied.")
                self.report({'WARNING'},
                            "Reference skeleton milo could not be parsed - collapsed-bone "
                            "repair was skipped. See the system console.")
            else:
                before = {b[0]: _trans_world_translation(b[1:]) for b in bone_trans_entries}
                bone_trans_entries, repaired = repair_degenerate_skeleton_bones(
                    bone_trans_entries, reference_trans, root_name)
                if repaired:
                    _log(f"  Repaired {len(repaired)} origin-collapsed driver bone(s) from the "
                         f"reference skeleton:")
                    after = {b[0]: _trans_world_translation(b[1:]) for b in bone_trans_entries}
                    for n in repaired:
                        bx = before.get(n, (0, 0, 0)); ax = after.get(n, (0, 0, 0))
                        _log(f"    {n:28s} world ({bx[0]:+.3f},{bx[1]:+.3f},{bx[2]:+.3f}) "
                             f"-> ({ax[0]:+.3f},{ax[1]:+.3f},{ax[2]:+.3f})")
                    self.report({'INFO'},
                                f"Repaired {len(repaired)} collapsed driver bone(s) from the "
                                f"reference skeleton.")
                else:
                    _log("  No origin-collapsed bones found - nothing to repair (rig is clean "
                         "or bones already positioned).")
        elif self.tbrb_repair_degenerate_bones:
            _log("--- Collapsed-bone repair: ENABLED but no Reference Skeleton Milo set - "
                 "skipped. Point it at the vanilla george_skeleton.milo_ps3 to enable. ---")

        # --- Collision volumes ------------------------------------------------------
        if self.tbrb_standard_collisions:
            char_collide_entries = build_tbrb_standard_collision_entries(exported_bone_names)
            _log(f"--- Collision volumes (CharCollide) ---\n"
                 f"Emitting the {len(char_collide_entries)} retail TBRB head/neck volume(s) "
                 f"(byte-exact copies of george's, including local transforms):")
        else:
            char_collide_entries = build_char_collide_entries(armatures_used, root_name)
            _log("--- Collision volumes (CharCollide) ---\n"
                 "Using per-bone authored volumes (retail standard volumes are OFF).")
        char_collide_entries.sort(key=lambda e: e[0])
        if char_collide_entries:
            for ename, coll in char_collide_entries:
                _log(f"  {ename}: shape={coll['shape']} r0={coll['radius0']} "
                     f"-> parent '{coll['parent']}'")
        else:
            _log("  NONE. The retail george skeleton ships 4 (face/forehead/head/neck); "
                 "hair and cloth in the outfit milo collide against these by name.")

        _log("--- Writing skeleton container ---")
        data = build_tbrb_skeleton_milo_bytes(root_name, bone_trans_entries,
                                               char_collide_entries)
        with open(self.filepath, 'wb') as f:
            f.write(data)

        summary = (f"Exported TBRB skeleton '{root_name}': {len(bone_trans_entries)} bone(s), "
                   f"{len(char_collide_entries)} collision volume(s) -> {self.filepath} "
                   f"({len(data)} bytes)")
        _log(f"===== SUCCESS: {summary} =====")
        self.report({'INFO'}, summary)
        return {'FINISHED'}

    def execute(self, context):
        if self.game == 'tbrb':
            return self._export_tbrb(context)
        if self.game == 'rb2':
            return self._export_rb2(context)
        if self.game == 'gh2':
            return self._export_gh2(context)
        if self.game not in ('rb3', 'dc1', 'dc3'):
            self.report(
                {'ERROR'},
                "Only Game=Rock Band 3, Rock Band 2, The Beatles: Rock Band, Dance "
                "Central 1 and Dance Central 3 are implemented so far."
            )
            return {'CANCELLED'}
        if self.platform not in ('xbox360', 'ps3'):
            self.report(
                {'ERROR'},
                "Only Platform=Xbox 360 and PS3 are implemented so far."
            )
            return {'CANCELLED'}
        if self.game in ('dc1', 'dc3') and self.platform != 'xbox360':
            self.report(
                {'ERROR'},
                "Dance Central was an Xbox 360 exclusive - set Platform to Xbox 360."
            )
            return {'CANCELLED'}
        if self.milo_type == 'custom_song_asset':
            self.report(
                {'ERROR'},
                "Type=Custom Song Asset is for The Beatles: Rock Band only - set Game to "
                "The Beatles: Rock Band."
            )
            return {'CANCELLED'}
        if self.milo_type not in ('other', 'character', 'instrument'):
            self.report(
                {'ERROR'},
                "Type=Venue isn't implemented yet - only Other, Character, and Instrument."
            )
            return {'CANCELLED'}

        import os
        # Normalize the output extension to match the target platform. ExportHelper's
        # fixed filename_ext is .milo_xbox; swap it to .milo_ps3 for PS3 so the file
        # name reflects what it actually is (and so MiloLib/tools pick the right platform).
        base, ext = os.path.splitext(self.filepath)
        if self.platform == 'ps3' and ext.lower() in ('.milo_xbox', ''):
            self.filepath = base + '.milo_ps3'
        elif self.platform == 'xbox360' and ext.lower() == '.milo_ps3':
            self.filepath = base + '.milo_xbox'

        root_name = os.path.splitext(os.path.basename(self.filepath))[0]

        _log(f"===== Starting Milo export: '{root_name}' -> {self.filepath} "
             f"(type={self.milo_type}, platform={self.platform}, game={self.game}) =====")

        stock_ref_arm = None
        if self.stock_rest_offsets:
            stock_ref_arm = _resolve_stock_reference_armature(
                context, self.reference_armature, self.only_selected)
            if stock_ref_arm is not None:
                _log(f"Stock-rest offsets ON - reading bind rest from reference armature "
                     f"'{stock_ref_arm.name}'")
            else:
                _log("Stock-rest offsets ON but no reference armature could be resolved - "
                     "falling back to the deform rig's own rest (no change). Name one in "
                     "'Stock Reference Armature', or add a pristine base-skeleton copy.")
                self.report({'WARNING'},
                            "Stock-rest offsets: no reference armature found; used the "
                            "deform rig's rest instead (see the export log).")

        if self.export_tangents:
            if self.platform == 'ps3':
                _log("Vertex tangents: ENABLED - real per-vertex tangents will be written. "
                     "PS3's 11-11-10 tangent has no W, so per-vertex handedness isn't stored; "
                     "normal-map detail may invert on mirrored UV islands.")
            else:
                _log("Vertex tangents: ENABLED - real per-vertex tangents (with raw Blender "
                     "handedness) will be written; tangent + handedness included in the vertex "
                     "dedup key.")
        else:
            _log("Vertex tangents: DISABLED - writing zero tangents. Normal maps will render "
                 "FLAT (degenerate TBN basis). Only use this to A/B compare.")

        _log("--- Meshes ---")
        try:
            entries, materials_by_name, armatures_used = collect_mesh_entries(
                context, root_name, only_selected=self.only_selected,
                bone_axis_correction=self.bone_axis_correction,
                offset_multiply_order=self.offset_multiply_order,
                stock_reference_armature=stock_ref_arm,
                platform=self.platform,
                include_tangents=self.export_tangents)
        except BoneLimitExceeded as e:
            details = "; ".join(f"'{name}': {count} bones (max {MAX_BONES_PER_MESH})"
                                 for name, count in e.offenders)
            _log(f"EXPORT FAILED: bone limit exceeded - {details}")
            self.report(
                {'ERROR'},
                f"Export blocked - exceeds the {MAX_BONES_PER_MESH}-bone-per-mesh "
                f"limit (this crashes the game): {details}. Split the offending "
                f"mesh(es) into separate objects so each stays under the limit."
            )
            return {'CANCELLED'}
        except ValueError as e:
            _log(f"EXPORT FAILED: {e}")
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        if not entries:
            _log("EXPORT FAILED: no mesh objects found in the scene to export.")
            self.report({'WARNING'}, "No mesh objects found in the scene to export.")
            return {'CANCELLED'}

        bone_trans_entries = []
        emitted_bone_names = set()
        # DC1 has NO shared skeleton milo - the character must carry its own complete bone
        # hierarchy - so armature export is forced on and nothing is filtered out. This
        # matters a lot: RB3_SKELETON_BONES contains 490 RB3 bone names, and DC1 uses the
        # same Harmonix naming convention, so the RB3 filter would silently drop ~100 of a
        # DC1 character's ~136 bones and ship a nearly-empty skeleton.
        force_full_armature = (self.game in ('dc1', 'dc3'))
        # Hair physics bones: whether their local rotation gets flattened to identity.
        # Driven by the per-game table in physics_exporter (HAIR_GAME_PROFILES) so each
        # game's .hair quirks live in one place - see that table for the invariant this
        # has to preserve and which retail files it was checked against.
        zero_hair_rotation = hair_profile_for_game(self.game)['zero_rotation']
        want_armature = (self.export_armature or force_full_armature)
        if want_armature and self.milo_type in ('character', 'instrument') and armatures_used:
            _log("--- Armature ---")
            if force_full_armature and not self.export_armature:
                _log("  DC1: forcing armature export on (DC1 characters must embed their "
                     "own skeleton).")
            # IMPORTANT: RB3_SKELETON_BONES is the COMBINED RB3 skeleton and it INCLUDES
            # the guitar rig bones (bone_target_strum.mesh, spot_neck_fret01.mesh, etc.).
            # For an RB3 character we skip those names because char_shared.milo already
            # provides them - but an instrument does NOT get char_shared, and neither does
            # a DC1 character, so for those we must NOT skip or the rig comes out empty.
            skip_shared = (self.milo_type == 'character' and not force_full_armature)
            # Hair physics bones are emitted by a separate pass further down so that the
            # rotation treatment applied to them stays in sync with the matrices written
            # into the .hair file. The hard rule (byte-verified against retail files) is
            # that a strand's base/root matrix must EQUAL its root bone's Trans local
            # rotation. Two settings satisfy that; mixing them is what twists strands:
            #   RB3/TBRB - zero the bones' rotation and write identity matrices.
            #   DC1/DC3  - keep the bones' real rotation and write the real matrix, which
            #              is what retail Dance Central ships and what preserves the
            #              orientations the rig was authored with. Zeroing here instead
            #              visibly collapses every physics bone onto its parent's
            #              direction, which is wrong for these games.
            # Either way the bones must not be claimed by the general pass below with
            # untracked rotation, or the two sides silently disagree.
            hair_bones_reserved = set()
            if (self.export_hair and self.game in HAIR_EXPORT_GAMES
                    and self.milo_type in ('character', 'instrument')
                    and armatures_used):
                hair_bones_reserved = _hair_bone_names(armatures_used)
                if hair_bones_reserved:
                    _log(f"  Holding back {len(hair_bones_reserved)} hair physics bone(s) "
                         f"from the general armature pass - they are emitted separately "
                         f"with rotation handling matched to the .hair matrices "
                         f"({'zeroed' if zero_hair_rotation else 'real rotations kept'}).")
            bone_trans_entries = build_armature_trans_entries(
                armatures_used, root_name, skip_skeleton_bones=skip_shared,
                exclude_bones=hair_bones_reserved,
                label=("DC1 armature (all bones)" if force_full_armature else
                       "instrument armature" if self.milo_type == 'instrument' else "armature"))
            emitted_bone_names = {b[0] for b in bone_trans_entries}
            if force_full_armature:
                total_bones = sum(len(a.data.bones) for a in armatures_used.values())
                # Hair bones held back above are emitted by the zero_rotation pass, so
                # they aren't missing - just counted in the other pass.
                expected = total_bones - len(hair_bones_reserved)
                _log(f"  DC1: emitted {len(bone_trans_entries)} of {expected} armature "
                     f"bone(s) as Trans entries (no skeleton filtering applied"
                     f"{f'; {len(hair_bones_reserved)} hair bone(s) deferred' if hair_bones_reserved else ''}).")
                if len(bone_trans_entries) != expected:
                    _log(f"  WARNING: {expected - len(bone_trans_entries)} bone(s) were "
                         f"not emitted - duplicates across armatures are only written once.")

        char_mesh_hide_entries = []
        if self.hide_head and self.milo_type == 'character':
            hide_entry_name = f"{sanitize_milo_name(root_name)}.hide"
            _log(f"--- CharMeshHide ---\nExporting '{hide_entry_name}' "
                 f"(HIDE_HEAD flag, untested in RB3, hides list empty)...")
            char_mesh_hide_entries = [
                (hide_entry_name, CharMeshHideOptions.HIDE_HEAD, [])
            ]
            _log(f"  Exported '{hide_entry_name}'.")

        char_hair_entries = []
        if self.export_hair and self.game not in HAIR_EXPORT_GAMES:
            _log("  .hair export skipped: only Rock Band 3 and Dance Central 1 are "
                 "supported (CharHair revision 11).")
        if self.export_hair and self.game in HAIR_EXPORT_GAMES \
                and self.milo_type in ('character', 'instrument') and armatures_used:
            _log("--- CharHair (.hair) ---")
            char_hair_entries = build_char_hair_entries(armatures_used, root_name,
                                                        zero_rotation=zero_hair_rotation)
            for (hair_entry_name, hair_settings, strands) in char_hair_entries:
                total_points = sum(len(s['points']) for s in strands)
                _log(f"Created CharHair '{hair_entry_name}': {len(strands)} strand(s), "
                     f"hair flags {hair_settings.get('hair_flags', 0)}, "
                     f"{total_points} point(s) total, simulate={hair_settings['simulate']}, "
                     f"wind={hair_settings['wind']}.")
                for s in strands:
                    _log(f"  Strand root '{s['root']}': "
                         f"{' -> '.join(p['bone'] for p in s['points'])}")
            if not char_hair_entries:
                _log("  No CharHair exported (no armature had 'Export CharHair' enabled "
                     "with at least one strand).")
            else:
                # A .hair file drives bones by name, so those bones MUST exist as real
                # Trans entries in the milo or the hair has nothing to move. Emit Trans
                # entries for exactly the hair physics bones (skipping any bone already
                # emitted above by Export Armature). This is what the glTFMilo CLI does
                # automatically when it imports the armature.
                hair_bones = _hair_bone_names(armatures_used)
                hair_bones_to_emit = hair_bones - emitted_bone_names
                if hair_bones_to_emit:
                    # For RB3 characters, base-skeleton hair bones come from
                    # char_shared.milo, so they're skipped (skip_skeleton_bones=True).
                    # Instruments get colorpalettes.milo and DC1 characters get no shared
                    # skeleton at all, so both must emit every hair bone verbatim - even
                    # ones whose names appear in the combined RB3_SKELETON_BONES list.
                    skip_shared = (self.milo_type == 'character' and not force_full_armature)
                    _log(f"--- Hair physics bones (Trans) ---\n"
                         f"Emitting up to {len(hair_bones_to_emit)} hair bone(s) as Trans "
                         f"entries so the .hair file has bones to drive.")
                    hair_bone_entries = build_armature_trans_entries(
                        armatures_used, root_name, only_bones=hair_bones_to_emit,
                        skip_skeleton_bones=skip_shared, label="hair bones",
                        zero_rotation=zero_hair_rotation)
                    for entry in hair_bone_entries:
                        _log(f"  Bone '{entry[0]}' -> parent '{entry[3]}'")
                    bone_trans_entries = bone_trans_entries + hair_bone_entries
                    emitted_bone_names |= {b[0] for b in hair_bone_entries}
                    if skip_shared:
                        # Only relevant for characters - flag base-skeleton hair bones that
                        # weren't re-emitted (they should already exist in the shared armature).
                        skipped = hair_bones & RB3_SKELETON_BONES
                        if skipped:
                            _log(f"  NOTE: {len(skipped)} hair bone(s) match base-skeleton "
                                 f"names and were not re-emitted (they should already exist "
                                 f"in the shared armature): {', '.join(sorted(skipped))}")

        outfit_config_entries = []
        if self.milo_type == 'instrument':
            # An instrument MUST carry an OutfitConfig or the game hard-asserts (crashes)
            # when you select it and the customize/color panel loads
            # (ChooseColorPanel::Load -> MILO_ASSERT(mCurrentOutfitConfig, 0x21)). The game
            # looks it up by an INSTRUMENT-SPECIFIC name, not always "guitar.cfg": ClosetMgr
            # calls GetConfigNameFromAssetType, which maps guitar->guitar.cfg, bass->bass.cfg,
            # drum->drum.cfg (confirmed in the RB3 decomp and by byte-diffing a real vanilla
            # bass, which carries bass.cfg). Emitting the wrong name (e.g. guitar.cfg on a
            # bass) reproduces the exact crash-on-select. We emit a minimal dummy config for
            # now; real color palettes / mat swaps can be authored into it later.
            cfg_name = INSTRUMENT_CFG_NAMES.get(self.instrument_type, "guitar.cfg")
            outfit_config_entries = [(cfg_name, (0, 1, 2), True)]
            _log(f"--- OutfitConfig (.cfg) ---\nEmitting dummy '{cfg_name}' for "
                 f"instrument_type='{self.instrument_type}' (colors=[0,1,2], computeAO=True, "
                 f"all lists empty) so the instrument doesn't crash on select.")

        # CharCollide (.coll) volumes - gathered from any bone with collision enabled in
        # the Bone properties "Rock Band Collision Setup" panel. Independent of the export type; if a
        # bone has a volume authored, it gets emitted.
        char_collide_entries = []
        if armatures_used:
            char_collide_entries = build_char_collide_entries(armatures_used, root_name)
            if char_collide_entries:
                _log(f"--- CharCollide (.coll) ---\nEmitting {len(char_collide_entries)} "
                     f"collision volume(s):")
                for ename, coll in char_collide_entries:
                    _log(f"  {ename}: shape={coll['shape']} r0={coll['radius0']} "
                         f"r1={coll['radius1']} l0={coll['length0']} l1={coll['length1']} "
                         f"-> parent '{coll['parent']}'")

        # DC1 donor handling. Two modes:
        #   inject_meshes - rebuild the DONOR with its meshes swapped for ours, keeping
        #                   everything else byte-identical (this bypasses build_milo_bytes
        #                   entirely, so none of our directory-body assumptions apply).
        #   charclipset   - build fresh as usual, copying only the donor's CharClipSet.
        raw_entries = []
        donor_path = None
        if self.game in ('dc1', 'dc3') and self.donor_milo:
            import os as _os
            donor_path = bpy.path.abspath(self.donor_milo)
            if not _os.path.isfile(donor_path):
                _log(f"EXPORT FAILED: donor milo not found: {donor_path}")
                self.report({'ERROR'}, f"Donor milo not found: {donor_path}")
                return {'CANCELLED'}
        elif self.game in ('dc1', 'dc3'):
            _log("No donor milo set - exporting a fresh milo with no donor data.")

        if self.game == 'dc3' and donor_path and self.donor_mode == 'inject_meshes':
            self.report(
                {'ERROR'},
                "DC3 donor support currently covers 'Copy CharClipSet Only'. Mesh "
                "injection into a DC3 donor isn't implemented yet (its rev-32 container "
                "isn't handled by the donor walker). Set Donor Mode to 'Copy CharClipSet "
                "Only'.")
            return {'CANCELLED'}

        if donor_path and self.donor_mode == 'inject_meshes':
            _log("--- Donor mesh injection (DC1, experimental) ---")
            try:
                data = inject_meshes_into_donor(
                    donor_path, entries, platform=self.platform,
                    write_tangents=self.export_tangents)
            except DonorInjectError as e:
                _log(f"EXPORT FAILED: donor mesh injection failed - {e}")
                self.report({'ERROR'}, f"Donor mesh injection failed: {e}")
                return {'CANCELLED'}
            with open(self.filepath, 'wb') as f:
                f.write(data)
            summary = (f"Injected {len(entries)} mesh(es) into donor -> {self.filepath} "
                       f"({len(data)} bytes). Materials/textures NOT exported.")
            _log(f"===== SUCCESS: {summary} =====")
            self.report({'INFO'}, summary)
            return {'FINISHED'}

        if donor_path:
            _log("--- Donor CharClipSet (DC1/DC3, experimental) ---")
            try:
                clip_name, clip_bytes, clip_boundaries = extract_charclipset_from_donor(donor_path)
            except DonorExtractionError as e:
                _log(f"EXPORT FAILED: donor CharClipSet extraction failed - {e}")
                self.report({'ERROR'}, f"Donor CharClipSet extraction failed: {e}")
                return {'CANCELLED'}
            raw_entries.append(("CharClipSet", clip_name, clip_bytes, clip_boundaries))

        _log("--- Materials & Textures ---")
        # mip_floor: DC1's real mip chains stop the instant either dimension would drop
        # below 16 (confirmed by byte-parsing every one of 24 real textures embedded in
        # retail emilia01.milo_xbox's nested texture sub-milos - 128/256/512 bases and
        # both square and non-square textures all bottom out at a 16px smaller dimension,
        # NEVER at 4x4 - e.g. 256x256 ATI2 normal maps carry exactly mipMaps=4, landing at
        # 16x16, and 512x128 lands at 64x16). The function's own default (mip_floor=4)
        # was going two levels deeper than any real DC1 file ever does (down to 4x4/8x4),
        # which is a real, confirmed mismatch - left unfixed pending the same byte-level
        # check for DC3, whose real mip depth hasn't been independently verified yet.
        game_mip_floor = DC1_TEX_MIP_FLOOR if self.game == 'dc1' else 4
        if report_material_version_problems(
                self, materials_by_name.values(),
                {'REV_70'} if self.game == 'dc3' else {'REV_68'},
                {'rb3': "Rock Band 3", 'dc1': "Dance Central 1",
                 'dc3': "Dance Central 3"}[self.game]):
            return {'CANCELLED'}
        materials, textures, _texture_images = gather_materials_and_textures(
            materials_by_name, max_tex_size=512, ignore_tex_size_limits=self.ignore_tex_size_limits,
            platform=self.platform,
            generate_mips=(self.game in ('dc1', 'dc3') and self.dc1_generate_mipmaps),
            mip_floor=game_mip_floor)

        _log("--- Writing container ---")
        data = build_milo_bytes(root_name, entries, milo_type=self.milo_type,
                                 materials=materials, textures=textures,
                                 bone_trans_entries=bone_trans_entries,
                                 char_mesh_hide_entries=char_mesh_hide_entries,
                                 char_hair_entries=char_hair_entries,
                                 platform=self.platform,
                                 write_tangents=self.export_tangents,
                                 outfit_config_entries=outfit_config_entries,
                                 char_collide_entries=char_collide_entries,
                                 raw_entries=raw_entries,
                                 dir_revision=(DC3_MILO_REVISION if self.game == 'dc3'
                                               else RB3_MILO_REVISION),
                                 force_dc3_mat_defaults=(self.game == 'dc3'
                                                         and self.dc3_force_mat_defaults),
                                 is_dc1=(self.game == 'dc1'))

        with open(self.filepath, 'wb') as f:
            f.write(data)

        total_verts = sum(len(e[4]) for e in entries)
        total_faces = sum(len(e[5]) for e in entries)
        bone_note = f", {len(bone_trans_entries)} bone(s) (experimental)" if bone_trans_entries else ""
        hide_note = ", 1 CharMeshHide (experimental, untested in RB3)" if char_mesh_hide_entries else ""
        hair_note = (f", {len(char_hair_entries)} CharHair (experimental, untested in RB3)"
                     if char_hair_entries else "")
        tangent_note = "" if self.export_tangents else ", tangents OFF (normal maps will be flat)"
        cfg_note = ", 1 OutfitConfig (.cfg)" if outfit_config_entries else ""
        clip_note = (f", CharClipSet '{raw_entries[0][1]}' from donor" if raw_entries else "")
        summary = (
            f"Exported {len(entries)} mesh(es), {len(materials)} material(s), "
            f"{len(textures)} texture(s){bone_note}{hide_note}{hair_note}{cfg_note}{clip_note}{tangent_note}, "
            f"{total_verts} verts, {total_faces} tris to {self.filepath}"
        )
        _log(f"===== SUCCESS: {summary} ({len(data)} bytes total) =====")
        self.report({'INFO'}, summary)
        return {'FINISHED'}


def menu_func_export(self, context):
    self.layout.operator(EXPORT_OT_milo_scene.bl_idname, text="Milo Scene (.milo)",
                          icon_value=_milo_icon_id('MILO_EXPORT'))
    # A complete Dance Central 1 viseme milo built from face-only Actions on the selected
    # armature: Base from its rest pose, every viseme rebuilt for the custom face.
    self.layout.operator(EXPORT_OT_dc1_viseme_milo.bl_idname,
                          text="Dance Central 1 Viseme Milo (.milo_xbox)",
                          icon_value=_milo_icon_id('DC1'))
    # A complete GDRB character body performance milo (CharClipSet 'body' with
    # song_<song> / main_anim and the ramp group), laid out like americanidiot.milo_xbox.
    self.layout.operator(EXPORT_OT_gdrb_body_performance_milo.bl_idname,
                         text="Green Day: Rock Band Character Body Performance (.milo_xbox)",
                         icon_value=_milo_icon_id('GDRB'))
    self.layout.operator(EXPORT_OT_rb3_clip_inject.bl_idname,
                         text="RB3 CharClip Into Song Milo (.milo_xbox)",
                         icon_value=_milo_icon_id('RB3'))
    # Each Action becomes a DC3 move clip (CharClip version 22) in a Boomy move library,
    # as a new clip of a template move that supplies the scoring data.
    self.layout.operator(EXPORT_OT_dc3_boomy_clips.bl_idname,
                         text="Export Actions to CharClips for Boomy (DC3)",
                         icon_value=_milo_icon_id('DC3'))


def _coll_redraw(self, context):
    """Tag all 3D viewports for redraw when a collision property changes, so the
    wireframe preview updates live as the user drags a slider."""
    if context is None:
        return
    wm = getattr(context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


class GltfMiloObjectSettings(bpy.types.PropertyGroup):
    """Per-object Milo settings. Stored on bpy.types.Object.

    mesh_parent exposes the RndTrans `parentObj` field of the exported .mesh. In a
    normal milo the exporter forces every mesh to parent to the milo root dir, because
    that's how a self-contained scene hangs together. But the TBRB "Custom Song Asset"
    workflow ships a LOOSE .mesh that a song.dta wires into the world at runtime via
    set_trans_parent - and some assets (a keyboard replacement, a prop that rides a
    character bone) want to be parented to a bone that already exists in-game (e.g.
    bone_piano_base.mesh, bone_neck.mesh) so they inherit that bone's animation/placement
    without the DTA having to call set_trans_parent at all.

    Leave BLANK to keep the exporter's default parent (the milo root for a normal export).
    This value is written verbatim as the Trans parentObj symbol, so it must match the
    exact in-game object name including any .mesh suffix (bones in these skeletons are
    named like 'bone_piano_base.mesh')."""
    mesh_parent: StringProperty(
        name="Mesh Trans Parent",
        description="Optional .mesh trans bone parenting. The name of the object/bone this "
                     "mesh should be parented to (its RndTrans parentObj), e.g. "
                     "'bone_piano_base.mesh' or 'bone_neck.mesh'. Used by the TBRB Custom "
                     "Song Asset workflow so the loose .mesh rides an existing in-game bone "
                     "the moment it loads, instead of needing a set_trans_parent call in the "
                     "song.dta. Leave BLANK to keep whatever parent the exporter uses by "
                     "default (the milo root for a normal export)",
        default="",
    )


class GltfMiloCollisionSettings(bpy.types.PropertyGroup):
    """Per-bone CharCollide (.coll) settings. Stored on bpy.types.Bone."""
    enabled: BoolProperty(
        name="Export Collision Volume",
        description="Emit a CharCollide (.coll) volume attached to this bone. Also shows a "
                     "live wireframe preview of the volume in the viewport",
        default=False,
        update=_coll_redraw,
    )
    shape: EnumProperty(
        name="Shape",
        description="CharCollide.shape - the collision volume type",
        items=COLL_SHAPE_ITEMS,
        default='sphere',
        update=_coll_redraw,
    )
    radius0: FloatProperty(
        name="Radius 0",
        description="CharCollide.radius0 - radius of the sphere, or of the length0 hemisphere "
                     "if this is a cigar/capsule",
        default=0.5, min=0.0, soft_max=5.0,
        update=_coll_redraw,
    )
    radius1: FloatProperty(
        name="Radius 1",
        description="CharCollide.radius1 - cigar only: radius of the length1 hemisphere",
        default=0.5, min=0.0, soft_max=5.0,
        update=_coll_redraw,
    )
    length0: FloatProperty(
        name="Length 0",
        description="CharCollide.length0 - cigar only: placement of the radius0 hemisphere "
                     "along the bone's local X axis. Must be <= length1",
        default=0.0, soft_min=-5.0, soft_max=5.0,
        update=_coll_redraw,
    )
    length1: FloatProperty(
        name="Length 1",
        description="CharCollide.length1 - cigar only: placement of the radius1 hemisphere "
                     "along the bone's local X axis. Must be >= length0",
        default=1.0, soft_min=-5.0, soft_max=5.0,
        update=_coll_redraw,
    )
    flags: IntProperty(
        name="Collision Group Flags",
        description="CharCollide.flags - a collision-group BITMASK. This is the linchpin of "
                     "collision: a hair strand only collides with this volume when the "
                     "strand's own 'Hookup Flags' share at least one bit with this value "
                     "(strand.hookup_flags & collide.flags != 0). Vanilla characters give "
                     "each volume a distinct power-of-two bit (1, 2, 4, 8, 16, ...) so hair "
                     "can opt into specific volumes. If this is 0 the volume collides with "
                     "NOTHING (that's why an all-zero setup silently does nothing). Default "
                     "1 = collision group 1",
        default=1, min=0,
        update=_coll_redraw,
    )
    mesh_y_bias: BoolProperty(
        name="Mesh Y Bias",
        description="CharCollide.mesh_y_bias - for spheres/cigars, biases the fit toward the "
                     "bone's local +Y (green) axis. Used by the game for chest/back volumes",
        default=False,
        update=_coll_redraw,
    )


_coll_draw_handle = None


def _coll_line_shader():
    import gpu
    # 3.x/4.x compatible uniform-color line shader
    try:
        return gpu.shader.from_builtin('UNIFORM_COLOR')
    except Exception:
        return gpu.shader.from_builtin('3D_UNIFORM_COLOR')


def _circle_points(center, axis_u, axis_v, radius, segments=24):
    """Return a list of points forming a circle in the plane spanned by axis_u/axis_v."""
    from mathutils import Vector
    pts = []
    for i in range(segments):
        a = (i / segments) * 2.0 * _math.pi
        pts.append(center + axis_u * (radius * _math.cos(a)) + axis_v * (radius * _math.sin(a)))
    return pts


def _loop_segments(points):
    """Convert a closed loop of points into GPU LINE segment pairs."""
    segs = []
    n = len(points)
    for i in range(n):
        segs.append(points[i])
        segs.append(points[(i + 1) % n])
    return segs


def _sphere_wire_segments(center, rx, ry, rz, radius, segments=24):
    """Three orthogonal great-circle rings (XY, XZ, YZ) approximating a sphere."""
    segs = []
    segs += _loop_segments(_circle_points(center, rx, ry, radius, segments))
    segs += _loop_segments(_circle_points(center, rx, rz, radius, segments))
    segs += _loop_segments(_circle_points(center, ry, rz, radius, segments))
    return segs


def _capsule_wire_segments(world_mtx, radius0, radius1, length0, length1, segments=16):
    """Cigar/capsule wireframe along local X: a hemisphere of radius0 at x=length0 and a
    hemisphere of radius1 at x=length1, joined by tube lines. Mirrors UtilDrawCigar's
    intent (two radii, two placements along X)."""
    from mathutils import Vector
    # Basis vectors (world) for the bone-local axes.
    origin = world_mtx.to_translation()
    m = world_mtx.to_3x3()
    x_axis = m @ Vector((1.0, 0.0, 0.0))
    y_axis = m @ Vector((0.0, 1.0, 0.0))
    z_axis = m @ Vector((0.0, 0.0, 1.0))
    for v in (x_axis, y_axis, z_axis):
        if v.length > 1e-8:
            v.normalize()

    c0 = origin + x_axis * length0
    c1 = origin + x_axis * length1
    segs = []
    # End rings (perpendicular to X)
    segs += _loop_segments(_circle_points(c0, y_axis, z_axis, radius0, segments))
    segs += _loop_segments(_circle_points(c1, y_axis, z_axis, radius1, segments))
    # Connecting tube lines (4 around)
    for ax in (y_axis, z_axis, -y_axis, -z_axis):
        segs.append(c0 + ax * radius0)
        segs.append(c1 + ax * radius1)
    # Hemisphere caps: half-rings in the XY and XZ planes at each end.
    # radius0 cap bulges toward -X, radius1 cap toward +X.
    def half_ring(center, axis_long, axis_side, radius, sign):
        pts = []
        steps = max(4, segments // 2)
        for i in range(steps + 1):
            a = (i / steps) * _math.pi
            pts.append(center + axis_long * (sign * radius * _math.sin(a))
                       + axis_side * (radius * _math.cos(a)))
        out = []
        for i in range(len(pts) - 1):
            out.append(pts[i]); out.append(pts[i + 1])
        return out
    segs += half_ring(c0, x_axis, y_axis, radius0, -1.0)
    segs += half_ring(c0, x_axis, z_axis, radius0, -1.0)
    segs += half_ring(c1, x_axis, y_axis, radius1, +1.0)
    segs += half_ring(c1, x_axis, z_axis, radius1, +1.0)
    return segs


def _plane_wire_segments(world_mtx, size=1.0):
    """A square plane facing bone-local +X, with a short normal stub, mirroring how
    CharCollide::Highlight draws a plane oriented by WorldXfm.m.x."""
    from mathutils import Vector
    origin = world_mtx.to_translation()
    m = world_mtx.to_3x3()
    x_axis = m @ Vector((1.0, 0.0, 0.0))
    y_axis = m @ Vector((0.0, 1.0, 0.0))
    z_axis = m @ Vector((0.0, 0.0, 1.0))
    for v in (x_axis, y_axis, z_axis):
        if v.length > 1e-8:
            v.normalize()
    corners = [
        origin + y_axis * size + z_axis * size,
        origin - y_axis * size + z_axis * size,
        origin - y_axis * size - z_axis * size,
        origin + y_axis * size - z_axis * size,
    ]
    segs = _loop_segments(corners)
    # normal stub (local +X)
    segs.append(origin)
    segs.append(origin + x_axis * size)
    return segs


def _bone_world_matrix(armature_obj, bone):
    """World matrix of a bone's rest position (armature world @ bone.matrix_local)."""
    return armature_obj.matrix_world @ bone.matrix_local


def _draw_collision_volumes():
    import gpu
    from gpu_extras.batch import batch_for_shader
    context = bpy.context
    if context is None:
        return
    # Gather segments per color; enabled volumes get a red-ish wire.
    all_segs = []
    for obj in context.view_layer.objects:
        if obj.type != 'ARMATURE' or not obj.visible_get():
            continue
        arm = obj.data
        for bone in arm.bones:
            coll = getattr(bone, "gltfmilo_collision", None)
            if coll is None or not coll.enabled:
                continue
            wm = _bone_world_matrix(obj, bone)
            origin = wm.to_translation()
            m = wm.to_3x3()
            from mathutils import Vector
            rx = m @ Vector((1.0, 0.0, 0.0)); ry = m @ Vector((0.0, 1.0, 0.0)); rz = m @ Vector((0.0, 0.0, 1.0))
            for v in (rx, ry, rz):
                if v.length > 1e-8:
                    v.normalize()
            shape = coll.shape
            if shape in ('sphere', 'inside_sphere'):
                all_segs += _sphere_wire_segments(origin, rx, ry, rz, coll.radius0)
            elif shape in ('cigar', 'inside_cigar'):
                lo, hi = coll.length0, coll.length1
                if lo > hi:
                    lo, hi = hi, lo
                all_segs += _capsule_wire_segments(wm, coll.radius0, coll.radius1, lo, hi)
            elif shape == 'plane':
                all_segs += _plane_wire_segments(wm, size=max(coll.radius0, 0.5))

    if not all_segs:
        return

    shader = _coll_line_shader()
    batch = batch_for_shader(shader, 'LINES', {"pos": all_segs})
    gpu.state.line_width_set(1.5)
    gpu.state.blend_set('ALPHA')
    try:
        gpu.state.depth_test_set('LESS_EQUAL')
    except Exception:
        pass
    shader.bind()
    shader.uniform_float("color", (1.0, 0.15, 0.15, 0.9))
    batch.draw(shader)
    gpu.state.blend_set('NONE')
    try:
        gpu.state.depth_test_set('NONE')
    except Exception:
        pass


def _register_coll_draw_handler():
    global _coll_draw_handle
    if _coll_draw_handle is None:
        _coll_draw_handle = bpy.types.SpaceView3D.draw_handler_add(
            _draw_collision_volumes, (), 'WINDOW', 'POST_VIEW')


def _unregister_coll_draw_handler():
    global _coll_draw_handle
    if _coll_draw_handle is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_coll_draw_handle, 'WINDOW')
        except Exception:
            pass
        _coll_draw_handle = None


class BONE_PT_gltfmilo_collision(bpy.types.Panel):
    bl_label = "Rock Band Collision Setup"
    bl_idname = "BONE_PT_gltfmilo_collision"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "bone"

    @classmethod
    def poll(cls, context):
        return context.bone is not None or context.edit_bone is not None

    def draw_header(self, context):
        bone = context.bone
        if bone is not None and hasattr(bone, "gltfmilo_collision"):
            self.layout.prop(bone.gltfmilo_collision, "enabled", text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        bone = context.bone
        if bone is None:
            layout.label(text="Select a bone in Pose or Object mode to edit collision.",
                         icon='INFO')
            return

        coll = bone.gltfmilo_collision
        col = layout.column()
        col.active = coll.enabled
        col.prop(coll, "shape")

        shape = coll.shape
        if shape in ('sphere', 'inside_sphere'):
            col.prop(coll, "radius0", text="Radius")
        elif shape in ('cigar', 'inside_cigar'):
            col.prop(coll, "radius0")
            col.prop(coll, "radius1")
            col.prop(coll, "length0")
            col.prop(coll, "length1")
            if coll.length0 > coll.length1:
                col.label(text="length0 > length1 (will be swapped for preview)",
                          icon='ERROR')
            col.prop(coll, "mesh_y_bias")
        elif shape == 'plane':
            col.prop(coll, "radius0", text="Size")

        col.prop(coll, "flags")
        layout.label(text="Exported as <bone>.coll with the milo", icon='INFO')


class OBJECT_PT_gltfmilo_object(bpy.types.Panel):
    """Object Properties panel exposing per-object Milo export settings - currently the
    optional .mesh trans parent used by the TBRB Custom Song Asset workflow."""
    bl_label = "Milo Object"
    bl_idname = "OBJECT_PT_gltfmilo_object"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "object"

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == 'MESH'

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        obj = context.object
        settings = getattr(obj, "gltfmilo_object", None)
        if settings is None:
            layout.label(text="No Milo object settings on this object.", icon='INFO')
            return

        col = layout.column()
        col.prop(settings, "mesh_parent", text="Trans Parent")
        if (settings.mesh_parent or "").strip():
            col.label(text="Mesh will parent to this existing in-game object/bone.",
                      icon='INFO')
        else:
            col.label(text="Blank = default parent (milo root on a normal export).",
                      icon='INFO')


class _IMPORT_OT_milo_skeleton_rev25_base(bpy.types.Operator, ImportHelper):
    """Shared base for the revision-25 Character milos (TBRB and GDRB).

    These predate the directory layout that parse_milo_skeleton walks, so they go through
    parse_tbrb_skeleton_milo instead. GDRB turned out to need no format work at all: a
    retail billiejoe_skeleton.milo_xbox is milo revision 25, a Character dir, 128 Trans +
    16 CharCollide entries, and the TBRB parser reads it byte-for-byte correctly including
    every parent link and transform. Subclasses only set bl_idname/bl_label/_game_label
    and their default extension."""
    bl_options = {'REGISTER', 'UNDO'}

    _game_label = "Milo"
    filename_ext = ".milo_ps3"
    filter_glob: StringProperty(
        default="*.milo_ps3;*.milo_xbox;*.milo",
        options={'HIDDEN'},
    )

    bone_display_length: FloatProperty(
        name="Bone Display Length",
        description="Length given to bones that have no child to point at. Purely cosmetic - "
                     "Milo bones are transforms, so only the head position and orientation "
                     "are exported. Does NOT affect exported data",
        default=0.5, min=0.01, max=20.0,
    )

    connect_bones: BoolProperty(
        name="Auto-Connect Bones",
        description="Snap each bone's tail to its single child's head. Leave OFF unless you "
                     "want prettier viewport display: connecting bones makes Blender move a "
                     "child's head whenever the parent's tail moves, which is exactly how a "
                     "faithful rest pose gets silently corrupted during editing",
        default=False,
    )

    import_collisions: BoolProperty(
        name="Import Collision Volumes",
        description="Copy each CharCollide's shape/radius/length/flags onto its parent bone's "
                     "Rock Band Collision Setup panel. NOTE: the panel holds ONE volume per bone, and "
                     "TBRB puts three on bone_head.mesh - only the first is stored. Export "
                     "with 'Retail Head/Neck Collisions' on to emit all four correctly",
        default=True,
    )

    def execute(self, context):
        try:
            dir_name, bones, collisions = parse_tbrb_skeleton_milo(self.filepath)
        except Exception as e:
            _log(f"IMPORT FAILED: {e}")
            self.report({'ERROR'}, f"Could not parse skeleton milo: {e}")
            return {'CANCELLED'}

        if not bones:
            self.report({'ERROR'}, "No Trans bones found - is this a skeleton milo?")
            return {'CANCELLED'}

        _log(f"===== Importing {self._game_label} skeleton '{dir_name}' "
             f"from {self.filepath} =====")
        _log(f"  {len(bones)} bone(s), {len(collisions)} collision volume(s)")

        try:
            _arm, applied = _build_armature_from_skeleton(
                context, dir_name, bones, collisions,
                bone_display_length=self.bone_display_length,
                connect_bones=self.connect_bones,
                import_collisions=self.import_collisions)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        summary = (f"Imported {self._game_label} skeleton '{dir_name}': "
                   f"{len(bones)} bone(s), {applied} collision volume(s) applied")
        _log(f"===== SUCCESS: {summary} =====")
        self.report({'INFO'}, summary)
        return {'FINISHED'}


class IMPORT_OT_tbrb_skeleton(_IMPORT_OT_milo_skeleton_rev25_base):
    """Import a The Beatles: Rock Band skeleton milo as a Blender armature"""
    bl_idname = "import_scene.tbrb_skeleton"
    bl_label = "Import TBRB Skeleton Milo"
    _game_label = "TBRB"
    filename_ext = ".milo_ps3"
    filter_glob: StringProperty(
        default="*.milo_ps3;*.milo_xbox;*.milo",
        options={'HIDDEN'},
    )


class IMPORT_OT_gdrb_skeleton(_IMPORT_OT_milo_skeleton_rev25_base):
    """Import a Green Day: Rock Band skeleton milo as a Blender armature.

    GDRB shares TBRB's milo generation - revision 25 Character dirs holding Trans bones
    and CharCollide volumes - so it reads through the same parser with no format-specific
    handling. Verified against a retail billiejoe_skeleton.milo_xbox: 128 bones,
    16 collision volumes, hierarchy 11 levels deep with every parent resolving, and the
    same facial driver-bone naming (bone_L-brow1.mesh, bone_jaw.mesh, ...) used by TBRB
    and RB3, which is what the viseme and lipsync importers match against."""
    bl_idname = "import_scene.gdrb_skeleton"
    bl_label = "Import GDRB Skeleton Milo"
    _game_label = "GDRB"
    filename_ext = ".milo_xbox"
    filter_glob: StringProperty(
        default="*.milo_xbox;*.milo_ps3;*.milo",
        options={'HIDDEN'},
    )


class _IMPORT_OT_milo_skeleton_base(bpy.types.Operator, ImportHelper):
    """Shared base for the RB3/DC1/DC3 skeleton importers. Each subclass only sets its
    bl_idname/bl_label, the display name shown in the File > Import menu, and its default
    file extension/filter. All of them use the general parse_milo_skeleton (which handles
    compressed containers and both CharCollide revisions) plus the shared armature builder,
    so the only real difference between games is the label and the filename filter."""
    bl_options = {'REGISTER', 'UNDO'}

    # Subclasses override these three:
    _game_label = "Milo"
    filename_ext = ".milo_xbox"
    filter_glob: StringProperty(
        default="*.milo_xbox;*.milo_ps3;*.milo_wii;*.milo",
        options={'HIDDEN'},
    )

    bone_display_length: FloatProperty(
        name="Bone Display Length",
        description="Length given to bones that have no child to point at. Purely cosmetic - "
                     "Milo bones are transforms, so only the head position and orientation "
                     "are exported. Does NOT affect exported data",
        default=0.5, min=0.01, max=20.0,
    )

    connect_bones: BoolProperty(
        name="Auto-Connect Bones",
        description="Snap each bone's tail to its single child's head. Leave OFF unless you "
                     "want prettier viewport display: connecting bones makes Blender move a "
                     "child's head whenever the parent's tail moves, which is exactly how a "
                     "faithful rest pose gets silently corrupted during editing",
        default=False,
    )

    import_collisions: BoolProperty(
        name="Import Collision Volumes",
        description="Copy each CharCollide's shape/radius/length/flags onto its parent bone's "
                     "Rock Band Collision Setup panel. The panel holds ONE volume per bone; if a milo "
                     "puts more than one on the same bone only the first is stored",
        default=True,
    )

    def execute(self, context):
        try:
            dir_name, bones, collisions = parse_milo_skeleton(self.filepath)
        except Exception as e:
            _log(f"IMPORT FAILED: {e}")
            self.report({'ERROR'}, f"Could not parse {self._game_label} milo: {e}")
            return {'CANCELLED'}

        if not bones:
            self.report({'ERROR'},
                        "No Trans bones found - is this a skeleton/character milo with a "
                        "shared armature? (A mesh-only milo has no bones to import.)")
            return {'CANCELLED'}

        _log(f"===== Importing {self._game_label} skeleton '{dir_name}' "
             f"from {self.filepath} =====")
        _log(f"  {len(bones)} bone(s), {len(collisions)} collision volume(s)")

        try:
            _arm, applied = _build_armature_from_skeleton(
                context, dir_name, bones, collisions,
                bone_display_length=self.bone_display_length,
                connect_bones=self.connect_bones,
                import_collisions=self.import_collisions)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        summary = (f"Imported {self._game_label} skeleton '{dir_name}': "
                   f"{len(bones)} bone(s), {applied} collision volume(s) applied")
        _log(f"===== SUCCESS: {summary} =====")
        self.report({'INFO'}, summary)
        return {'FINISHED'}


class IMPORT_OT_rb3_skeleton(_IMPORT_OT_milo_skeleton_base):
    """Import a Rock Band 3 skeleton/character milo as a Blender armature.

    Use this to pull the authoritative RB3 shared skeleton (the fixed rig every RB3
    character is weighted to) straight out of a retail milo, so your character template's
    rest pose matches the game exactly. Handles compressed retail milos automatically."""
    bl_idname = "import_scene.rb3_skeleton"
    bl_label = "Import RB3 Skeleton Milo"
    _game_label = "RB3"
    filename_ext = ".milo_xbox"
    filter_glob: StringProperty(
        default="*.milo_xbox;*.milo_ps3;*.milo_wii;*.milo",
        options={'HIDDEN'},
    )


class IMPORT_OT_dc1_skeleton(_IMPORT_OT_milo_skeleton_base):
    """Import a Dance Central 1 skeleton/character milo as a Blender armature.

    DC1 shares RB3's DirectoryMeta revision (28) and CharCollide revision (7); the parser
    is identical to RB3's path. Use it to recover DC1's dancer skeleton for a correct
    character template rest pose."""
    bl_idname = "import_scene.dc1_skeleton"
    bl_label = "Import DC1 Skeleton Milo"
    _game_label = "DC1"
    filename_ext = ".milo_xbox"
    filter_glob: StringProperty(
        default="*.milo_xbox;*.milo;*.milo_ps3",
        options={'HIDDEN'},
    )


class IMPORT_OT_dc3_skeleton(_IMPORT_OT_milo_skeleton_base):
    """Import a Dance Central 3 skeleton/character milo as a Blender armature.

    DC3 uses DirectoryMeta revision 32 (an extra header byte vs RB3/DC1); the parser
    accounts for that automatically. Bone and CharCollide layouts are otherwise the same
    as RB3. Use it to recover DC3's dancer skeleton for a correct template rest pose."""
    bl_idname = "import_scene.dc3_skeleton"
    bl_label = "Import DC3 Skeleton Milo"
    _game_label = "DC3"
    filename_ext = ".milo_xbox"
    filter_glob: StringProperty(
        default="*.milo_xbox;*.milo",
        options={'HIDDEN'},
    )


class IMPORT_OT_gh2_skeleton(bpy.types.Operator, ImportHelper):
    """Import a Guitar Hero 2 (Xbox 360) skeleton/character milo as a Blender armature.

    GH2 X360's object-stream body is little-endian (unlike RB3/DC1/DC3/TBRB, which are
    all big-endian) so it needs its own reader - parse_gh2_skeleton in io.py - but the
    Trans (bone) layout itself turned out to be byte-identical to the other four games',
    just endian-flipped, and both feed the exact same _build_armature_from_skeleton.

    A standalone operator rather than a subclass of _IMPORT_OT_milo_skeleton_base:
    that base's execute() hardcodes a call to parse_milo_skeleton (the RB3/DC1/DC3
    reader), so sharing it would mean either modifying that already-relied-on class or
    adding a branch to it for a format it was never written against. Duplicating its
    ~30 lines of glue here keeps the existing importers untouched. If more early-
    Xbox-360-era games end up sharing GH2's reader later, that's the point to
    reconsider factoring out a common base with a pluggable parser function.

    No mesh/texture import yet - GH2's RndMesh/RndMat/RndTex are all lower, differently-
    laid-out revisions than RB3/DC1/TBRB and need their own (larger) effort. Skeleton
    only, for now.
    """
    bl_idname = "import_scene.gh2_skeleton"
    bl_label = "Import GH2 Skeleton Milo"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".milo_xbox"
    filter_glob: StringProperty(
        default="*.milo_xbox",
        options={'HIDDEN'},
    )

    bone_display_length: FloatProperty(
        name="Bone Display Length",
        description="Length given to bones that have no child to point at. Purely "
                     "cosmetic - Milo bones are transforms, so only the head position "
                     "and orientation are exported. Does NOT affect exported data",
        default=0.5, min=0.01, max=20.0,
    )

    connect_bones: BoolProperty(
        name="Auto-Connect Bones",
        description="Snap each bone's tail to its single child's head. Leave OFF unless "
                     "you want prettier viewport display: connecting bones makes Blender "
                     "move a child's head whenever the parent's tail moves, which is "
                     "exactly how a faithful rest pose gets silently corrupted during "
                     "editing",
        default=False,
    )

    import_collisions: BoolProperty(
        name="Import Collision Volumes",
        description="No-op for GH2 right now - the one retail file this reader was "
                     "developed against (goth2.milo_xbox) has zero CharCollide entries, "
                     "so there's nothing yet to decode. Left here for UI consistency "
                     "with the other importers and so it's one flag away from working "
                     "once a GH2 CharCollide layout is confirmed against a file that "
                     "actually has one",
        default=True,
    )

    def execute(self, context):
        try:
            dir_name, bones, collisions = parse_gh2_skeleton(self.filepath)
        except Exception as e:
            _log(f"IMPORT FAILED: {e}")
            self.report({'ERROR'}, f"Could not parse GH2 milo: {e}")
            return {'CANCELLED'}

        if not bones:
            self.report({'ERROR'},
                        "No Trans bones found - is this a skeleton/character milo with a "
                        "shared armature? (A mesh-only milo has no bones to import.)")
            return {'CANCELLED'}

        _log(f"===== Importing GH2 skeleton '{dir_name}' from {self.filepath} =====")
        _log(f"  {len(bones)} bone(s), {len(collisions)} collision volume(s)")

        try:
            _arm, applied = _build_armature_from_skeleton(
                context, dir_name, bones, collisions,
                bone_display_length=self.bone_display_length,
                connect_bones=self.connect_bones,
                import_collisions=self.import_collisions)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        summary = (f"Imported GH2 skeleton '{dir_name}': {len(bones)} bone(s), "
                   f"{applied} collision volume(s) applied")
        _log(f"===== SUCCESS: {summary} =====")
        self.report({'INFO'}, summary)
        return {'FINISHED'}


def _gh2_mesh_family(name):
    """Group a GH2 mesh entry name into the "family" of pieces it belongs to, based on
    the file's own naming convention (confirmed against goth2.milo_xbox's 143 Mesh
    entries): a root piece is named "{family}.mesh" and each additional chunk of that
    same logical object is "{family}.N.mesh" (e.g. "goth2.mesh" + "goth2.32.mesh" +
    "goth2.36.mesh" ... all belong to family "goth2"; "goth2_lod.mesh" +
    "goth2_lod.3.mesh" ... belong to family "goth2_lod"; "shadow.mesh" +
    "shadow.3.mesh" belong to family "shadow"). A name with no extra "." segment before
    ".mesh" (e.g. "eye-R.mesh") is its own single-piece family.

    This is deliberately based on the name pattern, not the embedded parent field:
    goth2.mesh, goth2_lod.mesh, and shadow.mesh are ALL parented directly to the
    character root in the one file this was tested against, so parent alone can't
    distinguish those three groups from each other - only the name can.
    """
    base = name[:-5] if name.endswith('.mesh') else name   # strip ".mesh"
    return base.split('.', 1)[0]


def _gh2_mesh_category(family, dir_name):
    """Classify a family as 'shadow', 'lod', 'main' (the character's own full-quality
    body - the family name matches the directory's own name, e.g. "goth2"), or 'other'
    (hair, eyes, and anything else that isn't one of the three explicitly-requested
    join targets - left as individual, unjoined objects).

    Matched on the family string rather than the full per-piece name, and checked with
    a substring test (not an exact "_lod"/"shadow" suffix match) to be a little more
    forgiving of other GH2 characters' naming - only confirmed against goth2's own
    "goth2_lod" / "shadow" families, though, so this is the first place to check if a
    different character's LOD or shadow pieces don't get grouped as expected.
    """
    low = family.lower()
    if 'shadow' in low:
        return 'shadow'
    if 'lod' in low:
        return 'lod'
    if family == dir_name:
        return 'main'
    return 'other'


def _apply_gh2_shading(me, verts_in):
    """Shade-smooth a just-built GH2 mesh using its own real per-vertex normals from
    the file, rather than Blender's auto-computed smooth normals - the file's normals
    are exact (GH2 authored them, including any deliberate hard edges), so re-deriving
    them from face adjacency would be a step down in fidelity, not just a shortcut.

    Blender 4.1 removed the old "Auto Smooth" angle-threshold toggle in favor of always
    letting a mesh carry explicit custom split normals underneath a plain smooth-shaded
    surface, which is what this does: flag every face smooth, then set one normal per
    loop from this mesh's own vertex data. Wrapped in a try/except and falls back to
    plain shade-smooth (Blender's own auto-computed normals) if that call doesn't exist
    or behaves differently on whatever Blender version this actually runs on - this
    addon's bl_info targets a specific version, but silently producing a flat-shaded
    mesh instead of erroring out on an API mismatch is the safer failure mode here.
    """
    try:
        me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    except Exception:
        pass
    try:
        loop_normals = [
            (verts_in[loop.vertex_index]['nx'],
             verts_in[loop.vertex_index]['ny'],
             verts_in[loop.vertex_index]['nz'])
            for loop in me.loops
        ]
        me.normals_split_custom_set(loop_normals)
    except Exception as ex:
        _log(f"  NOTE: couldn't apply custom split normals to '{me.name}' ({ex}) - "
             f"left it shade-smooth with Blender's own auto-computed normals instead.")


def _apply_gh2_weights(obj, verts_in):
    """Create and assign vertex groups from each vertex's already-resolved
    parse_gh2_meshes() `weights` list (bone_name, weight) pairs - see
    _try_parse_gh2_mesh_body's docstring in io.py for how those get resolved from the
    mesh's own per-chunk bone palette. Returns the set of bone names actually used, so
    the caller can check that set against a scene armature (see _find_valid_armature).

    Empty input (a mesh with no palette - e.g. an eye, rigidly parented via its own
    `parent` field instead - see parse_gh2_meshes' docstring) correctly yields an empty
    set here; the caller falls back to the separate single-bone rigid-parent path for
    those instead of expecting a real group from this function.
    """
    groups = {}
    used_names = set()
    for i, v in enumerate(verts_in):
        for name, weight in v.get('weights', ()):
            vg = groups.get(name)
            if vg is None:
                vg = obj.vertex_groups.new(name=name)
                groups[name] = vg
            vg.add([i], weight, 'REPLACE')
            used_names.add(name)
    return used_names


def _apply_gh2_materials(me, mesh_dict, material_cache):
    """Create/reuse a dummy Blender Material per distinct .mat this mesh references and
    assign the right one to each face - no texture yet (see parse_gh2_meshes'
    docstring), just a plain material carrying the real .mat name so a future texture
    pass has the right material to attach an image to instead of one guessed anew.

    This matters specifically because of the join step: a merged family (see
    _merge_gh2_family) can legitimately span more than one .mat (the main body alone
    uses at least "goth2_body.mat" and "goth2_head_skin.mat"), so every face needs its
    OWN correct material_index rather than the whole merged object collapsing onto a
    single material - that collapse is exactly the "weird material overlap" a later
    texture import would otherwise bake in permanently. `mesh_dict['face_materials']`
    (parallel to `mesh_dict['faces']`, populated by _merge_gh2_family for joined groups
    and directly available as a single repeated name for an unjoined piece) is what
    makes that per-face assignment possible.

    `material_cache` is a dict the caller owns across the whole import so the same
    .mat name reuses one Material instead of creating a duplicate per mesh piece;
    reusing across separate import runs happens too, via bpy.data.materials.get().
    """
    face_materials = mesh_dict.get('face_materials')
    if face_materials is None:
        face_materials = [mesh_dict['material']] * len(mesh_dict['faces'])

    slot_index = {}
    for name in face_materials:
        if name not in slot_index:
            mat = material_cache.get(name)
            if mat is None:
                mat = bpy.data.materials.get(name)
                if mat is None:
                    mat = bpy.data.materials.new(name=name)
                    mat.use_nodes = True
                material_cache[name] = mat
            slot_index[name] = len(me.materials)
            me.materials.append(mat)

    for poly, name in zip(me.polygons, face_materials):
        poly.material_index = slot_index[name]


def _build_gh2_mesh_object(mesh_dict, collection, material_cache, apply_world_xfm=True):
    """Build one Blender mesh object from a parse_gh2_meshes()-shaped dict: geometry,
    UV, shading, weights, and dummy per-.mat materials (no textures yet - see
    parse_gh2_meshes' docstring for why that's the deliberate scope).

    `apply_world_xfm`: True for a single, not-being-joined piece (positions the object
    via its own embedded world_xfm as matrix_world). False for an already-merged group
    from _merge_gh2_family (see that function) - the merge bakes every piece's
    world_xfm directly into the vertex data itself, so the resulting object is left at
    the identity transform and re-applying world_xfm here would double-transform it.

    Positioning (for the apply_world_xfm=True / world_xfm-baked-in cases alike): no
    coordinate-axis conversion is applied to vertex data, same as
    _build_armature_from_skeleton applies none either - meshes and the armature need to
    stay in the same convention as each other, not necessarily "true" Z-up.

    This choice isn't fully cross-checked against a reference render yet: of the meshes
    inspected during development, local_xfm came out identity for the large per-bone-
    group body chunks but a real non-identity offset for at least one rigidly-parented
    standalone piece (an eye), which reads as the standard "vertices in the mesh's own
    local space, world_xfm the one placement transform to apply" model - and is why
    world_xfm (not local_xfm, and no parent-chain walk through the `parent` field) is
    what's applied/baked in. If meshes come in offset or misrotated relative to the
    imported armature, this is the first place to revisit.

    Returns (obj, used_bone_names) - the caller (IMPORT_OT_gh2_meshes.execute) uses
    used_bone_names to decide whether this object needs the general vertex-group-based
    armature match (_find_valid_armature) or, if empty, falls back to the single-bone
    rigid-parent path keyed on `parent` instead.
    """
    verts_in = mesh_dict['vertices']
    verts = [(v['x'], v['y'], v['z']) for v in verts_in]
    faces = mesh_dict['faces']

    me = bpy.data.meshes.new(mesh_dict['name'])
    me.from_pydata(verts, [], faces)
    me.update()

    uv_layer = me.uv_layers.new(name="UVMap")
    for loop in me.loops:
        v = verts_in[loop.vertex_index]
        # GH2 stores V top-down (DirectX convention); Blender's V is bottom-up, so it
        # has to be flipped. This was flagged as an open question from the first mesh
        # work and is now settled from retail data: across 3302 head-material vertices
        # in goth2, the top of the head sits at mean V 0.08 and the bottom at 0.81
        # (height/V correlation -0.65), i.e. V=0 is the TOP of the image.
        #
        # Flipping on BOTH import and export keeps a retail round-trip byte-identical
        # (two flips cancel) while making Blender-authored UVs land the right way up
        # in-game - which the first textured export got wrong.
        uv_layer.data[loop.index].uv = (v['u'], 1.0 - v['v'])

    _apply_gh2_shading(me, verts_in)
    _apply_gh2_materials(me, mesh_dict, material_cache)

    obj = bpy.data.objects.new(mesh_dict['name'], me)
    collection.objects.link(obj)
    if apply_world_xfm:
        obj.matrix_world = _milo_to_blender_matrix(mesh_dict['world_xfm'])
    used_bones = _apply_gh2_weights(obj, verts_in)
    obj['gh2_material'] = mesh_dict['material']
    obj['gh2_parent'] = mesh_dict['parent']
    return obj, used_bones


def _merge_gh2_family(pieces, final_name):
    """Combine several parse_gh2_meshes() piece-dicts into ONE, at the raw-data level,
    before any Blender object exists for them - the data-level equivalent of selecting
    a family's pieces and hitting Ctrl+J.

    Why not just build each piece as its own object and call bpy.ops.object.join() on
    them (which is what this addon's first pass at this did): that operator relies on
    the calling context correctly reflecting which objects are "selected" and "active",
    and that doesn't reliably hold when it's invoked from inside another operator's
    execute() - especially an import operator invoked through the file browser via
    ImportHelper rather than from a normal viewport interaction. That's almost
    certainly why the first version silently produced ~140 separate objects instead of
    a handful of joined ones instead of erroring outright. Merging the plain Python
    vertex/face dicts here sidesteps the whole problem: there's no operator call, so
    there's no context to get wrong. It also guarantees the custom split normals
    _apply_gh2_shading sets survive the merge exactly - they're just concatenated
    float data, never round-tripped through bpy.ops.object.join() or a bmesh
    from_mesh/to_mesh pass that might not preserve them.

    Each piece's own world_xfm is baked directly into its vertex positions and normals
    here (rotation part only for normals, correct since these are confirmed rigid
    transforms with no scale - see parse_gh2_skeleton's docstring on the matrix
    convention), so the returned dict's vertices are all already in one shared final
    space and the object built from it needs no further matrix_world beyond identity
    (see _build_gh2_mesh_object's apply_world_xfm=False path). Each vertex's already-
    resolved `weights` list (see io.py) carries over completely unchanged - bone names
    are labels, not spatial data, so there's nothing to transform there.

    `material` becomes a comma-joined list of every distinct .mat referenced, purely
    for a human glancing at the object's custom properties. `face_materials` (parallel
    to the returned `faces` list) is the one that actually matters: it's what lets
    _apply_gh2_materials give the merged object one material slot per distinct .mat
    and assign each face to the RIGHT one, instead of the merge collapsing everything
    onto a single material - which is exactly the "weird material overlap" problem a
    future texture-import pass would otherwise inherit permanently once the mesh is
    already one giant merged object with no per-piece boundary left to recover.
    """
    from mathutils import Vector

    merged_vertices = []
    merged_faces = []
    face_materials = []
    materials = []

    for piece in pieces:
        mat = _milo_to_blender_matrix(piece['world_xfm'])
        rot = mat.to_3x3()
        base = len(merged_vertices)
        for v in piece['vertices']:
            pos = mat @ Vector((v['x'], v['y'], v['z']))
            nrm = rot @ Vector((v['nx'], v['ny'], v['nz']))
            merged_vertices.append({
                'x': pos.x, 'y': pos.y, 'z': pos.z,
                'nx': nrm.x, 'ny': nrm.y, 'nz': nrm.z,
                'u': v['u'], 'v': v['v'],
                'weights': v.get('weights', []),
            })
        for f in piece['faces']:
            merged_faces.append((f[0] + base, f[1] + base, f[2] + base))
            face_materials.append(piece['material'])
        if piece['material'] not in materials:
            materials.append(piece['material'])

    return {
        'name': final_name,
        'parent': None,       # caller supplies the representative parent separately
        'material': ", ".join(materials),
        'face_materials': face_materials,
        'world_xfm': None,    # already baked into vertices above - see docstring
        'vertices': merged_vertices,
        'faces': merged_faces,
    }


def _find_armature_bone(context, bone_name):
    """Return the first ARMATURE object in the scene whose bone list contains
    `bone_name` exactly, or None. Used for the single-bone rigid-parent path (a mesh
    with no per-chunk weight palette of its own, attached via its embedded RndTrans's
    `parent` field instead - see parse_gh2_meshes' docstring, e.g. the eyes). GH2 bone
    names are kept exactly as stored (including the odd literal ".mesh" suffix - see
    parse_gh2_skeleton's docstring) specifically so this kind of exact-name match works
    without a translation table."""
    for obj in context.scene.objects:
        if obj.type == 'ARMATURE' and bone_name in obj.data.bones:
            return obj
    return None


def _find_valid_armature(context, bone_names):
    """Return the first ARMATURE object in the scene whose bone set is a SUPERSET of
    `bone_names`, or None. Used for the general per-vertex-weight path (see
    _apply_gh2_weights): every bone name a mesh's real vertex groups reference needs to
    actually exist on the armature the Armature modifier points at, or those vertices
    silently stop deforming with no error - a partial-match armature is worse than no
    armature at all, since nothing calls that out. Requiring the full set (rather than
    just one matching bone, like _find_armature_bone's single-bone case) is only
    reliable because parse_gh2_skeleton keeps bone names exact including their odd
    literal ".mesh" suffix, so a same-file skeleton import is guaranteed to match."""
    bone_names = set(bone_names)
    if not bone_names:
        return None
    for obj in context.scene.objects:
        if obj.type == 'ARMATURE' and bone_names <= set(obj.data.bones.keys()):
            return obj
    return None


def _attach_armature_modifier(obj, armature_obj):
    """Add an Armature modifier pointing at `armature_obj` and parent `obj` to it, with
    matrix_parent_inverse set so parenting doesn't move the object - it's already
    correctly placed via its own (or, for a merged group, its baked-in) world_xfm (see
    _build_gh2_mesh_object / _merge_gh2_family), and naive Python parenting (unlike the
    interactive Ctrl+P operator) doesn't compensate for that automatically. Assumes
    `obj` already has whatever vertex groups it needs (real per-vertex weights via
    _apply_gh2_weights, or a synthesized single-bone group via
    _rigid_bone_parent_group) - this function only wires up the modifier/parenting,
    not the groups themselves.
    """
    mod = obj.modifiers.new(name="Armature", type='ARMATURE')
    mod.object = armature_obj
    obj.parent = armature_obj
    obj.matrix_parent_inverse = armature_obj.matrix_world.inverted()


def _rigid_bone_parent_group(obj, bone_name):
    """Synthesize a single all-weight-1.0 vertex group named after `bone_name`, for a
    mesh piece with no real per-vertex weight data of its own (e.g. eye-R.mesh -
    rigidly parented via its embedded RndTrans's `parent` field rather than the
    per-chunk bone-palette system - see parse_gh2_meshes' docstring). Pair with
    _attach_armature_modifier to actually make it deform. Using the same
    vertex-group + Armature-modifier mechanism a fully weighted mesh uses, rather than
    Blender's simpler direct bone-parenting (Object > Parent > Bone), means there's
    nothing to restructure if a future pass ever finds real per-vertex weights for a
    piece like this - it would just repaint the existing group.
    """
    vg = obj.vertex_groups.new(name=bone_name)
    vg.add(range(len(obj.data.vertices)), 1.0, 'REPLACE')


class IMPORT_OT_gh2_meshes(bpy.types.Operator, ImportHelper):
    """Import every mesh in a Guitar Hero 2 (Xbox 360) character milo as Blender mesh
    objects - geometry, UV, shading, real per-vertex weights, and dummy per-.mat
    materials (see parse_gh2_meshes' docstring in io.py for the weight-resolution
    details, and _apply_gh2_materials' docstring for why materials are still texture-
    less "dummy" ones this pass).

    GH2 splits a character into many small per-bone-group chunks rather than one
    skinned mesh (see parse_gh2_meshes' docstring), which matters for weights but isn't
    something a user wants staring at ~140 separate objects for - so pieces belonging
    to the same logical object (see _gh2_mesh_family) get merged back into one object
    each: the full-quality body, the LOD body, and the shadow mesh, each as a single
    combined object. This is done at the raw vertex-data level (_merge_gh2_family)
    rather than via bpy.ops.object.join() - see that function's docstring for why the
    operator-based approach didn't reliably work when called from inside an import
    operator's execute(). That same merge is what keeps weights and materials correct
    across a join: each vertex's resolved bone weights and each face's source .mat
    travel with it through the merge, rather than the combined object collapsing onto
    one bone or one material for everything. Anything that isn't one of those three
    families (hair, eyes, and other standalone pieces) is left as individual objects,
    since joining wasn't asked for there and some of those (hair in particular) are
    exactly the kind of piece a future rigging pass would want to keep addressable on
    its own.

    LOD and shadow are off by default (import_lod_meshes / import_shadow_mesh) so a
    plain import gives just the full-quality character.

    Armature attachment, two tiers (see _find_valid_armature / _find_armature_bone):
    a piece with real per-vertex weights (almost everything) needs a scene armature
    whose bones are a superset of every bone name its weights reference - anything less
    would leave some vertices silently un-deformed, so it's treated as no match at all.
    A piece with no weight palette of its own (e.g. the eyes) falls back to its embedded
    RndTrans's own `parent` field naming a single bone directly - the eyes-onto-
    bone_head.mesh case from development is the typical example. Either way, once a
    match is found the mesh gets an Armature modifier and is parented to the armature
    object (see _attach_armature_modifier). If no matching armature is found - most
    likely because IMPORT_OT_gh2_skeleton hasn't been run yet in this scene - the piece
    still imports at its correct world position, just undeformed, and every such piece
    gets rolled into one summary warning at the end rather than one per mesh.
    """
    bl_idname = "import_scene.gh2_meshes"
    bl_label = "Import GH2 Meshes"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".milo_xbox"
    filter_glob: StringProperty(
        default="*.milo_xbox",
        options={'HIDDEN'},
    )

    import_lod_meshes: BoolProperty(
        name="Import LOD Meshes",
        description="Also import the lower-detail LOD mesh pieces (joined into one "
                     "object, same as the full-quality body). Off by default so a "
                     "plain import gives just the character you'd actually look at",
        default=False,
    )

    import_shadow_mesh: BoolProperty(
        name="Import Shadow Mesh",
        description="Also import the low-poly shadow-casting mesh pieces (joined into "
                     "one object). Off by default, same reasoning as LOD",
        default=False,
    )

    def execute(self, context):
        try:
            dir_name, meshes = parse_gh2_meshes(self.filepath)
        except Exception as e:
            _log(f"IMPORT FAILED: {e}")
            self.report({'ERROR'}, f"Could not parse GH2 milo: {e}")
            return {'CANCELLED'}

        _log(f"===== Importing GH2 meshes from {self.filepath} =====")

        all_names = {m['name'] for m in meshes}
        material_cache = {}

        families = {}
        for m in meshes:
            families.setdefault(_gh2_mesh_family(m['name']), []).append(m)

        collection = bpy.data.collections.new(dir_name)
        context.scene.collection.children.link(collection)

        # (built_object, representative_parent_name, used_bone_names) triples - what
        # the two-tier armature match at the end resolves against once every
        # piece/group has been built.
        placed = []
        objects_built = 0
        pieces_processed = 0
        skipped_lod_shadow = 0

        for family, pieces in families.items():
            category = _gh2_mesh_category(family, dir_name)
            if category == 'lod' and not self.import_lod_meshes:
                skipped_lod_shadow += len(pieces)
                continue
            if category == 'shadow' and not self.import_shadow_mesh:
                skipped_lod_shadow += len(pieces)
                continue

            if category in ('main', 'lod', 'shadow'):
                # These three are the explicitly-requested joins. Root piece (exactly
                # "{family}.mesh") supplies the representative parent - see
                # _gh2_mesh_category's docstring on why parent alone can't tell these
                # three families apart, only the join target itself matters here.
                root_piece = next((m for m in pieces if m['name'] == f"{family}.mesh"),
                                   pieces[0])
                final_name = dir_name if category == 'main' else f"{dir_name}_{category}"
                # Both steps wrapped together: a failure in either one now skips just
                # this family (logged) instead of aborting every remaining family's
                # import, the way an earlier, un-wrapped version let one bad exception
                # take down the whole operator partway through.
                try:
                    merged = _merge_gh2_family(pieces, final_name)
                    obj, used_bones = _build_gh2_mesh_object(
                        merged, collection, material_cache, apply_world_xfm=False)
                    objects_built += 1
                    pieces_processed += len(pieces)
                    placed.append((obj, root_piece['parent'], used_bones))
                except Exception as ex:
                    _log(f"  WARNING: failed to build merged '{final_name}' from "
                         f"{len(pieces)} piece(s): {ex}")
            else:
                # 'other' - hair, eyes, standalone accessories: left as individual
                # objects, each resolved against its own parent field.
                for m in pieces:
                    try:
                        obj, used_bones = _build_gh2_mesh_object(m, collection,
                                                                  material_cache)
                        objects_built += 1
                        pieces_processed += 1
                        placed.append((obj, m['parent'], used_bones))
                    except Exception as ex:
                        _log(f"  WARNING: failed to build Blender object for mesh "
                             f"'{m['name']}': {ex}")

        unresolved = []
        for obj, parent_name, used_bones in placed:
            if used_bones:
                # Real per-vertex weights - needs an armature covering every bone name
                # actually used, not just one (see _find_valid_armature's docstring).
                armature_obj = _find_valid_armature(context, used_bones)
                if armature_obj is not None:
                    _attach_armature_modifier(obj, armature_obj)
                else:
                    example = next(iter(used_bones))
                    unresolved.append((obj.name, f"{len(used_bones)} bone(s), e.g. "
                                                  f"'{example}'"))
                continue

            # No per-vertex weight data of its own - fall back to the single-bone
            # rigid-parent path keyed on the embedded RndTrans's own `parent` field
            # (e.g. the eyes onto bone_head.mesh).
            if parent_name == dir_name or parent_name in all_names:
                continue   # character root, or another mesh in this file - not a bone
            armature_obj = _find_armature_bone(context, parent_name)
            if armature_obj is not None:
                _rigid_bone_parent_group(obj, parent_name)
                _attach_armature_modifier(obj, armature_obj)
            else:
                unresolved.append((obj.name, parent_name))

        summary = (f"Imported {pieces_processed} GH2 mesh piece(s) as {objects_built} "
                   f"object(s) into collection '{dir_name}'")
        if skipped_lod_shadow:
            summary += f" ({skipped_lod_shadow} LOD/shadow piece(s) skipped)"

        if unresolved:
            examples = ", ".join(f"{n} (needs: {p})" for n, p in unresolved[:4])
            more = f", +{len(unresolved) - 4} more" if len(unresolved) > 4 else ""
            warning = (f"{summary}. {len(unresolved)} piece(s) imported with no "
                       f"armature to deform them - the matching skeleton may not be "
                       f"imported into this scene yet: {examples}{more}")
            _log(f"===== DONE WITH WARNINGS: {warning} =====")
            self.report({'WARNING'}, warning)
        else:
            _log(f"===== SUCCESS: {summary} =====")
            self.report({'INFO'}, summary)

        return {'FINISHED'}

        return {'FINISHED'}


class TOPBAR_MT_milo_skeleton_import(bpy.types.Menu):
    """File > Import > Milo Skeleton Importer submenu grouping every game's skeleton
    importer in one place instead of scattering four entries across the Import menu."""
    bl_idname = "TOPBAR_MT_milo_skeleton_import"
    bl_label = "Milo Skeleton Import"

    def draw(self, context):
        layout = self.layout
        layout.operator(IMPORT_OT_rb3_skeleton.bl_idname,
                        text="Rock Band 3 (.milo_xbox)",
                        icon_value=_milo_icon_id('RB3'))
        layout.operator(IMPORT_OT_tbrb_skeleton.bl_idname,
                        text="The Beatles: Rock Band (.milo_ps3)",
                        icon_value=_milo_icon_id('TBRB'))
        layout.operator(IMPORT_OT_gdrb_skeleton.bl_idname,
                        text="Green Day: Rock Band (.milo_xbox)",
                        icon_value=_milo_icon_id('GDRB'))
        layout.operator(IMPORT_OT_dc1_skeleton.bl_idname,
                        text="Dance Central 1 (.milo_xbox)",
                        icon_value=_milo_icon_id('DC1'))
        layout.operator(IMPORT_OT_dc3_skeleton.bl_idname,
                        text="Dance Central 3 (.milo_xbox)",
                        icon_value=_milo_icon_id('DC3'))
        layout.operator(IMPORT_OT_gh2_skeleton.bl_idname,
                        text="Guitar Hero 2 (.milo_xbox)",
                        icon_value=_milo_icon_id('GH2'))


class TOPBAR_MT_milo_mesh_import(bpy.types.Menu):
    """File > Import > Milo Mesh Import: every game's mesh importer."""
    bl_idname = "TOPBAR_MT_milo_mesh_import"
    bl_label = "Milo Mesh Import"

    def draw(self, context):
        layout = self.layout
        # RndMesh 38, compressed or uncompressed vertices. Placeholder materials only -
        # RB3's textures come from its character customisation system.
        layout.operator(IMPORT_OT_rb3_meshes.bl_idname,
                        text="Rock Band 3 (.milo_xbox)",
                        icon_value=_milo_icon_id('RB3'))
        layout.operator(rb3_character_importer.IMPORT_OT_rb3_character.bl_idname,
                        text="Rock Band 3 Character (prefabs.milo) (Experimental)",
                        icon_value=_milo_icon_id('RB3'))
        layout.operator(IMPORT_OT_tbrb_meshes.bl_idname,
                        text="The Beatles: Rock Band (.milo_xbox)",
                        icon_value=_milo_icon_id('TBRB'))
        layout.operator(IMPORT_OT_gdrb_meshes.bl_idname,
                        text="Green Day: Rock Band (.milo_xbox)",
                        icon_value=_milo_icon_id('GDRB'))
        # Whole venue from its main milo: follows the venue's milo chain and the shared
        # props it places (world/shared). Static meshes and textures only.
        layout.operator(IMPORT_OT_gdrb_venue.bl_idname,
                        text="Green Day: Rock Band Venue (.milo_xbox)",
                        icon_value=_milo_icon_id('GDRB'))
        # Dance Central: RB3's RndMesh 38, but its own operator - meshes stored turned 180
        # degrees from the skeleton, face rig kept in the character milo, LODs declared by
        # lod groups. See dc_mesh_importer.
        layout.separator()
        layout.label(text="Dance Central")
        layout.operator(IMPORT_OT_dc_meshes.bl_idname,
                        text="Dance Central 1 (.milo_xbox)",
                        icon_value=_milo_icon_id('DC1'))
        layout.operator(IMPORT_OT_dc3_meshes.bl_idname,
                        text="Dance Central 3 (.milo_xbox)",
                        icon_value=_milo_icon_id('DC3'))
        layout.separator()
        # RndMesh 34: plain-float vertices, read by content (see parse_rb2_meshes).
        # Placeholder materials only - RB2's textures come from its character creator.
        self.layout.operator(IMPORT_OT_rb2_meshes.bl_idname,
                             text="Rock Band 2 (.milo_xbox)",
                             icon_value=_milo_icon_id('RB2'))
        layout.operator(rb2_character_importer.IMPORT_OT_rb2_character.bl_idname,
                        text="Rock Band 2 Character (prefabs.dta) (Experimental)",
                        icon_value=_milo_icon_id('RB2'))
        layout.operator(IMPORT_OT_gh2_meshes.bl_idname,
                        text="Guitar Hero 2 (.milo_xbox)",
                        icon_value=_milo_icon_id('GH2'))
        layout.separator()
        # RB2's formats with the minifig rig, per-mesh spaces and blend shapes - see
        # lrb_character_importer.
        layout.operator(lrb_character_importer.IMPORT_OT_lrb_meshes.bl_idname,
                        text="LEGO Rock Band (.milo_xbox)",
                        icon_value=_milo_icon_id('LRB'))
        layout.operator(lrb_character_importer.IMPORT_OT_lrb_character.bl_idname,
                        text="LEGO Rock Band Character (prefabs.dta) (Experimental)",
                        icon_value=_milo_icon_id('LRB'))


class TOPBAR_MT_milo_charclip_import(bpy.types.Menu):
    """File > Import > Milo CharClip Import: character performance animation (CharClips),
    plus the song cameras. Cameras aren't CharClips - they're TransAnim/CamAnim objects -
    but they're song animation keyed in real time alongside the performance, so they're
    kept here below a divider rather than given a section of their own."""
    bl_idname = "TOPBAR_MT_milo_charclip_import"
    bl_label = "Milo CharClip Import"

    def draw(self, context):
        layout = self.layout
        layout.operator(IMPORT_OT_gdrb_animation.bl_idname,
                        text="Green Day: Rock Band Performance (.milo_xbox)",
                        icon_value=_milo_icon_id('GDRB'))
        # Short clips such as idles: every clip in the file becomes its own Action, keyed
        # in real time, so there's no bake step - the viseme workflow rather than the
        # performance one.
        layout.operator(IMPORT_OT_gdrb_clip_set.bl_idname,
                        text="Green Day: Rock Band Clip Set (.milo_xbox)",
                        icon_value=_milo_icon_id('GDRB'))
        layout.operator(IMPORT_OT_rb3_clip_set.bl_idname,
                        text="Rock Band 3 (.milo_xbox)",
                        icon_value=_milo_icon_id('RB3'))
        layout.operator(IMPORT_OT_rb2_clip_set.bl_idname,
                        text="Rock Band 2 (.milo_xbox/.milo_ps3)",
                        icon_value=_milo_icon_id('RB2'))
        # RB2's clip format, plus nested clip sets and the MeshBlendAnim face/hand
        # shape-key clips (dc_clip_importer.IMPORT_OT_lrb_clip_set). RB2's entry is untouched.
        layout.operator(IMPORT_OT_lrb_clip_set.bl_idname,
                        text="LEGO Rock Band (.milo_xbox)",
                        icon_value=_milo_icon_id('LRB'))
        # RB3-era CharClips (version 19), read by dc_clip_importer. Every clip in the file
        # becomes its own real-time Action, like the GDRB clip set.
        layout.operator(IMPORT_OT_dc1_clip_set.bl_idname,
                        text="Dance Central (.milo_xbox)",
                        icon_value=_milo_icon_id('DC1'))
        layout.operator(IMPORT_OT_dc2_clip_set.bl_idname,
                        text="Dance Central 2 (.milo_xbox)",
                        icon_value=_milo_icon_id('DC2'))
        layout.operator(IMPORT_OT_dc3_clip_set.bl_idname,
                        text="Dance Central 3 (.milo_xbox)",
                        icon_value=_milo_icon_id('DC3'))
        # Lays the clips imported above out on the NLA in song order (song.anim). DC2 and
        # DC3 routines share a format, so one entry serves both.
        layout.operator(IMPORT_OT_dc_routine.bl_idname,
                        text="Dance Central 2/3 Routine To NLA (.milo_xbox)",
                        icon_value=_milo_icon_id('DC3'))
        layout.separator()
        layout.operator(IMPORT_OT_gdrb_cameras.bl_idname,
                        text="Green Day: Rock Band Cameras (.milo_xbox)",
                        icon_value=_milo_icon_id('GDRB'))


class TOPBAR_MT_milo_viseme_import(bpy.types.Menu):
    """File > Import > Milo Viseme Import: one importer per game, since each game's archive
    format differs and must not regress another's."""
    bl_idname = "TOPBAR_MT_milo_viseme_import"
    bl_label = "Milo Viseme Import"

    def draw(self, context):
        layout = self.layout
        layout.operator(IMPORT_OT_rb3_viseme_set.bl_idname,
                        text="Rock Band 3 (.milo_xbox)",
                        icon_value=_milo_icon_id('RB3'))
        layout.operator(IMPORT_OT_rb2_viseme_set.bl_idname,
                        text="Rock Band 2 (.milo_xbox)",
                        icon_value=_milo_icon_id('RB2'))
        layout.operator(IMPORT_OT_tbrb_viseme_set.bl_idname,
                        text="The Beatles: Rock Band (.milo_ps3/.milo_xbox)",
                        icon_value=_milo_icon_id('TBRB'))
        layout.operator(IMPORT_OT_gdrb_viseme_set.bl_idname,
                        text="Green Day: Rock Band (.milo_xbox)",
                        icon_value=_milo_icon_id('GDRB'))
        layout.operator(IMPORT_OT_dc1_viseme_set.bl_idname,
                        text="Dance Central 1 (.milo_xbox)",
                        icon_value=_milo_icon_id('DC1'))
        layout.operator(IMPORT_OT_gh2_viseme_set.bl_idname,
                        text="Guitar Hero 2 (.milo_xbox)",
                        icon_value=_milo_icon_id('GH2'))


class TOPBAR_MT_milo_lipsync_import(bpy.types.Menu):
    """File > Import > Milo Lipsync Import. Needs the character's visemes imported first:
    a .lipsync file carries only weights, no pose data."""
    bl_idname = "TOPBAR_MT_milo_lipsync_import"
    bl_label = "Milo Lipsync Import"

    def draw(self, context):
        self.layout.operator(IMPORT_OT_rb3_lipsync.bl_idname,
                             text="Rock Band Lipsync (.lipsync)",
                             icon_value=_milo_icon_id('RB3'))
        # GH2's keyframed .voc format, read by gh2_lipsync. It produces the same weight
        # channels as .lipsync, so the same Bake Lipsync Preview step plays it.
        self.layout.operator(IMPORT_OT_gh2_voc.bl_idname,
                             text="Guitar Hero 2 Lipsync (.voc)",
                             icon_value=_milo_icon_id('GH2'))
        # DC songs keep their facial animation inside the song milo (dancer_face.anim),
        # keyed on the DC viseme names; read straight from the milo.
        self.layout.operator(IMPORT_OT_dc_lipsync.bl_idname,
                             text="Dance Central Face Animation (.milo_xbox)",
                             icon_value=_milo_icon_id('DC3'))


def _matrix_to_gh2_m12(mat):
    """Blender column-vector Matrix -> Milo row-vector 4x3 twelve-float tuple.

    Exact inverse of io.py's _milo_to_blender_matrix, which the GH2 import path uses,
    so a milo imported and re-exported carries identical matrices.
    """
    return (mat[0][0], mat[1][0], mat[2][0],
            mat[0][1], mat[1][1], mat[2][1],
            mat[0][2], mat[1][2], mat[2][2],
            mat[0][3], mat[1][3], mat[2][3])


def _collect_gh2_materials(mesh_objs, max_tex_size=512, ignore_tex_size_limits=False):
    """Author real GH2 Mat and Tex entries from the Blender materials on `mesh_objs`.

    Returns (extra_entries, mat_name_by_material) where extra_entries is a list of
    (type, entry_name, serialized_bytes) ready to hand to the reverse-donor builder,
    and mat_name_by_material maps a Blender material name to the .mat entry name its
    meshes should reference.

    Textures are read from the SAME place the RB3/DC/TBRB paths read them - each
    material's `gltfmilo_settings` (diffuse_tex / normal_tex / specular_tex) -
    so GH2 uses the existing material panel and autodetect rather than a parallel
    authoring workflow the user would have to learn separately.

    Two GH2-specific choices, both read off retail rather than inherited:

      * Every role is encoded as DXT5. gather_materials_and_textures uses BC1 for
        diffuse and BC5/ATI2 for normals, but retail GH2 ships 8bpp DXT5-sized payloads
        for diffuse, specular AND normal maps alike - the encoding field (24 vs 32) is
        what tells the shader a texture is a normal map, not a different block format.
      * Mip chains stop at 16px (GH2_TEX_MIP_FLOOR), not 4px. A retail 512 texture
        ships 5 mips and a 1024 ships 6; running to 4x4 would ship levels the game
        never carries.

    Images are deduplicated, so two materials sharing a texture produce one Tex entry.
    """
    from .texture_exporter import get_image_rgba8, MAT_BLEND_VALUES, MAT_ZMODE_VALUES

    extra_entries = []
    mat_name_by_material = {}
    tex_by_image = {}
    seen_names = set()

    materials = {}
    for obj in mesh_objs:
        for slot in obj.data.materials:
            if slot is not None:
                materials[slot.name] = slot
    if not materials:
        return extra_entries, mat_name_by_material

    def register_texture(image, suffix, is_normal):
        key = (image.name, suffix)
        if key in tex_by_image:
            return tex_by_image[key]
        base = sanitize_milo_name(image.name.rsplit('.', 1)[0])
        if suffix and base.lower().endswith(suffix.lower()):
            suffix = ""          # "tun_norm" + "_norm" would give "tun_norm_norm"
        entry_name = f"{base}{suffix}.tex"
        n = 2
        while entry_name in seen_names:
            entry_name = f"{base}{suffix}_{n}.tex"
            n += 1
        seen_names.add(entry_name)

        width, height, rgba = get_image_rgba8(
            image, max_size=max_tex_size,
            ignore_size_limits=ignore_tex_size_limits)
        block_data, encoding, bpp, num_mips = build_gh2_texture_blocks(
            rgba, width, height, is_normal_map=is_normal, generate_mips=True)

        w = MiloWriter(big_endian=False)
        write_gh2_rnd_tex(w, width, height, encoding, bpp, block_data,
                          external_path=f"../textures/{base}.bmp",
                          platform='xbox360', num_mips=num_mips)
        extra_entries.append(('Tex', entry_name, bytes(w.buf)))
        tex_by_image[key] = entry_name
        _log(f"  texture '{image.name}' -> '{entry_name}' "
             f"({width}x{height}, {num_mips} mip(s), encoding {encoding})")
        return entry_name

    for mat_name, mat in sorted(materials.items()):
        # The settings live on Material.gltfmilo_settings - the same PointerProperty
        # the material panel and gather_materials_and_textures use. An earlier version
        # of this read 'gltfmilo_material', which does not exist, so getattr() returned
        # None and every texture slot silently came back empty: materials exported fine
        # and the milo shipped with zero textures. Reading the same attribute name the
        # rest of the addon reads is the fix.
        s = getattr(mat, 'gltfmilo_settings', None)
        diffuse = normal = specular = emissive = ""
        if s is not None:
            try:
                if getattr(s, 'diffuse_tex', None) is not None:
                    diffuse = register_texture(s.diffuse_tex, "", False)
                if getattr(s, 'normal_tex', None) is not None:
                    normal = register_texture(s.normal_tex, "_norm", True)
                if getattr(s, 'specular_tex', None) is not None:
                    specular = register_texture(s.specular_tex, "_spec", False)
                if getattr(s, 'emissive_tex', None) is not None:
                    emissive = register_texture(s.emissive_tex, "_emis", False)
            except Exception as e:
                _log(f"  WARNING: couldn't encode a texture for material "
                     f"'{mat_name}': {e} - that slot is left empty.")

        if s is None:
            _log(f"  WARNING: material '{mat_name}' has no material export settings - "
                 f"exported with no textures.")
        elif not (diffuse or normal or specular or emissive):
            _log(f"  NOTE: material '{mat_name}' has no texture slots filled in "
                 f"(Material Properties > Rock Band Material Export Settings > Textures) - "
                 f"exported untextured.")

        mat_stem = mat_name[:-4] if mat_name.lower().endswith('.mat') else mat_name
        entry_name = f"{sanitize_milo_name(mat_stem)}.mat"
        w = MiloWriter(big_endian=False)
        if s is not None:
            # Every rev-28 field the material panel shows for GH2 is written as set.
            mat_kwargs = dict(
                blend=MAT_BLEND_VALUES.get(s.blend, 1),
                base_color=tuple(s.base_color),
                pre_lit=bool(s.pre_lit),
                intensify=bool(s.intensify),
                use_environment=bool(s.use_environment),
                z_mode=MAT_ZMODE_VALUES.get(s.z_mode, 1),
                alpha_cut=bool(s.alpha_cut),
                specular_rgb=tuple(s.specular_rgb),
                specular_power=float(s.specular_power),
                emissive_multiplier=float(s.emissive_multiplier),
                cull=bool(s.cull),
                tex_wrap=s.tex_wrap,
            )
        else:
            mat_kwargs = {}     # writer defaults: opaque retail character body
        write_gh2_rnd_mat(w, diffuse_tex=diffuse, normal_tex=normal,
                          specular_tex=specular, emissive_tex=emissive, **mat_kwargs)
        extra_entries.append(('Mat', entry_name, bytes(w.buf)))
        mat_name_by_material[mat_name] = entry_name
        _log(f"  material '{mat_name}' -> '{entry_name}' "
             f"(diffuse={diffuse or '-'}, normal={normal or '-'}, "
             f"specular={specular or '-'}, emissive={emissive or '-'})")
        if s is not None:
            c = s.base_color
            _log(f"    blend={s.blend}, color=({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}, "
                 f"{c[3]:.3f}), cull={bool(s.cull)}, preLit={bool(s.pre_lit)}, "
                 f"useEnv={bool(s.use_environment)}, zMode={s.z_mode}, "
                 f"specPower={s.specular_power:g}")

    return extra_entries, mat_name_by_material


def _collect_gh2_bones(armature_obj):
    """Build (bone_name, local_xfm12, world_xfm12, parent_name) tuples plus a
    {bone_name: inverse-bind matrix} map, from a Blender armature.

    local_xfm is the bone's REST matrix relative to its parent, because that is what
    GH2 stores and what the import path composes back down the parent chain to place
    bones (see _build_armature_from_skeleton's world_of). world_xfm is written too,
    but it is NOT authoritative in retail files - confirmed during the import work,
    where bone_pelvis's stored world disagreed with its real local-derived position -
    so the engine recomputes it. Writing the true world here is still strictly better
    than writing garbage, and costs nothing.

    The inverse-bind map is what a mesh's four-slot bone palette stores. Confirmed
    against retail: the palette matrix for bone_head.mesh carries translation ~-59.4
    while bone_head itself sits at z~+59.8, i.e. it is the inverse of the bone's world
    rest matrix.

    Bone names are passed through EXACTLY as they appear in Blender, including GH2's
    literal ".mesh" suffix. The import path deliberately preserves that suffix so
    round-tripping needs no translation table; anyone hand-building a rig for GH2 has
    to match retail's naming for the game to bind meshes to bones at all.
    """
    bones = []
    inv_bind = {}
    arm_world = armature_obj.matrix_world
    for b in armature_obj.data.bones:
        world = arm_world @ b.matrix_local
        if b.parent is not None:
            parent_world = arm_world @ b.parent.matrix_local
            local = parent_world.inverted() @ world
            parent_name = b.parent.name
        else:
            local = world
            parent_name = ""
        bones.append((b.name, _matrix_to_gh2_m12(local),
                      _matrix_to_gh2_m12(world), parent_name))
        inv_bind[b.name] = world.inverted()
    return bones, inv_bind


def _collect_gh2_mesh_data(obj, depsgraph, world_space=True):
    """Evaluate one Blender mesh object and return (vertices, faces) in the dict shape
    gh2_exporter expects - the SAME shape parse_gh2_meshes returns, so imported data
    and freshly-authored data take identical paths from here on.

    The mesh is read through the depsgraph (modifiers applied) and triangulated by
    loop_triangles, since GH2 stores raw triangle indices with no polygon support.
    Vertex positions and normals are baked into world space, matching how the import
    path bakes world_xfm into merged geometry, so the exported mesh's own transform
    can stay identity and there is exactly one place transforms are applied.

    Per-vertex weights are taken from vertex groups whose names match armature bones;
    groups that don't name a bone (stray or user groups) are ignored rather than
    exported as bogus bone references. Weights are normalized per vertex.

    `world_space=False` keeps positions and normals in the object's own space instead,
    for rigid meshes that carry their placement in their own RndTrans (the instrument
    path - retail guitar meshes store local vertices plus a parent-relative xfm).
    """
    eval_obj = obj.evaluated_get(depsgraph)
    me = eval_obj.to_mesh()
    try:
        me.calc_loop_triangles()
        if world_space:
            mw = eval_obj.matrix_world
        else:
            from mathutils import Matrix
            mw = Matrix.Identity(4)
        nm = mw.to_3x3().inverted().transposed()

        try:
            me.calc_normals_split()
        except Exception:
            pass

        group_names = {i: g.name for i, g in enumerate(eval_obj.vertex_groups)}

        # One exported vertex per (mesh vertex, split normal, uv) combination, so hard
        # edges and UV seams survive instead of being averaged away.
        uv_layer = me.uv_layers.active
        key_to_index = {}
        vertices = []
        faces = []

        for tri in me.loop_triangles:
            idx = []
            for li in tri.loops:
                loop = me.loops[li]
                vi = loop.vertex_index
                n = loop.normal if hasattr(loop, "normal") else me.vertices[vi].normal
                uv = uv_layer.data[li].uv if uv_layer else (0.0, 0.0)
                key = (vi, round(n[0], 5), round(n[1], 5), round(n[2], 5),
                       round(uv[0], 6), round(uv[1], 6))
                out_i = key_to_index.get(key)
                if out_i is None:
                    co = mw @ me.vertices[vi].co
                    wn = (nm @ n).normalized()
                    weights = []
                    for g in me.vertices[vi].groups:
                        name = group_names.get(g.group)
                        if name and g.weight > 1e-4:
                            weights.append((name, g.weight))
                    weights.sort(key=lambda bw: -bw[1])
                    total = sum(w for _b, w in weights)
                    if total > 1e-6:
                        weights = [(b, w / total) for (b, w) in weights]
                    out_i = len(vertices)
                    key_to_index[key] = out_i
                    vertices.append({
                        "x": co.x, "y": co.y, "z": co.z,
                        "nx": wn.x, "ny": wn.y, "nz": wn.z,
                        # Flip back to GH2's top-down V - see the import side for
                        # how that orientation was established.
                        "u": uv[0], "v": 1.0 - uv[1],
                        "weights": weights,
                    })
                idx.append(out_i)
            faces.append(tuple(idx))
        return vertices, faces
    finally:
        eval_obj.to_mesh_clear()


def menu_func_import(self, context):
    """File > Import: one submenu per kind of import, each listing every supported game -
    the same pattern the skeleton importer started with."""
    layout = self.layout
    for menu in (TOPBAR_MT_milo_skeleton_import, TOPBAR_MT_milo_mesh_import,
                 TOPBAR_MT_milo_charclip_import, TOPBAR_MT_milo_viseme_import,
                 TOPBAR_MT_milo_lipsync_import):
        layout.menu(menu.bl_idname, icon_value=_milo_icon_id('MILO_EXPORT'))

classes = (
    GltfMiloMaterialSettings,
    GltfMiloRB3PreviewSettings,
    SCENE_OT_gltfmilo_rb3_standard_view,
    MATERIAL_OT_gltfmilo_rb3_shader_all,
    MATERIAL_OT_gltfmilo_autodetect_textures,
    MATERIAL_OT_gltfmilo_gh2_defaults,
    MATERIAL_PT_gltfmilo_settings,
    MATERIAL_PT_gltfmilo_refract,
    GltfMiloHairBoneItem,
    GltfMiloHairStrand,
    GltfMiloHairFile,
    GltfMiloHairSettings,
    ARMATURE_OT_gltfmilo_create_hair_strand,
    ARMATURE_OT_gltfmilo_remove_hair_strand,
    ARMATURE_OT_gltfmilo_add_hair_file,
    ARMATURE_OT_gltfmilo_remove_hair_file,
    ARMATURE_OT_gltfmilo_select_hair_bones,
    DATA_UL_gltfmilo_hair_files,
    DATA_UL_gltfmilo_hair_strands,
    DATA_PT_gltfmilo_hair,
    GltfMiloObjectSettings,
    OBJECT_PT_gltfmilo_object,
    GltfMiloCollisionSettings,
    BONE_PT_gltfmilo_collision,
    EXPORT_OT_milo_scene,
    IMPORT_OT_tbrb_skeleton,
    IMPORT_OT_gdrb_skeleton,
    IMPORT_OT_gdrb_meshes,
    IMPORT_OT_gdrb_venue,
    IMPORT_OT_rb3_meshes,
    IMPORT_OT_dc_meshes,
    IMPORT_OT_dc3_meshes,
    IMPORT_OT_rb2_meshes,
    IMPORT_OT_tbrb_meshes,
    IMPORT_OT_gdrb_animation,
    IMPORT_OT_gdrb_clip_set,
    IMPORT_OT_dc1_clip_set,
    IMPORT_OT_dc2_clip_set,
    IMPORT_OT_dc3_clip_set,
    IMPORT_OT_rb3_clip_set,
    IMPORT_OT_rb2_clip_set,
    IMPORT_OT_lrb_clip_set,
    IMPORT_OT_dc_routine,
    IMPORT_OT_dc_lipsync,
    IMPORT_OT_gdrb_cameras,
    POSE_OT_bake_gdrb_animation,
    POSE_OT_set_gdrb_character_milo,
    VIEW3D_MT_milo_animation,
    IMPORT_OT_rb3_skeleton,
    IMPORT_OT_dc1_skeleton,
    IMPORT_OT_dc3_skeleton,
    IMPORT_OT_gh2_skeleton,
    IMPORT_OT_gh2_meshes,
    IMPORT_OT_rb3_viseme_set,
    IMPORT_OT_gdrb_viseme_set,
    IMPORT_OT_dc1_viseme_set,
    IMPORT_OT_rb2_viseme_set,
    IMPORT_OT_tbrb_viseme_set,
    IMPORT_OT_gh2_viseme_set,
    IMPORT_OT_gh2_voc,
    IMPORT_OT_rb3_lipsync,
    POSE_OT_bake_lipsync_preview,
    EXPORT_OT_dc1_viseme_milo,
    EXPORT_OT_gdrb_body_performance_milo,
    EXPORT_OT_rb3_clip_inject,
    EXPORT_OT_dc3_boomy_clips,
    VIEW3D_MT_milo_lipsync,
    TOPBAR_MT_milo_skeleton_import,
    TOPBAR_MT_milo_mesh_import,
    TOPBAR_MT_milo_charclip_import,
    TOPBAR_MT_milo_viseme_import,
    TOPBAR_MT_milo_lipsync_import,
)


def register():
    _register_icons()
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Material.gltfmilo_settings = PointerProperty(type=GltfMiloMaterialSettings)
    bpy.types.Scene.gltfmilo_rb3_preview = PointerProperty(type=GltfMiloRB3PreviewSettings)
    bpy.types.Armature.gltfmilo_hair = PointerProperty(type=GltfMiloHairSettings)
    bpy.types.Bone.gltfmilo_collision = PointerProperty(type=GltfMiloCollisionSettings)
    bpy.types.Object.gltfmilo_object = PointerProperty(type=GltfMiloObjectSettings)
    rb2_creator_textures.register()
    rb2_proportions.register()
    rb2_character_importer.register()
    rb3_proportions.register()
    rb3_face.register()
    rb3_textures.register()
    rb3_character_importer.register()
    lrb_textures.register()
    lrb_character_importer.register()
    _register_coll_draw_handler()
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import)
    # Baking is a required step after importing a .lipsync, so it needs a home in both
    # Object and Pose mode menus rather than living only in F3 search.
    bpy.types.VIEW3D_MT_object.append(menu_func_lipsync)
    bpy.types.VIEW3D_MT_pose.append(menu_func_lipsync)
    bpy.types.VIEW3D_MT_object.append(menu_func_gdrb_animation)
    bpy.types.VIEW3D_MT_pose.append(menu_func_gdrb_animation)


def unregister():
    bpy.types.VIEW3D_MT_pose.remove(menu_func_gdrb_animation)
    bpy.types.VIEW3D_MT_object.remove(menu_func_gdrb_animation)
    bpy.types.VIEW3D_MT_pose.remove(menu_func_lipsync)
    bpy.types.VIEW3D_MT_object.remove(menu_func_lipsync)
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import)
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export)
    _unregister_coll_draw_handler()
    lrb_character_importer.unregister()
    lrb_textures.unregister()
    rb3_character_importer.unregister()
    rb3_textures.unregister()
    rb3_face.unregister()
    rb3_proportions.unregister()
    rb2_character_importer.unregister()
    rb2_proportions.unregister()
    rb2_creator_textures.unregister()
    del bpy.types.Object.gltfmilo_object
    del bpy.types.Bone.gltfmilo_collision
    del bpy.types.Armature.gltfmilo_hair
    del bpy.types.Scene.gltfmilo_rb3_preview
    del bpy.types.Material.gltfmilo_settings
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    _unregister_icons()


if __name__ == "__main__":
    register()


