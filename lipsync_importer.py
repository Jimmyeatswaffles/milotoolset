"""
Rock Band .lipsync importer.

Reads a raw .lipsync file (the per-frame viseme weight stream the game plays back) and
brings it into Blender as EDITABLE weight channels, plus a separate operator that bakes
those weights into a normal pose Action for previewing.

===========================================================================================
WHY WEIGHTS, NOT A BAKED POSE
===========================================================================================
A .lipsync file holds no pose data at all - only viseme names and per-frame weights. The
poses live in the viseme CharClipSet, imported separately by viseme_importer.py as
VISEME_<name> Actions. This importer deliberately keeps those two things apart:

  .lipsync  ->  one animated custom property per viseme (the source of truth, editable)
  weights + VISEME_* Actions  ->  baked pose Action (a disposable preview, regenerate at will)

Blending N weighted poses down into resolved bone transforms is lossy and NOT invertible -
many different weight combinations land on visually similar bone poses. If the baked pose
were the source of truth, a hand-edited result could never be written back out to a valid
.lipsync. Keeping the weight curves as the real data means editing and exporting are
symmetric operations, which is what makes the intended workflow possible: auto-generate
lipsync from karaoke phonemes elsewhere, import it here, then hand-key the eyelid and
expression channels that phoneme-based tools never touch, and export the combined result.

===========================================================================================
FORMAT NOTES (verified against a retail RB3 song.lipsync)
===========================================================================================
Big-endian throughout. Header, then a viseme name table, then a keyframe stream in which
each frame lists only the visemes whose weight CHANGED on that frame, as (index, weight)
byte pairs. Weights are 0-255 and normalise to 0-1.

Versions 0-2 exist and the layout is NOT identical between them. Version 1 appends a
`propanim` NumString after the keyframe stream; retail RB3 song files are version 0 and
have no such field, while files produced by song-packaging tools are version 1 with an
EMPTY propanim - a bare 00 00 00 00. That single trailing length word is why those files
used to parse perfectly right up to the final trailing-byte check and then get rejected.

The header's second word (`subversion` here, `always2` in the format notes) selects the
rest of the layout: 2 means a dtaImport string plus a count/byte-count keyframe stream,
which is what every file checked so far uses. The other branches - a sampled-fps float, a
player-type table when it's 0, and an offset-table keyframe layout when it isn't 2 - are
implemented from the format notes but are UNTESTED, with no sample to hand. They validate
their own structure and raise rather than returning quietly wrong data.

Viseme tables come in more than one size. Retail RB3 songs reference 65 visemes including
the exp_* performance clips; tool-generated files typically use a reduced 36-entry table
covering phonemes plus a few brow shapes, with no eyelid or expression clips at all. Both
work - matching is by NAME, never by index - and the reduced case is called out in the log
since those missing channels are exactly what a hybrid hand-editing pass would add.

Weight persistence is HOLD-UNTIL-CHANGED, not re-declared-every-frame. That's directly
observable in the data: a viseme's weight ramps smoothly on consecutive frames and then
writes an explicit 0 before dropping out of the stream entirely. If an absent viseme
already meant zero, writing that 0 would be pointless. Long holds confirm it from the
other direction - Brow_down sets 77 and then isn't mentioned again for 683 frames (23
seconds), which only makes sense as a held expression. Hence CONSTANT interpolation on
the imported curves by default: the value persists until the next explicit change,
exactly as the game plays it.

The stream is a fixed 30 Hz. Frame N of the file maps to Blender frame N + 1 (Blender
timelines conventionally start at 1). If the scene isn't at 30 fps the mapping drifts, so
the operator warns rather than silently resampling.

===========================================================================================
KNOWN GAPS
===========================================================================================
1. Export isn't implemented yet. The weight curves are stored in a form designed to make
   it straightforward - sample each channel at 30 Hz, diff against the previous frame,
   emit (index, weight) pairs for whatever changed - but that's still to be written.
2. The bake blends rotations by weighted-averaging quaternions and renormalising, which
   is an approximation of true spherical blending. At the small per-viseme rotations in
   this data (mostly under 30 degrees) the error is negligible, and it's what makes N-way
   weighted blending tractable in one pass. It is NOT the same as Blender's NLA stacking,
   which composes sequentially and would diverge on overlapping channels.
3. Baking keys every bone on every frame in the range, so a full-length song is a very
   large amount of keyframe data. The operator defaults to the scene's frame range and
   reports an estimate rather than trying to bake 400 seconds by default.
"""

import struct

import bpy
from bpy.props import StringProperty, BoolProperty, IntProperty, EnumProperty
from bpy_extras.io_utils import ImportHelper
from mathutils import Quaternion

from .utilities import _log
from .viseme_importer import (
    _MILO_VISEME_TAG, _MILO_VISEME_NAME, _get_or_create_channelbag,
    _MILO_NEUTRAL_TAG, _MILO_NEUTRAL_ARMATURE,
)


LIPSYNC_FPS = 30.0
WEIGHT_PROP_PREFIX = "viseme_"
_LIPSYNC_SONG_PROP = "milo_lipsync_song"
_LIPSYNC_VISEMES_PROP = "milo_lipsync_visemes"


class LipsyncImportError(Exception):
    """Raised when a .lipsync file can't be parsed."""
    pass


# ---------------------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------------------

def parse_lipsync(filepath):
    """Parses a .lipsync file into
    {version, subversion, dta_import, visemes, frames} where `frames` is a list (one entry
    per 30Hz frame) of [(viseme_index, weight_byte), ...] holding only that frame's CHANGES.

    Raises LipsyncImportError with a specific reason if anything doesn't add up - including
    a trailing-bytes check, since a clean parse should consume the file exactly."""
    with open(filepath, 'rb') as f:
        data = f.read()

    if len(data) < 16:
        raise LipsyncImportError("file is too small to be a .lipsync")

    try:
        return _parse_lipsync_body(data)
    except LipsyncImportError:
        raise
    except (struct.error, IndexError) as e:
        # A truncated file otherwise surfaces a raw struct/index error naming byte
        # offsets, which tells the user nothing actionable.
        raise LipsyncImportError(
            f"file ended unexpectedly while reading - it looks truncated or corrupt "
            f"({e})") from e


def _parse_lipsync_body(data):
    p = 0

    def u32():
        nonlocal p
        v = struct.unpack_from('>I', data, p)[0]; p += 4; return v

    def f32():
        nonlocal p
        v = struct.unpack_from('>f', data, p)[0]; p += 4; return v

    def numstring(max_len=4096):
        nonlocal p
        n = u32()
        if n > max_len or p + n > len(data):
            raise LipsyncImportError(f"implausible string length {n} at offset {p-4:#x}")
        s = data[p:p + n].decode('latin-1'); p += n
        return s

    version = u32()
    subversion = u32()
    if version > 2:
        raise LipsyncImportError(
            f"unsupported .lipsync version {version} (known versions are 0-2)")

    dta_import = ''
    sampled_fps = None
    if subversion == 2:
        dta_import = numstring()
        embed_dtb = data[p]; p += 1
        if embed_dtb:
            raise LipsyncImportError(
                "this file embeds a DTB block, which isn't parsed yet")
        u32()           # unknown, always 0 in the files checked
    else:
        sampled_fps = f32()

    viseme_count = u32()
    if viseme_count > 4096:
        raise LipsyncImportError(f"implausible viseme count {viseme_count}")
    visemes = [numstring(256) for _ in range(viseme_count)]

    players = []
    if subversion == 0:
        # UNTESTED: no sample of this layout to hand, but the format notes document a
        # player-type table here. Validated loosely so a wrong guess fails loudly.
        player_count = u32()
        if player_count > 64:
            raise LipsyncImportError(f"implausible player count {player_count}")
        players = [numstring(256) for _ in range(player_count)]

    frames = []
    if subversion == 2:
        frame_count = u32()
        byte_count = u32()
        if p + byte_count > len(data):
            raise LipsyncImportError(
                f"keyframe block claims {byte_count} bytes but only {len(data)-p} remain")
        start = p
        for i in range(frame_count):
            if p >= len(data):
                raise LipsyncImportError(f"ran out of data at frame {i} of {frame_count}")
            change_count = data[p]; p += 1
            changes = []
            for _ in range(change_count):
                idx, weight = data[p], data[p + 1]; p += 2
                if idx >= viseme_count:
                    raise LipsyncImportError(
                        f"frame {i} references viseme index {idx}, but the table only "
                        f"has {viseme_count} entries")
                changes.append((idx, weight))
            frames.append(changes)
        consumed = p - start
        if consumed != byte_count:
            raise LipsyncImportError(
                f"keyframe stream consumed {consumed} bytes but the header declared "
                f"{byte_count}")
    else:
        # UNTESTED: the offset-table layout. Same change records, but frame boundaries
        # come from an offset table instead of an inline count, and the table has one
        # more entry than there are frames (the final entry closes the last frame).
        frame_count = u32()
        offsets = [u32() for _ in range(frame_count)]
        base = p
        for i in range(frame_count - 1):
            blob_start, blob_end = base + offsets[i], base + offsets[i + 1]
            if not (base <= blob_start <= blob_end <= len(data)):
                raise LipsyncImportError(f"frame {i} offsets fall outside the file")
            q = blob_start
            change_count = data[q]; q += 1
            changes = []
            for _ in range(change_count):
                idx, weight = data[q], data[q + 1]; q += 2
                if idx >= viseme_count:
                    raise LipsyncImportError(
                        f"frame {i} references viseme index {idx}, but the table only "
                        f"has {viseme_count} entries")
                changes.append((idx, weight))
            if q != blob_end:
                raise LipsyncImportError(
                    f"frame {i} has {blob_end-q} leftover byte(s) - the offset-table "
                    f"layout may differ from what's implemented here")
            frames.append(changes)
        p = base + offsets[-1] if offsets else base

    # Version 1 appends a propanim reference after the keyframe stream. Files written by
    # song-packaging tools are version 1 with an EMPTY propanim, i.e. a bare 00 00 00 00,
    # which is why they otherwise parse perfectly and then trip the trailing-byte check.
    propanim = ''
    if version == 1:
        propanim = numstring()
    elif len(data) - p >= 4:
        # Onyx (the custom-song toolkit) writes that same propanim reference - empty, a bare
        # 00 00 00 00 - while labelling the file version 0. Seen on its TBRB lipsync
        # (john.lipsync: version 0, subversion 2, 3903 frames, a keyframe block exactly as
        # long as it declares, then those four zero bytes). Accepted only when it's a
        # well-formed string that ends the file exactly, so other leftovers still fail.
        n = struct.unpack_from('>I', data, p)[0]
        if p + 4 + n == len(data) and n <= 4096:
            propanim = numstring()

    if p != len(data):
        raise LipsyncImportError(
            f"{len(data)-p} unexpected trailing byte(s) after a complete parse - this "
            f"may be a .lipsync variant that isn't supported yet")

    return dict(version=version, subversion=subversion, dta_import=dta_import,
                visemes=visemes, frames=frames, propanim=propanim,
                players=players, sampled_fps=sampled_fps)


def expand_weight_tracks(parsed):
    """Turns the sparse change-stream into {viseme_name: [(frame_index, weight_0_to_1)]},
    keeping ONLY the frames where that viseme's weight actually changed.

    Because playback holds the last value until the next change (see module docstring),
    the sparse points plus CONSTANT interpolation reproduce the stream exactly, with no
    need to materialise a value per viseme per frame. For a real song that's the
    difference between a few thousand keyframes and several hundred thousand."""
    visemes = parsed['visemes']
    tracks = {name: [] for name in visemes}
    current = {}
    for frame_idx, changes in enumerate(parsed['frames']):
        for idx, weight in changes:
            name = visemes[idx]
            value = weight / 255.0
            if current.get(name) != value:
                tracks[name].append((frame_idx, value))
                current[name] = value
    return tracks


# ---------------------------------------------------------------------------------------
# Blender: weight channels
# ---------------------------------------------------------------------------------------

def _weight_path(viseme_name):
    return f'["{WEIGHT_PROP_PREFIX}{viseme_name}"]'


def ensure_weight_props(obj, viseme_names):
    """Creates a 0-1 custom property per viseme on the object, so the channels show up as
    real sliders in the sidebar and are keyframeable/editable like anything else."""
    for name in viseme_names:
        key = WEIGHT_PROP_PREFIX + name
        if key not in obj:
            obj[key] = 0.0
        try:
            ui = obj.id_properties_ui(key)
            ui.update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0,
                      description=f"Blend weight for viseme '{name}'")
        except (AttributeError, TypeError):
            pass    # older API; the property still works, just without UI clamping


def build_lipsync_action(obj, song_name, tracks, interpolation='CONSTANT'):
    """Writes the weight tracks into a new Action as one F-Curve per viseme."""
    action_name = f"LIPSYNC_{song_name}"
    existing = bpy.data.actions.get(action_name)
    if existing is not None:
        bpy.data.actions.remove(existing)
    action = bpy.data.actions.new(action_name)
    action[_LIPSYNC_SONG_PROP] = song_name
    action[_LIPSYNC_VISEMES_PROP] = sorted(tracks.keys())

    slot = action.slots.new(id_type='OBJECT', name=obj.name)
    channelbag = _get_or_create_channelbag(action, slot)

    total_keys = 0
    for name, points in tracks.items():
        if not points:
            continue
        fc = channelbag.fcurves.new(_weight_path(name), index=0)
        grp = channelbag.groups.get("Visemes") or channelbag.groups.new("Visemes")
        fc.group = grp
        for frame_idx, value in points:
            # file frame 0 -> Blender frame 1
            kp = fc.keyframe_points.insert(frame_idx + 1, value, options={'FAST'})
            kp.interpolation = interpolation
        total_keys += len(points)

    return action, total_keys


# ---------------------------------------------------------------------------------------
# Blender: baking weights + viseme poses into a preview Action
# ---------------------------------------------------------------------------------------

def _action_channelbag(action):
    if not len(action.layers):
        return None
    layer = action.layers[0]
    if not len(layer.strips) or not len(action.slots):
        return None
    return layer.strips[0].channelbag(action.slots[0], ensure=False)


def collect_viseme_poses():
    """Gathers every imported viseme Action into
    {viseme_name: {'loc': {bone: [x,y,z]}, 'quat': {bone: [w,x,y,z]}, 'euler': {bone: z}}}.

    Reads the stored keyframe values directly rather than evaluating the Actions, which is
    valid because viseme_importer writes each as a single static pose on frame 1."""
    poses = {}
    for action in bpy.data.actions:
        if not action.get(_MILO_VISEME_TAG):
            continue
        name = action.get(_MILO_VISEME_NAME)
        if not name:
            continue
        cb = _action_channelbag(action)
        if cb is None:
            continue
        entry = {'loc': {}, 'quat': {}, 'euler': {}}
        for fc in cb.fcurves:
            if not len(fc.keyframe_points):
                continue
            path = fc.data_path
            if not path.startswith('pose.bones["'):
                continue
            bone = path[len('pose.bones["'):path.index('"]')]
            value = fc.keyframe_points[0].co[1]
            if path.endswith('.location'):
                entry['loc'].setdefault(bone, [0.0, 0.0, 0.0])[fc.array_index] = value
            elif path.endswith('.rotation_quaternion'):
                entry['quat'].setdefault(bone, [1.0, 0.0, 0.0, 0.0])[fc.array_index] = value
            elif path.endswith('.rotation_euler') and fc.array_index == 2:
                entry['euler'][bone] = value
        poses[name] = entry
    return poses


def collect_neutral(armature_name):
    """The neutral layer for an armature - the VISEME_Base Action built from its viseme set's
    Base clip - as {'loc': {bone: [x,y,z]}, 'quat': {bone: Quaternion}}, or None.

    The game builds a face as Base plus the weighted visemes, so the bake puts this under
    every frame. Only a neutral imported onto THIS armature is used: falling back to "the
    only one in the file" would layer one character's Base under another's face - George's
    under Paul's, for instance - since each Beatle's Base is his own."""
    mine = [a for a in bpy.data.actions
            if a.get(_MILO_NEUTRAL_TAG) and a.get(_MILO_NEUTRAL_ARMATURE) == armature_name]
    if not mine:
        return None
    pick = mine[0]
    cb = _action_channelbag(pick)
    if cb is None:
        return None
    loc, quat = {}, {}
    for fc in cb.fcurves:
        if not len(fc.keyframe_points) or not fc.data_path.startswith('pose.bones["'):
            continue
        bone = fc.data_path[len('pose.bones["'):fc.data_path.index('"]')]
        value = fc.keyframe_points[0].co[1]
        if fc.data_path.endswith('.location'):
            loc.setdefault(bone, [0.0, 0.0, 0.0])[fc.array_index] = value
        elif fc.data_path.endswith('.rotation_quaternion'):
            quat.setdefault(bone, [1.0, 0.0, 0.0, 0.0])[fc.array_index] = value
    if not loc and not quat:
        return None          # rest pose already matches Base - nothing to layer
    return {'loc': loc, 'quat': {b: Quaternion(v) for b, v in quat.items()},
            'name': pick.name}


def blend_pose(active):
    """Blends weighted viseme poses into a single pose.

    `active` is [(weight, pose_entry), ...] for the visemes with non-zero weight.

    Positions sum linearly - they're offsets from rest, so a weighted sum is exactly the
    intended "N shapes applied at N strengths". Rotations are weighted-averaged as
    quaternions and renormalised, with sign alignment against identity so that q and -q
    (the same rotation) can't cancel each other out. Any weight not used up by the active
    visemes is left on identity, so partial weights ease out of the rest pose rather than
    snapping.

    This blends all N at once against the rest pose, which is how the game combines
    visemes - deliberately NOT the sequential composition Blender's NLA stacking would
    apply, since that diverges once two visemes drive the same bone."""
    loc = {}
    euler = {}
    quat_acc = {}
    quat_w = {}

    for weight, entry in active:
        for bone, v in entry['loc'].items():
            acc = loc.setdefault(bone, [0.0, 0.0, 0.0])
            acc[0] += v[0] * weight
            acc[1] += v[1] * weight
            acc[2] += v[2] * weight
        for bone, v in entry['euler'].items():
            euler[bone] = euler.get(bone, 0.0) + v * weight
        for bone, q in entry['quat'].items():
            acc = quat_acc.setdefault(bone, [0.0, 0.0, 0.0, 0.0])
            # align against identity (w>0) so opposite-sign quaternions don't cancel
            sign = -1.0 if q[0] < 0.0 else 1.0
            for i in range(4):
                acc[i] += q[i] * weight * sign
            quat_w[bone] = quat_w.get(bone, 0.0) + weight

    quat = {}
    for bone, acc in quat_acc.items():
        leftover = 1.0 - min(quat_w.get(bone, 0.0), 1.0)
        acc[0] += leftover      # remaining weight rests on identity (1,0,0,0)
        q = Quaternion(acc)
        if q.magnitude < 1e-8:
            q = Quaternion((1.0, 0.0, 0.0, 0.0))
        else:
            q.normalize()
        quat[bone] = q

    return loc, quat, euler


# ---------------------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------------------

class IMPORT_OT_rb3_lipsync(bpy.types.Operator, ImportHelper):
    """Import a Rock Band .lipsync file as editable per-viseme weight channels on the
    active armature. Import the matching viseme set first, then bake a preview to see it"""
    bl_idname = "import_scene.rb3_lipsync"
    bl_label = "Import RB3 Lipsync (.lipsync)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".lipsync"
    filter_glob: StringProperty(default="*.lipsync", options={'HIDDEN'})

    interpolation: EnumProperty(
        name="Interpolation",
        description="How weights behave between keyframes",
        items=[
            ('CONSTANT', "Constant (accurate)",
             "Hold each weight until the next change, exactly as the game plays the "
             "stream back"),
            ('LINEAR', "Linear (smoother)",
             "Ramp between changes. Easier to hand-edit, but not what the game does"),
        ],
        default='CONSTANT',
    )

    set_scene_range: BoolProperty(
        name="Set Scene Frame Range",
        description="Set the scene's start/end frames to cover the imported lipsync",
        default=True,
    )

    def execute(self, context):
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != 'ARMATURE':
            self.report({'ERROR'},
                        "Select the target armature first - weight channels are stored "
                        "on it, alongside its viseme Actions.")
            return {'CANCELLED'}

        try:
            parsed = parse_lipsync(self.filepath)
        except Exception as e:
            _log(f"LIPSYNC IMPORT FAILED: {e}")
            self.report({'ERROR'}, f"Could not parse .lipsync: {e}")
            return {'CANCELLED'}

        import os
        song_name = os.path.splitext(os.path.basename(self.filepath))[0]
        frames = parsed['frames']
        visemes = parsed['visemes']

        _log(f"===== Importing lipsync '{song_name}' from {self.filepath} =====")
        _log(f"  version {parsed['version']}, {len(visemes)} viseme(s), "
             f"{len(frames)} frames ({len(frames)/LIPSYNC_FPS:.1f}s at {LIPSYNC_FPS:g}Hz)")
        if parsed.get('propanim'):
            _log(f"  propanim reference: {parsed['propanim']!r} (not used on import)")
        if len(visemes) <= 40 and not any(v.startswith('exp_') for v in visemes):
            # Tool-generated files typically carry the reduced phoneme-only table, with
            # none of the eyelid/expression clips. Worth flagging, since it's exactly the
            # gap a hybrid workflow would want to fill in by hand afterwards.
            _log(f"  NOTE: this file uses the reduced {len(visemes)}-viseme table and "
                 f"references no exp_* expression clips - typical of tool-generated "
                 f"lipsync. Blink/Squint/expression channels can be hand-keyed on top.")

        # Which of these visemes actually have poses imported?
        available = {a.get(_MILO_VISEME_NAME) for a in bpy.data.actions
                     if a.get(_MILO_VISEME_TAG)}
        # A LEGO Rock Band minifig has no viseme poses at all: its face is shape keys,
        # driven by the face.bdrv tables the LRB character importer stores on the
        # armature, and previewed with Bake Lego Lipsync Preview instead.
        is_lego = bool(arm_obj.get("lrb_face_blendmaps"))
        missing = [] if is_lego else [v for v in visemes if v not in available]
        if is_lego:
            _log("  LEGO Rock Band minifig: no viseme Actions needed - its face uses "
                 "shape keys (see Bake Lego Lipsync Preview)")
        elif not available:
            self.report({'ERROR'},
                        "No viseme Actions found. Import the character's viseme set "
                        "(File > Import > Rock Band 3 Viseme Set) before importing "
                        "lipsync - a .lipsync file contains no pose data of its own.")
            return {'CANCELLED'}
        if missing:
            _log(f"  WARNING: {len(missing)} viseme(s) referenced by this song have no "
                 f"imported pose and will contribute nothing: {', '.join(missing[:10])}"
                 + (" ..." if len(missing) > 10 else ""))

        tracks = expand_weight_tracks(parsed)
        ensure_weight_props(arm_obj, visemes)
        action, total_keys = build_lipsync_action(
            arm_obj, song_name, tracks, self.interpolation)

        if arm_obj.animation_data is None:
            arm_obj.animation_data_create()
        arm_obj.animation_data.action = action
        try:
            arm_obj.animation_data.action_slot = action.slots[0]
        except (AttributeError, IndexError):
            pass

        used = sum(1 for t in tracks.values() if t)
        _log(f"  {used} viseme(s) used by this song, {total_keys} weight keyframe(s) "
             f"written (sparse - only where a weight changes)")

        scene = context.scene
        if self.set_scene_range:
            scene.frame_start = 1
            scene.frame_end = len(frames)
        if abs(scene.render.fps / max(scene.render.fps_base, 1e-6) - LIPSYNC_FPS) > 0.01:
            _log(f"  NOTE: scene is {scene.render.fps/scene.render.fps_base:g} fps but "
                 f"lipsync data is {LIPSYNC_FPS:g} Hz - set the scene to 30 fps or "
                 f"playback timing will drift.")

        summary = (f"Imported '{song_name}': {used} viseme channel(s), {total_keys} "
                   f"keyframe(s), {len(frames)} frames")
        if missing:
            summary += f"; {len(missing)} viseme(s) have no pose (see log)"
        _log(f"===== {summary} =====")
        # The weight channels are custom properties - on their own they animate NOTHING
        # visible, because nothing is driving bones off them yet. Say so explicitly:
        # otherwise the obvious next move is to press play, see a motionless face, and
        # reasonably conclude the import failed.
        if is_lego:
            _log("  NEXT STEP: run Object > Rock Band Lipsync > Bake Lego Lipsync Preview "
                 "on this song's .lipsync or song milo to drive the minifig's face "
                 "shape keys. The weight channels imported here are data only.")
            self.report({'INFO'},
                        summary + " - now run 'Bake Lego Lipsync Preview' to see it move")
            return {'FINISHED'}
        _log("  NEXT STEP: run Object > Rock Band Lipsync > Bake Lipsync Preview to turn "
             "these weights into bone motion. Until then the face will not move on "
             "playback - the weight channels are data, not deformation.")
        self.report({'WARNING' if missing else 'INFO'},
                    summary + " - now run 'Bake Lipsync Preview' to see it move")
        return {'FINISHED'}


class POSE_OT_bake_lipsync_preview(bpy.types.Operator):
    """Bake the armature's viseme weight channels into a normal pose Action so the
    lipsync can be played back. Re-run this any time the weights are edited"""
    bl_idname = "pose.bake_lipsync_preview"
    bl_label = "Bake Lipsync Preview"
    bl_options = {'REGISTER', 'UNDO'}

    frame_start: IntProperty(name="Start Frame", default=1, min=0)
    frame_end: IntProperty(name="End Frame", default=250, min=0)

    separate_action: BoolProperty(
        name="Bake To Separate Action",
        description="Write the baked bone curves into their own Action instead of "
                     "alongside the weight channels. An object can only have ONE Action "
                     "assigned at a time, so a separate Action has to be swapped in "
                     "manually to preview - and swapping it in detaches the weight "
                     "channels. Leave this off unless you specifically want them split",
        default=False,
    )

    def _bake_with_neutral(self, neutral, usable, poses, pose_bones, curve, start, end):
        """Bakes Base + the blended visemes, as the game builds a face.

        Every bone the neutral moves, and every bone any viseme drives, is keyed on every
        frame - including frames where no viseme is active, which then show the neutral face
        rather than holding whatever the last viseme left behind. Positions add (both are
        offsets in the bone's rest frame); rotations compose as neutral then viseme, matching
        how the viseme offsets were authored relative to Base. Returns the keyframe count."""
        loc_bones = set(neutral['loc'])
        quat_bones = set(neutral['quat'])
        euler_bones = set()
        for name in usable:
            p = poses[name]
            loc_bones |= set(p['loc'])
            quat_bones |= set(p['quat'])
            euler_bones |= set(p['euler'])
        loc_bones = {b for b in loc_bones if b in pose_bones}
        quat_bones = {b for b in quat_bones if b in pose_bones}
        euler_bones = {b for b in euler_bones if b in pose_bones}
        for b in quat_bones:
            if pose_bones[b].rotation_mode != 'QUATERNION':
                pose_bones[b].rotation_mode = 'QUATERNION'

        identity = Quaternion((1.0, 0.0, 0.0, 0.0))
        prev = {}
        keys = 0
        for frame in range(start, end + 1):
            active = []
            for name, fc in usable.items():
                w = fc.evaluate(frame)
                if w > 1e-4:
                    active.append((w, poses[name]))
            if active:
                loc, quat, euler = blend_pose(active)
            else:
                loc, quat, euler = {}, {}, {}
            for bone in loc_bones:
                base = neutral['loc'].get(bone, (0.0, 0.0, 0.0))
                v = loc.get(bone, (0.0, 0.0, 0.0))
                path = f'pose.bones["{bone}"].location'
                for i in range(3):
                    curve(path, i, bone).keyframe_points.insert(
                        frame, base[i] + v[i], options={'FAST'})
                keys += 3
            for bone in quat_bones:
                q = neutral['quat'].get(bone, identity) @ quat.get(bone, identity)
                last = prev.get(bone)
                if last is not None and sum(a * b for a, b in zip(q, last)) < 0.0:
                    q = Quaternion((-q[0], -q[1], -q[2], -q[3]))
                prev[bone] = q
                path = f'pose.bones["{bone}"].rotation_quaternion'
                for i in range(4):
                    curve(path, i, bone).keyframe_points.insert(
                        frame, q[i], options={'FAST'})
                keys += 4
            for bone in euler_bones:
                curve(f'pose.bones["{bone}"].rotation_euler', 2, bone
                      ).keyframe_points.insert(frame, euler.get(bone, 0.0),
                                               options={'FAST'})
                keys += 1
        _log(f"  Neutral: layered '{neutral['name']}' under the visemes "
             f"({len(neutral['loc'])} position, {len(neutral['quat'])} rotation offset(s))")
        return keys

    def invoke(self, context, event):
        self.frame_start = context.scene.frame_start
        self.frame_end = context.scene.frame_end
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != 'ARMATURE':
            self.report({'ERROR'}, "Select the armature holding the lipsync weights.")
            return {'CANCELLED'}

        anim = arm_obj.animation_data
        weight_action = anim.action if anim else None
        if weight_action is None:
            self.report({'ERROR'},
                        "No Action assigned - import a .lipsync onto this armature first.")
            return {'CANCELLED'}
        cb = _action_channelbag(weight_action)
        if cb is None:
            self.report({'ERROR'}, "The assigned Action has no animation channels.")
            return {'CANCELLED'}

        # weight fcurves, keyed by viseme name
        weight_fcurves = {}
        prefix = f'["{WEIGHT_PROP_PREFIX}'
        for fc in cb.fcurves:
            if fc.data_path.startswith(prefix) and fc.data_path.endswith('"]'):
                weight_fcurves[fc.data_path[len(prefix):-2]] = fc
        if not weight_fcurves:
            self.report({'ERROR'},
                        "The assigned Action has no viseme weight channels - is this a "
                        "lipsync Action?")
            return {'CANCELLED'}

        poses = collect_viseme_poses()
        if not poses:
            self.report({'ERROR'}, "No viseme Actions found - import the viseme set first.")
            return {'CANCELLED'}

        usable = {n: fc for n, fc in weight_fcurves.items() if n in poses}
        if not usable:
            self.report({'ERROR'},
                        "None of this song's visemes have matching imported poses.")
            return {'CANCELLED'}

        start, end = self.frame_start, self.frame_end
        if end < start:
            self.report({'ERROR'}, "End frame is before start frame.")
            return {'CANCELLED'}

        song = weight_action.get(_LIPSYNC_SONG_PROP, weight_action.name)

        if self.separate_action:
            action_name = f"LIPSYNCBAKE_{song}"
            existing = bpy.data.actions.get(action_name)
            if existing is not None:
                bpy.data.actions.remove(existing)
            bake = bpy.data.actions.new(action_name)
            slot = bake.slots.new(id_type='OBJECT', name=arm_obj.name)
            bake_cb = _get_or_create_channelbag(bake, slot)
        else:
            # Bake INTO the weight Action. A single Action can animate custom properties
            # and pose bones at once, and an object can only have one Action assigned -
            # so keeping both here means playback just works after baking, with the
            # weight channels still sitting right there as the editable source of truth.
            # Baking into a separate Action would force the user to swap Actions to
            # preview, which detaches the very weights they'd want to keep editing.
            action_name = weight_action.name
            bake = weight_action
            bake_cb = cb
            stale = [fc for fc in bake_cb.fcurves
                     if fc.data_path.startswith('pose.bones[')]
            for fc in stale:
                bake_cb.fcurves.remove(fc)
            if stale:
                _log(f"  Cleared {len(stale)} bone curve(s) from a previous bake.")

        pose_bones = arm_obj.pose.bones
        curves = {}

        def curve(path, index, group):
            key = (path, index)
            fc = curves.get(key)
            if fc is None:
                fc = bake_cb.fcurves.new(path, index=index)
                grp = bake_cb.groups.get(group) or bake_cb.groups.new(group)
                fc.group = grp
                curves[key] = fc
            return fc

        _log(f"===== Baking lipsync preview '{song}' frames {start}-{end} =====")
        keys = 0
        neutral = collect_neutral(arm_obj.name)
        if neutral is not None:
            keys += self._bake_with_neutral(neutral, usable, poses, pose_bones, curve,
                                            start, end)
        for frame in (range(start, end + 1) if neutral is None else ()):
            active = []
            for name, fc in usable.items():
                w = fc.evaluate(frame)
                if w > 1e-4:
                    active.append((w, poses[name]))
            if not active:
                continue
            loc, quat, euler = blend_pose(active)

            for bone, v in loc.items():
                if bone not in pose_bones:
                    continue
                path = f'pose.bones["{bone}"].location'
                for i in range(3):
                    curve(path, i, bone).keyframe_points.insert(
                        frame, v[i], options={'FAST'})
                keys += 3
            for bone, q in quat.items():
                if bone not in pose_bones:
                    continue
                path = f'pose.bones["{bone}"].rotation_quaternion'
                for i in range(4):
                    curve(path, i, bone).keyframe_points.insert(
                        frame, q[i], options={'FAST'})
                keys += 4
            for bone, z in euler.items():
                if bone not in pose_bones:
                    continue
                curve(f'pose.bones["{bone}"].rotation_euler', 2, bone
                      ).keyframe_points.insert(frame, z, options={'FAST'})
                keys += 1

        for fc in bake_cb.fcurves:
            fc.update()

        summary = (f"Baked into '{action_name}': {end-start+1} frame(s), "
                   f"{len(curves)} curve(s), {keys} keyframe(s)")
        _log(f"===== {summary} =====")
        if self.separate_action:
            _log("  Assign this Action to the armature to preview it. Note that doing so "
                 "detaches the weight channels, which live on the other Action.")
        else:
            _log("  Press play - the bone curves are in the same Action as the weights, "
                 "so no swapping needed. Re-run this after editing any weight.")
        self.report({'INFO'}, summary)
        return {'FINISHED'}


# ---------------------------------------------------------------------------------------
# Menu entries - the bake operator is a required step, so it needs to be findable without
# resorting to F3 search.
# ---------------------------------------------------------------------------------------

class VIEW3D_MT_milo_lipsync(bpy.types.Menu):
    bl_idname = "VIEW3D_MT_milo_lipsync"
    bl_label = "Rock Band Lipsync"

    def draw(self, context):
        self.layout.operator(POSE_OT_bake_lipsync_preview.bl_idname,
                             text="Bake Lipsync Preview", icon='ACTION')
        # LEGO Rock Band drives face shape keys, not bones: lrb_character_importer.
        try:
            from . import _milo_icon_id
            icon = dict(icon_value=_milo_icon_id('LRB'))
        except Exception:
            icon = dict(icon='SHAPEKEY_DATA')
        self.layout.operator("pose.bake_lrb_lipsync_preview",
                             text="Bake Lego Lipsync Preview", **icon)


def menu_func_lipsync(self, context):
    obj = context.active_object
    if obj is not None and obj.type == 'ARMATURE':
        self.layout.menu(VIEW3D_MT_milo_lipsync.bl_idname)
