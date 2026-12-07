"""Blender helpers used by generated HoloCode scene scripts.

Generated layout code imports this module and calls ``clean_scene()`` followed
by one ``create(...)`` per object, e.g.::

    from codes.gen_func import clean_scene, create

    clean_scene()
    create("chair.glb", loc=(0.0, 1.2, 0.0), rot=(1.0, 0.0, 0.0, 0.0), scale=0.8)

Run the generated script inside Blender's Python (``bpy``) with the repo root
on ``PYTHONPATH``. With ``create(..., eval=True)`` the call returns its
arguments instead of touching Blender, which is used to parse scenes for
evaluation.
"""

import bpy
import math
import os
from pathlib import Path

# Base directory for bare mesh file names passed to ``create``. Absolute paths
# and explicit relative paths ignore it. Can be set via HOLOCODE_MESH_DIR or by
# assigning ``gen_func.base_mesh_dir`` before calling ``create``.
base_mesh_dir = os.environ.get("HOLOCODE_MESH_DIR", "")


def clean_scene():
    # Clear existing mesh objects
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)


def _normalize_quat_wxyz(quat, eps=1e-12):
    w, x, y, z = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < eps:
        return (1.0, 0.0, 0.0, 0.0)
    w, x, y, z = (w / norm, x / norm, y / norm, z / norm)
    if w < 0:
        w, x, y, z = (-w, -x, -y, -z)
    return (w, x, y, z)


def _rotvec_to_quat_wxyz(rotvec, eps=1e-12):
    rx, ry, rz = (float(rotvec[0]), float(rotvec[1]), float(rotvec[2]))
    angle = math.sqrt(rx * rx + ry * ry + rz * rz)
    if angle < eps:
        return (1.0, 0.0, 0.0, 0.0)
    half = angle * 0.5
    s = math.sin(half) / angle
    quat = (math.cos(half), rx * s, ry * s, rz * s)
    return _normalize_quat_wxyz(quat, eps=eps)


def _resolve_rotation_to_quat(rot):
    """
    Convert ``rot`` to a Blender quaternion (w, x, y, z).
    Supported inputs:
    - length 4: quaternion (w, x, y, z)
    - length 3: compact axis-angle (rotvec = axis * angle)
    """
    if rot is None:
        return (1.0, 0.0, 0.0, 0.0)

    if isinstance(rot, (list, tuple)):
        if len(rot) == 4:
            return _normalize_quat_wxyz(rot)
        if len(rot) == 3:
            return _rotvec_to_quat_wxyz(rot)

    raise ValueError(
        f"Unsupported rot format: {rot!r}. "
        "Expected quat(w,x,y,z) or axis-angle rotvec(x,y,z)."
    )


def create(name, loc=(0, 0, 0), rot=(0, 0, 0), scale=None, obj_name=None, des=None, eval=False):
    """
    Import a mesh and place it in the scene.

    name: mesh file name (with extension); absolute or relative path. A bare
        file name is resolved against ``base_mesh_dir``.
    loc: (x, y, z) location.
    rot: quaternion (w, x, y, z) or axis-angle rotvec (x, y, z).
    scale: scalar or (x, y, z) scale; None keeps the imported scale.
    obj_name: object to load from a .blend file (defaults to the first one).
    des: free-form object description (only returned when ``eval=True``).
    eval: if True, return (name, loc, rot, scale, des) without importing.
    """
    if eval: return name, loc, rot, scale, des
    
    path_obj = Path(name)
    if path_obj.is_absolute():
        filepath = str(path_obj)
    elif os.path.sep in name or "/" in name:
        # Explicit relative path, resolved against the current working directory
        filepath = str(path_obj)
    else:
        filepath = str(Path(base_mesh_dir) / name)
    
    # 1. Deselect everything so only newly imported objects end up selected
    bpy.ops.object.select_all(action='DESELECT')

    obj = None
    # 2. Import
    if filepath.endswith('.blend'):
        with bpy.data.libraries.load(filepath, link=False) as (data_from, data_to):
            if obj_name and obj_name in data_from.objects:
                data_to.objects = [obj_name]
            elif data_from.objects:
                data_to.objects = [data_from.objects[0]]
        if data_to.objects:
            obj = data_to.objects[0]
            if obj:
                bpy.context.scene.collection.objects.link(obj)
    elif filepath.endswith('.obj'):
        bpy.ops.wm.obj_import(filepath=filepath)
    elif filepath.endswith('.fbx'):
        bpy.ops.import_scene.fbx(filepath=filepath)
    elif filepath.endswith('.ply'):
        bpy.ops.wm.ply_import(filepath=filepath)
    elif filepath.endswith('.glb') or filepath.endswith('.gltf'):
        bpy.ops.import_scene.gltf(filepath=filepath)
    
    # 3. Fetch the newly imported object
    if obj is None:
        if bpy.context.selected_objects:
            obj = bpy.context.selected_objects[0]
        else:
            print(f"Import failed or file is empty: {filepath}")
            return None

    # --- Location ---
    obj.location = loc

    # --- Scale and rotation ---
    if scale is not None:
        if isinstance(scale, (int, float)):
            scale = (float(scale),) * 3
        obj.scale = scale
    obj.rotation_mode = 'QUATERNION'
    obj.rotation_quaternion = _resolve_rotation_to_quat(rot)

    print(f"Imported: {obj.name}, location: {loc}")
    return obj
