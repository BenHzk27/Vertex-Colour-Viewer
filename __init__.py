# SPDX-License-Identifier: GPL-3.0-or-later
"""
Vertex Color Viewer
-------------------
Inspect the R, G, B and A channels of colour attributes through a material
viewer. Nothing watches the scene: there are no handlers and no timers.

How it works
    Add Viewer puts one shared node group ("VCV Viewer") into each material of
    the meshes that have a colour attribute (meshes without one are skipped and
    keep their normal look), plus two Material Outputs targeted at EEVEE and
    Cycles:

        original shader --> [VCV Viewer] --> [Output: EEVEE]
                                        `--> [Output: Cycles]

    - The group reads the channel toggles straight from the scene with
      Attribute nodes in View Layer mode (vc_viewer_props.show_r and so on),
      so clicking a toggle updates every material live, without Python
      touching any node.
    - It reads each object's default colour attribute with an unnamed Color
      Attribute node, so every object shows its own attribute, even objects
      sharing a material, and switching the default updates live.
    - With every channel off, or when this add-on isn't installed (the scene
      properties then read as 0), the group passes the original shader
      through, so renders look exactly as before.
    - An output targeted at an engine beats an 'All' output for rendering, so
      the original Material Output stays the active one. Exporters (FBX, OBJ,
      glTF) follow the active output and still find the original shader,
      even in files saved with viewers in them.

    Captured when a viewer is added, refreshed by Update Viewers: which shader
    is passed through (plus Volume, Displacement and Thickness links), the
    albedo for Multiply Over Albedo, and whether alpha needs byte decoding.

Colour space
    Blender stores Byte Color RGB as sRGB and the Color Attribute node decodes
    it to linear, but alpha is passed through untouched. The group decodes byte
    alpha the same way so equal stored values look equal on screen.
"""

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty

GROUP_NAME = "VCV Viewer"
GROUP_VERSION = 6                     # bump when the group layout changes; old ones get replaced
TAG_GROUP = "vcv_viewer"              # on our node group: its layout version
TAG_OUTPUT = "vcv_viewer_output"      # on our Material Outputs
TAG_PREV_TARGETS = "vcv_prev_targets" # on our outputs: original outputs we pointed at 'All'
ENGINES = ('EEVEE', 'CYCLES')
SETTINGS = "vc_viewer_props"          # Scene property the shader reads through View Layer attributes
ALBEDO_INPUTS = ("Base Color", "Color", "Albedo", "Diffuse Color")  # checked in this order
IS_BLENDER_5 = bpy.app.version >= (5, 0, 0)


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def _settings(scene):
    return getattr(scene, SETTINGS)


def _any_channel(settings):
    return settings.show_r or settings.show_g or settings.show_b or settings.show_a


def default_color_attribute(obj):
    """The colour attribute the viewer shows for this object (the default /
    render one, camera icon in the list), or None."""
    if obj is None or obj.type != 'MESH' or obj.data is None:
        return None
    attrs = obj.data.color_attributes
    index = attrs.render_color_index
    return attrs[index] if 0 <= index < len(attrs) else None


def active_color_attribute(obj):
    if obj is None or obj.type != 'MESH' or obj.data is None:
        return None
    return obj.data.color_attributes.active_color


def _object_materials(obj):
    seen = {}
    for slot in getattr(obj, "material_slots", ()):
        if slot.material is not None:
            seen[slot.material] = None
    return list(seen)


def _material_is_local(mat):
    return mat.library is None and mat.override_library is None


def _material_has_nodes(mat):
    if mat is None or mat.node_tree is None or getattr(mat, "is_grease_pencil", False):
        return False
    if not IS_BLENDER_5 and not mat.use_nodes:   # use_nodes is deprecated in 5.x
        return False
    return True


def _is_output(node):
    return node.bl_idname == 'ShaderNodeOutputMaterial'


def _is_viewer(node):
    return (node.bl_idname == 'ShaderNodeGroup' and node.node_tree is not None
            and node.node_tree.get(TAG_GROUP) is not None)


def _is_our_output(node):
    return _is_output(node) and bool(node.get(TAG_OUTPUT))


def has_viewer(mat):
    return (mat is not None and mat.node_tree is not None
            and any(_is_viewer(n) or _is_our_output(n) for n in mat.node_tree.nodes))


def viewer_count():
    """Viewer nodes in the file, from the group's user count (no node walk, so
    it's cheap enough for the header). Blender 4.x can over-count after a
    material is copied; it's only used for display."""
    return sum(max(0, g.users - int(g.use_fake_user)) for g in bpy.data.node_groups
               if g.get(TAG_GROUP) is not None)


def _live_link(socket):
    """The link feeding an input socket, ignoring muted and invalid links."""
    for link in socket.links:
        if not link.is_muted and link.is_valid:
            return link
    return None


def _socket(sockets, identifier):
    return next(s for s in sockets if s.identifier == identifier)


def _tag_redraw(context):
    screen = getattr(context, "screen", None)
    for area in (screen.areas if screen else ()):
        if area.type == 'VIEW_3D':
            area.tag_redraw()


# ----------------------------------------------------------------------------
# The viewer node group
# ----------------------------------------------------------------------------

def _math(nodes, links, operation, inputs, location, clamp=False):
    node = nodes.new('ShaderNodeMath')
    node.operation = operation
    node.use_clamp = clamp
    node.location = location
    for index, value in enumerate(inputs):
        if isinstance(value, (int, float)):
            node.inputs[index].default_value = value
        else:
            links.new(value, node.inputs[index])
    return node.outputs[0]


def _mix(nodes, data_type, location, blend='MIX', clamp=False):
    node = nodes.new('ShaderNodeMix')
    node.data_type = data_type
    node.blend_type = blend
    node.clamp_result = clamp
    node.location = location
    kind = 'Float' if data_type == 'FLOAT' else 'Color'
    return (_socket(node.inputs, 'Factor_Float'),
            _socket(node.inputs, 'A_' + kind),
            _socket(node.inputs, 'B_' + kind),
            _socket(node.outputs, 'Result_' + kind))


def _build_viewer_group():
    group = bpy.data.node_groups.new(GROUP_NAME, 'ShaderNodeTree')
    group[TAG_GROUP] = GROUP_VERSION

    iface = group.interface
    iface.new_socket(name="Shader", in_out='OUTPUT', socket_type='NodeSocketShader')
    iface.new_socket(name="Shader", in_out='INPUT', socket_type='NodeSocketShader')
    sock = iface.new_socket(name="Byte Colour", in_out='INPUT', socket_type='NodeSocketFloat')
    sock.default_value, sock.min_value, sock.max_value = 1.0, 0.0, 1.0
    sock = iface.new_socket(name="Albedo Colour", in_out='INPUT', socket_type='NodeSocketColor')
    sock.default_value = (1.0, 1.0, 1.0, 1.0)

    nodes, links = group.nodes, group.links
    g_in = nodes.new('NodeGroupInput')
    g_in.location = (-1500, -500)
    g_out = nodes.new('NodeGroupOutput')
    g_out.location = (1100, 0)

    def gin(identifier_name):
        return next(s for s in g_in.outputs if s.name == identifier_name and s.type != 'CUSTOM')

    # The toggles, read live from the scene. A missing property (add-on not
    # installed) reads as 0, which turns the viewer off.
    def setting(prop, y):
        node = nodes.new('ShaderNodeAttribute')
        node.attribute_type = 'VIEW_LAYER'
        node.attribute_name = f"{SETTINGS}.{prop}"
        node.label = prop
        node.location = (-1500, y)
        return node.outputs['Fac']

    r, g, b, a = (setting(p, y) for p, y in (("show_r", 300), ("show_g", 180),
                                              ("show_b", 60), ("show_a", -60)))
    greyscale = setting("solo_greyscale", -180)
    multiply = setting("multiply_albedo", -300)

    # Each object's default colour attribute.
    attr = nodes.new('ShaderNodeVertexColor')
    attr.layer_name = ""
    attr.location = (-1500, 550)
    colour_in, alpha_in = attr.outputs['Color'], attr.outputs['Alpha']

    # RGB: multiply by the (r, g, b) mask. The dot product with the same mask
    # gives the greyscale value (equal to the channel when only one is on).
    mask = nodes.new('ShaderNodeCombineXYZ')
    mask.location = (-1150, 250)
    links.new(r, mask.inputs['X'])
    links.new(g, mask.inputs['Y'])
    links.new(b, mask.inputs['Z'])

    masked = nodes.new('ShaderNodeVectorMath')
    masked.operation = 'MULTIPLY'
    masked.location = (-900, 500)
    links.new(colour_in, masked.inputs[0])
    links.new(mask.outputs[0], masked.inputs[1])

    dot = nodes.new('ShaderNodeVectorMath')
    dot.operation = 'DOT_PRODUCT'
    dot.location = (-900, 300)
    links.new(colour_in, dot.inputs[0])
    links.new(mask.outputs[0], dot.inputs[1])
    dot_value = next(s for s in dot.outputs if s.name == 'Value')

    # Alpha: exact sRGB -> linear decode for byte colour attributes, so alpha
    # matches the RGB channels (which the Color Attribute node already decodes).
    low = _math(nodes, links, 'MULTIPLY', (alpha_in, 1.0 / 12.92), (-1150, -450))
    high_base = _math(nodes, links, 'MULTIPLY_ADD', (alpha_in, 1.0 / 1.055, 0.055 / 1.055), (-1150, -620))
    high = _math(nodes, links, 'POWER', (high_base, 2.4), (-950, -620))
    above = _math(nodes, links, 'GREATER_THAN', (alpha_in, 0.04045), (-950, -450))
    fac, x, y, decoded = _mix(nodes, 'FLOAT', (-750, -500))
    links.new(above, fac)
    links.new(low, x)
    links.new(high, y)
    fac, x, y, alpha_fixed = _mix(nodes, 'FLOAT', (-550, -400))
    links.new(gin("Byte Colour"), fac)
    links.new(alpha_in, x)
    links.new(decoded, y)
    alpha_masked = _math(nodes, links, 'MULTIPLY', (alpha_fixed, a), (-350, -300))

    # How many channels are on: 0 -> pass through, exactly 1 -> greyscale allowed.
    count = _math(nodes, links, 'ADD', (_math(nodes, links, 'ADD', (r, g), (-1150, -150)),
                                        _math(nodes, links, 'ADD', (b, a), (-1150, -250))), (-950, -200))
    single = _math(nodes, links, 'COMPARE', (count, 1.0, 0.5), (-750, -150))
    use_grey = _math(nodes, links, 'MULTIPLY', (greyscale, single), (-550, -150))
    viewing = _math(nodes, links, 'MINIMUM', (count, 1.0), (-550, -250))

    # Colour view: RGB channels in their own colours, alpha added on top as grey.
    fac, x, y, colour = _mix(nodes, 'RGBA', (-100, 450), blend='ADD', clamp=True)
    fac.default_value = 1.0
    links.new(masked.outputs[0], x)
    links.new(alpha_masked, y)

    grey = _math(nodes, links, 'ADD', (dot_value, alpha_masked), (-100, 200), clamp=True)
    fac, x, y, final = _mix(nodes, 'RGBA', (150, 350))
    links.new(use_grey, fac)
    links.new(colour, x)
    links.new(grey, y)

    # Multiply over the material's albedo when that option is on.
    fac, x, y, shaded = _mix(nodes, 'RGBA', (400, 350), blend='MULTIPLY')
    links.new(multiply, fac)
    links.new(final, x)
    links.new(gin("Albedo Colour"), y)

    emit = nodes.new('ShaderNodeEmission')
    emit.location = (650, 300)
    links.new(shaded, emit.inputs['Color'])

    # Nothing on: the original shader, untouched.
    switch = nodes.new('ShaderNodeMixShader')
    switch.location = (880, 0)
    links.new(viewing, switch.inputs['Fac'])
    links.new(gin("Shader"), switch.inputs[1])
    links.new(emit.outputs['Emission'], switch.inputs[2])
    links.new(switch.outputs['Shader'], g_out.inputs[0])
    return group


def _get_viewer_group():
    for group in bpy.data.node_groups:
        if group.library is None and group.get(TAG_GROUP) == GROUP_VERSION:
            return group
    return _build_viewer_group()


# ----------------------------------------------------------------------------
# Albedo
# ----------------------------------------------------------------------------

def _albedo_input(node, seen):
    """The albedo colour input of a shader, following Mix/Add Shader and reroutes."""
    if node is None or node.as_pointer() in seen:
        return None
    seen.add(node.as_pointer())
    if node.bl_idname == 'NodeReroute':
        link = _live_link(node.inputs[0])
        return _albedo_input(link.from_node, seen) if link else None
    for name in ALBEDO_INPUTS:
        sock = node.inputs.get(name)
        if sock is not None and sock.type == 'RGBA' and sock.enabled:
            return sock
    for sock in node.inputs:
        link = _live_link(sock) if sock.type == 'SHADER' else None
        if link is not None:
            found = _albedo_input(link.from_node, seen)
            if found is not None:
                return found
    return None


def find_albedo_socket(node_tree, output=None):
    """The input socket holding the material's albedo, or None. Starts from the
    shader on output (or the outputs engines render), then falls back to the
    first Principled BSDF."""
    outputs = [output] if output is not None else [node_tree.get_output_node(t) for t in ENGINES]
    seen = set()
    for out in outputs:
        if out is None or _is_our_output(out):
            continue
        link = _live_link(out.inputs['Surface'])
        found = _albedo_input(link.from_node, seen) if link else None
        if found is not None:
            return found
    return next((n.inputs['Base Color'] for n in node_tree.nodes
                 if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)


def _connect_albedo(node_tree, viewer, output):
    """Feed the albedo into the viewer: linked albedo (a texture, say) is linked
    so it stays live; a plain colour is copied."""
    target = viewer.inputs["Albedo Colour"]
    source = find_albedo_socket(node_tree, output)
    link = _live_link(source) if source is not None else None
    if link is not None:
        node_tree.links.new(link.from_socket, target)
    else:
        target.default_value = tuple(source.default_value) if source is not None else (1.0, 1.0, 1.0, 1.0)


# ----------------------------------------------------------------------------
# Adding and removing viewers on a material
# ----------------------------------------------------------------------------

def _insert_viewer(mat, group, byte_colour):
    node_tree = mat.node_tree
    nodes, links = node_tree.nodes, node_tree.links
    active = next((n for n in nodes if _is_output(n) and n.is_active_output), None)

    # What each engine renders now: the viewer passes exactly that through.
    sources = {engine: node_tree.get_output_node(engine) for engine in ENGINES}

    # An existing output targeted at an engine would compete with ours, so it
    # points at 'All' while the viewer is in (recorded, put back on removal).
    retargeted = {n.name: n.target for n in nodes if _is_output(n) and n.target in ENGINES}
    for name in retargeted:
        nodes[name].target = 'ALL'

    anchor = sources['EEVEE'] or sources['CYCLES'] or active
    x, y = (anchor.location.x, anchor.location.y) if anchor else (300.0, 0.0)

    viewers = {}
    for index, engine in enumerate(ENGINES):
        source = sources[engine]
        key = source.as_pointer() if source is not None else None
        viewer = viewers.get(key)
        if viewer is None:
            # Labels only: renaming nodes makes Blender fix animation paths
            # across the whole file, which is slow in big files.
            viewer = nodes.new('ShaderNodeGroup')
            viewer.node_tree = group
            viewer.label = "VC Viewer"
            viewer.location = (x - 240, y + 420 + 260 * len(viewers))
            surface = _live_link(source.inputs['Surface']) if source is not None else None
            if surface is not None:
                links.new(surface.from_socket, viewer.inputs['Shader'])
            viewer.inputs["Byte Colour"].default_value = 1.0 if byte_colour else 0.0
            _connect_albedo(node_tree, viewer, source)
            viewers[key] = viewer

        out = nodes.new('ShaderNodeOutputMaterial')
        out.target = engine
        out.label = f"VC Viewer Output ({'EEVEE' if engine == 'EEVEE' else 'Cycles'})"
        out.location = (x, y + 420 + 160 * index)
        out[TAG_OUTPUT] = True
        if retargeted:
            out[TAG_PREV_TARGETS] = retargeted
        links.new(viewer.outputs[0], out.inputs['Surface'])
        if source is not None:   # Volume, Displacement, Thickness: same as before
            for sock in source.inputs:
                link = _live_link(sock) if sock.name != 'Surface' else None
                target = out.inputs.get(sock.name)
                if link is not None and target is not None:
                    links.new(link.from_socket, target)

    if active is not None:     # exporters follow the active output; keep it the original
        active.is_active_output = True


def _remove_viewers(node_tree):
    """Remove our viewer nodes and outputs and put back output targets.
    Returns True if anything was removed."""
    nodes = node_tree.nodes
    ours = [n for n in nodes if _is_our_output(n)]
    viewers = [n for n in nodes if _is_viewer(n)]
    targets = {}
    for out in ours:
        prev = out.get(TAG_PREV_TARGETS)
        if prev is not None:
            targets.update({str(k): str(v) for k, v in prev.to_dict().items()})
    for node in ours + viewers:
        nodes.remove(node)
    for name, target in targets.items():
        node = nodes.get(name)
        if node is not None and _is_output(node):
            node.target = target
    return bool(ours or viewers)


def remove_from_material(mat):
    if mat is None or mat.node_tree is None or not _material_is_local(mat):
        return False
    changed = _remove_viewers(mat.node_tree)
    if changed:
        mat.node_tree.update_tag()
    return changed


def add_to_material(mat, group, byte_colour):
    """(Re)insert the viewer. Re-inserting picks up rewiring done since."""
    remove_from_material(mat)
    _insert_viewer(mat, group, byte_colour)
    mat.node_tree.update_tag()


# ----------------------------------------------------------------------------
# Working on objects
# ----------------------------------------------------------------------------

def _material_users(materials):
    """Material -> every mesh object in the file that uses it. The whole file
    on purpose: materials are file-wide, so the byte/float choice should
    consider every object that will show the viewer."""
    users = {mat: [] for mat in materials}
    for obj in bpy.data.objects:
        if obj.type == 'MESH':
            for mat in _object_materials(obj):
                if mat in users:
                    users[mat].append(obj)
    return users


def _uses_byte_colour(objects):
    """Byte decode for alpha when most of these objects' default attributes are bytes."""
    kinds = [attr.data_type for attr in map(default_color_attribute, objects) if attr is not None]
    return bool(kinds) and kinds.count('BYTE_COLOR') * 2 >= len(kinds)


def add_to_objects(objects):
    """Add the viewer to the materials of these meshes. Meshes with nothing to
    show (no colour attribute, or none set as default) are skipped, so their
    materials keep their normal look, unless another mesh with an attribute
    brings in the same material."""
    result = {"materials": 0, "linked": set(), "no_attribute": 0, "no_default": 0, "no_material": 0}
    plan = {}
    for obj in objects:
        if obj.type != 'MESH':
            continue
        if default_color_attribute(obj) is None:
            if len(obj.data.color_attributes):
                result["no_default"] += 1
            else:
                result["no_attribute"] += 1
            continue
        materials = _object_materials(obj)
        if not materials:
            result["no_material"] += 1
        for mat in materials:
            if not _material_is_local(mat):
                result["linked"].add(mat.name)
            elif _material_has_nodes(mat):
                plan[mat] = None
    if plan:
        group = _get_viewer_group()
        users = _material_users(plan)
        for mat in plan:
            add_to_material(mat, group, _uses_byte_colour(users[mat]))
            result["materials"] += 1
    return result


def materials_with_viewers():
    return [mat for mat in bpy.data.materials
            if _material_is_local(mat) and mat.node_tree is not None and has_viewer(mat)]


def _mesh_targets(context, scope):
    if scope == 'ALL':
        return [obj for obj in context.view_layer.objects if obj.type == 'MESH']
    return [obj for obj in context.view_layer.objects.selected if obj.type == 'MESH']


# ----------------------------------------------------------------------------
# View transform
# ----------------------------------------------------------------------------

def _force_standard_view(scene):
    settings, view = _settings(scene), scene.view_settings
    if settings.view_forced:
        return True
    saved = (view.view_transform, view.look, view.exposure, view.gamma, view.use_curve_mapping)
    try:
        view.view_transform = 'Standard'
    except TypeError:          # custom OCIO config without 'Standard'
        return False
    (settings.saved_view_transform, settings.saved_look, settings.saved_exposure,
     settings.saved_gamma, settings.saved_curve_mapping) = saved
    view.look = 'None'
    view.exposure = 0.0
    view.gamma = 1.0
    view.use_curve_mapping = False
    settings.view_forced = True
    return True


def _restore_view(scene):
    settings, view = _settings(scene), scene.view_settings
    if not settings.view_forced:
        return
    # If the user picked a different view transform in the meantime, keep theirs.
    if view.view_transform == 'Standard':
        try:
            view.view_transform = settings.saved_view_transform
            view.look = settings.saved_look
        except TypeError:
            pass
        view.exposure = settings.saved_exposure
        view.gamma = settings.saved_gamma
        view.use_curve_mapping = settings.saved_curve_mapping
    settings.view_forced = False


def _on_force_standard_toggle(self, context):
    """Only runs when the user clicks the checkbox."""
    scene = self.id_data
    if self.force_standard:
        if not _force_standard_view(scene):
            self.force_standard = False
    else:
        _restore_view(scene)


def _shader_setting_changed(self, context):
    """Does nothing, on purpose. Blender only notifies the depsgraph about an
    add-on property when it has an update function; that notification (a
    Scene tag, no object re-evaluation) is what makes the viewport pick up the
    new value, which the viewer shader reads through View Layer attributes."""


# ----------------------------------------------------------------------------
# Operators
# ----------------------------------------------------------------------------

SCOPE_ITEMS = (
    ('SELECTED', "Selected", "Materials on the selected objects"),
    ('ALL', "All", "Materials on every mesh in the view layer"),
)


class VIEWVC_OT_add_viewer(bpy.types.Operator):
    """Add the viewer to the materials of the selected objects (or every mesh).
    Meshes without a colour attribute are skipped. Once added, the channel
    toggles update these materials live"""
    bl_idname = "viewvc.add_viewer"
    bl_label = "Add Viewer"
    bl_options = {'REGISTER', 'UNDO'}

    scope: EnumProperty(items=SCOPE_ITEMS, default='SELECTED')

    @classmethod
    def poll(cls, context):
        return context.view_layer is not None

    @classmethod
    def description(cls, context, properties):
        if properties.scope == 'ALL':
            return ("Add the viewer to the materials of every mesh in the view layer. "
                    "Meshes without a colour attribute are skipped")
        return ("Add the viewer to the materials of the selected objects. "
                "Meshes without a colour attribute are skipped")

    def execute(self, context):
        result = add_to_objects(_mesh_targets(context, self.scope))
        messages = []
        if result["linked"]:
            messages.append(f"skipped {len(result['linked'])} linked material(s)")
        if result["no_attribute"]:
            messages.append(f"skipped {result['no_attribute']} mesh(es) with no colour attribute")
        if result["no_default"]:
            messages.append(f"skipped {result['no_default']} mesh(es) with no default colour attribute "
                            "(use Show Active Attribute)")
        if result["no_material"]:
            messages.append(f"{result['no_material']} mesh(es) have no material")
        if not result["materials"]:
            self.report({'WARNING'}, "No materials to add the viewer to"
                        + (": " + "; ".join(messages) if messages else ""))
            return {'CANCELLED'}
        text = f"Viewer added to {result['materials']} material(s)"
        self.report({'WARNING'} if messages else {'INFO'},
                    text + ("; " + "; ".join(messages) if messages else ""))
        _tag_redraw(context)
        return {'FINISHED'}


class VIEWVC_OT_update_viewers(bpy.types.Operator):
    """Rebuild every viewer: picks up shader rewiring, albedo colour changes and
    byte/float changes made since the viewers were added"""
    bl_idname = "viewvc.update_viewers"
    bl_label = "Update Viewers"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return viewer_count() > 0       # cheap: poll runs on every redraw

    def execute(self, context):
        materials = materials_with_viewers()
        if not materials:
            return {'CANCELLED'}
        group = _get_viewer_group()
        users = _material_users(materials)
        for mat in materials:
            add_to_material(mat, group, _uses_byte_colour(users[mat]))
        self.report({'INFO'}, f"Updated {len(materials)} material(s)")
        _tag_redraw(context)
        return {'FINISHED'}


class VIEWVC_OT_remove_viewer(bpy.types.Operator):
    """Remove the viewer and put the materials back exactly as they were"""
    bl_idname = "viewvc.remove_viewer"
    bl_label = "Remove Viewer"
    bl_options = {'REGISTER', 'UNDO'}

    scope: EnumProperty(items=SCOPE_ITEMS, default='SELECTED')

    @classmethod
    def description(cls, context, properties):
        if properties.scope == 'ALL':
            return ("Remove the viewer from every material in the file and restore the "
                    "view transform")
        return "Remove the viewer from the materials of the selected objects"

    def execute(self, context):
        if self.scope == 'ALL':
            count = sum(remove_from_material(mat) for mat in bpy.data.materials)
            for scene in bpy.data.scenes:
                settings = _settings(scene)
                if settings.force_standard:
                    settings.force_standard = False     # restores the view transform
                _restore_view(scene)
        else:
            materials = {mat: None for obj in context.view_layer.objects.selected
                         for mat in _object_materials(obj)}
            count = sum(remove_from_material(mat) for mat in materials)
        self.report({'INFO'}, f"Removed the viewer from {count} material(s)")
        _tag_redraw(context)
        return {'FINISHED'}


class VIEWVC_OT_show_active_attribute(bpy.types.Operator):
    """Make each selected mesh's active colour attribute (the one you paint) its
    default one, which is what the viewer shows. The default attribute is also
    what renders and many exporters use"""
    bl_idname = "viewvc.show_active_attribute"
    bl_label = "Show Active Attribute"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.view_layer is not None and any(
            obj.type == 'MESH' for obj in context.view_layer.objects.selected)

    def execute(self, context):
        changed = 0
        for obj in context.view_layer.objects.selected:
            attr = active_color_attribute(obj)
            if attr is None:
                continue
            attrs = obj.data.color_attributes
            index = next(i for i, a in enumerate(attrs) if a.name == attr.name)
            if attrs.render_color_index != index:
                attrs.render_color_index = index
                obj.data.update()
                changed += 1
        self.report({'INFO'}, f"Default colour attribute set on {changed} mesh(es)")
        return {'FINISHED'}


# ----------------------------------------------------------------------------
# Settings and UI
# ----------------------------------------------------------------------------

class VCViewerSettings(bpy.types.PropertyGroup):
    """Viewer settings, stored per scene. The viewer shader reads these
    directly, so changing one updates every viewer; no Python touches a node"""
    show_r: BoolProperty(name="Red", description="Show the red channel",
                         default=False, options=set(), update=_shader_setting_changed)
    show_g: BoolProperty(name="Green", description="Show the green channel",
                         default=False, options=set(), update=_shader_setting_changed)
    show_b: BoolProperty(name="Blue", description="Show the blue channel",
                         default=False, options=set(), update=_shader_setting_changed)
    show_a: BoolProperty(name="Alpha",
                         description="Show the alpha channel. Combined with R, G or B it is "
                                     "added on top as grey",
                         default=False, options=set(), update=_shader_setting_changed)
    solo_greyscale: BoolProperty(
        name="Single Channel as Greyscale",
        description="When only one channel is on, show it as greyscale instead of in its own "
                    "colour. Two or more channels are always shown in colour",
        default=True, options=set(), update=_shader_setting_changed)
    multiply_albedo: BoolProperty(
        name="Multiply Over Albedo",
        description="Multiply the viewed vertex colour over the material's albedo (the Base "
                    "Color of its shader, including any texture plugged into it), shown unlit",
        default=False, options=set(), update=_shader_setting_changed)
    force_standard: BoolProperty(
        name="Use Standard View Transform",
        description="Switch the scene to the Standard view transform so on-screen brightness "
                    "matches the stored values. Unticking it (or Remove All) puts your previous "
                    "colour management settings back",
        default=False, options=set(), update=_on_force_standard_toggle)

    # Internal: colour management settings saved while Standard is forced.
    view_forced: BoolProperty(default=False, options={'HIDDEN'})
    saved_view_transform: StringProperty(options={'HIDDEN'})
    saved_look: StringProperty(options={'HIDDEN'})
    saved_exposure: FloatProperty(default=0.0, options={'HIDDEN'})
    saved_gamma: FloatProperty(default=1.0, options={'HIDDEN'})
    saved_curve_mapping: BoolProperty(default=False, options={'HIDDEN'})


class VIEWVC_PT_popover(bpy.types.Panel):
    """The dropdown panel that houses the viewer controls"""
    bl_label = "Vertex Color Viewer"
    bl_idname = "VIEWVC_PT_popover"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'HEADER'
    bl_ui_units_x = 14

    def draw(self, context):
        layout = self.layout
        settings = _settings(context.scene)
        col = layout.column()

        obj = context.active_object
        if obj is not None and obj.type == 'MESH':
            shown, active = default_color_attribute(obj), active_color_attribute(obj)
            materials = _object_materials(obj)
            if shown is not None:
                kind = "Byte" if shown.data_type == 'BYTE_COLOR' else "Float"
                col.label(text=f"Showing: {shown.name} ({kind})", icon='GROUP_VCOL')
            if active is not None and (shown is None or active.name != shown.name):
                box = col.box()
                box.label(text=f"Painting '{active.name}'; the viewer shows the", icon='INFO')
                box.label(text="default attribute (camera icon in the list)")
                box.operator("viewvc.show_active_attribute", icon='RESTRICT_RENDER_OFF')
            if (shown is None and active is None) or not materials \
                    or any(not _material_is_local(m) for m in materials):
                box = col.box()
                if shown is None and active is None:
                    box.label(text="No colour attributes on object", icon='ERROR')
                if not materials:
                    box.label(text="No materials on object", icon='ERROR')
                if any(not _material_is_local(m) for m in materials):
                    box.label(text="Linked materials are skipped", icon='LIBRARY_DATA_DIRECT')
            elif materials and not any(has_viewer(m) for m in materials):
                col.label(text="No viewer on this object yet: click Add", icon='INFO')
        elif obj is not None:
            col.label(text="Active object is not a mesh", icon='INFO')
        col.separator()

        row = col.row(align=True)
        row.scale_y = 1.2
        for prop, label in (("show_r", "R"), ("show_g", "G"), ("show_b", "B"), ("show_a", "A")):
            row.prop(settings, prop, toggle=True, text=label)
        col.prop(settings, "solo_greyscale")
        col.prop(settings, "multiply_albedo")
        col.prop(settings, "force_standard")

        space = context.space_data
        if (_any_channel(settings) and space is not None and space.type == 'VIEW_3D'
                and space.shading.type in {'SOLID', 'WIREFRAME'}):
            box = col.box()
            box.label(text="Switch shading to see the viewer:", icon='INFO')
            row = box.row(align=True)
            row.prop_enum(space.shading, "type", 'MATERIAL')
            row.prop_enum(space.shading, "type", 'RENDERED')

        col.separator()
        count = viewer_count()
        row = col.row(align=True)
        row.operator("viewvc.add_viewer", text="Add to Selected", icon='ADD').scope = 'SELECTED'
        row.operator("viewvc.add_viewer", text="Add to All").scope = 'ALL'
        col.operator("viewvc.update_viewers", icon='FILE_REFRESH')
        row = col.row(align=True)
        row.operator("viewvc.remove_viewer", text="Remove Selected", icon='X').scope = 'SELECTED'
        sub = row.row(align=True)
        sub.alert = count > 0
        sub.operator("viewvc.remove_viewer", text=f"Remove All ({count})" if count else "Remove All",
                     icon='LOOP_BACK').scope = 'ALL'


def draw_vc_header_button(self, context):
    """The popover button in the 3D Viewport header (red while a viewer is showing)"""
    settings = getattr(context.scene, SETTINGS, None)
    layout = self.layout
    layout.separator()
    row = layout.row(align=True)
    row.alert = settings is not None and _any_channel(settings) and viewer_count() > 0
    row.popover("VIEWVC_PT_popover", text="VCV", icon='GROUP_VCOL')


# ----------------------------------------------------------------------------
# Registration
# ----------------------------------------------------------------------------

classes = (
    VCViewerSettings,
    VIEWVC_OT_add_viewer,
    VIEWVC_OT_update_viewers,
    VIEWVC_OT_remove_viewer,
    VIEWVC_OT_show_active_attribute,
    VIEWVC_PT_popover,
)


def _cleanup_stale_registration():
    """Clear anything left from an earlier register() of this module."""
    bpy.types.VIEW3D_HT_header.remove(draw_vc_header_button)   # no error if absent
    if hasattr(bpy.types.Scene, SETTINGS):
        delattr(bpy.types.Scene, SETTINGS)                       # stored values survive
    for cls in reversed(classes):
        for candidate in (getattr(bpy.types, cls.__name__, None), cls):
            if candidate is not None and getattr(candidate, "is_registered", False):
                try:
                    bpy.utils.unregister_class(candidate)
                except RuntimeError:
                    pass


def register():
    _cleanup_stale_registration()
    for cls in classes:
        bpy.utils.register_class(cls)
    setattr(bpy.types.Scene, SETTINGS, PointerProperty(type=VCViewerSettings))
    bpy.types.VIEW3D_HT_header.append(draw_vc_header_button)


def unregister():
    # Leftover viewers would be harmless (they pass the original shader through
    # once the settings are gone), but without the add-on there'd be no button
    # to remove them, so take them out now.
    try:
        for mat in bpy.data.materials:
            remove_from_material(mat)
        for scene in bpy.data.scenes:
            _restore_view(scene)
    except Exception:
        pass
    bpy.types.VIEW3D_HT_header.remove(draw_vc_header_button)
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
    if hasattr(bpy.types.Scene, SETTINGS):
        delattr(bpy.types.Scene, SETTINGS)


if __name__ == "__main__":
    register()
