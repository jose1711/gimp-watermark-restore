#!/usr/bin/env python3
"""OpenCV watermark restoration commands for GIMP 3."""

import sys

import gi

gi.require_version("Gimp", "3.0")
gi.require_version("Gegl", "0.4")
from gi.repository import Gegl, Gimp, GLib, GObject


AUTO = "plug-in-watermark-restore-grid"
MANUAL = "plug-in-watermark-restore-selection"
PIXEL_FORMAT = "R'G'B'A float"
COMMANDS = {
    AUTO: ("Remove Repeating Watermark", "Estimate the watermark grid from the active layer and restore the image."),
    MANUAL: ("Remove Watermark in Selection", "Fill the selected area with information from surrounding pixels."),
}
INPAINT_METHODS = (
    ("telea", "Telea", "Fill pixels from the edge of the mask inward."),
    ("ns", "Navier–Stokes", "Extend nearby colors and edges into the mask."),
)
GRID_METHODS = (
    ("refined", "Refined YCrCb", "Restore luminance and color separately, then reduce remaining traces of the watermark."),
    ("ycrcb", "Basic YCrCb", "Restore luminance and color separately."),
    *INPAINT_METHODS,
)


def show_options(procedure, config, source, pixels, render, cv, np):
    gi.require_version("GimpUi", "3.0")
    gi.require_version("Gtk", "3.0")
    from gi.repository import GimpUi, Gtk

    GimpUi.init("watermark_restore.py")
    name = procedure.get_name()
    title = COMMANDS[name][0]
    dialog = GimpUi.ProcedureDialog.new(procedure, config, title)
    dialog.set_ok_label("Restore")
    preview = dialog.get_drawable_preview("watermark-preview", source)
    controls = ["grid-width", "grid-height"] if name == AUTO else ["radius"]
    options = dialog.fill_box("watermark-options", [*controls, "method"])
    options.set_valign(Gtk.Align.START)
    preview.set_valign(Gtk.Align.START)
    status = Gtk.Label(xalign=0, wrap=True, max_width_chars=34)
    status.set_no_show_all(True)
    options.pack_start(status, False, False, 4)
    layout = dialog.fill_box("watermark-layout", ["watermark-preview", "watermark-options"])
    layout.set_orientation(Gtk.Orientation.HORIZONTAL)
    layout.set_spacing(18)
    dialog.fill(["watermark-layout"])

    def update_preview(view):
        x, y = view.get_position()
        width, height = view.get_size()
        if width <= 0 or height <= 0:
            return
        region = np.s_[y:y + height, x:x + width]
        try:
            restored = render()[region]
        except (ValueError, cv.error) as error:
            view.draw()
            status.set_text(str(error))
            status.show()
            return
        status.hide()
        rgba = cv.cvtColor(restored, cv.COLOR_BGR2RGBA)
        rgba[..., 3] = np.rint(pixels[region][..., 3].clip(0, 1) * 255).astype(np.uint8)
        height, width = rgba.shape[:2]
        # The selection blend is already baked into render(); draw it directly.
        view.get_area().draw(0, 0, width, height, Gimp.ImageType.RGBA_IMAGE, rgba.tobytes(), 4 * width)

    preview.connect("invalidated", update_preview)
    settings_handler = config.connect("notify", lambda *_: preview.invalidate())
    preview.invalidate()
    try:
        return dialog.run()
    finally:
        config.disconnect(settings_handler)
        dialog.destroy()


def repair_selection(photo, mask, method, radius, cv, np):
    damaged = (mask > 0).astype(np.uint8)
    if not damaged.any():
        raise ValueError("The selection does not overlap the active layer.")
    if damaged.all():
        raise ValueError("Leave some pixels around the watermark unselected for inpainting.")
    algorithm = cv.INPAINT_TELEA if method == "telea" else cv.INPAINT_NS
    patched = cv.inpaint(photo, damaged, radius, algorithm)
    weight = mask[..., None].astype(np.float32) / 255
    return np.rint(photo + weight * (patched.astype(np.float32) - photo)).astype(np.uint8)


def read_layer(source, cv, np):
    width, height = source.get_width(), source.get_height()
    rect = Gegl.Rectangle.new(0, 0, width, height)
    offset_ok, offset_x, offset_y = source.get_offsets()
    if not offset_ok:
        raise ValueError("Could not read the layer position.")

    buffer = source.get_buffer()
    pixels = np.frombuffer(
        buffer.get(rect, 1.0, PIXEL_FORMAT, Gegl.AbyssPolicy.NONE), dtype=np.float32
    ).reshape(height, width, 4).copy()
    photo = np.rint(pixels[..., :3].clip(0, 1) * 255).astype(np.uint8)
    photo = cv.cvtColor(photo, cv.COLOR_RGB2BGR)
    return rect, (offset_x, offset_y), pixels, photo


def read_selection(image, offsets, shape, np):
    height, width = shape[:2]
    rect = Gegl.Rectangle.new(*offsets, width, height)
    buffer = image.get_selection().get_buffer()
    raw = buffer.get(rect, 1.0, "Y u8", Gegl.AbyssPolicy.NONE)
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width)


def insert_result(image, source, rect, offsets, pixels, photo, restored, np):
    changed = np.any(restored != photo, axis=2)
    if not changed.any():
        raise ValueError("The restoration produced no changes in this layer.")
    pixels[changed, :3] = restored[changed, ::-1] / 255

    result = source.copy()
    result.set_name(f"{source.get_name()} – watermark restoration")
    result_buffer = result.get_buffer()
    result_buffer.set(rect, PIXEL_FORMAT, pixels.tobytes())
    result_buffer.flush()

    image.undo_group_start()
    try:
        if not image.insert_layer(result, source.get_parent(), image.get_item_position(source)):
            raise ValueError("Could not insert the restored layer.")
        result.set_offsets(*offsets)
        result.set_visible(True)
        source.set_visible(False)
        result.update(0, 0, rect.width, rect.height)
    finally:
        image.undo_group_end()


def run(procedure, run_mode, image, drawables, config, run_data):
    if len(drawables) != 1 or not isinstance(drawables[0], Gimp.Layer) or drawables[0].is_group():
        return procedure.new_return_values(
            Gimp.PDBStatusType.CALLING_ERROR, GLib.Error(message="Select one image layer.")
        )
    name = procedure.get_name()
    if name == MANUAL and Gimp.Selection.is_empty(image):
        return procedure.new_return_values(
            Gimp.PDBStatusType.EXECUTION_ERROR, GLib.Error(message="Select the watermark area first.")
        )

    try:
        import cv2 as cv
        import numpy as np
        from watermark_engine import estimate_masks, restore
    except ImportError as error:
        return procedure.new_return_values(
            Gimp.PDBStatusType.EXECUTION_ERROR,
            GLib.Error(message=f"GIMP's Python environment requires OpenCV and NumPy. {error}"),
        )

    try:
        source = drawables[0]
        rect, offsets, pixels, photo = read_layer(source, cv, np)
        mask = read_selection(image, offsets, photo.shape, np) if name == MANUAL else None
        last_settings = last_result = None

        def render():
            nonlocal last_settings, last_result
            method = config.get_property("method")
            if name == AUTO:
                grid_shape = (config.get_property("grid-height"), config.get_property("grid-width"))
                settings = (method, grid_shape)
                if settings != last_settings:
                    last_result = restore(photo, *estimate_masks([photo], grid_shape), method)
            else:
                radius = config.get_property("radius")
                settings = (method, radius)
                if settings != last_settings:
                    last_result = repair_selection(photo, mask, method, radius, cv, np)
            last_settings = settings
            return last_result

        if run_mode == Gimp.RunMode.INTERACTIVE:
            if not show_options(procedure, config, source, pixels, render, cv, np):
                return procedure.new_return_values(Gimp.PDBStatusType.CANCEL, None)

        Gimp.progress_init("Restoring image")
        try:
            insert_result(image, source, rect, offsets, pixels, photo, render(), np)
        finally:
            Gimp.progress_end()
    except (ValueError, cv.error) as error:
        return procedure.new_return_values(
            Gimp.PDBStatusType.EXECUTION_ERROR, GLib.Error(message=str(error))
        )
    Gimp.displays_flush()
    return procedure.new_return_values(Gimp.PDBStatusType.SUCCESS, None)


class WatermarkRestore(Gimp.PlugIn):
    def do_set_i18n(self, name):
        return False, None, None

    def do_query_procedures(self):
        return list(COMMANDS)

    def do_create_procedure(self, name):
        label, help_text = COMMANDS[name]
        procedure = Gimp.ImageProcedure.new(self, name, Gimp.PDBProcType.PLUGIN, run, None)
        procedure.set_image_types("RGB*")
        procedure.set_sensitivity_mask(Gimp.ProcedureSensitivityMask.DRAWABLE)
        procedure.set_menu_label(f"{label}…")
        procedure.set_documentation(help_text, help_text, name)
        procedure.add_menu_path("<Image>/Filters/Enhance")
        flags = GObject.ParamFlags.READWRITE
        if name == AUTO:
            procedure.add_int_argument(
                "grid-width", "Horizontal spacing (px)", "Width of one repeat of the watermark pattern.",
                8, 4096, 150, flags,
            )
            procedure.add_int_argument(
                "grid-height", "Vertical spacing (px)", "Height of one repeat of the watermark pattern.",
                8, 4096, 150, flags,
            )
        else:
            procedure.add_int_argument(
                "radius", "Inpainting radius (px)", "Distance over which surrounding pixels are sampled.",
                1, 50, 3, flags,
            )
        choices = GRID_METHODS if name == AUTO else INPAINT_METHODS
        methods = Gimp.Choice.new()
        for index, (key, method_label, description) in enumerate(choices):
            methods.add(key, index, method_label, description)
        procedure.add_choice_argument(
            "method", "Restoration method", "Algorithm used to restore the image.",
            methods, choices[0][0], flags,
        )
        return procedure


Gimp.main(WatermarkRestore.__gtype__, sys.argv)
