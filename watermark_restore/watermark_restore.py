#!/usr/bin/env python3
"""OpenCV watermark restoration commands for GIMP 3."""

import sys
from pathlib import Path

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
    ("profile", "Saved watermark profile", "Restore using a previously saved watermark profile."),
    ("reference", "Best available (references first)", "Use a clean copy, calibrate from reference pairs, or estimate from marked photos."),
    ("blind", "Blind statistical (marked photos only)", "Estimate the white overlay from repeated cells across matching marked photos."),
    ("adaptive", "Adaptive (matching nearby photos)", "Use matching photos in the same folder to reduce broad logo residue."),
    ("refined", "Refined YCrCb", "Restore luminance and color separately, then reduce remaining traces of the watermark."),
    ("ycrcb", "Basic YCrCb", "Restore luminance and color separately."),
    *INPAINT_METHODS,
)


def profile_path(config, property_name):
    selected = config.get_property(property_name)
    if selected is None:
        return None
    path = selected.get_path()
    if path is None:
        raise ValueError("Choose a local file for the watermark profile.")
    return path


def show_options(procedure, config, source, pixels, render, cv, np):
    gi.require_version("GimpUi", "3.0")
    gi.require_version("Gtk", "3.0")
    gi.require_version("GdkPixbuf", "2.0")
    from gi.repository import GdkPixbuf, GimpUi, Gtk

    GimpUi.init("watermark-restore")
    name = procedure.get_name()
    title = COMMANDS[name][0]
    dialog = GimpUi.ProcedureDialog.new(procedure, config, title)
    dialog.set_ok_label("Restore")
    preview = dialog.get_drawable_preview("watermark-preview", source)
    controls = ["detect-grid", "grid-width", "grid-height", "use-nearby", "refine-level", "load-profile", "save-profile"] if name == AUTO else ["radius"]
    options = dialog.fill_box("watermark-options", [*controls, "method"])
    options.set_valign(Gtk.Align.START)
    preview.set_valign(Gtk.Align.START)
    status = Gtk.Label(xalign=0, wrap=True, max_width_chars=34)
    status.set_no_show_all(True)
    options.pack_start(status, False, False, 4)
    fullscreen_button = Gtk.Button.new_with_label("Full-screen preview")
    options.pack_start(fullscreen_button, False, False, 4)
    fullscreen_button.show()
    layout = dialog.fill_box("watermark-layout", ["watermark-preview", "watermark-options"])
    layout.set_orientation(Gtk.Orientation.HORIZONTAL)
    layout.set_spacing(18)
    dialog.fill(["watermark-layout"])
    fullscreen_window = fullscreen_image = fullscreen_status = None
    fullscreen_area = fullscreen_pixbuf = fullscreen_size = None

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

    def fit_fullscreen(*_args):
        nonlocal fullscreen_size
        if fullscreen_pixbuf is None or fullscreen_area is None:
            return
        width, height = fullscreen_area.get_allocated_width(), fullscreen_area.get_allocated_height()
        if width < 2 or height < 2:
            return
        scale = min(width / fullscreen_pixbuf.get_width(), height / fullscreen_pixbuf.get_height())
        size = (max(1, round(fullscreen_pixbuf.get_width() * scale)),
                max(1, round(fullscreen_pixbuf.get_height() * scale)))
        if size != fullscreen_size:
            fullscreen_size = size
            fullscreen_image.set_from_pixbuf(fullscreen_pixbuf.scale_simple(
                *size, GdkPixbuf.InterpType.BILINEAR,
            ))

    def update_fullscreen():
        nonlocal fullscreen_pixbuf, fullscreen_size
        if fullscreen_window is None:
            return
        try:
            restored = render()
        except (ValueError, cv.error) as error:
            fullscreen_status.set_text(str(error))
            fullscreen_status.show()
            return
        fullscreen_status.hide()
        rgba = cv.cvtColor(restored, cv.COLOR_BGR2RGBA)
        rgba[..., 3] = np.rint(pixels[..., 3].clip(0, 1) * 255).astype(np.uint8)
        height, width = rgba.shape[:2]
        fullscreen_pixbuf = GdkPixbuf.Pixbuf.new_from_bytes(
            GLib.Bytes.new(rgba.tobytes()), GdkPixbuf.Colorspace.RGB, True, 8,
            width, height, 4 * width,
        )
        fullscreen_size = None
        fit_fullscreen()

    def close_fullscreen(*_args):
        nonlocal fullscreen_window, fullscreen_image, fullscreen_status
        nonlocal fullscreen_area, fullscreen_pixbuf, fullscreen_size
        fullscreen_window = fullscreen_image = fullscreen_status = None
        fullscreen_area = fullscreen_pixbuf = fullscreen_size = None

    def open_fullscreen(_button):
        nonlocal fullscreen_window, fullscreen_image, fullscreen_status, fullscreen_area
        if fullscreen_window is not None:
            fullscreen_window.present()
            return
        window = Gtk.Window(title=f"{title} — preview")
        window.set_transient_for(dialog)
        window.set_modal(True)
        window.connect("destroy", close_fullscreen)
        def on_key(_window, event):
            if event.keyval == 0xFF1B:  # Escape keysym; avoids importing a conflicting Gdk version.
                window.destroy()
                return True
            return False

        window.connect("key-press-event", on_key)
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        toolbar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        close_button = Gtk.Button.new_with_label("Close preview (Esc)")
        close_button.connect("clicked", lambda *_: window.destroy())
        toolbar.pack_start(close_button, False, False, 8)
        fullscreen_status = Gtk.Label(xalign=0, wrap=True)
        fullscreen_status.set_no_show_all(True)
        toolbar.pack_start(fullscreen_status, True, True, 8)
        content.pack_start(toolbar, False, False, 4)
        fullscreen_area = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        fullscreen_area.set_hexpand(True)
        fullscreen_area.set_vexpand(True)
        fullscreen_image = Gtk.Image()
        fullscreen_image.set_halign(Gtk.Align.CENTER)
        fullscreen_image.set_valign(Gtk.Align.CENTER)
        fullscreen_area.pack_start(fullscreen_image, True, True, 0)
        fullscreen_area.connect("size-allocate", fit_fullscreen)
        content.pack_start(fullscreen_area, True, True, 0)
        window.add(content)
        fullscreen_window = window
        window.fullscreen()
        window.show_all()
        fullscreen_status.hide()
        update_fullscreen()

    fullscreen_button.connect("clicked", open_fullscreen)
    preview.connect("invalidated", update_preview)

    def invalidate_previews(*_args):
        preview.invalidate()
        update_fullscreen()

    settings_handler = config.connect("notify", invalidate_previews)
    preview.invalidate()
    try:
        return dialog.run()
    finally:
        config.disconnect(settings_handler)
        if fullscreen_window is not None:
            fullscreen_window.destroy()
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


def matching_nearby_photos(image, photo, grid_shape, cv, matching_pattern):
    """Use only local photos of the same size and watermark phase."""
    source_file = image.get_file()
    source_path = source_file.get_path() if source_file else None
    if not source_path:
        return [photo]
    path = Path(source_path)
    if not path.is_file():
        return [photo]
    images = [photo]
    try:
        candidates = sorted(path.parent.iterdir())
    except OSError:
        return images
    checked = 0
    for candidate in candidates:
        if len(images) >= 12:
            break
        if candidate == path or candidate.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        checked += 1
        if checked > 32:
            break
        other = cv.imread(str(candidate))
        if other is not None and other.shape == photo.shape and matching_pattern(photo, other, grid_shape):
            images.append(other)
    return images


def matching_marked_photos(image, photo, grid_shape, cv, np, engine):
    """Collect marked images with the same pattern, including scaled versions."""
    photos = [(photo, grid_shape)]
    source_file = image.get_file()
    source_path = source_file.get_path() if source_file else None
    if not source_path:
        return photos
    path = Path(source_path)
    target = engine.pattern_signature(photo, grid_shape)
    checked = 0
    cells = (photo.shape[0] // grid_shape[0]) * (photo.shape[1] // grid_shape[1])
    candidates = sorted(path.parent.iterdir())
    for folder in tuple(candidates):
        if folder.is_dir() and folder.name not in ("blind_restored", "restored"):
            try:
                candidates.extend(sorted(
                    child for child in folder.iterdir()
                    if child.suffix.lower() in (".jpg", ".jpeg")
                ))
            except OSError:
                continue
    for candidate in candidates:
        if candidate == path or candidate.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        if candidate.stem.lower().endswith("reference"):
            continue
        checked += 1
        if checked > 128 or cells >= 1200:
            break
        other = cv.imread(str(candidate))
        if other is None:
            continue
        try:
            grid = engine.detect_grid_shape(other)
            signature = engine.pattern_signature(other, grid)
        except (ValueError, cv.error):
            continue
        signature = cv.resize(
            signature, (grid_shape[1], grid_shape[0]), interpolation=cv.INTER_AREA,
        )
        similarity = float(np.sum(signature * target) /
                           max(np.linalg.norm(signature) * np.linalg.norm(target), 1e-8))
        if similarity >= 0.6:
            photos.append((other, grid))
            cells += (other.shape[0] // grid[0]) * (other.shape[1] // grid[1])
    return photos


def reference_for(path):
    for extension in (".jpeg", ".jpg", ".png"):
        candidate = path.with_name(path.stem + "reference" + extension)
        if candidate.is_file():
            return candidate
    return None


def reference_assisted(image, photo, grid_shape, refine_level, cv, np, engine):
    source_file = image.get_file()
    source_path = source_file.get_path() if source_file else None
    if not source_path:
        return engine.restore_adaptive(photo, [photo], grid_shape)
    path = Path(source_path)
    exact = reference_for(path)
    if exact:
        clean = cv.imread(str(exact))
        if clean is None:
            raise ValueError(f"Could not read clean reference: {exact}")
        return engine.register_reference(photo, clean)

    pairs_by_grid = {}
    checked = 0
    for marked_path in sorted(path.parent.iterdir()):
        if marked_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        reference_path = reference_for(marked_path)
        if reference_path is None:
            continue
        checked += 1
        if checked > 12:
            break
        marked = cv.imread(str(marked_path))
        clean = cv.imread(str(reference_path))
        if marked is None or clean is None:
            continue
        try:
            source_grid = engine.detect_grid_shape(marked)
            aligned = engine.register_reference(marked, clean)
        except (ValueError, cv.error):
            continue
        source_signature = engine.pattern_signature(marked, source_grid)
        target_signature = engine.pattern_signature(photo, grid_shape)
        resized = cv.resize(
            source_signature, (grid_shape[1], grid_shape[0]), interpolation=cv.INTER_AREA,
        )
        similarity = float(np.sum(resized * target_signature) /
                           max(np.linalg.norm(resized) * np.linalg.norm(target_signature), 1e-8))
        if similarity >= 0.6:
            pairs_by_grid.setdefault(source_grid, []).append((marked, aligned))

    if not pairs_by_grid:
        photos = matching_marked_photos(image, photo, grid_shape, cv, np, engine)
        alpha, _ = engine.estimate_blind_opacity(photos)
        restored = engine.restore_blind(photo, alpha, grid_shape)
        return engine.refine_residual(photo, restored, alpha, grid_shape, refine_level)
    source_grid, pairs = max(pairs_by_grid.items(), key=lambda entry: len(entry[1]))
    luma, chroma = engine.calibrate_from_references(pairs, source_grid)
    restored = engine.restore_calibrated(photo, luma, chroma, grid_shape)
    restored = engine.denoise_watermark_pixels(restored, luma, grid_shape)
    return engine.refine_residual(photo, restored, luma, grid_shape, refine_level)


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
        import watermark_engine as engine
        from watermark_engine import (
            detect_grid_shape, estimate_masks, matching_pattern, restore, restore_adaptive,
        )
    except ImportError as error:
        return procedure.new_return_values(
            Gimp.PDBStatusType.EXECUTION_ERROR,
            GLib.Error(message=f"GIMP's Python environment requires OpenCV and NumPy. {error}"),
        )

    try:
        source = drawables[0]
        rect, offsets, pixels, photo = read_layer(source, cv, np)
        mask = read_selection(image, offsets, photo.shape, np) if name == MANUAL else None
        detected_grid = None
        loaded_profile_path = loaded_profile_alpha = loaded_profile_chroma = None
        nearby_grid = nearby_images = None
        last_settings = last_result = None

        def render():
            nonlocal detected_grid, nearby_grid, nearby_images, last_settings, last_result
            nonlocal loaded_profile_path, loaded_profile_alpha, loaded_profile_chroma
            method = config.get_property("method")
            if name == AUTO:
                if config.get_property("detect-grid"):
                    if detected_grid is None:
                        detected_grid = detect_grid_shape(photo)
                    grid_shape = detected_grid
                    # Keep the visible fields in sync with the spacing actually used.
                    for property_name, value in (("grid-height", grid_shape[0]), ("grid-width", grid_shape[1])):
                        if config.get_property(property_name) != value:
                            config.set_property(property_name, value)
                else:
                    grid_shape = (config.get_property("grid-height"), config.get_property("grid-width"))
                use_nearby = config.get_property("use-nearby")
                refine_level = config.get_property("refine-level")
                load_path = profile_path(config, "load-profile") if method == "profile" else None
                settings = (method, grid_shape, use_nearby, refine_level, load_path)
                if settings != last_settings:
                    if method == "profile":
                        if not load_path:
                            raise ValueError("Choose a saved watermark profile (.npz).")
                        if load_path != loaded_profile_path:
                            loaded_profile_alpha, loaded_profile_chroma = engine.load_profile(load_path)
                            loaded_profile_path = load_path
                        restored = engine.restore_calibrated(
                            photo, loaded_profile_alpha, loaded_profile_chroma, grid_shape,
                        )
                        restored = engine.denoise_watermark_pixels(restored, loaded_profile_alpha, grid_shape)
                        last_result = engine.refine_residual(
                            photo, restored, loaded_profile_alpha, grid_shape, refine_level,
                        )
                    elif method == "reference":
                        last_result = reference_assisted(image, photo, grid_shape, refine_level, cv, np, engine)
                    elif method == "blind":
                        photos = matching_marked_photos(
                            image, photo, grid_shape, cv, np, engine,
                        ) if use_nearby else [(photo, grid_shape)]
                        alpha, _ = engine.estimate_blind_opacity(photos)
                        restored = engine.restore_blind(photo, alpha, grid_shape)
                        last_result = engine.refine_residual(photo, restored, alpha, grid_shape, refine_level)
                    elif method == "adaptive":
                        if use_nearby and nearby_grid != grid_shape:
                            nearby_images = matching_nearby_photos(
                                image, photo, grid_shape, cv, matching_pattern,
                            )
                            nearby_grid = grid_shape
                        images = nearby_images if use_nearby and nearby_images else [photo]
                        last_result = restore_adaptive(photo, images, grid_shape)
                    else:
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
            restored = render()
            if name == AUTO:
                save_path = profile_path(config, "save-profile")
                if save_path:
                    grid_shape = (config.get_property("grid-height"), config.get_property("grid-width"))
                    if config.get_property("method") == "profile":
                        alpha, chroma = loaded_profile_alpha, loaded_profile_chroma
                    else:
                        photos = matching_marked_photos(
                            image, photo, grid_shape, cv, np, engine,
                        ) if config.get_property("use-nearby") else [(photo, grid_shape)]
                        alpha, _ = engine.estimate_blind_opacity(photos)
                        chroma = cv.GaussianBlur(alpha, (0, 0), min(alpha.shape) / 180)
                    engine.save_profile(save_path, alpha, chroma)
            insert_result(image, source, rect, offsets, pixels, photo, restored, np)
        finally:
            Gimp.progress_end()
    except (ValueError, OSError, cv.error) as error:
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
            procedure.add_boolean_argument(
                "detect-grid", "Detect spacing automatically",
                "Measure the repeating grid in the active layer; disable to enter spacing manually.",
                True, flags,
            )
            procedure.add_int_argument(
                "grid-width", "Horizontal spacing (px)", "Width of one repeat of the watermark pattern.",
                8, 4096, 150, flags,
            )
            procedure.add_int_argument(
                "grid-height", "Vertical spacing (px)", "Height of one repeat of the watermark pattern.",
                8, 4096, 150, flags,
            )
            procedure.add_boolean_argument(
                "use-nearby", "Use matching nearby photos",
                "For blind restoration, include marked photos in the same folder and its immediate subfolders.",
                True, flags,
            )
            procedure.add_int_argument(
                "refine-level", "Residual removal (1–4)",
                "1 preserves more detail; 4 removes more logo traces but can soften texture. 2 is the previous default.",
                1, 4, 2, flags,
            )
            procedure.add_file_argument(
                "load-profile", "Load profile (.npz)",
                "Path to a saved watermark profile; select the Saved watermark profile method to use it.",
                Gimp.FileChooserAction.OPEN, True, None, flags,
            )
            procedure.add_file_argument(
                "save-profile", "Save profile to (.npz)",
                "Save a reusable blind estimate of the watermark when you click Restore.",
                Gimp.FileChooserAction.SAVE, True, None, flags,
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
            methods, "reference" if name == AUTO else choices[0][0], flags,
        )
        return procedure


Gimp.main(WatermarkRestore.__gtype__, sys.argv)
