from pathlib import Path
import io
import time

import numpy as np
import nibabel as nib

from flask import Flask, render_template, request, jsonify, send_file

from ui.inference import run_segmentation, get_detected_organs
from ui.preprocessing import preprocess_volume
from ui.visualization import create_visualization


# ============================================================
# FLASK APP
# ============================================================

app = Flask(
    __name__,
    template_folder="../templates",
    static_folder="../static"
)


# ============================================================
# GLOBAL STATE
# ============================================================

current_image = None
current_prediction = None
current_processed = None
current_filename = None
current_inference_time = None


# ============================================================
# LOAD MRI VOLUME
# ============================================================

def load_mri_volume(file_bytes, filename):

    filename_lower = filename.lower()

    # --------------------------------------------------------
    # NPY
    # --------------------------------------------------------

    if filename_lower.endswith(".npy"):

        volume = np.load(
            io.BytesIO(file_bytes),
            allow_pickle=False
        )

        volume = volume.astype(
            np.float32
        )

    # --------------------------------------------------------
    # NIFTI
    # --------------------------------------------------------

    elif (
        filename_lower.endswith(".nii")
        or filename_lower.endswith(".nii.gz")
    ):

        temp_path = Path(
            "temp_uploaded_mri.nii.gz"
        )

        try:

            with open(
                temp_path,
                "wb"
            ) as f:

                f.write(file_bytes)

            nii = nib.load(
                str(temp_path)
            )

            volume = nii.get_fdata(
                dtype=np.float32
            )

        finally:

            if temp_path.exists():

                temp_path.unlink()

        # ----------------------------------------------------
        # OUR CHAOS DICOM -> NIFTI CONVENTION
        #
        # Converter created:
        #
        # Original:
        # (slice, rows, columns)
        #
        # NIFTI:
        # (columns, rows, slice)
        #
        # Convert back:
        # (slice, rows, columns)
        # ----------------------------------------------------

        if volume.ndim != 3:

            raise ValueError(
                "NIfTI file must contain a 3D MRI volume."
            )

        if volume.shape[2] < volume.shape[0]:

            volume = np.transpose(
                volume,
                (2, 1, 0)
            )

    else:

        raise ValueError(
            "Unsupported file format. "
            "Use .npy, .nii or .nii.gz"
        )


    # ========================================================
    # VALIDATION
    # ========================================================

    if volume.ndim != 3:

        raise ValueError(
            f"MRI volume must be 3D. "
            f"Received shape: {volume.shape}"
        )


    if not np.isfinite(volume).all():

        raise ValueError(
            "MRI volume contains invalid NaN or Inf values."
        )


    return volume


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def index():

    return render_template(
        "index.html"
    )


# ============================================================
# SEGMENTATION
# ============================================================

@app.route(
    "/segment",
    methods=["POST"]
)
def segment():

    global current_image
    global current_prediction
    global current_processed
    global current_filename
    global current_inference_time

    try:

        # ----------------------------------------------------
        # CHECK FILE
        # ----------------------------------------------------

        if "file" not in request.files:

            return jsonify({
                "success": False,
                "error": "No MRI file uploaded."
            }), 400


        file = request.files["file"]


        if not file.filename:

            return jsonify({
                "success": False,
                "error": "No file selected."
            }), 400


        filename = file.filename


        # ----------------------------------------------------
        # READ FILE
        # ----------------------------------------------------

        file_bytes = file.read()


        if len(file_bytes) == 0:

            return jsonify({
                "success": False,
                "error": "Uploaded file is empty."
            }), 400


        # ----------------------------------------------------
        # LOAD VOLUME
        # ----------------------------------------------------

        image = load_mri_volume(
            file_bytes,
            filename
        )


        original_shape = image.shape


        print()
        print("=" * 70)
        print("MRI SEGMENTATION REQUEST")
        print("=" * 70)

        print(
            "Filename:",
            filename
        )

        print(
            "Input modality:",
            "T2-SPIR MRI"
        )

        print(
            "Original shape:",
            original_shape
        )


        # ----------------------------------------------------
        # PREPROCESS
        # ----------------------------------------------------

        processed = preprocess_volume(
            image
        )


        print(
            "Processed shape:",
            processed.shape
        )


        # ----------------------------------------------------
        # INFERENCE
        # ----------------------------------------------------

        start_time = time.perf_counter()


        prediction = run_segmentation(
            image
        )


        end_time = time.perf_counter()


        inference_time = (
            end_time - start_time
        )


        # ----------------------------------------------------
        # STORE RESULTS
        # ----------------------------------------------------

        current_image = image
        current_prediction = prediction
        current_processed = processed
        current_filename = filename
        current_inference_time = inference_time


        # ----------------------------------------------------
        # DETECTED ORGANS
        # ----------------------------------------------------

        detected_organs = get_detected_organs(
            prediction
        )


        # ----------------------------------------------------
        # VOXEL COUNTS
        # ----------------------------------------------------

        voxel_counts = {}

        for class_id in range(5):

            count = int(
                np.sum(
                    prediction == class_id
                )
            )

            voxel_counts[str(class_id)] = count


        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        print(
            "Prediction shape:",
            prediction.shape
        )

        print(
            "Detected organs:",
            detected_organs
        )

        print(
            "Inference time:",
            f"{inference_time:.2f} seconds"
        )

        print(
            "✅ SEGMENTATION SUCCESSFUL"
        )

        print("=" * 70)


        return jsonify({

            "success": True,

            "filename": filename,

            "modality": "T2-SPIR MRI",

            "original_shape": list(
                original_shape
            ),

            "processed_shape": list(
                processed.shape
            ),

            "prediction_shape": list(
                prediction.shape
            ),

            "detected_organs": detected_organs,

            "voxel_counts": voxel_counts,

            "inference_time": round(
                inference_time,
                2
            ),

            "mean_dice": 0.3828,

            "mean_iou": 0.2735

        })


    except Exception as e:

        print()
        print(
            "❌ ERROR:",
            str(e)
        )

        return jsonify({

            "success": False,

            "error": str(e)

        }), 500


# ============================================================
# ORIGINAL MRI SLICE
# ============================================================

@app.route(
    "/slice/original/<int:slice_index>"
)
def original_slice(slice_index):

    global current_image

    if current_image is None:

        return jsonify({
            "error": "No MRI loaded."
        }), 404


    volume = current_image


    # --------------------------------------------------------
    # Check range
    # --------------------------------------------------------

    if (
        slice_index < 0
        or slice_index >= volume.shape[0]
    ):

        return jsonify({
            "error": "Invalid slice index."
        }), 400


    slice_image = volume[
        slice_index
    ]


    # --------------------------------------------------------
    # Normalize for display
    # --------------------------------------------------------

    min_value = float(
        slice_image.min()
    )

    max_value = float(
        slice_image.max()
    )


    if max_value > min_value:

        display = (
            (
                slice_image
                - min_value
            )
            /
            (
                max_value
                - min_value
            )
            * 255
        )

    else:

        display = np.zeros_like(
            slice_image
        )


    display = np.clip(
        display,
        0,
        255
    ).astype(
        np.uint8
    )


    # --------------------------------------------------------
    # Create PNG
    # --------------------------------------------------------

    from PIL import Image


    image = Image.fromarray(
        display
    )


    buffer = io.BytesIO()


    image.save(
        buffer,
        format="PNG"
    )


    buffer.seek(0)


    return send_file(
        buffer,
        mimetype="image/png"
    )


# ============================================================
# SEGMENTATION SLICE
# ============================================================

@app.route(
    "/slice/segmentation/<int:slice_index>"
)
def segmentation_slice(slice_index):

    global current_prediction

    if current_prediction is None:

        return jsonify({
            "error": "No prediction available."
        }), 404


    prediction = current_prediction


    if (
        slice_index < 0
        or slice_index >= prediction.shape[0]
    ):

        return jsonify({
            "error": "Invalid slice index."
        }), 400


    mask = prediction[
        slice_index
    ]


    # --------------------------------------------------------
    # Visualization
    # --------------------------------------------------------

    from ui.visualization import ORGAN_COLORS
    from PIL import Image


    rgb = np.zeros(
        (
            mask.shape[0],
            mask.shape[1],
            3
        ),
        dtype=np.uint8
    )


    for class_id, color in ORGAN_COLORS.items():

        rgb[
            mask == class_id
        ] = color


    image = Image.fromarray(
        rgb
    )


    buffer = io.BytesIO()


    image.save(
        buffer,
        format="PNG"
    )


    buffer.seek(0)


    return send_file(
        buffer,
        mimetype="image/png"
    )


# ============================================================
# OVERLAY SLICE
# ============================================================

@app.route(
    "/slice/overlay/<int:slice_index>"
)
def overlay_slice(slice_index):

    global current_image
    global current_prediction

    if (
        current_image is None
        or current_prediction is None
    ):

        return jsonify({
            "error": "No segmentation result available."
        }), 404


    if (
        slice_index < 0
        or slice_index >= current_prediction.shape[0]
    ):

        return jsonify({
            "error": "Invalid slice index."
        }), 400


    image_slice = current_image[
        slice_index
    ]


    prediction_slice = current_prediction[
        slice_index
    ]


    # --------------------------------------------------------
    # Normalize MRI
    # --------------------------------------------------------

    min_value = float(
        image_slice.min()
    )

    max_value = float(
        image_slice.max()
    )


    if max_value > min_value:

        base = (
            (
                image_slice
                - min_value
            )
            /
            (
                max_value
                - min_value
            )
            * 255
        )

    else:

        base = np.zeros_like(
            image_slice
        )


    base = np.clip(
        base,
        0,
        255
    ).astype(
        np.uint8
    )


    # --------------------------------------------------------
    # RGB MRI
    # --------------------------------------------------------

    overlay = np.stack(
        [
            base,
            base,
            base
        ],
        axis=-1
    ).astype(
        np.float32
    )


    # --------------------------------------------------------
    # Organ colors
    # --------------------------------------------------------

    from ui.visualization import ORGAN_COLORS


    alpha = 0.45


    for class_id, color in ORGAN_COLORS.items():

        if class_id == 0:

            continue


        mask = (
            prediction_slice
            == class_id
        )


        if np.any(mask):

            color_array = np.array(
                color,
                dtype=np.float32
            )


            overlay[mask] = (
                (
                    1 - alpha
                )
                * overlay[mask]
                +
                alpha
                * color_array
            )


    overlay = np.clip(
        overlay,
        0,
        255
    ).astype(
        np.uint8
    )


    # --------------------------------------------------------
    # PNG
    # --------------------------------------------------------

    from PIL import Image


    image = Image.fromarray(
        overlay
    )


    buffer = io.BytesIO()


    image.save(
        buffer,
        format="PNG"
    )


    buffer.seek(0)


    return send_file(
        buffer,
        mimetype="image/png"
    )


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 70)
    print("CHAOS 3D SWIN UNETR MRI SEGMENTATION UI")
    print("=" * 70)

    print()
    print("Input modality: T2-SPIR MRI")
    print("Model: 3D Swin UNETR")
    print("Input size: 96 × 96 × 96")
    print("Output classes: 5")
    print("Device: CPU")
    print()
    print("Starting Flask server...")
    print()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )