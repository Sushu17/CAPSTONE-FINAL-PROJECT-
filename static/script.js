// ============================================================
// CHAOS MEDSEG - FRONTEND
// ============================================================

const uploadBox = document.getElementById("uploadBox");
const fileInput = document.getElementById("fileInput");
const browseButton = document.getElementById("browseButton");

const selectedFile = document.getElementById("selectedFile");
const fileName = document.getElementById("fileName");
const fileSize = document.getElementById("fileSize");
const removeFile = document.getElementById("removeFile");

const runButton = document.getElementById("runButton");

const processingStatus =
    document.getElementById("processingStatus");

const statusText =
    document.getElementById("statusText");

const resultsSection =
    document.getElementById("resultsSection");

const sliceSlider =
    document.getElementById("sliceSlider");

const sliceNumber =
    document.getElementById("sliceNumber");

const totalSlices =
    document.getElementById("totalSlices");

const slicePercentage =
    document.getElementById("slicePercentage");

const originalImage =
    document.getElementById("originalImage");

const segmentationImage =
    document.getElementById("segmentationImage");

const overlayImage =
    document.getElementById("overlayImage");


let selectedMRIFile = null;
let totalVolumeSlices = 96;


// ============================================================
// FILE VALIDATION
// ============================================================

function isValidMRIFile(file) {

    if (!file) {
        return false;
    }

    const name = file.name.toLowerCase();

    return (
        name.endsWith(".nii") ||
        name.endsWith(".nii.gz")
    );
}


// ============================================================
// FILE SIZE
// ============================================================

function formatFileSize(bytes) {

    if (bytes < 1024) {
        return bytes + " B";
    }

    if (bytes < 1024 * 1024) {
        return (
            (bytes / 1024).toFixed(1)
            + " KB"
        );
    }

    if (bytes < 1024 * 1024 * 1024) {
        return (
            (bytes / (1024 * 1024)).toFixed(2)
            + " MB"
        );
    }

    return (
        (bytes / (1024 * 1024 * 1024)).toFixed(2)
        + " GB"
    );
}


// ============================================================
// SELECT FILE
// ============================================================

function selectFile(file) {

    if (!isValidMRIFile(file)) {

        alert(
            "Please upload a T2-SPIR MRI volume in .nii or .nii.gz format."
        );

        return;
    }

    selectedMRIFile = file;

    fileName.textContent = file.name;

    fileSize.textContent =
        formatFileSize(file.size)
        + " • T2-SPIR MRI volume";

    selectedFile.hidden = false;

    uploadBox.style.display = "none";

    runButton.disabled = false;
}


// ============================================================
// BROWSE BUTTON
// ============================================================

browseButton.addEventListener(
    "click",
    function () {

        fileInput.click();

    }
);


// ============================================================
// FILE INPUT
// ============================================================

fileInput.addEventListener(
    "change",
    function () {

        const file = fileInput.files[0];

        if (file) {
            selectFile(file);
        }

    }
);


// ============================================================
// DRAG OVER
// ============================================================

uploadBox.addEventListener(
    "dragover",
    function (event) {

        event.preventDefault();

        uploadBox.classList.add(
            "dragover"
        );

    }
);


// ============================================================
// DRAG LEAVE
// ============================================================

uploadBox.addEventListener(
    "dragleave",
    function () {

        uploadBox.classList.remove(
            "dragover"
        );

    }
);


// ============================================================
// DROP
// ============================================================

uploadBox.addEventListener(
    "drop",
    function (event) {

        event.preventDefault();

        uploadBox.classList.remove(
            "dragover"
        );

        const file =
            event.dataTransfer.files[0];

        if (file) {
            selectFile(file);
        }

    }
);


// ============================================================
// REMOVE FILE
// ============================================================

removeFile.addEventListener(
    "click",
    function () {

        selectedMRIFile = null;

        fileInput.value = "";

        selectedFile.hidden = true;

        uploadBox.style.display = "flex";

        runButton.disabled = true;

        resultsSection.hidden = true;

    }
);


// ============================================================
// RUN SEGMENTATION
// ============================================================

runButton.addEventListener(
    "click",
    async function () {

        if (!selectedMRIFile) {

            alert(
                "Please select a T2-SPIR MRI volume first."
            );

            return;
        }


        // ----------------------------------------------------
        // UI STATE
        // ----------------------------------------------------

        runButton.disabled = true;

        processingStatus.hidden = false;

        resultsSection.hidden = true;

        statusText.textContent =
            "Uploading MRI volume...";


        // ----------------------------------------------------
        // FORM DATA
        // ----------------------------------------------------

        const formData =
            new FormData();

        formData.append(
            "mri_file",
            selectedMRIFile
        );


        try {

            statusText.textContent =
                "Running 3D Swin UNETR segmentation...";


            const response =
                await fetch(
                    "/segment",
                    {
                        method: "POST",
                        body: formData
                    }
                );


            const result =
                await response.json();


            if (!response.ok || !result.success) {

                throw new Error(
                    result.error ||
                    "Segmentation failed."
                );

            }


            // ------------------------------------------------
            // RESULT DATA
            // ------------------------------------------------

            totalVolumeSlices =
                result.total_slices || 96;

            totalSlices.textContent =
                totalVolumeSlices;

            sliceSlider.max =
                totalVolumeSlices - 1;

            const middleSlice =
                Math.floor(
                    totalVolumeSlices / 2
                );

            sliceSlider.value =
                middleSlice;

            updateSliceDisplay(
                middleSlice,
                result
            );


            // ------------------------------------------------
            // SHOW RESULTS
            // ------------------------------------------------

            processingStatus.hidden = true;

            resultsSection.hidden = false;

            resultsSection.scrollIntoView({
                behavior: "smooth",
                block: "start"
            });


        } catch (error) {

            console.error(error);

            processingStatus.hidden = true;

            alert(
                error.message ||
                "An error occurred during segmentation."
            );

        } finally {

            runButton.disabled = false;

        }

    }
);


// ============================================================
// UPDATE SLICE
// ============================================================

function updateSliceDisplay(
    sliceIndex,
    result = null
) {

    sliceIndex =
        parseInt(sliceIndex);


    sliceNumber.textContent =
        sliceIndex + 1;


    const percentage =
        Math.round(
            (
                (sliceIndex + 1)
                / totalVolumeSlices
            ) * 100
        );


    slicePercentage.textContent =
        percentage + "%";


    if (result) {

        originalImage.src =
            "/slice/original/"
            + sliceIndex
            + "?t="
            + Date.now();

        segmentationImage.src =
            "/slice/segmentation/"
            + sliceIndex
            + "?t="
            + Date.now();

        overlayImage.src =
            "/slice/overlay/"
            + sliceIndex
            + "?t="
            + Date.now();

    } else {

        originalImage.src =
            "/slice/original/"
            + sliceIndex
            + "?t="
            + Date.now();

        segmentationImage.src =
            "/slice/segmentation/"
            + sliceIndex
            + "?t="
            + Date.now();

        overlayImage.src =
            "/slice/overlay/"
            + sliceIndex
            + "?t="
            + Date.now();

    }
}


// ============================================================
// SLICE SLIDER
// ============================================================

sliceSlider.addEventListener(
    "input",
    function () {

        updateSliceDisplay(
            sliceSlider.value
        );

    }
);