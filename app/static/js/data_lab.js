document.addEventListener("DOMContentLoaded", () => {
    const uploadForm = document.getElementById("uploadForm");
    const fileInput = document.getElementById("datasetFile");
    const sheetPickerGroup = document.getElementById("sheetPickerGroup");
    const sheetSelect = document.getElementById("sheetSelect");
    const uploadBtn = document.getElementById("uploadBtn");
    const uploadSpinner = document.getElementById("uploadSpinner");
    const uploadAlert = document.getElementById("uploadAlert");

    if (!uploadForm || !fileInput) {
        return;
    }

    function showAlert(message, type) {
        uploadAlert.textContent = message;
        uploadAlert.className = `alert alert-${type} mt-3 mb-0`;
    }

    function clearAlert() {
        uploadAlert.className = "alert mt-3 mb-0 d-none";
        uploadAlert.textContent = "";
    }

    function setLoading(loading) {
        uploadBtn.disabled = loading;
        uploadSpinner.classList.toggle("d-none", !loading);
    }

    fileInput.addEventListener("change", async () => {
        clearAlert();
        sheetPickerGroup.classList.add("d-none");
        sheetSelect.innerHTML = "";

        const file = fileInput.files[0];
        if (!file) {
            return;
        }

        const lowerName = file.name.toLowerCase();
        if (lowerName.endsWith(".xlsx") || lowerName.endsWith(".xls")) {
            const formData = new FormData();
            formData.append("file", file);

            try {
                const resp = await fetch("/api/data/sheets", {
                    method: "POST",
                    body: formData,
                });
                const data = await resp.json();
                if (!resp.ok) {
                    showAlert(data.detail || "Failed to inspect Excel sheets.", "danger");
                    return;
                }
                if (Array.isArray(data.sheets) && data.sheets.length > 0) {
                    data.sheets.forEach((sheet) => {
                        const opt = document.createElement("option");
                        opt.value = sheet;
                        opt.textContent = sheet;
                        sheetSelect.appendChild(opt);
                    });
                    sheetPickerGroup.classList.remove("d-none");
                }
            } catch (err) {
                showAlert("Network error while inspecting Excel sheets.", "danger");
            }
        }
    });

    uploadForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        clearAlert();

        const file = fileInput.files[0];
        if (!file) {
            showAlert("Please select a CSV or Excel file.", "warning");
            return;
        }

        const formData = new FormData();
        formData.append("file", file);
        if (!sheetPickerGroup.classList.contains("d-none") && sheetSelect.value) {
            formData.append("sheet_name", sheetSelect.value);
        }

        setLoading(true);
        try {
            const resp = await fetch("/api/data/upload", {
                method: "POST",
                body: formData,
            });
            const data = await resp.json();
            if (!resp.ok) {
                showAlert(data.detail || "Upload failed.", "danger");
                return;
            }
            window.location.reload();
        } catch (err) {
            showAlert("Network error while uploading dataset.", "danger");
        } finally {
            setLoading(false);
        }
    });
});
