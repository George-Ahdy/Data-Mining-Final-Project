document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("pneumoniaForm");
    const fileInput = document.getElementById("xrayFile");
    const includeGradcam = document.getElementById("includeGradcam");
    const previewBox = document.getElementById("previewBox");
    const previewImg = document.getElementById("xrayPreview");
    const errorBox = document.getElementById("pneuError");
    const submitBtn = document.getElementById("pneuSubmitBtn");
    const spinner = document.getElementById("pneuSpinner");
    const statusBadge = document.getElementById("pneuModelStatus");

    const emptyState = document.getElementById("pneuEmptyState");
    const resultPanel = document.getElementById("pneuResultPanel");
    const resFile = document.getElementById("resFile");
    const resLabel = document.getElementById("resLabel");
    const resConfidence = document.getElementById("resConfidence");
    const resProbBars = document.getElementById("resProbBars");
    const resInterpretation = document.getElementById("resInterpretation");
    const gradcamBox = document.getElementById("gradcamBox");
    const gradcamImg = document.getElementById("gradcamImg");
    const gradcamNote = document.getElementById("gradcamNote");

    if (!form || !fileInput) return;

    fileInput.addEventListener("change", () => {
        const file = fileInput.files && fileInput.files[0];
        if (!file) {
            previewBox.classList.add("d-none");
            return;
        }
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImg.src = e.target.result;
            previewBox.classList.remove("d-none");
        };
        reader.readAsDataURL(file);
    });

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        errorBox.classList.add("d-none");
        errorBox.textContent = "";

        const file = fileInput.files && fileInput.files[0];
        if (!file) {
            errorBox.textContent = "Please select a JPG, JPEG, or PNG chest X-ray image.";
            errorBox.classList.remove("d-none");
            return;
        }

        const formData = new FormData();
        formData.append("file", file);

        submitBtn.disabled = true;
        spinner.classList.remove("d-none");

        try {
            const wantGradcam = includeGradcam && includeGradcam.checked ? "true" : "false";
            const resp = await fetch(`/pneumonia/predict?include_gradcam=${wantGradcam}`, {
                method: "POST",
                body: formData,
            });
            const data = await resp.json();
            if (!resp.ok) {
                throw new Error(data.detail || "Pneumonia prediction failed.");
            }

            if (statusBadge) {
                statusBadge.textContent = "ready";
                statusBadge.className = "badge bg-success";
            }

            emptyState.classList.add("d-none");
            resultPanel.classList.remove("d-none");
            resFile.textContent = data.filename || "";
            resLabel.textContent = data.label || "";
            resConfidence.textContent = `${(data.probability * 100).toFixed(1)}% confidence`;
            resInterpretation.textContent = data.interpretation || "";

            resProbBars.innerHTML = "";
            Object.entries(data.probabilities || {}).forEach(([cls, prob]) => {
                const pct = (prob * 100).toFixed(2);
                const wrapper = document.createElement("div");
                wrapper.className = "mb-2";
                wrapper.innerHTML = `
                    <div class="d-flex justify-content-between small">
                        <span></span>
                        <strong>${pct}%</strong>
                    </div>
                    <div class="progress" style="height: 8px;">
                        <div class="progress-bar" role="progressbar" style="width: ${(prob * 100).toFixed(1)}%;"></div>
                    </div>
                `;
                wrapper.querySelector("span").textContent = cls;
                resProbBars.appendChild(wrapper);
            });

            if (data.gradcam_available && data.gradcam_image_base64) {
                gradcamImg.src = `data:image/png;base64,${data.gradcam_image_base64}`;
                gradcamBox.classList.remove("d-none");
            } else {
                gradcamBox.classList.add("d-none");
            }
            gradcamNote.textContent = data.gradcam_note || "";
            const pdfBtn = document.getElementById("pneuDownloadPdfBtn");
            if (pdfBtn) pdfBtn.classList.remove("d-none");
        } catch (err) {
            errorBox.textContent = err.message || "Prediction request failed.";
            errorBox.classList.remove("d-none");
        } finally {
            submitBtn.disabled = false;
            spinner.classList.add("d-none");
        }
    });
});
