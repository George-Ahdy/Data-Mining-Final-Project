document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("diseasePredictForm");
    if (!form) return;

    const endpoint = form.dataset.endpoint;
    const errorBox = document.getElementById("predictError");
    const predictBtn = document.getElementById("predictBtn");
    const predictSpinner = document.getElementById("predictSpinner");
    const resultBox = document.getElementById("predictResultBox");
    const emptyState = document.getElementById("predictEmptyState");

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        errorBox.classList.add("d-none");
        errorBox.textContent = "";

        const features = {};
        document.querySelectorAll(".disease-feat").forEach((el) => {
            features[el.name] = el.value;
        });

        predictBtn.disabled = true;
        predictSpinner.classList.remove("d-none");
        try {
            const resp = await fetch(endpoint, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ features }),
            });
            const data = await resp.json();
            if (!resp.ok) {
                errorBox.textContent = data.detail || "Prediction failed.";
                errorBox.classList.remove("d-none");
                return;
            }

            if (emptyState) emptyState.classList.add("d-none");
            resultBox.classList.remove("d-none");
            document.getElementById("resLabel").textContent = data.label;
            document.getElementById("resProb").textContent = `Confidence: ${(data.probability * 100).toFixed(1)}%`;
            document.getElementById("resInterpretation").textContent = data.interpretation;

            const probsHtml = Object.entries(data.probabilities || {})
                .map(([k, v]) => `<li>${k}: ${(v * 100).toFixed(2)}%</li>`)
                .join("");
            document.getElementById("resProbsList").innerHTML = probsHtml
                ? `<strong>Class Probabilities:</strong><ul class="mb-0 mt-1">${probsHtml}</ul>`
                : "";
            const pdfBtn = document.getElementById("downloadPdfBtn");
            if (pdfBtn) pdfBtn.classList.remove("d-none");
        } catch (err) {
            errorBox.textContent = "Network error while running prediction.";
            errorBox.classList.remove("d-none");
        } finally {
            predictBtn.disabled = false;
            predictSpinner.classList.add("d-none");
        }
    });
});
