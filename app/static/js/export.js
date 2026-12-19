document.addEventListener("DOMContentLoaded", () => {
    const feedback = document.getElementById("exportFeedback");
    const modelSelect = document.getElementById("exportModelSelect");
    const modelDlBtn = document.getElementById("exportModelDownloadBtn");

    function showFeedback(msg, type) {
        if (!feedback) return;
        feedback.textContent = msg;
        feedback.className = `alert alert-${type} mb-4`;
    }

    if (modelSelect && modelDlBtn) {
        modelSelect.addEventListener("change", () => {
            modelDlBtn.href = `/api/ml/models/${modelSelect.value}/download`;
        });
    }

    const chartForm = document.getElementById("exportChartForm");
    const expPngBtn = document.getElementById("expPngBtn");
    const expHtmlBtn = document.getElementById("expHtmlBtn");
    let currentFigure = null;
    let currentTitle = "chart";

    if (chartForm) {
        chartForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            if (feedback) feedback.className = "alert d-none mb-4";

            const payload = {
                chart_type: document.getElementById("expChartType").value,
                x_column: document.getElementById("expX").value || null,
                y_column: document.getElementById("expY").value || null,
            };

            const resp = await fetch("/api/viz/chart", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const data = await resp.json();
            if (!resp.ok) {
                showFeedback(data.detail || "Failed to build chart.", "danger");
                return;
            }
            currentFigure = data.figure;
            currentTitle = (data.figure.layout && data.figure.layout.title && data.figure.layout.title.text) || payload.chart_type;
            renderPlotlyChart("expChartPreview", data.figure);
            expPngBtn.classList.remove("d-none");
            expHtmlBtn.classList.remove("d-none");
        });
    }

    if (expPngBtn) {
        expPngBtn.addEventListener("click", () => {
            const div = document.getElementById("expChartPreview");
            if (div && typeof Plotly !== "undefined") {
                Plotly.downloadImage(div, { format: "png", filename: currentTitle.replace(/\s+/g, "_") });
            }
        });
    }

    if (expHtmlBtn) {
        expHtmlBtn.addEventListener("click", async () => {
            if (!currentFigure) return;
            const resp = await fetch("/api/viz/export-html", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ figure: currentFigure, title: currentTitle }),
            });
            if (!resp.ok) {
                showFeedback("Failed to export chart HTML.", "danger");
                return;
            }
            const blob = await resp.blob();
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = `${currentTitle.replace(/\s+/g, "_")}.html`;
            a.click();
            URL.revokeObjectURL(url);
        });
    }
});
