document.addEventListener("DOMContentLoaded", () => {
    const vizForm = document.getElementById("vizForm");
    const feedback = document.getElementById("vizFeedback");
    const downloadPngBtn = document.getElementById("downloadPngBtn");
    const downloadHtmlBtn = document.getElementById("downloadHtmlBtn");
    const filterNumCol = document.getElementById("filterNumCol");
    const filterNumMin = document.getElementById("filterNumMin");
    const filterNumMax = document.getElementById("filterNumMax");
    const filterCatCol = document.getElementById("filterCatCol");
    const filterCatVals = document.getElementById("filterCatVals");

    let currentFigure = null;
    let currentTitle = "chart";

    if (!vizForm) return;

    function showError(msg) {
        feedback.textContent = msg;
        feedback.className = "alert alert-danger mb-4";
    }

    function clearError() {
        feedback.className = "alert d-none mb-4";
    }

    if (filterNumCol && window.VIZ_COL_META) {
        filterNumCol.addEventListener("change", () => {
            const bounds = window.VIZ_COL_META.numeric_bounds[filterNumCol.value];
            if (bounds) {
                filterNumMin.value = bounds.min;
                filterNumMax.value = bounds.max;
            } else {
                filterNumMin.value = "";
                filterNumMax.value = "";
            }
        });
    }

    if (filterCatCol && window.VIZ_COL_META) {
        filterCatCol.addEventListener("change", () => {
            filterCatVals.innerHTML = "";
            const opts = window.VIZ_COL_META.categorical_options[filterCatCol.value] || [];
            opts.forEach((v) => {
                const opt = document.createElement("option");
                opt.value = v;
                opt.textContent = v;
                filterCatVals.appendChild(opt);
            });
        });
    }

    vizForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        clearError();

        const filters = { numeric_ranges: {}, categorical_values: {} };
        if (filterNumCol && filterNumCol.value) {
            const minV = filterNumMin.value !== "" ? parseFloat(filterNumMin.value) : null;
            const maxV = filterNumMax.value !== "" ? parseFloat(filterNumMax.value) : null;
            filters.numeric_ranges[filterNumCol.value] = [minV, maxV];
        }
        if (filterCatCol && filterCatCol.value) {
            const selected = Array.from(filterCatVals.selectedOptions).map((o) => o.value);
            if (selected.length > 0) {
                filters.categorical_values[filterCatCol.value] = selected;
            }
        }

        const payload = {
            chart_type: document.getElementById("chartType").value,
            x_column: document.getElementById("vizX").value || null,
            y_column: document.getElementById("vizY").value || null,
            color_column: document.getElementById("vizColor").value || null,
            title: document.getElementById("vizTitle").value.trim() || null,
            filters,
        };

        const resp = await fetch("/api/viz/chart", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        const data = await resp.json();
        if (!resp.ok) {
            showError(data.detail || "Failed to generate chart.");
            return;
        }

        currentFigure = data.figure;
        currentTitle = (data.figure.layout && data.figure.layout.title && data.figure.layout.title.text) || payload.chart_type;

        document.getElementById("vizInsight").textContent = data.insight;
        document.getElementById("vizFilterInfo").textContent = `(Showing ${data.rows_after_filter} of ${data.rows_before_filter} rows)`;
        renderPlotlyChart("vizChart", data.figure);
        downloadPngBtn.classList.remove("d-none");
        downloadHtmlBtn.classList.remove("d-none");
    });

    downloadPngBtn.addEventListener("click", () => {
        const chartDiv = document.getElementById("vizChart");
        if (chartDiv && typeof Plotly !== "undefined") {
            Plotly.downloadImage(chartDiv, { format: "png", filename: currentTitle.replace(/\s+/g, "_") });
        }
    });

    downloadHtmlBtn.addEventListener("click", async () => {
        if (!currentFigure) return;
        const resp = await fetch("/api/viz/export-html", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ figure: currentFigure, title: currentTitle }),
        });
        if (!resp.ok) {
            showError("Failed to export HTML.");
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
});
