document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("prepForm");
    const feedback = document.getElementById("prepFeedback");
    const targetEl = document.getElementById("prepTarget");
    const imbalanceEl = document.getElementById("prepImbalance");
    const imbalanceHint = document.getElementById("imbalanceHint");

    if (!form) return;

    function showFeedback(msg, type) {
        feedback.textContent = msg;
        feedback.className = `alert alert-${type} mb-4`;
    }

    function clearFeedback() {
        feedback.className = "alert d-none mb-4";
    }

    function selectedList(id) {
        const el = document.getElementById(id);
        if (!el) return [];
        return Array.from(el.selectedOptions).map((o) => o.value);
    }

    function setSelectedList(id, values) {
        const el = document.getElementById(id);
        if (!el) return;
        const set = new Set(values || []);
        Array.from(el.options).forEach((opt) => {
            opt.selected = set.has(opt.value);
        });
    }

    function updateImbalanceAvailability() {
        const hasTarget = Boolean(targetEl && targetEl.value);
        if (imbalanceEl) {
            imbalanceEl.disabled = !hasTarget;
            if (!hasTarget) {
                imbalanceEl.value = "none";
            }
        }
        if (imbalanceHint) {
            imbalanceHint.textContent = hasTarget
                ? "Resampling applies to the training split only."
                : "Select a classification target column to enable imbalance handling.";
        }
    }

    function gatherConfig() {
        const encodeCols = selectedList("prepEncodeCols");
        const scaleCols = selectedList("prepScaleCols");
        const numConstRaw = document.getElementById("prepNumConst").value;

        return {
            target_column: targetEl.value || null,
            problem_type: document.getElementById("prepProblemType").value,
            test_size: parseFloat(document.getElementById("prepTestSize").value) || 0.2,
            random_state: parseInt(document.getElementById("prepRandomState").value, 10) || 42,
            numeric_imputer: document.getElementById("prepNumImp").value,
            numeric_constant: numConstRaw !== "" ? parseFloat(numConstRaw) : null,
            categorical_imputer: document.getElementById("prepCatImp").value,
            categorical_constant: document.getElementById("prepCatConst").value || null,
            encoding: document.getElementById("prepEncoding").value,
            encode_columns: encodeCols.length > 0 ? encodeCols : null,
            scaler: document.getElementById("prepScaler").value,
            scale_columns: scaleCols.length > 0 ? scaleCols : null,
            log_transform_columns: selectedList("prepLogCols"),
            binning_columns: selectedList("prepBinCols"),
            polynomial_columns: selectedList("prepPolyCols"),
            interaction_columns: selectedList("prepInterCols"),
            feature_selection: document.getElementById("prepFeatSel").value,
            select_k: parseInt(document.getElementById("prepSelectK").value, 10) || 5,
            imbalance_method: imbalanceEl.value,
        };
    }

    function applyConfig(cfg) {
        if (!cfg) return;
        targetEl.value = cfg.target_column || "";
        document.getElementById("prepProblemType").value = cfg.problem_type || "auto";
        document.getElementById("prepTestSize").value = cfg.test_size ?? 0.2;
        document.getElementById("prepRandomState").value = cfg.random_state ?? 42;
        document.getElementById("prepNumImp").value = cfg.numeric_imputer || "median";
        document.getElementById("prepNumConst").value = cfg.numeric_constant ?? "";
        document.getElementById("prepCatImp").value = cfg.categorical_imputer || "most_frequent";
        document.getElementById("prepCatConst").value = cfg.categorical_constant ?? "";
        document.getElementById("prepEncoding").value = cfg.encoding || "onehot";
        setSelectedList("prepEncodeCols", cfg.encode_columns);
        document.getElementById("prepScaler").value = cfg.scaler || "standard";
        setSelectedList("prepScaleCols", cfg.scale_columns);
        setSelectedList("prepLogCols", cfg.log_transform_columns);
        setSelectedList("prepBinCols", cfg.binning_columns);
        setSelectedList("prepPolyCols", cfg.polynomial_columns);
        setSelectedList("prepInterCols", cfg.interaction_columns);
        document.getElementById("prepFeatSel").value = cfg.feature_selection || "none";
        document.getElementById("prepSelectK").value = cfg.select_k ?? 5;
        imbalanceEl.value = cfg.imbalance_method || "none";
        updateImbalanceAvailability();
    }

    if (targetEl) {
        targetEl.addEventListener("change", updateImbalanceAvailability);
    }
    applyConfig(window.PREP_INITIAL_CONFIG);

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        clearFeedback();
        const resp = await fetch("/api/preprocessing/preview", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(gatherConfig()),
        });
        const data = await resp.json();
        if (!resp.ok) {
            showFeedback(data.detail || "Preprocessing preview failed.", "danger");
            return;
        }

        document.getElementById("prepResults").classList.remove("d-none");
        document.getElementById("prepConfigJson").textContent = JSON.stringify(data.config, null, 2);

        let distHtml = `
            <p class="mb-1"><strong>Train rows (before → after resample):</strong> ${data.train_rows_before_resample} → ${data.train_rows_after_resample}</p>
            <p class="mb-1"><strong>Test rows (untouched by resampling):</strong> ${data.test_rows}</p>
            <p class="mb-1"><strong>Features (in → out):</strong> ${data.input_feature_count} → ${data.output_feature_count}</p>
        `;
        if (data.class_distribution_before) {
            distHtml += `<p class="mb-1"><strong>Train class dist (before):</strong> <code>${JSON.stringify(data.class_distribution_before)}</code></p>`;
        }
        if (data.class_distribution_after) {
            distHtml += `<p class="mb-1"><strong>Train class dist (after):</strong> <code>${JSON.stringify(data.class_distribution_after)}</code></p>`;
        }
        if (data.test_class_distribution) {
            distHtml += `<p class="mb-1"><strong>Test class dist:</strong> <code>${JSON.stringify(data.test_class_distribution)}</code></p>`;
        }
        if (data.notes && data.notes.length > 0) {
            distHtml += `<ul class="mb-0 text-muted">${data.notes.map((n) => `<li>${n}</li>`).join("")}</ul>`;
        }
        document.getElementById("prepDistSummary").innerHTML = distHtml;

        const cols = data.output_feature_names;
        const header = `<tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr>`;
        const rows = data.preview_rows
            .map((r) => `<tr>${cols.map((c) => `<td>${r[c] === null ? "—" : r[c]}</td>`).join("")}</tr>`)
            .join("");
        document.getElementById("prepPreviewTable").innerHTML =
            `<table class="table table-sm table-bordered mb-0"><thead class="table-light">${header}</thead><tbody>${rows}</tbody></table>`;
    });

    document.getElementById("savePrepBtn").addEventListener("click", async () => {
        clearFeedback();
        const resp = await fetch("/api/preprocessing/save", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(gatherConfig()),
        });
        const data = await resp.json();
        if (!resp.ok) {
            showFeedback(data.detail || "Failed to save configuration.", "danger");
            return;
        }
        showFeedback(data.message, "success");
    });

    document.getElementById("reloadPrepBtn").addEventListener("click", async () => {
        clearFeedback();
        const resp = await fetch("/api/preprocessing/config");
        const data = await resp.json();
        if (!resp.ok) {
            showFeedback(data.detail || "Failed to reload configuration.", "danger");
            return;
        }
        applyConfig(data);
        showFeedback("Reloaded saved preprocessing configuration.", "info");
    });
});
