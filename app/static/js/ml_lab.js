document.addEventListener("DOMContentLoaded", () => {
    if (!window.ML_META) return;

    const { colMeta, savedConfig, savedModels, classificationModels, regressionModels, clusteringModels } = window.ML_META;
    const problemTypeEl = document.getElementById("mlProblemType");
    const targetGroupEl = document.getElementById("mlTargetGroup");
    const targetEl = document.getElementById("mlTarget");
    const featuresEl = document.getElementById("mlFeatures");
    const compMetricEl = document.getElementById("mlCompMetric");
    const clusteringParamsEl = document.getElementById("clusteringParams");
    const supRowEl = document.getElementById("supervisedModelsRow");
    const clusCardEl = document.getElementById("clusteringModelsCard");
    const feedbackEl = document.getElementById("mlFeedback");
    const trainBtn = document.getElementById("trainBtn");
    const trainSpinner = document.getElementById("trainSpinner");

    let activeModels = [...(savedModels || [])];

    function showFeedback(msg, type) {
        feedbackEl.textContent = msg;
        feedbackEl.className = `alert alert-${type} mb-4`;
        feedbackEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }

    function clearFeedback() {
        feedbackEl.className = "alert d-none mb-4";
    }

    function applySavedPrep() {
        if (!savedConfig) return;
        document.getElementById("mlNumImp").value = savedConfig.numeric_imputer || "median";
        document.getElementById("mlCatImp").value = savedConfig.categorical_imputer || "most_frequent";
        document.getElementById("mlEncoding").value = savedConfig.encoding || "onehot";
        document.getElementById("mlScaler").value = savedConfig.scaler || "standard";
        document.getElementById("mlFeatSel").value = savedConfig.feature_selection || "none";
        document.getElementById("mlImbalance").value = savedConfig.imbalance_method || "none";
        if (savedConfig.target_column) {
            targetEl.value = savedConfig.target_column;
        }
    }

    function syncDefaultFeatures() {
        const ptype = problemTypeEl.value;
        const target = targetEl.value;
        Array.from(featuresEl.options).forEach((opt) => {
            opt.selected = ptype === "clustering" ? true : opt.value !== target;
        });
    }

    function renderModelCheckboxes() {
        const ptype = problemTypeEl.value;
        const indWrap = document.getElementById("individualModelsList");
        const ensWrap = document.getElementById("ensembleModelsList");
        const clusWrap = document.getElementById("clusteringModelsList");
        indWrap.innerHTML = "";
        ensWrap.innerHTML = "";
        clusWrap.innerHTML = "";

        if (ptype === "clustering") {
            supRowEl.classList.add("d-none");
            clusCardEl.classList.remove("d-none");
            targetGroupEl.classList.add("d-none");
            clusteringParamsEl.classList.remove("d-none");
            compMetricEl.innerHTML = `
                <option value="silhouette">Silhouette Score</option>
                <option value="davies_bouldin">Davies-Bouldin Index (lower better)</option>
            `;
            Object.entries(clusteringModels).forEach(([key, meta], idx) => {
                clusWrap.insertAdjacentHTML("beforeend", `
                    <div class="col-12 col-md-4">
                        <div class="form-check">
                            <input class="form-check-input ml-model-cb" type="checkbox" value="${key}" id="m_${key}" ${idx < 2 ? "checked" : ""}>
                            <label class="form-check-label small" for="m_${key}">${meta.name}</label>
                        </div>
                    </div>
                `);
            });
            return;
        }

        supRowEl.classList.remove("d-none");
        clusCardEl.classList.add("d-none");
        targetGroupEl.classList.remove("d-none");
        clusteringParamsEl.classList.add("d-none");

        const registry = ptype === "classification" ? classificationModels : regressionModels;
        compMetricEl.innerHTML = ptype === "classification"
            ? `<option value="f1">F1 Score</option><option value="accuracy">Accuracy</option><option value="roc_auc">ROC AUC</option>`
            : `<option value="r2">R²</option><option value="rmse">RMSE (lower better)</option><option value="mae">MAE (lower better)</option>`;

        Object.entries(registry).forEach(([key, meta]) => {
            const targetWrap = meta.category === "individual" ? indWrap : ensWrap;
            const badge = meta.family ? `<span class="badge bg-info-subtle text-info ms-1">${meta.family}</span>` : "";
            targetWrap.insertAdjacentHTML("beforeend", `
                <div class="col-12 col-sm-6">
                    <div class="form-check">
                        <input class="form-check-input ml-model-cb" type="checkbox" value="${key}" id="m_${key}" checked>
                        <label class="form-check-label small" for="m_${key}">${meta.name} ${badge}</label>
                    </div>
                </div>
            `);
        });
    }

    function refreshSavedModelsDropdown(selectedId = null) {
        const sel = document.getElementById("savedModelSelect");
        const dlBtn = document.getElementById("downloadModelBtn");
        sel.innerHTML = "";
        if (activeModels.length === 0) {
            sel.innerHTML = `<option value="">No trained models yet</option>`;
            dlBtn.classList.add("disabled");
            dlBtn.href = "#";
            document.getElementById("manualPredictForm").innerHTML = "";
            return;
        }
        activeModels.forEach((m) => {
            const opt = document.createElement("option");
            opt.value = m.model_id;
            opt.textContent = `${m.model_name} (${m.problem_type}) — ${m.model_id}`;
            sel.appendChild(opt);
        });
        if (selectedId) sel.value = selectedId;
        dlBtn.classList.remove("disabled");
        dlBtn.href = `/api/ml/models/${sel.value}/download`;
        renderManualPredictForm(sel.value);
    }

    function renderManualPredictForm(modelId) {
        const form = document.getElementById("manualPredictForm");
        const model = activeModels.find((m) => m.model_id === modelId);
        if (!model) {
            form.innerHTML = "";
            return;
        }
        const inputs = model.feature_columns.map((col) => {
            const isNum = model.feature_types[col] === "numeric";
            return `
                <div class="col-6">
                    <label class="form-label small mb-0">${col} <span class="text-muted">(${model.feature_types[col]})</span></label>
                    <input type="${isNum ? "number" : "text"}" step="any" class="form-control form-control-sm manual-feat-input" data-col="${col}" required>
                </div>
            `;
        }).join("");
        form.innerHTML = `${inputs}<div class="col-12 mt-2"><button type="submit" class="btn btn-primary btn-sm">Predict Row</button></div>`;
    }

    document.getElementById("savedModelSelect").addEventListener("change", (e) => {
        const id = e.target.value;
        const dlBtn = document.getElementById("downloadModelBtn");
        if (id) {
            dlBtn.href = `/api/ml/models/${id}/download`;
            renderManualPredictForm(id);
        }
    });

    problemTypeEl.addEventListener("change", () => {
        renderModelCheckboxes();
        syncDefaultFeatures();
    });
    targetEl.addEventListener("change", syncDefaultFeatures);

    applySavedPrep();
    renderModelCheckboxes();
    syncDefaultFeatures();
    refreshSavedModelsDropdown();

    document.getElementById("mlTrainForm").addEventListener("submit", async (e) => {
        e.preventDefault();
        clearFeedback();
        const selectedFeatures = Array.from(featuresEl.selectedOptions).map((o) => o.value);
        const selectedModels = Array.from(document.querySelectorAll(".ml-model-cb:checked")).map((cb) => cb.value);

        if (selectedFeatures.length === 0) {
            showFeedback("Select at least one feature column.", "warning");
            return;
        }
        if (selectedModels.length === 0) {
            showFeedback("Select at least one model to train.", "warning");
            return;
        }

        const prepOverride = {
            ...(savedConfig || {}),
            numeric_imputer: document.getElementById("mlNumImp").value,
            categorical_imputer: document.getElementById("mlCatImp").value,
            encoding: document.getElementById("mlEncoding").value,
            scaler: document.getElementById("mlScaler").value,
            feature_selection: document.getElementById("mlFeatSel").value,
            imbalance_method: document.getElementById("mlImbalance").value,
        };
        if (prepOverride.numeric_imputer === "constant" && prepOverride.numeric_constant == null) {
            prepOverride.numeric_constant = 0;
        }

        const payload = {
            problem_type: problemTypeEl.value,
            target_column: problemTypeEl.value === "clustering" ? null : targetEl.value,
            feature_columns: selectedFeatures,
            models: selectedModels,
            test_size: parseFloat(document.getElementById("mlTestSize").value) || 0.2,
            cv_folds: parseInt(document.getElementById("mlCvFolds").value, 10) || 5,
            random_state: parseInt(document.getElementById("mlRandomState").value, 10) || 42,
            tuning_method: document.getElementById("mlTuning").value,
            comparison_metric: compMetricEl.value,
            n_clusters: parseInt(document.getElementById("mlNClusters").value, 10) || 3,
            dbscan_eps: parseFloat(document.getElementById("mlDbscanEps").value) || 0.5,
            dbscan_min_samples: parseInt(document.getElementById("mlDbscanMin").value, 10) || 5,
            preprocessing: prepOverride,
        };

        trainBtn.disabled = true;
        trainSpinner.classList.remove("d-none");
        try {
            const resp = await fetch("/api/ml/train", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const data = await resp.json();
            if (!resp.ok) {
                showFeedback(data.detail || "Training failed.", "danger");
                return;
            }
            renderTrainResults(data);
            const modelsResp = await fetch("/api/ml/models");
            if (modelsResp.ok) {
                activeModels = await modelsResp.json();
                refreshSavedModelsDropdown(data.best_model_id || (data.results[0] && data.results[0].model_id));
            }
        } catch (err) {
            showFeedback("Network error during training.", "danger");
        } finally {
            trainBtn.disabled = false;
            trainSpinner.classList.add("d-none");
        }
    });

    function renderTrainResults(data) {
        document.getElementById("mlResultsSection").classList.remove("d-none");
        document.getElementById("ensembleInsightBox").textContent = data.ensemble_comparison_text;

        const metricKeys = data.results.length > 0 ? Object.keys(data.results[0].metrics) : [];
        const header = `<tr><th>Model</th><th>Type</th>${metricKeys.map((k) => `<th>${k}</th>`).join("")}<th>CV Score</th><th>Best Params</th></tr>`;
        const rows = data.results.map((r) => {
            const isBest = r.model_id === data.best_model_id;
            const trClass = isBest ? "table-success fw-semibold" : "";
            const badge = r.category === "ensemble"
                ? `<span class="badge bg-success-subtle text-success">Ensemble (${r.ensemble_family || ""})</span>`
                : `<span class="badge bg-secondary-subtle text-secondary">${r.category}</span>`;
            const cvText = r.cv_score_mean !== null ? `${r.cv_score_mean} ± ${r.cv_score_std}` : "—";
            const paramsText = r.best_params ? `<code>${JSON.stringify(r.best_params)}</code>` : "default";
            return `<tr class="${trClass}">
                <td>${r.model_name} ${isBest ? '<span class="badge bg-success ms-1">Best</span>' : ""}</td>
                <td>${badge}</td>
                ${metricKeys.map((k) => `<td>${r.metrics[k] === null ? "—" : r.metrics[k]}</td>`).join("")}
                <td>${cvText}</td>
                <td>${paramsText}</td>
            </tr>`;
        }).join("");
        document.getElementById("comparisonTableWrap").innerHTML =
            `<table class="table table-sm table-bordered mb-0"><thead class="table-light">${header}</thead><tbody>${rows}</tbody></table>`;

        const bestRes = data.results.find((r) => r.model_id === data.best_model_id) || data.results[0];
        if (!bestRes) return;

        // Eval plot (ROC or PCA)
        const evalNote = document.getElementById("evalPlotNote");
        if (bestRes.roc_curve_data) {
            evalNote.textContent = "";
            renderPlotlyChart("evalPlotChart", bestRes.roc_curve_data);
        } else if (bestRes.pca_chart) {
            evalNote.textContent = bestRes.metric_note || "";
            renderPlotlyChart("evalPlotChart", bestRes.pca_chart);
        } else {
            evalNote.textContent = bestRes.roc_note || "No ROC/PCA plot for this run.";
            document.getElementById("evalPlotChart").innerHTML = "";
        }

        // Feature importance
        const fiNote = document.getElementById("fiPlotNote");
        if (bestRes.feature_importance_chart) {
            fiNote.textContent = "";
            renderPlotlyChart("fiPlotChart", bestRes.feature_importance_chart);
        } else {
            fiNote.textContent = bestRes.feature_importance_note || "Feature importance unavailable.";
            document.getElementById("fiPlotChart").innerHTML = "";
        }

        // Confusion matrix
        const cmCard = document.getElementById("cmCard");
        if (bestRes.confusion_matrix && bestRes.class_labels) {
            cmCard.classList.remove("d-none");
            const lbls = bestRes.class_labels;
            const cmHead = `<tr><th>Actual \\ Pred</th>${lbls.map((l) => `<th>${l}</th>`).join("")}</tr>`;
            const cmBody = bestRes.confusion_matrix.map((row, i) =>
                `<tr><th>${lbls[i]}</th>${row.map((v) => `<td>${v}</td>`).join("")}</tr>`
            ).join("");
            document.getElementById("cmWrap").innerHTML =
                `<table class="table table-sm table-bordered w-auto mb-0"><thead class="table-light">${cmHead}</thead><tbody>${cmBody}</tbody></table>`;
        } else {
            cmCard.classList.add("d-none");
        }
    }

    document.getElementById("manualPredictForm").addEventListener("submit", async (e) => {
        e.preventDefault();
        const modelId = document.getElementById("savedModelSelect").value;
        if (!modelId) return;
        const row = {};
        document.querySelectorAll(".manual-feat-input").forEach((inp) => {
            row[inp.dataset.col] = inp.value;
        });
        const resp = await fetch(`/api/ml/models/${modelId}/predict-manual`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ row }),
        });
        const data = await resp.json();
        const box = document.getElementById("manualPredictResult");
        box.classList.remove("d-none");
        if (!resp.ok) {
            box.className = "alert alert-danger mt-3 small";
            box.textContent = data.detail || "Prediction failed.";
            return;
        }
        box.className = "alert alert-info mt-3 small";
        box.textContent = `Prediction (${data.model_name}): ${data.prediction}` +
            (data.probabilities ? ` | Probabilities: ${JSON.stringify(data.probabilities)}` : "");
    });

    document.getElementById("filePredictForm").addEventListener("submit", async (e) => {
        e.preventDefault();
        const modelId = document.getElementById("savedModelSelect").value;
        const fileInp = document.getElementById("predictFile");
        if (!modelId || !fileInp.files[0]) return;

        const formData = new FormData();
        formData.append("file", fileInp.files[0]);
        const resp = await fetch(`/api/ml/models/${modelId}/predict-file`, {
            method: "POST",
            body: formData,
        });
        const data = await resp.json();
        const wrap = document.getElementById("filePredictResult");
        if (!resp.ok) {
            wrap.innerHTML = `<div class="alert alert-danger small mb-0">${data.detail || "File prediction failed."}</div>`;
            return;
        }
        const cols = data.predictions.length > 0 ? Object.keys(data.predictions[0]) : [];
        const header = `<tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr>`;
        const rows = data.predictions.slice(0, 20).map((r) =>
            `<tr>${cols.map((c) => `<td>${r[c] === null ? "—" : r[c]}</td>`).join("")}</tr>`
        ).join("");
        wrap.innerHTML = `<p class="text-muted mb-1">Predicted ${data.rows_predicted} row(s) (showing up to 20):</p>
            <table class="table table-sm table-bordered mb-0"><thead class="table-light">${header}</thead><tbody>${rows}</tbody></table>`;
    });
});
