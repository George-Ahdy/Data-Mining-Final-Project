document.addEventListener("DOMContentLoaded", () => {
    const feedback = document.getElementById("cleaningFeedback");

    function showFeedback(message, type) {
        if (!feedback) return;
        feedback.textContent = message;
        feedback.className = `alert alert-${type} mb-4`;
        feedback.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }

    async function postCleaning(url, payload) {
        try {
            const resp = await fetch(url, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const data = await resp.json();
            if (!resp.ok) {
                showFeedback(data.detail || "Cleaning operation failed.", "danger");
                return;
            }
            const summary = `${data.message} (Rows: ${data.rows_before} → ${data.rows_after}, Missing: ${data.missing_before} → ${data.missing_after})`;
            showFeedback(summary, "success");
            setTimeout(() => window.location.reload(), 700);
        } catch (err) {
            showFeedback("Network error while applying cleaning operation.", "danger");
        }
    }

    const missingStrategy = document.getElementById("missingStrategy");
    const constantGroup = document.getElementById("constantValueGroup");
    if (missingStrategy && constantGroup) {
        missingStrategy.addEventListener("change", () => {
            constantGroup.classList.toggle("d-none", missingStrategy.value !== "constant");
        });
    }

    const missingForm = document.getElementById("missingForm");
    if (missingForm) {
        missingForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const strategy = document.getElementById("missingStrategy").value;
            const payload = {
                column: document.getElementById("missingCol").value,
                strategy,
                constant_value: strategy === "constant" ? document.getElementById("constantValue").value : null,
            };
            await postCleaning("/api/cleaning/missing", payload);
        });
    }

    const duplicatesForm = document.getElementById("duplicatesForm");
    if (duplicatesForm) {
        duplicatesForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const subsetSelect = document.getElementById("dupSubset");
            const selectedCols = subsetSelect
                ? Array.from(subsetSelect.selectedOptions).map((opt) => opt.value)
                : [];
            await postCleaning("/api/cleaning/duplicates", {
                keep: document.getElementById("dupKeep").value,
                subset: selectedCols.length > 0 ? selectedCols : null,
            });
        });
    }

    const dtypeForm = document.getElementById("dtypeForm");
    if (dtypeForm) {
        dtypeForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            await postCleaning("/api/cleaning/dtype", {
                column: document.getElementById("dtypeCol").value,
                target_dtype: document.getElementById("targetDtype").value,
                on_error: document.getElementById("dtypeOnError").value,
            });
        });
    }

    const outlierMethod = document.getElementById("outlierMethod");
    const outlierThreshold = document.getElementById("outlierThreshold");
    if (outlierMethod && outlierThreshold) {
        outlierMethod.addEventListener("change", () => {
            outlierThreshold.value = outlierMethod.value === "iqr" ? "1.5" : "3.0";
        });
    }

    const outlierForm = document.getElementById("outlierForm");
    if (outlierForm) {
        outlierForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            await postCleaning("/api/cleaning/outliers", {
                column: document.getElementById("outlierCol").value,
                method: document.getElementById("outlierMethod").value,
                threshold: parseFloat(document.getElementById("outlierThreshold").value),
                action: document.getElementById("outlierAction").value,
            });
        });
    }

    const categoryMappings = {};
    const addMappingBtn = document.getElementById("addMappingBtn");
    const catMappingFrom = document.getElementById("catMappingFrom");
    const catMappingTo = document.getElementById("catMappingTo");
    const catMappingList = document.getElementById("catMappingList");

    function renderMappingBadges() {
        if (!catMappingList) return;
        catMappingList.innerHTML = "";
        Object.entries(categoryMappings).forEach(([fromVal, toVal]) => {
            const badge = document.createElement("span");
            badge.className = "badge bg-light text-dark border d-inline-flex align-items-center gap-1";
            badge.textContent = `${fromVal} → ${toVal}`;
            const removeBtn = document.createElement("button");
            removeBtn.type = "button";
            removeBtn.className = "btn-close";
            removeBtn.style.fontSize = "0.6rem";
            removeBtn.setAttribute("aria-label", "Remove mapping");
            removeBtn.addEventListener("click", () => {
                delete categoryMappings[fromVal];
                renderMappingBadges();
            });
            badge.appendChild(removeBtn);
            catMappingList.appendChild(badge);
        });
    }

    if (addMappingBtn && catMappingFrom && catMappingTo) {
        addMappingBtn.addEventListener("click", () => {
            const fromVal = catMappingFrom.value;
            const toVal = catMappingTo.value;
            if (!fromVal || toVal === "") {
                return;
            }
            categoryMappings[fromVal] = toVal;
            catMappingFrom.value = "";
            catMappingTo.value = "";
            renderMappingBadges();
        });
    }

    const categoricalForm = document.getElementById("categoricalForm");
    if (categoricalForm) {
        categoricalForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const mapping = Object.keys(categoryMappings).length > 0 ? { ...categoryMappings } : null;

            const rawMerge = document.getElementById("catMergeValues").value.trim();
            const mergeValues = rawMerge
                ? rawMerge.split(",").map((s) => s.trim()).filter(Boolean)
                : null;
            const mergeInto = document.getElementById("catMergeInto").value.trim() || null;

            await postCleaning("/api/cleaning/categorical", {
                column: document.getElementById("catCol").value,
                trim_whitespace: document.getElementById("catTrim").checked,
                lowercase: document.getElementById("catLower").checked,
                mapping,
                merge_values: mergeValues,
                merge_into: mergeInto,
            });
        });
    }

    const resetBtn = document.getElementById("resetBtn");
    if (resetBtn) {
        resetBtn.addEventListener("click", async () => {
            try {
                const resp = await fetch("/api/cleaning/reset", { method: "POST" });
                const data = await resp.json();
                if (!resp.ok) {
                    showFeedback(data.detail || "Reset failed.", "danger");
                    return;
                }
                showFeedback(data.message, "success");
                setTimeout(() => window.location.reload(), 600);
            } catch (err) {
                showFeedback("Network error while resetting dataset.", "danger");
            }
        });
    }
});
