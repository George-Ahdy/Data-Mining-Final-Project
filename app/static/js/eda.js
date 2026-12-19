document.addEventListener("DOMContentLoaded", () => {
    const feedback = document.getElementById("edaFeedback");

    function showError(msg) {
        if (!feedback) return;
        feedback.textContent = msg;
        feedback.className = "alert alert-danger mb-4";
    }

    function clearError() {
        if (!feedback) return;
        feedback.className = "alert d-none mb-4";
    }

    async function postJson(url, payload) {
        clearError();
        const resp = await fetch(url, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        const data = await resp.json();
        if (!resp.ok) {
            showError(data.detail || "EDA request failed.");
            return null;
        }
        return data;
    }

    const freqForm = document.getElementById("freqForm");
    if (freqForm) {
        freqForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const data = await postJson("/api/eda/frequency", {
                column: document.getElementById("freqCol").value,
                top_n: parseInt(document.getElementById("freqTopN").value, 10) || 15,
            });
            if (!data) return;
            const rows = data.items
                .map((it) => `<tr><td>${it.value}</td><td>${it.count}</td><td>${it.pct}%</td></tr>`)
                .join("");
            document.getElementById("freqResult").innerHTML =
                `<table class="table table-sm table-bordered mb-0"><thead class="table-light"><tr><th>Value</th><th>Count</th><th>%</th></tr></thead><tbody>${rows}</tbody></table>`;
        });
    }

    const corrForm = document.getElementById("corrForm");
    if (corrForm) {
        corrForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const data = await postJson("/api/eda/correlation", {
                method: document.getElementById("corrMethod").value,
            });
            if (!data) return;
            const insightEl = document.getElementById("corrInsight");
            if (data.note) {
                insightEl.textContent = data.note;
                document.getElementById("corrResult").innerHTML = "";
                return;
            }
            if (data.strongest_pair) {
                const sp = data.strongest_pair;
                insightEl.textContent = `Strongest pair: ${sp.col_a} & ${sp.col_b} (${data.method} = ${sp.value})`;
            } else {
                insightEl.textContent = "";
            }
            const header = `<tr><th></th>${data.columns.map((c) => `<th>${c}</th>`).join("")}</tr>`;
            const body = data.matrix
                .map((row, i) => `<tr><th>${data.columns[i]}</th>${row.map((v) => `<td>${v === null ? "—" : v}</td>`).join("")}</tr>`)
                .join("");
            document.getElementById("corrResult").innerHTML =
                `<table class="table table-sm table-bordered mb-0"><thead class="table-light">${header}</thead><tbody>${body}</tbody></table>`;
        });
    }

    const groupbyForm = document.getElementById("groupbyForm");
    if (groupbyForm) {
        groupbyForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const gbCols = Array.from(document.getElementById("gbCols").selectedOptions).map((o) => o.value);
            if (gbCols.length === 0) {
                showError("Select at least one group-by column.");
                return;
            }
            const target = document.getElementById("gbTarget").value || null;
            const data = await postJson("/api/eda/groupby", {
                group_by: gbCols,
                agg_func: document.getElementById("gbAgg").value,
                target_column: target,
            });
            if (!data) return;
            const header = `<tr>${data.columns.map((c) => `<th>${c}</th>`).join("")}</tr>`;
            const body = data.rows
                .map((r) => `<tr>${data.columns.map((c) => `<td>${r[c] === null ? "—" : r[c]}</td>`).join("")}</tr>`)
                .join("");
            document.getElementById("groupbyResult").innerHTML =
                `<table class="table table-sm table-bordered mb-0"><thead class="table-light">${header}</thead><tbody>${body}</tbody></table>`;
        });
    }

    const uniForm = document.getElementById("uniForm");
    if (uniForm) {
        uniForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const data = await postJson("/api/eda/univariate", {
                column: document.getElementById("uniCol").value,
            });
            if (!data) return;
            document.getElementById("uniInsight").textContent = data.insight;
            renderPlotlyChart("uniChart", data.figure);
        });
    }

    const biForm = document.getElementById("biForm");
    if (biForm) {
        biForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const data = await postJson("/api/eda/bivariate", {
                x_column: document.getElementById("biX").value,
                y_column: document.getElementById("biY").value,
            });
            if (!data) return;
            document.getElementById("biInsight").textContent = data.insight;
            renderPlotlyChart("biChart", data.figure);
        });
    }

    const multiForm = document.getElementById("multiForm");
    if (multiForm) {
        multiForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const cols = Array.from(document.getElementById("multiCols").selectedOptions).map((o) => o.value);
            if (cols.length < 2) {
                showError("Select between 2 and 6 columns for multivariate analysis.");
                return;
            }
            const color = document.getElementById("multiColor").value || null;
            const data = await postJson("/api/eda/multivariate", {
                columns: cols,
                color_column: color,
            });
            if (!data) return;
            document.getElementById("multiInsight").textContent = data.insight;
            renderPlotlyChart("multiChart", data.figure);
        });
    }
});
