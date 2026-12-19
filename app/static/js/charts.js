function renderPlotlyChart(containerId, figureJson) {
    const container = document.getElementById(containerId);
    if (!container || !figureJson || typeof Plotly === "undefined") {
        return;
    }
    Plotly.newPlot(
        container,
        figureJson.data || [],
        figureJson.layout || {},
        { responsive: true, displayModeBar: true }
    );
}
