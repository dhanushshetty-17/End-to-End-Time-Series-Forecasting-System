document.addEventListener('DOMContentLoaded', () => {
    const stateSelect = document.getElementById('state-select');
    const trainBtn = document.getElementById('train-btn');
    const toast = document.getElementById('toast');
    const tableBody = document.querySelector('#model-table tbody');
    let forecastChart = null;

    // Initialize the dashboard
    async function init() {
        await loadModelsAndStates();
    }

    async function loadModelsAndStates() {
        try {
            const response = await fetch('/models');
            if (!response.ok) throw new Error('Failed to fetch model data');
            const data = await response.json();
            
            if (data.message) {
                // No models trained yet
                showToast(data.message);
                return;
            }
            window.allModelData = data; // Store all rows for the detailed table

            // Group by state and find best model
            const stateData = {};
            data.forEach(row => {
                const state = row.State || row.state;
                const rmse = row.RMSE || row.rmse || row.best_rmse;
                const model = row.Model || row.model || row.best_model;
                
                if (!stateData[state] || rmse < stateData[state].RMSE) {
                    stateData[state] = { State: state, RMSE: rmse, Model: model };
                }
            });

            const bestModels = Object.values(stateData);

            // Populate table
            tableBody.innerHTML = '';
            bestModels.forEach(row => {
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td>${row.State}</td>
                    <td><span style="color: var(--secondary); font-weight: 600;">${row.Model}</span></td>
                    <td>${Number(row.RMSE).toFixed(2)}</td>
                    <td>${new Date().toLocaleDateString()}</td>
                `;
                tableBody.appendChild(tr);
            });

            // Populate select dropdown
            const states = bestModels.map(row => row.State).sort();
            stateSelect.innerHTML = states.map(state => `<option value="${state}">${state}</option>`).join('');
            
            if (states.length > 0) {
                loadForecast(states[0]);
                populateAllModelsTable(states[0]);
            }
        } catch (error) {
            console.error('Error:', error);
            showToast('Error loading models. Have they been trained?', true);
        }
    }

    function populateAllModelsTable(state) {
        if (!window.allModelData) return;
        
        const stateLabel = document.getElementById('current-state-label');
        const allModelsTbody = document.querySelector('#all-models-table tbody');
        
        stateLabel.textContent = state;
        allModelsTbody.innerHTML = '';
        
        const modelsForState = window.allModelData.filter(r => (r.State || r.state) === state);
        
        // Sort by RMSE ascending
        modelsForState.sort((a, b) => {
            const rmseA = a.RMSE || a.rmse || a.best_rmse || 0;
            const rmseB = b.RMSE || b.rmse || b.best_rmse || 0;
            return rmseA - rmseB;
        });

        modelsForState.forEach(row => {
            const tr = document.createElement('tr');
            const modelName = row.Model || row.model || 'Unknown';
            const rmse = row.RMSE || row.rmse || 'N/A';
            const mae = row.MAE || row.mae || 'N/A';
            const mape = row.MAPE || row.mape || 'N/A';
            
            tr.innerHTML = `
                <td><span style="color: var(--primary); font-weight: 600;">${modelName}</span></td>
                <td>${!isNaN(rmse) ? Number(rmse).toFixed(2) : rmse}</td>
                <td>${!isNaN(mae) ? Number(mae).toFixed(2) : mae}</td>
                <td>${!isNaN(mape) ? Number(mape).toFixed(2) + '%' : mape}</td>
            `;
            allModelsTbody.appendChild(tr);
        });
    }

    async function loadForecast(state) {
        try {
            const response = await fetch(`/forecast/${encodeURIComponent(state)}`);
            if (!response.ok) throw new Error('Failed to fetch forecast');
            const data = await response.json();
            
            renderChart(state, data.forecast);
        } catch (error) {
            console.error('Error:', error);
            showToast('Error loading forecast data.', true);
        }
    }

    function renderChart(state, forecastData) {
        const ctx = document.getElementById('forecastChart').getContext('2d');
        
        if (forecastChart) {
            forecastChart.destroy();
        }

        // Handle both simple array and object mapping cases based on the API response structure
        // Looking at the potential API return which could be a list of dicts with 'ds' and 'forecast'/'yhat'
        let labels = [];
        let values = [];
        
        if (Array.isArray(forecastData)) {
            labels = forecastData.map(d => {
                const dateKey = Object.keys(d).find(k => k.toLowerCase() === 'date' || k.toLowerCase() === 'ds');
                if (dateKey && d[dateKey]) {
                    const dateStr = d[dateKey];
                    // if it's a timestamp
                    if (!isNaN(dateStr)) return new Date(Number(dateStr)).toLocaleDateString();
                    return new Date(dateStr).toLocaleDateString();
                }
                return '';
            });
            
            // Find the value key (not Date, DS, or Model)
            let valKey = null;
            if (forecastData.length > 0) {
                valKey = Object.keys(forecastData[0]).find(k => {
                    const kl = k.toLowerCase();
                    return kl !== 'date' && kl !== 'ds' && kl !== 'model' && kl !== 'state';
                });
            }
            
            values = forecastData.map(d => {
                if (valKey && d[valKey] !== undefined) return d[valKey];
                return d.forecast || d.yhat || d.value || d.Sales || d.sales || 0;
            });
        }

        // Chart.js global defaults for dark mode
        Chart.defaults.color = '#94a3b8';
        Chart.defaults.borderColor = 'rgba(255, 255, 255, 0.1)';

        forecastChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: labels,
                datasets: [{
                    label: `8-Week Sales Forecast for ${state}`,
                    data: values,
                    borderColor: '#3b82f6',
                    backgroundColor: 'rgba(59, 130, 246, 0.2)',
                    borderWidth: 2,
                    pointBackgroundColor: '#8b5cf6',
                    pointBorderColor: '#fff',
                    pointHoverBackgroundColor: '#fff',
                    pointHoverBorderColor: '#8b5cf6',
                    fill: true,
                    tension: 0.4 // Smooth curves
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'top',
                        labels: {
                            font: {
                                family: "'Inter', sans-serif",
                                size: 14
                            }
                        }
                    },
                    tooltip: {
                        mode: 'index',
                        intersect: false,
                        backgroundColor: 'rgba(15, 23, 42, 0.9)',
                        titleFont: { size: 14 },
                        bodyFont: { size: 14 },
                        padding: 12,
                        cornerRadius: 8,
                        displayColors: false
                    }
                },
                scales: {
                    y: {
                        beginAtZero: false,
                        grid: {
                            color: 'rgba(255, 255, 255, 0.05)'
                        }
                    },
                    x: {
                        grid: {
                            display: false
                        }
                    }
                },
                interaction: {
                    mode: 'nearest',
                    axis: 'x',
                    intersect: false
                }
            }
        });
    }

    stateSelect.addEventListener('change', (e) => {
        loadForecast(e.target.value);
        populateAllModelsTable(e.target.value);
    });

    trainBtn.addEventListener('click', async () => {
        try {
            const response = await fetch('/train', { method: 'POST' });
            const data = await response.json();
            showToast(data.message || 'Training started!');
        } catch (error) {
            console.error('Error:', error);
            showToast('Failed to start training.', true);
        }
    });

    function showToast(message, isError = false) {
        toast.textContent = message;
        toast.style.backgroundColor = isError ? '#ef4444' : '#10b981';
        toast.classList.remove('hidden');
        
        setTimeout(() => {
            toast.classList.add('hidden');
        }, 3000);
    }

    init();
});