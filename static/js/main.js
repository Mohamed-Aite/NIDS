document.addEventListener('DOMContentLoaded', function() {
    // Theme switching functionality
    const themeToggle = document.getElementById('theme-toggle');
    const icon = themeToggle.querySelector('i');
    
    themeToggle.addEventListener('click', () => {
        document.body.classList.toggle('dark-mode');
        icon.classList.toggle('fa-moon');
        icon.classList.toggle('fa-sun');
    });

    // File upload handling
    const uploadForm = document.getElementById('upload-form');
    const loadingOverlay = document.getElementById('loading-overlay');
    
    uploadForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const fileInput = document.getElementById('formFile');
        const file = fileInput.files[0];
        
        if (!file) {
            showError('Please select a file to upload.');
            return;
        }

        if (file.size > 100 * 1024 * 1024) {
            showError('File size exceeds 100MB limit.');
            return;
        }

        const formData = new FormData();
        formData.append('file', file);

        try {
            showLoading();
            const response = await fetch('/upload', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();
            
            if (!response.ok) throw new Error(data.error || 'Upload failed');
            
            displayUploadSummary(data.summary);
            hideLoading();
        } catch (error) {
            hideLoading();
            showError(error.message);
        }
    });

    // Analysis handling
    const analyzeBtn = document.getElementById('analyze-btn');
    
    analyzeBtn.addEventListener('click', async () => {
        try {
            showLoading();
            updateProgress('Preprocessing dataset...', 20);

            const response = await fetch('/analyze', {
                method: 'POST'
            });

            const data = await response.json();
            
            if (!response.ok) throw new Error(data.error || 'Analysis failed');
            
            updateProgress('Generating visualizations...', 80);
            displayResults(data.results);
            hideLoading();
        } catch (error) {
            hideLoading();
            showError(error.message);
        }
    });


});

// Labels come from the uploaded CSV, so escape them before using innerHTML
function escapeHtml(value) {
    const div = document.createElement('div');
    div.textContent = value;
    return div.innerHTML;
}

function showLoading() {
    document.getElementById('loading-overlay').style.display = 'flex';
}

function hideLoading() {
    document.getElementById('loading-overlay').style.display = 'none';
}

function updateProgress(status, percentage) {
    const progressBar = document.querySelector('.progress-bar');
    const statusText = document.getElementById('current-step');
    
    progressBar.style.width = `${percentage}%`;
    statusText.textContent = status;
}

function displayUploadSummary(summary) {
    const summaryHtml = `
        <div class="mt-3">
            <p><strong>Dataset Overview:</strong></p>
            <ul>
                <li>Total Rows: ${summary.rows.toLocaleString()}</li>
                <li>Total Columns: ${summary.columns}</li>
                <li>Unique Attack Types: ${summary.attack_types}</li>
            </ul>
            <p><strong>Attack Distribution:</strong></p>
            <ul>
                ${Object.entries(summary.attack_counts)
                    .map(([attack, count]) => `<li>${escapeHtml(attack)}: ${count.toLocaleString()}</li>`)
                    .join('')}
            </ul>
        </div>
    `;

    document.getElementById('dataset-summary').innerHTML = summaryHtml;
    document.getElementById('upload-info').style.display = 'block';
    document.getElementById('upload-error').style.display = 'none';
}

function displayResults(results) {
    // Display metrics
    document.getElementById('accuracy-value').textContent = 
        `${(results.accuracy * 100).toFixed(2)}%`;
    document.getElementById('macro-f1-value').textContent = 
        `${(results.macro_f1 * 100).toFixed(2)}%`;
    document.getElementById('attack-types-value').textContent = 
        results.attack_types;
    document.getElementById('total-traffic-value').textContent = 
        results.total_traffic.toLocaleString();

    const skipped = document.getElementById('skipped-classes');
    skipped.textContent = `Not evaluated (too few rows): ${results.skipped_classes.join(', ')}`;
    skipped.style.display = results.skipped_classes.length ? 'block' : 'none';

    // Display visualizations
    document.getElementById('class-distribution').innerHTML = 
        `<img src="data:image/png;base64,${results.plots.class_distribution}" alt="Class Distribution">`;
    document.getElementById('prediction-distribution').innerHTML = 
        `<img src="data:image/png;base64,${results.plots.prediction_distribution}" alt="Prediction Distribution">`;
    document.getElementById('confusion-matrix').innerHTML = 
        `<img src="data:image/png;base64,${results.plots.confusion_matrix}" alt="Confusion Matrix">`;

    // Display metrics table
    const metricsTableBody = document.querySelector('#metrics-table tbody');
    metricsTableBody.innerHTML = Object.entries(results.metrics)
        .map(([attackType, metrics]) => `
            <tr>
                <td>${escapeHtml(attackType)}</td>
                <td>${(metrics.precision * 100).toFixed(2)}%</td>
                <td>${(metrics.recall * 100).toFixed(2)}%</td>
                <td>${(metrics.f1_score * 100).toFixed(2)}%</td>
            </tr>
        `).join('');

    document.getElementById('results').style.display = 'block';
}

function showError(message) {
    document.getElementById('error-message').textContent = message;
    document.getElementById('upload-error').style.display = 'block';
    document.getElementById('upload-info').style.display = 'none';
}

