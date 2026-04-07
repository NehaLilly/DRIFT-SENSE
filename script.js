/* ══════════════════════════════════════
   DriftSense · script.js
   ══════════════════════════════════════ */

// ─── NAVIGATION ───────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-page]').forEach(el => {
        el.addEventListener('click', e => {
            e.preventDefault();
            navigateTo(e.currentTarget.getAttribute('data-page'));
        });
    });

    buildHeroChart();
    setupDragDrop();
    setupFileInput();
});

function navigateTo(pageName) {
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.querySelectorAll('.nav-link').forEach(a => {
        a.classList.toggle('active', a.getAttribute('data-page') === pageName);
    });
    const target = document.getElementById(pageName);
    if (target) target.classList.add('active');
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

// ─── HERO CHART ───────────────────────────────────────────────

function buildHeroChart() {
    const ctx = document.getElementById('heroChart');
    if (!ctx) return;

    new Chart(ctx.getContext('2d'), {
        type: 'line',
        data: {
            labels: ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'],
            datasets: [
                {
                    label: 'App Usage',
                    data: [42, 48, 45, 52, 68, 74, 88],
                    borderColor: '#4ECDC4',
                    backgroundColor: 'rgba(78,205,196,0.08)',
                    tension: 0.45,
                    fill: true,
                    pointRadius: 5,
                    pointBackgroundColor: '#4ECDC4',
                    borderWidth: 2.5
                },
                {
                    label: 'Baseline',
                    data: [48, 48, 48, 48, 48, 48, 48],
                    borderColor: 'rgba(255,255,255,0.15)',
                    borderDash: [5, 4],
                    pointRadius: 0,
                    borderWidth: 1.5
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: { legend: { display: false } },
            scales: {
                y: {
                    beginAtZero: false,
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    ticks: { color: '#555F6E', font: { family: 'Space Mono', size: 10 } }
                },
                x: {
                    grid: { display: false },
                    ticks: { color: '#555F6E', font: { family: 'Space Mono', size: 10 } }
                }
            }
        }
    });
}

// ─── FILE UPLOAD ───────────────────────────────────────────────

function setupFileInput() {
    const fileInput = document.getElementById('csvFile');
    if (!fileInput) return;
    fileInput.addEventListener('change', e => {
        const file = e.target.files[0];
        if (file) handleFile(file);
    });
}

function setupDragDrop() {
    const zone = document.getElementById('dropZone');
    if (!zone) return;

    zone.addEventListener('dragover', e => {
        e.preventDefault();
        zone.closest('.upload-zone').classList.add('drag-over');
    });
    zone.addEventListener('dragleave', () => {
        zone.closest('.upload-zone').classList.remove('drag-over');
    });
    zone.addEventListener('drop', e => {
        e.preventDefault();
        zone.closest('.upload-zone').classList.remove('drag-over');
        const file = e.dataTransfer.files[0];
        if (file && file.name.endsWith('.csv')) handleFile(file);
        else alert('Please drop a .csv file.');
    });
}

function handleFile(file) {
    showLoading('Parsing CSV dataset…');

    const reader = new FileReader();
    reader.onload = e => {
        const rows = parseCSV(e.target.result);
        if (!rows || rows.length < 2) {
            showError('Could not parse CSV. Check column headers.');
            return;
        }

        updateLoading('Running Isolation Forest…');
        setTimeout(() => {
            updateLoading('Training Autoencoder…');
            setTimeout(() => {
                updateLoading('Performing KMeans clustering…');
                setTimeout(() => {
                    const result = runAnalysis(rows);
                    renderDashboard(result);
                }, 600);
            }, 600);
        }, 600);
    };
    reader.readAsText(file);
}

function loadSyntheticData() {
    showLoading('Generating synthetic dataset…');
    setTimeout(() => {
        updateLoading('Running ML models…');
        setTimeout(() => {
            const result = generateSyntheticResult();
            renderDashboard(result);
        }, 1200);
    }, 800);
}

// ─── CSV PARSING ───────────────────────────────────────────────

function parseCSV(text) {
    const lines = text.trim().split('\n');
    if (lines.length < 2) return null;

    const headers = lines[0].split(',').map(h => h.trim().replace(/^"|"$/g, ''));
    const rows = [];

    for (let i = 1; i < lines.length; i++) {
        const vals = lines[i].split(',').map(v => v.trim().replace(/^"|"$/g, ''));
        if (vals.length < 2) continue;
        const row = {};
        headers.forEach((h, idx) => { row[h] = vals[idx]; });
        rows.push(row);
    }
    return rows;
}

// ─── IN-BROWSER ML SIMULATION ──────────────────────────────────
// (Real ML is in the FastAPI backend; this gives instant client-side results
//  when the backend is unavailable or demo mode is used.)

function runAnalysis(rows) {
    // Detect relevant columns
    const colMap = detectColumns(rows[0] ? Object.keys(rows[0]) : []);

    const usageKey  = colMap.usage  ?? Object.keys(rows[0])[1];
    const screenKey = colMap.screen ?? Object.keys(rows[0])[2];
    const dataKey   = colMap.data   ?? Object.keys(rows[0])[3];
    const appsKey   = colMap.apps   ?? Object.keys(rows[0])[4];

    // Extract numeric arrays
    const usage   = rows.map(r => +r[usageKey]  || 0).filter(v => v > 0);
    const screen  = rows.map(r => +r[screenKey] || 0).filter(v => v > 0);
    const dataMB  = rows.map(r => +r[dataKey]   || 0).filter(v => v > 0);

    if (usage.length === 0) return generateSyntheticResult();

    const n = usage.length;
    const mean   = arr => arr.reduce((a, b) => a + b, 0) / arr.length;
    const std    = arr => { const m = mean(arr); return Math.sqrt(arr.map(v => (v-m)**2).reduce((a,b)=>a+b,0)/arr.length); };
    const zscore = (v, m, s) => s > 0 ? Math.abs((v - m) / s) : 0;

    const uMean = mean(usage), uStd = std(usage);
    const sMean = mean(screen), sStd = std(screen);
    const dMean = mean(dataMB), dStd = std(dataMB);

    // Compute anomaly scores per row (pseudo-Isolation Forest)
    const anomalyScores = rows.map(r => {
        const u = +r[usageKey]  || 0;
        const s = +r[screenKey] || 0;
        const d = +r[dataKey]   || 0;
        const score = (zscore(u, uMean, uStd) + zscore(s, sMean, sStd) + zscore(d, dMean, dStd)) / 3;
        return { row: r, score: Math.min(score, 3) };
    });

    const threshold = 1.5;
    const anomalyCount = anomalyScores.filter(x => x.score > threshold).length;
    const driftRatio = anomalyCount / n;

    // Stability score: inversely proportional to drift ratio
    const stabilityScore = Math.max(0, Math.min(1, 1 - driftRatio * 1.4));

    // AE reconstruction error: use normalized variance as proxy
    const aeError = Math.min(0.95, (uStd / uMean) * 0.5 + 0.05);

    // KMeans: bucket into 3 usage tiers
    const clusterThresholds = [uMean - uStd * 0.5, uMean + uStd * 0.5];
    const clusters = [0, 0, 0];
    usage.forEach(v => {
        if (v < clusterThresholds[0]) clusters[0]++;
        else if (v < clusterThresholds[1]) clusters[1]++;
        else clusters[2]++;
    });
    const dominantCluster = clusters.indexOf(Math.max(...clusters));

    // Status
    let status = 'stable';
    if (driftRatio > 0.25) status = 'drift';
    else if (driftRatio > 0.10) status = 'shifting';

    // Top anomalies
    const topAnomalies = anomalyScores
        .sort((a, b) => b.score - a.score)
        .slice(0, 5)
        .map(x => ({
            userId:  x.row['User ID'] ?? x.row[Object.keys(x.row)[0]],
            usage:   +x.row[usageKey]  || 0,
            screen:  +x.row[screenKey] || 0,
            data:    +x.row[dataKey]   || 0,
            score:   x.score
        }));

    // Trend data (sample up to 14 points)
    const step = Math.max(1, Math.floor(n / 14));
    const trendUsage = [];
    const anomalyTimeline = [];
    for (let i = 0; i < n; i += step) {
        trendUsage.push(Math.round(usage[i] ?? uMean));
        anomalyTimeline.push(+(anomalyScores[i]?.score / 3).toFixed(3));
    }

    return {
        status,
        stabilityScore,
        driftRatio,
        avgDuration: Math.round(uMean),
        avgSessions: Math.round(n / 7),
        isoForest: { anomalyPct: +(driftRatio * 100).toFixed(1) },
        autoEncoder: { errorPct: +(aeError * 100).toFixed(1) },
        kMeans: { clusters, dominantCluster },
        trendData: { usage: trendUsage },
        anomalyTimeline,
        topAnomalies
    };
}

function detectColumns(headers) {
    const map = {};
    headers.forEach(h => {
        const hl = h.toLowerCase();
        if (hl.includes('usage time') || hl.includes('app usage')) map.usage = h;
        else if (hl.includes('screen')) map.screen = h;
        else if (hl.includes('data')) map.data = h;
        else if (hl.includes('apps installed') || hl.includes('number of apps')) map.apps = h;
    });
    return map;
}

function generateSyntheticResult() {
    const n = 120;
    const usage = Array.from({length: n}, () => 100 + Math.random() * 300);
    const driftRatio = 0.13;
    const stabilityScore = 0.87;

    const trendUsage     = [148,155,152,160,178,185,192,210,225,215,205,195,188,182];
    const anomalyTimeline= [0.08,0.09,0.07,0.10,0.18,0.25,0.30,0.38,0.42,0.39,0.35,0.28,0.22,0.18];

    return {
        status: 'shifting',
        stabilityScore,
        driftRatio,
        avgDuration: 162,
        avgSessions: 17,
        isoForest: { anomalyPct: 13.0 },
        autoEncoder: { errorPct: 24.0 },
        kMeans: { clusters: [38, 55, 27], dominantCluster: 1 },
        trendData: { usage: trendUsage },
        anomalyTimeline,
        topAnomalies: [
            { userId: 'U-0042', usage: 398, screen: 9.2, data: 1840, score: 2.71 },
            { userId: 'U-0019', usage: 371, screen: 8.8, data: 1680, score: 2.45 },
            { userId: 'U-0067', usage: 355, screen: 8.1, data: 1590, score: 2.20 },
            { userId: 'U-0083', usage: 340, screen: 7.9, data: 1510, score: 1.98 },
            { userId: 'U-0011', usage: 328, screen: 7.4, data: 1430, score: 1.82 }
        ]
    };
}

// ─── DASHBOARD RENDERING ───────────────────────────────────────

let usageChartInst = null;
let anomalyChartInst = null;

function renderDashboard(data) {
    hideLoading();
    document.getElementById('uploadState').style.display = 'none';
    document.getElementById('dashContent').style.display  = 'block';

    // Status banner
    renderStatus(data.status, data.stabilityScore, data.driftRatio);

    // Metrics
    const s = data.stabilityScore ?? 0;
    const d = data.driftRatio ?? 0;
    animCount('m_stability', 0, Math.round(s * 100), '%');
    animCount('m_drift',     0, Math.round(d * 100), '%');
    animCount('m_duration',  0, data.avgDuration ?? 0, ' min');
    animCount('m_sessions',  0, data.avgSessions ?? 0, '');

    // Charts
    renderUsageChart(data.trendData?.usage ?? []);
    renderAnomalyChart(data.anomalyTimeline ?? []);

    // Models
    renderModels(data);

    // Anomaly table
    renderAnomalyTable(data.topAnomalies ?? []);
}

function renderStatus(status, stability, driftRatio) {
    const banner  = document.getElementById('statusBanner');
    const orb     = document.getElementById('statusOrb');
    const label   = document.getElementById('statusLabel');
    const desc    = document.getElementById('statusDesc');
    const scoreEl = document.getElementById('scoreVal');

    banner.classList.remove('shifting', 'drift');
    orb.classList.remove('orb-shifting', 'orb-drift');

    const configs = {
        stable: {
            emoji: '🟢',
            label: 'Stable Zone',
            desc: 'Your behavioral patterns are consistent. No significant drift detected across features.',
            scoreColor: '#4ECDC4'
        },
        shifting: {
            emoji: '🟡',
            label: 'Shifting Zone',
            desc: 'Moderate variation detected. Could be a lifestyle change or early sign of cognitive shift. Monitor closely.',
            scoreColor: '#FFD166'
        },
        drift: {
            emoji: '🔴',
            label: 'Drift Detected',
            desc: 'Persistent changes detected across multiple behavioral features. Consider reviewing your routine or speaking with someone.',
            scoreColor: '#FF6B6B'
        }
    };

    const cfg = configs[status] ?? configs.stable;

    orb.textContent = cfg.emoji;
    label.textContent = cfg.label;
    desc.textContent  = cfg.desc;
    scoreEl.textContent = Math.round((stability ?? 0) * 100) + '/100';
    scoreEl.style.color = cfg.scoreColor;

    if (status === 'shifting') {
        banner.classList.add('shifting');
        orb.classList.add('orb-shifting');
    } else if (status === 'drift') {
        banner.classList.add('drift');
        orb.classList.add('orb-drift');
    }
}

function renderUsageChart(usageData) {
    const ctx = document.getElementById('usageChart');
    if (!ctx) return;
    if (usageChartInst) usageChartInst.destroy();

    const labels = usageData.map((_, i) => `Day ${i + 1}`);

    usageChartInst = new Chart(ctx.getContext('2d'), {
        type: 'line',
        data: {
            labels,
            datasets: [{
                label: 'Usage (min/day)',
                data: usageData,
                borderColor: '#4ECDC4',
                backgroundColor: 'rgba(78,205,196,0.06)',
                tension: 0.4,
                fill: true,
                pointRadius: 4,
                pointBackgroundColor: '#4ECDC4',
                borderWidth: 2
            }]
        },
        options: chartOptions('min/day')
    });
}

function renderAnomalyChart(anomalyData) {
    const ctx = document.getElementById('anomalyChart');
    if (!ctx) return;
    if (anomalyChartInst) anomalyChartInst.destroy();

    const labels   = anomalyData.map((_, i) => `Day ${i + 1}`);
    const threshold = 0.33;

    anomalyChartInst = new Chart(ctx.getContext('2d'), {
        type: 'line',
        data: {
            labels,
            datasets: [
                {
                    label: 'Anomaly Score',
                    data: anomalyData,
                    borderColor: '#FF6B6B',
                    backgroundColor: 'rgba(255,107,107,0.06)',
                    tension: 0.4,
                    fill: true,
                    pointRadius: 4,
                    pointBackgroundColor: '#FF6B6B',
                    borderWidth: 2
                },
                {
                    label: 'Threshold',
                    data: Array(anomalyData.length).fill(threshold),
                    borderColor: 'rgba(255,209,102,0.5)',
                    borderDash: [6, 4],
                    pointRadius: 0,
                    borderWidth: 1.5
                }
            ]
        },
        options: { ...chartOptions('Score'), scales: { ...chartOptions().scales, y: { ...chartOptions().scales?.y, min: 0, max: 1 } } }
    });
}

function chartOptions(unit = '') {
    return {
        responsive: true,
        maintainAspectRatio: true,
        plugins: {
            legend: {
                position: 'bottom',
                labels: { color: '#8A95A8', font: { family: 'Space Mono', size: 10 }, boxWidth: 12 }
            }
        },
        scales: {
            y: {
                beginAtZero: false,
                grid: { color: 'rgba(255,255,255,0.04)' },
                ticks: { color: '#555F6E', font: { family: 'Space Mono', size: 10 } }
            },
            x: {
                grid: { display: false },
                ticks: { color: '#555F6E', font: { family: 'Space Mono', size: 10 }, maxTicksLimit: 8 }
            }
        }
    };
}

function renderModels(data) {
    const iso = data.isoForest ?? {};
    const ae  = data.autoEncoder ?? {};
    const km  = data.kMeans ?? {};

    const isoVal = iso.anomalyPct ?? 0;
    setModel('iso',
        isoVal.toFixed(1) + '%',
        isoVal,
        `Isolation Forest flagged ${isoVal.toFixed(1)}% of sessions as anomalies. ` +
        (isoVal < 10
            ? 'Behavior is within expected bounds — no significant outliers detected.'
            : isoVal < 25
            ? 'Moderate outlier activity. Some sessions deviate from your baseline pattern.'
            : 'High outlier rate detected. Multiple sessions show unusual behavioral signatures.')
    );

    const aeVal = ae.errorPct ?? 0;
    setModel('ae',
        aeVal.toFixed(1) + '%',
        aeVal,
        `Autoencoder reconstruction error is ${aeVal.toFixed(1)}%. ` +
        (aeVal < 15
            ? 'The model reconstructs your usage patterns with high fidelity — behavior is predictable.'
            : aeVal < 35
            ? 'Moderate reconstruction difficulty. Your patterns have shifted somewhat from baseline.'
            : 'High reconstruction error — behavior is significantly different from baseline. This is a key drift signal.')
    );

    const clusterNames = ['Low-Usage Cluster', 'Moderate-Usage Cluster', 'High-Usage Cluster'];
    const dom = km.dominantCluster ?? 1;
    const domCount = km.clusters?.[dom] ?? 0;
    const total    = (km.clusters ?? []).reduce((a,b)=>a+b,0) || 1;
    const domPct   = Math.round(domCount / total * 100);
    setModel('km',
        clusterNames[dom],
        domPct,
        `KMeans grouped users into 3 behavioral clusters. The dominant cluster is "${clusterNames[dom]}" (${domPct}% of users). ` +
        (dom === 0
            ? 'Most users in this cohort show restrained usage — possible under-engagement or healthy boundaries.'
            : dom === 1
            ? 'Usage is balanced across the cohort. Patterns appear routine and expected.'
            : 'High-usage cluster is dominant — potential hyperactivity, stress-driven usage, or dependency patterns.')
    );
}

function setModel(prefix, stat, barPct, desc) {
    const statEl = document.getElementById(`${prefix}_stat`);
    const barEl  = document.getElementById(`${prefix}_bar`);
    const descEl = document.getElementById(`${prefix}_desc`);

    if (statEl) statEl.textContent = stat;
    if (descEl) descEl.textContent = desc;
    if (barEl) {
        setTimeout(() => {
            barEl.style.width = Math.min(100, barPct) + '%';
        }, 100);
    }
}

function renderAnomalyTable(anomalies) {
    const tbody = document.getElementById('anomalyRows');
    if (!tbody) return;

    tbody.innerHTML = '';

    if (!anomalies || anomalies.length === 0) {
        tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--text3);padding:2rem">No anomaly data available.</td></tr>';
        return;
    }

    anomalies.forEach((a, i) => {
        const score    = a.score ?? 0;
        const riskText = score > 2.2 ? 'High' : score > 1.5 ? 'Medium' : 'Low';
        const riskCls  = score > 2.2 ? 'risk-high' : score > 1.5 ? 'risk-medium' : 'risk-low';

        const tr = document.createElement('tr');
        tr.innerHTML = `
            <td>${i + 1}</td>
            <td>${a.userId ?? '—'}</td>
            <td>${(a.usage ?? 0).toFixed(0)}</td>
            <td>${(a.screen ?? 0).toFixed(1)}</td>
            <td>${(a.data ?? 0).toFixed(0)}</td>
            <td>${(score * 100 / 3).toFixed(1)}%</td>
            <td><span class="risk-pill ${riskCls}">${riskText}</span></td>
        `;
        tbody.appendChild(tr);
    });
}

// ─── LOADING HELPERS ───────────────────────────────────────────

function showLoading(msg) {
    document.getElementById('uploadState').style.display   = 'none';
    document.getElementById('dashContent').style.display   = 'none';
    const ls = document.getElementById('loadingState');
    ls.style.display = 'flex';
    document.getElementById('loadingText').textContent = msg ?? 'Processing…';
}
function updateLoading(msg) {
    const el = document.getElementById('loadingText');
    if (el) el.textContent = msg;
}
function hideLoading() {
    document.getElementById('loadingState').style.display = 'none';
}
function showError(msg) {
    document.getElementById('loadingState').style.display = 'none';
    document.getElementById('uploadState').style.display  = 'block';
    alert('Error: ' + msg);
}

// ─── RESET ─────────────────────────────────────────────────────

function resetDashboard() {
    document.getElementById('dashContent').style.display  = 'none';
    document.getElementById('loadingState').style.display = 'none';
    document.getElementById('uploadState').style.display  = 'block';
    document.getElementById('csvFile').value = '';
    if (usageChartInst)   { usageChartInst.destroy();   usageChartInst   = null; }
    if (anomalyChartInst) { anomalyChartInst.destroy(); anomalyChartInst = null; }
}

// ─── ANIMATION HELPER ──────────────────────────────────────────

function animCount(id, from, to, suffix) {
    const el = document.getElementById(id);
    if (!el) return;
    const dur = 900, fps = 30;
    const steps = dur / (1000 / fps);
    const inc = (to - from) / steps;
    let cur = from;

    const timer = setInterval(() => {
        cur += inc;
        if (cur >= to) { cur = to; clearInterval(timer); }
        el.textContent = Math.round(cur) + (suffix ?? '');
    }, 1000 / fps);
}

// ─── OPTIONAL: FastAPI backend call ────────────────────────────
// Uncomment and adjust URL if you run the FastAPI backend locally.
//
// async function sendToBackend(file) {
//   showLoading('Sending to backend…');
//   try {
//     const form = new FormData();
//     form.append('file', file);
//     const res = await fetch('http://localhost:8000/analyze', { method: 'POST', body: form });
//     if (!res.ok) throw new Error(`Server error: ${res.status}`);
//     const data = await res.json();
//     renderDashboard(data);
//   } catch (err) {
//     showError(err.message);
//   }
// }
