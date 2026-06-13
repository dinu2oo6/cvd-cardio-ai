'use strict';

// ── State ─────────────────────────────────────────────────────────────────────
const state = {
  age: 52, ap_hi: 120, ap_lo: 80, height: 165, weight: 70,
  cholesterol: 'Normal', glucose: 'Normal',
  gender: 'Female', smoker: 'No', active: 'Yes',
};

let shapeChart = null;

// ═══════════════════════════════════════════════════════════════════════════════
// ECG CANVAS
// ═══════════════════════════════════════════════════════════════════════════════
(function initECG() {
  const canvas = document.getElementById('ecg-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  let offset = 0;

  function resize() {
    canvas.width  = canvas.offsetWidth;
    canvas.height = canvas.offsetHeight;
  }

  function ecgY(x) {
    const T = 200;          // one cycle width in px
    const t = ((x % T) + T) % T;
    if (t < 60)  return 0;
    if (t < 70)  return -8 * Math.sin(Math.PI * (t - 60) / 10);    // P wave
    if (t < 80)  return 0;
    if (t < 85)  return -6;                                           // Q dip
    if (t < 90)  return -80;                                          // R spike
    if (t < 95)  return 12;                                           // S dip
    if (t < 100) return 0;
    if (t < 130) return -18 * Math.sin(Math.PI * (t - 100) / 30);   // T wave
    return 0;
  }

  function draw() {
    canvas.width = canvas.offsetWidth;
    canvas.height = canvas.offsetHeight;
    const W = canvas.width, H = canvas.height, mid = H / 2;

    ctx.clearRect(0, 0, W, H);
    ctx.beginPath();
    ctx.strokeStyle = '#e63946';
    ctx.lineWidth   = 1.8;
    ctx.shadowBlur  = 8;
    ctx.shadowColor = '#e63946';

    for (let x = 0; x <= W; x++) {
      const y = mid + ecgY(x + offset);
      x === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    offset += 1.4;
    requestAnimationFrame(draw);
  }

  window.addEventListener('resize', resize);
  resize();
  draw();
})();


// ═══════════════════════════════════════════════════════════════════════════════
// RANGE SLIDERS — live value + fill gradient
// ═══════════════════════════════════════════════════════════════════════════════
function initSliders() {
  document.querySelectorAll('.slider-wrap input[type=range]').forEach(input => {
    const valEl = document.getElementById(input.id + '_val');

    function update() {
      const min = parseFloat(input.min), max = parseFloat(input.max), val = parseFloat(input.value);
      const pct = ((val - min) / (max - min) * 100).toFixed(1);
      input.style.setProperty('--fill', pct + '%');
      if (valEl) valEl.textContent = val + (input.dataset.unit || '');
      state[input.dataset.key] = val;
    }
    input.addEventListener('input', update);
    update();
  });
}


// ═══════════════════════════════════════════════════════════════════════════════
// SEGMENTED BUTTONS (cholesterol / glucose)
// ═══════════════════════════════════════════════════════════════════════════════
function initSegments() {
  document.querySelectorAll('.seg-group').forEach(group => {
    group.querySelectorAll('.seg-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        group.querySelectorAll('.seg-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        state[group.dataset.key] = btn.dataset.val;
      });
    });
  });
}


// ═══════════════════════════════════════════════════════════════════════════════
// TOGGLE PILLS (gender / smoker / active)
// ═══════════════════════════════════════════════════════════════════════════════
function initToggles() {
  document.querySelectorAll('.toggle-group').forEach(group => {
    group.querySelectorAll('.tog-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        group.querySelectorAll('.tog-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        state[group.dataset.key] = btn.dataset.val;
      });
    });
  });
}


// ═══════════════════════════════════════════════════════════════════════════════
// RISK GAUGE (SVG arc)
// ═══════════════════════════════════════════════════════════════════════════════
function updateGauge(prob) {
  const fill   = document.getElementById('gauge-fill');
  const needle = document.getElementById('gauge-needle');
  const pctEl  = document.getElementById('gauge-percent');
  const lblEl  = document.getElementById('gauge-label');
  if (!fill) return;

  const circumference = Math.PI * 80;               // π × r (semicircle)
  const offset = circumference * (1 - prob);
  fill.style.strokeDashoffset = offset;

  // Color
  const color = prob >= 0.65 ? '#e63946' : prob >= 0.40 ? '#ffb703' : '#06d6a0';
  fill.setAttribute('stroke', color);
  if (needle) {
    const angle = -90 + prob * 180;
    needle.setAttribute('transform', `rotate(${angle}, 100, 100)`);
    needle.setAttribute('stroke', color);
  }

  if (pctEl) pctEl.textContent = (prob * 100).toFixed(1) + '%';
  if (lblEl) {
    lblEl.textContent = prob >= 0.65 ? 'HIGH RISK' : prob >= 0.40 ? 'MODERATE' : 'LOW RISK';
    lblEl.setAttribute('fill', color);
  }
}


// ═══════════════════════════════════════════════════════════════════════════════
// SHAP CHART (Chart.js horizontal bar)
// ═══════════════════════════════════════════════════════════════════════════════
function renderShapChart(labels, values) {
  const canvas = document.getElementById('shap-chart');
  if (!canvas) return;

  if (shapeChart) { shapeChart.destroy(); shapeChart = null; }

  const colors = values.map(v => v >= 0
    ? 'rgba(230,57,70,0.75)'
    : 'rgba(6,214,160,0.75)'
  );
  const borders = values.map(v => v >= 0 ? '#e63946' : '#06d6a0');

  shapeChart = new Chart(canvas, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        data: values,
        backgroundColor: colors,
        borderColor: borders,
        borderWidth: 1,
        borderRadius: 4,
      }]
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => ` SHAP: ${ctx.raw >= 0 ? '+' : ''}${ctx.raw.toFixed(4)}`,
          }
        },
      },
      scales: {
        x: {
          grid: { color: 'rgba(255,255,255,0.06)' },
          ticks: { color: '#6e89a8', font: { size: 11 } },
          title: { display: true, text: 'SHAP value  (+ = risk ↑,  − = risk ↓)', color: '#6e89a8', font: { size: 11 } },
        },
        y: {
          grid: { display: false },
          ticks: { color: '#dde8f4', font: { family: 'JetBrains Mono, monospace', size: 11 } },
        }
      }
    }
  });
}


// ═══════════════════════════════════════════════════════════════════════════════
// FILL RESULTS PANEL
// ═══════════════════════════════════════════════════════════════════════════════
function fillResults(data) {
  // Risk label
  const riskLabel = document.getElementById('risk-label-text');
  const riskProb  = document.getElementById('risk-prob-text');
  if (riskLabel) {
    const tier = data.risk_label.split(' ')[0];          // HIGH / MODERATE / LOW
    riskLabel.textContent = data.risk_label;
    riskLabel.className   = `risk-label-text risk-${tier}`;
  }
  if (riskProb) riskProb.textContent = `Probability: ${data.risk_percent}%`;

  updateGauge(data.risk_probability);

  // Engineered features
  const eng = data.engineered;
  const bmiEl  = document.getElementById('eng-bmi');
  const ppEl   = document.getElementById('eng-pp');
  const mapEl  = document.getElementById('eng-map');
  const hypEl  = document.getElementById('eng-hyp');
  if (bmiEl)  bmiEl.textContent  = eng.bmi;
  if (ppEl)   ppEl.textContent   = eng.blood_diff + ' mmHg';
  if (mapEl)  mapEl.textContent  = eng.map + ' mmHg';
  if (hypEl) {
    hypEl.textContent = eng.hypertense ? 'Yes' : 'No';
    hypEl.closest('.eng-pill').classList.toggle('danger', eng.hypertense);
    hypEl.closest('.eng-pill').classList.toggle('ok',     !eng.hypertense);
  }
  show('eng-strip');

  // SHAP
  if (data.shap.labels && data.shap.labels.length > 0) {
    show('shap-card');
    renderShapChart(data.shap.labels.slice().reverse(), data.shap.values.slice().reverse());
  }

  // LLM
  const expEl  = document.getElementById('llm-explanation');
  const recEl  = document.getElementById('rec-list');
  const warnEl = document.getElementById('ollama-warn');
  show('llm-card');

  if (data.ollama_available) {
    if (expEl)  expEl.textContent = data.explanation || 'No explanation returned.';
    if (recEl) {
      recEl.innerHTML = '';
      (data.recommendations || []).forEach(r => {
        const li = document.createElement('li');
        li.textContent = r;
        recEl.appendChild(li);
      });
    }
    if (warnEl) warnEl.classList.add('hidden');
  } else {
    if (expEl) expEl.textContent = '';
    if (recEl) recEl.innerHTML   = '';
    if (warnEl) {
      warnEl.textContent = '⚠  ' + data.explanation;
      warnEl.classList.remove('hidden');
    }
  }
}


// ═══════════════════════════════════════════════════════════════════════════════
// SUBMIT / API CALL
// ═══════════════════════════════════════════════════════════════════════════════
async function submitPrediction() {
  const btn     = document.getElementById('predict-btn');
  const spinner = document.getElementById('btn-spinner');
  const btnText = document.getElementById('btn-text');
  const errEl   = document.getElementById('form-error');
  const skelEl  = document.getElementById('skeleton');

  // Show loading state
  btn.disabled = true;
  spinner.classList.remove('hidden');
  btnText.textContent = 'Analysing…';
  errEl.classList.add('hidden');

  hide('results-placeholder');
  hide('risk-card');
  hide('eng-strip');
  hide('shap-card');
  hide('llm-card');
  show('skeleton');

  try {
    const res = await fetch('/api/predict', {
      method : 'POST',
      headers: { 'Content-Type': 'application/json' },
      body   : JSON.stringify(state),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: 'Server error' }));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    const data = await res.json();
    hide('skeleton');
    show('risk-card');
    fillResults(data);

  } catch (e) {
    hide('skeleton');
    show('results-placeholder');
    errEl.textContent = '⚠  ' + (e.message || 'Network error');
    errEl.classList.remove('hidden');
  } finally {
    btn.disabled = false;
    spinner.classList.add('hidden');
    btnText.textContent = 'Analyse Risk';
  }
}


// ═══════════════════════════════════════════════════════════════════════════════
// HEALTH CHECK
// ═══════════════════════════════════════════════════════════════════════════════
async function checkHealth() {
  try {
    const res  = await fetch('/api/health');
    const data = await res.json();
    const dot  = document.getElementById('status-dot');
    const txt  = document.getElementById('status-txt');
    if (dot) dot.className = 'status-dot ' + (data.models_loaded > 0 ? 'online' : 'offline');
    if (txt) txt.textContent = data.models_loaded > 0
      ? `${data.models_loaded} models loaded · ${data.device} · Ollama ${data.ollama ? 'on' : 'off'}`
      : 'No models loaded — run train.py first';
  } catch (_) {}
}


// ═══════════════════════════════════════════════════════════════════════════════
// UTILS
// ═══════════════════════════════════════════════════════════════════════════════
function show(id) { const el = document.getElementById(id); if (el) el.classList.remove('hidden'); }
function hide(id) { const el = document.getElementById(id); if (el) el.classList.add('hidden');    }


// ═══════════════════════════════════════════════════════════════════════════════
// INIT
// ═══════════════════════════════════════════════════════════════════════════════
document.addEventListener('DOMContentLoaded', () => {
  initSliders();
  initSegments();
  initToggles();

  document.getElementById('predict-btn')
    ?.addEventListener('click', submitPrediction);

  document.getElementById('hero-cta')
    ?.addEventListener('click', () =>
      document.getElementById('predictor')
        ?.scrollIntoView({ behavior: 'smooth' })
    );

  checkHealth();

  // Intersection observer: fade-in sections
  const observer = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting) e.target.classList.add('fade-in');
    });
  }, { threshold: 0.1 });
  document.querySelectorAll('.observe-fade').forEach(el => observer.observe(el));
});
