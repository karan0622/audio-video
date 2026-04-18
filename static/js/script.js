const dropZone        = document.getElementById('drop-zone');
const fileInput       = document.getElementById('file-input');
const processingState = document.getElementById('processing-state');
const resultsPanel    = document.getElementById('results-panel');
const statusText      = document.getElementById('status-text');

let pollTimer    = null;
let lastResult   = null;
let currentJobId = null;

// ── Upload interaction ─────────────────────────────────────────────────────────
dropZone.addEventListener('click',    () => fileInput.click());
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave',() => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length > 0) handleFileUpload(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', e => {
    if (e.target.files.length > 0) handleFileUpload(e.target.files[0]);
});

// ── Main upload handler ────────────────────────────────────────────────────────
async function handleFileUpload(file) {
    dropZone.classList.add('hidden');
    processingState.classList.remove('hidden');
    resultsPanel.classList.add('hidden');

    const formData = new FormData();
    formData.append('file', file);
    updateStatus('Uploading to forensic server…');

    try {
        const res = await fetch('/analyze', { method: 'POST', body: formData });
        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.error || 'Upload failed');
        }
        const { job_id } = await res.json();
        currentJobId = job_id;
        pollJob(job_id);
    } catch (err) {
        showError(err.message);
    }
}

// ── Poll /status/:job_id until done ───────────────────────────────────────────
function pollJob(jobId) {
    clearInterval(pollTimer);
    pollTimer = setInterval(async () => {
        try {
            const res  = await fetch(`/status/${jobId}`);
            const data = await res.json();

            updateStatus(data.step || 'Processing…');

            if (data.status === 'done') {
                clearInterval(pollTimer);
                lastResult = data.result;
                renderResults(data.result);
            } else if (data.status === 'error') {
                clearInterval(pollTimer);
                showError(data.error || 'Unknown server error');
            }
        } catch (err) {
            clearInterval(pollTimer);
            showError(err.message);
        }
    }, 1500);
}

// ── Render all results from the API response ───────────────────────────────────
function renderResults(d) {
    processingState.classList.add('hidden');
    resultsPanel.classList.remove('hidden');

    // — Verdict
    const verdictEl = document.getElementById('final-verdict');
    verdictEl.innerText = d.verdict;
    if (d.verdict.startsWith('HIGHLY'))       verdictEl.style.color = 'var(--danger)';
    else if (d.verdict.startsWith('POTEN'))   verdictEl.style.color = 'var(--accent)';
    else                                       verdictEl.style.color = 'var(--success)';

    // — Authenticity bar (from API confidence)
    const bar = document.querySelector('.bar-fill');
    bar.style.transition = 'width 1s ease';
    bar.style.width = '0%';
    setTimeout(() => {
        bar.style.width = d.confidence + '%';
        bar.style.background = d.confidence >= 50
            ? 'linear-gradient(90deg, var(--primary), var(--success))'
            : 'linear-gradient(90deg, var(--danger), var(--accent))';
    }, 100);
    document.getElementById('confidence-text').innerText =
        `${d.confidence}% Authenticity Score`;

    // — Forensic Summary
    const summaryEl = document.getElementById('forensic-summary');
    if (summaryEl) summaryEl.innerText = d.forensic_summary || 'Analysis complete.';

    // — Metadata
    const m = d.metadata || {};
    if (document.getElementById('meta-res'))    document.getElementById('meta-res').innerText = m.resolution || '--';
    if (document.getElementById('meta-fps'))    document.getElementById('meta-fps').innerText = m.fps || '--';
    if (document.getElementById('meta-dur'))    document.getElementById('meta-dur').innerText = m.duration || '--';
    if (document.getElementById('meta-format')) document.getElementById('meta-format').innerText = m.codec || (m.type ? 'Audio' : 'N/A');

    // — Audio: AI Voice
    const audioEl  = document.getElementById('audio-score');
    const audioS   = d.audio.score;
    if (audioS === null || audioS === undefined) {
        audioEl.innerText    = d.audio.status;
        audioEl.style.color  = 'var(--text-dim)';
    } else {
        const pct  = Math.round(audioS * 100);
        const isAI = pct > 50;
        audioEl.innerText   = isAI ? `YES — ${pct}% AI probability` : `NO — ${100 - pct}% human probability`;
        audioEl.style.color = isAI ? 'var(--danger)' : 'var(--success)';
    }

    // — Voice Clone (ElevenLabs)
    const cloneEl = document.getElementById('voice-clone');
    if (cloneEl) {
        const cs = d.audio.clone_score;
        if (cs === null || cs === undefined) {
            cloneEl.innerText   = 'ElevenLabs check unavailable';
            cloneEl.style.color = 'var(--text-dim)';
        } else {
            const pct  = Math.round(cs * 100);
            const isAI = pct > 50;
            cloneEl.innerText   = isAI ? `Cloned Voice Likely (${pct}%)` : `Natural Voice (${100-pct}% authentic)`;
            cloneEl.style.color = isAI ? 'var(--danger)' : 'var(--success)';
        }
    }

    // — Voice Style (AssemblyAI diarisation)
    const vsEl = document.getElementById('voice-style');
    if (vsEl) vsEl.innerText = d.audio.voice_style || 'N/A';

    // — Audio detail
    const apEl = document.getElementById('audio-pattern');
    if (apEl) apEl.innerText = d.audio.detail || 'N/A';

    // — Video: AI Visuals (SightEngine)
    const videoEl = document.getElementById('video-score');
    const vs      = d.video.score;
    if (vs === null || vs === undefined) {
        videoEl.innerText   = d.video.status;
        videoEl.style.color = 'var(--text-dim)';
    } else {
        const pct  = Math.round(vs * 100);
        const isAI = pct > 50;
        videoEl.innerText   = isAI ? `YES — ${pct}% AI probability` : `NO — ${100 - pct}% real probability`;
        videoEl.style.color = isAI ? 'var(--danger)' : 'var(--success)';
    }

    const vaEl = document.getElementById('video-artifacts');
    if (vaEl) vaEl.innerText = d.video.detail || 'N/A';

    // — Transcription (AssemblyAI)
    const txEl = document.getElementById('transcript-content');
    if (txEl) txEl.innerText = d.transcription || 'No transcription.';

    // — Sources (Tavily)
    const srcSection = document.getElementById('sources-section');
    const srcList    = document.getElementById('sources-list');
    if (srcList) {
        srcList.innerHTML = '';
        const sources = d.web_sources || [];
        if (sources.length > 0) {
            if (srcSection) srcSection.classList.remove('hidden');
            sources.forEach(s => {
                const link = document.createElement('a');
                link.href = s.url;
                link.target = '_blank';
                link.className = 'source-link';
                link.innerHTML = `<i data-lucide="external-link"></i> ${s.title}`;
                srcList.appendChild(link);
            });
            lucide.createIcons();
        }
    }

    // — Keyframes
    const kfSection = document.getElementById('keyframes-section');
    const kfGrid    = document.getElementById('keyframes-grid');
    if (kfGrid) {
        kfGrid.innerHTML = '';
        const frames = d.video.keyframes || [];
        if (frames.length > 0) {
            if (kfSection) kfSection.classList.remove('hidden');
            frames.forEach(frame => {
                const container = document.createElement('div');
                container.className = 'evidence-item';
                
                const img = document.createElement('img');
                img.src = frame.original;
                img.title = 'Forensic Frame';
                
                const ela = document.createElement('img');
                ela.src = frame.ela;
                ela.title = 'ELA Heatmap';
                ela.className = 'ela-overlay';

                const label = document.createElement('span');
                label.innerText = 'ELA ANALYSIS';
                label.className = 'ela-label';
                
                container.appendChild(img);
                container.appendChild(ela);
                container.appendChild(label);
                kfGrid.appendChild(container);
            });
        } else {
            if (kfSection) kfSection.classList.add('hidden');
        }
    }
    if (window.lucide) lucide.createIcons();
}

// ── Report Download ────────────────────────────────────────────────────────────
document.getElementById('download-report').onclick = () => {
    if (!lastResult) return;
    
    const d = lastResult;
    const report = `
VERITAS FORENSIC ANALYSIS REPORT
================================
Job ID: ${currentJobId}
Date: ${new Date().toLocaleString()}

VERDICT: ${d.verdict}
CONFIDENCE: ${d.confidence}%

FORENSIC SUMMARY:
${d.forensic_summary}

TECHNICAL METADATA:
- Resolution: ${d.metadata.resolution}
- FPS: ${d.metadata.fps}
- Duration: ${d.metadata.duration}
- Codec: ${d.metadata.codec}

AUDIO ANALYSIS:
- AI Probability: ${d.audio.detail}
- Vocal Style: ${d.audio.voice_style}
- Forensic Signature: ${d.audio.clone_score ? (d.audio.clone_score * 100).toFixed(1) + '%' : 'N/A'}

VIDEO ANALYSIS:
- Frame Consistency: ${d.video.detail}
- Analyzed Frames: ${d.video.keyframes.length}

TRANSCRIPTION:
${d.transcription}

WEB CROSS-REFERENCE:
${d.web_sources.map(s => `- ${s.title}: ${s.url}`).join('\n') || 'No web sources found.'}

--------------------------------
Generated by Veritas Forensic Engine
`;

    const blob = new Blob([report], { type: 'text/plain' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `Veritas_Report_${currentJobId}.txt`;
    a.click();
};

// ── Helpers ────────────────────────────────────────────────────────────────────
function updateStatus(text) { statusText.innerText = text; }

function showError(msg) {
    alert(`Analysis failed: ${msg}`);
    resetUI();
}

function resetUI() {
    clearInterval(pollTimer);
    resultsPanel.classList.add('hidden');
    processingState.classList.add('hidden');
    dropZone.classList.remove('hidden');
    fileInput.value = '';
}
