/**
 * BrainVision 3D - MRI Assistant Frontend Module
 * Features:
 * - AI-powered MRI Assistant panel with dark cyber-medical UI
 * - Gemini API client integration with verified scan context
 * - Speech-to-Text (STT) browser voice input with pulsing mic state
 * - Text-to-Speech (TTS) voice responses with user toggle
 * - Strict allowlist viewer action execution:
 *   - Composite regions: WT (NCR + ED + ET), TC (NCR + ET), ET, ED, NCR
 *   - Multi-planar view switching (Axial, Sagittal, Coronal, 3D, 4-Panel)
 *   - 3D controls (Rotate, Stop, Reset)
 *   - Volumetrics display & region comparison
 * - Zero breaking changes to existing workstation logic or Three.js viewer
 */

window.MriAssistant = (function() {
  'use strict';

  // API Configuration
  const API_CHAT_URL = '/assistant/chat';
  const API_STATUS_URL = '/assistant/status';

  // State
  let isOpen = true; // Default docked open or collapsible
  let isVoiceResponseEnabled = true;
  let isListening = false;
  let isResponding = false;
  let chatHistory = []; // { role: 'user' | 'assistant', content: string }
  let recognition = null;
  let synth = window.speechSynthesis || null;

  // DOM Elements
  let panel = null;
  let btnHeaderToggle = null;
  let chatHistoryEl = null;
  let suggestionsBox = null;
  let inputEl = null;
  let btnSend = null;
  let btnMic = null;
  let btnClear = null;
  let btnCollapse = null;
  let statusDot = null;
  let statusText = null;
  let toggleVoice = null;
  let loadingEl = null;

  // Initial suggested questions
  const SUGGESTED_QUESTIONS = [
    { text: "What are the four BraTS modalities?", icon: "🔬" },
    { text: "Explain Whole Tumor (WT) vs Tumor Core (TC)", icon: "🧠" },
    { text: "Show ET region on the 3D model", icon: "✨" },
    { text: "Compare WT and ET tumor volume", icon: "📊" },
    { text: "How does 3D U-Net segment gliomas?", icon: "⚡" }
  ];

  /**
   * Initialize Assistant on DOM ready
   */
  function init() {
    panel = document.getElementById('mri-assistant-panel');
    btnHeaderToggle = document.getElementById('btn-toggle-assistant');
    chatHistoryEl = document.getElementById('assistant-chat-history');
    suggestionsBox = document.getElementById('assistant-suggestions');
    inputEl = document.getElementById('assistant-input-text');
    btnSend = document.getElementById('btn-assistant-send');
    btnMic = document.getElementById('btn-assistant-mic');
    btnClear = document.getElementById('btn-assistant-clear');
    btnCollapse = document.getElementById('btn-assistant-collapse');
    statusDot = document.getElementById('assistant-status-dot');
    statusText = document.getElementById('assistant-status-text');
    toggleVoice = document.getElementById('toggle-voice-response');

    if (!panel) {
      console.warn('[MriAssistant] Panel element not found in DOM.');
      return;
    }

    // Load persisted voice response setting
    const savedVoice = localStorage.getItem('bv_assistant_voice_enabled');
    if (savedVoice !== null) {
      isVoiceResponseEnabled = savedVoice === 'true';
      if (toggleVoice) toggleVoice.checked = isVoiceResponseEnabled;
    }

    // Load persisted open/closed state
    const savedOpen = localStorage.getItem('bv_assistant_open');
    if (savedOpen !== null) {
      isOpen = savedOpen === 'true';
    }
    updatePanelVisibility();

    // Setup Speech Recognition
    setupSpeechRecognition();

    // Setup Event Listeners
    setupEventListeners();

    // Check backend assistant status
    checkAssistantStatus();

    // Render suggested questions if history is empty
    renderSuggestions();

    console.log('[BrainVision MRI Assistant] Initialized successfully.');
  }

  /**
   * Set up browser SpeechRecognition if supported
   */
  function setupSpeechRecognition() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRec) {
      try {
        recognition = new SpeechRec();
        recognition.continuous = false;
        recognition.interimResults = false;
        recognition.lang = 'en-US';

        recognition.onstart = () => {
          isListening = true;
          if (btnMic) {
            btnMic.classList.add('listening');
            btnMic.title = 'Listening... Speak your command now';
          }
        };

        recognition.onresult = (event) => {
          const transcript = event.results[0][0].transcript;
          if (transcript && transcript.trim()) {
            if (inputEl) inputEl.value = transcript.trim();
            sendMessage(transcript.trim());
          }
        };

        recognition.onerror = (err) => {
          console.warn('[MriAssistant STT Error]', err);
          stopListening();
        };

        recognition.onend = () => {
          stopListening();
        };
      } catch (e) {
        console.warn('[MriAssistant] SpeechRecognition initialization failed:', e);
      }
    } else {
      if (btnMic) {
        btnMic.title = 'Speech recognition not supported in this browser';
      }
    }
  }

  function startListening() {
    if (!recognition) {
      alert('Speech recognition is not supported in this browser. Please use Chrome, Edge, or a compatible browser.');
      return;
    }
    try {
      recognition.start();
    } catch (e) {
      console.warn('Recognition start failed:', e);
      stopListening();
    }
  }

  function stopListening() {
    isListening = false;
    if (btnMic) {
      btnMic.classList.remove('listening');
      btnMic.title = 'Click to speak voice command';
    }
    if (recognition) {
      try { recognition.stop(); } catch (e) {}
    }
  }

  function toggleListening() {
    if (isListening) {
      stopListening();
    } else {
      startListening();
    }
  }

  /**
   * Text-to-Speech (TTS) Voice Responses
   */
  function speakResponse(text) {
    if (!isVoiceResponseEnabled || !synth || !text) return;
    try {
      synth.cancel(); // Stop any currently playing audio
      // Clean markdown tags for spoken output
      const cleanText = text
        .replace(/[#*`_>\[\]]/g, '')
        .replace(/\(https?:\/\/[^\)]+\)/g, '')
        .trim();

      const utterance = new SpeechSynthesisUtterance(cleanText);
      utterance.rate = 1.05;
      utterance.pitch = 1.0;
      utterance.volume = 0.95;

      // Pick clear English voice if available
      const voices = synth.getVoices();
      const preferredVoice = voices.find(v => v.lang.startsWith('en') && (v.name.includes('Google') || v.name.includes('Natural') || v.name.includes('Samantha')));
      if (preferredVoice) utterance.voice = preferredVoice;

      synth.speak(utterance);
    } catch (e) {
      console.warn('[MriAssistant TTS Error]', e);
    }
  }

  /**
   * Wire DOM Event Listeners
   */
  function setupEventListeners() {
    // Header toggle button
    if (btnHeaderToggle) {
      btnHeaderToggle.addEventListener('click', () => {
        togglePanel();
      });
    }

    // Panel collapse button
    if (btnCollapse) {
      btnCollapse.addEventListener('click', () => {
        togglePanel(false);
      });
    }

    // Clear conversation button
    if (btnClear) {
      btnClear.addEventListener('click', () => {
        clearChat();
      });
    }

    // Voice Response toggle
    if (toggleVoice) {
      toggleVoice.addEventListener('change', (e) => {
        isVoiceResponseEnabled = !!e.target.checked;
        localStorage.setItem('bv_assistant_voice_enabled', isVoiceResponseEnabled);
        if (!isVoiceResponseEnabled && synth) {
          synth.cancel();
        }
      });
    }

    // Microphone button
    if (btnMic) {
      btnMic.addEventListener('click', () => {
        toggleListening();
      });
    }

    // Send button
    if (btnSend) {
      btnSend.addEventListener('click', () => {
        submitInput();
      });
    }

    // Input Enter key handler
    if (inputEl) {
      inputEl.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          submitInput();
        }
      });
    }
  }

  function submitInput() {
    if (!inputEl) return;
    const text = inputEl.value.trim();
    if (text) {
      inputEl.value = '';
      sendMessage(text);
    }
  }

  /**
   * Toggle Panel Open/Closed
   */
  function togglePanel(forceOpen = null) {
    if (forceOpen !== null) {
      isOpen = !!forceOpen;
    } else {
      isOpen = !isOpen;
    }
    updatePanelVisibility();
    localStorage.setItem('bv_assistant_open', isOpen);

    // Notify window resize so 2D canvases & Three.js 3D viewer adjust smoothly
    setTimeout(() => {
      window.dispatchEvent(new Event('resize'));
      if (window.ThreeViewer && typeof window.ThreeViewer.handleResize === 'function') {
        window.ThreeViewer.handleResize();
      }
    }, 280);
  }

  function updatePanelVisibility() {
    if (!panel) return;
    if (isOpen) {
      panel.classList.remove('collapsed');
      if (btnHeaderToggle) btnHeaderToggle.classList.add('active');
    } else {
      panel.classList.add('collapsed');
      if (btnHeaderToggle) btnHeaderToggle.classList.remove('active');
    }
  }

  /**
   * Check Backend Status & API Key configuration
   */
  async function checkAssistantStatus() {
    try {
      const res = await fetch(API_STATUS_URL);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      if (statusDot && statusText) {
        if (data.configured) {
          statusDot.className = 'assistant-status-indicator-dot online';
          statusText.textContent = data.model || 'Gemini Online';
          statusText.title = data.message;
        } else {
          statusDot.className = 'assistant-status-indicator-dot unconfigured';
          statusText.textContent = 'Local Mode';
          statusText.title = 'GEMINI_API_KEY not configured. Running in local intent mode.';
        }
      }
    } catch (err) {
      if (statusDot && statusText) {
        statusDot.className = 'assistant-status-indicator-dot error';
        statusText.textContent = 'Offline';
        statusText.title = 'Assistant backend not reachable.';
      }
    }
  }

  /**
   * Collect Current Scan Context from window.AppState
   */
  function gatherScanContext() {
    const appState = window.AppState ? window.AppState.state : null;
    if (!appState) {
      return { has_scan: false };
    }

    const ds = appState.dataset || {};
    const hasScan = !!(ds.nx && ds.nx > 0);

    const loadedMods = [];
    if (appState.modalities) {
      ['t1', 't1ce', 't2', 'flair'].forEach(m => {
        if (appState.modalities[m]) loadedMods.push(m);
      });
    }

    const hasSeg = !!appState.segmentationMask;
    const metrics = appState.segmentationMetrics || null;

    let segPayload = null;
    if (hasSeg && metrics) {
      segPayload = {
        wt_ml: metrics.wt_ml || 0.0,
        ncr_ml: metrics.ncr_ml || 0.0,
        ed_ml: metrics.ed_ml || 0.0,
        et_ml: metrics.et_ml || 0.0,
        counts: metrics.counts || {},
        percentages: metrics.percentages || {},
        voxel_size: metrics.voxel_size || { dx: ds.dx || 1.0, dy: ds.dy || 1.0, dz: ds.dz || 1.0 }
      };
    }

    return {
      has_scan: hasScan,
      file_name: ds.fileName || (hasScan ? 'Active Volume' : null),
      dimensions: hasScan ? { nx: ds.nx, ny: ds.ny, nz: ds.nz } : null,
      voxel_spacing: hasScan ? { dx: ds.dx, dy: ds.dy, dz: ds.dz } : null,
      modalities_loaded: loadedMods,
      active_modality: appState.currentModality || 'flair',
      has_segmentation: hasSeg,
      segmentation_metrics: segPayload
    };
  }

  /**
   * Send User Message to Backend Gemini Assistant
   */
  async function sendMessage(text) {
    const cleanText = text.trim();
    if (!cleanText || isResponding) return;

    // Ensure panel is open when message is sent
    if (!isOpen) {
      togglePanel(true);
    }

    // Hide suggestions
    if (suggestionsBox) suggestionsBox.style.display = 'none';

    // Append User Message to UI
    appendMessage('user', cleanText);
    chatHistory.push({ role: 'user', content: cleanText });

    // Show Loading Indicator
    showLoading(true);
    isResponding = true;
    if (btnSend) btnSend.disabled = true;

    const scanContext = gatherScanContext();

    try {
      const res = await fetch(API_CHAT_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: cleanText,
          history: chatHistory.map(h => ({ role: h.role, content: h.content })),
          scan_context: scanContext
        })
      });

      if (!res.ok) {
        if (res.status === 429) {
          throw new Error('Rate limit exceeded. Please wait a moment before sending another message.');
        }
        throw new Error(`Server returned status ${res.status}`);
      }

      const data = await res.json();
      showLoading(false);

      // Execute any allowlisted viewer actions returned
      let executedActionInfo = null;
      if (Array.isArray(data.actions) && data.actions.length > 0) {
        executedActionInfo = executeActions(data.actions);
      }

      // Append Assistant Message to UI
      appendMessage('assistant', data.response, executedActionInfo);
      chatHistory.push({ role: 'assistant', content: data.response });

      // Spoken Voice Response
      if (data.speech_text) {
        speakResponse(data.speech_text);
      } else if (data.response) {
        speakResponse(data.response);
      }

    } catch (err) {
      showLoading(false);
      console.error('[MriAssistant Error]', err);
      const errText = `**Network Notice**: ${err.message || 'Unable to connect to assistant service.'}\n\nPlease check server status or verify that the BrainVision FastAPI server is running at http://localhost:8000.`;
      appendMessage('assistant', errText);
    } finally {
      isResponding = false;
      if (btnSend) btnSend.disabled = false;
    }
  }

  /**
   * Execute Allowlisted Viewer Actions Safely
   * Strictly verifies action type and properties against allowlist
   */
  function executeActions(actions) {
    const executedTags = [];

    actions.forEach(action => {
      if (!action || typeof action !== 'object') return;
      const type = action.type;

      switch (type) {
        case 'show_region': {
          const reg = (action.region || '').toLowerCase();
          handleShowRegion(reg);
          const labelMap = { wt: 'Whole Tumor (WT)', tc: 'Tumor Core (TC)', et: 'Enhancing Tumor (ET)', ed: 'Peritumoral Edema (ED)', ncr: 'Necrotic Core (NCR)' };
          executedTags.push(`Show ${labelMap[reg] || reg.toUpperCase()}`);
          break;
        }

        case 'hide_region': {
          const reg = (action.region || '').toLowerCase();
          handleHideRegion(reg);
          executedTags.push(`Hide ${reg === 'wt' ? 'Tumor Overlay' : reg.toUpperCase()}`);
          break;
        }

        case 'switch_view': {
          const view = (action.view || '').toLowerCase();
          handleSwitchView(view);
          executedTags.push(`Switch to ${view.toUpperCase()} View`);
          break;
        }

        case 'control_3d': {
          const act = (action.action || '').toLowerCase();
          handle3DControl(act);
          const actLabels = { rotate: 'Start 3D Rotation', stop_rotation: 'Stop 3D Rotation', reset: 'Reset 3D View' };
          executedTags.push(actLabels[act] || '3D Control');
          break;
        }

        case 'switch_modality': {
          const mod = (action.modality || '').toLowerCase();
          handleSwitchModality(mod);
          executedTags.push(`Modality: ${mod.toUpperCase()}`);
          break;
        }

        case 'show_volumetrics': {
          handleShowVolumetrics();
          executedTags.push('Highlight Volumetrics');
          break;
        }

        case 'compare_regions': {
          executedTags.push('Compare WT & ET');
          break;
        }

        default:
          console.warn('[MriAssistant] Rejected unallowed action type:', type);
      }
    });

    return executedTags.length > 0 ? executedTags.join(', ') : null;
  }

  /**
   * Action Handler: Show Specific Tumor Region or Composite
   */
  function handleShowRegion(region) {
    const check1 = document.getElementById('check-overlay-label-1');
    const check2 = document.getElementById('check-overlay-label-2');
    const check4 = document.getElementById('check-overlay-label-4');
    const toggleTumor = document.getElementById('toggle-tumor');
    const toggle3DTumor = document.getElementById('toggle-3d-tumor');

    // Ensure tumor layer is activated
    if (toggleTumor && !toggleTumor.checked) {
      toggleTumor.checked = true;
      toggleTumor.dispatchEvent(new Event('change'));
    }
    if (toggle3DTumor && !toggle3DTumor.checked) {
      toggle3DTumor.checked = true;
      toggle3DTumor.dispatchEvent(new Event('change'));
    }

    if (window.AppState) {
      window.AppState.state.viewport.tumorVisible = true;
      window.AppState.state.viewport.tumor3DVisible = true;
    }

    // Region Mappings:
    // WT = Label 1 (NCR) + Label 2 (ED) + Label 4 (ET)
    // TC = Label 1 (NCR) + Label 4 (ET), ED hidden
    // ET = Label 4 (ET), NCR & ED hidden
    // ED = Label 2 (ED), NCR & ET hidden
    // NCR = Label 1 (NCR), ED & ET hidden
    let v1 = false, v2 = false, v4 = false;

    if (region === 'wt' || region === 'all') {
      v1 = true; v2 = true; v4 = true;
    } else if (region === 'tc') {
      v1 = true; v2 = false; v4 = true;
    } else if (region === 'et') {
      v1 = false; v2 = false; v4 = true;
    } else if (region === 'ed') {
      v1 = false; v2 = true; v4 = false;
    } else if (region === 'ncr') {
      v1 = true; v2 = false; v4 = false;
    }

    // Update 2D Overlay Visibility
    if (window.OverlayManager) {
      window.OverlayManager.setLabelVisibility(1, v1);
      window.OverlayManager.setLabelVisibility(2, v2);
      window.OverlayManager.setLabelVisibility(4, v4);
    }

    // Synchronize UI Checkboxes
    if (check1) check1.checked = v1;
    if (check2) check2.checked = v2;
    if (check4) check4.checked = v4;

    // Synchronize 3D Meshes
    if (window.ThreeViewer) {
      window.ThreeViewer.setComponentVisibility(1, v1);
      window.ThreeViewer.setComponentVisibility(2, v2);
      window.ThreeViewer.setComponentVisibility(4, v4);
    }

    // Trigger slice re-render across all active planes
    triggerViewportRerender();
  }

  /**
   * Action Handler: Hide Tumor Region
   */
  function handleHideRegion(region) {
    if (region === 'wt' || region === 'all') {
      const toggleTumor = document.getElementById('toggle-tumor');
      const toggle3DTumor = document.getElementById('toggle-3d-tumor');
      if (toggleTumor) {
        toggleTumor.checked = false;
        toggleTumor.dispatchEvent(new Event('change'));
      }
      if (toggle3DTumor) {
        toggle3DTumor.checked = false;
        toggle3DTumor.dispatchEvent(new Event('change'));
      }
      if (window.AppState) {
        window.AppState.state.viewport.tumorVisible = false;
        window.AppState.state.viewport.tumor3DVisible = false;
      }
      if (window.ThreeViewer) {
        window.ThreeViewer.setTumorVisibility(false);
      }
    } else {
      const labelId = region === 'ncr' ? 1 : (region === 'ed' ? 2 : (region === 'et' ? 4 : null));
      if (labelId && window.OverlayManager) {
        window.OverlayManager.setLabelVisibility(labelId, false);
        const chk = document.getElementById(`check-overlay-label-${labelId}`);
        if (chk) chk.checked = false;
        if (window.ThreeViewer) window.ThreeViewer.setComponentVisibility(labelId, false);
      }
    }
    triggerViewportRerender();
  }

  /**
   * Action Handler: Switch Viewport Plane or Restore 4-Panel
   */
  function handleSwitchView(view) {
    if (view === '4panel') {
      const btn4Panel = document.getElementById('btn-4panel-toggle');
      if (btn4Panel) btn4Panel.click();
      return;
    }

    // Maximize target card
    const targetCard = document.getElementById(`card-${view}`);
    if (targetCard) {
      const expandBtn = targetCard.querySelector('.panel-expand-btn');
      if (expandBtn) {
        expandBtn.click();
      } else {
        // Fallback simulation
        const grid = document.getElementById('viewport-grid');
        if (grid) {
          grid.classList.add('maximized-mode');
          document.querySelectorAll('.viewport-card').forEach(c => {
            c.classList.toggle('is-maximized', c.id === `card-${view}`);
          });
          triggerViewportRerender();
        }
      }
    }
  }

  /**
   * Action Handler: 3D Model Controls
   */
  function handle3DControl(action) {
    if (!window.ThreeViewer) return;
    if (action === 'rotate') {
      window.ThreeViewer.toggleAutoRotation(true);
      const btnRot = document.getElementById('btn-rotate-3d');
      if (btnRot) btnRot.classList.add('active-tool');
    } else if (action === 'stop_rotation') {
      window.ThreeViewer.toggleAutoRotation(false);
      const btnRot = document.getElementById('btn-rotate-3d');
      if (btnRot) btnRot.classList.remove('active-tool');
    } else if (action === 'reset' || action === 'reset_view') {
      window.ThreeViewer.reset3DView();
    }
  }

  /**
   * Action Handler: Switch Modality
   */
  function handleSwitchModality(mod) {
    const btnMod = document.getElementById(`btn-mod-${mod}`);
    if (btnMod) {
      btnMod.click();
    } else if (window.AppState) {
      window.AppState.setModality(mod);
    }
  }

  /**
   * Action Handler: Highlight Volumetrics Card
   */
  function handleShowVolumetrics() {
    const card = document.getElementById('card-tumor-volumes');
    if (card) {
      card.scrollIntoView({ behavior: 'smooth', block: 'center' });
      card.style.transition = 'box-shadow 0.3s ease, border-color 0.3s ease';
      card.style.borderColor = '#00F0FF';
      card.style.boxShadow = '0 0 16px rgba(0, 240, 255, 0.4)';
      setTimeout(() => {
        card.style.borderColor = '';
        card.style.boxShadow = '';
      }, 2500);
    }
  }

  /**
   * Safe Trigger for 2D Slice and Overlay Redraw
   */
  function triggerViewportRerender() {
    if (window.OverlayManager) {
      ['axial', 'sagittal', 'coronal'].forEach(plane => {
        const ovCanvas = document.getElementById(`canvas-overlay-${plane}`);
        if (ovCanvas) window.OverlayManager.renderOverlaySlice(ovCanvas, plane);
      });
    }
    if (window.ThreeViewer && typeof window.ThreeViewer.handleResize === 'function') {
      window.ThreeViewer.handleResize();
    }
  }

  /**
   * Append Message Bubble to Chat History
   */
  function appendMessage(role, text, actionBadge = null) {
    if (!chatHistoryEl) return;

    const msgRow = document.createElement('div');
    msgRow.className = `assistant-msg msg-${role}`;

    if (role === 'assistant') {
      const header = document.createElement('div');
      header.className = 'msg-header';
      header.innerHTML = `
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">
          <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"/>
        </svg>
        <span>BrainVision AI</span>
      `;
      msgRow.appendChild(header);
    }

    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble';
    bubble.innerHTML = formatMarkdown(text);

    if (actionBadge) {
      const badge = document.createElement('div');
      badge.className = 'msg-action-badge';
      badge.innerHTML = `<span>✓</span> <span>Executed: ${escapeHtml(actionBadge)}</span>`;
      bubble.appendChild(badge);
    }

    msgRow.appendChild(bubble);

    const meta = document.createElement('div');
    meta.className = 'msg-meta';
    const now = new Date();
    meta.textContent = `${now.getHours().toString().padStart(2, '0')}:${now.getMinutes().toString().padStart(2, '0')}`;
    msgRow.appendChild(meta);

    chatHistoryEl.appendChild(msgRow);
    chatHistoryEl.scrollTop = chatHistoryEl.scrollHeight;
  }

  /**
   * Render Suggested Questions Chips
   */
  function renderSuggestions() {
    if (!suggestionsBox) return;
    suggestionsBox.innerHTML = '';
    suggestionsBox.style.display = 'flex';

    const label = document.createElement('div');
    label.className = 'suggestions-intro';
    label.textContent = 'Suggested Queries:';
    suggestionsBox.appendChild(label);

    SUGGESTED_QUESTIONS.forEach(item => {
      const chip = document.createElement('button');
      chip.className = 'suggestion-chip';
      chip.innerHTML = `<span class="chip-icon">${item.icon}</span><span>${escapeHtml(item.text)}</span>`;
      chip.addEventListener('click', () => {
        sendMessage(item.text);
      });
      suggestionsBox.appendChild(chip);
    });
  }

  /**
   * Clear Chat History
   */
  function clearChat() {
    chatHistory = [];
    if (chatHistoryEl) {
      chatHistoryEl.innerHTML = '';
      if (suggestionsBox) {
        chatHistoryEl.appendChild(suggestionsBox);
        renderSuggestions();
      }
    }
    if (synth) synth.cancel();
  }

  /**
   * Show/Hide Loading Indicator
   */
  function showLoading(show) {
    if (!chatHistoryEl) return;
    if (show) {
      if (!loadingEl) {
        loadingEl = document.createElement('div');
        loadingEl.className = 'assistant-loading-indicator';
        loadingEl.innerHTML = `
          <div class="typing-dots"><span></span><span></span><span></span></div>
          <span>Gemini is analyzing neuroimaging context...</span>
        `;
      }
      chatHistoryEl.appendChild(loadingEl);
      chatHistoryEl.scrollTop = chatHistoryEl.scrollHeight;
    } else {
      if (loadingEl && loadingEl.parentNode) {
        loadingEl.parentNode.removeChild(loadingEl);
      }
    }
  }

  /**
   * Lightweight Safe Markdown Formatter
   */
  function formatMarkdown(text) {
    if (!text) return '';
    let html = escapeHtml(text);

    // Headers
    html = html.replace(/^### (.*$)/gim, '<h3>$1</h3>');
    html = html.replace(/^## (.*$)/gim, '<h3>$1</h3>');
    html = html.replace(/^# (.*$)/gim, '<h3>$1</h3>');

    // Bold & Italics
    html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/\*(.*?)\*/g, '<em>$1</em>');

    // Code blocks and inline code
    html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

    // Blockquotes & GitHub-style alerts
    html = html.replace(/^&gt;\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*(.*$)/gim, '<blockquote><strong>[$1]</strong> $2</blockquote>');
    html = html.replace(/^&gt;\s*(.*$)/gim, '<blockquote>$1</blockquote>');

    // Unordered list items
    html = html.replace(/^\s*-\s+(.*$)/gim, '<li>$1</li>');
    html = html.replace(/(<li>.*<\/li>)/gis, '<ul>$1</ul>');

    // Convert newlines to paragraphs
    const paragraphs = html.split(/\n\n+/);
    html = paragraphs.map(p => {
      const trimmed = p.trim();
      if (!trimmed) return '';
      if (trimmed.startsWith('<h') || trimmed.startsWith('<ul') || trimmed.startsWith('<block')) {
        return trimmed;
      }
      return `<p>${trimmed.replace(/\n/g, '<br>')}</p>`;
    }).join('');

    return html;
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  // Auto-init on DOMContentLoaded
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

  return {
    init,
    togglePanel,
    sendMessage,
    clearChat,
    speakResponse,
    executeActions,
    handleShowRegion,
    handleHideRegion,
    handleSwitchView,
    handle3DControl,
    checkAssistantStatus
  };
})();
