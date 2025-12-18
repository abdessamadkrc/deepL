const API_BASE = ''; // Relative path since we're serving from same origin

// State
let isLoading = false;

// DOM Elements
const elements = {
    chatContainer: document.getElementById('chatContainer'),
    messageInput: document.getElementById('messageInput'),
    sendBtn: document.getElementById('sendBtn'),
    statusArea: document.getElementById('statusArea'),
    ragStatus: document.getElementById('ragStatus'),
    rangeInputs: document.querySelectorAll('input[type="range"]')
};

// Initialization
document.addEventListener('DOMContentLoaded', () => {
    checkHealth();
    setupEventListeners();
});

function setupEventListeners() {
    // Range inputs value display
    elements.rangeInputs.forEach(input => {
        const display = document.getElementById(input.id + 'Value');
        if (display) {
            input.addEventListener('input', (e) => display.textContent = e.target.value);
        }
    });

    // Chat Input
    elements.messageInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    // Auto-resize textarea
    elements.messageInput.addEventListener('input', function () {
        this.style.height = 'auto';
        this.style.height = (this.scrollHeight) + 'px';
        if (this.value === '') this.style.height = '60px';
    });
}

// API Interaction
async function checkHealth() {
    try {
        const response = await fetch(`${API_BASE}/health`);
        const data = await response.json();

        if (data.status === 'healthy') {
            showStatus('Ollama Online', 'success');
        } else {
            showStatus('Ollama Unreachable', 'error');
        }
    } catch (error) {
        showStatus('API Offline', 'error');
    }
}

function showStatus(message, type) {
    elements.statusArea.innerHTML = `
        <div class="status-badge status-${type}">
            ${type === 'success' ? '●' : '⚠'} ${message}
        </div>
    `;
}

// Chat Logic
function appendMessage(role, text) {
    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${role}`;

    msgDiv.innerHTML = `
        <div class="message-label">${role === 'user' ? 'You' : 'Assistant'}</div>
        <div class="message-bubble">${marked.parse(text)}</div>
    `; // Using marked.js for markdown rendering if available, else plain text

    elements.chatContainer.appendChild(msgDiv);
    scrollToBottom();
    return msgDiv.querySelector('.message-bubble');
}

function scrollToBottom() {
    elements.chatContainer.scrollTop = elements.chatContainer.scrollHeight;
}

async function sendMessage() {
    const text = elements.messageInput.value.trim();
    if (!text || isLoading) return;

    // UI Updates
    elements.messageInput.value = '';
    elements.messageInput.style.height = '60px';
    isLoading = true;
    elements.sendBtn.disabled = true;
    elements.sendBtn.innerHTML = '<div class="loader"></div>'; // Add CSS spinner if needed

    appendMessage('user', text);

    // Collect Parameters
    const payload = {
        message: text,
        model: document.getElementById('model').value,
        temperature: parseFloat(document.getElementById('temperature').value),
        max_tokens: parseInt(document.getElementById('maxTokens').value),
        top_k: parseInt(document.getElementById('topK').value),
        top_p: parseFloat(document.getElementById('topP').value),
        use_rag: document.getElementById('useRag').checked,
        rag_top_k: parseInt(document.getElementById('ragTopK').value),
        stream: document.getElementById('streaming').checked
    };

    try {
        if (payload.stream) {
            await handleStreaming(payload);
        } else {
            await handleSync(payload);
        }
    } catch (error) {
        appendMessage('assistant', `**Error:** ${error.message}`);
    } finally {
        isLoading = false;
        elements.sendBtn.disabled = false;
        elements.sendBtn.textContent = 'Send';
    }
}

async function handleSync(payload) {
    const response = await fetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
    });

    if (!response.ok) throw new Error(await response.text());

    const data = await response.json();
    appendMessage('assistant', data.response);
}

async function handleStreaming(payload) {
    // Create placeholder
    const bubble = appendMessage('assistant', '');
    let fullText = '';

    const response = await fetch(`${API_BASE}/chat/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
    });

    if (!response.ok) throw new Error('Stream Error');

    const reader = response.body.getReader();
    const decoder = new TextDecoder();

    while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value);
        fullText += chunk;
        bubble.innerHTML = marked.parse(fullText); // Re-render markdown
        scrollToBottom();
    }
}

// RAG Functions
async function buildRagIndex() {
    const file = document.getElementById('pdfFile').files[0];
    if (!file) {
        alert('Please select a PDF first.');
        return;
    }

    elements.ragStatus.innerHTML = '<span class="status-badge">Uploading...</span>';

    const formData = new FormData();
    formData.append('file', file);

    try {
        // Upload
        const upRes = await fetch(`${API_BASE}/rag/upload`, {
            method: 'POST',
            body: formData
        });
        if (!upRes.ok) throw new Error('Upload failed');

        elements.ragStatus.innerHTML = '<span class="status-badge">Building Index...</span>';

        // Build
        const buildRes = await fetch(`${API_BASE}/rag/build`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                embed_model_name: document.getElementById('embedModel').value,
                chunk_size: parseInt(document.getElementById('chunkSize').value),
                chunk_overlap: parseInt(document.getElementById('chunkOverlap').value)
            })
        });

        if (!buildRes.ok) throw new Error('Index build failed');

        const data = await buildRes.json();
        elements.ragStatus.innerHTML = `<span class="status-badge status-success">Indexed ${data.num_chunks} chunks</span>`;

    } catch (error) {
        elements.ragStatus.innerHTML = `<span class="status-badge status-error">${error.message}</span>`;
    }
}

// Clear History
async function clearConversation() {
    await fetch(`${API_BASE}/history`, { method: 'DELETE' });
    elements.chatContainer.innerHTML = '';
}

// Expose functions for onclick handlers
window.sendMessage = sendMessage;
window.clearConversation = clearConversation;
window.retestOllama = checkHealth;
window.buildRagIndex = buildRagIndex;
