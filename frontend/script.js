const API_BASE_URL = "/api";
let maxUploadBytes = 20 * 1024 * 1024;
let documents = [];
let selectedDocumentIds = new Set();
let isSending = false;
let isUploading = false;
let activeConversationId = null;
let currentUser = null;
let activeStreamController = null;
let lastUserQuestion = "";
let selectedTheme = "light";
let conversationsCache = [];

const appShell = document.querySelector("#app-shell");
const sidebar = document.querySelector("#sidebar");
const sidebarScrim = document.querySelector("#sidebar-scrim");
const historySearch = document.querySelector("#history-search");
const mobileMenuButton = document.querySelector("#mobile-menu-button");
const themeToggle = document.querySelector("#theme-toggle");
const settingsDialog = document.querySelector("#settings-dialog");
const themeSetting = document.querySelector("#theme-setting");
const newChatButtons = [
  document.querySelector("#new-chat-button"),
  document.querySelector("#top-new-chat-button"),
];
const clearHistoryButton = document.querySelector("#clear-history-button");
const connectionStatus = document.querySelector("#connection-status");
const messagesElement = document.querySelector("#messages");
const welcomeElement = document.querySelector("#welcome");
const conversationScroll = document.querySelector("#conversation-scroll");
const scrollToBottomButton = document.querySelector("#scroll-to-bottom");
const chatForm = document.querySelector("#chat-form");
const fileInput = document.querySelector("#file-input");
const attachButton = document.querySelector("#attach-button");
const attachmentList = document.querySelector("#attachment-list");
const uploadQueue = document.querySelector("#upload-queue");
const messageInput = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const statusMessage = document.querySelector("#status-message");

function showStatus(message, isError = false) {
  statusMessage.textContent = message;
  statusMessage.classList.toggle("error", isError);
}

function setTheme(theme, persist = true) {
  selectedTheme = theme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = selectedTheme;
  const isDark = selectedTheme === "dark";
  if (themeToggle) {
    const label = `Switch to ${isDark ? "light" : "dark"} theme`;
    themeToggle.setAttribute("aria-label", label);
    themeToggle.title = label;
    themeToggle.textContent = isDark ? "☼" : "◐";
  }
  if (themeSetting) themeSetting.checked = isDark;
  if (persist) {
    try {
      localStorage.setItem("paperwise-theme", selectedTheme);
    } catch {
      showStatus("The theme changed, but this browser could not save the preference.", true);
    }
  }
}

function initializeTheme() {
  let savedTheme = null;
  try {
    savedTheme = localStorage.getItem("paperwise-theme");
  } catch {
    savedTheme = null;
  }
  const prefersDark = window.matchMedia?.("(prefers-color-scheme: dark)").matches;
  setTheme(savedTheme || (prefersDark ? "dark" : "light"), false);
}

function formatTime(value = new Date()) {
  const date = value instanceof Date ? value : new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "";
  }
  return new Intl.DateTimeFormat(undefined, {
    hour: "numeric",
    minute: "2-digit",
  }).format(date);
}

async function apiRequest(path, options = {}) {
  const headers = new Headers(options.headers || {});
  const method = (options.method || "GET").toUpperCase();
  if (!["GET", "HEAD", "OPTIONS"].includes(method)) {
    addCsrfHeader(headers);
  }
  const response = await fetch(`${API_BASE_URL}${path}`, {
    credentials: "include",
    ...options,
    headers,
  });
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error("The backend returned an unreadable response.");
  }
  if (!response.ok) {
    throw new Error(data.detail || "The request could not be completed.");
  }
  return data;
}

function addCsrfHeader(headers) {
  const csrfPrefix = "paperwise_csrf=";
  const csrfCookie = document.cookie
    .split("; ")
    .find((cookie) => cookie.startsWith(csrfPrefix));
  if (csrfCookie) {
    headers.set(
      "X-CSRF-Token",
      decodeURIComponent(csrfCookie.slice(csrfPrefix.length)),
    );
  }
  return headers;
}

function updateSendButton() {
  sendButton.disabled =
    isSending || isUploading || messageInput.value.trim().length === 0;
  attachButton.disabled = isSending || isUploading;
  for (const button of newChatButtons) {
    button.disabled = isSending || isUploading;
  }
  clearHistoryButton.disabled = isSending || isUploading;
}

function renderMarkdown(text) {
  const escapeHtml = (value) =>
    value
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  const highlightCode = (code, language) => {
    const name = language.toLowerCase();
    const keywords = {
      javascript: "async await break case catch class const continue debugger default delete do else export extends false finally for from function if import in instanceof let new null of return static super switch this throw true try typeof undefined var void while",
      js: "async await break case catch class const continue debugger default delete do else export extends false finally for from function if import in instanceof let new null of return static super switch this throw true try typeof undefined var void while",
      typescript: "any async await boolean break case catch class const continue debugger default delete do else export extends false finally for from function if import in instanceof interface let new null number of private protected public readonly return static string super switch this throw true try type typeof undefined unknown var void while",
      ts: "any async await boolean break case catch class const continue debugger default delete do else export extends false finally for from function if import in instanceof interface let new null number of private protected public readonly return static string super switch this throw true try type typeof undefined unknown var void while",
      python: "and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield",
      py: "and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield",
      json: "false null true",
      bash: "case do done elif else esac fi for function if in local select then time until while",
      sh: "case do done elif else esac fi for function if in local select then time until while",
    };
    const isHashComment = ["python", "py", "bash", "sh", "yaml", "yml"].includes(name);
    const commentPattern = isHashComment ? "#[^\\n]*" : "//[^\\n]*|/\\*[\\s\\S]*?\\*/";
    const tokenPattern = new RegExp(
      `${commentPattern}|"(?:\\\\.|[^"\\\\])*"|'(?:\\\\.|[^'\\\\])*'|\`(?:\\\\.|[^\`\\\\])*\`|\\b\\d+(?:\\.\\d+)?\\b|\\b(?:${(keywords[name] || "").split(" ").filter(Boolean).join("|") || "(?!)"})\\b`,
      "g",
    );
    let cursor = 0;
    const highlighted = code.replace(tokenPattern, (token, offset) => {
      const preceding = escapeHtml(code.slice(cursor, offset));
      cursor = offset + token.length;
      let tokenType = "plain";
      if (token.startsWith("//") || token.startsWith("/*") || token.startsWith("#")) {
        tokenType = "comment";
      } else if (/^["'`]/.test(token)) {
        tokenType = "string";
      } else if (/^\d/.test(token)) {
        tokenType = "number";
      } else {
        tokenType = "keyword";
      }
      return `${preceding}<span class="code-${tokenType}">${escapeHtml(token)}</span>`;
    });
    return highlighted + escapeHtml(code.slice(cursor));
  };
  const renderInline = (value) => {
    const protectedHtml = [];
    const protect = (html) => {
      const marker = `\u0000${protectedHtml.length}\u0000`;
      protectedHtml.push(html);
      return marker;
    };
    let prepared = value.replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/gi,
      (_match, label, url) =>
        protect(
          `<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(label)}</a>`,
        ),
    );
    const codeSpans = [];
    prepared = prepared.replace(/`([^`]+)`/g, (_match, code) => {
      const marker = `\u0001${codeSpans.length}\u0001`;
      codeSpans.push(`<code>${escapeHtml(code)}</code>`);
      return marker;
    });
    prepared = escapeHtml(prepared)
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/~~([^~]+)~~/g, "<del>$1</del>")
      .replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>")
      .replace(/\u0001(\d+)\u0001/g, (_match, index) => codeSpans[Number(index)])
      .replace(/\u0000(\d+)\u0000/g, (_match, index) => protectedHtml[Number(index)]);
    return prepared;
  };
  const lines = String(text).replace(/\r\n?/g, "\n").split("\n");
  const output = [];
  let index = 0;
  const isTableSeparator = (line) =>
    /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line);
  const tableCells = (line) =>
    line.trim().replace(/^\||\|$/g, "").split("|").map((cell) => cell.trim());

  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) {
      index += 1;
      continue;
    }

    const fence = line.match(/^\s*```([\w+-]*)\s*$/);
    if (fence) {
      const codeLines = [];
      index += 1;
      while (index < lines.length && !/^\s*```\s*$/.test(lines[index])) {
        codeLines.push(lines[index]);
        index += 1;
      }
      if (index < lines.length) index += 1;
      const language = (fence[1] || "").toLowerCase().replace(/[^\w+-]/g, "");
      output.push(
        `<pre><code class="language-${language}">${highlightCode(codeLines.join("\n"), language)}</code></pre>`,
      );
      continue;
    }

    const heading = line.match(/^\s*(#{1,6})\s+(.+)$/);
    if (heading) {
      const level = heading[1].length;
      output.push(`<h${level}>${renderInline(heading[2])}</h${level}>`);
      index += 1;
      continue;
    }

    if (index + 1 < lines.length && line.includes("|") && isTableSeparator(lines[index + 1])) {
      const headers = tableCells(line);
      const rows = [];
      index += 2;
      while (index < lines.length && lines[index].includes("|") && lines[index].trim()) {
        rows.push(tableCells(lines[index]));
        index += 1;
      }
      output.push(
        `<div class="markdown-table-wrap"><table><thead><tr>${headers.map((cell) => `<th>${renderInline(cell)}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr>${headers.map((_header, cellIndex) => `<td>${renderInline(row[cellIndex] || "")}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`,
      );
      continue;
    }

    if (/^\s*>\s?/.test(line)) {
      const quote = [];
      while (index < lines.length && /^\s*>\s?/.test(lines[index])) {
        quote.push(lines[index].replace(/^\s*>\s?/, ""));
        index += 1;
      }
      output.push(`<blockquote>${quote.map(renderInline).join("<br>")}</blockquote>`);
      continue;
    }

    const listMatch = line.match(/^\s*(?:[-*+]|\d+\.)\s+/);
    if (listMatch) {
      const ordered = /^\s*\d+\./.test(line);
      const listItems = [];
      while (index < lines.length && /^\s*(?:[-*+]|\d+\.)\s+/.test(lines[index])) {
        listItems.push(lines[index].replace(/^\s*(?:[-*+]|\d+\.)\s+/, ""));
        index += 1;
      }
      const tag = ordered ? "ol" : "ul";
      output.push(`<${tag}>${listItems.map((item) => `<li>${renderInline(item)}</li>`).join("")}</${tag}>`);
      continue;
    }

    if (/^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
      output.push("<hr>");
      index += 1;
      continue;
    }

    const paragraph = [line];
    index += 1;
    while (
      index < lines.length &&
      lines[index].trim() &&
      !/^\s*(?:```|#{1,6}\s|>\s?|[-*+]\s|\d+\.\s)/.test(lines[index]) &&
      !(lines[index].includes("|") && index + 1 < lines.length && isTableSeparator(lines[index + 1]))
    ) {
      paragraph.push(lines[index]);
      index += 1;
    }
    output.push(`<p>${paragraph.map(renderInline).join("<br>")}</p>`);
  }
  return output.join("");
}

function appendSources(content, sources) {
  if (!Array.isArray(sources) || sources.length === 0) {
    return;
  }

  const sourceList = document.createElement("div");
  sourceList.className = "source-list";
  for (const source of sources) {
    const citation = document.createElement("span");
    citation.className = "source-chip";
    citation.textContent = `${source.filename} · ${source.location || `page ${source.page_number}`}`;
    sourceList.append(citation);
  }
  content.append(sourceList);
}

function appendMessage(text, sender, options = {}) {
  const article = document.createElement("article");
  article.className = `message-row ${sender}`;

  const avatar = document.createElement("span");
  avatar.className = `message-avatar ${sender}-avatar`;
  avatar.textContent = sender === "user" ? "Y" : "P";
  avatar.setAttribute("aria-hidden", "true");

  const content = document.createElement("div");
  content.className = "message-content";

  const header = document.createElement("div");
  header.className = "message-heading";

  const name = document.createElement("strong");
  name.textContent = sender === "user" ? "You" : "Paperwise";
  const time = document.createElement("time");
  time.textContent = formatTime(options.timestamp);
  header.append(name, time);

  const body = document.createElement("div");
  body.className = "message-bubble";
  body.innerHTML = text ? renderMarkdown(text) : "";
  content.append(header, body);

  if (options.typing) {
    article.classList.add("typing-row");
    body.classList.add("typing-bubble");
    body.replaceChildren();
    const label = document.createElement("span");
    label.textContent = selectedDocumentIds.size
      ? "Reading selected files"
      : "Preparing a helpful answer";
    const dots = document.createElement("span");
    dots.className = "typing-dots";
    dots.setAttribute("aria-hidden", "true");
    dots.textContent = "•••";
    body.append(label, dots);
  }

  if (options.error) {
    body.classList.add("message-error");
  }

  appendSources(content, options.sources);

  if (sender === "assistant" && text && !options.typing) {
    const actions = document.createElement("div");
    actions.className = "message-actions";
    const copyButton = document.createElement("button");
    copyButton.type = "button";
    copyButton.textContent = "Copy";
    copyButton.addEventListener("click", async () => {
      await navigator.clipboard.writeText(text);
      copyButton.textContent = "Copied";
      window.setTimeout(() => { copyButton.textContent = "Copy"; }, 1200);
    });
    const regenerateButton = document.createElement("button");
    regenerateButton.type = "button";
    regenerateButton.textContent = "Regenerate";
    regenerateButton.addEventListener("click", () => {
      if (lastUserQuestion) void sendMessage(lastUserQuestion);
    });
    actions.append(copyButton, regenerateButton);
    content.append(actions);
  }

  if (sender === "user" && text && !options.typing) {
    const actions = document.createElement("div");
    actions.className = "message-actions";
    const editButton = document.createElement("button");
    editButton.type = "button";
    editButton.textContent = "Edit";
    editButton.addEventListener("click", () => {
      messageInput.value = text;
      messageInput.style.height = "auto";
      messageInput.style.height = `${Math.min(messageInput.scrollHeight, 160)}px`;
      showStatus("Edit your message, then send it again.");
      updateSendButton();
      messageInput.focus();
    });
    actions.append(editButton);
    content.append(actions);
  }

  if (sender === "user") {
    article.append(content, avatar);
  } else {
    article.append(avatar, content);
  }
  messagesElement.append(article);
  if (isNearBottom()) scrollToBottom(false);
  updateScrollToBottomButton();
  welcomeElement.hidden = messagesElement.children.length > 0;
  return article;
}

function isNearBottom() {
  return (
    conversationScroll.scrollHeight -
      conversationScroll.scrollTop -
      conversationScroll.clientHeight <
    140
  );
}

function scrollToBottom(smooth = true) {
  conversationScroll.scrollTo({
    top: conversationScroll.scrollHeight,
    behavior: smooth ? "smooth" : "auto",
  });
  updateScrollToBottomButton();
}

function updateScrollToBottomButton() {
  if (scrollToBottomButton) {
    scrollToBottomButton.hidden = isNearBottom();
  }
}

function renderSelectedAttachments() {
  attachmentList.replaceChildren();
  for (const pdfDocument of documents) {
    if (!selectedDocumentIds.has(pdfDocument.document_id)) {
      continue;
    }

    const chip = document.createElement("span");
    chip.className = "attachment-chip";
    const type = document.createElement("span");
    type.className = "attachment-kind";
    const typeLabels = {
      csv: "CSV",
      docx: "DOCX",
      image: "IMG",
      markdown: "MD",
      pdf: "PDF",
      text: "TXT",
    };
    type.textContent = typeLabels[pdfDocument.file_type || "pdf"] || "FILE";
    const name = document.createElement("span");
    name.className = "attachment-name";
    name.textContent = pdfDocument.filename;
    const removeButton = document.createElement("button");
    removeButton.className = "attachment-remove";
    removeButton.type = "button";
    removeButton.setAttribute(
      "aria-label",
      `Remove ${pdfDocument.filename} from this chat`,
    );
    removeButton.textContent = "×";
    removeButton.addEventListener("click", () => {
      selectedDocumentIds.delete(pdfDocument.document_id);
      renderSelectedAttachments();
    });
    chip.append(type, name, removeButton);
    attachmentList.append(chip);
  }
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) {
    return "";
  }
  return bytes < 1024 * 1024
    ? `${Math.max(1, Math.round(bytes / 1024))} KB`
    : `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

async function loadHealth() {
  try {
    const result = await apiRequest("/health");
    if (Number.isInteger(result.max_upload_size_bytes)) {
      maxUploadBytes = result.max_upload_size_bytes;
    } else if (Number.isInteger(result.max_pdf_size_bytes)) {
      maxUploadBytes = result.max_pdf_size_bytes;
    }
    connectionStatus.innerHTML = '<span class="status-dot"></span> Ready to help';
    connectionStatus.classList.add("online");
  } catch (error) {
    connectionStatus.innerHTML =
      '<span class="status-dot"></span> Backend unavailable';
    connectionStatus.classList.remove("online");
    showStatus(`Could not connect to the backend: ${error.message}`, true);
  }
}

async function loadDocuments() {
  try {
    const result = await apiRequest("/documents");
    documents = result.documents;
    const readyIds = new Set(
      documents
        .filter((pdfDocument) => pdfDocument.status === "ready")
        .map((pdfDocument) => pdfDocument.document_id),
    );
    selectedDocumentIds = new Set(
      [...selectedDocumentIds].filter((id) => readyIds.has(id)),
    );
    renderSelectedAttachments();
  } catch (error) {
    documents = [];
    renderSelectedAttachments();
    showStatus(`Saved files could not be loaded: ${error.message}`, true);
  }
}

function renderHistory(conversations) {
  conversationsCache = conversations;
  const historyList = document.querySelector("#history-list");
  if (!historyList) return;
  historyList.replaceChildren();
  const query = historySearch?.value.trim().toLowerCase() || "";
  const visibleConversations = conversationsCache.filter((conversation) =>
    conversation.title.toLowerCase().includes(query),
  );
  if (!visibleConversations.length) {
    const empty = document.createElement("p");
    empty.className = "sidebar-empty";
    empty.textContent = query ? "No chats match your search." : "No conversations yet.";
    historyList.append(empty);
    return;
  }
  for (const conversation of visibleConversations) {
    const item = document.createElement("div");
    item.className = "history-item";
    if (conversation.conversation_id === activeConversationId) item.classList.add("active");

    const openButton = document.createElement("button");
    openButton.type = "button";
    openButton.textContent = conversation.title;
    openButton.title = conversation.title;
    openButton.addEventListener("click", () => openConversation(conversation.conversation_id));

    const actions = document.createElement("div");
    actions.className = "history-actions";
    const renameButton = document.createElement("button");
    renameButton.type = "button";
    renameButton.textContent = "✎";
    renameButton.title = "Rename conversation";
    renameButton.addEventListener("click", () => renameConversation(conversation));
    const deleteButton = document.createElement("button");
    deleteButton.type = "button";
    deleteButton.textContent = "×";
    deleteButton.title = "Delete conversation";
    deleteButton.addEventListener("click", () => deleteConversation(conversation));
    actions.append(renameButton, deleteButton);
    item.append(openButton, actions);
    historyList.append(item);
  }
}

async function openConversation(conversationId) {
  try {
    const result = await apiRequest(`/conversations/${conversationId}`);
    activeConversationId = conversationId;
    const referencedDocumentIds = result.messages.flatMap((message) => [
      ...(message.document_ids || []),
      ...(message.sources || []).map((source) => source.document_id),
    ]);
    const readyDocumentIds = new Set(
      documents
        .filter((item) => item.status === "ready")
        .map((item) => item.document_id),
    );
    selectedDocumentIds = new Set(
      referencedDocumentIds.filter((id) => readyDocumentIds.has(id)),
    );
    renderSelectedAttachments();
    messagesElement.replaceChildren();
    welcomeElement.hidden = true;
    const lastUserMessage = [...result.messages]
      .reverse()
      .find((message) => message.role === "user");
    lastUserQuestion = lastUserMessage?.content || "";
    for (const message of result.messages) {
      appendMessage(message.content, message.role === "assistant" ? "assistant" : "user", {
        timestamp: message.created_at,
        sources: message.sources,
      });
    }
    await loadHistory();
  } catch (error) {
    showStatus(`Could not open the conversation: ${error.message}`, true);
  }
}

async function renameConversation(conversation) {
  const title = window.prompt("Rename conversation", conversation.title);
  if (!title || !title.trim()) return;
  try {
    await apiRequest(`/conversations/${conversation.conversation_id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: title.trim() }),
    });
    await loadHistory();
  } catch (error) {
    showStatus(`Could not rename the conversation: ${error.message}`, true);
  }
}

async function deleteConversation(conversation) {
  if (!window.confirm(`Delete "${conversation.title}"?`)) return;
  try {
    await apiRequest(`/conversations/${conversation.conversation_id}`, { method: "DELETE" });
    if (activeConversationId === conversation.conversation_id) startNewChat();
    await loadHistory();
  } catch (error) {
    showStatus(`Could not delete the conversation: ${error.message}`, true);
  }
}

async function ensureAuthenticated() {
  try {
    const result = await apiRequest("/auth/me");
    currentUser = result;
    const profileName = document.querySelector("#profile-name");
    const profileEmail = document.querySelector("#profile-email");
    const profileAvatar = document.querySelector("#profile-avatar");
    if (profileName) profileName.textContent = result.name;
    if (profileEmail) profileEmail.textContent = result.email;
    if (profileAvatar) profileAvatar.textContent = result.name.charAt(0).toUpperCase();
    return true;
  } catch (error) {
    window.location.href = "/login.html";
    return false;
  }
}

async function loadHistory() {
  try {
    const result = await apiRequest("/conversations");
    renderHistory(result.conversations);
  } catch (error) {
    showStatus(`Chat history could not be loaded: ${error.message}`, true);
  }
}

function uploadFile(file) {
  return new Promise((resolve) => {
    const item = document.createElement("div");
    item.className = "upload-item";
    const filename = document.createElement("strong");
    filename.textContent = file.name;
    const state = document.createElement("small");
    state.textContent = "Uploading…";
    const progress = document.createElement("progress");
    progress.className = "upload-progress";
    progress.max = 100;
    progress.value = 0;
    item.append(filename, state, progress);
    uploadQueue.prepend(item);

    const fail = (message) => {
      item.classList.add("error");
      state.textContent = message;
      progress.remove();
      resolve(false);
    };

    const extension = file.name.toLowerCase().split(".").pop();
    const supportedExtensions = new Set([
      "bmp",
      "csv",
      "docx",
      "jpeg",
      "jpg",
      "md",
      "pdf",
      "png",
      "tif",
      "tiff",
      "txt",
      "webp",
    ]);
    if (!extension || !supportedExtensions.has(extension)) {
      fail("Choose a PDF, TXT, Markdown, CSV, DOCX, or supported image file.");
      return;
    }
    if (file.size > maxUploadBytes) {
      fail(`Files must be ${formatBytes(maxUploadBytes)} or smaller.`);
      return;
    }

    const request = new XMLHttpRequest();
    request.open("POST", `${API_BASE_URL}/documents/stream`);
    request.withCredentials = true;
    const csrfHeaders = addCsrfHeader(new Headers());
    const csrfToken = csrfHeaders.get("X-CSRF-Token");
    if (csrfToken) {
      request.setRequestHeader("X-CSRF-Token", csrfToken);
    }
    request.timeout = 5 * 60 * 1000;
    let responseOffset = 0;
    let responseBuffer = "";
    let uploadedDocument = null;
    let processingError = "";

    const handleServerEvent = (eventText) => {
      const dataLine = eventText
        .split(/\r?\n/)
        .find((line) => line.startsWith("data:"));
      if (!dataLine) {
        return;
      }

      let event;
      try {
        event = JSON.parse(dataLine.slice(5).trim());
      } catch {
        processingError = "The server returned an unreadable processing update.";
        return;
      }

      if (event.type === "stage" && typeof event.message === "string") {
        state.textContent = event.message;
        if (event.message.startsWith("Extracting text")) {
          progress.value = Math.max(progress.value, 86);
        } else if (event.message.startsWith("Processing scanned pages")) {
          progress.value = Math.max(progress.value, 90);
        } else if (event.message === "Analyzing images...") {
          progress.value = Math.max(progress.value, 92);
        } else if (event.message.startsWith("Preparing visual")) {
          progress.value = Math.max(progress.value, 92);
        } else if (event.message.startsWith("Analyzing image")) {
          progress.value = Math.max(progress.value, 95);
        } else if (event.message.startsWith("Preparing document context")) {
          progress.value = Math.max(progress.value, 97);
        } else if (event.message.startsWith("Preparing searchable")) {
          progress.value = Math.max(progress.value, 97);
        } else if (event.message.startsWith("Creating searchable")) {
          progress.value = Math.max(progress.value, 98);
        } else if (event.message === "Ready") {
          progress.value = 100;
        } else {
          progress.value = Math.max(progress.value, 85);
        }
      } else if (event.type === "error") {
        processingError = event.message || "The file could not be processed.";
      } else if (event.type === "done") {
        uploadedDocument = event.document;
      }
    };

    const readServerEvents = () => {
      const nextText = request.responseText.slice(responseOffset);
      responseOffset = request.responseText.length;
      responseBuffer += nextText;
      const blocks = responseBuffer.split(/\r?\n\r?\n/);
      responseBuffer = blocks.pop() || "";
      for (const block of blocks) {
        handleServerEvent(block);
      }
    };

    request.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable) {
        progress.value = Math.min(85, Math.round((event.loaded / event.total) * 85));
        if (event.loaded >= event.total) {
          state.textContent = "Upload complete; preparing file processing…";
        }
      }
    });

    request.addEventListener("progress", readServerEvents);
    request.addEventListener("load", () => {
      if (request.status < 200 || request.status >= 300) {
        let errorMessage = "The file could not be processed.";
        try {
          errorMessage = JSON.parse(request.responseText).detail || errorMessage;
        } catch {
          errorMessage = "The server returned an unreadable error.";
        }
        fail(errorMessage);
        return;
      }

      readServerEvents();
      if (responseBuffer.trim()) {
        handleServerEvent(responseBuffer);
        responseBuffer = "";
      }
      if (processingError) {
        fail(processingError);
        return;
      }
      if (
        !uploadedDocument?.document_id ||
        !uploadedDocument.filename ||
        uploadedDocument.status !== "ready"
      ) {
        fail("The server did not confirm that file processing finished.");
        return;
      }

      progress.value = 100;
      state.textContent = uploadedDocument.processing_warnings?.length
        ? `Ready with warnings: ${uploadedDocument.processing_warnings.join(" ")}`
        : "Document ready!";
      documents = [
        uploadedDocument,
        ...documents.filter(
          (pdfDocument) => pdfDocument.document_id !== uploadedDocument.document_id,
        ),
      ];
      selectedDocumentIds.add(uploadedDocument.document_id);
      renderSelectedAttachments();
      resolve(true);
      window.setTimeout(() => item.remove(), 6000);
    });

    request.addEventListener("error", () => fail("Could not reach the backend."));
    request.addEventListener("timeout", () => fail("File processing took too long."));
    request.addEventListener("abort", () => fail("File upload was cancelled."));

    const formData = new FormData();
    formData.append("file", file);
    request.send(formData);
  });
}

async function uploadSelectedFiles(files) {
  if (isUploading || files.length === 0) {
    return;
  }
  if (selectedDocumentIds.size + files.length > 20) {
    showStatus("A chat can include at most 20 attached files.", true);
    return;
  }

  isUploading = true;
  updateSendButton();
  try {
    for (const file of files) {
      await uploadFile(file);
    }
  } finally {
    isUploading = false;
    fileInput.value = "";
    updateSendButton();
  }
}

async function streamChatAnswer(message, typingMessage) {
  activeStreamController = new AbortController();
  const response = await fetch(`${API_BASE_URL}/chat/stream`, {
    method: "POST",
    credentials: "include",
    signal: activeStreamController.signal,
    headers: addCsrfHeader(new Headers({ "Content-Type": "application/json" })),
    body: JSON.stringify({
      message,
      document_ids: [...selectedDocumentIds],
      conversation_id: activeConversationId,
    }),
  });
  typingMessage.remove();

  if (!response.ok) {
    let detail = "The request could not be completed.";
    try {
      detail = (await response.json()).detail || detail;
    } catch {
      detail = "The backend returned an unreadable error.";
    }
    throw new Error(detail);
  }
  if (!response.body) {
    throw new Error("The browser could not read the streamed response.");
  }

  const assistantRow = appendMessage("", "assistant");
  const content = assistantRow.querySelector(".message-content");
  const bubble = assistantRow.querySelector(".message-bubble");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let completed = false;

  function handleEvent(block) {
    const data = block
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");
    if (!data) {
      return;
    }

    const event = JSON.parse(data);
    if (event.type === "delta") {
      const shouldScroll = isNearBottom();
      bubble.textContent += event.content;
      if (shouldScroll) scrollToBottom(false);
      updateScrollToBottomButton();
      return;
    }
    if (event.type === "error") {
      throw new Error(event.message || "The answer stream failed.");
    }
    if (event.type === "done") {
      assistantRow.querySelector("time").textContent = formatTime(event.timestamp);
      appendSources(content, event.sources);
      bubble.innerHTML = renderMarkdown(bubble.textContent);
      const actions = document.createElement("div");
      actions.className = "message-actions";
      const copyButton = document.createElement("button");
      copyButton.type = "button";
      copyButton.textContent = "Copy";
      copyButton.addEventListener("click", async () => {
        await navigator.clipboard.writeText(bubble.textContent);
        copyButton.textContent = "Copied";
      });
      const regenerateButton = document.createElement("button");
      regenerateButton.type = "button";
      regenerateButton.textContent = "Regenerate";
      regenerateButton.addEventListener("click", () => {
        if (lastUserQuestion) void sendMessage(lastUserQuestion);
      });
      actions.append(copyButton, regenerateButton);
      content.append(actions);
      if (event.conversation_id) {
        activeConversationId = event.conversation_id;
      }
      completed = true;
    }
  }

  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      let boundary = buffer.indexOf("\n\n");
      while (boundary !== -1) {
        handleEvent(buffer.slice(0, boundary).replace(/\r/g, ""));
        buffer = buffer.slice(boundary + 2);
        boundary = buffer.indexOf("\n\n");
      }
      if (done) {
        if (buffer.trim()) {
          handleEvent(buffer.replace(/\r/g, ""));
        }
        break;
      }
    }
  } catch (error) {
    if (error.name === "AbortError" && bubble.textContent) {
      bubble.innerHTML = renderMarkdown(bubble.textContent);
    } else {
      assistantRow.remove();
    }
    throw error;
  }

  if (!completed) {
    assistantRow.remove();
    throw new Error("The answer stream ended before it was complete.");
  }
}

async function sendMessage(question) {
  const message = question.trim();
  if (!message || isSending || isUploading) {
    return;
  }
  lastUserQuestion = message;

  showStatus("");
  appendMessage(message, "user");
  messageInput.value = "";
  messageInput.style.height = "auto";
  isSending = true;
  updateSendButton();
  const stopButton = document.querySelector("#stop-button");
  if (stopButton) stopButton.hidden = false;
  const typingMessage = appendMessage("", "assistant", { typing: true });

  try {
    await streamChatAnswer(message, typingMessage);
  } catch (error) {
    typingMessage.remove();
    if (error.name === "AbortError") {
      showStatus("Generation stopped.");
    } else {
      appendMessage(`Sorry, ${error.message}`, "assistant", { error: true });
    }
  } finally {
    isSending = false;
    activeStreamController = null;
    if (stopButton) stopButton.hidden = true;
    updateSendButton();
    messageInput.focus();
  }
}

function startNewChat() {
  activeConversationId = null;
  selectedDocumentIds.clear();
  renderSelectedAttachments();
  messagesElement.replaceChildren();
  welcomeElement.hidden = false;
  showStatus("");
  messageInput.value = "";
  messageInput.focus();
}

async function clearHistory() {
  if (isSending || isUploading) {
    return;
  }

  if (!window.confirm("Clear all saved chat history? This cannot be undone.")) {
    return;
  }

  showStatus("");
  clearHistoryButton.disabled = true;
  try {
    await apiRequest("/conversations", { method: "DELETE" });
    messagesElement.replaceChildren();
    welcomeElement.hidden = false;
    showStatus("Chat history cleared.");
  } catch (error) {
    showStatus(`Could not clear chat history: ${error.message}`, true);
  } finally {
    updateSendButton();
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  void sendMessage(messageInput.value);
});

messageInput.addEventListener("input", () => {
  messageInput.style.height = "auto";
  messageInput.style.height = `${Math.min(messageInput.scrollHeight, 160)}px`;
  updateSendButton();
});

messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    if (!sendButton.disabled) {
      void sendMessage(messageInput.value);
    }
  }
});

attachButton.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  void uploadSelectedFiles([...fileInput.files]);
});

for (const button of newChatButtons) {
  button.addEventListener("click", startNewChat);
}
clearHistoryButton.addEventListener("click", () => void clearHistory());

for (const button of document.querySelectorAll("[data-prompt]")) {
  button.addEventListener("click", () => {
    messageInput.value = button.dataset.prompt || "";
    messageInput.style.height = "auto";
    messageInput.style.height = `${Math.min(messageInput.scrollHeight, 160)}px`;
    updateSendButton();
    messageInput.focus();
  });
}

themeToggle?.addEventListener("click", () => {
  setTheme(selectedTheme === "dark" ? "light" : "dark");
});
themeSetting?.addEventListener("change", () => {
  setTheme(themeSetting.checked ? "dark" : "light");
});
document.querySelector("#settings-button")?.addEventListener("click", () => {
  if (settingsDialog?.showModal) settingsDialog.showModal();
});

mobileMenuButton.addEventListener("click", () => {
  const isOpen = appShell.classList.toggle("sidebar-open");
  mobileMenuButton.setAttribute("aria-expanded", String(isOpen));
});
sidebarScrim.addEventListener("click", () => {
  appShell.classList.remove("sidebar-open");
  mobileMenuButton.setAttribute("aria-expanded", "false");
});
sidebar.addEventListener("click", (event) => {
  if (event.target.closest("a")) {
    appShell.classList.remove("sidebar-open");
    mobileMenuButton.setAttribute("aria-expanded", "false");
  }
});

const logoutButton = document.querySelector("#logout-button");
if (logoutButton) {
  logoutButton.addEventListener("click", async () => {
    try {
      await apiRequest("/auth/logout", { method: "POST" });
    } finally {
      window.location.href = "/login.html";
    }
  });
}

const sidebarCollapse = document.querySelector("#sidebar-collapse");
if (sidebarCollapse) {
  sidebarCollapse.addEventListener("click", () => {
    const collapsed = appShell.classList.toggle("sidebar-collapsed");
    sidebarCollapse.textContent = collapsed ? "›" : "‹";
    sidebarCollapse.setAttribute("aria-expanded", String(!collapsed));
  });
}

historySearch?.addEventListener("input", () => renderHistory(conversationsCache));
conversationScroll.addEventListener("scroll", updateScrollToBottomButton, {
  passive: true,
});
scrollToBottomButton?.addEventListener("click", () => scrollToBottom());

document.querySelector("#stop-button")?.addEventListener("click", () => {
  if (activeStreamController) activeStreamController.abort();
});

document.querySelector("#profile-button")?.addEventListener("click", () => {
  showStatus(currentUser ? `Signed in as ${currentUser.email}` : "User profile");
});

document.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    startNewChat();
  }
});

updateSendButton();
initializeTheme();
void ensureAuthenticated().then((authenticated) => {
  if (authenticated) {
    return Promise.all([loadHealth(), loadDocuments(), loadHistory()]);
  }
});
