// 页面入口。先绑定交互，再按网址显示视图、装载预设样例并检查知识库连接。
import {sampleGroups, sampleQuestions} from "./samples.js?v=20261214-archive";
import {albumFor, missionPhoto} from "./gallery.js?v=20261217-scene";

const $ = id => document.getElementById(id);
// datasetId 代表问答选库，libraryId 代表资料管理选库。浏览其他库时保留当前对话。
const state = {datasets: [], datasetId: "", libraryId: "", view: "", ready: false, busy: false, nextDocumentLoad: 0};
const projectDialog = $("project-dialog");
const projectButtons = document.querySelectorAll("[data-project-view]");
let projectOpener;
const documentFilter = $("document-filter");
const documentStatus = $("document-status");
// 只有排队和解析中需要轮询。Set 判断状态，下面的对象把后端状态码翻译成界面文字。
const activeStatuses = new Set(["RUNNING", "SCHEDULE"]);
const statusLabels = {
  UNSTART: "待解析", RUNNING: "解析中", CANCEL: "已取消", DONE: "已完成",
  FAIL: "解析失败", SCHEDULE: "排队中", UNKNOWN: "未知",
};
// localStorage 保存各库的历史与草稿，sessionStorage 保存本标签页的选库、会话和回答模式。
// 存储被禁用或旧数据损坏时允许从空状态开始。
const storageKey = "marsrag-conversations";
const chatViewKey = "marsrag-chat-view";
let conversations;
try { conversations = JSON.parse(localStorage.getItem(storageKey) || "{}") || {}; }
catch { conversations = {}; }
let savedChatView;
try { savedChatView = JSON.parse(sessionStorage.getItem(chatViewKey) || "{}") || {}; }
catch { savedChatView = {}; }
// Map 用库编号查当前会话编号，切库后再回来可以继续原对话。
const selectedChats = new Map(Object.entries(savedChatView.sessions || {}));

// 文档和模型输出统一通过 textContent 插入，避免把原文中的标签当成网页代码执行。
function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  if (className) element.className = className;
  return element;
}

// 在指定区域显示提示，传空字符串即可收起；颜色由样式表读取 data-tone 决定。
function notice(id, text = "", tone = "warning") {
  $(id).textContent = text;
  $(id).dataset.tone = tone;
  $(id).hidden = !text;
}

// 所有项目接口都走当前网站的 /api/，RAGFlow 地址与密钥只在后端使用。
async function api(path, options) {
  let response;
  try {
    response = await fetch("/api/" + path, options);
  } catch {
    throw new Error("无法连接本地项目，请确认它正在运行。");
  }
  // 删除成功没有响应体。其余请求尽量提取后端的 detail 和 reason，分别用于显示与判断。
  if (response.status === 204) return null;
  const result = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = Array.isArray(result?.detail)
      ? "输入不符合要求，请检查名称、文件或问题。"
      : result?.detail;
    const error = new Error(detail || "请求失败，请稍后重试。");
    error.reason = result?.reason;
    throw error;
  }
  return result;
}

// 普通请求体编码为 JSON。上传文件时直接传 FormData，让浏览器补齐分隔符。
function json(method, data) {
  return {method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)};
}

// 编码路径中的库编号，后续拼接 documents、chat 等操作名。
function datasetPath(id) {
  return "datasets/" + encodeURIComponent(id);
}

// 连接状态决定显示预设问答还是真实知识库。跨库查原文在两种状态下都可使用。
function renderView() {
  const samplesVisible = !state.ready;
  $("project-overview").hidden = state.view !== "knowledge";
  $("new-chat").hidden = !state.ready;
  $("chat-sidebar").hidden = !state.ready;
  $("sample-banner").hidden = !samplesVisible;
  $("connection-panel").hidden = !samplesVisible || !state.showConnection;
  $("toggle-connection").setAttribute("aria-expanded", String(!$("connection-panel").hidden));
  $("sample-library").hidden = !samplesVisible || state.view !== "knowledge";
  $("sample-chat").hidden = !samplesVisible;
  $("knowledge").hidden = !state.ready || state.view !== "knowledge";
  $("chat").hidden = !state.ready;
  $("design").hidden = state.view !== "design";
}

// 区分尚未配置、连接异常和已连接，决定是否显示配置提示和重试按钮。
function renderConnection(label, status, detail = "") {
  $("connection").textContent = label;
  $("connection").dataset.state = status;
  $("connection-title").textContent = label;
  $("connection-detail").textContent = detail;
  $("connection-detail").hidden = !detail;
  $("setup-steps").hidden = status !== "not_configured";
  $("retry-connection").hidden = status === "ready";
  renderView();
}

// 刷新可能连续触发。每次生成唯一标记，丢弃迟到的旧结果，避免覆盖新选择。
async function loadDatasets(preferredLibrary = state.libraryId) {
  const request = Symbol();
  state.datasetRequest = request;
  $("refresh-libraries").disabled = true;
  $("retry-connection").disabled = true;
  $("retry-connection").textContent = "正在检查…";
  try {
    const datasets = await api("datasets");
    if (state.datasetRequest !== request) return;
    state.datasets = datasets;
    state.ready = true;
    renderConnection("RAGFlow 已连接", "ready");
    notice("knowledge-notice");
    renderDatasetOptions();
    const preferredChat = state.datasetId || savedChatView.datasetId;
    const chatId = datasets.find(item => item.id === preferredChat)?.id || datasets[0]?.id || "";
    selectDataset(chatId);
    await selectLibrary(datasets.find(item => item.id === preferredLibrary)?.id || chatId);
  } catch (error) {
    if (state.datasetRequest !== request) return;
    state.ready = false;
    clearTimeout(state.nextDocumentLoad);
    if (error.reason === "not_configured") {
      renderConnection("RAGFlow 尚未配置", "not_configured");
    } else {
      renderConnection("RAGFlow 连接异常", "error", error.message);
    }
  } finally {
    if (state.datasetRequest === request) {
      $("show-create").disabled = !state.ready;
      $("refresh-libraries").disabled = false;
      $("retry-connection").disabled = false;
      $("retry-connection").textContent = "检查连接";
    }
  }
}

// 同一份知识库数据生成左侧管理按钮和问答选择框，两个控件各有独立的选中状态。
function renderDatasetOptions() {
  const list = $("dataset-list");
  list.replaceChildren();
  $("chat-dataset").replaceChildren();
  for (const dataset of state.datasets) {
    const button = node("button", null, "dataset");
    button.type = "button";
    button.dataset.id = dataset.id;
    button.append(node("strong", dataset.name), node("small", dataset.document_count + " 份"));
    button.title = dataset.description;
    button.addEventListener("click", () => selectLibrary(dataset.id));
    list.append(button);
    $("chat-dataset").add(new Option(dataset.name, dataset.id));
  }
  if (!state.datasets.length) {
    list.append(node("p", "暂无知识库", "empty"));
    $("chat-dataset").add(new Option("暂无知识库", ""));
  }
}

// 只有首次进入、换库或新建对话会主动换背景。发送消息时只刷新对话内容。
function changeChatScene() {
  const name = state.datasets.find(item => item.id === state.datasetId)?.name;
  $("chat-image").replaceChildren(missionPhoto(name, "chat"));
}

// 切换问答库后恢复对应草稿、历史和示例问题。
function selectDataset(id) {
  const changed = state.datasetId !== id;
  state.datasetId = id;
  $("chat-dataset").value = id;
  if (changed || !$("chat-image").firstElementChild) changeChatScene();
  if (changed) {
    questionBox.value = readDraft(draftKey());
    chatNotice();
  }
  renderChats({reset: changed});
}

// 管理库变化时清除旧筛选和文件选择，避免把待上传文件误传到另一个库。
async function selectLibrary(id) {
  const changed = state.libraryId !== id;
  state.libraryId = id;
  const chosen = state.datasets.find(item => item.id === id);
  for (const button of $("dataset-list").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.id === id));
  }
  $("documents-title").textContent = chosen?.name || "文档";
  $("document-tools").hidden = !chosen;
  $("upload-form").hidden = !chosen;
  if (changed) {
    documentFilter.value = documentStatus.value = "";
    documentFilter.disabled = documentStatus.disabled = true;
    $("document-stats").hidden = true;
    $("upload-form").reset();
    updateFileSelection();
    notice("knowledge-notice");
    $("document-list").replaceChildren(node("p", "正在加载文档…", "empty"));
  }
  if (state.view === "knowledge") {
    showLibraryImage();
    await loadDocuments();
  }
}

// 按二进制单位换算服务端返回的字节数，仅用于展示。
function sizeLabel(size) {
  if (size >= 1024 * 1024) return (size / (1024 * 1024)).toFixed(1) + " MB";
  if (size >= 1024) return (size / 1024).toFixed(1) + " KB";
  return size + " B";
}

// 每次刷新按最新快照重建文档行，保留文件名和状态供本地筛选。
function renderDocuments(documents, datasetId) {
  const target = $("document-list");
  documentFilter.disabled = documentStatus.disabled = !documents.length;
  const completed = documents.filter(document => document.status === "DONE").length;
  $("document-stats").textContent = documents.length + " 份文档 · " + completed + " 份已解析";
  $("document-stats").hidden = false;
  if (!documents.length) {
    target.replaceChildren(node("p", "还没有文档。", "empty"));
    return;
  }
  const table = node("table");
  const header = table.createTHead().insertRow();
  for (const title of ["文档名称", "解析状态", "片段数", "操作"]) {
    const th = node("th", title);
    th.scope = "col";
    header.append(th);
  }
  const body = table.createTBody();
  for (const document of documents) {
    const row = body.insertRow();
    row.dataset.filename = document.name;
    row.dataset.status = document.status;
    const file = node("div", null, "document-label");
    const icon = node("span", null, "file-icon");
    icon.dataset.type = document.name.split(".").pop().toLowerCase();
    icon.setAttribute("aria-hidden", "true");
    const name = node("div", document.name);
    name.append(node("span", sizeLabel(document.size), "file-size"));
    file.append(icon, name);
    row.insertCell().append(file);
    // 解析过程中禁用重复解析和删除，失败时允许展开上游返回的具体原因。
    const active = activeStatuses.has(document.status);
    const progress = Math.max(0, Math.min(100, Math.round(document.progress * 100)));
    const percent = document.status === "RUNNING" ? " " + progress + "%" : "";
    const badge = node("span", (statusLabels[document.status] || "未知") + percent, "state");
    badge.dataset.status = document.status;
    badge.title = document.message;
    const status = row.insertCell();
    status.append(badge);
    if (document.status === "FAIL" && document.message) {
      const details = node("details");
      details.append(node("summary", "查看原因"), node("p", document.message, "file-size"));
      status.append(details);
    }
    row.insertCell().textContent = document.chunk_count;
    const actions = node("div", null, "row-actions");
    // “解析详情”读取设置与片段。“解析”和“删除”修改当前行对应的文档，删除前再确认。
    const inspect = node("button", "解析详情", "inspection-link");
    inspect.setAttribute("aria-label", "解析详情 · " + document.name);
    inspect.addEventListener("click", () => openInspection(datasetId, document));
    const parse = node("button", document.status === "DONE" ? "重新解析" : "解析", "quiet");
    const remove = node("button", "删除", "quiet");
    parse.disabled = remove.disabled = active;
    const path = datasetPath(datasetId) + "/documents/" + encodeURIComponent(document.id);
    parse.addEventListener("click", () => documentAction(datasetId, actions, path + "/parse", "POST", "已提交解析。"));
    remove.addEventListener("click", () => {
      if (window.confirm("删除「" + document.name + "」及其已建立的检索片段？")) {
        documentAction(datasetId, actions, path, "DELETE", "文档已删除。");
      }
    });
    actions.append(inspect, parse, remove);
    row.insertCell().append(actions);
  }
  const noMatches = node("p", "没有符合筛选条件的文档。", "empty");
  noMatches.setAttribute("role", "status");
  target.replaceChildren(table, noMatches);
  filterDocuments();
}

// 对已加载的行同时应用文件名和状态条件，无需再向后端请求。
function filterDocuments() {
  const table = $("document-list").querySelector("table");
  if (!table) return;
  const query = documentFilter.value.trim().toLowerCase();
  const status = documentStatus.value;
  let foundMatch = false;
  for (const row of table.tBodies[0].rows) {
    const matchesStatus = status === "ACTIVE" ? activeStatuses.has(row.dataset.status) : !status || status === row.dataset.status;
    const matches = matchesStatus && row.dataset.filename.toLowerCase().includes(query);
    row.hidden = !matches;
    foundMatch ||= matches;
  }
  table.hidden = !foundMatch;
  table.nextElementSibling.hidden = foundMatch;
}

const inspectionDialog = $("inspection-dialog");
const inspectionContent = $("inspection-content");
let inspection;
let inspectionTimer;

// 从第 1 页打开详情，固定库编号与文档编号，供翻页和刷新使用。
function openInspection(datasetId, document) {
  inspection = {datasetId, id: document.id, page: 1};
  $("inspection-title").textContent = document.name;
  inspectionContent.replaceChildren();
  inspectionDialog.showModal();
  loadInspection(1);
}

// 每次刷新替换 inspection 对象。关闭窗口、翻页或切换文档后丢弃上一次响应。
async function loadInspection(page) {
  clearTimeout(inspectionTimer);
  if (!inspection || !inspectionDialog.open) return;
  const current = {...inspection, page};
  inspection = current;
  const refresh = $("refresh-inspection");
  refresh.disabled = true;
  $("inspection-status").textContent = "正在读取解析详情…";
  try {
    const result = await api(datasetPath(current.datasetId) + "/documents/" + encodeURIComponent(current.id)
      + "/inspection?" + new URLSearchParams({page}));
    if (inspection !== current || !inspectionDialog.open) return;
    const lastPage = Math.max(1, Math.ceil(result.total / result.page_size));
    // 重新解析后片段可能变少。只有片段请求成功时才回退到有效页，避免误判断页。
    if (page > lastPage && !result.chunk_error) {
      loadInspection(lastPage);
      return;
    }
    renderInspection(result, page, lastPage);
    // 详情窗口独立每 3 秒刷新一次，任务结束后停止。
    if (activeStatuses.has(result.status)) inspectionTimer = setTimeout(() => loadInspection(page), 3000);
  } catch (error) {
    if (inspection === current && inspectionDialog.open) $("inspection-status").textContent = error.message;
  } finally {
    if (inspection === current) refresh.disabled = false;
  }
}

// 关闭窗口取消下一次刷新，同时让正在途中的结果失效。
inspectionDialog.addEventListener("close", () => {
  clearTimeout(inspectionTimer);
  inspection = null;
});
$("refresh-inspection").addEventListener("click", () => loadInspection(inspection.page));

// 把服务端实际返回的解析设置、分块参数和入库结果分三步展示。缺失的配置项不猜测。
function renderInspection(result, page, lastPage) {
  const status = statusLabels[result.status] || "未知";
  const fraction = Math.min(1, Math.max(0, result.progress));
  $("inspection-status").textContent = status + (activeStatuses.has(result.status) ? " · " + Math.round(fraction * 100) + "%" : "");

  const {settings} = result;
  const suffix = result.name.split(".").at(-1).toUpperCase();
  const extraction = [suffix, settings.layout_engine || (settings.extract_main_content ? "提取正文" : "文档读取")];
  const chunking = [({general: "通用分块", naive: "通用分块"})[settings.method] || settings.method || "分块方式未提供"];
  if (settings.target_tokens != null) chunking.push("目标 " + settings.target_tokens + " token／片段");
  if (settings.overlap_percent != null) chunking.push("重叠 " + settings.overlap_percent + "%");
  if (settings.delimiters?.length) {
    const delimiters = Array.isArray(settings.delimiters) ? settings.delimiters : [...settings.delimiters];
    chunking.push("分隔符 " + delimiters.map(value => value.replaceAll("\n", "换行").replaceAll("\t", "制表符")).join(" · "));
  }
  const indexing = [result.total + " 个片段"];
  if (result.token_count != null) indexing.push(result.token_count + " token");
  if (result.duration_seconds > 0) indexing.push("耗时 " + Number(result.duration_seconds).toFixed(2) + " 秒");
  const model = state.datasets.find(dataset => dataset.id === inspection.datasetId)?.embedding_model;
  if (model) {
    const parts = model.split("@");
    indexing.push("当前向量模型 · " + (parts.length > 2 ? parts[0] + " · " + parts.at(-1) : model));
  }
  const pipeline = node("ol", null, "parse-pipeline");
  for (const [title, lines] of [["文档提取", extraction], ["文本切片", chunking], ["入库结果", indexing]]) {
    const stage = node("li");
    stage.append(node("h3", title), ...lines.map(line => node("p", line)));
    pipeline.append(stage);
  }
  inspectionContent.replaceChildren(pipeline);
  if (activeStatuses.has(result.status)) {
    const progress = node("progress", null, "parse-progress");
    progress.value = fraction;
    progress.max = 1;
    progress.setAttribute("aria-label", "解析总进度");
    inspectionContent.prepend(progress);
  }
  renderChunkPreview(result, page, lastPage);
  const logs = node("details", null, "parse-logs");
  logs.open = result.status === "FAIL";
  logs.append(node("summary", "RAGFlow 解析日志"), node("pre", result.message.trim() || "RAGFlow 未返回该文档的解析日志。"));
  inspectionContent.append(logs);
}

// 每个按钮代表一段原文，宽度随字符数变化。这里的字符长度与模型 token 数含义不同。
function renderChunkPreview(result, page, lastPage) {
  const section = node("section", null, "chunk-preview");
  const heading = node("div", null, "chunk-heading");
  heading.append(node("h3", "片段预览"));
  section.append(heading);
  if (!result.chunks.length) {
    section.append(node("p", result.chunk_error || "当前没有可预览的片段。", "chunk-meta"));
    inspectionContent.append(section);
    return;
  }

  const chart = node("div", null, "chunk-chart");
  chart.setAttribute("role", "group");
  chart.setAttribute("aria-label", "当前页片段，按文本字符数分配宽度");
  const preview = node("div", null, "chunk-text");
  preview.setAttribute("aria-live", "polite");
  // 将当前页内下标换成连续的展示序号。只有上游提供位置时才显示 PDF 页码。
  const firstNumber = (page - 1) * result.page_size + 1;
  heading.append(node("span", `按字符数 · ${firstNumber}–${firstNumber + result.chunks.length - 1} / ${result.total}`, "chunk-meta"));
  const buttons = result.chunks.map((chunk, index) => {
    const title = "片段 " + (firstNumber + index);
    const length = [...chunk.content].length;
    const button = node("button", String(firstNumber + index));
    button.type = "button";
    button.style.flexGrow = Math.max(1, length);
    button.setAttribute("aria-label", `${title}，${length} 字符`);
    button.addEventListener("click", () => {
      for (const item of buttons) item.setAttribute("aria-pressed", String(item === button));
      const details = [title, length + " 字符"];
      if (chunk.pages.length) details.push("PDF 页码 " + chunk.pages.join("、"));
      if (chunk.available === false || chunk.available === 0) details.push("已停用");
      preview.replaceChildren(node("p", details.join(" · "), "chunk-meta"), node("pre", chunk.content || "片段没有文本内容。"));
    });
    return button;
  });
  chart.append(...buttons);
  buttons[0].click();
  section.append(chart, preview);
  if (lastPage > 1) {
    const pagination = node("div", null, "chunk-pagination");
    const previous = node("button", "上一页", "quiet");
    const next = node("button", "下一页", "quiet");
    previous.disabled = page === 1;
    next.disabled = page === lastPage;
    previous.addEventListener("click", () => loadInspection(page - 1));
    next.addEventListener("click", () => loadInspection(page + 1));
    pagination.append(previous, node("span", page + " / " + lastPage, "chunk-meta"), next);
    section.append(pagination);
  }
  inspectionContent.append(section);
}

// 资料库列表轮询入口。取消旧计时器，并用请求标记防止切库后显示上一库的文档。
async function loadDocuments() {
  clearTimeout(state.nextDocumentLoad);
  const id = state.libraryId;
  const request = Symbol();
  state.documentRequest = request;
  if (!id) {
    documentFilter.disabled = documentStatus.disabled = true;
    $("document-stats").hidden = true;
    $("document-list").replaceChildren(node("p", "新建知识库后可上传文档。", "empty"));
    return;
  }
  try {
    const documents = await api(datasetPath(id) + "/documents");
    if (state.documentRequest !== request) return;
    renderDocuments(documents, id);
    const dataset = state.datasets.find(item => item.id === id);
    if (dataset && dataset.document_count !== documents.length) {
      dataset.document_count = documents.length;
      const button = [...$("dataset-list").children].find(item => item.dataset.id === id);
      if (button) button.lastElementChild.textContent = documents.length + " 份";
    }
    if (state.view === "knowledge" && documents.some(item => activeStatuses.has(item.status))) {
      // 仅在资料库可见且仍有活动任务时，等待 2.5 秒再请求下一次。
      state.nextDocumentLoad = setTimeout(loadDocuments, 2500);
    }
  } catch (error) {
    if (state.documentRequest !== request) return;
    documentFilter.disabled = documentStatus.disabled = true;
    $("document-stats").hidden = true;
    $("document-list").replaceChildren(node("p", "文档列表加载失败。", "empty"));
    notice("knowledge-notice", error.message);
  }
}

// 解析和删除共用按钮锁。操作返回时检查选库，避免把成功提示贴到另一库。
async function documentAction(datasetId, actions, path, method, success) {
  for (const button of actions.children) button.disabled = true;
  try {
    await api(path, {method});
    if (state.libraryId === datasetId) {
      notice("knowledge-notice", success, "success");
      await loadDocuments();
    }
  } catch (error) {
    if (state.libraryId === datasetId) notice("knowledge-notice", error.message);
    for (const button of actions.children) button.disabled = false;
  }
}

// 同步文件数量、按钮状态和上传进度提示，实际文件校验仍由后端执行。
function updateFileSelection() {
  const files = $("files").files;
  const count = files.length;
  const selection = count === 1 ? files[0].name : "已选择 " + count + " 份文档";
  $("file-description").textContent = count ? selection : "PDF、TXT、DOCX，单份最大 20 MB";
  $("upload-button").disabled = !count || state.uploading;
  $("upload-button").textContent = state.uploading ? "上传中…" : "上传";
}

$("files").addEventListener("change", updateFileSelection);
// 一份文件对应一次 POST。逐个上传并收集失败原因，某一份失败不影响后续文件。
// 上传成功只得到文档编号，还要点击该行的“解析”才能建立检索片段。
$("upload-form").addEventListener("submit", async event => {
  event.preventDefault();
  if (state.uploading) return;
  const id = state.libraryId;
  const files = Array.from($("files").files);
  state.uploading = true;
  updateFileSelection();
  $("files").disabled = true;
  const failures = [];
  for (const file of files) {
    const form = new FormData();
    form.set("file", file);
    try { await api(datasetPath(id) + "/documents", {method: "POST", body: form}); }
    catch (error) { failures.push(file.name + " · " + error.message); }
  }
  state.uploading = false;
  $("files").disabled = false;
  event.target.reset();
  updateFileSelection();
  if (state.libraryId !== id) return;
  const count = files.length - failures.length;
  notice(
    "knowledge-notice",
    failures.length ? "已上传 " + count + " 份。" + failures.join("；") : "已上传 " + count + " 份文档。点击「解析」建立检索片段。",
    failures.length ? "warning" : "success",
  );
  await loadDocuments();
});

const createDialog = $("create-dialog");
$("show-create").addEventListener("click", () => {
  $("create-form").reset();
  notice("create-error");
  createDialog.showModal();
});
$("cancel-create").addEventListener("click", () => createDialog.close());
// 创建成功后用返回的编号刷新管理列表，防止按同名库或列表顺序误选。
$("create-form").addEventListener("submit", async event => {
  event.preventDefault();
  const form = event.target;
  const submit = form.querySelector('[type="submit"]');
  submit.disabled = true;
  notice("create-error");
  try {
    const item = await api("datasets", json("POST", Object.fromEntries(new FormData(form))));
    createDialog.close();
    await loadDatasets(item.id);
  } catch (error) {
    notice("create-error", error.message);
  } finally {
    submit.disabled = false;
  }
});

// 按库编号分组存储浏览器历史。这里保存可重绘的消息，服务端会话由 session_id 标识。
function chatList(id = state.datasetId) {
  if (!Object.hasOwn(conversations, id)) conversations[id] = [];
  return conversations[id];
}

// 选择记录只保存会话编号，需要正文时到当前知识库的历史数组中查找。
function activeChat() {
  return chatList().find(item => item.id === selectedChats.get(state.datasetId));
}

const compactChat = window.matchMedia("(max-width: 1080px)");
const sourceDialog = $("source-dialog");
const sourcePanel = $("source-panel");
let sourceTrigger;

// 填充原文列表，按引用原编号展开对应片段；编号 0 有意义，不能用逻辑或作为默认值。
function fillSources(list, sources, selectedIndex) {
  list.replaceChildren();
  if (!sources.length) {
    list.append(node("p", "回答引用的原文会显示在这里。", "empty"));
    return;
  }

  const openIndex = selectedIndex ?? sources[0].index;
  let selected;
  for (const source of sources) {
    const detail = node("details", null, "source-item");
    const summary = node("summary", "[" + (source.index + 1) + "] " + source.document_name);
    detail.open = source.index === openIndex;
    detail.append(summary, node("blockquote", source.content || "这份来源没有可预览的文字。"));
    list.append(detail);
    if (source.index === selectedIndex) selected = detail;
  }
  return selected;
}

// 窄屏用弹窗，宽屏用侧栏。记住触发按钮，关闭后让键盘焦点回到刚才的引用。
function showSources(sources, selectedIndex, trigger) {
  if (compactChat.matches) {
    const list = $("mobile-source-list");
    const selected = fillSources(list, sources, selectedIndex);
    if (!sourceDialog.open) sourceDialog.showModal();
    list.scrollTop = 0;
    selected?.scrollIntoView({block: "nearest"});
    return;
  }
  sourceTrigger = trigger;
  sourcePanel.hidden = false;
  const selected = fillSources($("source-list"), sources, selectedIndex);
  trigger.scrollIntoView({block: "nearest"});
  if (selected) {
    selected.querySelector("summary").focus({preventScroll: true});
    selected.scrollIntoView({block: "nearest"});
  }
}

$("close-source-panel").addEventListener("click", () => {
  sourcePanel.hidden = true;
  if (sourceTrigger?.isConnected) sourceTrigger.focus();
});

// 与后端 CITATION_MARKER 支持相同两种格式。回放历史时也只展示正文点名的片段。
const citationMarkers = /##(\d+)\$\$|\[ID:(\d+)\]/g;

function citedSources(message) {
  if (!message) return [];
  const indices = new Set([...message.text.matchAll(citationMarkers)].map(match => Number(match[1] ?? match[2])));
  return (message.sources || []).filter(source => indices.has(source.index));
}

// 逐段保留普通文字，把可定位的标记改为按钮。编号内部从 0 起，读者看到的序号从 1 起。
function appendCitations(target, text, sources) {
  let cursor = 0;
  for (const match of text.matchAll(citationMarkers)) {
    target.append(text.slice(cursor, match.index));
    const index = Number(match[1] ?? match[2]);
    const label = "[" + (index + 1) + "]";
    if (sources.some(source => source.index === index)) {
      const link = node("button", label, "citation");
      link.type = "button";
      link.setAttribute("aria-label", "查看来源 " + (index + 1));
      link.addEventListener("click", () => showSources(sources, index, link));
      target.append(link);
    } else {
      target.append(label);
    }
    cursor = match.index + match[0].length;
  }
  target.append(text.slice(cursor));
}

// 只解析加粗和引用两种格式。纯文本通过 DOM 写入，避免执行模型生成的 HTML。
function renderAnswer(text, sources) {
  const answer = node("p", null, "message-body");
  for (const [index, part] of text.split(/(\*\*[^*\n]+\*\*)/g).entries()) {
    if (index % 2) {
      const emphasis = node("strong");
      appendCitations(emphasis, part.slice(2, -2), sources);
      answer.append(emphasis);
    } else {
      appendCitations(answer, part, sources);
    }
  }
  return answer;
}

const messageLog = $("messages");
const latestMessageButton = $("latest-message");
let renderedMessages = [];

// 距离底部 40 像素内视为正在看最新消息，阅读较早消息时不强行滚到底部。
function nearLatest() {
  return messageLog.scrollHeight - messageLog.clientHeight - messageLog.scrollTop <= 40;
}

function updateLatestButton() {
  latestMessageButton.hidden = nearLatest();
}

messageLog.addEventListener("scroll", updateLatestButton);
latestMessageButton.addEventListener("click", () => {
  messageLog.focus({preventScroll: true});
  messageLog.scrollTop = messageLog.scrollHeight;
  updateLatestButton();
});
compactChat.addEventListener("change", () => {
  if (!compactChat.matches && sourceDialog.open) sourceDialog.close();
  if (compactChat.matches) sourcePanel.hidden = true;
});

// 先显示待发送的问题，成功后才写进历史。切换库或会话时重置之前的引用面板。
function renderMessages({reset = false, toLatest = false} = {}) {
  const target = messageLog;
  const previousTop = target.scrollTop;
  const follow = reset || toLatest || nearLatest();
  const showPending = state.pendingChat?.datasetId === state.datasetId;
  const chat = showPending ? state.pendingChat : activeChat();
  const messages = chat?.messages || [];
  const starters = $("chat-starters");
  starters.hidden = true;
  if (reset) sourcePanel.hidden = true;
  // 复用没有变化的消息节点，减少重绘并保留已读位置。
  let retained = 0;
  if (!reset) {
    while (retained < renderedMessages.length && renderedMessages[retained] === messages[retained]) retained++;
  }
  for (const child of Array.from(target.children).slice(retained)) child.remove();
  if (messages.length === 0 && !showPending) {
    const deck = node("div", null, "chat-empty");
    const name = state.datasets.find(dataset => dataset.id === state.datasetId)?.name;
    // 仅为匹配内置主题名的库推荐问题。点击只是填入输入框，用户确认发送才调用模型。
    const suggestions = sampleQuestions.filter(sample => sampleGroups[sample.source[0]].title === name);
    const album = albumFor(name);
    deck.append(node("span", name || "火星车任务档案", "album-topic"));
    deck.append(node("h2", name ? album.title : "先添加任务资料"), node("p", name
      ? album.subtitle
      : "在资料库新建知识库并上传文档后，就可以提问。"));
    starters.replaceChildren(node("h3", "示例问题"), ...suggestions.map(sample => {
      const prompt = node("button", sample.question);
      prompt.type = "button";
      prompt.addEventListener("click", () => {
        questionBox.value = sample.question;
        recordQuestionDraft();
        questionBox.focus();
      });
      return prompt;
    }));
    starters.hidden = !suggestions.length;
    target.append(deck);
  }
  for (const message of messages.slice(retained)) {
    const bubble = node("article", null, "message " + message.role);
    const userMessage = message.role === "user";
    // 后端以 general 标记常识补充，界面明确标出来源性质。
    const supplement = !userMessage && message.answerKind === "general";
    const label = node("span", userMessage ? "你" : "回答", "message-author");
    if (supplement) label.append(node("span", "常识补充", "answer-kind"));
    const sources = userMessage ? [] : citedSources(message);
    const body = userMessage
      ? node("p", message.text, "message-body")
      : renderAnswer(message.text, sources);
    bubble.append(label, body);
    if (sources.length) {
      const text = sources.length === 1 ? "查看原文" : "查看 " + sources.length + " 条引用";
      const viewSources = node("button", text, "quiet message-sources");
      viewSources.type = "button";
      if (sources.length === 1 && body.querySelector(".citation")) viewSources.classList.add("mobile-source-action");
      viewSources.addEventListener("click", () => showSources(sources, sources[0].index, viewSources));
      bubble.append(viewSources);
    }
    target.append(bubble);
  }
  if (showPending) target.append(node("p", "正在检索并整理回答…", "chat-pending"));
  renderedMessages = messages;
  target.scrollTop = follow ? target.scrollHeight : previousTop;
  updateLatestButton();
}

const chatForm = $("chat-form");
const questionBox = $("question");
const sendButton = $("send");
const chatMode = $("chat-mode");
// 未保存偏好时网页默认“资料优先”。直接请求 API 省略 mode 时后端默认“仅用资料库”。
chatMode.value = savedChatView.mode === "strict" ? "strict" : "assisted";
const desktopKeyboard = window.matchMedia("(hover: hover) and (pointer: fine)");
let composingQuestion = false;
const fallbackDrafts = new Map();

// 用库编号和会话编号组成草稿键，未取得会话编号的新对话用空串占位。
function draftKey(datasetId = state.datasetId, sessionId = activeChat()?.id) {
  return storageKey + ":draft:" + JSON.stringify([datasetId, sessionId || ""]);
}

// 本地存储不可写时优先读内存里的草稿，刷新页面后这部分内容会丢失。
function readDraft(key) {
  if (fallbackDrafts.has(key)) return fallbackDrafts.get(key);
  try { return localStorage.getItem(key) || ""; }
  catch { return ""; }
}

// 空草稿删除存储项。写入失败时暂存到 Map，切换会话仍能取回。
function writeDraft(key, text) {
  try {
    if (text) localStorage.setItem(key, text);
    else localStorage.removeItem(key);
    fallbackDrafts.delete(key);
  } catch {
    fallbackDrafts.set(key, text);
  }
}

// 只在此标签页记住当前选择，Map 先转为普通对象再序列化。
function rememberChatView() {
  if (!state.datasetId) return;
  try {
    sessionStorage.setItem(chatViewKey, JSON.stringify({
      datasetId: state.datasetId, sessions: Object.fromEntries(selectedChats),
      mode: chatMode.value,
    }));
  } catch {}
}

// 若请求失败时已经写了下一问，将原问题放在可展开区域，避免覆盖新草稿。
function chatNotice(text = "", unsentText = "") {
  notice("chat-notice", text);
  const recovery = $("unsent-question");
  recovery.hidden = !unsentText;
  recovery.open = false;
  $("unsent-text").textContent = unsentText;
}

// 发送按钮同时检查选库、请求状态和有效文字；输入框随内容增高时尽量保持阅读位置。
function updateComposer() {
  sendButton.disabled = !state.datasetId || state.busy || !questionBox.value.trim();
  if (!questionBox.offsetWidth) return;
  const follow = nearLatest();
  const scrollTop = questionBox.scrollTop;
  questionBox.style.height = "auto";
  questionBox.style.height = questionBox.scrollHeight + "px";
  questionBox.scrollTop = scrollTop;
  if (follow) messageLog.scrollTop = messageLog.scrollHeight;
  updateLatestButton();
}

// 中文输入法还在组词时先不保存中间拼音，确认候选词后再记草稿。
function recordQuestionDraft() {
  if (state.datasetId && !composingQuestion) writeDraft(draftKey(), questionBox.value);
  updateComposer();
}

// 侧栏和手机下拉框共用原有的本机记录。只列出目前能访问的库，当前库排在前面。
function renderHistory(enabled) {
  const history = $("chat-history");
  const recent = $("recent-chats");
  const groups = state.datasets.filter(dataset => conversations[dataset.id]?.length);
  groups.sort((a, b) => Number(b.id === state.datasetId) - Number(a.id === state.datasetId));
  history.replaceChildren(new Option("新对话", ""));
  recent.replaceChildren();
  for (const dataset of groups) {
    const group = node("optgroup");
    group.label = dataset.name;
    group.dataset.id = dataset.id;
    recent.append(node("h3", dataset.name));
    for (const session of conversations[dataset.id]) {
      const selected = dataset.id === state.datasetId && session.id === selectedChats.get(dataset.id);
      group.append(new Option(session.title, session.id, false, selected));
      const button = node("button", session.title);
      button.type = "button";
      button.title = session.title;
      button.disabled = !enabled;
      if (selected) button.setAttribute("aria-current", "true");
      button.addEventListener("click", () => {
        openHistory(dataset.id, session.id);
        messageLog.focus({preventScroll: true});
      });
      recent.append(button);
    }
    history.append(group);
  }
  history.disabled = !enabled || !groups.length;
  history.title = history.selectedOptions[0]?.text || "新对话";
  $("history-empty").hidden = groups.length > 0;
  // 记录很多时，只滚动侧栏到当前选项，正文的阅读位置由消息列表自己维护。
  const active = recent.querySelector('[aria-current="true"]');
  if (active && recent.clientHeight) active.scrollIntoView({block: "nearest"});
}

// 跨库打开记录时先指定目标会话，再由选库逻辑恢复它的草稿，避免把追问发到旧库。
function openHistory(datasetId, sessionId) {
  goTo("/chat");
  if (datasetId === state.datasetId) return chooseChat(sessionId);
  selectedChats.set(datasetId, sessionId);
  selectDataset(datasetId);
}

// 等待回答时锁定选库、会话与模式。
function renderChats(options) {
  const hasDataset = Boolean(state.datasetId);
  const enabled = hasDataset && !state.busy;
  renderHistory(enabled);
  $("chat-dataset").disabled = !enabled;
  chatMode.disabled = !enabled;
  $("new-chat").disabled = !enabled;
  questionBox.disabled = !hasDataset;
  updateComposer();
  renderMessages(options);
  rememberChatView();
}

// 新对话先取消当前选择，首次发送成功后再保存服务端分配的编号。
$("new-chat").addEventListener("click", () => {
  goTo("/chat");
  changeChatScene();
  chooseChat("");
  questionBox.focus();
});
$("chat-dataset").addEventListener("change", event => selectDataset(event.target.value));
questionBox.addEventListener("input", recordQuestionDraft);
questionBox.addEventListener("compositionstart", () => { composingQuestion = true; });
questionBox.addEventListener("compositionend", () => {
  composingQuestion = false;
  recordQuestionDraft();
});
// 桌面回车发送，Shift 或 Alt 加回车保留换行。输入法确认候选词时不提交。
questionBox.addEventListener("keydown", event => {
  if (event.key !== "Enter" || event.shiftKey || event.altKey
      || composingQuestion || event.isComposing || event.keyCode === 229) return;
  if (!desktopKeyboard.matches && !event.metaKey && !event.ctrlKey) return;
  event.preventDefault();
  if (!event.repeat && !sendButton.disabled) chatForm.requestSubmit(sendButton);
});
window.addEventListener("resize", updateComposer);
// 切换会话不会删除原记录，按新选中的编号恢复草稿与消息。
function chooseChat(id) {
  if (id) selectedChats.set(state.datasetId, id);
  else selectedChats.delete(state.datasetId);
  questionBox.value = readDraft(draftKey());
  chatNotice();
  renderChats({reset: true});
}
$("chat-history").addEventListener("change", event => {
  const option = event.target.selectedOptions[0];
  openHistory(option.parentElement.dataset.id || state.datasetId, option.value);
});
chatMode.addEventListener("change", rememberChatView);
// 问答发送入口。先保留原草稿，再用 pendingChat 临时显示本轮问题，防止连按重复发送。
chatForm.addEventListener("submit", async event => {
  event.preventDefault();
  const draft = questionBox.value;
  const question = draft.trim();
  if (composingQuestion || state.busy || !question || !state.datasetId) return;
  const datasetId = state.datasetId;
  const current = activeChat() || {id: "", title: question.replace(/\s+/g, " ").slice(0, 30), messages: []};
  const sentDraftKey = draftKey(datasetId, current.id);
  state.busy = true;
  state.pendingChat = {...current, datasetId, messages: [...current.messages, {role: "user", text: question}]};
  questionBox.value = "";
  writeDraft(sentDraftKey, "");
  chatNotice();
  renderChats({toLatest: true});
  questionBox.focus({preventScroll: true});
  try {
    // 首问发送 null，追问沿用已有编号。资料优先模式额外发送最近 6 条消息，每条最多 1200 个字符。
    const payload = {question, session_id: current.id || null, mode: chatMode.value};
    if (payload.mode === "assisted") {
      payload.context = current.messages.slice(-6).map(message => ({
        role: message.role, content: [...message.text].slice(0, 1200).join(""),
      }));
    }
    // 对应 backend/main.py 的 chat。调试时可在浏览器“网络”面板查看请求和响应。
    const result = await api(datasetPath(datasetId) + "/chat", json("POST", payload));
    current.messages = [
      ...state.pendingChat.messages,
      {role: "assistant", text: result.answer, sources: result.sources, answerKind: result.answer_kind},
    ];
    // 首轮拿到正式会话编号后，把等待期间写的下一问迁到新的草稿键。
    if (!current.id) {
      current.id = result.session_id;
      const nextDraft = readDraft(sentDraftKey);
      if (nextDraft) writeDraft(draftKey(datasetId, current.id), nextDraft);
      writeDraft(sentDraftKey, "");
      chatList(datasetId).unshift(current);
    }
    selectedChats.set(datasetId, current.id);
    try { localStorage.setItem(storageKey, JSON.stringify(conversations)); }
    catch { chatNotice("浏览器存储不可用，刷新页面后本次历史可能丢失。"); }
  } catch (error) {
    // 发送失败时只恢复未被新内容占用的输入框，另有草稿则保留两份文字。
    const hasNextDraft = state.datasetId === datasetId
      ? Boolean(questionBox.value) || composingQuestion
      : Boolean(readDraft(sentDraftKey));
    if (!hasNextDraft) writeDraft(sentDraftKey, draft);
    if (state.datasetId === datasetId) {
      if (!hasNextDraft) questionBox.value = draft;
      chatNotice(error.message, hasNextDraft ? draft : "");
    }
  } finally {
    state.pendingChat = null;
    state.busy = false;
    renderChats();
  }
});

// 按网址切换视图。离开资料库时停止列表轮询并收起文档弹窗，防止后台继续请求。
function navigate() {
  const previous = state.view;
  state.view = {"/knowledge": "knowledge", "/design": "design"}[location.pathname] || "chat";
  const showProject = state.view !== "chat";
  if (state.view !== "knowledge") {
    clearTimeout(state.nextDocumentLoad);
    if (inspectionDialog.open) inspectionDialog.close();
    if (createDialog.open) createDialog.close();
  }
  renderView();
  if (showProject && !projectDialog.open) projectDialog.showModal();
  if (!showProject && projectDialog.open) projectDialog.close();
  for (const button of projectButtons) {
    button.setAttribute("aria-expanded", String(button.dataset.projectView === state.view));
  }
  if (!showProject) updateComposer();
  for (const link of projectDialog.querySelectorAll("[data-view]")) {
    if (link.dataset.view === state.view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (showProject && previous !== state.view) projectDialog.querySelector(".project-body").scrollTop = 0;
  if (state.view === "knowledge" && previous !== state.view) {
    showLibraryImage();
    if (state.ready) loadDocuments();
  }
}

// 在同一个项目窗口内切换标签时替换历史记录，关闭窗口时可一次回到问答。
function goTo(path) {
  if (location.pathname !== path) {
    const projectPath = path === "/knowledge" || path === "/design";
    if (projectPath && projectDialog.open) history.replaceState(history.state, "", path);
    else history.pushState(projectPath ? {projectWindow: true} : null, "", path);
  }
  navigate();
}

for (const button of projectButtons) {
  button.addEventListener("click", () => {
    projectOpener = button;
    goTo("/" + button.dataset.projectView);
  });
}
projectDialog.addEventListener("close", () => {
  if (projectDialog.open || state.view === "chat") return;
  if (history.state?.projectWindow) history.back();
  else {
    history.replaceState(null, "", "/chat");
    navigate();
  }
  (projectOpener || $("open-project")).focus();
});

// 以下处理内置样例。用数组下标记录主题和题目，与线上知识库编号分开。
const sampleSelection = {group: 0, question: 0};

// 管理库、离线资料组都可以决定资料库封面，不修改问答页的选库和草稿。
function showLibraryImage(documentKey) {
  const name = state.ready ? state.datasets.find(item => item.id === state.libraryId)?.name
    : sampleGroups[sampleSelection.group].title;
  $("library-image").replaceChildren(missionPhoto(name, "library", documentKey));
}

// 更新按钮的选中状态，同时供读屏软件和 CSS 识别。
function updateSampleButtons(container, selected) {
  Array.from($(container).children).forEach((button, index) => {
    button.setAttribute("aria-pressed", String(index === selected));
  });
}

// 目录和文件名分别编码，让中文和空格可用于静态资源路径。
function sampleURL(group, file) {
  return "/static/samples/" + [group.title, file].map(encodeURIComponent).join("/");
}

// 样例文件按空行分段，段落下标需与 samples.js 的 source 对应。
async function readSample(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("样例文件读取失败。");
  return (await response.text()).trim().split(/\r?\n[ \t]*\r?\n/);
}

// 仅给符合 NASA 域名规则的来源行生成外链，切换文档时先清空旧链接。
function setSampleSource(id, paragraph = "") {
  const link = $(id);
  const url = paragraph.match(/^资料来源：(https:\/\/(?:[\w-]+\.)*nasa\.gov\/\S+)$/u)?.[1];
  if (url) link.href = url;
  else link.removeAttribute("href");
  link.hidden = !url;
}

// 先更新当前下载地址，异步读取完成后再核对地址，避免连点文件导致正文错位。
async function selectSampleFile(index) {
  updateSampleButtons("sample-files", index);
  const group = sampleGroups[sampleSelection.group];
  const file = group.files[index];
  if (!state.ready && state.view === "knowledge") showLibraryImage("CMS"[sampleSelection.group] + file.slice(0, 2));
  const url = sampleURL(group, file);
  const content = $("sample-document-body");
  content.textContent = "正在读取文档…";
  $("sample-document-title").textContent = file.replace(/^\d+ |\.[^.]+$/g, "");
  $("sample-document-meta").textContent = group.title + " / TXT";
  $("sample-download").href = url;
  setSampleSource("sample-source-link");
  try {
    const [title, ...paragraphs] = await readSample(url);
    if ($("sample-download").pathname !== url) return;
    $("sample-document-title").textContent = title;
    if (paragraphs.at(-1)?.startsWith("资料来源：")) {
      setSampleSource("sample-source-link", paragraphs.pop());
    }
    content.replaceChildren(...paragraphs.map(paragraph => node("p", paragraph)));
  } catch (error) {
    if ($("sample-download").pathname === url) content.textContent = error.message;
  }
}

// 换主题时重建文件按钮并打开首篇，只有通信组显示中继流程。
function selectSampleGroup(index) {
  sampleSelection.group = index;
  $("sample-relay").hidden = index !== 0;
  updateSampleButtons("sample-groups", index);
  $("sample-files").replaceChildren(...sampleGroups[index].files.map((file, fileIndex) => {
    const button = node("button", null, "sample-file");
    button.type = "button";
    const icon = node("span", null, "file-icon");
    icon.setAttribute("aria-hidden", "true");
    button.append(icon, node("span", file.replace(/^\d+ |\.[^.]+$/g, "")));
    button.addEventListener("click", () => selectSampleFile(fileIndex));
    return button;
  }));
  selectSampleFile(0);
}

// 预设答复取自样例表，引用则按下标从真实 TXT 读取；这条路径不生成新答案。
async function selectSampleQuestion(index) {
  sampleSelection.question = index;
  updateSampleButtons("sample-questions", index);
  const sample = sampleQuestions[index];
  const [groupIndex, fileIndex, ...paragraphIndexes] = sample.source;
  const group = sampleGroups[groupIndex];
  const file = group.files[fileIndex];
  const documentKey = "CMS"[groupIndex] + file.slice(0, 2);
  $("sample-image").replaceChildren(missionPhoto(group.title, "sample", documentKey));
  $("sample-question").textContent = sample.question;
  $("sample-answer").textContent = sample.answer;
  $("sample-citation-title").textContent = "资料摘录 · " + file;
  $("sample-citation").open = true;
  setSampleSource("sample-citation-link");
  const content = $("sample-citation-body");
  content.textContent = "正在读取原文…";
  try {
    const paragraphs = await readSample(sampleURL(group, file));
    if (sampleSelection.question === index) {
      content.textContent = paragraphIndexes.map(i => paragraphs[i]).join("\n\n");
      setSampleSource("sample-citation-link", paragraphs.at(-1));
    }
  } catch (error) {
    if (sampleSelection.question === index) content.textContent = error.message;
  }
}

// 初始化资料索引和问答索引。默认选择第一组资料及第一道题。
function setupSamples() {
  $("sample-groups").replaceChildren(...sampleGroups.map((group, index) => {
    const button = node("button", group.title, "sample-group");
    button.type = "button";
    button.addEventListener("click", () => selectSampleGroup(index));
    return button;
  }));
  $("sample-questions").replaceChildren(...sampleQuestions.map((sample, index) => {
    const button = node("button", null, "sample-question-button");
    button.type = "button";
    button.append(node("span", sample.topic, "sample-question-topic"), node("strong", sample.question));
    button.addEventListener("click", () => selectSampleQuestion(index));
    return button;
  }));
  selectSampleGroup(0);
  selectSampleQuestion(0);
}

// 站内切换保留页面状态，同时允许组合键在新标签页打开链接。
for (const link of document.querySelectorAll("[data-view]")) {
  link.addEventListener("click", event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    goTo(link.pathname);
  });
}
window.addEventListener("popstate", navigate);
$("refresh-libraries").addEventListener("click", () => loadDatasets());
$("refresh-documents").addEventListener("click", loadDocuments);
documentFilter.addEventListener("input", filterDocuments);
documentStatus.addEventListener("change", filterDocuments);
$("toggle-connection").addEventListener("click", () => {
  state.showConnection = !state.showConnection;
  renderView();
});
$("close-connection").addEventListener("click", () => {
  state.showConnection = false;
  renderView();
  $("toggle-connection").focus();
});
// 用户手动检查连接时重试拉取库列表，连接成功后自动切换到真实问答。
$("retry-connection").addEventListener("click", async () => {
  const result = $("connection-check-result");
  result.hidden = false;
  result.textContent = "正在检查连接…";
  await loadDatasets();
  const needsConfig = $("connection").dataset.state === "not_configured";
  result.textContent = needsConfig ? "还缺 RAGFlow 服务地址或 API 密钥，填好并重启后再检查。" : "";
  result.hidden = !needsConfig;
});
// 页面启动顺序。先决定视图，再准备样例，最后异步检查 RAGFlow。
navigate();
setupSamples();
loadDatasets();

// 以下只检索项目自带的公开文本，不创建会话，也不调用模型。
let archiveRevision = 0;
// 清空或修改搜索条件时递增版本号，旧请求即使后来返回也不会恢复过期结果。
function clearArchive() {
  archiveRevision += 1;
  $("archive-results").replaceChildren();
  $("archive-state").hidden = true;
  $("archive-clear").hidden = true;
}
$("archive-form").addEventListener("reset", clearArchive);
$("archive-input").addEventListener("input", clearArchive);
$("archive-scope").addEventListener("change", clearArchive);
// “跨库查原文”把关键词 q 与范围 scope 发给本地 BM25，返回整篇原文与出处。
$("archive-form").addEventListener("submit", async event => {
  event.preventDefault();
  clearArchive();
  const revision = archiveRevision;
  const q = $("archive-input").value.trim();
  const label = $("archive-state");
  label.hidden = false;
  label.textContent = q ? "正在检索内置资料…" : "请输入检索关键词。";
  if (!q) return;
  $("archive-clear").hidden = false;
  const params = new URLSearchParams({q, scope: $("archive-scope").value});
  try {
    const hits = await api("archive/search?" + params);
    if (revision !== archiveRevision) return;
    label.textContent = hits.length ? "按相关度列出 " + hits.length + " 份资料，最多显示 5 份" : "没有匹配的资料，请尝试其他关键词或切换主题。";
    // 用可折叠的原文卡片展示每个命中，默认展开排名最高的一份。
    for (const hit of hits) {
      const row = node("details", null, "archive-hit");
      const title = node("summary", hit.title);
      title.append(node("small", hit.library + " · " + hit.key));
      row.append(title, ...hit.paragraphs.map(value => node("p", value)));
      if (hit.source) {
        const source = node("a", "查看 NASA 原始资料 ↗", "text-link");
        source.href = hit.source;
        source.target = "_blank";
        source.rel = "noopener";
        row.append(source);
      }
      $("archive-results").append(row);
    }
    if (hits.length) $("archive-results").firstChild.open = true;
  } catch (error) {
    if (revision === archiveRevision) label.textContent = error.message;
  }
});
