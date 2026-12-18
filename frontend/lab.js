import {notes} from "./notes.js";

const el = id => document.getElementById(id);
const names = {bm25: "BM25", dense: "Dense", rrf: "Equal fusion", adaptive: "Adaptive fusion"};
const groups = {F: "Français", E: "English", T: "中文 · 术语", P: "中文 · 口语", D: "中文 · 细节"};
let data, bank, method = "adaptive", pending;

function node(tag, text, className) {
  const item = document.createElement(tag);
  item.textContent = text;
  if (className) item.className = className;
  return item;
}

function read(key) {
  const panel = el("evidence");
  panel.replaceChildren();
  for (const control of el("matches").querySelectorAll("button")) {
    control.setAttribute("aria-pressed", String(control.dataset.key === key));
  }
  if (!key) {
    panel.append(node("h2", "No matching terms"),
      node("p", data.mode === "lexical" ? "Try an instrument name such as PIXL, or select a benchmark question." :
        "Choose Dense or a fusion method to see matches across languages."));
    return;
  }
  const doc = data.documents[key];
  const [title, summary] = notes[key];
  const flag = key === data.target ? "   /   Target document" : "   /   Source document";
  const fr = node("p", summary, "summary");
  fr.lang = "fr";
  const zh = node("div", "", "original");
  zh.lang = "zh";
  zh.append(node("h3", doc.title), ...doc.paragraphs.map(text => node("p", text)));
  const source = node("a", "View NASA / JPL source ↗");
  source.href = doc.source;
  source.target = "_blank";
  source.rel = "noopener noreferrer";
  panel.append(node("div", key + flag, "kicker"), node("h2", title),
    node("h3", "Résumé en français", "minor"), fr, zh, source);
}

function selectMethod(next) {
  method = next;
  for (const button of el("methods").children) {
    button.setAttribute("aria-pressed", String(button.dataset.method === method));
  }
  const hits = data.rankings[method];
  el("matches").replaceChildren();
  el("ranking").textContent = names[method] + " results";
  el("total").textContent = method === "adaptive" ? Math.round(100 * data.weight) + "% BM25 weight" : hits.length + " shown";
  hits.forEach((key, i) => {
    const btn = node("button", "");
    btn.dataset.key = key;
    btn.append(node("span", String(i+1).padStart(2, "0"), "number"),
      node("span", notes[key][0]), node("span", key, "doc"));
    btn.onclick = () => read(key);
    el("matches").append(btn);
  });
  read(hits[0]);
}

async function run() {
  const query = el("query").value.trim();
  if (!query) return;
  pending?.abort();
  const request = pending = new AbortController();
  el("status").textContent = "Searching…";
  el("workspace").hidden = true;
  try {
    const result = await fetch("/api/compare", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({query}), signal: request.signal});
    const response = await result.json();
    if (!result.ok) throw new Error(response.detail || "Search unavailable.");
    if (pending !== request) return;
    data = response;
    el("examples").value = data.example || "";
    el("rankLabel").textContent = data.target ? "Target " + data.target + " · rank in top 5" : "Custom query";
    el("status").textContent = {
      replay: "Benchmark replay · Saved cosine scores and live BM25 rankings. Select a method below.",
      lexical: "BM25 only · Choose an example to compare all methods, or enable local embeddings.",
      live: "Live search · Embeddings computed by local Ollama."
    }[data.mode];
    el("methods").replaceChildren();
    for (const [name, ids] of Object.entries(data.rankings)) {
      const rank = ids.indexOf(data.target) + 1;
      const button = node("button", names[name]);
      button.dataset.method = name;
      const text = !data.target ? ids.length + " hits" : rank ? "#" + rank : "Miss";
      button.append(node("strong", text, rank ? "hit" : ""));
      button.onclick = () => selectMethod(name);
      el("methods").append(button);
    }
    if (data.mode === "lexical") method = "bm25";
    selectMethod(method);
    el("workspace").hidden = false;
  } catch (error) {
    if (error.name !== "AbortError") el("status").textContent = error.message;
  }
}

function resizeQuery() {
  const field = el("query");
  field.style.height = "auto";
  field.style.height = field.scrollHeight + "px";
}

el("query").onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    el("search").requestSubmit();
  }
};
window.addEventListener("resize", resizeQuery);

function choose() {
  if (!el("examples").value) {
    el("query").value = "";
    el("query").dispatchEvent(new Event("input"));
    el("query").focus();
    return;
  }
  el("query").value = bank[el("examples").value];
  resizeQuery();
  if (method === "bm25" && data?.mode === "lexical") method = "adaptive";
  run();
}

el("about").onclick = () => el("info").showModal();
el("search").onsubmit = event => { event.preventDefault(); run(); };
el("examples").onchange = choose;
el("query").oninput = () => {
  resizeQuery();
  pending?.abort();
  el("examples").value = "";
  el("workspace").hidden = true;
  el("status").textContent = "Press Search to rank the archive.";
};

try {
  const response = await fetch("/api/examples");
  if (!response.ok) throw new Error("Could not load benchmark data.");
  bank = (await response.json()).questions;
  const menu = el("examples");
  menu.replaceChildren(new Option("Custom query", ""));
  for (const [suffix, label] of Object.entries(groups)) {
    const section = document.createElement("optgroup");
    section.label = label;
    for (const [id, question] of Object.entries(bank)) {
      if (id.endsWith(suffix)) section.append(new Option(id + "  ·  " + question, id));
    }
    menu.append(section);
  }
  menu.disabled = document.querySelector(".run").disabled = false;
  menu.value = "C02F";
  choose();
} catch (error) {
  el("status").textContent = error.message;
}
