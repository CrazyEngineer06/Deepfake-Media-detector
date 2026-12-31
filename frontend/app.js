"use strict";

const MAX_BYTES = 20 * 1024 * 1024;
const TYPES = ["image/jpeg", "image/png", "image/webp"];
const MODES = {
  photo: {
    question: "Is this person real?",
    tagline: "Check a photo for signs that AI made the person in it.",
    working: "Checking the photo",
    low: "Real",
    item: "Photo",
    modality: "image",
  },
  writing: {
    question: "Did a person write this?",
    tagline: "Check English text for signs that AI wrote it.",
    working: "Checking the text",
    low: "Person",
    item: "Text",
    modality: "text",
  },
};
const TEXT_VERDICTS = {
  likely_authentic: {
    title: "Likely written by a person",
    short: "Likely human",
    style: "real",
    meaning: "The check found no clear signs of AI. This is not proof: text from newer AI tools, or AI text that was reworded, can also end up here.",
  },
  inconclusive: {
    title: "Can’t tell",
    short: "Can’t tell",
    style: "unsure",
    meaning: "The signs are not strong enough either way. Treat this text as neither human nor AI.",
  },
  likely_manipulated: {
    title: "Likely AI-\u2060written",
    short: "Likely AI",
    style: "ai",
    meaning: "The wording closely matches AI-written text. This is a hint, not proof. Do not accuse anyone based on this alone.",
  },
};
const PHOTO_VERDICTS = {
  likely_authentic: {
    title: "Likely a real person",
    short: "Likely real",
    style: "real",
    meaning: "The check found no clear signs of AI. This is not proof: people made by AI tools it does not know can also end up here.",
  },
  inconclusive: {
    title: "Can’t tell",
    short: "Can’t tell",
    style: "unsure",
    meaning: "The signs are not strong enough either way. Treat this photo as neither real nor AI.",
  },
  likely_manipulated: {
    title: "Likely AI-\u2060generated", // the invisible joiner keeps it on one line
    short: "Likely AI",
    style: "ai",
    meaning: "The person closely matches patterns seen in AI-made people. This is a strong hint, not proof.",
  },
};
const TEXT_PROBLEMS = {
  413: ["This text is too long", "Use at most 50,000 characters. Check a longer text in parts."],
  415: ["This file type does not work", "Use a plain text file (.txt), or copy the text and paste it."],
  422: ["There is no text to check", "Paste some text, then try again."],
};
const PROBLEMS = {
  413: ["This photo is too large", "Use a photo under 20 MB and 50 megapixels."],
  415: ["This file type does not work", "Use a JPEG, PNG or WebP photo."],
  429: ["Too many checks in a row", "Wait a minute, then try again."],
  503: ["The checker is not ready", "Make sure Docker Desktop and the database are running, then try again."],
};

const NO_ANSWER = ["The checker did not answer", "Make sure the server is running, then try again."];

const $ = (id) => document.getElementById(id);
let current = 0; // the newest check; answers to older ones are ignored
let photoUrl = null;
let mode = "photo";
const verdicts = () => (mode === "photo" ? PHOTO_VERDICTS : TEXT_VERDICTS);

function show(panel) {
  for (const id of ["intro", "working", "problem", "report"]) $(id).hidden = id !== panel;
  if (panel !== "report") delete document.body.dataset.verdict; // take the coloured backdrop away
}

function showProblem(title, text) {
  $("problem-title").textContent = title;
  $("problem-text").textContent = text;
  show("problem");
}

function fillList(list, items) {
  list.replaceChildren(
    ...items.map((text) => Object.assign(document.createElement("li"), { textContent: text })),
  );
}

/** Where a score lies when each of the three zones takes a third of the scale. */
function evenPosition(score) {
  const strength = (p) => Math.log(Math.max(p, 1e-4) / Math.max(1 - p, 1e-4));
  const [x, low, high] = [score.probability, ...score.band_limits].map(strength);
  const share = (from, to) => Math.min(1, Math.max(0, (x - from) / (to - from)));
  if (x < low) return share(low - 6, low) / 3;
  if (x <= high) return (1 + share(low, high)) / 3;
  return (2 + share(high, strength(1))) / 3;
}

function showScore(score) {
  $("scale").hidden = score.probability === null || !score.band_limits;
  if ($("scale").hidden) return;
  // For text the upper limit is close to 100%, so percentages would hide the AI zone.
  // It gets three equal zones instead, and no number.
  const even = score.question === "text_generated";
  const [low, high] = even ? [1 / 3, 2 / 3] : score.band_limits;
  const scale = $("scale").style;
  scale.setProperty("--low", `${low * 100}%`);
  scale.setProperty("--middle", `${(high - low) * 100}%`);
  // Near the ends, move the label inwards but keep the pointer exact.
  const p = even ? evenPosition(score) : score.probability;
  scale.setProperty("--nudge", p < 0.2 ? "calc(50% - 2px)" : p > 0.8 ? "calc(-50% + 2px)" : "0");
  const percent = p > 0.99 ? "over 99%" : p < 0.01 ? "under 1%" : `${Math.round(p * 100)}%`;
  $("score-text").textContent = even ? "This text" : `AI score ${percent}`;
  scale.setProperty("--at", "0%");
  requestAnimationFrame(() => requestAnimationFrame(() => scale.setProperty("--at", `${p * 100}%`)));
}

function showReport(body) {
  const { result, explanation, limitations } = body;
  const score = result.scores[0];
  const verdict = verdicts()[result.verdict_band];
  const skipped = score.probability === null; // no usable face, so no score
  $("verdict").textContent = verdict.title;
  $("meaning").textContent = skipped ? `This ${mode === "photo" ? "photo" : "text"} could not be judged.` : verdict.meaning;
  fillList($("reasons"), result.uncertainty.reasons);
  fillList($("limitations"), limitations);
  for (const note of document.querySelectorAll("[data-for]")) note.hidden = note.dataset.for !== score.question;
  const heatmap = explanation.heatmap_url;
  $("heatmap").hidden = $("slider").hidden = $("heatmap-note").hidden = !heatmap;
  if (heatmap) $("heatmap").src = heatmap;
  showFacts(explanation.statistics);
  show("report");
  document.body.dataset.verdict = verdict.style; // rolls the backdrop down
  showScore(score);
}

function showFacts(facts) {
  $("facts").hidden = !facts;
  if (!facts) return;
  const rows = [
    ["Words", facts.words],
    ["Words per sentence", `${facts.words_per_sentence}, varying by ${facts.sentence_length_spread}`],
    ["Different words in the first 100", facts.different_words_in_first_100 ?? "Text too short"],
  ];
  $("facts").replaceChildren(
    ...rows.flatMap(([name, value]) => [
      Object.assign(document.createElement("dt"), { textContent: name }),
      Object.assign(document.createElement("dd"), { textContent: value }),
    ]),
  );
}

/** The checked text, with each scored sentence in the colour of its own result. */
function showText(text, body) {
  // The server counts characters, JavaScript counts UTF-16 units: an emoji is one against two.
  const characters = Array.from(text);
  const limits = body.result.scores[0].band_limits;
  const parts = [];
  let end = 0;
  for (const passage of body.explanation.passages ?? []) {
    parts.push(characters.slice(end, passage.start).join(""));
    const mark = document.createElement("mark");
    mark.className = passage.probability > limits[1] ? "ai" : passage.probability < limits[0] ? "real" : "unsure";
    mark.textContent = characters.slice(passage.start, passage.end).join("");
    parts.push(mark);
    end = passage.end;
  }
  $("read").replaceChildren(...parts, characters.slice(end).join(""));
  $("passage-note").hidden = !body.explanation.passages?.length;
  $("sheet").hidden = true;
  $("read").hidden = $("edit-text").hidden = false;
  $("read").scrollTop = 0;
}

function editText() {
  current++;
  $("sheet").hidden = false;
  $("read").hidden = $("edit-text").hidden = true;
  show("intro");
  $("text").focus();
  $("text").select();
}

async function checkText() {
  const id = ++current;
  const text = $("text").value;
  if (!text.trim()) return showProblem(...TEXT_PROBLEMS[422]);
  show("working");
  try {
    const response = await fetch("/api/v1/detect/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const body = await response.json();
    if (id !== current) return;
    if (!response.ok) {
      const known = TEXT_PROBLEMS[response.status] ?? PROBLEMS[response.status];
      return showProblem(...(known ?? ["The text could not be checked", body.error?.message ?? "Try again."]));
    }
    showText(text, body);
    showReport(body);
    loadRecent();
  } catch {
    if (id === current) showProblem(...NO_ANSWER);
  }
}

function countWords() {
  const words = $("text").value.split(/\s+/).filter(Boolean).length;
  $("count").textContent = `${words.toLocaleString()} ${words === 1 ? "word" : "words"}`;
}

async function openTextFile(file) {
  const id = ++current;
  $("sheet").hidden = false;
  $("read").hidden = $("edit-text").hidden = true;
  if (file.size > 200_000) return showProblem(...TEXT_PROBLEMS[413]);
  try {
    const bytes = await file.arrayBuffer();
    const text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    if (id !== current) return;
    if (text.includes("\0")) throw new TypeError("binary file");
    $("text").value = text;
    countWords();
    checkText();
  } catch {
    if (id === current) showProblem(...TEXT_PROBLEMS[415]);
  }
}

function setMode() {
  current++; // an answer for the other mode must not appear here
  mode = location.hash === "#writing" ? "writing" : "photo";
  const words = MODES[mode];
  const photo = mode === "photo";
  document.body.dataset.mode = mode;
  document.title = `${words.question} AI check`;
  $("question").textContent = words.question;
  $("tagline").textContent = words.tagline;
  $("working-title").textContent = words.working;
  $("low-name").textContent = words.low;
  $("item-name").textContent = words.item;
  for (const name of ["photo", "writing"]) {
    if (name === mode) $(`to-${name}`).setAttribute("aria-current", "page");
    else $(`to-${name}`).removeAttribute("aria-current");
  }
  clearHeatmap();
  $("heatmap-note").hidden = $("passage-note").hidden = true;
  $("figure").hidden = $("controls").hidden = true;
  $("read").hidden = $("edit-text").hidden = true;
  $("drop").hidden = !photo;
  $("file").disabled = !photo;
  $("sheet").hidden = photo;
  show("intro");
  $("recent").hidden = true;
  loadRecent();
}

/** A dropped or pasted file decides the mode itself. */
function checkFile(file) {
  const isText = file.type === "text/plain" || /\.txt$/i.test(file.name);
  const wanted = isText ? "writing" : "photo";
  if (wanted !== mode && (isText || file.type.startsWith("image/"))) {
    history.replaceState(null, "", `#${wanted}`);
    setMode();
  }
  if (mode === "photo") check(file);
  else openTextFile(file);
}

function clearHeatmap() {
  $("heatmap").hidden = $("slider").hidden = true;
  $("heatmap").removeAttribute("src");
}

async function check(file) {
  const id = ++current;
  clearHeatmap();
  const rejected = file.type && !TYPES.includes(file.type) ? 415 : file.size > MAX_BYTES ? 413 : null;
  if (rejected) {
    $("drop").hidden = false; // do not leave the previous photo next to this message
    $("figure").hidden = $("controls").hidden = true;
    return showProblem(...PROBLEMS[rejected]);
  }

  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = URL.createObjectURL(file);
  $("preview").src = photoUrl;
  $("drop").hidden = true;
  $("figure").hidden = $("controls").hidden = false;
  show("working");

  const form = new FormData();
  form.append("file", file, file.name || "pasted-photo");
  try {
    const response = await fetch("/api/v1/detect/image", { method: "POST", body: form });
    const body = await response.json();
    if (id !== current) return;
    if (!response.ok) {
      const known = PROBLEMS[response.status];
      return showProblem(...(known ?? ["The photo could not be checked", body.error?.message ?? "Try again."]));
    }
    showReport(body);
    loadRecent();
  } catch {
    if (id === current) showProblem(...NO_ANSWER);
  }
}

async function loadRecent() {
  const asked = mode;
  try {
    const response = await fetch(`/api/v1/analysis/history?modality=${MODES[mode].modality}&limit=6`);
    if (!response.ok) return;
    const { items } = await response.json();
    if (asked !== mode) return;
    $("rows").replaceChildren(
      ...items.filter((item) => item.verdict_band).map((item) => {
        const row = document.createElement("tr");
        const verdict = verdicts()[item.verdict_band];
        const time = new Date(item.created_at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
        for (const text of [item.original_filename ?? (mode === "photo" ? "Unnamed photo" : "Pasted text"), verdict.short, time]) {
          row.insertCell().textContent = text;
        }
        row.cells[1].className = verdict.style;
        return row;
      }),
    );
    $("recent").hidden = !$("rows").children.length;
  } catch {
    // The list is optional; checking photos still works without it.
  }
}

$("file").addEventListener("change", (event) => {
  const [file] = event.target.files;
  event.target.value = ""; // so that choosing the same file again works
  if (file) check(file);
});
$("opacity").addEventListener("input", (event) => {
  $("heatmap").style.opacity = event.target.value / 100;
});
$("heatmap").style.opacity = 0.75;

// The whole window accepts drops, so a near miss does not open the photo in the browser.
let depth = 0;
addEventListener("dragenter", () => $("stage").classList.toggle("over", ++depth > 0));
addEventListener("dragleave", () => $("stage").classList.toggle("over", --depth > 0));
addEventListener("dragover", (event) => event.preventDefault());
addEventListener("drop", (event) => {
  event.preventDefault();
  depth = 0;
  $("stage").classList.remove("over");
  const [file] = event.dataTransfer.files;
  if (file) checkFile(file);
});
addEventListener("paste", (event) => {
  const [file] = event.clipboardData.files;
  if (file && event.target !== $("text")) checkFile(file);
});
$("text").addEventListener("input", countWords);
$("sheet").addEventListener("submit", (event) => {
  event.preventDefault();
  checkText();
});
$("text-file").addEventListener("change", (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (file) openTextFile(file);
});
$("edit-text").addEventListener("click", editText);
addEventListener("hashchange", setMode);

setMode();
