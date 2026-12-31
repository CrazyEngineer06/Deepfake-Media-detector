"use strict";

const MAX_BYTES = 20 * 1024 * 1024;
const TYPES = ["image/jpeg", "image/png", "image/webp"];
const VERDICTS = {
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
const PROBLEMS = {
  413: ["This photo is too large", "Use a photo under 20 MB and 50 megapixels."],
  415: ["This file type does not work", "Use a JPEG, PNG or WebP photo."],
  429: ["Too many checks in a row", "Wait a minute, then try again."],
  503: ["The checker is not ready", "Make sure Docker Desktop and the database are running, then try again."],
};

const $ = (id) => document.getElementById(id);
let current = 0; // the newest check; answers to older ones are ignored
let photoUrl = null;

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

function showScore(score) {
  $("scale").hidden = score.probability === null || !score.band_limits;
  if ($("scale").hidden) return;
  const [low, high] = score.band_limits;
  const scale = $("scale").style;
  scale.setProperty("--low", `${low * 100}%`);
  scale.setProperty("--middle", `${(high - low) * 100}%`);
  // Near the ends, move the label inwards but keep the pointer exact.
  const p = score.probability;
  scale.setProperty("--nudge", p < 0.2 ? "calc(50% - 2px)" : p > 0.8 ? "calc(-50% + 2px)" : "0");
  const percent = p > 0.99 ? "over 99%" : p < 0.01 ? "under 1%" : `${Math.round(p * 100)}%`;
  $("score-text").textContent = `AI score ${percent}`;
  scale.setProperty("--at", "0%");
  requestAnimationFrame(() => requestAnimationFrame(() => scale.setProperty("--at", `${p * 100}%`)));
}

function showReport(body) {
  const { result, explanation, limitations } = body;
  const score = result.scores[0];
  const verdict = VERDICTS[result.verdict_band];
  const skipped = score.probability === null; // no usable face, so no score
  $("verdict").textContent = verdict.title;
  $("meaning").textContent = skipped ? "This photo could not be judged." : verdict.meaning;
  fillList($("reasons"), result.uncertainty.reasons);
  fillList($("limitations"), limitations);
  $("evidence").hidden = score.question !== "person_generated";
  const heatmap = explanation.heatmap_url;
  $("heatmap").hidden = $("slider").hidden = $("heatmap-note").hidden = !heatmap;
  if (heatmap) $("heatmap").src = heatmap;
  show("report");
  document.body.dataset.verdict = verdict.style; // rolls the backdrop down
  showScore(score);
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
    if (id === current) showProblem("The checker did not answer", "Make sure the server is running, then try again.");
  }
}

async function loadRecent() {
  try {
    const response = await fetch("/api/v1/analysis/history?modality=image&limit=6");
    if (!response.ok) return;
    const { items } = await response.json();
    $("rows").replaceChildren(
      ...items.filter((item) => item.verdict_band).map((item) => {
        const row = document.createElement("tr");
        const verdict = VERDICTS[item.verdict_band];
        const time = new Date(item.created_at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
        for (const text of [item.original_filename ?? "Unnamed photo", verdict.short, time]) {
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
  if (file) check(file);
});
addEventListener("paste", (event) => {
  const [file] = event.clipboardData.files;
  if (file) check(file);
});

loadRecent();
