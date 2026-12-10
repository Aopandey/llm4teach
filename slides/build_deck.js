"use strict";
/*
 * Builds the first draft of the research-pathway seminar on the LLM4Teach re-implementation:
 * slides/LLM4Teach_seminar_draft.pptx = 14 timed main slides with speaker notes, a divider, 13 backup slides.
 * The final 18-slide deck (slides/LLM4Teach_seminar.pptx) was revised by hand from this draft.
 *
 *   cd slides && npm install
 *   NODE_PATH=node_modules node build_deck.js <pptx skill>/scripts    # the skill's apply_theme.js sets the colours
 *
 * Numbers come from results/summary/table3_lr.md and comparisons.csv, results/llm_solely_*.csv,
 * results/teacher_cache/ and PROGRESS.md (Habitat Tier 1). Figures are the project's own PNGs.
 */
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");

const ROOT = path.resolve(__dirname, "..");
const FIG = (name) => path.join(ROOT, "results", "summary", `${name}.png`);
const ASSET = (name) => path.join(__dirname, "assets", name);
// The final deck, LLM4Teach_seminar.pptx, was revised by hand in PowerPoint; this rebuilds only the first draft.
const OUT = path.join(__dirname, "LLM4Teach_seminar_draft.pptx");
const SKILL_SCRIPTS = process.argv[2] || process.env.PPTX_SKILL_SCRIPTS;

const THEME = {
  name: "LLM4Teach Seminar",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "17202B", lt1: "FFFFFF", dk2: "3C4652", lt2: "EEF1F5",
    // accents = the method colours of every project figure (blue student, orange HRL, aqua PPO, ...)
    accent1: "2A78D6", accent2: "EB6834", accent3: "1BAF7A", accent4: "EDA100", accent5: "E87BA4", accent6: "8A8984",
    hlink: "2A78D6", folHlink: "6B4FA0",
  },
};
const HEX = THEME.colors;
const TINT = { blue: "E4EEFA", orange: "FCE8DF", aqua: "DDF3EA" };
const MUTED = "5E6670";          // captions on white, 5.9:1
const DARK_MUTED = "B9C3CF";     // secondary text on the dark slides
const DARK_KICKER = "7FB2F0";
const RULE = "D5DAE1";           // table borders
const HEAD = "+mj-lt";           // theme heading font (Cambria)
const BODY = "+mn-lt";           // theme body font (Calibri)
const MATH = "Cambria Math";

const W = 13.333, MX = 0.6, CW = W - 2 * MX;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "LLM4Teach, re-implemented with small open LLMs";
pres.subject = "CS 5100 research pathway seminar";
pres.author = "Avinash Pandey";
const C = pres.SchemeColor;
const sh = pres.shapes;

// ---------- small helpers ----------
const r = (text, options = {}) => ({ text, options });

/** "π_T(a|s)" -> runs with sub/superscripts: x_k, x_{abc}, x^t, x^{abc}. */
function eq(s, o = {}) {
  const runs = [];
  let buf = "";
  const push = (text, extra = {}) => { if (text) runs.push(r(text, { fontFace: MATH, ...o, ...extra })); };
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch !== "_" && ch !== "^") { buf += ch; continue; }
    push(buf);
    buf = "";
    let part;
    if (s[i + 1] === "{") { const j = s.indexOf("}", i + 2); part = s.slice(i + 2, j); i = j; } else { part = s[i + 1]; i += 1; }
    push(part, ch === "_" ? { subscript: true } : { superscript: true });
  }
  push(buf);
  return runs;
}

/** Paragraph list -> one run array. Each item: string | run[] | {runs, opts}. */
function paras(list, common = {}) {
  const out = [];
  list.forEach((p, i) => {
    const item = typeof p === "string" || Array.isArray(p) ? { runs: p } : p;
    const runs = typeof item.runs === "string" ? [r(item.runs)] : item.runs;
    runs.forEach((run, j) => {
      const o = { ...common, ...(item.opts || {}), ...run.options };
      if (j > 0) delete o.bullet; // pptxgenjs starts a new paragraph at every run that has `bullet`
      if (j === runs.length - 1 && i < list.length - 1) o.breakLine = true;
      out.push({ text: run.text, options: o });
    });
  });
  return out;
}
const bulleted = (list, space = 6) => paras(list, { bullet: { indent: 14 }, paraSpaceAfter: space });

function text(slide, runs, o) {
  slide.addText(runs, { isTextBox: true, margin: 0, valign: "top", fontSize: 14, color: C.text1, ...o });
}

function box(slide, x, y, w, h, fill, name, line) {
  slide.addShape(sh.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.08, fill: { color: fill },
    line: line ? { color: line, width: 1.25 } : { type: "none" }, objectName: name,
  });
}

async function iconPng(Icon) {
  const svg = renderToStaticMarkup(React.createElement(Icon, { color: "#FFFFFF", size: 256 }));
  return "image/png;base64," + (await sharp(Buffer.from(svg)).png().toBuffer()).toString("base64");
}
const ICON = {};
function iconCircle(slide, key, x, y, d, fill, name) {
  slide.addShape(sh.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" }, objectName: `${name} circle` });
  const p = d * 0.26;
  slide.addImage({ data: ICON[key], x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, objectName: `${name} icon`, altText: `${name} icon` });
}

function figure(slide, name, x, y, w, h, alt) {
  slide.addImage({ path: FIG(name), x, y, w, h, objectName: name, altText: alt });
}

function caption(slide, s, x, y, w, h, o = {}) {
  text(slide, s, { x, y, w, h, fontSize: 12, color: MUTED, ...o });
}

/** Stat tile: big number over a label. */
function stat(slide, x, y, w, h, value, label, fill, name, o = {}) {
  box(slide, x, y, w, h, fill, `${name} tile`);
  text(slide, value, { x: x + 0.15, y: y + 0.12, w: w - 0.3, h: h * 0.5, fontSize: o.size || 32, bold: true, fontFace: HEAD, align: "center", valign: "middle" });
  text(slide, label, { x: x + 0.12, y: y + h * 0.58, w: w - 0.24, h: h * 0.38, fontSize: o.labelSize || 12, color: C.text2, align: "center" });
}

const tableBase = { fontSize: 14, color: HEX.dk1, valign: "middle", border: { type: "solid", pt: 0.75, color: RULE }, autoPage: false };
const head = (s, o = {}) => ({ text: s, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk1 }, ...o } });
const cell = (s, o = {}) => ({ text: s, options: o });

const chartText = {
  titleFontFace: BODY, titleFontSize: 14, titleColor: HEX.dk1,
  catAxisLabelFontFace: BODY, catAxisLabelFontSize: 13, catAxisLabelColor: HEX.dk2,
  valAxisLabelFontFace: BODY, valAxisLabelFontSize: 11, valAxisLabelColor: MUTED,
  legendFontFace: BODY, legendFontSize: 12, legendColor: HEX.dk2,
  dataLabelFontFace: BODY, dataLabelFontSize: 11, dataLabelColor: HEX.dk1,
  valGridLine: { color: "E4E3DF", size: 0.75 }, catGridLine: { style: "none" },
  valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0%",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%",
  barDir: "col", barGrouping: "clustered", barGapWidthPct: 70, showLegend: true, legendPos: "b", showTitle: true,
};
const TASKS = ["SimpleDoorKey", "ColoredDoorKey", "LavaDoorKey", "DivergedDoorKey"];

function notes(slide, timing, body) {
  slide.addNotes(`${timing}\n\n${body.trim().replace(/\n\s+/g, "\n")}`);
}

// ---------- layouts ----------
function defineLayouts() {
  const footer = (label) => ({ text: { text: label, options: { x: MX, y: 7.02, w: 8.5, h: 0.3, fontSize: 10, color: MUTED, margin: 0 } } });
  const slideNumber = { x: W - MX - 0.8, y: 7.02, w: 0.8, h: 0.3, fontSize: 10, color: MUTED, align: "right" };
  const kicker = (color) => ({ placeholder: { options: { name: "kicker", type: "body", x: MX, y: 0.34, w: 9.6, h: 0.3, fontSize: 12, bold: true, color, margin: 0 }, text: "" } });
  const title = { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.64, w: CW, h: 0.72, fontSize: 34, bold: true, color: C.text1, fontFace: HEAD, align: "left", valign: "top", margin: 0 }, text: "" } };

  pres.defineSlideMaster({
    title: "CONTENT", background: { color: "FFFFFF" },
    objects: [kicker(C.accent1), title, footer("LLM4Teach re-implementation · CS 5100 research pathway")],
    slideNumber,
  });
  pres.defineSlideMaster({
    title: "BACKUP", background: { color: "FFFFFF" },
    objects: [
      kicker(C.accent1), title, footer("Backup for Q&A · LLM4Teach re-implementation"),
      { rect: { x: W - MX - 1.15, y: 0.3, w: 1.15, h: 0.34, fill: { color: HEX.lt2 }, rectRadius: 0.08 } },
      { text: { text: "BACKUP", options: { x: W - MX - 1.15, y: 0.3, w: 1.15, h: 0.34, fontSize: 11, bold: true, color: HEX.dk2, align: "center", valign: "middle", margin: 0 } } },
    ],
    slideNumber,
  });
  const dark = (name, kickerY, titleOpts) => pres.defineSlideMaster({
    title: name, background: { color: HEX.dk1 },
    objects: [
      { placeholder: { options: { name: "kicker", type: "body", x: MX, y: kickerY, w: 8.6, h: 0.4, fontSize: 14, bold: true, color: DARK_KICKER, margin: 0 }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", fontFace: HEAD, bold: true, color: C.background1, align: "left", valign: "top", margin: 0, ...titleOpts }, text: "" } },
    ],
    slideNumber: { ...slideNumber, color: DARK_MUTED },
  });
  dark("TITLE_DARK", 1.2, { x: MX, y: 1.7, w: 8.6, h: 2.0, fontSize: 40 });
  dark("CLOSING_DARK", 0.4, { x: MX, y: 0.8, w: CW, h: 0.85, fontSize: 36 });
}

function content(section, kick, title, master = "CONTENT") {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  s.addText(kick, { placeholder: "kicker", bullet: false });
  s.addText(title, { placeholder: "title" });
  return s;
}

// ---------- main slides ----------
function slideTitle() {
  pres.addSection({ title: "Introduction" });
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
  s.addText("PAPER RE-IMPLEMENTATION SEMINAR", { placeholder: "kicker", bullet: false });
  s.addText("LLM4Teach, re-implemented with small open LLMs", { placeholder: "title" });
  text(s, paras([
    [r("Zhou, Hu, Zhao, Zhang & Liu, "), r("Large Language Model as a Policy Teacher for Training Reinforcement Learning Agents", { italic: true }), r(", IJCAI 2024")],
  ]), { x: MX, y: 3.85, w: 8.4, h: 1.0, fontSize: 18, color: DARK_MUTED });
  text(s, "Avinash Pandey", { x: MX, y: 5.45, w: 8.4, h: 0.45, fontSize: 22, bold: true, fontFace: HEAD, color: "FFFFFF" });
  text(s, "CS 5100 · Research-intensive pathway · December 9, 2026", { x: MX, y: 6.0, w: 8.4, h: 0.4, fontSize: 14, color: DARK_MUTED });
  // teacher -> skills -> student chain
  const cx = 11.05, d = 0.95;
  [["comments", "Qwen3 teacher, 1.7B–8B", 1.25, HEX.dk2], ["tools", "Hand-built skills", 3.15, HEX.dk2], ["grad", "Small RL student", 5.05, HEX.accent1]]
    .forEach(([icon, label, y, fill], i) => {
      iconCircle(s, icon, cx - d / 2, y, d, fill, label);
      text(s, label, { x: cx - 1.3, y: y + d + 0.08, w: 2.6, h: 0.35, fontSize: 14, color: "FFFFFF", align: "center" });
      if (i < 2) s.addShape(sh.LINE, { x: cx, y: y + d + 0.5, w: 0, h: 0.42, line: { color: DARK_MUTED, width: 1.5, endArrowType: "triangle" }, objectName: "chain arrow" });
    });
  notes(s, "[0:00–0:20 · 20 s] TITLE", `
    Good afternoon, I'm Avinash Pandey. My paper is LLM4Teach, "Large Language Model as a Policy Teacher for Training RL Agents", IJCAI 2024.
    I re-implemented it from scratch with small open Qwen3 teachers instead of the paper's 130-billion-parameter ChatGLM.
    I'll show what reproduced, what didn't, and what I learned from the difference.`);
}

function slideMotivation() {
  const s = content("Introduction", "MOTIVATION", "Neither an LLM nor RL alone solves it");
  const y = 1.6, h = 3.3, gap = 0.3, w = (CW - gap) / 2;
  const cards = [
    [MX, "An LLM acting alone", "comments", HEX.dk2,
      ["Knows the plan: explore, get the key, open the door", "Not grounded: wrong-colour keys, walks into lava", "Costly: a 130B model queried at every step"],
      "37–47%", "success of ChatGLM-turbo alone on DivergedDoorKey and ColoredDoorKey (paper)"],
    [MX + w + gap, "RL from scratch", "robot", HEX.accent3,
      ["Learns the task itself; runs as a tiny network", "Sparse reward: nothing until the door opens", "Sample-hungry: flat PPO barely learns"],
      "2–10%", "success of PPO on the four DoorKey tasks (paper)"],
  ];
  for (const [x, title, icon, fill, items, big, label] of cards) {
    box(s, x, y, w, h, C.background2, `${title} card`);
    iconCircle(s, icon, x + 0.3, y + 0.3, 0.62, fill, title);
    text(s, title, { x: x + 1.1, y: y + 0.3, w: w - 1.4, h: 0.62, fontSize: 22, bold: true, fontFace: HEAD, valign: "middle" });
    text(s, bulleted(items.map((t) => [r(t)])), { x: x + 0.3, y: y + 1.12, w: w - 0.6, h: 1.25, fontSize: 15 });
    text(s, big, { x: x + 0.3, y: y + 2.45, w: 1.95, h: 0.62, fontSize: 30, bold: true, fontFace: HEAD, valign: "middle" });
    text(s, label, { x: x + 2.3, y: y + 2.45, w: w - 2.6, h: 0.62, fontSize: 13, color: C.text2, valign: "middle" });
  }
  box(s, MX, 5.2, CW, 1.55, TINT.blue, "LLM4Teach idea band");
  iconCircle(s, "grad", MX + 0.3, 5.62, 0.7, HEX.accent1, "student");
  text(s, paras([
    [r("LLM4Teach: ", { bold: true }), r("the LLM teaches only during training. A small RL student imitates it, keeps learning from reward, and is the only thing deployed.")],
    { runs: [r("Our question: ", { bold: true }), r("does it still work with a small open teacher, Qwen3 at 1.7B, 4B and 8B, instead of a 130B model?")], opts: { paraSpaceBefore: 6 } },
  ]), { x: MX + 1.25, y: 5.35, w: CW - 1.55, h: 1.3, fontSize: 16, valign: "middle" });
  notes(s, "[0:20–1:30 · 1 min 10 s] MOTIVATION (rubric: introduction and problem context)", `
    Why this paper? Two ways to build an agent for "find the key, open the door" both fall short.
    An LLM acting alone knows the plan, but it isn't grounded: in the paper, ChatGLM alone picks the wrong-coloured key or walks into lava, and solves only 37% of DivergedDoorKey and 47% of ColoredDoorKey. It is also expensive: a 130-billion-parameter model queried at every step.
    Reinforcement learning from scratch gives a tiny specialist, but the reward is sparse, only when the door opens, so flat PPO in the paper reaches 2 to 10% success.
    LLM4Teach's idea: use the LLM as a teacher only during training, distil its advice into a small RL student, and let the student keep learning from reward until it beats the teacher. Only the student is deployed.
    Our twist, which the professor asked for: does this still work with a small open teacher, Qwen3 at 1.7, 4 and 8 billion parameters?`);
}

function slideRelated() {
  pres.addSection({ title: "Related work" });
  const s = content("Related work", "RELATED WORK", "Kickstarting, with an LLM as the teacher");
  const name = (n, cite) => [r(n, { bold: true, breakLine: true }), r(cite, { fontSize: 11, color: MUTED })];
  const rows = [
    [head("Work"), head("Source of guidance"), head("How it shapes learning"), head("Big model at test time?")],
    [cell(name("Kickstarting", "Schmitt et al., 2018")), cell("A trained RL teacher policy"), cell("Distillation loss on the student, weight annealed"), cell("No, student only")],
    [cell(name("SayCan", "Ahn et al., CoRL 2022")), cell("LLM scores skills × learned affordance"), cell("Picks the next skill at every step; no student"), cell("Yes, LLM every step")],
    [cell(name("GLAM", "Carta et al., ICML 2023")), cell("The LLM is the policy"), cell("LLM fine-tuned online with PPO (BabyAI-Text)"), cell("Yes, the LLM acts")],
    [cell(name("ELLM", "Du et al., ICML 2023")), cell("LLM suggests exploration goals"), cell("Intrinsic reward for reaching suggested goals"), cell("Used during pretraining")],
    [cell(name("TGRL", "Shenfeld et al., ICML 2023")), cell("A possibly suboptimal teacher"), cell("Imitation weight adapted automatically"), cell("No, student only")],
    [cell(name("LLM4Teach", "Zhou et al., IJCAI 2024"), { fill: { color: TINT.blue } }), cell("LLM picks skills → soft teacher", { fill: { color: TINT.blue }, bold: true }),
      cell("KL distillation, fixed annealing, then pure RL", { fill: { color: TINT.blue }, bold: true }), cell("No, small student only", { fill: { color: TINT.blue }, bold: true })],
  ];
  s.addTable(rows, { ...tableBase, x: MX, y: 1.5, w: CW, colW: [2.75, 3.1, 3.75, 2.533], rowH: [0.42, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6] });
  box(s, MX, 5.95, CW, 0.82, C.background2, "positioning callout");
  iconCircle(s, "bulb", MX + 0.22, 6.11, 0.5, HEX.accent1, "positioning");
  text(s, [r("Position: ", { bold: true }), r("kickstarting where the teacher is an LLM choosing skills, SayCan-style. No task-specific teacher, no LLM at test time. Open question: how small can the LLM be?")],
    { x: MX + 0.95, y: 6.0, w: CW - 1.15, h: 0.72, fontSize: 15, valign: "middle" });
  notes(s, "[1:30–2:50 · 1 min 20 s] RELATED WORK (rubric: 3–5 past papers)", `
    Five papers frame this work.
    Kickstarting, from DeepMind in 2018, is the mechanism: an RL student gets an extra loss pulling it toward a trained teacher policy, with an annealed weight, and can end up better than the teacher.
    SayCan grounds an LLM by multiplying its score for each skill by a learned affordance, but the LLM runs at every step.
    GLAM makes the LLM itself the policy and fine-tunes it online with PPO in BabyAI-Text, again a big model at test time.
    ELLM uses the LLM differently, to suggest exploration goals that become intrinsic rewards.
    TGRL learns when to trust a teacher by adapting the imitation weight automatically.
    LLM4Teach sits at the intersection: kickstarting where the teacher is an LLM choosing among skills, SayCan-style. That removes the need for a task-specific teacher, and the LLM is gone at test time.
    Two things to remember for later: the teacher weight is a fixed hand-set schedule, which is exactly what TGRL automates; and nobody had tested how small the LLM can be.`);
}

function slideProblem() {
  pres.addSection({ title: "Problem definition" });
  const s = content("Problem definition", "PROBLEM DEFINITION", "Problem: an RL student with an LLM teacher");
  const label = (t) => ({ runs: [r(t, { bold: true, color: C.accent1 })], opts: { paraSpaceBefore: 8, paraSpaceAfter: 2 } });
  const b = (runs) => ({ runs, opts: { bullet: { indent: 14 }, paraSpaceAfter: 2 } });
  text(s, paras([
    label("Setting"),
    b([r("MDP ⟨S, A, T, R, γ⟩: a partially observed grid (3×3 view plus a remembered map), 7 primitive actions")]),
    b([r("Sparse reward: r = 1 − 0.9·t/T when the door opens, otherwise 0")]),
    label("Given"),
    b([r("K hand-built options "), ...eq("π_k"), r(": explore, go to <object>, pick up, drop, open")]),
    b([r("A describer c(s) that turns the state into text, and an LLM that answers with a plan")]),
    label("Teacher (Eq. 1)"),
    { runs: eq("π_T(a|s) = Σ_k Pr_{LLM}(k | c(s)) · π_k(a|s)", { fontSize: 19 }), opts: { paraSpaceBefore: 2, paraSpaceAfter: 2 } },
    label("Goal"),
    b([r("A small student "), ...eq("π_θ"), r(" that maximizes "), ...eq("E[Σ_t γ^t r_t]"), r(", deployed without the LLM")]),
    label("Our questions"),
    b([r("RQ1 ", { bold: true }), r("Does the student learn faster than RL and beat its teacher?")]),
    b([r("RQ2 ", { bold: true }), r("Does it still work with a small LLM?")]),
    b([r("RQ3 ", { bold: true }), r("Does it carry over beyond DoorKey?")]),
  ]), { x: MX, y: 1.5, w: 6.55, h: 5.35, fontSize: 15 });

  const fx = 7.45, fw = 1.6, fg = 0.24;
  const frames = [["colored_t0.png", "t = 0", "sees nothing → explore"],
    ["colored_t2.png", "t = 14", "“sees red key, blue door”"],
    ["colored_t5.png", "t = 34", "blue door open, r ≈ 0.80"]];
  frames.forEach(([file, t, cap], i) => {
    const x = fx + i * (fw + fg);
    s.addImage({ path: ASSET(file), x, y: 1.6, w: fw, h: fw * 333 / 332, objectName: `frame ${t}`, altText: `ColoredDoorKey grid at ${t}: ${cap}` });
    text(s, paras([[r(t, { bold: true })], [r(cap)]]), { x: x - 0.1, y: 3.3, w: fw + 0.2, h: 0.62, fontSize: 12, align: "center" });
  });
  caption(s, "ColoredDoorKey, perfect planner over the same options; black = seen, grey = unseen.", fx, 3.98, 5.28, 0.3, { fontSize: 11, align: "center" });
  box(s, fx, 4.42, 5.28, 2.38, C.background2, "task family card");
  text(s, paras([
    { runs: [r("The four DoorKey tasks (paper)", { bold: true })], opts: { paraSpaceAfter: 4 } },
    ...[["SimpleDoorKey", "find the key, open the door"], ["ColoredDoorKey", "only the same-colour key works"],
      ["LavaDoorKey", "stepping on lava ends the episode"], ["DivergedDoorKey", "two doors, either one counts"]]
      .map(([t, d]) => ({ runs: [r(`${t}: `, { bold: true }), r(d)], opts: { bullet: { indent: 14 }, paraSpaceAfter: 2 } })),
    { runs: [r("Ours, for generalization: ", { bold: true }), r("KeyCorridor and Habitat Nav&Pick")], opts: { paraSpaceBefore: 4 } },
  ]), { x: fx + 0.25, y: 4.57, w: 4.8, h: 2.1, fontSize: 14 });
  notes(s, "[2:50–4:10 · 1 min 20 s] PROBLEM DEFINITION (rubric: formal definition)", `
    Formally, each task is an MDP over a partially observed grid: a 3-by-3 view plus a map of what the agent has seen, and 7 primitive actions. Reward is sparse: 1 minus 0.9 t over T when the door opens, otherwise zero.
    The method is given K hand-built options (explore, go to an object, pick up, drop, open), a function c of s that turns the state into text, and an LLM.
    The teacher policy is equation 1: the LLM's probability of each option times that option's action distribution.
    The goal is a small student, pi-theta, that maximizes discounted return and runs without the LLM.
    The pictures show a perfect planner on ColoredDoorKey: at t=0 it sees nothing and explores; at t=14 it has seen the red key and the blue door, and the red key is the trap; at t=34 it opens the door.
    Our questions: does the student learn faster than RL and beat its teacher, does it work with a small LLM, and does it carry over beyond DoorKey?`);
}

function slideAssumptions() {
  const s = content("Problem definition", "PROBLEM DEFINITION · ASSUMPTIONS", "Assumptions the method depends on");
  const items = [
    ["tools", "Reliable hand-built skills", [r("Go-to (A*), explore, pick up, drop and open are given, and they work.")], "Tested: HRL, random-plan teacher"],
    ["text", "Exact state-to-text", [r("c(s) is templated from the true state: at most 18 distinct descriptions per task.")], "So the teacher is a lookup table"],
    ["brain", "LLM answers form a policy", [r("Ten sampled answers give "), ...eq("Pr_{LLM}(k | c(s))"), r("; assumes they are mostly right.")], "Tested: teacher size, confidence weighting"],
    ["route", "Plans can finish the task", [r("Some sequence of the suggested skills actually reaches the goal.")], "Tested: KeyCorridor"],
    ["clock", "A fixed hand-off schedule", [r("λ: 10 → 0.1 → 0 at iteration 2000, set in advance; reward alone must then suffice.")], "Tested: learning rate, removal timing"],
    ["scale", "Soft beats hard guidance", [r("A distribution over plans teaches better than one committed plan.")], "Tested: paper Fig. 4 ablation"],
  ];
  const gap = 0.3, w = (CW - 2 * gap) / 3, h = 2.45;
  items.forEach(([icon, title, desc, tag], i) => {
    const x = MX + (i % 3) * (w + gap), y = 1.6 + Math.floor(i / 3) * (h + gap);
    box(s, x, y, w, h, C.background2, `${title} card`);
    iconCircle(s, icon, x + 0.25, y + 0.25, 0.55, HEX.dk1, title);
    text(s, title, { x: x + 0.95, y: y + 0.22, w: w - 1.15, h: 0.62, fontSize: 16, bold: true, fontFace: HEAD, valign: "middle" });
    text(s, desc, { x: x + 0.25, y: y + 0.98, w: w - 0.5, h: 0.92, fontSize: 14 });
    box(s, x + 0.25, y + 1.95, w - 0.5, 0.32, "FFFFFF", `${title} tag`);
    text(s, tag, { x: x + 0.35, y: y + 1.95, w: w - 0.7, h: 0.32, fontSize: 11, color: C.text2, valign: "middle" });
  });
  notes(s, "[4:10–5:10 · 1 min] ASSUMPTIONS (rubric: assumptions)", `
    The method rests on six assumptions, and I tested most of them.
    One: the hand-built skills are given and reliable. I measure how much they do on their own with hierarchical RL and with a teacher that picks plans at random.
    Two: an exact state-to-text translator. Because it is templated, each task has at most 18 distinct descriptions, so the "LLM teacher" is effectively a lookup table.
    Three: the LLM's sampled answers form a usable policy. I test that by shrinking the teacher.
    Four: some sequence of suggested skills can actually finish the task. KeyCorridor breaks this.
    Five: a fixed schedule hands control from the teacher to the reward at iteration 2000. This is where my main surprise was.
    Six: soft guidance beats a single hard plan, the paper's Figure 4.`);
}

function slideMethod() {
  pres.addSection({ title: "Method" });
  const s = content("Method", "METHOD", "How LLM4Teach trains the student");
  const y = 1.55, h = 2.0;
  const boxes = [
    [MX, 1.85, "Environment", [r("State s: what the agent has seen and what it holds")]],
    [2.85, 2.55, "Describe c(s)", [r("“Agent sees <door>, holds <nothing>.”", { fontFace: "Courier New", fontSize: 12 })]],
    [5.8, 3.0, "Qwen3-8B × 10 samples", []],
    [9.2, 1.6, "Options → π_T", [r("Each plan's skill gives one action; mix by probability")]],
    [11.35, CW + MX - 11.35, "Student π_θ", [r("Small CNN; PPO on reward + KL to "), ...eq("π_T")]],
  ];
  boxes.forEach(([x, w, title, body], i) => {
    const student = i === 4;
    box(s, x, y, w, h, student ? TINT.blue : C.background2, `${title} box`, student ? HEX.accent1 : null);
    const t = title.includes("π") ? eq(title, { fontFace: HEAD, bold: true }) : [r(title, { bold: true, fontFace: HEAD })];
    text(s, t, { x: x + 0.15, y: y + 0.15, w: w - 0.3, h: 0.5, fontSize: 15 });
    if (body.length) text(s, body, { x: x + 0.15, y: y + 0.7, w: w - 0.3, h: h - 0.85, fontSize: 13 });
    if (i < 4) {
      const x0 = x + w + 0.05, x1 = boxes[i + 1][0] - 0.05;
      s.addShape(sh.LINE, { x: x0, y: y + h / 2, w: x1 - x0, h: 0, line: { color: HEX.dk2, width: 1.75, endArrowType: "triangle", dashType: i === 3 ? "dash" : "solid" }, objectName: "flow arrow" });
    }
  });
  text(s, "KL", { x: 10.82, y: y + h / 2 - 0.36, w: 0.5, h: 0.28, fontSize: 12, bold: true, align: "center", color: C.accent1 });
  // the teacher's actual answer distribution for this state (results/teacher_cache/Qwen3-8B/SimpleDoorKey_sample.json)
  const dist = [["explore", 0.5], ["explore, then key", 0.4], ["an unseen key", 0.1]];
  dist.forEach(([lab, p], i) => {
    const yy = y + 0.72 + i * 0.4;
    text(s, lab, { x: 5.95, y: yy, w: 1.55, h: 0.32, fontSize: 12, valign: "middle" });
    s.addShape(sh.RECTANGLE, { x: 7.55, y: yy + 0.06, w: 1.5 * p, h: 0.2, fill: { color: i === 2 ? HEX.accent2 : HEX.accent1 }, line: { type: "none" }, objectName: `prob bar ${lab}` });
    text(s, p.toFixed(1), { x: 7.6 + 1.5 * p, y: yy, w: 0.35, h: 0.32, fontSize: 12, bold: true, valign: "middle" });
  });

  box(s, MX, 3.85, 7.45, 1.45, C.background2, "loss card");
  text(s, paras([
    { runs: [r("Student loss (Eq. 2)", { bold: true })], opts: { paraSpaceAfter: 4 } },
    { runs: eq("L(θ) = L_{PPO}(θ) + λ_i · E_s[ KL( π_T(·|s) ‖ π_θ(·|s) ) ]", { fontSize: 19 }), opts: { paraSpaceAfter: 4 } },
    [r("Large "), ...eq("λ_i"), r(": imitate the teacher · "), ...eq("λ_i = 0"), r(": pure RL · only "), ...eq("π_θ"), r(" is deployed")],
  ]), { x: MX + 0.25, y: 3.97, w: 7.0, h: 1.25, fontSize: 14 });
  box(s, 8.35, 3.85, CW + MX - 8.35, 1.45, C.background2, "soft guidance card");
  text(s, paras([
    { runs: [r("Uncertainty-aware guidance", { bold: true })], opts: { paraSpaceAfter: 4 } },
    [r("Ten sampled answers become probabilities. Plans that agree on the next step add up: here 0.9 of the mass says explore.")],
  ]), { x: 8.55, y: 3.97, w: CW + MX - 8.75, h: 1.25, fontSize: 14 });

  text(s, [r("λ schedule (Eq. 3): ", { bold: true }), r("imitate first, then hand over to the reward")], { x: MX, y: 5.5, w: CW, h: 0.3, fontSize: 14 });
  const segs = [[MX, 2.2, HEX.accent1, "λ: 10 → 0.1", "FFFFFF"], [MX + 2.25, 2.2, TINT.blue, "λ = 0.1", HEX.dk1], [MX + 4.5, CW - 4.5, HEX.lt2, "λ = 0: teacher removed, pure RL (dotted line in every plot)", HEX.dk1]];
  for (const [x, w, fill, lab, col] of segs) {
    s.addShape(sh.ROUNDED_RECTANGLE, { x, y: 5.88, w, h: 0.5, rectRadius: 0.06, fill: { color: fill }, line: { type: "none" }, objectName: `schedule ${lab}` });
    text(s, lab, { x: x + 0.12, y: 5.88, w: w - 0.24, h: 0.5, fontSize: 13, bold: true, color: col, valign: "middle" });
  }
  [["iteration 0", MX, "left"], ["1,000", MX + 2.2 - 0.6, "right"], ["2,000", MX + 4.45 - 0.6, "right"], ["10,000 or 20,000", CW + MX - 2.0, "right"]]
    .forEach(([t, x, align]) => caption(s, t, x, 6.43, align === "left" ? 1.5 : (t.length > 6 ? 2.0 : 0.6), 0.26, { fontSize: 11, align }));
  notes(s, "[5:10–6:35 · 1 min 25 s] METHOD (rubric: approach / algorithm)", `
    Here's the training loop. The state becomes text, for example "Agent sees door, holds nothing".
    We sample the LLM ten times with a chain-of-thought prompt, and the answer frequencies give a distribution over plans. These are Qwen3-8B's real answers for this state: explore half the time, explore-then-get-the-key 40%, and 10% of the time a key it hasn't seen.
    Each plan runs its skill for one step, and mixing by probability gives the teacher's action distribution, pi-T. Plans that agree on the next step add up, so 90% of the mass says explore.
    The student is a small CNN trained with the PPO loss on reward plus lambda-i times the KL from teacher to student: equation 2.
    The schedule, equation 3, is the key design choice: lambda starts at 10, decays to 0.1 by iteration 1000, stays there until 2000, and then the teacher is removed. That point is the dotted line in every results plot.
    Because the descriptions are templated, all LLM answers are cached, so training never calls the LLM.`);
}

function slideReimpl() {
  const s = content("Method", "RE-IMPLEMENTATION", "What we rebuilt, and what we changed");
  text(s, "Built from scratch in Python", { x: MX, y: 1.5, w: 6.75, h: 0.45, fontSize: 18, bold: true, fontFace: HEAD });
  const rows = [
    ["grid", "Environments", "Four DoorKey tasks and KeyCorridor in MiniGrid; a Habitat Nav&Pick wrapper"],
    ["route", "Skills", "A* go-to, frontier explore, pick up, drop, open; scripted navigate and pick in Habitat"],
    ["comments", "Teacher", "Qwen3 1.7B, 4B and 8B: sampled answers (paper), plus logits and hard variants"],
    ["grad", "Student and baselines", "PPO + KL distillation + λ schedule; HRL over the same skills; flat PPO"],
  ];
  rows.forEach(([icon, label, desc], i) => {
    const y = 2.12 + i * 1.0;
    iconCircle(s, icon, MX, y + 0.05, 0.55, HEX.dk1, label);
    text(s, label, { x: MX + 0.8, y, w: 5.95, h: 0.32, fontSize: 15, bold: true });
    text(s, desc, { x: MX + 0.8, y: y + 0.34, w: 5.95, h: 0.6, fontSize: 14, color: C.text2 });
  });
  const tx = 7.75, tw = (CW + MX - tx - 0.25) / 2, th = 1.95;
  [["177", "MiniGrid training runs on the Explorer cluster"], ["3", "seeds per setting, reported as mean ± std"],
    ["8B", "largest teacher, in 4-bit (paper: a 130B model)"], ["3e‑4", "our one hyperparameter change (paper: 1e‑3)"]]
    .forEach(([v, l], i) => stat(s, tx + (i % 2) * (tw + 0.25), 1.6 + Math.floor(i / 2) * (th + 0.25), tw, th, v, l, C.background2, `stat ${v}`, { size: 36, labelSize: 14 }));
  box(s, MX, 6.22, CW, 0.58, TINT.blue, "scoring strip");
  text(s, [r("Scoring: ", { bold: true }), r("success over the last 100 test episodes per seed · methods compared at matched environment steps · deviations in backup")],
    { x: MX + 0.25, y: 6.22, w: CW - 0.5, h: 0.58, fontSize: 14, valign: "middle" });
  notes(s, "[6:35–7:25 · 50 s] RE-IMPLEMENTATION (rubric: methods; no code details)", `
    Everything was rebuilt from scratch in Python: the four DoorKey tasks plus KeyCorridor; the skills with A* and frontier exploration; the Qwen3 teacher with the paper's sampling method plus logits and hard variants; and the student, meaning PPO, the KL term and the schedule, with hierarchical RL and flat PPO as baselines. For Habitat, a Nav&Pick wrapper with scripted skills.
    That's 177 MiniGrid training runs on the Explorer cluster, three seeds each. My one hyperparameter change is the learning rate, 3e‑4 instead of 1e‑3, and I'll show why.
    Every comparison is at matched environment steps, and the deviations are listed in the backup slides.`);
}

function slideMain() {
  pres.addSection({ title: "Results" });
  const s = content("Results", "RESULTS · MINIGRID AT LEARNING RATE 3e‑4 · FOCUS: SUCCESS RATE (BOTTOM ROW)", "Student learns fastest, beats its teacher");
  figure(s, "fig3_lr3e-4", MX, 1.42, CW, CW * 0.4, "Return (top) and success rate (bottom) against environment steps on the four DoorKey tasks for LLM4Teach with Qwen3-8B, hierarchical RL and PPO at learning rate 3e‑4, mean of 3 seeds with ±1 std bands; dotted line where the teacher is removed; dashed line for the teacher acting alone.");
  // fade the return row so the eye goes to success (delete "return row dimmer" in PowerPoint to undo)
  s.addShape(sh.RECTANGLE, { x: MX, y: 2.55, w: CW, h: 1.56, fill: { color: "FFFFFF", transparency: 40 }, line: { type: "none" }, objectName: "return row dimmer" });
  const chips = [[4.6, TINT.blue, "Student, final success: ", "96 · 96 · 91 · 95%"], [4.1, C.background2, "Qwen3-8B alone: ", "100 · 28 · 73 · 66%"], [3.133, TINT.aqua, "Flat PPO: ", "≤ 4% on every task"]];
  let x = MX;
  for (const [w, fill, b, t] of chips) {
    box(s, x, 6.38, w, 0.5, fill, `chip ${b}`);
    text(s, [r(b, { bold: true }), r(t)], { x: x + 0.2, y: 6.38, w: w - 0.4, h: 0.5, fontSize: 14, valign: "middle" });
    x += w + 0.15;
  }
  notes(s, "[7:25–8:40 · 1 min 15 s] MAIN RESULT (rubric: re-implementation results). Narrate the BOTTOM row: success rate.", `
    This is our version of the paper's Figure 3, at learning rate 3e‑4. Please read the bottom row: success rate against environment steps, the mean of three seeds with a plus-or-minus one standard deviation band. Blue is the LLM4Teach student, orange hierarchical RL, green flat PPO. The dashed line is Qwen3-8B acting alone, and the dotted vertical line is where the teacher is removed.
    Three things. First, flat PPO stays near zero on every task, as in the paper.
    Second, the student is fastest: its median seed reaches 80% success within 0.3 to 3.5 million steps, and all three seeds get there on every task.
    Third, after the teacher is removed, the student keeps improving and passes its teacher: ColoredDoorKey ends at 96% while the teacher alone gets 28%; DivergedDoorKey 95% against 66%; LavaDoorKey 91% against 73%. On SimpleDoorKey the teacher is already perfect and the student matches it.
    Hierarchical RL catches up on Simple and partly on Colored, but not on Lava or Diverged.`);
}

function slideLR() {
  const s = content("Results", "RESULTS · LEARNING-RATE SENSITIVITY IN OUR IMPLEMENTATION", "Success hinges on the learning rate");
  s.addChart(pres.charts.BAR, [
    { name: "lr 1e‑3 (paper's rate)", labels: TASKS, values: [0.96, 0.01, 0.01, 0.0] },
    { name: "lr 3e‑4 (ours)", labels: TASKS, values: [0.98, 0.96, 0.91, 0.97] },
  ], { ...chartText, x: MX, y: 1.5, w: 6.95, h: 4.75, chartColors: [HEX.accent6, HEX.accent1], title: "LLM4Teach student: success at matched environment steps", objectName: "learning-rate chart" });
  caption(s, "Mean of 3 seeds at each task's matched budget (3.4M, 6.7M, 4.5M, 3.2M steps). A sensitivity of our implementation: the paper reports no seed variance, though its App. A.7 mentions post-removal “policy oscillation”.", MX, 6.3, 6.95, 0.55);
  const rx = 7.85, rw = CW + MX - rx;
  box(s, rx, 1.55, rw, 1.85, C.background2, "removal card");
  text(s, paras([
    { runs: [r("After the teacher is removed", { bold: true, fontSize: 16, fontFace: HEAD })], opts: { paraSpaceAfter: 4 } },
    { runs: [r("lr 1e‑3: ", { bold: true }), r("all 9 seeds on Colored, Lava and Diverged fall to 0% and stay there, even after 20k iterations.")], opts: { paraSpaceAfter: 4 } },
    [r("lr 3e‑4: ", { bold: true }), r("none collapses (worst drop 15 points); all 9 end at 88–100%.")],
  ]), { x: rx + 0.25, y: 1.68, w: rw - 0.5, h: 1.65, fontSize: 14 });
  box(s, rx, 3.6, rw, 1.6, C.background2, "trigger card");
  text(s, paras([
    { runs: [r("What triggers it", { bold: true, fontSize: 16, fontFace: HEAD })], opts: { paraSpaceAfter: 4 } },
    [r("Never removing the teacher holds 69–72%; removing it later only delays the drop. Removal triggers it; a smaller learning rate prevents it.")],
  ]), { x: rx + 0.25, y: 3.73, w: rw - 0.5, h: 1.4, fontSize: 14 });
  box(s, rx, 5.4, rw, 1.4, TINT.orange, "baselines card");
  text(s, paras([
    { runs: [r("Baselines at matched steps", { bold: true, fontSize: 16, fontFace: HEAD })], opts: { paraSpaceAfter: 4 } },
    [r("HRL: better on Colored (30 → 48%, noisy), within noise on Lava, no help on Diverged. PPO ≤ 2% at both rates.")],
  ]), { x: rx + 0.25, y: 5.53, w: rw - 0.5, h: 1.2, fontSize: 14 });
  notes(s, "[8:40–9:30 · 50 s] LEARNING-RATE SENSITIVITY. Frame it as our implementation, not a claim about the paper.", `
    That figure needed one change. At the paper's learning rate, 1e‑3, our student collapses. At matched environment steps the two rates agree on Simple, but on Colored, Lava and Diverged the 1e‑3 student ends near zero.
    All nine of those seeds fall to zero once the teacher is removed and never recover, even with 20 thousand iterations; at 3e‑4 none does. Keeping the teacher prevents the drop, and removing it later only delays it.
    The lower rate helped hierarchical RL only on Colored, and PPO not at all.
    So I present this as learning-rate sensitivity in our implementation; the paper reports no seed variance.`);
}

function slideVsPaper() {
  const s = content("Results", "RESULTS · ORIGINAL VS RE-IMPLEMENTATION (PAPER TABLE 3)", "Student matches Table 3; HRL gaps remain");
  const sub = (t) => cell(t, { bold: true, fill: { color: HEX.lt2 }, align: "center", fontSize: 13 });
  const gap = { fill: { color: TINT.orange }, bold: true };
  const rows = [
    [head("Task", { rowspan: 2 }), head("Teacher alone", { colspan: 2, align: "center" }), head("LLM4Teach student", { colspan: 2, align: "center" }),
      head("Hierarchical RL", { colspan: 2, align: "center" }), head("Baseline PPO", { colspan: 2, align: "center" })],
    [sub("Ours"), sub("Paper"), sub("Ours"), sub("Paper"), sub("Ours"), sub("Paper"), sub("Ours"), sub("Paper")],
    ["SimpleDoorKey", "100%", "100.0%", "96 ± 1%", "96.4%", "99 ± 2%", "96.0%", "4 ± 5%", "10.1%"],
    ["ColoredDoorKey", "28%", "46.8%", "96 ± 2%", "94.0%", "93 ± 6%", "95.8%", "2 ± 2%", "6.6%"],
    ["LavaDoorKey ‡", "73%", "54.6%", "91 ± 3%", "90.9%", ["61 ± 7%", gap], "85.1%", "1 ± 1%", "5.0%"],
    ["DivergedDoorKey †", "66%", "37.2%", "95 ± 6%", "93.1%", ["0 ± 0%", gap], "98.0%", "0 ± 0%", "1.9%"],
  ].map((row, i) => i < 2 ? row : row.map((v, j) => {
    const [t, extra] = Array.isArray(v) ? v : [v, {}];
    return cell(t, { align: j ? "center" : "left", bold: j === 3 || j === 0, ...(j === 3 ? { fill: { color: TINT.blue } } : {}), ...extra });
  }));
  s.addTable(rows, { ...tableBase, x: MX, y: 1.5, w: CW, colW: [2.13, ...Array(8).fill(1.25)], rowH: [0.42, 0.36, 0.5, 0.5, 0.5, 0.5] });
  box(s, MX, 4.55, 7.35, 2.25, C.background2, "reading notes");
  text(s, paras([
    { runs: [r("How to read it", { bold: true, fontSize: 15 })], opts: { paraSpaceAfter: 4 } },
    ...[
      [r("Ours: ", { bold: true }), r("lr 3e‑4, end of training (10k iterations), mean ± std of 3 seeds × last 100 test episodes; teacher alone (Qwen3-8B): 500 episodes.")],
      [r("Paper: ", { bold: true }), r("lr 1e‑3, asymptotic (up to 20k iterations), 1000 test episodes, no seed variance; teacher ChatGLM-turbo.")],
      [r("† ", { bold: true }), r("10×10 room, 60-step limit, inferred from Table 3.  "), r("‡ ", { bold: true }), r("Teacher and HRL skills walk through lava, as in the authors' code: a perfect planner over them gets 75%.")],
    ].map((runs) => ({ runs, opts: { bullet: { indent: 12 }, paraSpaceAfter: 3 } })),
  ]), { x: MX + 0.22, y: 4.67, w: 6.95, h: 2.05, fontSize: 12.5 });
  const cx = 8.25, cw = CW + MX - cx;
  box(s, cx, 4.55, cw, 2.25, TINT.orange, "unresolved gap callout");
  iconCircle(s, "exclaim", cx + 0.22, 4.72, 0.5, HEX.accent2, "unresolved");
  text(s, "Unresolved: HRL on DivergedDoorKey", { x: cx + 0.85, y: 4.66, w: cw - 1.05, h: 0.62, fontSize: 15, bold: true, fontFace: HEAD, valign: "middle" });
  text(s, "0% at 10k iterations, 11% at the paper's rate with 20k, against 98% in the paper. A perfect planner over the same skills solves it.",
    { x: cx + 0.22, y: 5.42, w: cw - 0.44, h: 1.3, fontSize: 14 });
  notes(s, "[9:30–10:20 · 50 s] ORIGINAL VS RE-IMPLEMENTATION (paper's Table 3). Say 'partial reproduction'.", `
    Against the paper's Table 3, the student column reproduces: 96, 96, 91 and 95% against 96, 94, 91 and 93, with a teacher about 16 times smaller.
    Our 8B teacher alone is weaker than ChatGLM on Colored and stronger on Lava and Diverged; PPO is near zero in both.
    The gap is hierarchical RL: it matches on Simple and Colored, but gets 61% against 85 on Lava and 0% against 98 on Diverged, and only 11% even at the paper's rate with 20k iterations, although a perfect planner over the same skills solves Diverged.
    That's unresolved, so I call this a partial reproduction. The footnotes list the setup differences: asymptotic numbers over 1000 episodes in the paper, three seeds at 10k iterations here.`);
}

function slideTeacherSize() {
  const s = content("Results", "RESULTS · TEACHER SIZE AND CONFIDENCE WEIGHTING (OUR EXTENSIONS)", "Small teachers can be worse than no LLM");
  s.addChart(pres.charts.BAR, [
    { name: "No LLM (random plans)", labels: TASKS, values: [0.46, 0.2, 0.46, 0.05] },
    { name: "Qwen3-8B", labels: TASKS, values: [0.96, 0.27, 0.6, 0.63] },
    { name: "Qwen3-4B", labels: TASKS, values: [0.0, 0.3, 0.0, 0.0] },
    { name: "Qwen3-1.7B", labels: TASKS, values: [0.0, 0.07, 0.0, 0.0] },
  ], { ...chartText, x: MX, y: 1.5, w: 7.5, h: 4.75, barGapWidthPct: 55, dataLabelFontSize: 10,
    chartColors: [HEX.accent6, HEX.accent1, HEX.accent4, HEX.accent5], title: "Student success at the end of guidance (iteration 2000)", objectName: "teacher-size chart" });
  caption(s, "Matched steps per task, 3 seeds. These extension runs used the paper's lr 1e‑3 (5k iterations), so they are compared before the teacher is removed.", MX, 6.3, 7.5, 0.55);
  const rx = 8.4, rw = CW + MX - rx;
  box(s, rx, 1.55, rw, 2.0, C.background2, "why card");
  text(s, paras([
    { runs: [r("Why small teachers hurt", { bold: true, fontSize: 16, fontFace: HEAD })], opts: { paraSpaceAfter: 4 } },
    [r("Alone, Qwen3-4B and 1.7B solve 0% of SimpleDoorKey: they open doors without walking to them, or head for keys they haven't seen. The student imitates those plans.")],
  ]), { x: rx + 0.25, y: 1.68, w: rw - 0.5, h: 1.8, fontSize: 14 });
  box(s, rx, 3.75, rw, 3.05, TINT.blue, "confidence weighting card");
  text(s, paras([
    { runs: [r("Confidence weighting (ours)", { bold: true, fontSize: 16, fontFace: HEAD })], opts: { paraSpaceAfter: 6 } },
    { runs: eq("w(s) = 1 − H(π_T(·|s)) / log|A|", { fontSize: 16 }), opts: { paraSpaceAfter: 6 } },
    { runs: [r("Each state's KL is weighted by the teacher's confidence. No gain beyond seed noise (8B: −1, −3, +6, −2 points).")], opts: { paraSpaceAfter: 6 } },
    [r("The mistakes are confident: 8B picks the red key for a blue door in 10 of 10 samples.")],
  ]), { x: rx + 0.25, y: 3.88, w: rw - 0.5, h: 2.85, fontSize: 14 });
  notes(s, "[10:20–11:05 · 45 s] TEACHER SIZE + CONFIDENCE WEIGHTING (our extensions)", `
    Shrinking the teacher. These bars are student success at the end of guidance, before removal. The 8B teacher helps on every task.
    The 4B and 1.7B teachers leave the student at 0% on three of four tasks: worse than a teacher that picks plans at random, in grey, which reaches 46% on Simple and Lava. The student copies their inconsistent plans.
    My extension weighted each state's distillation by the teacher's confidence. It changed nothing beyond seed noise, because the mistakes are confident: 8B picks the wrong-coloured key in 10 of 10 samples.`);
}

function slideGeneralization() {
  const s = content("Results", "RESULTS · GENERALIZATION", "Generalization: KeyCorridor and Habitat");
  const gap = 0.3, w = (CW - gap) / 2, y = 1.5, h = 5.3;
  const panels = [
    [MX, "key", "KeyCorridor (MiniGrid, not in the paper)",
      [["0%", "Teacher alone"], ["0%", "LLM4Teach"], ["88%", "Hierarchical RL"], ["0%", "PPO"]],
      ["The agent must drop the key it holds before it can pick up the ball. Qwen3-8B never suggests the drop.",
        "The student inherits the blind spot; HRL over the same skills learns it. A perfect planner gets 100%."],
      "3 seeds, 2.7M matched environment steps, lr 1e‑3."],
    [MX + w + gap, "home", "Habitat Nav&Pick (reduced scope, Tier 1)",
      [["27/50", "Scripted skills"], ["27/50", "Qwen3-8B alone"], ["50/50", "identical episode outcomes"]],
      ["Qwen and the scripted policy matched on all 50 recorded episode outcomes, with 27 successes each (55.1% excluding one frozen simulator fault).",
        "Qwen picks the scripted option in every reachable state, so 54% is our skills' ceiling. RL training (Tier 2) was not run."],
      "Scripted path-planner navigation and magic grasp. Paper, with learned skills: LLM alone 62%, LLM4Teach 69%."],
  ];
  for (const [x, icon, title, stats, items, foot] of panels) {
    box(s, x, y, w, h, C.background2, `${title} panel`);
    iconCircle(s, icon, x + 0.25, y + 0.22, 0.55, HEX.dk1, title);
    text(s, title, { x: x + 0.95, y: y + 0.22, w: w - 1.15, h: 0.55, fontSize: 17, bold: true, fontFace: HEAD, valign: "middle" });
    const n = stats.length, sg = 0.12, sw = (w - 0.5 - (n - 1) * sg) / n;
    stats.forEach(([v, l], i) => stat(s, x + 0.25 + i * (sw + sg), y + 1.0, sw, 1.3, v, l, "FFFFFF", `${title} ${l}`, { size: 28, labelSize: 12 }));
    text(s, bulleted(items.map((t) => [r(t)]), 8), { x: x + 0.25, y: y + 2.5, w: w - 0.5, h: 2.2, fontSize: 14 });
    caption(s, foot, x + 0.25, y + h - 0.6, w - 0.5, 0.5, { fontSize: 11 });
  }
  notes(s, "[11:05–11:55 · 50 s] GENERALIZATION (rubric: different but similar dataset)", `
    Generalization. On KeyCorridor, which the paper didn't test, the agent must drop the key it holds before picking up the ball. Qwen3-8B never suggests the drop, so the teacher alone and the student both get 0%, while hierarchical RL over the same skills reaches 88%: the student inherits the teacher's blind spot.
    In Habitat, our approved reduced scope evaluated the teacher acting alone with scripted skills on 50 fixed Nav&Pick episodes. Qwen and the scripted policy matched on all 50 recorded episode outcomes, with 27 successes each, because Qwen picks the scripted option in every reachable state. So 54% is our skills' ceiling. RL training there was not run.`);
}

function slideCritical() {
  pres.addSection({ title: "Evaluation and conclusions" });
  const s = content("Evaluation and conclusions", "CRITICAL EVALUATION", "What holds up, and what doesn't");
  const gap = 0.3, w = (CW - gap) / 2;
  const cols = [
    [MX, "check", "Holds up", [
      ["The student beats its teacher", "96% vs 28% (Colored), 95% vs 66% (Diverged), 91% vs 73% (Lava), with an 8B teacher."],
      ["Far more sample-efficient than PPO", "Median seed: 80% success in 0.3–3.5M steps on every task; flat PPO never gets there."],
      ["Soft guidance beats a hard plan", "DivergedDoorKey, end of guidance: sampled 62%, hard 51% (logits 95%)."]]],
    [MX + w + gap, "warn", "Open problems", [
      ["Sensitive to the learning rate", "In our implementation the paper's 1e‑3 collapses 9 of 9 seeds after removal; the paper reports no seeds."],
      ["The skills do much of the work", "HRL on the same skills wins KeyCorridor (88% vs 0%); random plans reach 46% while guided; the teacher is an 18-row table."],
      ["Needs a good, complete teacher", "Small teachers and KeyCorridor give 0%; a fixed schedule cannot stop listening."]]],
  ];
  for (const [x, icon, title, cards] of cols) {
    iconCircle(s, icon, x, 1.5, 0.45, HEX.dk1, title);
    text(s, title, { x: x + 0.6, y: 1.5, w: w - 0.6, h: 0.45, fontSize: 18, bold: true, fontFace: HEAD, valign: "middle" });
    cards.forEach(([t, d], i) => {
      const y = 2.08 + i * 1.38;
      box(s, x, y, w, 1.26, C.background2, `${t} card`);
      text(s, paras([{ runs: [r(t, { bold: true, fontSize: 15 })], opts: { paraSpaceAfter: 3 } }, [r(d)]]), { x: x + 0.22, y: y + 0.1, w: w - 0.44, h: 1.1, fontSize: 14 });
    });
  }
  box(s, MX, 6.27, CW, 0.53, TINT.blue, "future work strip");
  text(s, [r("Next: ", { bold: true }), r("adapt λ to the student's progress (cf. TGRL) · check plans against skill preconditions · report seeds and sensitivity")],
    { x: MX + 0.25, y: 6.27, w: CW - 0.5, h: 0.53, fontSize: 14, valign: "middle" });
  notes(s, "[11:55–13:15 · 1 min 20 s] CRITICAL EVALUATION (required: strengths, limitations, future work)", `
    So, critically. What holds up: the central claim that the student can surpass its teacher reproduces with an 8B open model, on three tasks by large margins. The sample-efficiency gain over flat PPO is real and large. And soft guidance beats a single hard plan, as in the paper's Figure 4.
    What holds up less cleanly. First, in our implementation the result depends on the learning rate after teacher removal, and the paper reports neither seeds nor this sensitivity.
    Second, the hand-built skills do much of the work: hierarchical RL on the same skills wins on KeyCorridor, random plans already reach 46% during guidance, and the LLM itself reduces to a lookup table over at most 18 templated states.
    Third, the method needs a teacher that is both good and complete. A small or blind-spotted teacher actively hurts, and the fixed schedule has no way to stop listening.
    Future work: adapt the teacher weight to the student's progress, as TGRL does; check plans against skill preconditions before using them; and report seeds and sensitivity.`);
}

function slideConclusion() {
  const s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Evaluation and conclusions" });
  s.addText("CONCLUSIONS", { placeholder: "kicker", bullet: false });
  s.addText("Takeaways", { placeholder: "title" });
  text(s, "An 8B open teacher reproduces the LLM4Teach student's success, but in our implementation only at a lower learning rate, and only when the teacher's plans are good and complete.",
    { x: MX, y: 1.8, w: CW, h: 1.2, fontSize: 22, fontFace: HEAD, color: "FFFFFF" });
  const points = [
    ["Partial reproduction. ", "Student 96 / 96 / 91 / 95% vs the paper's 96 / 94 / 91 / 93%; HRL gaps on Lava and Diverged are unresolved."],
    ["Learning-rate sensitivity. ", "At the paper's 1e‑3, our student collapses once the teacher leaves; 3e‑4 fixes it."],
    ["The teacher must be good and complete. ", "Small teachers and KeyCorridor give 0%; in Habitat the LLM simply matches the script."],
  ];
  points.forEach(([b, t], i) => {
    const y = 3.3 + i * 0.95;
    s.addShape(sh.OVAL, { x: MX, y: y + 0.05, w: 0.55, h: 0.55, fill: { color: HEX.accent1 }, line: { type: "none" }, objectName: `point ${i + 1} circle` });
    text(s, String(i + 1), { x: MX, y: y + 0.05, w: 0.55, h: 0.55, fontSize: 18, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
    text(s, [r(b, { bold: true }), r(t)], { x: MX + 0.85, y, w: CW - 0.85, h: 0.75, fontSize: 17, color: "FFFFFF", valign: "middle" });
  });
  text(s, "Thank you. Questions?", { x: MX, y: 6.25, w: 8, h: 0.5, fontSize: 22, bold: true, fontFace: HEAD, color: DARK_KICKER });
  notes(s, "[13:15–13:55 · 40 s] CONCLUSIONS (rubric: wrap-up, clear takeaway)", `
    To conclude. LLM4Teach's student result reproduces with an 8B open teacher, about 16 times smaller than the paper's: 96, 96, 91 and 95% success.
    But in our implementation it needed a lower learning rate than the paper's, and it only works when the teacher's plans are good and complete: small teachers and KeyCorridor give 0%, and in Habitat the LLM simply equals the script.
    The hierarchical-RL comparison is only partially reproduced, with the DivergedDoorKey gap unresolved.
    Thank you. I'm happy to take questions; the backup slides cover the details.`);
}

// ---------- backup ----------
const BACKUP = [];
function backup(kick, title) {
  const s = content("Backup", kick, title, "BACKUP");
  BACKUP.push(title);
  return s;
}

function backupDivider(firstNumber, titles) {
  pres.addSection({ title: "Backup" });
  const s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Backup" });
  s.addText("Q&A", { placeholder: "kicker", bullet: false });
  s.addText("Backup slides", { placeholder: "title" });
  const half = Math.ceil(titles.length / 2);
  [titles.slice(0, half), titles.slice(half)].forEach((col, c) => {
    text(s, paras(col.map((t, i) => ({ runs: [r(`${firstNumber + c * half + i}  `, { bold: true, color: DARK_KICKER }), r(t)], opts: { paraSpaceAfter: 8 } }))),
      { x: MX + c * 6.2, y: 1.95, w: 5.9, h: 4.8, fontSize: 16, color: "FFFFFF" });
  });
  notes(s, "[not timed] BACKUP INDEX", "Jump to the slide number on the left when a question comes up.");
}

function backupSlides() {
  let s = backup("RESULTS", "Main grid at the paper's lr 1e‑3");
  figure(s, "fig3_main", MX, 1.42, CW, CW * 0.4, "Return and success against environment steps at learning rate 1e‑3 for LLM4Teach, hierarchical RL and PPO; the student collapses after teacher removal on three tasks.");
  caption(s, "lr 1e‑3: 10k iterations on SimpleDoorKey, 20k on the others. Student success per seed before removal → after: Simple 96–98% → dips to 32–68%, recovers to 94–98%; Colored 23–30% → 0%; Lava 51–73% → 0%; Diverged 57–74% → 0%.", MX, 6.35, CW, 0.5);
  notes(s, "[backup] If asked what happens with the paper's exact settings.", `
    This is the original grid at the paper's learning rate. The student learns while guided, then collapses within roughly 500 iterations after removal on Colored, Lava and Diverged, and does not recover even with 20k iterations. Simple dips and recovers. HRL has no teacher, so it has nothing to collapse from; it is just slow.`);

  s = backup("RESULTS", "Diagnosing the post-removal collapse");
  figure(s, "collapse_diagnostic", MX, 1.5, 7.0, 4.667, "Success after teacher removal for four variants on DivergedDoorKey and LavaDoorKey: default, teacher never removed, the authors' code schedule and learning rate 3e‑4.");
  s.addTable([
    [head("Variant (3 seeds)"), head("Lava", { align: "center" }), head("Diverged", { align: "center" })],
    [cell("Paper settings (lr 1e‑3, removed at 2000)"), cell("1%", { align: "center" }), cell("26%", { align: "center" })],
    [cell("Teacher never removed"), cell("69%", { align: "center" }), cell("72%", { align: "center" })],
    [cell("Authors' code schedule (removed at 3000)"), cell("11%", { align: "center" }), cell("44%", { align: "center" })],
    [cell("Learning rate 3e‑4", { bold: true, fill: { color: TINT.blue } }), cell("75%", { align: "center", bold: true, fill: { color: TINT.blue } }), cell("94%", { align: "center", bold: true, fill: { color: TINT.blue } })],
  ], { ...tableBase, x: 7.85, y: 1.55, w: 4.883, colW: [2.85, 1.0, 1.033], fontSize: 13 });
  caption(s, "Success at iterations 3.5–4k.", 7.85, 4.25, 4.88, 0.3);
  text(s, "Removal triggers the collapse, a later removal only delays it, and a smaller learning rate prevents it. Likely mechanism (not proven): without the KL anchor, large PPO steps drive success to 0, and with sparse reward nothing pulls the policy back.",
    { x: 7.85, y: 4.65, w: 4.88, h: 2.1, fontSize: 14 });
  notes(s, "[backup] Collapse diagnosis.", `
    18 runs, 3 seeds each, on the two tasks where the collapse is clearest. Keeping the teacher on prevents the collapse, so the teacher removal is the trigger. The authors' released code removes the teacher at 3000 instead of 2000; that only postpones the drop. Lowering the learning rate to 3e‑4 prevents it, and the student then passes the teacher (94% vs 66% on Diverged). The mechanism is a hypothesis: once success is zero, every return is zero and the advantages carry no signal.`);

  s = backup("RESULTS", "Matched-step comparison, all methods");
  const lrTable = (rows) => [[head("Task"), head("LLM4Teach  1e‑3 → 3e‑4", { align: "center" }), head("HRL  1e‑3 → 3e‑4", { align: "center" }), head("PPO  1e‑3 → 3e‑4", { align: "center" })],
    ...rows.map(([t, ...v]) => [cell(t), ...v.map((x, j) => cell(x, { align: "center", ...(j === 0 ? { bold: true } : {}) }))])];
  text(s, "At matched environment steps (per task: the fewest steps any of its 18 runs reached)", { x: MX, y: 1.5, w: CW, h: 0.35, fontSize: 15, bold: true });
  s.addTable(lrTable([["SimpleDoorKey (3.43M)", "96 → 98%", "98 → 98%", "1 → 0%"], ["ColoredDoorKey (6.66M)", "1 → 96%", "30 → 48%", "2 → 1%"],
    ["LavaDoorKey (4.45M)", "1 → 91%", "49 → 60%", "0 → 1%"], ["DivergedDoorKey (3.21M)", "0 → 97%", "2 → 0%", "0 → 0%"]]),
  { ...tableBase, x: MX, y: 1.9, w: CW, colW: [3.43, 2.9, 2.9, 2.9], rowH: 0.4 });
  text(s, "End of each run (lr 1e‑3: 10k iterations on Simple, 20k on the others; lr 3e‑4: 10k on all four)", { x: MX, y: 4.1, w: CW, h: 0.35, fontSize: 15, bold: true });
  s.addTable(lrTable([["SimpleDoorKey", "96 → 96%", "99 → 99%", "7 → 4%"], ["ColoredDoorKey", "6 → 96%", "46 → 93%", "7 → 2%"],
    ["LavaDoorKey", "1 → 91%", "61 → 61%", "1 → 1%"], ["DivergedDoorKey", "1 → 95%", "11 → 0%", "0 → 0%"]]),
  { ...tableBase, x: MX, y: 4.5, w: CW, colW: [3.43, 2.9, 2.9, 2.9], rowH: 0.4 });
  caption(s, "Mean of 3 seeds; each seed scored on its last 10 evaluations (100 episodes). Full table with ± std and return: results/summary/table3_lr.md.", MX, 6.55, CW, 0.3);
  notes(s, "[backup] Exact numbers behind the learning-rate slide.", `
    Matched budget = the fewest total environment steps any of the 18 runs of that task reached (3 methods × 2 rates × 3 seeds), so every number in a row is cut at the same amount of experience. The end-of-run block is not matched: the 1e‑3 grid ran twice as many iterations on the three harder tasks.`);

  s = backup("EXTENSIONS", "Teacher-size learning curves");
  figure(s, "ext_teacher_size", MX, 1.42, CW, CW * 0.4, "Return and success against environment steps for students taught by Qwen3-8B, 4B, 1.7B and a random teacher on the four DoorKey tasks.");
  caption(s, "Extension runs: lr 1e‑3, 5k iterations, 3 seeds. The drops after the dotted line are the learning-rate collapse, not the teacher; compare before it.", MX, 6.35, CW, 0.5);
  notes(s, "[backup] Teacher-size curves.", `
    Same runs as the bar chart. The 8B student learns fastest everywhere; 4B and 1.7B stay near zero except on Colored, where every teacher is weak. The random-plan teacher is surprisingly strong on Simple and Lava because the skills themselves are competent.`);

  s = backup("EXTENSIONS", "Each teacher acting alone");
  const pct = (v) => cell(v, { align: "center" });
  s.addTable([
    [head("Teacher (500 episodes)"), ...["Simple", "Colored", "Lava", "Diverged", "KeyCorridor"].map((t) => head(t, { align: "center" }))],
    [cell("Qwen3-1.7B"), pct("0%"), pct("0%"), pct("0%"), pct("0%"), pct("0%")],
    [cell("Qwen3-4B"), pct("0%"), pct("22.2%"), pct("0%"), pct("0%"), pct("0%")],
    [cell("Qwen3-8B (4-bit)", { bold: true, fill: { color: TINT.blue } }), ...["100%", "28.2%", "73.4%", "66.2%", "0%"].map((v) => cell(v, { align: "center", bold: true, fill: { color: TINT.blue } }))],
    [cell("ChatGLM-turbo (paper)"), pct("100%"), pct("46.8%"), pct("54.6%"), pct("37.2%"), pct("n/a")],
    [cell("Perfect planner, same skills"), pct("100%"), pct("99.8%"), pct("75.2% *"), pct("100%"), pct("100%")],
  ], { ...tableBase, x: MX, y: 1.5, w: CW, colW: [3.53, 1.72, 1.72, 1.72, 1.72, 1.72], rowH: 0.42 });
  caption(s, "* With the lava-walkable skills the teacher uses (100% with lava-aware skills). Qwen3-8B scored by logits on DivergedDoorKey: 100%.", MX, 4.15, CW, 0.3);
  box(s, MX, 4.6, CW, 2.2, C.background2, "failure modes card");
  text(s, paras([
    { runs: [r("How the teachers fail", { bold: true, fontSize: 16, fontFace: HEAD })], opts: { paraSpaceAfter: 4 } },
    ...[["1.7B ", "never says “explore”: it plans for a door it hasn't seen, so the agent never moves."],
      ["4B ", "heads for keys it hasn't seen, and says “open the door” without walking to it."],
      ["8B ", "picks the red key for a blue door (10 of 10 samples) and never drops the key in KeyCorridor."]]
      .map(([b, t]) => ({ runs: [r(b, { bold: true }), r(t)], opts: { bullet: { indent: 14 }, paraSpaceAfter: 4 } })),
  ]), { x: MX + 0.25, y: 4.72, w: CW - 0.5, h: 2.0, fontSize: 14 });
  notes(s, "[backup] Teacher quality.", `
    Teacher quality jumps between 4B and 8B. The paper calls these errors inconsistent policies: plans that can't be executed. Because each skill only issues primitive actions, one such plan stalls the agent forever. The 8B model beats ChatGLM alone on Lava and Diverged, and is weaker on Colored because it picks the wrong key colour.`);

  s = backup("EXTENSIONS", "Confidence-weighted distillation");
  box(s, MX, 1.5, CW, 1.0, TINT.blue, "weighted loss card");
  text(s, paras([
    { runs: eq("L(θ) = L_{PPO}(θ) + λ_i · E_s[ w(s) · KL( π_T(·|s) ‖ π_θ(·|s) ) ],    w(s) = 1 − H(π_T(·|s)) / log|A|", { fontSize: 18 }), opts: { paraSpaceAfter: 4 } },
    [r("Copy the teacher where it is sure, rely on reward where it is unsure. |A| = 7 primitive actions.")],
  ]), { x: MX + 0.25, y: 1.62, w: CW - 0.5, h: 0.95, fontSize: 14 });
  s.addTable([
    [head("Without → with weighting"), ...TASKS.map((t) => head(t, { align: "center" }))],
    [cell("Qwen3-8B"), ...["96 → 95%", "27 → 24%", "62 → 69%", "63 → 61%"].map(pct)],
    [cell("Qwen3-4B"), ...["0 → 1%", "28 → 31%", "0 → 0%", "0 → 0%"].map(pct)],
    [cell("Qwen3-1.7B"), ...["1 → 0%", "5 → 5%", "2 → 0%", "0 → 0%"].map(pct)],
  ], { ...tableBase, x: MX, y: 2.8, w: CW, colW: [3.33, 2.2, 2.2, 2.2, 2.2], rowH: 0.42 });
  caption(s, "Student success at the end of guidance, 3 seeds, lr 1e‑3, 5k iterations.", MX, 4.6, CW, 0.3);
  text(s, "Why it doesn't help: the weight follows the teacher's own certainty, and the small teachers' errors are certain. Uncertainty-weighted LLM guidance also already exists in the literature (e.g., Shoaeinaeini and Harrison, 2024), so this was a test, not a contribution.",
    { x: MX, y: 5.05, w: CW, h: 1.2, fontSize: 14 });
  notes(s, "[backup] Confidence weighting.", `
    Our extension. The weight is one minus the normalized entropy of the teacher's action distribution. It made no consistent difference: every change is within seed noise. The reason is visible in the cache: wrong answers are often unanimous, so they keep full weight. The professor pointed out in office hours that weighted distillation is common; the literature check confirmed it.`);

  s = backup("EXTENSIONS", "Soft vs hard instructions (paper Fig. 4)");
  figure(s, "fig4_instructions", MX, 1.5, 7.0, 4.667, "DivergedDoorKey return and success for sampled soft instructions, logit-based soft instructions and hard instructions.");
  box(s, 7.85, 1.55, 4.883, 2.05, C.background2, "end of guidance card");
  text(s, paras([
    { runs: [r("End of guidance (0.69M steps)", { bold: true, fontSize: 16, fontFace: HEAD })], opts: { paraSpaceAfter: 6 } },
    ...[["Soft, from logits: ", "95%"], ["Soft, sampled (paper's default): ", "62%"], ["Hard, one plan: ", "51%"]]
      .map(([b, t]) => ({ runs: [r(b), r(t, { bold: true })], opts: { paraSpaceAfter: 3 } })),
  ]), { x: 8.1, y: 1.68, w: 4.4, h: 1.85, fontSize: 15 });
  text(s, "Same direction as the paper: soft beats hard. Unlike the paper, logits clearly beat sampling: scoring a fixed list of candidate plans cannot produce malformed plans (8B logits alone: 100% vs 66%). All three collapse after removal at lr 1e‑3.",
    { x: 7.85, y: 3.8, w: 4.88, h: 2.9, fontSize: 14 });
  notes(s, "[backup] Fig. 4 reproduction.", `
    The paper found no significant difference between its two soft variants. With a small model, the logit variant is much better, because sampling can produce plans the parser or the skills can't use, while logit scoring only ranks valid candidates.`);

  s = backup("GENERALIZATION", "KeyCorridor: why the teacher fails");
  figure(s, "keycorridor", MX, 1.5, 7.0, 4.667, "KeyCorridor return and success: hierarchical RL learns, LLM4Teach, PPO and the teacher alone stay at zero.");
  text(s, paras([
    { runs: [r("Task: ", { bold: true }), r("MiniGrid KeyCorridorS3R3. Find the key in a side room, unlock the ball's room, drop the key, pick up the ball.")], opts: { paraSpaceAfter: 8 } },
    ...["Holding the key and seeing the ball, Qwen3-8B plans “go to the ball, pick it up”: impossible with a full hand.",
      "Holding the key and seeing nothing, it plans “go to the door” for a door it cannot see.",
      "A perfect planner over the same skills: 100% in 31 steps. HRL learns the drop: 88 ± 20%."]
      .map((t) => ({ runs: [r(t)], opts: { bullet: { indent: 14 }, paraSpaceAfter: 6 } })),
  ]), { x: 7.85, y: 1.55, w: 4.88, h: 5.2, fontSize: 14 });
  notes(s, "[backup] KeyCorridor.", `
    Approved generalization task. Same memory observation and 3×3 view, same skills plus a drop-next-to skill, 12 possible descriptions. The failure is the LLM's, not the skills': the perfect planner solves it. The student never sees a successful episode while guided, so after removal it has nothing to build on.`);

  s = backup("GENERALIZATION", "Habitat Tier 1: setup and accounting");
  text(s, paras([
    { runs: [r("Setup (approved reduced scope)", { bold: true, fontSize: 16, fontFace: HEAD })], opts: { paraSpaceAfter: 6 } },
    ...["Nav&Pick on 50 fixed episodes (seed 0); identical resets for both modes.",
      "Scripted skills: navmesh path planner to within 1.2 m; magic grasp, then the arm returns to rest; pick runs to completion.",
      "Text from simulator ground truth: “far from / next to <object>, holds <nothing>”.",
      "Qwen3-8B (4-bit), 10 cached samples per state: far → “navigate, pick” 10/10; near → “pick” 10/10.",
      "One simulator fault frozen before evaluation: episode 35555, a plant–drawer contact at step 2, robot not involved."]
      .map((t) => ({ runs: [r(t)], opts: { bullet: { indent: 14 }, paraSpaceAfter: 6 } })),
  ]), { x: MX, y: 1.5, w: 6.6, h: 5.3, fontSize: 14 });
  s.addTable([
    [head("End reason"), head("Scripted", { align: "center" }), head("Qwen3-8B", { align: "center" })],
    [cell("Success"), pct("27"), pct("27")],
    [cell("Force-limit termination"), pct("12"), pct("12")],
    [cell("Timed out empty-handed"), pct("11"), pct("11")],
    [cell("Total", { bold: true }), cell("50", { align: "center", bold: true }), cell("50", { align: "center", bold: true })],
  ], { ...tableBase, x: 7.6, y: 1.55, w: 5.133, colW: [2.733, 1.2, 1.2], rowH: 0.42 });
  text(s, "All 50 paired episodes identical on every recorded field and end reason. Success 27/50 = 54.0%; 27/49 = 55.1% without the fault. The other 11 force terminations depend on robot motion; their cause is not diagnosed.",
    { x: 7.6, y: 3.85, w: 5.13, h: 1.6, fontSize: 14 });
  caption(s, "Paper (learned ResNet skills, 10M steps): LLM alone 62%, LLM4Teach 69%, HRL 12%, PPO 0%. Our Tier 2 (RL training) is on hold.", 7.6, 5.0, 5.13, 0.7);
  notes(s, "[backup] Habitat Tier 1.", `
    The professor asked us not to drop Habitat; with no pre-trained skills available, we agreed a reduced scope: scripted skills, the LLM acting alone, and RL training only if time allowed (it is on hold). The match between Qwen and the script is by construction: in both decision states the teacher's answer is the scripted option with probability 1. So this checks that the 8B teacher chooses correctly, not that it adds anything beyond the script. The fault rule was frozen before any evaluation result: a force termination within 5 steps while standing still, with the robot not in the contact.`);

  s = backup("METHOD", "Deviations from the paper and its code");
  s.addTable([
    [head("Item"), head("Paper"), head("Authors' code"), head("Ours")],
    ["Teacher LLM", "ChatGLM-turbo (130B)", "vicuna-33b; shipped answers", "Qwen3 1.7B / 4B / 8B, cached"],
    ["Teacher removed", "iteration 2000", "iteration 3000", "iteration 2000"],
    ["Student size", "24K parameters", "≈ 850K (24K = conv layers)", "same network as the code"],
    ["DivergedDoorKey", "not stated (Table 3 ⇒ 60 steps)", "20×20 room, 150 steps", "10×10 room, 60 steps"],
    ["Explore skill", "row-by-row scan", "greedy forward / turn rule", "frontier search"],
    ["Learning rate", "1e‑3", "1e‑3", "1e‑3 grid, plus 3e‑4 rerun"],
    ["Habitat", "learned skills, Vicuna-7B, 10M steps", "n/a", "scripted skills, Qwen3-8B, evaluation only"],
  ].map((row, i) => i === 0 ? row : row.map((v, j) => cell(v, j === 0 ? { bold: true } : j === 3 ? { fill: { color: TINT.blue } } : {}))),
  { ...tableBase, x: MX, y: 1.5, w: CW, colW: [2.33, 3.2, 3.2, 3.4], rowH: 0.52 });
  caption(s, "Where the paper and its released code disagree, we follow the code for environment specs and the paper for the method.", MX, 5.95, CW, 0.3);
  notes(s, "[backup] Deviations.", `
    Key point: the released code ships hard-coded LLM answers for MiniGrid, a lookup table of 6 to 14 entries per task, so the "LLM teacher" is effectively offline. Our DivergedDoorKey setting is inferred: every method's return, length and success in Table 3 imply a 60-step limit, and a 10×10 room reproduces the best numbers.`);

  s = backup("METHOD", "Evaluation protocol: paper vs ours");
  const protocol = [
    [MX, "Paper", ["During training: every 10 iterations, 10 random test seeds", "Table 3: asymptotic, 1000 test episodes; LLM alone over 500",
      "No training seeds or variance reported", "Curves against training iterations; 10k (Simple) or 20k iterations"], C.background2],
    [MX + (CW + 0.3) / 2, "Ours", ["During training: the same (10 episodes every 10 iterations, sampled actions)", "Final: last 10 evaluations = 100 episodes per seed; mean ± std over 3 seeds",
      "lr 1e‑3 grid: 10k / 20k iterations as in the paper; lr 3e‑4: 10k; extensions: 5k", "Compared at matched environment steps: a failing agent uses up to 5× more steps per iteration"], TINT.blue],
  ];
  for (const [x, t, items, fill] of protocol) {
    const w = (CW - 0.3) / 2;
    box(s, x, 1.55, w, 5.2, fill, `${t} protocol card`);
    text(s, paras([{ runs: [r(t, { bold: true, fontSize: 18, fontFace: HEAD })], opts: { paraSpaceAfter: 8 } },
      ...items.map((i) => ({ runs: [r(i)], opts: { bullet: { indent: 14 }, paraSpaceAfter: 10 } }))]),
    { x: x + 0.3, y: 1.75, w: w - 0.6, h: 4.85, fontSize: 15 });
  }
  notes(s, "[backup] Why environment steps.", `
    Iterations hide very different amounts of experience: each iteration plays at least 10 episodes, so a failing agent (150-step timeouts) uses about 1500 steps per iteration, while a good one uses about 300. Comparing at matched environment steps is the fair version of the paper's sample-efficiency claim.`);

  s = backup("RESULTS", "The DivergedDoorKey HRL gap");
  const gw = (CW - 0.3) / 2;
  box(s, MX, 1.55, gw, 5.2, C.background2, "known facts card");
  text(s, paras([{ runs: [r("What we know", { bold: true, fontSize: 18, fontFace: HEAD })], opts: { paraSpaceAfter: 8 } },
    ...["Paper: HRL 98.0% (27 steps), above its own LLM4Teach (93.1%).", "Ours: 0% at lr 3e‑4 (10k iterations, 6.0M steps); 11% at lr 1e‑3 (20k, 11.8M steps).",
      "The skills can solve it: a perfect planner over them gets 100% in 24 steps; our student gets 95%.",
      "Lava too: HRL 61% vs 85.1%. Our lava-walkable skills cap a perfect planner at 75%, so the paper's skills or environment differ from ours there."]
      .map((i) => ({ runs: [r(i)], opts: { bullet: { indent: 14 }, paraSpaceAfter: 10 } }))]), { x: MX + 0.3, y: 1.75, w: gw - 0.6, h: 4.85, fontSize: 15 });
  box(s, MX + gw + 0.3, 1.55, gw, 5.2, TINT.orange, "hypotheses card");
  text(s, paras([{ runs: [r("Untested explanations", { bold: true, fontSize: 18, fontFace: HEAD })], opts: { paraSpaceAfter: 8 } },
    ...["Environment: the 10×10, 60-step setup is our inference from Table 3, not a stated configuration.", "HRL design: ours re-picks an option every step, as the teacher does; the paper's may run options to completion.",
      "Exploration: random option sequences rarely open a door within 60 steps, so reward is rarely seen."]
      .map((i) => ({ runs: [r(i)], opts: { bullet: { indent: 14 }, paraSpaceAfter: 10 } }))]), { x: MX + gw + 0.6, y: 1.75, w: gw - 0.6, h: 4.85, fontSize: 15 });
  notes(s, "[backup] HRL gap: be honest that it is unresolved.", `
    I have not diagnosed this. The fact that a perfect planner over the same skills succeeds rules out the skills themselves. The three candidate explanations are listed; each could be tested with one more grid (run options to completion; the authors' 20×20 configuration; an exploration bonus).`);

  s = backup("THEORY", "The math behind the student update");
  const mathCards = [
    ["PPO, clipped surrogate", [eq("L^{CLIP}(θ) = E_t[ min( ρ_t Â_t ,  clip(ρ_t, 1−ε, 1+ε) Â_t ) ],   ρ_t = π_θ(a_t|s_t) / π_{old}(a_t|s_t)", { fontSize: 17 })]],
    ["Distillation term", [eq("KL(π_T ‖ π_θ) = Σ_a π_T log π_T − Σ_a π_T log π_θ,    ∇_θ KL = −Σ_a π_T(a|s) ∇_θ log π_θ(a|s)", { fontSize: 17 }),
      [r("The first term does not depend on θ, so KL and cross-entropy give the same gradient. Forward KL is mass-covering: the student keeps probability on every action the teacher might take.")]]],
    ["Why the learning rate can matter after removal (hypothesis)", [[r("With λ = 0 only the PPO term acts. The clip stops a sample's gradient only once its ratio passes 1 ± ε in the direction its advantage favours; one step at lr 1e‑3 can overshoot well past that. If success reaches 0, every return is 0, advantages vanish, and nothing pulls the policy back.")]]],
  ];
  let my = 1.5;
  for (const [t, lines] of mathCards) {
    const h = [1.05, 1.6, 1.3][mathCards.findIndex((c) => c[0] === t)];
    box(s, MX, my, CW, h, C.background2, `${t} card`);
    text(s, paras([{ runs: [r(t, { bold: true, fontSize: 16, fontFace: HEAD })], opts: { paraSpaceAfter: 4 } }, ...lines.map((l) => ({ runs: l, opts: { paraSpaceAfter: 4 } }))]),
      { x: MX + 0.25, y: my + 0.12, w: CW - 0.5, h: h - 0.2, fontSize: 14 });
    my += h + 0.2;
  }
  notes(s, "[backup] Viva-style maths.", `
    PPO: ratio of new to old policy probabilities, clipped so a single update can't move a sample's probability too far in the direction of its advantage. The distillation term is forward KL from teacher to student; its gradient is a cross-entropy gradient weighted by the teacher's probabilities. After removal the teacher no longer anchors the policy, and with sparse reward an over-large step that drives success to zero leaves no learning signal.`);
}

/**
 * Mend what pptxgenjs writes: an <a:pPr> before every run (the schema allows one per paragraph, first: keep
 * the first); speaker notes as one run with raw line feeds (PowerPoint shows one paragraph: split them);
 * a nearly closed notes pane (open it to a quarter of the window).
 */
async function oneParagraphPropsEach(file) {
  const fs = require("fs");
  const JSZip = require(require.resolve("jszip", { paths: [require.resolve("pptxgenjs")] }));
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  const PPR = /<a:pPr\b[^>]*\/>|<a:pPr\b[^>]*>[\s\S]*?<\/a:pPr>/g;
  for (const name of Object.keys(zip.files).filter((n) => /^ppt\/(slides|slideLayouts|slideMasters|notesSlides)\/[^/]+\.xml$/.test(n))) {
    const xml = await zip.file(name).async("string");
    let fixed = xml.replace(/<a:p>[\s\S]*?<\/a:p>/g, (p) => {
      const props = p.match(PPR);
      return props ? "<a:p>" + props[0] + p.slice("<a:p>".length).replace(PPR, "") : p;
    });
    if (name.startsWith("ppt/notesSlides/")) {
      fixed = fixed.replace(/<a:p><a:r>(<a:rPr[^>]*\/>)<a:t>([^<]*)<\/a:t><\/a:r>(?:<a:endParaRPr[^>]*\/>)?<\/a:p>/, (m, rpr, t) => t.split(/\r?\n/)
        .map((line) => (line ? `<a:p><a:r>${rpr}<a:t>${line}</a:t></a:r></a:p>` : `<a:p><a:endParaRPr lang="en-US" dirty="0"/></a:p>`)).join(""));
    }
    if (fixed !== xml) zip.file(name, fixed);
  }
  const vp = "ppt/viewProps.xml";
  zip.file(vp, (await zip.file(vp).async("string")).replace(' horzBarState="maximized"', "").replace(/<p:restoredTop sz="\d+"\/>/, '<p:restoredTop sz="75000"/>'));
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

async function main() {
  const icons = { comments: fa.FaComments, robot: fa.FaRobot, grad: fa.FaGraduationCap, tools: fa.FaTools, text: fa.FaAlignLeft,
    brain: fa.FaBrain, route: fa.FaRoute, clock: fa.FaClock, scale: fa.FaBalanceScale, grid: fa.FaThLarge, check: fa.FaCheck,
    warn: fa.FaExclamationTriangle, bulb: fa.FaLightbulb, key: fa.FaKey, home: fa.FaHome, exclaim: fa.FaExclamation };
  for (const [k, Icon] of Object.entries(icons)) ICON[k] = await iconPng(Icon);

  defineLayouts();
  [slideTitle, slideMotivation, slideRelated, slideProblem, slideAssumptions, slideMethod, slideReimpl,
    slideMain, slideLR, slideVsPaper, slideTeacherSize, slideGeneralization, slideCritical, slideConclusion].forEach((f) => f());
  const titles = ["Main grid at the paper's lr 1e‑3", "Diagnosing the post-removal collapse", "Matched-step comparison, all methods",
    "Teacher-size learning curves", "Each teacher acting alone", "Confidence-weighted distillation", "Soft vs hard instructions (paper Fig. 4)",
    "KeyCorridor: why the teacher fails", "Habitat Tier 1: setup and accounting", "Deviations from the paper and its code",
    "Evaluation protocol: paper vs ours", "The DivergedDoorKey HRL gap", "The math behind the student update"];
  backupDivider(16, titles);
  backupSlides();
  if (BACKUP.join("|") !== titles.join("|")) throw new Error(`backup index out of sync:\n${BACKUP.join("\n")}`);

  await pres.writeFile({ fileName: OUT });
  await oneParagraphPropsEach(OUT);
  if (!SKILL_SCRIPTS) throw new Error("pass the pptx skill's scripts folder (it holds apply_theme.js) as the first argument");
  const { applyTheme } = require(path.join(SKILL_SCRIPTS, "apply_theme.js"));
  await applyTheme(OUT, THEME);
  console.log(`wrote ${OUT}`);
}

main().catch((e) => { console.error(e); process.exit(1); });
